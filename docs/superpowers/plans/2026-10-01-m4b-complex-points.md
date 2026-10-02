# M4b: Complex Points Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the built-ins 2 and 3 of spec Section 6.5 on Uniform grids, with complex points in general and range ends that guard the points beyond them, the second part of milestone M4 (spec Section 17). Kernels 2 and 3 meet criteria 2 and 3 for $k \in \{2, 6, 10\}$, and math item 2 passes end to end on Uniform grids.

**Architecture:** A complex point is a factor lifted off the axis. The weight engine computes its moments by the Euler-Maclaurin formula in every kind of problem (Task 1), and a grid end after far complex points folds their series (Task 2). The planner gives each complex point a site at the node nearest its real part (Task 3), and Task 4 adds the kernels. Tasks 5 and 6 bring back decision 3 of M4a: earlier sites carry the outside points that they hold, and a range end with outside points beyond it guards them. Task 7 puts the measurements into the spec.

**Tech Stack:** Python 3.14, NumPy, SciPy, mpmath (the weight engine, and the references in the tests), pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 3 (criteria 2 and 3), 4.1, 6.1, 6.5, 9.1, 9.2, 9.3, 9.5, 10, 13, 14, 17 and 18 (items 2 and 6).

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of master `fab69d7` with Python 3.14.2 and the repository's pre-commit hooks installed. The Expected lines come from that run, and `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed after every task. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`). The timings in the Expected lines are throttled and were taken with other work on the machine, so they can differ by a factor of 2. The runs that must fail pass `--continue-on-collection-errors`, because some test files fail to import until the task adds a name. Without it, pytest stops after collecting and runs no test.

**Terms.**
- $g = Tf + Cf$: $T$ is the plain trapezoidal rule and $C$ the sparse corrections (spec Section 10).
- A site is a place where $C$ corrects, with a local problem and weights on a stencil. Sites rank as kernel points (`KERNEL`), data points (`DATA`), kinks (`KINK`) and range ends (`END`), and are corrected in that order (Section 9.1). From Task 6 the guards come first. $W$ is the product of the factors that a site holds. $u$ is the smooth rest: the coefficient, the later sites, the far points and the map's slope.
- A complex point $\sigma$ declares $\lvert r - \sigma \rvert^{\alpha} = \bigl((r - \sigma)(r - \bar\sigma)\bigr)^{\alpha/2}$, one conjugate pair (Section 6.1). In the weight engine it is a `Factor` with `lift` above 0: $\bigl((\xi - a)^2 + \lambda^2\bigr)^{\alpha/2}$ in steps $\xi$ from the site, with $a$ = `at` and $\lambda$ = `lift`, the steps from the axis. It is never singular on the axis, and an odd factor cannot be lifted.
- The anchor of a pair is the node of the summed range nearest $\operatorname{Re} \tau$. It is the pair's site, and $T$ leaves it out (Section 10, step 5). A site holds its pairs in `Problem.lifted`, and an earlier site in `Earlier.lifted`. A pair whose real part lies beyond the range acts as an outside point.
- An outside point is the point of a factor outside the range of the integral, such as the point of an output past the grid end, or a pair whose real part lies there.
- A guard is a range end with an outside point beyond it, other than a kink (Task 6). Its site comes first and holds the outside points beyond it. The later sites take it as an earlier one-sided site, which cuts their summed range. `Earlier.outside` holds the outside points that an earlier site holds (Task 5).
- The fold: a grid end whose earlier points, complex points among them, all lie at least 12 steps away expands their product at the end and sums the series term by term beyond it, with weights from Hurwitz $\zeta$ (Task 2).
- The Euler-Maclaurin route: the sum over the nodes up to $X$, plus the Euler-Maclaurin series of the rest from the Taylor expansion of $W$ at $X$, less the integral of $W$ from the site to $X$ (Task 1).
- The error measures of the tests:
  - for kernels 2 and 3, the largest error over the outputs $\lvert y \rvert \le 1$ on the line from $-6$ to $6$, relative to $\lvert \text{exact} \rvert$, since both kernels are positive;
  - in the planner tests, absolute for the guards, relative to the largest $\lvert \text{exact} \rvert$ for the complex point at $y$, and relative per output for the complex data point.

## Global Constraints

- Criterion 2 (Section 3): "**Order.** For every built-in kernel on every grid it supports, with smooth reference data, the observed order between $h$ and $h/2$, at the outputs a fixed distance from every meeting point (Section 8), is at most $0.3$ below the order the rule predicts for the least regular site ($k + 1 + \alpha$, with the error divided by $\lvert \log h \rvert^{p}$ at sites with $p$ log factors), until the data resolution or rounding limits it." and "Near meeting points criterion 3 applies, and its exception for the Lorentzian holds here too."
- Criterion 3 (Section 3): "**Uniform accuracy.** Near merging points, grid ends and declared points the accuracy is uniform in the number of steps $n$ to the meeting: the largest error over the outputs within a fixed distance of it has an observed order of at least $k - 0.3$ between $h$ and $h/2$ (check M), until the data resolution or rounding limits it." and "The Lorentzian is the exception: with the output on a node and a fixed $a < h$, its error is proportional to $a/h$, so its observed order is $k - 1$ (checks L and P)." Task 4 measures the orders at $a = \varepsilon = 10^{-4}$, below both steps.
- The built-ins (Section 6.5): "| 2 | `lorentzian(a)` | $\frac{a}{\pi ((y - r)^2 + a^2)}$ | poles at $y \pm \mathrm{i} a$ | difference | `Uniform` | Voigt |" and "| 3 | `soft_coulomb(eps)` | $((y - r)^2 + \varepsilon^2)^{-1/2}$ | branch points at $y \pm \mathrm{i} \varepsilon$ | difference | `Uniform` | mpmath |". The tests take kernel 3's reference by mpmath quadrature in $r = y + \varepsilon \sinh v$.
- Complex points (Section 6.1): "On real $r$:", "$\lvert r - \sigma \rvert^{\alpha}$ means $\bigl((r - \sigma)(r - \bar\sigma)\bigr)^{\alpha/2}$, so one declaration covers the conjugate pair;", "$\log \lvert r - \sigma \rvert$ means $\tfrac12 \log\bigl((r - \sigma)(r - \bar\sigma)\bigr)$;" and "the odd version needs a real point." The examples: "the Lorentzian is $(a/\pi)$ `power(-2, at=y + 1j*a)`;" and "the soft Coulomb kernel is `power(-1, at=y + 1j*eps)`;".
- Sites (Section 10, step 5): "a declared point in the grid's real range, or a complex point $\tau$ within reach of it (Section 9.1), whose site is the node nearest $\operatorname{Re} \tau$ (check P);". Task 7 amends it (see Spec changes for review, item 2).
- Reach (Section 9.1): "**Complex points** are within reach while they lie less than $R = \ln(2/\varepsilon)/(2\pi)$ steps from the axis, with $\varepsilon$ = `eps`: $3.04$, $4.51$ and $5.97$ steps for $10^{-8}$, $10^{-12}$ and $10^{-16}$, for every $k$. Leaving a pair $\lambda$ steps from the axis in $u$ costs about $2 e^{-2\pi\lambda}$ of the result." Task 7 amends it (item 2).
- Outside points (Section 9.1): "A point outside the range of the integral can lie on a side that a kernel or data site sums over, such as the kink of an output past the grid end. A kink there goes into $u$ at every site, since it is a polynomial on the range. Any other such point raises `NotImplementedError` (M4)." and "An outside point in $u$ within a stencil raises `NotImplementedError` (M4), since $u$ is not smooth there." Tasks 6 and 7 replace them (item 3).
- Errors (Section 13): "`Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change." It checks "odd factors at complex points;", which the planner does with "the odd version needs a real point".
- Tests (Section 14): "As in openAbel, tolerances are 5 times the measured error, rounded up to a power of ten.", "planner: small cases against mpmath quadrature, including a complex site $10^{-4}$ steps from the axis, whose float64 rounding stays near machine precision (check L);" and "Complex points are tested from $10^{-4}$ to $10$ steps from the axis."
- M4 (Section 17): "M4 gets several, M4a first: the built-ins 4, 7, 9, 10 and 11 on Uniform grids." and "| M4 | Catalogue | the other built-ins, `Fitted`, parity, the remaining errors and warnings, `summary`, `estimate_error`, per-site moments at complex points (the shifted digamma forms for kernel 2, the Legendre series for kernel 3), ... outside points on summed sides and within the stencils of range ends, and kinks within stencils (Section 9.1), ... | criteria 2 and 3 for every built-in on every grid it supports |". M4b is its second part (item 4).
- Items 2 and 6 (Section 18): "| 2 | Complex points near the axis | 2, 3 (Wu 2024) | weights against Wu's digamma coefficients; accuracy uniform as the distance from the axis goes to 0 | the kernel is limited to distances above a stated bound |" and "| 6 | Chebyshev in a parameter | complex points on mapped grids (2, 3 on Log, Sinh, Atomic) | interpolated moments against direct ones | those kernel and grid pairs leave v1 |"; the verdict "**Item 2** passes for kernels 2 and 3, with no bound on the distance from the axis. The weights agree with Wu's coefficients, and the node on a complex site goes into $C$ (Section 10, step 7; check L)."; and under Not run, "A complex site within reach of a grid end, or of its mirror under parity (M4)." and "Complex points on Sinh and Atomic grids end to end, where check P checked only the maps (M4)." M4b runs item 2 end to end on Uniform grids.
- Scope: what lies beyond M4b still raises `NotImplementedError` naming its milestone: complex points within reach of a mapped grid (M4c); parity (M4); extra families of the data and limit rows (M5); the FFT backend (M6).
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check` and `ty check src tests`. pytest runs with `-m 'not slow' --strict-markers`, and the slow workflow with `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only.
- Git: the branch `m4b-complex-points` from an up-to-date master, with one commit per task and no attribution lines in commit messages. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **Pairs at any distance from the axis and from the grid ends.** Kernels 2 and 3 with $a$ or $\varepsilon$ from far below a step to many steps must keep their accuracy, also at the outputs next to grid ends. No distance makes a pair fall between the routes, and every site holds every pair whose real part lies in the range. Pinned in Task 4, Step 1 (`test_complex_points_hold_from_1e_4_to_10_steps_from_the_axis` and `test_complex_points_near_the_axis_reach_order_k`), Task 3, Step 1 (`test_complex_point_is_exact_for_polynomials`, from $10^{-4}$ to $10$ steps) and Task 2, Step 1 (`test_a_grid_end_after_far_complex_points_folds_their_series`).
2. **Complex points on mapped grids.** A pair within reach of a Log, Sinh or Atomic grid must raise the `NotImplementedError` that names M4c, and never give silent errors. Pinned in Task 3, Step 1 (the `[complex]` case of `test_planner_rejects`, on a Sinh grid).
3. **A complex data point.** `power(-2, at=0.4 + 0.01j)` in the data must take a site at every output, with the accuracy of a real data point. Pinned in Task 3, Step 1 (`test_complex_data_point_is_a_site_of_every_output`).
4. **Points past the grid end on summed sides.** With $\theta = \tfrac12$ the point of the last output lies past the grid end. Two-sided kernels, one-sided powers with data points, and kernel 10 with a data point must no longer raise. Their errors stay at the level of a factor in $u$ at a range end (order $k + 1$) or below. Pinned in Task 6, Step 1 (the `[two-sided-outside]`, `[past-the-end-outside]`, `[principal-value-past-the-end]` and `[past-the-end-onto-a-data-point]` cases of `test_range_ends_guard_the_points_beyond_them`).
5. **Kinks and points within stencils.** A guard must hold them, and $u$ never takes them. Pinned in Task 6, Step 1 (the `[kink-in-a-data-stencil]`, `[kink-in-a-range-end-stencil]`, `[point-in-a-grid-end-stencil]`, `[kink-in-a-grid-end-stencil]` and `[point-in-a-grid-end-stencil-after-a-site]` cases of the same test).

## Spec changes for review

Task 7 puts these changes into the spec, as blocks you can read there. Each follows from a measurement in this plan's scratch run. The first four need your decision.

1. **Euler-Maclaurin for complex points, not closed forms** (Sections 4.1, 9.2, 9.3, 9.5 and 17). Check P's closed forms serve only a site that holds one pair and nothing else. Grid ends, later sites and data sites near a pair need more. The Euler-Maclaurin route serves every case, at 30 to 150 ms per complex site, against 5 to 9 s by Abel-Plana. It agrees with the Lorentzian's form to $10^{-34}$ from $10^{-4}$ to $3$ steps from the axis and to $10^{-36}$ on one side, and with Abel-Plana to $10^{-36}$ at branch points behind the first node. The M4 row names the route, and the tests keep the Lorentzian's form as a reference. **I recommend** accepting this. The alternative is the closed forms where a site holds one pair and nothing else, which check P timed at 10 to 170 ms, about what Euler-Maclaurin takes.
2. **Every site holds every pair on Uniform grids** (Section 9.1, Reach; Section 10, step 5). The reach $R$ of check O holds only on a line away from other sites. Next to a grid end that leaves the pair in $u$, the error falls only like $\lambda^{-(k + 1)}$. For the Lorentzian with $a = \lambda h$ on $[0, 1]$, $h = 1/200$, $\theta = 0$ and the data $1$ and $r$, the largest errors are $6.9 \times 10^{-6}$, $2.3 \times 10^{-7}$, $2.0 \times 10^{-9}$ and $3.3 \times 10^{-12}$ at $\lambda = 6$, $10$, $20$ and $50$ for $k = 6$, and $5.9 \times 10^{-6}$, $4.3 \times 10^{-8}$, $3.0 \times 10^{-11}$ and $1.4 \times 10^{-15}$ for $k = 10$, against $10^{-14}$ to $10^{-16}$ in the middle of the grid. The cost: 30 to 150 ms per complex site, 0.8 to 2.7 s per output at data sites that hold pairs, and 1 to 4 ms per output at grid ends that fold. Mapped grids keep $R$ until M4c. **I recommend** accepting this. The alternative is a reach that grows with $k$ and `eps` near grid ends, with the pairs beyond it in $u$.
3. **Guards: decision 3 of M4a comes back** (Section 9.1). A range end with an outside point beyond it, other than a kink, takes its site first and holds the outside points beyond it. The later sites take it as an earlier site, which cuts their summed range. Of two guards, the support boundary comes first, else the lower grid end. A kink within a stencil makes its range end a guard. A range end other than a guard holds the outside points within its stencil and leaves the rest in $u$, at order $k + 1$: $1.1 \times 10^{-9}$ and $1.3 \times 10^{-7}$ at $h = 0.05$. The nine cases that M4a rejected now pass, seven of them exact for polynomials to rounding. **I recommend** accepting this. The alternative is M4a's `NotImplementedError`.
4. **M4c takes complex points on mapped grids** (Section 17). There the offset changes from output to output, so every output needs its own moments, and Section 9.5 leaves their memory open. Kernels 2 and 3 on Log, Sinh and Atomic grids (item 6) go to M4c, with the built-ins 16 to 20, kernels 12 to 16 on Atomic grids and `Fitted`. Until then a pair within reach of a mapped grid raises `NotImplementedError` naming M4c. **I recommend** accepting this. The alternative is mapped grids in M4b.
5. **Descriptive changes:**
   - 4.1: five routes, with the Euler-Maclaurin formula, and the cost of Abel-Plana at complex points;
   - 6.5: kernels 10 and 11 with a data point are guarded; the moments at first use, with the fold from 12 steps;
   - 9.1: guards first; four bullets on outside points in place of three; the reach of complex points; range ends other than a guard;
   - 9.2: the closed forms become test references; the Euler-Maclaurin route; Abel-Plana for real points; the tests;
   - 9.3: the rows of the table for Euler-Maclaurin and the fold; the fold, and the problems without rows in $1/n$;
   - 9.5: the cache of complex points;
   - 10: step 5;
   - 13: the sentence on the hint `output_shift=0` goes, since Task 6 removes that error;
   - 17: M4a, M4b and M4c, and the M4 row;
   - 18: item 1 names M4a; item 2 adds "M4b ran it end to end on Uniform grids (below)."; item 6; "Run in M4a" with kernels 10 and 11; the block "Run in M4b"; two items under Not run.

---

### Task 1: Complex points as factors lifted off the axis

**Files:**
- Modify: `src/openconv/weights/kinds.py`, `src/openconv/weights/problem.py`, `src/openconv/weights/routes.py`
- Test: `tests/weights/test_problem.py`, `tests/weights/test_routes.py`
- Add to git: `docs/superpowers/plans/2026-10-01-m4b-complex-points.md`

**Interfaces:**
- Consumes, from M4a: `Factor(alpha, at=0, logs=0, *, odd=False, unit=1)` with `trivial`, `singular`, `moved`, `merged` and `canon`; `Earlier(factor, sides, stencil, k=0)`; `Problem(factor=None, theta=0, sides=(1, -1), earlier=(), outside=())` with `kind`, `logged`, `reduced` and `key`; `merge`, `exact` and `check_convergent` of `openconv.weights.problem`; in `openconv.weights.routes`, `CTX`, `num`, `value`, `product(a, b)`, `expansion(f, d)`, `series`, `abel_plana`, `hurwitz(s, a, logs)`, `side`, `shifted`, `first_node`, `extra_digits`, `COUNT` ($20$), `SERIES_TERMS` ($200$) and `SERIES_GAP` ($30$); in `openconv.weights.kinds`, `compute`, `boundary`, `later`, `integral`, `half` and `correction`.
- Produces, in `openconv.weights.problem`:
  - `Factor(alpha, at=0, logs=0, *, odd=False, unit=1, lift=0)`: with a lift $\lambda > 0$ the factor is $\bigl((\xi - a)^2 + \lambda^2\bigr)^{\alpha/2}$, and its log is $\tfrac12 \log\bigl((\xi - a)^2 + \lambda^2\bigr)$. It raises `ValueError` "a lift must be 0 or more, and 0 for an odd factor, got {lift}". `singular` is false with a lift. `Factor.point -> tuple[Fraction, Fraction]` is `(at, lift)`. `moved` and `merged` keep the lift, and `canon()` adds it only where it is not 0, so the keys of M4a stay.
  - `merge` joins factors by `point`. `exact` raises `TypeError` "expected a real number, got complex".
  - `check_lifted(factors) -> tuple[Factor, ...]`: raises `ValueError` "the factors of complex points need a lift above 0".
  - `Earlier(factor, sides, stencil, k=0, lifted=())`: the pairs that an earlier site holds, at their positions.
  - `Problem(factor=None, theta=0, sides=(1, -1), earlier=(), outside=(), *, lifted=())`: the pairs that the site holds. It raises `ValueError` "the site's own factor must be at 0, on the axis". `Problem.product -> tuple[Factor, ...]`: the earlier sites' factors and pairs, merged. The kind is "outside" for a problem without earlier sites that holds pairs, and "boundary" only without pairs of its own. `logged`, `reduced`, `canon` and `key` take the pairs.
- Produces, in `openconv.weights.routes`:
  - `EM_GAP` ($20$); `value` with lifts; `product(a, b, count=SERIES_TERMS)`; `size(f, d) -> Mp`; `expansion(f, d: Mp, count=SERIES_TERMS)`, with Gegenbauer polynomials for lifted factors.
  - `quad(f, points, count=COUNT) -> list[Mp]` and `converged(results, i, size) -> bool`: tanh-sinh quadrature of all moments on shared nodes.
  - `head(own, rest, end, sgn) -> list[Mp]`: the integral of $W \xi^m$ between the site and `end`. `lifted_integral(f, end) -> list[Mp]`: the same in closed form for one pair alone.
  - `euler_maclaurin(own, far, a, sgn) -> list[Mp]`: the Euler-Maclaurin route. `side` sends the sides with lifted factors to it.
- Produces, in `openconv.weights.kinds`: `compute`, `boundary`, `later` and `correction` take lifted factors. `integral` takes Beta functions only without logs, principal values and points off the axis, and `routes.head` from each end otherwise. `half` is gone.

**Decisions.**
- The site's own factor lies on the axis, and its pairs sit in `lifted`. A grid end after complex sites stays a "boundary" problem: its moments depend only on `Problem.product`, and the fold of Task 2 needs that.
- The Euler-Maclaurin route serves every problem with a pair (Spec changes for review, item 1). The large-gap series serves only real far points.
- $X$ lies at least $D \ln 10/(2\pi) + 2$ steps past the site, if its own factor is not trivial, and as far past the real part of every pair, at $D$ digits. The route adds `extra_digits(ceil(ahead) + EM_GAP)` digits, with `ahead` the steps to the farthest pair ahead on the summed side, 0 for none.
- `head` replaces `half`. For one pair alone without logs and with a trivial own factor, `lifted_integral` gives the integral in closed form, from `hyp2f1` and a recurrence in $m$. Otherwise tanh-sinh quadrature takes nodes that all moments share, cut at $c \pm \lambda \cdot 10^i$ towards each pair.
- A complex point reaches the engine as a lift, so the `1j` case of the test of `exact` changes from `NotImplementedError` to `TypeError`.
- `test_moments_hold_at_80_digits` gains "complex site" and "later site with a complex point". The second is slow, as the other later sites are.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'`, `Your branch is up to date with 'origin/master'.` and `Already up to date.` (or a fast-forward over Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-01-m4b-complex-points.md` only; then the last commit `fab69d7 fix(trapezoid): raise where the terms grow far past value` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m4b-complex-points`
Expected: `Switched to a new branch 'm4b-complex-points'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-01-m4b-complex-points.md
git commit -q -m "docs: add the M4b plan (complex points)"
git log --oneline -1
```
Expected: the new commit `docs: add the M4b plan (complex points)`.

- [ ] **Step 3: Write the failing tests**

In `tests/weights/test_problem.py`, replace:
```python
EARLIER = (Earlier(Factor(-HALF, -3), (1, -1), [0]),)


def test_floats_and_numpy_scalars_name_the_same_problem():
```
with:
```python
EARLIER = (Earlier(Factor(-HALF, -3), (1, -1), [0]),)
LIFTED = (Factor(-2, Fraction(-13, 5), lift=HALF),)


def test_floats_and_numpy_scalars_name_the_same_problem():
```

In `tests/weights/test_problem.py`, replace:
```python
@pytest.mark.parametrize(("alpha", "error"), [(True, TypeError), ("1/2", TypeError), (1j, NotImplementedError)])
```
with:
```python
@pytest.mark.parametrize(("alpha", "error"), [(True, TypeError), ("1/2", TypeError), (1j, TypeError)])
```

In `tests/weights/test_problem.py`, replace:
```python
    assert Factor(-HALF, 2, logs=1).canon() == ("-1/2", "2", 1, False)
    assert Factor(-HALF, 2, logs=1, unit=3).canon() == ("-1/2", "2", 1, False, "3")
```
with:
```python
    assert Factor(-HALF, 2, logs=1, lift=0).canon() == ("-1/2", "2", 1, False)
    assert Factor(-HALF, 2, logs=1, unit=3).canon() == ("-1/2", "2", 1, False, "3")


@pytest.mark.parametrize(("lift", "odd"), [(-1, False), (1, True)])
def test_a_lift_is_0_or_more_and_0_for_an_odd_factor(lift, odd):
    with pytest.raises(ValueError, match="a lift must be 0 or more, and 0 for an odd factor"):
        Factor(-1, lift=lift, odd=odd)


def test_complex_points_merge_by_position_and_lift():
    """A complex point does not merge with a real point at its real part, nor with another lift there."""
    p = Problem(lifted=(Factor(-1, HALF, lift=1), Factor(-1, HALF, lift=1), Factor(-2, HALF, lift=2)))
    assert p.lifted == (Factor(-2, HALF, lift=1), Factor(-2, HALF, lift=2))
    q = Problem(Factor(-HALF), 0, (1,), outside=(Factor(-HALF, -2), Factor(-2, -2, lift=1)))
    assert q.outside == (Factor(-HALF, -2), Factor(-2, -2, lift=1))
    assert Problem(lifted=(Factor(-2, HALF, lift=1),)).key != Problem(lifted=(Factor(-2, HALF, lift=2),)).key
```

In `tests/weights/test_problem.py`, replace:
```python
        ({"factor": Factor(-HALF, 1)}, "own factor must be at 0"),
        ({"theta": 1}, "theta must lie in"),
```
with:
```python
        ({"factor": Factor(-HALF, 1)}, "own factor must be at 0"),
        ({"factor": Factor(-HALF, lift=1)}, "own factor must be at 0, on the axis"),
        ({"lifted": (Factor(-2, HALF),)}, "the factors of complex points need a lift above 0"),
        ({"theta": 1}, "theta must lie in"),
```

In `tests/weights/test_problem.py`, replace:
```python
        Problem(**kwargs)


@pytest.mark.parametrize(("stencil", "k"), [([0, 0, 1], 0), ([0, 1], 3), ([0, 1], -1)])
```
with:
```python
        Problem(**kwargs)


def test_an_earlier_site_takes_complex_points_off_the_axis_only():
    with pytest.raises(ValueError, match="the factors of complex points need a lift above 0"):
        Earlier(Factor(-HALF, -3), (1, -1), [0], lifted=(Factor(-2, -3),))


@pytest.mark.parametrize(("stencil", "k"), [([0, 0, 1], 0), ([0, 1], 3), ([0, 1], -1)])
```

In `tests/weights/test_problem.py`, replace:
```python
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, outside=(Factor(-HALF, 2),)), "later"),
    ],
```
with:
```python
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, outside=(Factor(-HALF, 2),)), "later"),
        (Problem(lifted=(Factor(-2, HALF, lift=1),)), "outside"),
        (Problem(Factor(-HALF), 0, (1, -1), outside=(Factor(-1, 3, lift=2),)), "outside"),
        (Problem(Factor(0), 0, (-1,), earlier=(Earlier(Factor(0, -3), (1, -1), [0], lifted=LIFTED),)), "boundary"),
        (Problem(Factor(HALF), 0, (1, -1), earlier=EARLIER, lifted=LIFTED), "later"),
    ],
```

In `tests/weights/test_problem.py`, replace:
```python
    assert end(a, b) != end(a)


def test_a_later_site_key_holds_the_earlier_stencils():
```
with:
```python
    assert end(a, b) != end(a)
    c = Earlier(Factor(0, -3), (1, -1), [0], lifted=(Factor(-HALF, -3, lift=1),))
    assert end(c) == end(Earlier(Factor(0, -4), (1, -1), [0, 1], lifted=c.lifted)) != end(a)


def test_a_later_site_key_holds_the_earlier_stencils():
```

In `tests/weights/test_routes.py`, replace:
```python
"""The routes against each other (spec Sections 9.2 and 14): Hurwitz, Abel-Plana, the series, and 80 digits."""
```
with:
```python
"""The routes against each other (spec Sections 9.2 and 14): Hurwitz, Abel-Plana, the series, Euler-Maclaurin against
the Lorentzian's closed form and Abel-Plana, and 80 digits."""
```

In `tests/weights/test_routes.py`, replace:
```python
def test_value_holds_the_logs():
    """W at a node: the power times its logs, 0 on a point with a positive exponent, refused on a bare log."""
    assert routes.value([Factor(HALF, logs=2)], num(4)) == 2 * CTX.log(4) ** 2
```
with:
```python
def lorentzian(c, lam, a):
    """Z_m of one side for 1/((x - c)^2 + lam^2), nodes x = a + i, i >= 0: that is Im(1/(x - z))/lam for
    z = c + i lam, where x^m/(x - z) is a polynomial plus z^m/(x - z), whose sum less the integral is a digamma.
    The two parts cancel about m log10|z| digits, so the reference takes 100."""
    with CTX.workdps(100):
        z, aa, la = num(c) + 1j * num(lam), num(a), num(lam)
        tail = CTX.log(-z) - CTX.digamma(aa - z)
        poly = [CTX.fsum(z ** (m - 1 - i) * CTX.zeta(-i, aa) for i in range(m)) for m in range(COUNT)]
        return [CTX.im(p + z**m * tail) / la for m, p in enumerate(poly)]


@pytest.mark.parametrize("lam", [Fraction(1, 10**4), Fraction(3, 10), 3])
@pytest.mark.parametrize("delta", [Fraction(-37, 100), HALF])
def test_complex_site_matches_the_lorentzian_closed_form(delta, lam):
    """The site at the node nearest the pole, delta steps along and lam steps off the axis (check P). The
    sides cancel about 6 digits of Z_1 at lam = 3."""
    right, left = lorentzian(delta, lam, 1), lorentzian(-delta, lam, 1)
    with CTX.workdps(100):
        reference = [r + (-1) ** m * x for m, (r, x) in enumerate(zip(right, left, strict=True))]
    assert worst(compute(Problem(lifted=(Factor(-2, delta, lift=lam),))), reference) < 1e-34


@pytest.mark.parametrize(
    ("c", "lam", "theta"),
    [(Fraction(-61, 2), 3, 0), (Fraction(23, 10), 1, HALF), (Fraction(-61, 2), Fraction(1, 10**4), HALF)],
)
def test_one_side_matches_the_lorentzian_closed_form(c, lam, theta):
    """A pole far behind the site or ahead of it on the summed side, where the sums run past it."""
    problem = Problem(Factor(0), theta, (1,), outside=(Factor(-2, c, lift=lam),))
    assert worst(compute(problem), lorentzian(c, lam, first_node(theta, 1))) < 1e-36


@pytest.mark.parametrize(("c", "lam", "theta"), both((Fraction(-5, 2), 1, HALF), (Fraction(-3, 2), Fraction(1, 10), 0)))
def test_one_side_matches_abel_plana_at_branch_points(c, lam, theta):
    """The soft Coulomb factor, whose branch points lie behind the first node, where Abel-Plana holds."""
    cc, la = num(c), num(lam)
    reference = [
        abel_plana(lambda x, m=m: ((x - cc) ** 2 + la**2) ** CTX.mpf(-0.5) * x**m, first_node(theta, 1), Fraction(0))
        for m in range(COUNT)
    ]
    problem = Problem(Factor(0), theta, (1,), outside=(Factor(-1, c, lift=lam),))
    assert worst(compute(problem), reference) < 1e-36


def test_value_holds_the_logs():
    """W at a node: the power times its logs, 0 on a point with a positive exponent, refused on a bare log, and
    finite at the real part of a point off the axis."""
    assert routes.value([Factor(HALF, logs=2)], num(4)) == 2 * CTX.log(4) ** 2
    assert routes.value([Factor(-2, logs=1, lift=2)], CTX.zero) == CTX.log(2) / 4
```

In `tests/weights/test_routes.py`, replace:
```python
    "later site": Problem(Factor(HALF), 0, (1, -1), earlier=(Earlier(Factor(-HALF, -6), (1, -1), s_plus(6)),)),
}
```
with:
```python
    "later site": Problem(Factor(HALF), 0, (1, -1), earlier=(Earlier(Factor(-HALF, -6), (1, -1), s_plus(6)),)),
    "complex site": Problem(lifted=(Factor(-1, Fraction(-37, 100), lift=Fraction(3, 10)),)),
    "later site with a complex point": Problem(
        Factor(-HALF),
        HALF,
        (1, -1),
        earlier=(Earlier(Factor(-HALF, -6), (1, -1), s_plus(6)),),
        lifted=(Factor(-2, HALF, lift=1),),
    ),
}
```

- [ ] **Step 4: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/weights/test_problem.py tests/weights/test_routes.py`
Expected: `2 errors`: collecting `tests/weights/test_problem.py` and `tests/weights/test_routes.py` fails with `TypeError: Factor.__init__() got an unexpected keyword argument 'lift'`.

- [ ] **Step 5: Lift factors off the axis and add the Euler-Maclaurin route**

In `src/openconv/weights/kinds.py`, replace:
```python
from fractions import Fraction
from itertools import pairwise

from openconv.weights.problem import Factor, Problem, merge
from openconv.weights.routes import COUNT, CTX, LOCK, Mp, extra_digits, first_node, num, side, value
```
with:
```python
from dataclasses import replace
from fractions import Fraction
from itertools import pairwise

from openconv.weights.problem import Factor, Problem
from openconv.weights.routes import COUNT, CTX, LOCK, Mp, extra_digits, first_node, head, num, shifted, side, value
```

In `src/openconv/weights/kinds.py`, replace:
```python
        parts = [
            side(Fraction(0), s, first_node(problem.theta, s), problem.factor, problem.outside) for s in problem.sides
        ]
```
with:
```python
        others = (*problem.outside, *problem.lifted)
        parts = [side(Fraction(0), s, first_node(problem.theta, s), problem.factor, others) for s in problem.sides]
```

In `src/openconv/weights/kinds.py`, replace:
```python
    product = merge(tuple(e.factor for e in problem.earlier))
```
with:
```python
    product = problem.product
```

In `src/openconv/weights/kinds.py`, replace:
```python
    factors = [f for f in (*sites.values(), *problem.outside) if not f.trivial]
```
with:
```python
    lifted = [*problem.lifted, *(f for e in problem.earlier for f in e.lifted)]
    factors = [f for f in (*sites.values(), *problem.outside, *lifted) if not f.trivial]
```

In `src/openconv/weights/kinds.py`, replace:
```python
            others = [f for f in factors if f.at != o]
```
with:
```python
            others = [f for f in factors if f.point != (o, 0)]
```

In `src/openconv/weights/kinds.py`, replace:
```python
    """int_b0^b1 W xi^m: Beta functions if only the ends hold factors, without logs or principal values, else
    tanh-sinh from each end to the middle."""
    ends = [next((f for f in factors if f.at == b), Factor(0, b)) for b in (b0, b1)]
    if all(f.at in (b0, b1) for f in factors) and not any(f.logs or f.alpha == -1 for f in ends):
```
with:
```python
    """int_b0^b1 W xi^m: Beta functions if only the ends hold factors, without logs, principal values or points off
    the axis, else routes.head from each end to the middle."""
    ends = [next((f for f in factors if f.point == (b, 0)), Factor(0, b)) for b in (b0, b1)]
    plain = all(f.point in ((b0, 0), (b1, 0)) for f in factors)
    if plain and not any(f.logs or f.alpha == -1 for f in ends):
```

In `src/openconv/weights/kinds.py`, replace:
```python
    halves = [half(factors, end, s, (b1 - b0) / 2) for end, s in zip(ends, (1, -1), strict=True)]
    return [a + b for a, b in zip(*halves, strict=True)]


def half(factors: list[Factor], end: Factor, s: int, length: Fraction) -> list[Mp]:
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
with:
```python
    out = [CTX.zero] * COUNT
    for end, s in zip(ends, (1, -1), strict=True):
        rest = [replace(f, at=s * (f.at - end.at)) for f in factors if f.point != end.point]
        v = head(replace(end, at=Fraction(0), odd=False), rest, num(b1 - b0) / 2, s ** sum(f.odd for f in factors))
        out = [a + b for a, b in zip(out, shifted([s**i * x for i, x in enumerate(v)], end.at), strict=True)]
    return out
```

In `src/openconv/weights/kinds.py`, replace:
```python
    derived = Problem(e.factor.moved(p), theta, e.sides, earlier, tuple(f.moved(p) for f in problem.outside))
    rest = [problem.factor, *(x.factor for x in problem.earlier[idx + 1 :])]
```
with:
```python
    outside, lifted = [f.moved(p) for f in problem.outside], [f.moved(p) for f in e.lifted]
    derived = Problem(e.factor.moved(p), theta, e.sides, earlier, outside, lifted=lifted)
    rest = [problem.factor, *problem.lifted, *(f for x in problem.earlier[idx + 1 :] for f in (x.factor, *x.lifted))]
```

In `src/openconv/weights/problem.py`, replace:
```python
from numbers import Complex, Rational, Real
```
with:
```python
from numbers import Rational, Real
```

In `src/openconv/weights/problem.py`, delete these lines:
```python
    if isinstance(x, Complex):
        raise NotImplementedError("complex points arrive in M4")
```

In `src/openconv/weights/problem.py`, replace:
```python
    """|xi - at|^alpha (log(|xi - at| / unit))^logs sign(xi - at)^odd, with xi in steps from the site.

    The unit is 1 but in the rows in 1/n, whose far logs take the gap as unit so that they are smooth in 1/n.
```
with:
```python
    """|xi - at - i lift|^alpha (log(|xi - at - i lift| / unit))^logs sign(xi - at)^odd, with xi in steps from the site.

    A lift above 0 puts the point lift steps off the axis, as complex points lie. The unit is 1 but in the rows in 1/n.
```

In `src/openconv/weights/problem.py`, replace:
```python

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
with:
```python
    lift: Fraction

    def __init__(  # noqa: PLR0913
        self,
        alpha: Number,
        at: Number = 0,
        logs: int = 0,
        *,
        odd: bool = False,
        unit: Number = 1,
        lift: Number = 0,
    ) -> None:
        object.__setattr__(self, "alpha", exact(alpha))
        object.__setattr__(self, "at", exact(at))
        object.__setattr__(self, "logs", count("logs", logs, 0, MAX_LOGS))
        object.__setattr__(self, "odd", bool(odd))
        unit, lift = exact(unit), exact(lift)
        if unit <= 0:
            raise ValueError(f"the unit of a log must be positive, got {unit}")
        if lift < 0 or (lift and odd):
            raise ValueError(f"a lift must be 0 or more, and 0 for an odd factor, got {lift}")
        object.__setattr__(self, "unit", unit if self.logs else Fraction(1))
        object.__setattr__(self, "lift", lift)
```

In `src/openconv/weights/problem.py`, replace:
```python
        return self.alpha < 0 or (self.alpha == 0 and (self.odd or self.logs > 0))

    def moved(self, shift: Fraction) -> Factor:
        """The same factor with xi measured from shift."""
        return Factor(self.alpha, self.at - shift, self.logs, odd=self.odd, unit=self.unit)
```
with:
```python
        return not self.lift and (self.alpha < 0 or (self.alpha == 0 and (self.odd or self.logs > 0)))

    @property
    def point(self) -> tuple[Fraction, Fraction]:
        return self.at, self.lift

    def moved(self, shift: Fraction) -> Factor:
        """The same factor with xi measured from shift."""
        return Factor(self.alpha, self.at - shift, self.logs, odd=self.odd, unit=self.unit, lift=self.lift)
```

In `src/openconv/weights/problem.py`, replace:
```python
        return Factor(self.alpha + other.alpha, self.at, self.logs + other.logs, odd=self.odd != other.odd, unit=unit)

    def canon(self) -> tuple[object, ...]:
        """The parts the moments depend on; the unit only where it is not 1, so that older keys stay."""
        out: tuple[object, ...] = (str(self.alpha), str(self.at), self.logs, self.odd)
        return out if self.unit == 1 else (*out, str(self.unit))


def check_convergent(factor: Factor, sides: tuple[int, ...]) -> None:
    """The integral near the factor's point must exist, as a principal value for odd factors on both sides."""
    if factor.alpha > -1 or (factor.alpha == -1 and factor.odd and len(sides) == 2):  # noqa: PLR2004
```
with:
```python
        alpha, logs = self.alpha + other.alpha, self.logs + other.logs
        return Factor(alpha, self.at, logs, odd=self.odd != other.odd, unit=unit, lift=self.lift)

    def canon(self) -> tuple[object, ...]:
        """The parts the moments depend on; the unit and the lift only where they are not 1 and 0, so older keys stay."""
        out: tuple[object, ...] = (str(self.alpha), str(self.at), self.logs, self.odd)
        out = out if self.unit == 1 else (*out, str(self.unit))
        return out if not self.lift else (*out, ("lift", str(self.lift)))


def check_convergent(factor: Factor, sides: tuple[int, ...]) -> None:
    """The integral near the factor's point must exist, as a principal value for odd factors on both sides."""
    if factor.lift or factor.alpha > -1 or (factor.alpha == -1 and factor.odd and len(sides) == 2):  # noqa: PLR2004
```

In `src/openconv/weights/problem.py`, replace:
```python
    """An earlier site within reach: its factor (at its position), sides, stencil and order (0: the stencil size)."""
```
with:
```python
    """An earlier site within reach: its factor (at its position), sides, stencil, order (0: the stencil size) and the
    factors of its complex points, lifted off the axis."""
```

In `src/openconv/weights/problem.py`, replace:
```python

    def __init__(self, factor: Factor, sides: Sequence[int], stencil: Sequence[int], k: int = 0) -> None:
```
with:
```python
    lifted: tuple[Factor, ...]

    def __init__(
        self,
        factor: Factor,
        sides: Sequence[int],
        stencil: Sequence[int],
        k: int = 0,
        lifted: Sequence[Factor] = (),
    ) -> None:
```

In `src/openconv/weights/problem.py`, replace:
```python
        check_convergent(factor, self.sides)

    def moved(self, shift: Fraction) -> Earlier:
        return Earlier(self.factor.moved(shift), self.sides, self.stencil, self.k)
```
with:
```python
        object.__setattr__(self, "lifted", check_lifted(lifted))
        check_convergent(factor, self.sides)

    def moved(self, shift: Fraction) -> Earlier:
        lifted = tuple(f.moved(shift) for f in self.lifted)
        return Earlier(self.factor.moved(shift), self.sides, self.stencil, self.k, lifted)

    def canon(self) -> tuple[object, ...]:
        out = (self.factor.canon(), self.sides, self.stencil, self.k)
        return (*out, tuple(f.canon() for f in self.lifted)) if self.lifted else out


def check_lifted(factors: Sequence[Factor]) -> tuple[Factor, ...]:
    """The factors of a site's complex points, merged: each must lie off the axis."""
    if any(not f.lift for f in factors):
        raise ValueError("the factors of complex points need a lift above 0")
    return merge(factors)
```

In `src/openconv/weights/problem.py`, replace:
```python
    at: dict[Fraction, Factor] = {}
    for f in factors:
        at[f.at] = at[f.at].merged(f) if f.at in at else f
```
with:
```python
    at: dict[tuple[Fraction, Fraction], Factor] = {}
    for f in factors:
        at[f.point] = at[f.point].merged(f) if f.point in at else f
```

In `src/openconv/weights/problem.py`, replace:
```python
    """One site's problem (spec Section 9.1): its factor, node offset theta, sides, earlier sites and outside points.

    Positions are in steps from the site, and the earlier sites are listed in the order they are corrected.
    """
```
with:
```python
    """One site's problem (spec Section 9.1): its factor, node offset theta, sides, earlier sites, outside points and
    the factors of its own complex points. Positions are in steps from the site, and the earlier sites are listed in
    the order they are corrected."""
```

In `src/openconv/weights/problem.py`, replace:
```python
    outside: tuple[Factor, ...]

    def __init__(
```
with:
```python
    outside: tuple[Factor, ...]
    lifted: tuple[Factor, ...]

    def __init__(  # noqa: PLR0913
```

In `src/openconv/weights/problem.py`, replace:
```python
    ) -> None:
        own = Factor(0) if factor is None else factor
        if own.at != 0:
            raise ValueError("the site's own factor must be at 0")
        theta = exact(theta)
        if not 0 <= theta < 1:
            raise ValueError(f"theta must lie in [0, 1), got {theta}")
        merged = merge(outside)
        for f in (f for f in merged if f.at == 0):
```
with:
```python
        *,
        lifted: Sequence[Factor] = (),
    ) -> None:
        own = Factor(0) if factor is None else factor
        if own.point != (0, 0):
            raise ValueError("the site's own factor must be at 0, on the axis")
        theta = exact(theta)
        if not 0 <= theta < 1:
            raise ValueError(f"theta must lie in [0, 1), got {theta}")
        merged = merge(outside)
        for f in (f for f in merged if f.point == (0, 0)):
```

In `src/openconv/weights/problem.py`, replace:
```python
        object.__setattr__(self, "outside", tuple(f for f in merged if f.at != 0))
```
with:
```python
        object.__setattr__(self, "outside", tuple(f for f in merged if f.point != (0, 0)))
        object.__setattr__(self, "lifted", check_lifted(lifted))
```

In `src/openconv/weights/problem.py`, replace:
```python
        if any(lo <= f.at <= hi for f in self.outside):
```
with:
```python
        if any(lo <= f.at <= hi for f in self.outside if not f.lift):
```

In `src/openconv/weights/problem.py`, replace:
```python
    def logged(self) -> tuple[Factor, ...]:
        """The factors with logs in the order of the canon, which orders the tuples of log powers of the weights."""
        if self.kind == "boundary":
            factors = sorted((e.factor for e in self.earlier), key=lambda f: f.at)
        else:
            factors = [self.factor, *(e.factor for e in self.earlier), *self.outside]
```
with:
```python
    def product(self) -> tuple[Factor, ...]:
        """The factors of the earlier sites and their complex points, merged: all that a grid end after them holds."""
        return merge([f for e in self.earlier for f in (e.factor, *e.lifted)])

    @property
    def logged(self) -> tuple[Factor, ...]:
        """The factors with logs in the order of the canon, which orders the tuples of log powers of the weights."""
        if self.kind == "boundary":
            factors = list(self.product)
        else:
            factors = [self.factor, *(e.factor for e in self.earlier), *self.outside]
            factors += [*self.lifted, *(f for e in self.earlier for f in e.lifted)]
```

In `src/openconv/weights/problem.py`, replace:
```python
        power = {f.at: q for f, q in zip(self.logged, logs, strict=True)}

        def put(f: Factor) -> Factor:
            return Factor(f.alpha, f.at, power[f.at], odd=f.odd, unit=f.unit) if f.logs else f

        own = put(self.factor)
        earlier = tuple(Earlier(put(e.factor), e.sides, e.stencil, e.k) for e in self.earlier)
        return Problem(own, self.theta, self.sides, earlier, tuple(put(f) for f in self.outside))

    @property
    def kind(self) -> str:
        """universal, outside (outside points only), boundary (a grid end after earlier sites) or later."""
        if not self.earlier:
            return "outside" if self.outside else "universal"
        if self.factor.trivial and len(self.sides) == 1 and not self.outside:
```
with:
```python
        power = {f.point: q for f, q in zip(self.logged, logs, strict=True)}

        def put(f: Factor) -> Factor:
            return Factor(f.alpha, f.at, power[f.point], odd=f.odd, unit=f.unit, lift=f.lift) if f.logs else f

        earlier = [Earlier(put(e.factor), e.sides, e.stencil, e.k, [put(f) for f in e.lifted]) for e in self.earlier]
        outside, lifted = [put(f) for f in self.outside], [put(f) for f in self.lifted]
        return Problem(put(self.factor), self.theta, self.sides, earlier, outside, lifted=lifted)

    @property
    def kind(self) -> str:
        """universal, outside (outside points or complex points only), boundary (a grid end after earlier sites) or
        later."""
        if not self.earlier:
            return "outside" if self.outside or self.lifted else "universal"
        if self.factor.trivial and len(self.sides) == 1 and not self.outside and not self.lifted:
```

In `src/openconv/weights/problem.py`, replace:
```python
            product = merge([e.factor for e in self.earlier])
            return ("boundary", str(self.theta), self.sides, tuple(f.canon() for f in product))
        earlier = tuple((e.factor.canon(), e.sides, e.stencil, e.k) for e in self.earlier)
        outside = tuple(f.canon() for f in self.outside)
        return (self.kind, self.factor.canon(), str(self.theta), self.sides, earlier, outside)
```
with:
```python
            return ("boundary", str(self.theta), self.sides, tuple(f.canon() for f in self.product))
        earlier = tuple(e.canon() for e in self.earlier)
        outside = tuple(f.canon() for f in self.outside)
        out = (self.kind, self.factor.canon(), str(self.theta), self.sides, earlier, outside)
        return (*out, tuple(f.canon() for f in self.lifted)) if self.lifted else out
```

In `src/openconv/weights/routes.py`, replace:
```python
from fractions import Fraction
```
with:
```python
from dataclasses import replace
from fractions import Fraction
from itertools import pairwise
```

In `src/openconv/weights/routes.py`, replace:
```python
SERIES_GAP = 30  # the large-gap series serves when every other point is at least this many steps away
SERIES_TERMS = 200
MIN_TERMS = 4
```
with:
```python
SERIES_GAP = 30  # the large-gap series serves when every other point lies on the axis at least this many steps away
SERIES_TERMS = 200
MIN_TERMS = 4
EM_GAP = 20  # the Euler-Maclaurin route sums about 2 dps / 5 steps past every point, which costs extra_digits of that
```

In `src/openconv/weights/routes.py`, replace:
```python
        d = x - num(f.at)
        if d == 0:
```
with:
```python
        d = x - num(f.at)
        if f.lift:
            r2 = d * d + num(f.lift) ** 2
            v *= r2 ** (num(f.alpha) / 2)
            if f.logs:
                v *= (CTX.log(r2) / 2 - CTX.log(num(f.unit))) ** f.logs
            continue
        if d == 0:
```

In `src/openconv/weights/routes.py`, replace:
```python
def product(a: Sequence[Mp], b: Sequence[Mp]) -> list[Mp]:
    """The first SERIES_TERMS coefficients of the product of two power series."""
    return [CTX.fsum(a[i] * b[r - i] for i in range(r + 1)) for r in range(SERIES_TERMS)]


def expansion(f: Factor, d: Fraction) -> list[Mp]:
    """The Taylor coefficients in x of (x + d)^alpha (log((x + d) / unit))^logs / d^alpha, d > 0."""
    dd, al = num(d), num(f.alpha)
    c = [CTX.binomial(al, r) for r in range(SERIES_TERMS)]
    if f.logs:
        log = [CTX.log(dd / num(f.unit))] + [CTX.mpf((-1) ** (r + 1)) / r for r in range(1, SERIES_TERMS)]
        for _ in range(f.logs):
            c = product(c, log)
    return [x / dd**r for r, x in enumerate(c)]
```
with:
```python
def product(a: Sequence[Mp], b: Sequence[Mp], count: int = SERIES_TERMS) -> list[Mp]:
    """The first count coefficients of the product of two power series."""
    return [CTX.fsum(a[i] * b[r - i] for i in range(r + 1)) for r in range(count)]


def size(f: Factor, d: Mp) -> Mp:
    """|d + i lift|^alpha: the factor at the distance d from its point, without its logs."""
    return (d * d + num(f.lift) ** 2) ** (num(f.alpha) / 2)


def expansion(f: Factor, d: Mp, count: int = SERIES_TERMS) -> list[Mp]:
    """The Taylor coefficients in x of |x + d + i lift|^alpha (log(|x + d + i lift| / unit))^logs / |d + i lift|^alpha,
    d > 0 on the axis: binomials there, off it Gegenbauer polynomials C_r^(-alpha/2)(cos phi), phi = arg(d + i lift)."""
    dd, al = d, num(f.alpha)
    rho = CTX.hypot(dd, num(f.lift))
    if not f.lift:
        c = [CTX.binomial(al, r) for r in range(count)]
        log = [CTX.mpf((-1) ** (r + 1)) / r for r in range(1, count)]
    else:
        cos, mu, phi = dd / rho, -al / 2, CTX.atan2(num(f.lift), dd)
        c = [CTX.one, -2 * mu * cos]
        for r in range(2, count):
            c.append(-(2 * cos * (r + mu - 1) * c[r - 1] + (r + 2 * mu - 2) * c[r - 2]) / r)
        log = [(-1) ** (r + 1) * CTX.cos(r * phi) / r for r in range(1, count)]
    log = [CTX.log(rho / num(f.unit)), *log]
    for _ in range(f.logs):
        c = product(c, log, count)
    return [x / rho**r for r, x in enumerate(c[:count])]
```

In `src/openconv/weights/routes.py`, replace:
```python
        c = product(c, expansion(f, d))
        scale *= num(d) ** num(f.alpha)
```
with:
```python
        c = product(c, expansion(f, num(d)))
        scale *= size(f, num(d))
```

In `src/openconv/weights/routes.py`, replace:
```python
def side(origin: Fraction, s: int, a: Fraction, own: Factor, others: Sequence[Factor]) -> list[Mp]:
    """Z_m, m < COUNT, of one side: reg[sum - integral] of W(xi) xi^m over xi = origin + s x, x >= 0, nodes x = a + i.

    own is the factor at origin, and the others lie behind it: s (origin - at) > 0.
    """
    far = [(s * (origin - f.at), f) for f in others]
    if any(d <= 0 for d, _ in far):
```
with:
```python
def quad(f: Callable[[Mp], tuple[Mp, Mp]], points: Sequence[Mp], count: int = COUNT) -> list[Mp]:
    """int y x^l dv, l < count, over the intervals between points, for (x, y) = f(v): tanh-sinh on nodes all l share.

    An interval stops at the degree where mpmath's error estimate is below eps of int |y x^l| for every l.
    """
    rule, prec = CTX._tanh_sinh, CTX.prec  # noqa: SLF001
    total = [CTX.zero] * count
    with CTX.extraprec(20):
        for lo, hi in pairwise(points):
            half, mid = (hi - lo) / 2, (hi + lo) / 2
            raw, mass, results = [CTX.zero] * count, [CTX.zero] * count, []
            for degree in range(1, rule.guess_degree(prec) + 3):
                for t, w in rule.get_nodes(-1, 1, degree, prec):
                    x, y = f(mid + half * t)
                    y *= w
                    for i in range(count):
                        raw[i] += y
                        mass[i] += abs(y)
                        y *= x
                step = CTX.ldexp(half, -degree)
                results.append([step * r for r in raw])
                if degree > 2 and all(converged(results, i, step * mass[i]) for i in range(count)):  # noqa: PLR2004
                    break
            total = [a + b for a, b in zip(total, results[-1], strict=True)]
    return [+x for x in total]


def converged(results: list[list[Mp]], i: int, size: Mp) -> bool:
    """mpmath's estimate from the last three degrees, relative to size."""
    d1, d2 = (abs(results[-1][i] - results[j][i]) for j in (-2, -3))
    if d1 <= CTX.eps * size:
        return True
    if not d2:
        return False
    e1, e2 = CTX.log10(d1 / size), CTX.log10(d2 / size)
    return min(0, max(e1 * e1 / e2, 2 * e1)) <= CTX.log10(CTX.eps)


def head(own: Factor, rest: Sequence[Factor], end: Mp, sgn: int) -> list[Mp]:
    """int_0^end W x^l, l < COUNT, for W = sgn own rest, own at 0 and the rest behind it or off the axis.

    One factor off the axis alone takes its closed form; else tanh-sinh, with the intervals graded towards the points
    off the axis, and x = v^q or the finite part at alpha = -1 near 0 as in abel_plana.
    """
    if own.trivial and len(rest) == 1 and rest[0].lift and not rest[0].logs:
        return [sgn * x for x in lifted_integral(rest[0], end)]
    cuts = {CTX.zero, end}
    for f in (f for f in rest if f.lift):
        c, lam = num(f.at), num(f.lift)
        cuts |= {c} | {c + sg * lam * 10**i for i in range(int(CTX.log10(end / lam)) + 2) for sg in (1, -1)}
    points = sorted(x for x in cuts if 0 <= x <= end)

    def g(x: Mp) -> Mp:
        return sgn * value(rest, x)

    if own.trivial:
        return quad(lambda x: (x, g(x)), points)
    first, al, logs, unit = points[1], num(own.alpha), own.logs, CTX.log(num(own.unit))
    tail = quad(lambda x: (x, g(x) * x**al * (CTX.log(x) - unit) ** logs), points[1:])
    if own.alpha == -1:
        g0 = g(CTX.zero)
        near = [g0 * (CTX.log(first) - unit) ** (logs + 1) / (logs + 1)]
        near[0] += CTX.quad(lambda x: (CTX.log(x) - unit) ** logs * (g(x) - g0) / x, [0, first])
        near += quad(lambda x: (x, g(x) * (CTX.log(x) - unit) ** logs), [CTX.zero, first], COUNT - 1)
    else:
        q = 1 / (1 + min(al, 0))
        near = quad(
            lambda v: (v**q, q * v ** (q * (1 + al) - 1) * g(v**q) * (q * CTX.log(v) - unit) ** logs),
            [0, first ** (1 / q)],
        )
    return [a + b for a, b in zip(near, tail, strict=True)]


def lifted_integral(f: Factor, end: Mp) -> list[Mp]:
    """int_0^end x^l ((x - c)^2 + lam^2)^(alpha/2), l < COUNT: hypergeometric functions, then a recurrence in l."""
    c, lam, al = num(f.at), num(f.lift), num(f.alpha)

    def moments(b: Mp) -> list[Mp]:
        """int_0^b v^l (v^2 + lam^2)^(alpha/2), l < COUNT; the recurrence only where |b| > lam, where it is stable."""
        if not b:
            return [CTX.zero] * COUNT

        def direct(i: int) -> Mp:
            return (
                b ** (i + 1)
                / (i + 1)
                * lam**al
                * CTX.hyp2f1((i + 1) / CTX.mpf(2), -al / 2, (i + 3) / CTX.mpf(2), -((b / lam) ** 2))
            )

        if abs(b) <= lam:
            return [direct(i) for i in range(COUNT)]
        big, out = (b * b + lam * lam) ** (al / 2 + 1), [direct(0), direct(1)]
        for i in range(2, COUNT):
            k = i + al + 1
            out.append(direct(i) if k == 0 else (b ** (i - 1) * big - (i - 1) * lam**2 * out[i - 2]) / k)
        return out

    top, bottom = moments(end - c), moments(-c)
    return [CTX.fsum(math.comb(m, i) * c ** (m - i) * (top[i] - bottom[i]) for i in range(m + 1)) for m in range(COUNT)]


def euler_maclaurin(own: Factor, far: Sequence[tuple[Fraction, Factor]], a: Fraction, sgn: int) -> list[Mp]:
    """T_l, l < COUNT, of sgn x^alpha (log x)^logs prod F_d(x) x^l over the nodes x = a + i: the nodes up to X, the
    Euler-Maclaurin series beyond, less the integral up to X. X lies far enough from every point for 10^-dps."""
    own = replace(own, at=Fraction(0), odd=False)
    rest = [replace(f, at=-d, odd=False) for d, f in far if not f.trivial]
    local = rest if own.trivial else [own, *rest]
    reach = CTX.dps * math.log(10) / (2 * math.pi) + 2
    start = max([0 if own.trivial else reach] + [reach + float(f.at) for f in rest if f.lift])
    nodes = max(0, math.ceil(start - a))
    x0 = num(a + nodes)
    rho = min(CTX.hypot(x0 - num(f.at), num(f.lift)) for f in local)
    terms = int(math.pi * min(float(rho), reach)) + 1  # past reach the terms fall below eps sooner
    w = [CTX.mpf(sgn)] + [CTX.zero] * (2 * terms + COUNT)
    for f in local:
        w = product(w, [size(f, x0 - num(f.at)) * x for x in expansion(f, x0 - num(f.at), len(w))], len(w))
    bernoulli = [CTX.bernoulli(2 * k) / (2 * k) for k in range(1, terms + 1)]
    tol = CTX.eps * max(abs(w[0]), 1)
    tail = []
    for i in range(COUNT):
        total, last = w[0] / 2 if i == 0 else CTX.zero, CTX.inf
        for k in range(max(1, (i + 2) // 2), terms + 1):
            t = bernoulli[k - 1] * w[2 * k - 1 - i]
            total -= t
            if max(abs(t), last) < tol:
                break
            last = abs(t)
        tail.append(total)
    out = [CTX.fsum(math.comb(m, i) * x0 ** (m - i) * tail[i] for i in range(m + 1)) for m in range(COUNT)]
    for j in range(nodes):
        x = num(a + j)
        y = sgn * value(local, x)
        for m in range(COUNT):
            out[m] += y
            y *= x
    return [p - q for p, q in zip(out, head(own, rest, x0, sgn), strict=True)]


def side(origin: Fraction, s: int, a: Fraction, own: Factor, others: Sequence[Factor]) -> list[Mp]:
    """Z_m, m < COUNT, of one side: reg[sum - integral] of W(xi) xi^m over xi = origin + s x, x >= 0, nodes x = a + i.

    own is the factor at origin, and the others lie behind it, s (origin - at) > 0, or off the axis anywhere.
    """
    far = [(s * (origin - f.at), f) for f in others]
    if any(d <= 0 for d, f in far if not f.lift):
```

In `src/openconv/weights/routes.py`, replace:
```python
    if min(d for d, _ in far) >= SERIES_GAP:
        t = series(own, far, a, sgn)
        return shifted([s**i * x for i, x in enumerate(t)], origin)
```
with:
```python
    if min(d for d, _ in far) >= SERIES_GAP and not any(f.lift for _, f in far):
        t = series(own, far, a, sgn)
        return shifted([s**i * x for i, x in enumerate(t)], origin)
    if any(f.lift for _, f in far):
        ahead = max(0, *(-d for d, f in far if f.lift))  # the sums run past the points ahead
        with CTX.extradps(extra_digits(math.ceil(ahead) + EM_GAP)):
            t = euler_maclaurin(own, far, a, sgn)
        return shifted([s**i * +x for i, x in enumerate(t)], origin)
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_problem.py tests/weights/test_routes.py`
Expected: `68 passed, 15 deselected`, in about 27 s.

- [ ] **Step 7: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `896 passed, 45 deselected`, in about 519 s.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights/kinds.py src/openconv/weights/problem.py src/openconv/weights/routes.py tests/weights/test_problem.py tests/weights/test_routes.py
git commit -q -m "feat(weights): complex points as factors lifted off the axis"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 2: The fold at grid ends after far complex points

**Files:**
- Modify: `src/openconv/weights/tables.py`
- Test: `tests/weights/test_rows.py`

**Interfaces:**
- Consumes, from Task 1: `Problem.product`, `Factor.lift`, and in `openconv.weights.routes`, `product(a, b, count)`, `expansion(f, d, count)` and `size`. From M4a: `hurwitz`, `first_node`, `value` and `num` of `openconv.weights.routes`; `solve` of `openconv.weights.solve`; in `openconv.weights.tables`, `far_points`, `needed`, `by_rows`, `by_powers`, `powers` and `weights`.
- Produces, in `openconv.weights.tables`:
  - `FOLD_GAP` ($12$) and `FOLD_TERMS` ($40$);
  - `folds(problem) -> bool`: whether a grid end folds, that is, a "boundary" problem whose product holds a pair, with every earlier point behind the end and at least `FOLD_GAP` steps from it;
  - `bases(theta, s, stencil, k) -> list[list[Mp]]`: the weights of each term of the series, cached in `_BASES`, with the last set for the end's node alone;
  - `fold(problem, stencil, k) -> list[Mp]`: the folded weights;
  - `far_points` gives no far points for problems with lifted factors, so they take no rows; `needed` leaves out the problems that fold, and `by_powers` folds them.

**Decisions.**
- With one gap per output, the Euler-Maclaurin route at a grid end costs 33 to 37 ms per gap. The fold costs 1 to 4 ms per output and end, and needs no moments.
- The fold expands each factor at the end in `FOLD_TERMS` terms and multiplies the series. Each term gets its weights from Hurwitz $\zeta$, as in `routes.series`. The terms fall like $(m + r)!/(2\pi\rho)^{m + r}$: $2 \times 10^{-21}$ of the weights at $\rho = 12$ and $k = 19$.
- Measured: the folded weights agree with the solved ones to $10^{-20}$ relative to the largest weight for $k \le 19$.
- The last set of `bases` is $-1$ at $m = 0$, the end's node alone. At $\theta = 0$ the fold adds $W$ at the end times it.
- Complex points take no rows in $1/n$: before this task the rows of an end 12 steps after a pair left the pair out, off by $0.15$ of the largest weight.

- [ ] **Step 1: Write the failing tests**

In `tests/weights/test_rows.py`, replace:
```python
"""Weights interpolated in 1/n from the rows against weights solved at n (spec Section 9.3)."""

from fractions import Fraction

import pytest

from openconv.weights import Earlier, Factor, Problem, cache, moments, prefetch, solve, tables, weights
```
with:
```python
"""Weights interpolated in 1/n from the rows, and folded at a grid end after far complex points, against weights solved
from the moments (spec Section 9.3)."""

from dataclasses import replace
from fractions import Fraction

import pytest

from openconv.weights import Earlier, Factor, Problem, cache, compute, moments, prefetch, solve, tables, weights
```

In `tests/weights/test_rows.py`, replace:
```python
    weights(problem, s_plus(6))
```
with:
```python
    weights(problem, s_plus(6))


def after(theta, *factors, side=1):
    """A grid end summing on side after a complex site at each lifted factor and a data site at each other one, the
    factors given at their distance from the end."""

    def site(f):
        f = replace(f, at=side * f.at)
        return Earlier(Factor(0, f.at), (1, -1), s_plus(6), lifted=[f]) if f.lift else Earlier(f, (1, -1), s_plus(6))

    return Problem(Factor(0), theta, (side,), [site(f) for f in factors])


FOLDED = {
    "Lorentzian at the fold gap": after(0, Factor(-2, 12, lift=Fraction(1, 10**4))),
    "soft Coulomb": after(HALF, Factor(-1, 15, lift=1)),
    "logs": after(HALF, Factor(-1, 13, logs=2, lift=HALF)),
    "with a data site": after(HALF, Factor(-2, 20, lift=2), Factor(-HALF, 14)),
    "right end": after(0, Factor(-2, 12, lift=Fraction(1, 3)), side=-1),
}


@pytest.mark.parametrize("problem", FOLDED.values(), ids=FOLDED.keys())
def test_a_grid_end_after_far_complex_points_folds_their_series(problem):
    """The Taylor series of the earlier factors summed term by term beyond the end, against the moments (spec 9.3)."""
    z = compute(problem)
    for k in (1, 2, 6, 10, 19):
        stencil = tuple(range(k)) if problem.sides == (1,) else tuple(range(1 - k, 1))
        direct = solve(z, stencil, problem.theta, k)
        got = tables.fold(problem, stencil, k)
        assert max(abs(a - b) for a, b in zip(got, direct, strict=True)) / max(abs(d) for d in direct) < 1e-20


def test_a_grid_end_that_folds_needs_no_moments(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})

    def fail(p):
        raise AssertionError(f"computed: {p}")

    monkeypatch.setattr(cache, "work", fail)
    problem = FOLDED["Lorentzian at the fold gap"]
    assert needed(problem) == []
    weights(problem, range(6))


def test_complex_points_take_no_rows():
    """A real point beyond 31 steps leaves the moments of a site with complex points to its own problem."""
    problem = Problem(Factor(-HALF), HALF, (1,), outside=(Factor(-HALF, -40),), lifted=(Factor(-2, -HALF, lift=1),))
    got = by_powers(problem, tuple(s_plus(6)), 6)[()]
    direct = solve(compute(problem), s_plus(6), HALF, 6)
    assert max(abs(a - b) for a, b in zip(got, direct, strict=True)) / max(abs(d) for d in direct) < 1e-30
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/weights/test_rows.py`
Expected: `7 failed, 11 passed, 8 deselected`:
- the 5 cases of `test_a_grid_end_after_far_complex_points_folds_their_series` fail with `AttributeError: module 'openconv.weights.tables' has no attribute 'fold'`;
- `test_a_grid_end_that_folds_needs_no_moments` fails with `assert [Problem(...)] == []`;
- `test_complex_points_take_no_rows` fails with `AssertionError: assert (mpf('0.00997...') / mpf('0.06657...')) < 1e-30`.

- [ ] **Step 3: Fold the series at grid ends**

In `src/openconv/weights/tables.py`, replace:
```python
"""Weights of a local problem (spec Section 9.3): solved from its moments, or from rows in 1/n beyond 31 steps."""
```
with:
```python
"""Weights of a local problem (spec Section 9.3): solved from its moments, from rows in 1/n beyond 31 steps, or at a
grid end after far complex points from a folded series."""
```

In `src/openconv/weights/tables.py`, replace:
```python
from typing import TYPE_CHECKING

import numpy as np

from openconv.weights.cache import moments
from openconv.weights.problem import Earlier, Factor, Problem
from openconv.weights.routes import CTX, Mp, num, value
```
with:
```python
from functools import partial, reduce
from typing import TYPE_CHECKING

import numpy as np

from openconv.weights import routes
from openconv.weights.cache import moments
from openconv.weights.problem import Earlier, Factor, Problem
from openconv.weights.routes import CTX, Mp, expansion, first_node, hurwitz, num, size, value
```

In `src/openconv/weights/tables.py`, replace:
```python
_ROWS: dict[tuple[str, tuple[int, ...], int], list[list[Mp]]] = {}


def far_points(problem: Problem) -> tuple[Factor, ...]:
    """The points that set the gap of a problem with rows: outside points, or the one earlier site of a grid end."""
```
with:
```python
FOLD_GAP = 12  # a grid end whose earlier points all lie this many steps behind it or more folds their series
FOLD_TERMS = 40  # the terms fall like (m + r)! / (2 pi rho)^(m + r): 2e-21 of the weights at rho = 12, k = 19
_ROWS: dict[tuple[str, tuple[int, ...], int], list[list[Mp]]] = {}
_BASES: dict[tuple[Fraction, int, tuple[int, ...], int], list[list[Mp]]] = {}


def far_points(problem: Problem) -> tuple[Factor, ...]:
    """The points that set the gap of a problem with rows: outside points, or the one earlier site of a grid end.

    Complex points have no rows.
    """
    if any(f.lift for f in (*problem.outside, *problem.lifted, *problem.product)):
        return ()
```

In `src/openconv/weights/tables.py`, replace:
```python
    return [size * CTX.fsum(c * r[j] for c, r in zip(basis, rows, strict=True)) for j in range(len(stencil))]


def powers(problem: Problem) -> list[tuple[int, ...]]:
```
with:
```python
    return [size * CTX.fsum(c * r[j] for c, r in zip(basis, rows, strict=True)) for j in range(len(stencil))]


def folds(problem: Problem) -> bool:
    """Whether a grid end after complex points takes the folded series: its earlier points all lie behind it, at
    least FOLD_GAP steps away."""
    if problem.kind != "boundary" or not any(f.lift for f in problem.product):
        return False
    s = -problem.sides[0]
    return all(-s * f.at > 0 and math.hypot(-s * f.at, f.lift) >= FOLD_GAP for f in problem.product)


def bases(theta: Fraction, s: int, stencil: tuple[int, ...], k: int) -> list[list[Mp]]:
    """The weights of the moments s^m zeta(-m - r, a), r < FOLD_TERMS, the sums of x^r beyond a grid end, and last
    those of -1 at m = 0 alone, the end's node."""
    key = (theta, s, stencil, k)
    if key not in _BASES:
        zeta = [hurwitz(CTX.mpf(-j), num(first_node(theta, s)), 0) for j in range(k + FOLD_TERMS)]
        sets = [[s**m * zeta[m + r] for m in range(k)] for r in range(FOLD_TERMS)]
        _BASES[key] = [solve(z, stencil, theta, k) for z in [*sets, [-CTX.one] + [CTX.zero] * (k - 1)]]
    return _BASES[key]


def fold(problem: Problem, stencil: tuple[int, ...], k: int) -> list[Mp]:
    """The weights of a grid end that folds: the Taylor series of the earlier factors at the end, summed term by term
    beyond it as in routes.series, with the weights of each term from bases()."""
    s = -problem.sides[0]
    far = [(f, num(-s * f.at)) for f in problem.product]
    terms = reduce(partial(routes.product, count=FOLD_TERMS), (expansion(f, d, FOLD_TERMS) for f, d in far))
    c = -(s ** sum(f.odd for f in problem.product)) * math.prod(size(f, d) for f, d in far)
    *by_term, node = bases(problem.theta, s, stencil, k)
    out = [c * CTX.fsum(t * b[j] for t, b in zip(terms, by_term, strict=True)) for j in range(len(stencil))]
    if problem.theta == 0:
        v = value(problem.product, CTX.zero)
        out = [w + v * e for w, e in zip(out, node, strict=True)]
    return out


def powers(problem: Problem) -> list[tuple[int, ...]]:
```

In `src/openconv/weights/tables.py`, replace:
```python
    """The problems whose moments weights() loads: the rows beyond 31 steps, else one per tuple of log powers."""
    out = []
    for q in map(problem.reduced, powers(problem)):
        out += [row(q, Fraction(i, REFERENCE)) for i in range(first_row(q), ROWS)] if by_rows(problem, q) else [q]
```
with:
```python
    """The problems whose moments weights() loads: the rows beyond 31 steps, else one per tuple of log powers that
    does not fold."""
    out = []
    for q in map(problem.reduced, powers(problem)):
        if by_rows(problem, q):
            out += [row(q, Fraction(i, REFERENCE)) for i in range(first_row(q), ROWS)]
        elif not folds(q):
            out.append(q)
```

In `src/openconv/weights/tables.py`, replace:
```python
        out[p] = interpolated(q, stencil, k) if by_rows(problem, q) else solve(moments(q), stencil, problem.theta, k)
```
with:
```python
        if by_rows(problem, q):
            out[p] = interpolated(q, stencil, k)
        else:
            out[p] = fold(q, stencil, k) if folds(q) else solve(moments(q), stencil, problem.theta, k)
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_rows.py`
Expected: `18 passed, 8 deselected`, in about 70 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `903 passed, 45 deselected`, in about 552 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights/tables.py tests/weights/test_rows.py
git commit -q -m "feat(weights): fold the series of far complex points at grid ends"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 3: Sites of complex points at the nearest node

**Files:**
- Modify: `src/openconv/trapezoid.py`
- Test: `tests/test_trapezoid.py`

**Interfaces:**
- Consumes, from Tasks 1 and 2: `Factor(..., lift=...)`, `Problem(..., lifted=...)`, `Earlier(..., lifted=...)` and `tables.weights`. From M4a: in `openconv.trapezoid`, `Place`, `Site`, `Sites` with `locate`, `output`, `place`, `term` and `correct`, `KERNEL`, `DATA`, `KINK` and `END`, and the module functions `grouped` and `product`; `Grid.h` and `Grid.shifted(theta)`.
- Produces, in `openconv.trapezoid`:
  - `type Point = tuple[Fraction, Fraction]`: a position in steps and a lift in steps, 0 for real points.
  - `Place.tau` and `Place.sigma` are complex. `Place.pairs: tuple[Place, ...]`: the complex points whose site the node is. `Place.trivial`: no factor and no pairs. `Place.flat`: the place and its pairs.
  - `Sites.reach`: $R h$ in $t$. `Sites.locate` raises `NotImplementedError` "complex points within reach of a mapped grid arrive in M4c: r = {sigma:.6g} at y = {y:.6g}". It marks pairs as far at order 0 and on mapped grids, and at infinite $t$.
  - `Sites.positions(i) -> dict[Power, Point | None]`. `Sites.output` leaves the anchors out of $T$.
  - `Sites.place(i, x, group, *, kink=False, lift=Fraction(0)) -> Place` and `Sites.correct(i, index, span, places, *, lifted, far)`.
  - `grouped(declared, at) -> tuple[dict[Point, list[Declared]], list[Declared]]`, `product(group, x, *, data=False, lift=Fraction(0)) -> Factor`, `moved(places, x) -> list[Factor]` and `anchor(x, lo, hi) -> int`.

**Decisions.**
- `anchor(x, lo, hi)` is `min(max(ceil(x - 1/2), ceil(lo)), floor(hi))`: the nearest node of the summed range, the lower one on a tie. A pair on the node of a real site joins that site, which takes the lower rank. $T$ leaves the anchor out.
- A pair whose real part lies beyond the range goes into `correct(lifted=...)` and acts as an outside point.
- On Uniform grids every pair is a site (see Spec changes for review, item 2). On mapped grids the reach $R$ stays, and a nearer pair raises the error that names M4c. At order 0 every pair is far.
- The test with $\theta = \tfrac12$ leaves out the output past the grid end. There the end at 0 leaves the pair in $u$ at order $k + 1$: $10^{-13}$ to $1.7 \times 10^{-8}$ of the largest $\lvert \text{exact} \rvert$, before and after Task 6.
- The references are closed forms in mpmath (`cauchy`, `lorentzian` and `log_off_axis`), exact at every lift.
- The `[complex]` case of `test_planner_rejects` moves to `grids.Sinh(r0=0.5, h=0.05, n=30)`, since on Uniform grids a complex point is no longer an error.

- [ ] **Step 1: Write the failing tests**

In `tests/test_trapezoid.py`, replace:
```python
from dataclasses import replace

import mpmath as mp
```
with:
```python
from dataclasses import replace
from functools import partial

import mpmath as mp
```

In `tests/test_trapezoid.py`, replace:
```python
        return float(mp.quad(integrand, breaks))


@pytest.mark.parametrize("theta", [0.0, 0.5])
```
with:
```python
        return float(mp.quad(integrand, breaks))


def cauchy(c, z):
    """int_0^1 p(r) / (r - z) dr for p with coefficients c and z off the axis: (p(r) - p(z)) / (r - z) is a polynomial,
    and p(z) / (r - z) integrates to a log."""
    quotient = [mp.mpf(0)]
    for a in reversed(c):  # Horner's scheme: the quotient's coefficients from the top, then p(z)
        quotient.append(quotient[-1] * z + a)
    *top, pz = quotient[1:]
    return mp.fsum(b / (m + 1) for m, b in enumerate(reversed(top))) + pz * (mp.log(1 - z) - mp.log(-z))


def lorentzian(y, b, c=POLY):
    """int_0^1 p(r) / ((r - y)^2 + b^2) dr = Im cauchy(p, y + i b) / b."""
    with mp.workdps(30):
        return float(mp.im(cauchy(c, mp.mpc(y, b))) / b)


def log_off_axis(y, b):
    """int_0^1 p(r) log|r - y - i b| dr = Re[P(1) log(1 - z) - cauchy(P, z)], by parts with P' = p and P(0) = 0."""
    with mp.workdps(30):
        big, z = [0, *(a / (m + 1) for m, a in enumerate(POLY))], mp.mpc(y, b)
        return float(mp.re(sum(big) * mp.log(1 - z) - cauchy(big, z)))


@pytest.mark.parametrize("theta", [0.0, 0.5])
```

In `tests/test_trapezoid.py`, replace:
```python
        assert abs(got[i] - exact) < 1e-14


def test_data_point_is_a_site_of_every_output():
```
with:
```python
        assert abs(got[i] - exact) < 1e-14


OFF_AXIS = {"lorentzian": (partial(power, -2), lorentzian), "log": (log, log_off_axis)}  # factor and integral


@pytest.mark.parametrize("theta", [0.0, 0.5])
@pytest.mark.parametrize(
    ("kind", "lam"),
    [("lorentzian", 1e-4), ("lorentzian", 0.3), ("lorentzian", 3.0), ("lorentzian", 10.0), ("log", 0.3)],
)
def test_complex_point_is_exact_for_polynomials(kind, lam, theta):
    """The pair y +- i lam h takes a site at the node nearest y, which T leaves out, and the ends hold it at any lam
    (spec 10, steps 5 to 7)."""
    b, (factor, integral) = lam * GRID.h, OFF_AXIS[kind]
    got = apply(planned(Kernel(Term(1.0, factor(at=lambda y: y + 1j * b))), GRID, theta=theta), poly(GRID.r))
    y = GRID.shifted(theta).r
    inside = np.flatnonzero(y <= GRID.r[-1])
    exact = np.array([integral(y[i], b) for i in inside])
    assert np.max(np.abs(got[inside] - exact)) < 1e-13 * np.max(np.abs(exact))


def test_complex_data_point_is_a_site_of_every_output():
    """The data factor at 0.4 +- 0.01 i takes a site at the node 0.4, the ends hold it (spec 8 and 10)."""
    kernel = Kernel(Term(lambda y, r: 1 + (y - r) ** 2))
    got = apply(planned(kernel, GRID, data=Form(power(-2, at=0.4 + 0.01j))), poly(GRID.r, POLY[:3]))
    for i, v in enumerate(GRID.r):
        c = np.polynomial.polynomial.polymul([1 + v**2, -2 * v, 1], POLY[:3])
        exact = lorentzian(0.4, 0.01, c)
        assert abs(got[i] - exact) < 1e-13 * abs(exact)


def test_data_point_is_a_site_of_every_output():
```

In `tests/test_trapezoid.py`, replace:
```python
            GRID,
            {},
            NotImplementedError,
            "complex points within reach arrive in M4",
```
with:
```python
            grids.Sinh(r0=0.5, h=0.05, n=30),
            {},
            NotImplementedError,
            r"complex points within reach of a mapped grid arrive in M4c: r = 0\+0\.01j at y = 0$",
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/test_trapezoid.py`
Expected: `12 failed, 68 passed, 1 deselected`:
- 8 cases of `test_complex_point_is_exact_for_polynomials` (the Lorentzian at the lifts $10^{-4}$, $0.3$ and $3$, and the log at $0.3$, each with $\theta = 0$ and $\tfrac12$) and `test_complex_data_point_is_a_site_of_every_output` fail with `NotImplementedError: complex points within reach arrive in M4: r = 0+5e-06j at y = 0` and the like;
- the 2 cases at the lift $10$ fail their assert, with largest errors $3.07 \times 10^{-6}$ and $2.82 \times 10^{-6}$: the pair 10 steps away lay beyond $R$, in $u$;
- `test_planner_rejects[complex]` fails with `AssertionError: Regex pattern did not match.`

- [ ] **Step 3: Give complex points their sites**

In `src/openconv/trapezoid.py`, replace:
```python
if TYPE_CHECKING:
    from openconv.grids import Grid, Map
```
with:
```python
if TYPE_CHECKING:
    from collections.abc import Sequence

    from openconv.grids import Grid, Map
```

In `src/openconv/trapezoid.py`, replace:
```python
type Declared = tuple[Power, bool]  # a factor, and whether the kernel declares it (else the data form)


@dataclass(frozen=True)
```
with:
```python
type Declared = tuple[Power, bool]  # a factor, and whether the kernel declares it (else the data form)
type Point = tuple[Fraction, Fraction]  # a position in steps and a lift off the axis in steps, 0 for real points


@dataclass(frozen=True)
```

In `src/openconv/trapezoid.py`, replace:
```python
    """Declared points of a term that coincide at an output, or a range end: x in steps, tau in t, sigma in r."""

    x: Fraction
    tau: float
    sigma: float
    factor: Factor  # the product of the factors there, at x
    data: Factor  # the product of the data factors among them
    rank: int
```
with:
```python
    """Declared points of a term that coincide at an output, or a range end: x in steps, tau in t, sigma in r.

    A complex point lies at x = Re tau with its factors lifted off the axis, and its site is the node that holds it.
    """

    x: Fraction
    tau: complex
    sigma: complex
    factor: Factor  # the product of the factors there, at x
    data: Factor  # the product of the data factors among them
    rank: int
    pairs: tuple[Place, ...] = ()  # the complex points whose site this node is
```

In `src/openconv/trapezoid.py`, replace:
```python
        return Factor(f.alpha - d.alpha, self.x, f.logs - d.logs, odd=f.odd != d.odd)

    @property
    def kink(self) -> bool:
        """Whether the kernel's factors here are a polynomial on each side of the point (spec 6.2, rule 5)."""
        return kinked(self.kernel.alpha, self.kernel.logs)
```
with:
```python
        return Factor(f.alpha - d.alpha, self.x, f.logs - d.logs, odd=f.odd != d.odd, lift=f.lift)

    @property
    def kink(self) -> bool:
        """Whether the kernel's factors here are a polynomial on each side of the point (spec 6.2, rule 5)."""
        return not self.factor.lift and kinked(self.kernel.alpha, self.kernel.logs)

    @property
    def trivial(self) -> bool:
        """Whether the place holds no factor: a range end, or a node without complex points."""
        return self.factor.trivial and not self.pairs

    @property
    def flat(self) -> tuple[Place, ...]:
        """The place and the complex points it holds."""
        return (self, *self.pairs)
```

In `src/openconv/trapezoid.py`, replace:
```python
        self.reach = math.log(2 / eps) / (2 * math.pi) * grid.h  # in t: complex points nearer than this need M4
```
with:
```python
        self.reach = math.log(2 / eps) / (2 * math.pi) * grid.h  # in t: on mapped grids, complex points nearer need M4c
```

In `src/openconv/trapezoid.py`, replace:
```python
        """The point in r and in t at every output, and where it is far: off the real axis or at infinite t."""
```
with:
```python
        """The point in r and in t at every output, and where it is far: at infinite t, or off the real axis at order 0
        or on a mapped grid."""
```

In `src/openconv/trapezoid.py`, replace:
```python
        near = lifted & (np.abs(np.imag(tau)) < self.reach)
        if near.any():
            raise NotImplementedError(
                f"complex points within reach arrive in M4: r = {sigma[near][0]:.6g} at y = {y[near][0]:.6g}",
            )
        return sigma, tau, lifted | np.isinf(tau)

    def positions(self, i: int) -> dict[Power, Fraction | None]:
        """The exact positions in steps of the points at output i, and None for far ones (spec 10, step 5)."""
        h, t0 = self.grid.h, self.grid.t0
        known = [i + self.shift]
        out: dict[Power, Fraction | None] = {}
```
with:
```python
        uniform = isinstance(self.grid, Uniform)
        near = lifted & (np.abs(np.imag(tau)) < self.reach)
        if self.order and not uniform and near.any():
            raise NotImplementedError(
                f"complex points within reach of a mapped grid arrive in M4c: r = {sigma[near][0]:.6g} at y ="
                f" {y[near][0]:.6g}",
            )
        return sigma, tau, (lifted & (not self.order or not uniform)) | np.isinf(tau)

    def positions(self, i: int) -> dict[Power, Point | None]:
        """The exact positions in steps of the points at output i with their lifts, and None for far ones (spec 10,
        step 5)."""
        h, t0 = self.grid.h, self.grid.t0
        known = [i + self.shift]
        out: dict[Power, Point | None] = {}
```

In `src/openconv/trapezoid.py`, replace:
```python
            out[power] = at
```
with:
```python
            out[power] = (at, Fraction(abs(float(np.imag(tau[i]))) / h))
```

In `src/openconv/trapezoid.py`, replace:
```python
        left = {0, n - 1} | {int(x) for x in at.values() if x is not None and x.denominator == 1 and 0 <= x < n}
        if x_y.denominator == 1 and x_y < n and any(self.kernel.support_of(t) != "all" for t in self.kernel.terms):
            left.add(int(x_y))
        groups = [grouped(d, at)[0] for d in self.declared]
        kinks = {x for g in groups for x, group in g.items() if kinked(*kernel_power(group))}
```
with:
```python
        real = [x for x, lift in filter(None, at.values()) if not lift]
        left = {0, n - 1} | {int(x) for x in real if x.denominator == 1 and 0 <= x < n}
        if x_y.denominator == 1 and x_y < n and any(self.kernel.support_of(t) != "all" for t in self.kernel.terms):
            left.add(int(x_y))
        groups = [grouped(d, at)[0] for d in self.declared]
        for term, g in zip(self.kernel.terms, groups, strict=True):
            lo, hi = self.span(term, x_y)
            left |= {anchor(x, lo, hi) for x, lift in g if lift and lo <= x <= hi and lo < hi}
        kinks = {x for g in groups for (x, lift), group in g.items() if not lift and kinked(*kernel_power(group))}
```

In `src/openconv/trapezoid.py`, replace:
```python
    def place(self, i: int, x: Fraction, group: list[Declared], *, kink: bool = False) -> Place:
        """The place of the factors in group at x, or a range end if group is empty.
```
with:
```python
    def place(
        self, i: int, x: Fraction, group: list[Declared], *, kink: bool = False, lift: Fraction = Fraction(0)
    ) -> Place:
        """The place of the factors in group at x and lift steps off the axis, or a range end if group is empty.
```

In `src/openconv/trapezoid.py`, replace:
```python
            where, r = float(np.real(tau[i])), float(np.real(sigma[i]))
```
with:
```python
            where, r = (
                (complex(tau[i]), complex(sigma[i])) if lift else (float(np.real(tau[i])), float(np.real(sigma[i])))
            )
```

In `src/openconv/trapezoid.py`, replace:
```python
        place = Place(x, where, r, product(group, x), product(group, x, data=True), DATA)
```
with:
```python
        place = Place(x, where, r, product(group, x, lift=lift), product(group, x, data=True, lift=lift), DATA)
```

In `src/openconv/trapezoid.py`, replace:
```python
        at: dict[Power, Fraction | None],
        kinks: set[Fraction],
        left: set[int],
    ) -> None:
        """The sites of one term at output i, and the left-out nodes where C adds the plain rule (spec 10, step 7)."""
        lo, hi = self.span(self.kernel.terms[index], i + self.shift)
        if lo >= hi:
            return
        groups, far = grouped(self.declared[index], at)
        places = {x: self.place(i, x, group, kink=x in kinks) for x, group in groups.items()}
        if self.skips(i, index, groups, places, (lo, hi)):
            return
```
with:
```python
        at: dict[Power, Point | None],
        kinks: set[Fraction],
        left: set[int],
    ) -> None:
        """The sites of one term at output i, and the left-out nodes where C adds the plain rule (spec 10, step 7).

        A complex point in the range takes the node nearest Re tau as its site, which T leaves out (spec 10, step 5).
        """
        lo, hi = self.span(self.kernel.terms[index], i + self.shift)
        if lo >= hi:
            return
        groups, far = grouped(self.declared[index], at)
        real = {x: group for (x, lift), group in groups.items() if not lift}
        places = {x: self.place(i, x, group, kink=x in kinks) for x, group in real.items()}
        if self.skips(i, index, real, places, (lo, hi)):
            return
        pairs = [self.place(i, x, group, lift=lift) for (x, lift), group in groups.items() if lift]
        outer: list[Place] = []
        for pair in (p for p in pairs if not p.factor.trivial):
            if not lo <= pair.x <= hi:
                outer.append(pair)
                continue
            j = Fraction(anchor(pair.x, lo, hi))
            host = places[j] if j in places else self.place(i, j, [])
            places[j] = replace(host, rank=min(host.rank, pair.rank), pairs=(*host.pairs, pair))
```

In `src/openconv/trapezoid.py`, replace:
```python
            self.correct(i, index, (lo, hi), places, tuple(far))

    def correct(
```
with:
```python
            self.correct(i, index, (lo, hi), places, lifted=tuple(outer), far=tuple(far))

    def correct(  # noqa: PLR0913
```

In `src/openconv/trapezoid.py`, replace:
```python
        far: tuple[Declared, ...],
    ) -> None:
        """The sites of one term in the order of spec 9.1, each with its problem, stencil and split of the factors."""
        lo, hi = span
        inner = [p for x, p in places.items() if lo <= x <= hi]
        inner += [self.place(i, x, []) for x in span if x not in places]
        outer = [p for x, p in places.items() if not lo <= x <= hi]
```
with:
```python
        *,
        lifted: tuple[Place, ...],
        far: tuple[Declared, ...],
    ) -> None:
        """The sites of one term in the order of spec 9.1, each with its problem, stencil and split of the factors.

        lifted holds the complex points outside the range, which act as outside points.
        """
        lo, hi = span
        inner = [p for x, p in places.items() if lo <= x <= hi]
        inner += [self.place(i, x, []) for x in span if x not in places]
        outer = [p for x, p in places.items() if not lo <= x <= hi] + list(lifted)
        every = [q for p in (*places.values(), *lifted) for q in p.flat]
```

In `src/openconv/trapezoid.py`, replace:
```python
            earlier = [d for d in done if not d[0].factor.trivial]
```
with:
```python
            earlier = [d for d in done if not d[0].trivial]
```

In `src/openconv/trapezoid.py`, replace:
```python
            loose = [q for q in outer if q not in held] + [q for q in ordered[number + 1 :] if not q.factor.trivial]
```
with:
```python
            loose = [q for q in outer if q not in held] + [q for q in ordered[number + 1 :] if not q.trivial]
```

In `src/openconv/trapezoid.py`, replace:
```python
                pairs = (*(d[0] for d in earlier), *held)
                kept = {q: replace(q, factor=q.data) for q in pairs if q.kink and not hull[0] <= q.x <= hull[1]}
                earlier = [(kept.get(q, q), s, o) for q, s, o in earlier if not kept.get(q, q).factor.trivial]
                held = [kept.get(q, q) for q in held if not kept.get(q, q).factor.trivial]
                loose += [replace(q, factor=q.kernel, data=Factor(0, q.x)) for q in kept]
            before = [Earlier(q.factor.moved(place.x), s, o) for q, s, o in earlier]
            own = place.factor.moved(place.x)
            problem = Problem(own, (-place.x) % 1, on, before, [q.factor.moved(place.x) for q in held])
```
with:
```python
                taken = (*(d[0] for d in earlier), *held)
                kept = {q: replace(q, factor=q.data) for q in taken if q.kink and not hull[0] <= q.x <= hull[1]}
                earlier = [(kept.get(q, q), s, o) for q, s, o in earlier if not kept.get(q, q).trivial]
                held = [kept.get(q, q) for q in held if not kept.get(q, q).trivial]
                loose += [replace(q, factor=q.kernel, data=Factor(0, q.x), pairs=()) for q in kept]
            before = [Earlier(q.factor.moved(place.x), s, o, lifted=moved(q.pairs, place.x)) for q, s, o in earlier]
            own, pairs = place.factor.moved(place.x), moved(place.pairs, place.x)
            problem = Problem(own, (-place.x) % 1, on, before, moved(held, place.x), lifted=pairs)
```

In `src/openconv/trapezoid.py`, replace:
```python
            mine = (place, *(q for q, _, _ in earlier), *held)
            data = [q.power(q.data) for q in places.values() if q not in (*mine, *kept) and not q.data.trivial]
            data += [p for p, kernel in far if not kernel]
            loose_powers = (*(q.power() for q in loose), *(p for p, _ in far))
            self.sites.append(Site(i, index, problem, base, offsets, mine, loose_powers, tuple(data)))
        for q, (a, b) in [*((q, hull) for q in crossed for hull in hulls), *into]:
            kink = kinked(q.factor.alpha, q.factor.logs)
```
with:
```python
            mine = (*place.flat, *(p for q, _, _ in earlier for p in q.flat), *held)
            data = [q.power(q.data) for q in every if q not in (*mine, *kept) and not q.data.trivial]
            data += [p for p, kernel in far if not kernel]
            loose_powers = (*(p.power() for q in loose for p in q.flat if not p.factor.trivial), *(p for p, _ in far))
            self.sites.append(Site(i, index, problem, base, offsets, mine, loose_powers, tuple(data)))
        for q, (a, b) in [*((q, hull) for q in crossed for hull in hulls), *into]:
            kink = not q.factor.lift and kinked(q.factor.alpha, q.factor.logs)
```

In `src/openconv/trapezoid.py`, replace:
```python
                        if not kinked(q.factor.alpha, q.factor.logs):
```
with:
```python
                        if q.factor.lift or not kinked(q.factor.alpha, q.factor.logs):
```

In `src/openconv/trapezoid.py`, replace:
```python
            if not place.factor.trivial:
```
with:
```python
            if not place.trivial:
```

In `src/openconv/trapezoid.py`, replace:
```python
        tau = {q.x: q.tau for q in site.held}
        ell = [
            np.log(self.grid.h * self.grid.map.ratio(t, np.array(tau[site.held[0].x + f.at])))
```
with:
```python
        tau = {(q.x, q.factor.lift): q.tau for q in site.held}
        ell = [
            np.log(self.grid.h * self.grid.map.ratio(t, np.array(tau[site.held[0].x + f.at, f.lift])))
```

In `src/openconv/trapezoid.py`, replace:
```python
    at: dict[Power, Fraction | None],
) -> tuple[dict[Fraction, list[Declared]], list[Declared]]:
    """The factors of a term by their position in steps, and the far ones."""
    groups: dict[Fraction, list[Declared]] = {}
```
with:
```python
    at: dict[Power, Point | None],
) -> tuple[dict[Point, list[Declared]], list[Declared]]:
    """The factors of a term by their position in steps and lift, and the far ones."""
    groups: dict[Point, list[Declared]] = {}
```

In `src/openconv/trapezoid.py`, replace:
```python
def product(group: list[Declared], x: Fraction, *, data: bool = False) -> Factor:
    """The factors of group multiplied, as one factor at x, or only the data factors."""
    group = [(p, kernel) for p, kernel in group if not (data and kernel)]
    alpha = sum((Fraction(p.alpha) for p, _ in group), Fraction(0))
    odd = sum(p.odd for p, _ in group) % 2 == 1
    return Factor(alpha, x, sum(p.logs for p, _ in group), odd=odd)
```
with:
```python
def product(group: list[Declared], x: Fraction, *, data: bool = False, lift: Fraction = Fraction(0)) -> Factor:
    """The factors of group multiplied, as one factor at x and lift steps off the axis, or only the data factors."""
    group = [(p, kernel) for p, kernel in group if not (data and kernel)]
    alpha = sum((Fraction(p.alpha) for p, _ in group), Fraction(0))
    odd = sum(p.odd for p, _ in group) % 2 == 1
    return Factor(alpha, x, sum(p.logs for p, _ in group), odd=odd, lift=lift)


def moved(places: Sequence[Place], x: Fraction) -> list[Factor]:
    """The factors of the places with xi measured from x."""
    return [q.factor.moved(x) for q in places]


def anchor(x: Fraction, lo: Fraction, hi: Fraction) -> int:
    """The node nearest x in the range from lo to hi, the site of a complex point at Re tau = x (spec 10, step 5)."""
    return min(max(math.ceil(x - Fraction(1, 2)), math.ceil(lo)), math.floor(hi))
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py`
Expected: `80 passed, 1 deselected`, in about 120 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `914 passed, 45 deselected`, in about 473 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/trapezoid.py tests/test_trapezoid.py
git commit -q -m "feat(trapezoid): complex points take sites at the nearest node"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 4: Kernels 2 and 3

**Files:**
- Modify: `src/openconv/kernels/__init__.py`, `src/openconv/kernels/builtin.py`
- Test: `tests/test_builtins.py`

**Interfaces:**
- Consumes, from Task 3: complex points in the planner. From M4a: `Kernel`, `Term` and `power(alpha, at, *, odd=False, logs=0)` of `openconv.kernels.terms`; `positive(name, x)` of `openconv.checks`; `prefetch` of `openconv.weights`; in `tests/test_builtins.py`, `line(h)`, `order(coarse, fine)`, `_moments` and `THETAS`.
- Produces, in `openconv.kernels` (and `openconv.kernels.builtin`):
  - `lorentzian(a: float) -> Kernel`: kernel 2, $(a/\pi)$ `power(-2, at=y + 1j*a)` with `difference=True`. It raises `ValueError` "a must be a positive finite number, got {a!r}".
  - `soft_coulomb(eps: float) -> Kernel`: kernel 3, `power(-1, at=y + 1j*eps)` with `difference=True`. It raises `ValueError` "eps must be a positive finite number, got {eps!r}".
- Produces, in `tests/test_builtins.py`: `A`, `LIFTS`, `LIFTED`, `voigt(y, a)`, `soft_coulomb_reference(y, eps)`, `NEAR`, `line_exact(name, y, a)` and `line_error(name, a, h, k, theta)`.

**Decisions.**
- The references: the Faddeeva function (Voigt) for kernel 2, and quadrature in $r = y + \varepsilon \sinh v$ on $[-10, 10]$ for kernel 3. Both agree with quadrature in pieces to $10^{-31}$.
- Measured at $a = \varepsilon = 10^{-4}$: the orders are $1.99$ to $2.17$, $5.95$ to $6.15$ and $9.87$ to $10.05$ for $k = 2$, $6$ and $10$. The Lorentzian with $\theta = 0$ gives $1.00$, $4.98$ and $8.88$, order $k - 1$ as criterion 3 allows.
- From $10^{-4}$ to $10$ steps from the axis at $h = 1/16$ the errors are at most $9.7 \times 10^{-4}$, $5.4 \times 10^{-8}$ and $8.3 \times 10^{-12}$ for $k = 2$, $6$ and $10$, and $4.4 \times 10^{-16}$ at 10 steps. `LIFTED` holds the bounds of Section 14: 5 times the largest error, rounded up to a power of ten.
- A plan takes 0.5 to 0.9 s at $h = 1/16$ and 1 to 2 s at $1/32$. `_moments` prefetches the moments of the new plans, and the new tests add about 38 s.

- [ ] **Step 1: Write the failing tests**

In `tests/test_builtins.py`, replace:
```python
"""The built-in kernels 1 and 4 to 11 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""

import math
```
with:
```python
"""The built-in kernels 1 to 11 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""

import functools
import math
```

In `tests/test_builtins.py`, replace:
```python
THETAS = (0.0, 0.5)


@dataclass(frozen=True)
```
with:
```python
THETAS = (0.0, 0.5)
A = 1e-4  # a and eps of kernels 2 and 3 where their orders are measured: below both steps, so near the axis
LIFTS = (1e-4, 1.0, 10.0)  # the distances of the complex points from the axis in steps, at the step 1/16
# the error bounds at the lifts 1e-4 and 1 for each k and theta: 5 times the largest error, rounded up to a power of ten
LIFTED = {(2, 0.0): 1e-3, (2, 0.5): 1e-2, (6, 0.0): 1e-8, (6, 0.5): 1e-6, (10, 0.0): 1e-12, (10, 0.5): 1e-10}


@dataclass(frozen=True)
```

In `tests/test_builtins.py`, replace:
```python
}


def uniform(case, h):
```
with:
```python
}


def voigt(y, a):
    """The integral of a / (pi ((y - r)^2 + a^2)) exp(-r^2) over the line: the real part of the Faddeeva function."""
    z = mp.mpc(y, a)
    return mp.re(mp.exp(-z * z) * mp.erfc(-1j * z))


def soft_coulomb_reference(y, eps):
    """The integral of ((y - r)^2 + eps^2)^(-1/2) exp(-r^2) over r from -10 to 10, with r = y + eps sinh(v)."""
    ends = [mp.asinh((-10 - y) / eps), mp.asinh(-y / eps), mp.asinh((10 - y) / eps)]
    return mp.quad(lambda v: mp.exp(-((y + eps * mp.sinh(v)) ** 2)), ends)


NEAR = {  # kernels 2 and 3 with the data exp(-r^2): the kernel at a, K f at a and the integral of K f over the line
    "lorentzian": (oc.kernels.lorentzian, lambda a, y, r: a / (mp.pi * ((y - r) ** 2 + a**2)) * mp.exp(-(r**2)), voigt),
    "soft_coulomb": (
        oc.kernels.soft_coulomb,
        lambda a, y, r: ((y - r) ** 2 + a**2) ** -0.5 * mp.exp(-(r**2)),
        soft_coulomb_reference,
    ),
}


def uniform(case, h):
```

In `tests/test_builtins.py`, replace:
```python
    plans += [(CASES["exponential"].kernel, uniform(CASES["exponential"], 1 / 64), 6, 0.0, POINT)]
    prefetch(
```
with:
```python
    plans += [(CASES["exponential"].kernel, uniform(CASES["exponential"], 1 / 64), 6, 0.0, POINT)]
    near = [(A, 1 / 8), (A, 1 / 16)] + [(lift / 16, 1 / 16) for lift in LIFTS]
    plans += [
        (make(a), line(h), k, t, None)
        for make, _, _ in NEAR.values()
        for a, h in near
        for k in (2, 6, 10)
        for t in THETAS
    ]
    prefetch(
```

In `tests/test_builtins.py`, replace:
```python
        (oc.kernels.gaussian(0.5), lambda y, r: np.exp(-2 * (y - r) ** 2)),
        (oc.kernels.exponential(2.0), lambda y, r: np.exp(-2 * np.abs(y - r))),
```
with:
```python
        (oc.kernels.gaussian(0.5), lambda y, r: np.exp(-2 * (y - r) ** 2)),
        (oc.kernels.lorentzian(0.5), lambda y, r: 0.5 / (np.pi * ((y - r) ** 2 + 0.25))),
        (oc.kernels.soft_coulomb(0.5), lambda y, r: ((y - r) ** 2 + 0.25) ** -0.5),
        (oc.kernels.exponential(2.0), lambda y, r: np.exp(-2 * np.abs(y - r))),
```

In `tests/test_builtins.py`, replace:
```python
        "gaussian",
        "exponential",
```
with:
```python
        "gaussian",
        "lorentzian",
        "soft_coulomb",
        "exponential",
```

In `tests/test_builtins.py`, replace:
```python
        (oc.kernels.gaussian, "1", "sigma must be a positive finite number, got '1'"),
        (oc.kernels.exponential, 0.0, "kappa must be a positive finite number, got 0.0"),
```
with:
```python
        (oc.kernels.gaussian, "1", "sigma must be a positive finite number, got '1'"),
        (oc.kernels.lorentzian, 0.0, "a must be a positive finite number, got 0.0"),
        (oc.kernels.soft_coulomb, np.inf, "eps must be a positive finite number, got inf"),
        (oc.kernels.exponential, 0.0, "kappa must be a positive finite number, got 0.0"),
```

In `tests/test_builtins.py`, replace:
```python
    assert abs(got / float(exact) - 1) < 1e-5
```
with:
```python
    assert abs(got / float(exact) - 1) < 1e-5


@pytest.mark.parametrize("y", [0.3, 1.7])
@pytest.mark.parametrize("name", NEAR)
def test_complex_point_references_agree_with_quadrature(name, y):
    """At a = 1e-4 the peak of K f is 1e-4 wide, so quadrature takes the distance from y in pieces that grow from a."""
    _, integrand, reference = NEAR[name]
    with mp.workdps(60):
        v, a = mp.mpf(y), mp.mpf(A)
        pieces = [0, a, 10 * a, 100 * a, 1000 * a, mp.mpf(1) / 10, 1, 4, 12]
        quad = mp.quad(lambda s: integrand(a, v, v - s) + integrand(a, v, v + s), pieces)
        assert abs(reference(v, a) / quad - 1) < 1e-31


@functools.cache
def line_exact(name, y, a):
    """The integral of K f over the line for kernel 2 or 3, kept for the outputs that several orders share."""
    with mp.workdps(30):
        return float(NEAR[name][2](mp.mpf(y), mp.mpf(a)))


def line_error(name, a, h, k, theta):
    """The largest error of kernel 2 or 3 over the outputs |y| <= 1 on the line, relative to |exact|."""
    grid = line(h)
    conv = oc.Conv(NEAR[name][0](a), grid, order=k, output_shift=theta)
    near = np.abs(conv.y) <= 1
    exact = np.array([line_exact(name, float(v), a) for v in conv.y[near]])
    return np.max(np.abs(conv.execute(np.exp(-(grid.r**2)))[near] / exact - 1))


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6, 10])
@pytest.mark.parametrize("name", NEAR)
def test_complex_points_near_the_axis_reach_order_k(name, k, theta):
    """Criterion 3 at a = 1e-4, below both steps. With the outputs on nodes the Lorentzian reaches k - 1 (check L)."""
    expected = k - 1 if name == "lorentzian" and theta == 0 else k
    assert order(line_error(name, A, 1 / 8, k, theta), line_error(name, A, 1 / 16, k, theta)) >= expected - 0.3


@pytest.mark.parametrize("lift", LIFTS)
@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6, 10])
@pytest.mark.parametrize("name", NEAR)
def test_complex_points_hold_from_1e_4_to_10_steps_from_the_axis(name, k, theta, lift):
    """Spec Section 14. At 10 steps from the axis the kernels are smooth on the grid, so only rounding remains."""
    tolerance = 1e-14 if lift == 10 else LIFTED[k, theta]
    assert line_error(name, lift / 16, 1 / 16, k, theta) < tolerance
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/test_builtins.py`
Expected: `1 error`: collecting `tests/test_builtins.py` fails with `AttributeError: module 'openconv.kernels' has no attribute 'lorentzian'`.

- [ ] **Step 3: Add the kernels**

In `src/openconv/kernels/__init__.py`, replace:
```python
    riemann_liouville,
    riesz,
    running_integral,
```
with:
```python
    lorentzian,
    riemann_liouville,
    riesz,
    running_integral,
    soft_coulomb,
```

In `src/openconv/kernels/__init__.py`, replace:
```python
    "power",
    "riemann_liouville",
    "riesz",
    "running_integral",
```
with:
```python
    "lorentzian",
    "power",
    "riemann_liouville",
    "riesz",
    "running_integral",
    "soft_coulomb",
```

In `src/openconv/kernels/builtin.py`, replace:
```python
    return Kernel(Term(lambda y, r: np.exp(-((y - r) ** 2) / (2 * s**2))), difference=True)


def exponential(kappa: float) -> Kernel:
```
with:
```python
    return Kernel(Term(lambda y, r: np.exp(-((y - r) ** 2) / (2 * s**2))), difference=True)


def lorentzian(a: float) -> Kernel:
    """Kernel 2: a / (pi ((y - r)^2 + a^2)), poles at y +- i a, which one complex point declares (spec 6.1)."""
    s = positive("a", a)
    return Kernel(Term(s / math.pi, power(-2, at=lambda y: y + 1j * s)), difference=True)


def soft_coulomb(eps: float) -> Kernel:
    """Kernel 3: ((y - r)^2 + eps^2)^(-1/2), branch points at y +- i eps."""
    e = positive("eps", eps)
    return Kernel(Term(1.0, power(-1, at=lambda y: y + 1j * e)), difference=True)


def exponential(kappa: float) -> Kernel:
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_builtins.py`
Expected: `149 passed`, in about 141 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `970 passed, 45 deselected`, in about 412 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/kernels/__init__.py src/openconv/kernels/builtin.py tests/test_builtins.py
git commit -q -m "feat(kernels): lorentzian and soft_coulomb"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 5: Earlier sites carry their outside points

**Files:**
- Modify: `src/openconv/trapezoid.py`, `src/openconv/weights/kinds.py`, `src/openconv/weights/problem.py`, `src/openconv/weights/tables.py`
- Test: `tests/test_trapezoid.py`, `tests/weights/test_later.py`, `tests/weights/test_problem.py`, `tests/weights/test_rows.py`

**Interfaces:**
- Consumes, from Tasks 1 to 3: `Earlier(..., lifted=...)`, `Problem.product`, `Problem.kind`, `Problem.reduced`, `kinds.correction`, `tables.far_points`, `tables.row` and `Sites.correct`.
- Produces, in `openconv.weights.problem`:
  - `Earlier(factor, sides, stencil, k=0, *, lifted=(), outside=())`: the outside points that the earlier site holds, at their positions. `canon()` adds `("outside", ...)` only where there are any. `Problem` raises `ValueError` "an earlier site holds an outside point that the site does not hold".
  - The node message names the point: "node {j} of the earlier site at {p} lies on the point {x}, where a factor has no finite value".
  - `Problem.product` adds the site's own outside points. The kind is "boundary" only where all points lie ahead of the end. `reduced` keeps the logs of the points that only earlier sites hold.
- Produces, in `openconv.weights.kinds`: `correction` solves each earlier site with its own outside points, and multiplies by the rest, the other outside points among them.
- Produces, in `openconv.weights.tables`: `far_points` takes the product of a grid end that holds one factor. `row` puts a range end halfway to the moved point.
- Produces, in `openconv.trapezoid`: `Sites.correct` passes the points that each earlier site holds as `Earlier.outside`.

**Decisions.**
- With guards (Task 6), sites hold different outside points. M4a took the later site's outside points for every earlier site.
- A later site holds all points that its earlier sites hold, since its problem has no division by them.
- A grid end is a "boundary" problem only with every point ahead of it, since "boundary" takes minus the sums over the side behind the end.
- The rows put a range end halfway to the moved point. The moments depend only on the product, so they serve both. The families "guarded end" and "held end" agree with the solved weights to $10^{-17}$.
- `reduced` keeps the logs of the points that only earlier sites hold.
- `test_data_site_after_the_site_at_y_corrects_it_with_the_points_it_holds` pins what M4a did right: the site at $y$ holds $0$ and $-y$, and the data site at $0.15$ corrects it with them, to $10^{-7}$ at $O(h^6)$. It passes before and after this task. `test_range_ends_that_hold_the_points_beyond_them_are_exact_for_polynomials` ("both" and "right") passes to $10^{-30}$.
- The messages name the point, and a new case checks "node -2 of the earlier site at -3 lies on the point -5".

- [ ] **Step 1: Write the failing tests**

In `tests/test_trapezoid.py`, replace:
```python
    assert np.max(np.abs(got - exact)) < 1e-5


def test_result_form_scales_the_rows():
```
with:
```python
    assert np.max(np.abs(got - exact)) < 1e-5


def test_data_site_after_the_site_at_y_corrects_it_with_the_points_it_holds():
    """At y = 0.05 and 0.1 the site at y holds 0 and -y, and the data site at 0.15 corrects the weights of the site at
    y as solved, with them (spec 9.1). The rest of the kernel is in u, so the error is O(h^6)."""
    got = apply(planned(ABEL, GRID, data=Form(power(0.5, at=0.15))), poly(GRID.r))
    for i, v in enumerate(GRID.r[1:3], 1):
        exact = quad(
            lambda r, v=v: 2 * r * abs(r - v) ** -0.5 * (r + v) ** -0.5 * abs(r - 0.15) ** 0.5 * poly(r), v, 0.15, 1
        )
        assert abs(got[i] - exact) < 1e-7


def test_result_form_scales_the_rows():
```

In `tests/weights/test_later.py`, replace:
```python
from openconv.weights.routes import CTX
```
with:
```python
from openconv.weights.routes import CTX, value
```

In `tests/weights/test_later.py`, replace:
```python
    earlier = (Earlier(Factor(-HALF, -big_n), (1,), s_plus(K)),)
```
with:
```python
    earlier = (Earlier(Factor(-HALF, -big_n), (1,), s_plus(K), outside=[f.moved(big_n) for f in lin.outside]),)
```

In `tests/weights/test_later.py`, replace:
```python
    "universal": ((Earlier(Factor(-HALF, -3), (1, -1), s_plus(K)),), (), "node 3 of the earlier site at -3"),
    "grid end with an outside point": (
        (Earlier(Factor(0, -3), (1,), range(K)),),
        (Factor(-HALF, -5),),
        "node 3 of the earlier site at -3",
    ),
    "nested later site": (
        (Earlier(Factor(-HALF, -6), (1, -1), s_plus(K)), Earlier(Factor(-HALF, -5 * HALF), (1, -1), s_plus(K))),
        (),
        "node 2 of the earlier site at -5/2",
```
with:
```python
    "universal": (
        (Earlier(Factor(-HALF, -3), (1, -1), s_plus(K)),),
        (),
        "node 3 of the earlier site at -3 lies on the point 0",
    ),
    "grid end with an outside point": (
        (Earlier(Factor(0, -3), (1,), range(K), outside=(Factor(-HALF, -5),)),),
        (Factor(-HALF, -5),),
        "node 3 of the earlier site at -3 lies on the point 0",
    ),
    "nested later site": (
        (Earlier(Factor(-HALF, -6), (1, -1), s_plus(K)), Earlier(Factor(-HALF, -5 * HALF), (1, -1), s_plus(K))),
        (),
        "node 2 of the earlier site at -5/2 lies on the point 0",
    ),
    "outside point the earlier site leaves in u": (
        (Earlier(Factor(0, -3), (1,), range(1 - K, 1)),),
        (Factor(-HALF, -5),),
        "node -2 of the earlier site at -3 lies on the point -5",
```

In `tests/weights/test_later.py`, replace:
```python
    with pytest.raises(ValueError, match=f"{node} lies on the point 0, where a factor has no finite value"):
        Problem(Factor(-HALF), 0, (1, -1), earlier, outside)
```
with:
```python
    with pytest.raises(ValueError, match=f"{node}, where a factor has no finite value"):
        Problem(Factor(-HALF), 0, (1, -1), earlier, outside)


def two_ends(lo, hi, w, w_lo, length):
    """The rule on the nodes 0, ..., length with the problem lo at 0 and hi at length, for f = (1 + r / length)^(K - 2),
    and the exact integral of w f. The end at 0 leaves w / w_lo in u; the end at length holds all of w."""

    def f(x):
        return (1 + CTX.mpf(x) / length) ** (K - 2)

    d0, d1 = solve(moments(lo), range(K), 0), solve(moments(hi), range(1 - K, 1), 0)
    rule = CTX.fsum(w(x) * f(x) for x in range(1, length))
    rule += CTX.fsum(d * w(j) / w_lo(j) * f(j) for d, j in zip(d0, range(K), strict=True))
    rule += CTX.fsum(d * f(length + j) for d, j in zip(d1, range(1 - K, 1), strict=True))
    return rule, CTX.quad(lambda x: w(x) * f(x), [0, length])


def guarded(case):
    """Range ends at 0 and 8 that hold the points beyond them (spec 9.1). "both": p = -1/2 and q = 17/2, the end at 0
    first, leaving q in u; "right": q alone, the end at 8 first, then the end at 0 holds it too."""
    length, p, q = 8, Factor(-HALF, -HALF), Factor(-HALF, 17 * HALF)
    shift = Fraction(length)
    if case == "both":
        q = Factor(1, q.at)  # in u at the end at 0: (q - r) f is a polynomial there
        lo = Problem(Factor(0), 0, (1,), outside=(p,))
        first = Earlier(Factor(0, -length), (1,), range(K), outside=(p.moved(shift),))
        hi = Problem(Factor(0), 0, (-1,), earlier=(first,), outside=(p.moved(shift), q.moved(shift)))
        return lo, hi, (p, q), (p,), length
    hi = Problem(Factor(0), 0, (-1,), outside=(q.moved(shift),))
    first = Earlier(Factor(0, length), (-1,), range(1 - K, 1), outside=(q,))
    return Problem(Factor(0), 0, (1,), earlier=(first,), outside=(q,)), hi, (q,), (q,), length


@pytest.mark.parametrize("case", ["both", "right"])
def test_range_ends_that_hold_the_points_beyond_them_are_exact_for_polynomials(case):
    lo, hi, points, held, length = guarded(case)
    rule, exact = two_ends(lo, hi, lambda x: value(points, CTX.mpf(x)), lambda x: value(held, CTX.mpf(x)), length)
    assert abs(rule / exact - 1) < 1e-30
```

In `tests/weights/test_problem.py`, replace:
```python
LIFTED = (Factor(-2, Fraction(-13, 5), lift=HALF),)


def test_floats_and_numpy_scalars_name_the_same_problem():
```
with:
```python
LIFTED = (Factor(-2, Fraction(-13, 5), lift=HALF),)
GUARD = (Earlier(Factor(0, -3), (1,), [0], outside=(Factor(-HALF, -5),)),)  # a range end that holds the point beyond


def test_floats_and_numpy_scalars_name_the_same_problem():
```

In `tests/weights/test_problem.py`, replace:
```python
        ({"earlier": (Earlier(Factor(-HALF, -3), (-1,), [0]),)}, "outside the support"),
    ],
```
with:
```python
        ({"earlier": (Earlier(Factor(-HALF, -3), (-1,), [0]),)}, "outside the support"),
        ({"factor": Factor(HALF), "sides": (-1,), "earlier": GUARD}, "holds an outside point that the site does not"),
    ],
```

In `tests/weights/test_problem.py`, replace:
```python
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, outside=(Factor(-HALF, 2),)), "later"),
        (Problem(lifted=(Factor(-2, HALF, lift=1),)), "outside"),
```
with:
```python
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, outside=(Factor(-HALF, 2),)), "later"),
        (Problem(Factor(0), 0, (-1,), earlier=GUARD, outside=GUARD[0].outside), "boundary"),
        (Problem(lifted=(Factor(-2, HALF, lift=1),)), "outside"),
```

In `tests/weights/test_problem.py`, replace:
```python
    assert end(c) == end(Earlier(Factor(0, -4), (1, -1), [0, 1], lifted=c.lifted)) != end(a)


def test_a_later_site_key_holds_the_earlier_stencils():
```
with:
```python
    assert end(c) == end(Earlier(Factor(0, -4), (1, -1), [0, 1], lifted=c.lifted)) != end(a)
    held = Problem(Factor(0), 0, (-1,), earlier=GUARD, outside=GUARD[0].outside).key
    assert held == end(Earlier(Factor(-HALF, -5), (1,), [0])) != end(*GUARD)


def test_a_later_site_key_holds_the_earlier_stencils():
```

In `tests/weights/test_problem.py`, replace:
```python
    assert later([0, 1]) == later((0, 1))
```
with:
```python
    assert later([0, 1]) == later((0, 1))


def test_a_later_site_key_holds_the_outside_points_of_its_earlier_sites():
    def later(*held):
        guard = Earlier(Factor(0, -3), (1,), [0], outside=held)
        return Problem(Factor(HALF), 0, (1, -1), earlier=(guard,), outside=(Factor(-HALF, -5),)).key

    assert later() != later(Factor(-HALF, -5))
```

In `tests/weights/test_rows.py`, replace:
```python
    ),
}
SAMPLE = ((1, 10, 19), (32, Fraction(65, 2), 1000, 5000))
```
with:
```python
    ),
    "guarded end": (  # a range end first, which holds no factor, then the far site
        lambda n, t: Problem(
            Factor(0),
            t,
            (-1,),
            earlier=(Earlier(Factor(0, -2 * n), (1,), s_plus(6)), Earlier(Factor(-HALF, -n), (1, -1), s_plus(6))),
        ),
        lambda k: list(range(1 - k, 1)),
        1e-17,
    ),
    "held end": (  # the far point held beyond a range end
        lambda n, t: Problem(
            Factor(0),
            t,
            (-1,),
            earlier=(Earlier(Factor(0, -Fraction(n) / 2), (1,), s_plus(6), outside=(Factor(-HALF, -n),)),),
            outside=(Factor(-HALF, -n),),
        ),
        lambda k: list(range(1 - k, 1)),
        1e-17,
    ),
}
SAMPLE = ((1, 10, 19), (32, Fraction(65, 2), 1000, 5000))
```

In `tests/weights/test_rows.py`, replace:
```python
@pytest.mark.parametrize(("family", "theta"), [("lin", HALF), ("end", 0)])
```
with:
```python
@pytest.mark.parametrize(("family", "theta"), [("lin", HALF), ("end", 0), ("guarded end", 0), ("held end", 0)])
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/test_trapezoid.py tests/weights/test_later.py tests/weights/test_problem.py tests/weights/test_rows.py`
Expected: `2 failed, 99 passed, 13 deselected, 2 errors`:
- collecting `tests/weights/test_later.py` and `tests/weights/test_problem.py` fails with `TypeError: Earlier.__init__() got an unexpected keyword argument 'outside'`;
- `test_rows_match_the_solved_weights[held end-0]` fails with the same `TypeError`, and `[guarded end-0]` with `ZeroDivisionError: Fraction(1, 0)`.

- [ ] **Step 3: Carry the outside points of earlier sites**

In `src/openconv/trapezoid.py`, replace:
```python
        done: list[tuple[Place, tuple[int, ...], tuple[int, ...]]] = []  # place, sides and stencil offsets
```
with:
```python
        done: list[tuple[Place, tuple[int, ...], tuple[int, ...], list[Place]]] = []  # place, sides, offsets, held
```

In `src/openconv/trapezoid.py`, replace:
```python
                earlier = [(kept.get(q, q), s, o) for q, s, o in earlier if not kept.get(q, q).trivial]
                held = [kept.get(q, q) for q in held if not kept.get(q, q).trivial]
                loose += [replace(q, factor=q.kernel, data=Factor(0, q.x), pairs=()) for q in kept]
            before = [Earlier(q.factor.moved(place.x), s, o, lifted=moved(q.pairs, place.x)) for q, s, o in earlier]
```
with:
```python
                earlier = [(kept.get(q, q), s, o, h) for q, s, o, h in earlier if not kept.get(q, q).trivial]
                held = [kept.get(q, q) for q in held if not kept.get(q, q).trivial]
                loose += [replace(q, factor=q.kernel, data=Factor(0, q.x), pairs=()) for q in kept]
            before = [
                Earlier(q.factor.moved(place.x), s, o, lifted=moved(q.pairs, place.x), outside=moved(h, place.x))
                for q, s, o, h in earlier
            ]
```

In `src/openconv/trapezoid.py`, replace:
```python
            done.append((place, on, offsets))
            mine = (*place.flat, *(p for q, _, _ in earlier for p in q.flat), *held)
```
with:
```python
            done.append((place, on, offsets, held))
            mine = (*place.flat, *(p for q, *_ in earlier for p in q.flat), *held)
```

In `src/openconv/weights/kinds.py`, replace:
```python
    """An earlier site's weights applied to the factors its problem does not hold, times xi^m (spec 9.1)."""
    e = problem.earlier[idx]
    p = e.factor.at
    theta = (problem.theta - p) % 1
    earlier = tuple(x.moved(p) for x in problem.earlier[:idx])
    outside, lifted = [f.moved(p) for f in problem.outside], [f.moved(p) for f in e.lifted]
    derived = Problem(e.factor.moved(p), theta, e.sides, earlier, outside, lifted=lifted)
    rest = [problem.factor, *problem.lifted, *(f for x in problem.earlier[idx + 1 :] for f in (x.factor, *x.lifted))]
```
with:
```python
    """An earlier site's weights applied to the factors its problem does not hold, outside points too, times xi^m
    (spec 9.1)."""
    e = problem.earlier[idx]
    p = e.factor.at
    theta = (problem.theta - p) % 1
    earlier = tuple(x.moved(p) for x in problem.earlier[:idx])
    outside, lifted = [f.moved(p) for f in e.outside], [f.moved(p) for f in e.lifted]
    derived = Problem(e.factor.moved(p), theta, e.sides, earlier, outside, lifted=lifted)
    rest = [problem.factor, *problem.lifted, *(f for x in problem.earlier[idx + 1 :] for f in (x.factor, *x.lifted))]
    rest += [f for f in problem.outside if f not in e.outside]
```

In `src/openconv/weights/problem.py`, replace:
```python
    """An earlier site within reach: its factor (at its position), sides, stencil, order (0: the stencil size) and the
    factors of its complex points, lifted off the axis."""
```
with:
```python
    """An earlier site within reach: its factor (at its position), sides, stencil, order (0: the stencil size), the
    factors of its complex points, lifted off the axis, and the outside points that its own problem holds."""
```

In `src/openconv/weights/problem.py`, replace:
```python
    lifted: tuple[Factor, ...]

    def __init__(
        self,
```
with:
```python
    lifted: tuple[Factor, ...]
    outside: tuple[Factor, ...]

    def __init__(  # noqa: PLR0913
        self,
```

In `src/openconv/weights/problem.py`, replace:
```python
        k: int = 0,
        lifted: Sequence[Factor] = (),
```
with:
```python
        k: int = 0,
        *,
        lifted: Sequence[Factor] = (),
        outside: Sequence[Factor] = (),
```

In `src/openconv/weights/problem.py`, replace:
```python
        check_convergent(factor, self.sides)

    def moved(self, shift: Fraction) -> Earlier:
        lifted = tuple(f.moved(shift) for f in self.lifted)
        return Earlier(self.factor.moved(shift), self.sides, self.stencil, self.k, lifted)

    def canon(self) -> tuple[object, ...]:
        out = (self.factor.canon(), self.sides, self.stencil, self.k)
        return (*out, tuple(f.canon() for f in self.lifted)) if self.lifted else out
```
with:
```python
        object.__setattr__(self, "outside", merge(outside))
        check_convergent(factor, self.sides)

    def moved(self, shift: Fraction) -> Earlier:
        lifted, outside = (tuple(f.moved(shift) for f in fs) for fs in (self.lifted, self.outside))
        return Earlier(self.factor.moved(shift), self.sides, self.stencil, self.k, lifted=lifted, outside=outside)

    def canon(self) -> tuple[object, ...]:
        out: tuple[object, ...] = (self.factor.canon(), self.sides, self.stencil, self.k)
        out = (*out, tuple(f.canon() for f in self.lifted)) if self.lifted else out
        return (*out, ("outside", tuple(f.canon() for f in self.outside))) if self.outside else out
```

In `src/openconv/weights/problem.py`, replace:
```python
        if self.kind == "later":
            self.check_nodes()
```
with:
```python
        if self.kind == "later":
            if any(f not in self.outside for e in self.earlier for f in e.outside):
                raise ValueError("an earlier site holds an outside point that the site does not hold")
            self.check_nodes()
```

In `src/openconv/weights/problem.py`, replace:
```python
            rest = (self.factor, *(x.factor for x in self.earlier[i + 1 :]))
            for j in e.stencil:
```
with:
```python
            rest = (self.factor, *(x.factor for x in self.earlier[i + 1 :]))
            rest += tuple(f for f in self.outside if f not in e.outside)
            for j in e.stencil:
```

In `src/openconv/weights/problem.py`, replace:
```python
        """The factors of the earlier sites and their complex points, merged: all that a grid end after them holds."""
        return merge([f for e in self.earlier for f in (e.factor, *e.lifted)])
```
with:
```python
        """The factors of the earlier sites, their complex points and the outside points, merged: all that a grid end
        holds."""
        return merge([*(f for e in self.earlier for f in (e.factor, *e.lifted)), *self.outside])
```

In `src/openconv/weights/problem.py`, replace:
```python
        def put(f: Factor) -> Factor:
            return Factor(f.alpha, f.at, power[f.point], odd=f.odd, unit=f.unit, lift=f.lift) if f.logs else f

        earlier = [Earlier(put(e.factor), e.sides, e.stencil, e.k, [put(f) for f in e.lifted]) for e in self.earlier]
```
with:
```python
        def put(f: Factor) -> Factor:  # a grid end keeps the logs of outside points that only earlier sites hold
            logs = power.get(f.point, f.logs)
            return Factor(f.alpha, f.at, logs, odd=f.odd, unit=f.unit, lift=f.lift) if f.logs else f

        earlier = [
            Earlier(
                put(e.factor),
                e.sides,
                e.stencil,
                e.k,
                lifted=list(map(put, e.lifted)),
                outside=list(map(put, e.outside)),
            )
            for e in self.earlier
        ]
```

In `src/openconv/weights/problem.py`, replace:
```python
        """universal, outside (outside points or complex points only), boundary (a grid end after earlier sites) or
        later."""
        if not self.earlier:
            return "outside" if self.outside or self.lifted else "universal"
        if self.factor.trivial and len(self.sides) == 1 and not self.outside and not self.lifted:
```
with:
```python
        """universal, outside (outside points or complex points only), boundary (a grid end after earlier sites,
        holding outside points on its summed side only) or later."""
        if not self.earlier:
            return "outside" if self.outside or self.lifted else "universal"
        ahead = all(self.sides[0] * f.at > 0 for f in self.outside)
        if self.factor.trivial and len(self.sides) == 1 and ahead and not self.lifted:
```

In `src/openconv/weights/tables.py`, replace:
```python
    """The points that set the gap of a problem with rows: outside points, or the one earlier site of a grid end.
```
with:
```python
    """The points that set the gap of a problem with rows: outside points, or the one factor that a grid end holds.
```

In `src/openconv/weights/tables.py`, replace:
```python
    if problem.kind == "boundary" and len(problem.earlier) == 1:
        return (problem.earlier[0].factor,)
```
with:
```python
    if problem.kind == "boundary" and len(problem.product) == 1:
        return problem.product
```

In `src/openconv/weights/tables.py`, replace:
```python
    """The problem with its far points moved to the gap 1/x; at x = 0 the universal one (spec 9.3).
```
with:
```python
    """The problem with its far points moved to the gap 1/x; at x = 0 the universal one (spec 9.3). A grid end holds
    its point beyond a range end halfway there.
```

In `src/openconv/weights/tables.py`, replace:
```python
    if problem.kind == "outside":
        return Problem(problem.factor, problem.theta, problem.sides, outside=moved)
    e = problem.earlier[0]
    earlier = tuple(Earlier(f, e.sides, e.stencil, e.k) for f in moved)
    return Problem(Factor(0), problem.theta, problem.sides, earlier)
```
with:
```python
    if problem.kind == "outside" or not moved:
        return Problem(problem.factor, problem.theta, problem.sides, outside=moved)
    end = Earlier(Factor(0, moved[0].at / 2), (-problem.sides[0],), [0])
    return Problem(Factor(0), problem.theta, problem.sides, (end,), moved)
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py tests/weights/test_later.py tests/weights/test_problem.py tests/weights/test_rows.py`
Expected: `162 passed, 15 deselected`, in about 243 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `979 passed, 49 deselected`, in about 428 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/trapezoid.py src/openconv/weights/kinds.py src/openconv/weights/problem.py src/openconv/weights/tables.py tests/test_trapezoid.py tests/weights/test_later.py tests/weights/test_problem.py tests/weights/test_rows.py
git commit -q -m "feat(weights): earlier sites carry their outside points"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 6: Range ends guard the points beyond them

**Files:**
- Modify: `src/openconv/trapezoid.py`
- Test: `tests/test_trapezoid.py`

**Interfaces:**
- Consumes, from Task 5: `Earlier(..., outside=...)` and `Sites.correct`. From Task 3: `Place.pairs`, `Place.flat`, `Place.trivial` and `moved`. From M4a: `Sites.place`, `Sites.term`, `Sites.stencil`, `sides(x, lo, hi)` and `kinked` of `openconv.trapezoid`, and `summed` of `openconv.weights.problem`.
- Produces, in `openconv.trapezoid`:
  - `type Done = tuple[Place, tuple[int, ...], tuple[int, ...], list[Place]]`: a site as its place, sides, offsets and held points.
  - `Sites.correct` finds the guards and lays out the sites again while a kink makes a new guard.
  - `Sites.layout(i, index, span, points, *, guards, far) -> list[Site] | Fraction`: the sites of one term with the guards first, or the range end that must guard a kink within a stencil. `points` holds the inner, outer and all points.
  - `Sites.end_held(i, place, on, earlier, points) -> list[Place]`: the outside points that a range end other than a guard holds. `points` holds the outer, beyond and later points.
  - `bends(q)`, `spoils(q, hull)` and `singular(loose)` as module functions.
  - `Sites.crossed` and its `NotImplementedError` messages that name M4 are gone.

**Decisions.**
- The guards: `{x for x in span if any(not bends(q) and (q.x < lo) == (x == lo) for q in outer)}`. The sites sort by `(p.x not in guards, p.x in guards and p.x in ends, p.rank, p.x)`, with `ends` the grid ends: a support boundary comes before a grid end, and the lower grid end before the upper one.
- A kink strictly within a stencil makes its range end a guard. `layout` returns that end, and `correct` lays out the sites again.
- A range end other than a guard holds the earlier sites' factors and the outside points within its stencil, and leaves the rest in $u$ at order $k + 1$: $1.1 \times 10^{-9}$ in `[two-sided-outside]` and $1.3 \times 10^{-7}$ in `[past-the-end-outside]`, at $h = 0.05$. If it holds a point behind it after earlier sites, its problem is a later one, and it also holds the points that they hold.
- A point left in $u$ within a stencil still raises `NotImplementedError` "the point r = {q.sigma:.6g} lies outside the range of the integral but within the stencil of the site at r = {place.sigma:.6g} (y = {self.y[i]:.6g}), and no range end holds it: a lower order makes the stencils smaller", as a safeguard. No test reaches it, since with the guards the supports of Section 6.1 do not.
- The nine cases of `test_planner_rejects` that expected the errors of M4a move to `test_range_ends_guard_the_points_beyond_them`, with $k = 6$ and a polynomial of degree 4 in the data. Seven are exact to rounding. The bounds are $10^{-8}$ and $10^{-6}$ for the two at order $k + 1$, $10^{-11}$ for `[past-the-end-onto-a-data-point]`, whose $3.6 \times 10^{-13}$ at $y = 1.025$, where the result is $6.1$, does not fall with $h$, and $10^{-14}$ for the other six.
- The `riemann-liouville` case of `test_toeplitz_form_holds_the_same_sum` takes the data point at $-3$ (`DATA`) as the other cases do, and the comment of M4a goes. At order 0 it passes before and after this task.
- No rows in $1/n$ serve a guard that holds points beyond both range ends, or a range end with two or more earlier or outside factors. Their moments take under 0.1 s per output where every other point lies at least 30 steps away (the large-gap series), and 1 to 3 s per output otherwise. The new tests add about 75 to 80 s.

- [ ] **Step 1: Write the failing tests**

In `tests/test_trapezoid.py`, replace:
```python
        assert abs(got[i] - exact) < 1e-7


def test_result_form_scales_the_rows():
```
with:
```python
        assert abs(got[i] - exact) < 1e-7


def integral(integrand, top, *points):
    """int_0^top integrand(r) p(r) dr for p with coefficients POLY[:5], broken at the points that lie inside."""
    return quad(lambda r: integrand(r) * poly(r, POLY[:5]), *sorted({0.0, top, *(x for x in points if 0 < x < top)}))


def hilbert_of_sqrt(v):
    """int_0^1 sqrt(r) p(r) / (pi (v - r)) dr, a principal value for v in (0, 1): with g(v) taken off, the integrand is
    smooth at v, and g(v) / (v - r) integrates to g(v) log(v / (1 - v))."""

    def g(r):
        return mp.sqrt(r) * poly(r, POLY[:5]) / mp.pi

    if v > 1:
        return integral(lambda r: mp.sqrt(r) / (mp.pi * (v - r)), 1.0)
    return quad(lambda r: (g(r) - g(v)) / (v - r), 0, v, 1) + float(g(v) * mp.log(v / (1 - v)))


RIEMANN = Kernel(Term(1.0, power(-0.5, at=lambda y: y)), support="r < y")
KINK = Kernel(Term(1.0, power(1, at=0.2)), support="r < y")
SQRT = Form(power(0.5, at=0))


@pytest.mark.parametrize(
    ("kernel", "options", "exact", "tol"),
    [
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y))),
            {"theta": 0.5},
            lambda v: integral(lambda r: abs(r - v) ** -0.5 * (r + v) ** -0.5, 1.0, v),
            1e-8,  # below y = 1 the end r = 1 takes -y into u: 1.1e-9, order k + 1
        ),
        (
            RIEMANN,
            {"theta": 0.5, "data": Form(power(0.5, at=0.4))},
            lambda v: integral(lambda r: (v - r) ** -0.5 * abs(r - 0.4) ** 0.5, min(v, 1.0), 0.4),
            1e-6,  # the end r = 0 takes 0.4 or y into u: 1.3e-7, order k + 1
        ),
        (builtin.hilbert(), {"theta": 0.5, "data": SQRT}, hilbert_of_sqrt, 1e-14),
        (
            RIEMANN,
            {"theta": 0.5, "data": Form(power(0.5, at=0), power(-0.6, at=1.0))},
            lambda v: integral(lambda r: (v - r) ** -0.5 * mp.sqrt(r) * abs(r - 1) ** -0.6, min(v, 1.0)),
            1e-11,  # at y = 1.025, where the result is 6.1: 3.6e-13, not falling with h
        ),
        (KINK, {"data": SQRT}, lambda v: integral(lambda r: abs(r - 0.2) * mp.sqrt(r), v, 0.2), 1e-14),
        (
            Kernel(Term(1.0, power(1, at=0.75)), support="r < y"),
            {"data": SQRT},
            lambda v: integral(lambda r: abs(r - 0.75) * mp.sqrt(r), v, 0.75),
            1e-14,
        ),
        (
            builtin.running_integral(),
            {"data": Form(power(0.5, at=0.2))},
            lambda v: integral(lambda r: abs(r - 0.2) ** 0.5, v, 0.2),
            1e-14,
        ),
        (KINK, {}, lambda v: integral(lambda r: abs(r - 0.2), v, 0.2), 1e-14),
        (
            builtin.riemann_liouville(0.5),
            {"data": Form(power(0.5, at=0.2))},
            lambda v: integral(lambda r: (v - r) ** -0.5 * abs(r - 0.2) ** 0.5 / mp.gamma(0.5), v, 0.2),
            1e-14,
        ),
    ],
    ids=[
        "two-sided-outside",
        "past-the-end-outside",
        "principal-value-past-the-end",
        "past-the-end-onto-a-data-point",
        "kink-in-a-data-stencil",
        "kink-in-a-range-end-stencil",
        "point-in-a-grid-end-stencil",
        "kink-in-a-grid-end-stencil",
        "point-in-a-grid-end-stencil-after-a-site",
    ],
)
def test_range_ends_guard_the_points_beyond_them(kernel, options, exact, tol):
    """A range end with points outside the range beyond it takes its site first and holds them, and the later sites,
    cut there, hold them too; a kink within a stencil makes its range end such a guard (spec 9.1)."""
    got = apply(planned(kernel, GRID, **options), poly(GRID.r, POLY[:5]))
    y = GRID.shifted(options.get("theta", 0.0)).r
    assert max(abs(got[i] - exact(v)) for i, v in enumerate(y)) < tol


def test_result_form_scales_the_rows():
```

In `tests/test_trapezoid.py`, delete these lines:
```python
            Kernel(Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y))),
            GRID,
            {"theta": 0.5},
            NotImplementedError,
            "outside the range of the integral but on a side that the site at r = 0.025 sums over.*arrive in M4$",
        ),
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: y)), support="r < y"),
            GRID,
            {"theta": 0.5, "data": Form(power(0.5, at=0.4))},
            NotImplementedError,
            "the point r = 1.025 lies outside .* arrive in M4, and output_shift=0 keeps the outputs on the grid$",
        ),
        (
            builtin.hilbert(),
            GRID,
            {"theta": 0.5, "data": Form(power(0.5, at=0))},
            NotImplementedError,
            r"the point r = 1\.025 lies outside the range of the integral but on a side that the site at r = 0 sums over \(y = 1\.025\): such points arrive in M4$",
        ),
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: y)), support="r < y"),
            GRID,
            {"theta": 0.5, "data": Form(power(0.5, at=0), power(-0.6, at=1.0))},
            NotImplementedError,
            "the point r = 1.025 lies outside .* arrive in M4$",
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
        (
            builtin.running_integral(),
            GRID,
            {"data": Form(power(0.5, at=0.2))},
            NotImplementedError,
            r"the point r = 0\.2 lies outside the range of the integral but within the stencil of a site \(y = 0\.05\): such points arrive in M4$",
        ),
        (
            Kernel(Term(1.0, power(1, at=0.2)), support="r < y"),
            GRID,
            {},
            NotImplementedError,
            r"the kink at r = 0\.2 lies outside the range of the integral but within the stencil of a site \(y = 0\.05\): such points arrive in M4$",
        ),
        (
            builtin.riemann_liouville(0.5),
            GRID,
            {"data": Form(power(0.5, at=0.2))},
            NotImplementedError,
            r"the point r = 0\.2 lies outside the range of the integral but within the stencil of a site \(y = 0\.05\): such points arrive in M4$",
        ),
        (
```

In `tests/test_trapezoid.py`, replace:
```python
        "limit-row-shifted",
        "two-sided-outside",
        "past-the-end-outside",
        "principal-value-past-the-end",
        "past-the-end-onto-a-data-point",
        "kink-in-a-data-stencil",
        "kink-in-a-range-end-stencil",
        "point-in-a-grid-end-stencil",
        "kink-in-a-grid-end-stencil",
        "point-in-a-grid-end-stencil-after-a-site",
```
with:
```python
        "limit-row-shifted",
```

In `tests/test_trapezoid.py`, replace:
```python
        (builtin.riemann_liouville(0.5), UNIFORM, None),  # a data point left of a one-sided power arrives in M4
```
with:
```python
        (builtin.riemann_liouville(0.5), UNIFORM, DATA),
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/test_trapezoid.py`
Expected: `9 failed, 72 passed, 1 deselected`, all cases of `test_range_ends_guard_the_points_beyond_them` with the errors of M4a:
- `[two-sided-outside]` fails with `NotImplementedError: the point r = -0.025 lies outside the range of the integral but on a side that the site at r = 0.025 sums over (y = 0.025): such points arrive in M4`;
- `[past-the-end-outside]` fails with `NotImplementedError: the point r = 1.025 lies outside the range of the integral but on a side that the site at r = 0.4 sums over (y = 1.025): such points arrive in M4, and output_shift=0 keeps the outputs on the grid`;
- `[principal-value-past-the-end]` and `[past-the-end-onto-a-data-point]` fail with `NotImplementedError: the point r = 1.025 lies outside the range of the integral but on a side that the site at r = 0 sums over (y = 1.025): such points arrive in M4`;
- `[kink-in-a-data-stencil]` and `[kink-in-a-grid-end-stencil]` fail with `NotImplementedError: the kink at r = 0.2 lies outside the range of the integral but within the stencil of a site (y = 0.05): such points arrive in M4`, and `[kink-in-a-range-end-stencil]` with the same message for `the kink at r = 0.75` and `(y = 0.65)`;
- `[point-in-a-grid-end-stencil]` and `[point-in-a-grid-end-stencil-after-a-site]` fail with `NotImplementedError: the point r = 0.2 lies outside the range of the integral but within the stencil of a site (y = 0.05): such points arrive in M4`.

- [ ] **Step 3: Guard the points beyond range ends**

In `src/openconv/trapezoid.py`, replace:
```python
type Point = tuple[Fraction, Fraction]  # a position in steps and a lift off the axis in steps, 0 for real points


@dataclass(frozen=True)
```
with:
```python
type Point = tuple[Fraction, Fraction]  # a position in steps and a lift off the axis in steps, 0 for real points
type Done = tuple[Place, tuple[int, ...], tuple[int, ...], list[Place]]  # a site: place, sides, offsets, held points


@dataclass(frozen=True)
```

In `src/openconv/trapezoid.py`, replace:
```python
        lifted holds the complex points outside the range, which act as outside points.
        """
        lo, hi = span
        inner = [p for x, p in places.items() if lo <= x <= hi]
        inner += [self.place(i, x, []) for x in span if x not in places]
        outer = [p for x, p in places.items() if not lo <= x <= hi] + list(lifted)
        every = [q for p in (*places.values(), *lifted) for q in p.flat]
        ordered = sorted(inner, key=lambda p: (p.rank, p.x))
        crossed = self.crossed(i, ordered, outer, span)
        done: list[tuple[Place, tuple[int, ...], tuple[int, ...], list[Place]]] = []  # place, sides, offsets, held
        hulls: list[tuple[int, int]] = []
        into: list[tuple[Place, tuple[int, int]]] = []  # outside points that a range end puts into u, with its stencil
        for number, place in enumerate(ordered):
            on = sides(place.x, lo, hi)
            earlier = [d for d in done if not d[0].trivial]
            if place.rank != END:
                held = [q for q in outer if q not in crossed]
            elif earlier:
                held = []
            else:
                a, b = summed(on, [])
                held = [q for q in outer if not a <= q.x - place.x <= b]
            loose = [q for q in outer if q not in held] + [q for q in ordered[number + 1 :] if not q.trivial]
            bad = {int(q.x) for q in loose if q.x.denominator == 1 and q.factor.singular}
            base, offsets = self.stencil(i, place, bad)
            hull = (base + offsets[0], base + offsets[-1])
            hulls.append(hull)
            kept: dict[Place, Place] = {}  # places whose kink goes into u, and their data factors, which stay in W
            if place.rank == END:  # a range end is no earlier site of any other, so kinks off its stencil go into u
                into += [(q, hull) for q in outer if q not in held]
                taken = (*(d[0] for d in earlier), *held)
                kept = {q: replace(q, factor=q.data) for q in taken if q.kink and not hull[0] <= q.x <= hull[1]}
                earlier = [(kept.get(q, q), s, o, h) for q, s, o, h in earlier if not kept.get(q, q).trivial]
                held = [kept.get(q, q) for q in held if not kept.get(q, q).trivial]
                loose += [replace(q, factor=q.kernel, data=Factor(0, q.x), pairs=()) for q in kept]
```
with:
```python
        lifted holds the complex points outside the range, which act as outside points. A range end with outside
        points beyond it that are no kinks is a guard: its site comes first and holds them (spec 9.1).
        """
        lo, hi = span
        inner = [p for x, p in places.items() if lo <= x <= hi]
        inner += [self.place(i, x, []) for x in span if x not in places]
        outer = [p for x, p in places.items() if not lo <= x <= hi and not p.factor.trivial] + list(lifted)
        every = [q for p in (*places.values(), *lifted) for q in p.flat]
        guards = {x for x in span if any(not bends(q) and (q.x < lo) == (x == lo) for q in outer)}
        while True:  # a kink within a stencil makes the range end beyond it a guard, and the sites start over
            found = self.layout(i, index, span, (inner, outer, every), guards=guards, far=far)
            if isinstance(found, Fraction):
                guards.add(found)
                continue
            self.sites += found
            return

    def layout(  # noqa: PLR0913
        self,
        i: int,
        index: int,
        span: tuple[Fraction, Fraction],
        points: tuple[list[Place], list[Place], list[Place]],
        *,
        guards: set[Fraction],
        far: tuple[Declared, ...],
    ) -> list[Site] | Fraction:
        """The sites of one term with the guards first, or the range end that must guard a kink within a stencil.

        A site holds the outside points beyond its summed range, which the earlier one-sided sites cut (spec 9.1).
        """
        lo, hi = span
        inner, outer, every = points
        ends = (0, self.grid.n - 1)  # of two guards, the one inside the grid comes first: no point crosses it on-grid
        ordered = sorted(inner, key=lambda p: (p.x not in guards, p.x in guards and p.x in ends, p.rank, p.x))
        done: list[Done] = []
        out: list[Site] = []
        for number, place in enumerate(ordered):
            on = sides(place.x, lo, hi)
            later = [q for q in ordered[number + 1 :] if not q.trivial]
            earlier = [d for d in done if not d[0].trivial or d[0].x in guards]
            a, b = summed(on, [(q.x - place.x, s) for q, s, *_ in earlier])
            beyond = [q for q in outer if not a <= q.x - place.x <= b]
            end = place.rank == END and place.x not in guards
            held = self.end_held(i, place, on, earlier, (outer, beyond, later)) if end else beyond
            loose = [q for q in outer if q not in held] + later
            base, offsets = self.stencil(i, place, singular(loose))
            hull = (base + offsets[0], base + offsets[-1])
            for q in (q for q in outer if q not in held and spoils(q, hull)):
                guard = lo if q.x < lo else hi
                if bends(q) and guard not in guards:
                    return guard
                raise NotImplementedError(
                    f"the point r = {q.sigma:.6g} lies outside the range of the integral but within the stencil of"
                    f" the site at r = {place.sigma:.6g} (y = {self.y[i]:.6g}), and no range end holds it: a lower"
                    " order makes the stencils smaller",
                )
            late = bool(earlier) and any(on[0] * (q.x - place.x) < 0 for q in held)  # its problem is a later one
            kept: dict[Place, Place] = {}  # places whose kink goes into u, and their data factors, which stay in W
            if end and not late:  # no site takes this range end as an earlier one, so kinks off its stencil go into u
                taken = (*(d[0] for d in earlier), *held)
                kept = {q: replace(q, factor=q.data) for q in taken if q.kink and not hull[0] <= q.x <= hull[1]}
                earlier = [
                    (kept.get(q, q), s, o, h) for q, s, o, h in earlier if not kept.get(q, q).trivial or q.x in guards
                ]
                held = [kept.get(q, q) for q in held if not kept.get(q, q).trivial]
                loose += [replace(q, factor=q.kernel, data=Factor(0, q.x), pairs=()) for q in kept]
            if end and not held:  # the guards cut nothing that it holds
                earlier = [d for d in earlier if not d[0].trivial]
```

In `src/openconv/trapezoid.py`, replace:
```python
            self.sites.append(Site(i, index, problem, base, offsets, mine, loose_powers, tuple(data)))
        for q, (a, b) in [*((q, hull) for q in crossed for hull in hulls), *into]:
            kink = not q.factor.lift and kinked(q.factor.alpha, q.factor.logs)
            if a < q.x < b or (not kink and a <= q.x <= b):
                raise NotImplementedError(
                    f"the {'kink at' if kink else 'point'} r = {q.sigma:.6g} lies outside the range of the integral"
                    f" but within the stencil of a site (y = {self.y[i]:.6g}): such points arrive in M4",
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
                        if q.factor.lift or not kinked(q.factor.alpha, q.factor.logs):
                            end = next((p.factor for p in ordered if p.x == i), Factor(0))  # output_shift=0 puts y here
                            meet = Factor(q.kernel.alpha + end.alpha, odd=q.kernel.odd != end.odd)
                            lands = q.x == i + self.shift and converges(meet, (-1,))
                            hint = ", and output_shift=0 keeps the outputs on the grid" if lands else ""
                            raise NotImplementedError(
                                f"the point r = {q.sigma:.6g} lies outside the range of the integral but on a side"
                                f" that the site at r = {place.sigma:.6g} sums over (y = {self.y[i]:.6g}): such"
                                f" points arrive in M4{hint}",
                            )
                        out.append(q)
            if not place.trivial:
                cuts.append((place.x, on))
        return out
```
with:
```python
            out.append(Site(i, index, problem, base, offsets, mine, loose_powers, tuple(data)))
        return out

    def end_held(
        self,
        i: int,
        place: Place,
        on: tuple[int, ...],
        earlier: list[Done],
        points: tuple[list[Place], list[Place], list[Place]],
    ) -> list[Place]:
        """The outside points that a range end other than a guard holds: without earlier sites those off its summed
        side, and those beyond its summed range that lie within its stencil (spec 9.1). points: outer, beyond, later."""
        outer, beyond, later = points
        a, b = summed(on, [])
        plain = [] if any(not q.trivial for q, *_ in earlier) else [q for q in outer if not a <= q.x - place.x <= b]
        base, offsets = self.stencil(i, place, singular([q for q in outer if q not in plain] + later))
        hull = (base + offsets[0], base + offsets[-1])
        held = plain + [q for q in beyond if q not in plain and spoils(q, hull)]
        if earlier and any(on[0] * (q.x - place.x) < 0 for q in held):  # a later problem holds what earlier ones hold
            held += [q for *_, h in earlier for q in h if q not in held]
        return held
```

In `src/openconv/trapezoid.py`, replace:
```python
    return logs == 0 and alpha > 0 and alpha.denominator == 1


def shape(site: Site) -> tuple[object, ...]:
```
with:
```python
    return logs == 0 and alpha > 0 and alpha.denominator == 1


def bends(q: Place) -> bool:
    """Whether the factors at an outside point are a polynomial on each side of it: a kink, which u takes where no
    stencil straddles it."""
    return not q.factor.lift and kinked(q.factor.alpha, q.factor.logs)


def spoils(q: Place, hull: tuple[int, int]) -> bool:
    """Whether an outside point in u spoils a stencil from hull[0] to hull[1]: a kink strictly inside, else within."""
    return hull[0] < q.x < hull[1] if bends(q) else hull[0] <= q.x <= hull[1]


def singular(loose: list[Place]) -> set[int]:
    """The nodes on points in u where a factor is infinite, which stencils avoid."""
    return {int(q.x) for q in loose if q.x.denominator == 1 and q.factor.singular}


def shape(site: Site) -> tuple[object, ...]:
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py`
Expected: `81 passed, 1 deselected`, in about 220 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `979 passed, 49 deselected`, in about 502 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/trapezoid.py tests/test_trapezoid.py
git commit -q -m "feat(trapezoid): range ends guard the points beyond them"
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
**Moments.** Four routes compute $Z_m$ (notes Section 6):

- closed forms (Hurwitz $\zeta$, $\zeta'$, digamma) for a single factor with unbounded sides, and for the complex points of kernels 2 and 3 (check P);
```
with:
```markdown
**Moments.** Five routes compute $Z_m$ (notes Section 6):

- closed forms (Hurwitz $\zeta$, $\zeta'$, digamma) for a single factor with unbounded sides;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- the large-$n$ series, when the other points lie tens of steps away (checks J and O);
- otherwise, for each unbounded side, the Abel-Plana formula
```
with:
```markdown
- the large-$n$ series, when the other points lie tens of steps away (checks J and O);
- the Euler-Maclaurin formula, for unbounded sides with complex points (Section 9.2);
- otherwise, for each unbounded side, the Abel-Plana formula
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Without them the moments keep no digits at $\lvert \operatorname{Im} \xi_* \rvert = 10^{-4}$ and about 19 of 40 at $\lvert \operatorname{Im} \xi_* \rvert = 6$ (checks O and P).
```
with:
```markdown
Without them the moments keep no digits at $\lvert \operatorname{Im} \xi_* \rvert = 10^{-4}$ and about 19 of 40 at $\lvert \operatorname{Im} \xi_* \rvert = 6$ (checks O and P). With them a complex site costs 5 to 9 s (check P), so complex points take the Euler-Maclaurin route instead.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
With a data point other than at the right grid end, kernels 10 and 11 need outside points on summed sides (Section 9.1, M4): with $\theta > 0$ the point of the last output lies past the grid end, on a side that the data point sums over, and with $\theta = 0$ that output diverges.
```
with:
```markdown
With a data point other than at the right grid end and $\theta > 0$, the point of the last output of kernels 10 and 11 lies past the grid end, on a side that the data point sums over, so the right grid end guards it (Section 9.1). With $\theta = 0$ that output lies on the grid end and diverges (Section 13).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), and those of the complex points (2, 3), with one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ on Uniform grids and, on mapped grids, one set per output whose points lie within reach (Section 9.3).
```
with:
```markdown
Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), and those of the complex points (2, 3). On Uniform grids these are one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ at the complex site, and one set per gap at the grid ends less than 12 steps from the pair. Grid ends farther away fold the series of the pair and need no moments (Section 9.3). M4c sets them on mapped grids (Section 17).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
then kinks (rule 5 of Section 6.2), then grid ends and support boundaries. Points that coincide are one site
```
with:
```markdown
then kinks (rule 5 of Section 6.2), then grid ends and support boundaries, except that guards come first (below). Points that coincide are one site
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- A grid end leaves the kinks outside its stencil in $u$, earlier sites among them, and keeps their data factors in $w$. A kink outside a stencil is a polynomial on it.
- A point outside the range of the integral can lie on a side that a kernel or data site sums over, such as the kink of an output past the grid end. A kink there goes into $u$ at every site, since it is a polynomial on the range. Any other such point raises `NotImplementedError` (M4).
- A grid end or support boundary puts the outside points on its summed side into $u$, and after an earlier site every outside point. An outside point in $u$ within a stencil raises `NotImplementedError` (M4), since $u$ is not smooth there. A kink raises only strictly within, since on an end node of a stencil it is a polynomial on the stencil.
```
with:
```markdown
- A point outside the range of the integral can lie on a side that a site sums over, such as the point of an output past the grid end, or a complex point whose real part lies there. A range end with such a point beyond it, other than a kink, is a guard. Its site comes first, before the kernel points, and holds the outside points beyond it. The sites after it take it as an earlier one-sided site, which cuts their summed range there. Kernel points, data points and kinks then hold the outside points beyond their summed range. Of two guards, the support boundary comes first, else the lower grid end, and the second holds the outside points beyond both.
- A range end other than a guard holds the earlier sites' factors and the outside points within its stencil, and puts the other outside points into $u$. That costs order $k + 1$, the order of a regular end (Reach, below). If it holds a point behind it after earlier sites, it also holds the points that they hold, since its problem is then a later one. Otherwise it leaves the kinks outside its stencil in $u$, earlier sites among them, and keeps their data factors in $w$. A kink outside a stencil is a polynomial on it.
- A kink beyond a range end other than a guard goes into $u$, since it is a polynomial on the range, unless it lies strictly within a stencil. Then that range end becomes a guard, and the sites of the output start over.
- A point left in $u$ within a stencil, a kink only strictly within, raises `NotImplementedError`, since $u$ is not smooth there. With the guards, the support boundary first, this does not happen for the supports of Section 6.1.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Complex points** are within reach while they lie less than $R = \ln(2/\varepsilon)/(2\pi)$ steps from the axis, with $\varepsilon$ = `eps`: $3.04$, $4.51$ and $5.97$ steps for $10^{-8}$, $10^{-12}$ and $10^{-16}$, for every $k$. Leaving a pair $\lambda$ steps from the axis in $u$ costs about $2 e^{-2\pi\lambda}$ of the result.
```
with:
```markdown
- **Complex points** on Uniform grids are within reach at every distance, as real points are. Check O found that a pair $\lambda$ steps from the axis left in $u$ costs about $2 e^{-2\pi\lambda}$ of the result, which set $R = \ln(2/\varepsilon)/(2\pi)$ steps with $\varepsilon$ = `eps`: $3.04$, $4.51$ and $5.97$ steps for $10^{-8}$, $10^{-12}$ and $10^{-16}$, for every $k$. That holds only on a line away from other sites. Next to a grid end that leaves the pair in $u$, the error falls only like $\lambda^{-(k + 1)}$ (M4b). For the Lorentzian with $a = \lambda h$ on $[0, 1]$, with $h = 1/200$, $\theta = 0$ and the data $1$ and $r$, the largest errors are $6.9 \times 10^{-6}$, $2.3 \times 10^{-7}$, $2.0 \times 10^{-9}$ and $3.3 \times 10^{-12}$ at $\lambda = 6$, $10$, $20$ and $50$ for $k = 6$, and $5.9 \times 10^{-6}$, $4.3 \times 10^{-8}$, $3.0 \times 10^{-11}$ and $1.4 \times 10^{-15}$ for $k = 10$, against $10^{-14}$ to $10^{-16}$ in the middle of the grid. On mapped grids $R$ stays until M4c: pairs beyond it go into $u$, and nearer ones raise `NotImplementedError`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **A grid end with an earlier site and an outside point**, such as the far end of Abel's kernel on a Uniform grid, $N$ steps from $y$ and $N + 2n$ from $-y$, holds only the earlier site's factor, and the outside point goes into $u$, as in openAbel.
```
with:
```markdown
- **A range end other than a guard, with an earlier site and an outside point**, such as the far end of Abel's kernel on a Uniform grid, $N$ steps from $y$ and $N + 2n$ from $-y$, holds only the earlier site's factor, and the outside point goes into $u$, as in openAbel, unless it lies within the end's stencil.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Closed forms:** Hurwitz $\zeta$, $\zeta'$ and digamma (for principal values), for a single factor with unbounded sides. These give the universal weights. They also give the moments at the complex points of kernels 2 and 3. For the Lorentzian these are the one-sided sums from digamma and Hurwitz $\zeta$, shifted by the point's offset $\delta$ from the site's node. For the soft Coulomb kernel they are the nodes $1 \le \lvert j \rvert < J$, summed directly, and the rest from a Legendre series in $\rho = \lvert \delta + \mathrm{i} \lambda \rvert$ with Hurwitz constants, $J = \max(2, \lceil 2\rho \rceil)$. They take 10 to 170 ms per site, against 5 to 9 s by Abel-Plana (check P). Check P ran the Lorentzian's forms with the guard digits of check L, where 40 digits alone changed the correction by $10^{-36}$ at $\lambda = 10$ and by at most $10^{-41}$ for $\lambda \le 1$.
```
with:
```markdown
- **Closed forms:** Hurwitz $\zeta$, $\zeta'$ and digamma (for principal values), for a single factor with unbounded sides. These give the universal weights. Check P also found closed forms for the moments at the complex sites of kernels 2 and 3: for the Lorentzian the one-sided sums from digamma and Hurwitz $\zeta$, shifted by the point's offset $\delta$ from the site's node, and for the soft Coulomb kernel a Legendre series in $\rho = \lvert \delta + \mathrm{i} \lambda \rvert$ with Hurwitz constants. They serve only a site that holds one pair and nothing else, so the engine takes the Euler-Maclaurin route for complex points, and the tests take the Lorentzian's form as a reference (M4b).
- **Euler-Maclaurin:** for unbounded sides with complex points. The nodes up to $X$ are summed directly, with $X$ at least $D \ln 10/(2\pi) + 2$ steps past the site and every pair at $D$ digits. The Euler-Maclaurin series of the Taylor expansion of $w$ at $X$ gives the rest, less the integral of $w$ up to $X$. That integral has a closed form where $w$ is a single pair without logs, and otherwise takes tanh-sinh quadrature, graded towards the pairs. The route runs at $20 \log_{10}(n + 21) + 20$ more digits, with $n$ the steps to the farthest pair ahead on the summed side, $0$ for none. At the complex site it agrees with the Lorentzian's form to $10^{-34}$ from $10^{-4}$ to $3$ steps from the axis, and to $10^{-36}$ on one side. At the soft Coulomb kernel's branch points behind the first node it agrees with Abel-Plana to $10^{-36}$. It takes 30 to 150 ms per complex site, against 5 to 9 s by Abel-Plana (check P), and 33 to 37 ms per gap at a grid end.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Abel-Plana:** for unbounded sides with other points within reach, which covers merging pairs and complex points near the axis. It needs $w$ analytic from the first node of each side on. That holds when the other points lie outside the summed range, as they do for all 20 built-ins.
```
with:
```markdown
- **Abel-Plana:** for unbounded sides with other real points within reach, which covers merging pairs. It needs $w$ analytic from the first node of each side on. That holds when the other points lie outside the summed range, as the guards and cuts of Section 9.1 ensure.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
The tests check the series, the closed forms at complex points and Abel-Plana against each other (checks O and P).
```
with:
```markdown
The tests check the series, Abel-Plana and the Euler-Maclaurin route against each other and against the Lorentzian's closed form (checks O and P).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| per site, closed forms | complex points of kernels 2 and 3 within reach on mapped grids, whose offset changes from output to output | 10 to 170 ms per site (check P) |
```
with:
```markdown
| per site, Euler-Maclaurin | complex points on Uniform grids: one problem per $\lambda$ and $\theta$ at the complex site, one per gap at a grid end less than 12 steps from the pair, and one per output at a data point | 30 to 150 ms per complex site, 33 to 37 ms per gap, 0.8 to 2.7 s per output at a data point (M4b) |
| folded | grid ends whose earlier points, complex points among them, all lie at least 12 steps away | 1 to 4 ms per output, without moments (M4b) |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
A free exponent (kernel 15) takes Abel-Plana at every site (check N).
```
with:
```markdown
A free exponent (kernel 15) takes Abel-Plana at every site (check N). A grid end whose earlier points, complex points among them, all lie at least 12 steps away folds their series: it expands their product at the end and sums the 40 terms beyond it as in the large-$n$ series, with the weights of each term from Hurwitz $\zeta$, cached per $\theta$, side and stencil. The folded weights agree with the solved ones to $10^{-20}$ relative to the largest weight for $k \le 19$ (M4b). Complex points have no rows in $1/n$. Neither do a guard that holds points beyond both range ends, nor a range end with two or more earlier or outside factors. They take the large-$n$ series where every other point is at least 30 steps away, under 0.1 s per output, and otherwise 1 to 3 s per output.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Per-site moments of complex points on mapped grids stay in memory rather than in cache files: they cost 10 to 170 ms each, and a plan needs one set per output whose points lie within reach (check P).
```
with:
```markdown
Moments of complex points on Uniform grids go into the cache files like all others. M4c decides whether the per-output moments on mapped grids stay in memory instead (check P).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
   - a declared point in the grid's real range, or a complex point $\tau$ within reach of it (Section 9.1), whose site is the node nearest $\operatorname{Re} \tau$ (check P);
```
with:
```markdown
   - a declared point in the grid's real range, or, on Uniform grids, a complex point $\tau$ whose real part lies in the range of the integral. The site of $\tau$ is the node of that range nearest $\operatorname{Re} \tau$, and it joins a real site on that node (check P). A complex point beyond the range acts as an outside point (Section 9.1);
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
(kernels 10 and 11 with $\theta = 0$). The `NotImplementedError` for the point of an output past the grid end on a summed side (Section 9.1) suggests `output_shift=0` only where that point converges on the grid end, so not for kernels 10 and 11.
```
with:
```markdown
(kernels 10 and 11 with $\theta = 0$).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
M4 gets several, M4a first: the built-ins 4, 7, 9, 10 and 11 on Uniform grids.
```
with:
```markdown
M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with the built-ins 16 to 20, kernels 12 to 16 on Atomic grids and `Fitted`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
per-site moments at complex points (the shifted digamma forms for kernel 2, the Legendre series for kernel 3)
```
with:
```markdown
moments at complex points by Euler-Maclaurin (Section 9.2)
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Its uniform accuracy near grid ends passes for kernels 4, 7, 9, 10 and 11 (M4, below)
```
with:
```markdown
Its uniform accuracy near grid ends passes for kernels 4, 7, 9, 10 and 11 (M4a, below)
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
The weights agree with Wu's coefficients, and the node on a complex site goes into $C$ (Section 10, step 7; check L).
```
with:
```markdown
The weights agree with Wu's coefficients, and the node on a complex site goes into $C$ (Section 10, step 7; check L). M4b ran it end to end on Uniform grids (below).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Item 6** passes, but v1 needs no table: per-site closed forms give the moments at complex points on mapped grids as fast as a lookup, with nothing to build or ship (Sections 9.2 and 9.3; check P).
```
with:
```markdown
- **Item 6** passes, but v1 needs no table: per-site moments serve complex points on mapped grids, with nothing to build or ship (Sections 9.2 and 9.3; check P). Check P took closed forms at 10 to 170 ms per site. The Euler-Maclaurin route takes 30 to 150 ms per site on Uniform grids, and M4c measures it on mapped grids.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Run in M4.** Kernels 4, 7, 9, 10 and 11
```
with:
```markdown
**Run in M4a.** Kernels 4, 7, 9, 10 and 11
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
With a data point other than at the right grid end they wait for M4 (Section 6.5).
```
with:
```markdown
With a data point other than at the right grid end, the guards of M4b make kernel 10 exact for polynomials of degree 4 (below).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Not run.** The milestone named with each case
```
with:
```markdown
**Run in M4b.** Kernels 2 and 3 pass criteria 2 and 3 on Uniform grids for $k = 2$, $6$ and $10$, with $a = \varepsilon = 10^{-4}$ at $h = 1/8$ and $1/16$, the data $e^{-r^2}$ on $[-6, 6]$ and the outputs $\lvert y \rvert \le 1$ (item 2).

- The observed orders are $1.99$ to $2.17$, $5.95$ to $6.15$ and $9.87$ to $10.05$. With the outputs on nodes, the Lorentzian's are $1.00$, $4.98$ and $8.88$, order $k - 1$ as criterion 3 allows.
- From $10^{-4}$ to $10$ steps from the axis the relative errors at $h = 1/16$ are at most $9.7 \times 10^{-4}$, $5.4 \times 10^{-8}$ and $8.3 \times 10^{-12}$ for $k = 2$, $6$ and $10$, and $4.4 \times 10^{-16}$ at 10 steps.
- A pair left in $u$ at a grid end costs about $\lambda^{-(k + 1)}$ of the result, so every site holds every pair on Uniform grids (Section 9.1).
- The guards make the rule exact for polynomials of degree 4 at $k = 6$ to rounding, in cases where M4a raised: kernel 10 with a data point and $\theta = \tfrac12$, and kinks and points within stencils. A range end other than a guard that leaves an outside point in $u$ keeps order $k + 1$: $1.1 \times 10^{-9}$ and $1.3 \times 10^{-7}$ at $h = 0.05$ (Section 9.1).

**Not run.** The milestone named with each case
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- A complex site within reach of a grid end, or of its mirror under parity (M4).
```
with:
```markdown
- A complex site within reach of the mirror of a grid end under parity (M4).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- Complex points on Sinh and Atomic grids end to end, where check P checked only the maps (M4).
```
with:
```markdown
- Complex points on Sinh and Atomic grids end to end, where check P checked only the maps (M4c).
```

- [ ] **Step 2: Run every test**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `1027 passed, 1 xfailed`, in about 17 min. It runs the slow tests too, among them the FMMs at $n = 10^6$.

- [ ] **Step 3: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): describe complex points by Euler-Maclaurin and the guards of range ends" \
  -m "Kernels 2 and 3 pass item 2 on Uniform grids, and every site holds every complex pair. M4c takes complex points on mapped grids."
git log --oneline -1
git status --short
```
Expected: the commit hooks pass or skip, and the new commit; `git status --short` prints nothing. This ends M4b.
