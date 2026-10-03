# M4c: Complex Points on Mapped Grids Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Take complex points on Sinh, Log and Atomic grids, and run kernels 12 to 15 on Atomic grids, the third part of milestone M4 (spec Section 17). Kernels 2 and 3 meet criteria 2 and 3 on a Sinh line for $k \in \{2, 6, 10\}$ and on Log and Atomic grids for $k \in \{2, 6\}$, held to tolerances at $k = 10$ there. Kernels 12 to 15 do the same on Atomic grids. Math items 4 and 6 pass end to end.

**Architecture:** A pair keeps its weights in $t$, and $u$ holds $\lvert Q \rvert^{\alpha}$, where $Q$ is the map's difference quotient, now taken at complex points (Task 1). Pairs within $R$ steps of the axis take sites as on Uniform grids, and $u$ takes the farther ones. A real point that the map sends off the axis stays in $u$ (Task 2). Range ends hold the far pairs within end reach, where $u$ would cost more than `eps` (Task 3). Complex points move to nodes only by rounding (Task 4). Tasks 5 and 6 run kernels 2 and 3, and kernels 12 to 15, on the mapped grids, and Task 7 puts the measurements into the spec.

**Tech Stack:** Python 3.14, NumPy, SciPy, mpmath (the weight engine, and the references in the tests), pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 3 (criteria 2 and 3), 4.2, 6.5, 7, 9.1, 9.3, 9.5, 10, 13, 14, 17 and 18 (items 4 and 6).

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of master `ab943c3` with Python 3.14.2. The repository's pre-commit hooks passed over every file the tasks change and left them as they were. Master has since moved to `d06c9e1`, which changes only a CI workflow. The Expected lines come from that run. Some of them were taken on an earlier copy of the branch whose code differs from this plan's only in a comment and two docstrings. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed after every task. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`). The timings in the Expected lines are throttled and were taken with other work on the machine, so they can differ by a factor of 2. The runs that must fail pass `--continue-on-collection-errors`, because some test files fail to import until the task adds a name. Without it, pytest stops after collecting and runs no test.

**Terms.**
- $g = Tf + Cf$: $T$ is the plain trapezoidal rule and $C$ the sparse corrections (spec Section 10).
- A site is a place where $C$ corrects, with a local problem and weights on a stencil. Sites rank as kernel points (`KERNEL`), data points (`DATA`), kinks (`KINK`) and range ends (`END`). They are corrected in that order, with the guards first (Section 9.1). $W$ is the product of the factors that a site holds. $u$ is the smooth rest: the coefficient, the later sites, the far points and the map's slope.
- A mapped grid is uniform in $t$, with $r = \varphi(t)$: `Log` ($r_0 e^t$), `Sinh` ($r_0 \sinh t$), `Atomic` ($r_0 (e^t - 1)$) and user maps (`Mapped`). A point $\sigma$ lies at $\tau = \varphi^{-1}(\sigma)$, $\lambda = \lvert \operatorname{Im} \tau \rvert / h$ steps from the axis. $Q(t, \tau) = (\varphi(t) - \varphi(\tau))/(t - \tau)$ is `Map.ratio`, with $Q = \varphi'(\tau)$ where they meet.
- A complex point $\sigma$ declares $\lvert r - \sigma \rvert^{\alpha} = \bigl((r - \sigma)(r - \bar\sigma)\bigr)^{\alpha/2}$, one conjugate pair (Section 6.1). On a mapped grid that is $\lvert t - \tau \rvert^{\alpha} \lvert Q(t, \tau) \rvert^{\alpha}$ at real $t$: the site holds the first factor in $W$, as on a Uniform grid, and $u$ takes the second. In the weight engine the pair is a `Factor` with `lift` $\lambda$ above 0. Its offset from the nodes changes from output to output, so its moments are computed per output.
- A real point that the map sends off the axis, such as Abel's $-y$ on a Log grid at $\operatorname{Im} \tau = \pi$, is singular at $\tau$ and at $\bar\tau$ with its whole exponent $\alpha$. $\lvert t - \tau \rvert^{\alpha}$ has $\alpha/2$ at each, so a site cannot hold it.
- The reach $R = \ln(2/\varepsilon)/(2\pi)$ steps, $5.48$ at the default `eps` $= 10u$: a pair farther from the axis costs less than $\varepsilon$ in $u$, away from range ends (check O).
- End reach $R_{\mathrm{end}} = (10^{\max(0, k - 5)}/\varepsilon)^{1/(k + 1)}$ steps: $7.66 \times 10^4$, $172.3$ and $61.2$ at $k = 2$, $6$ and $10$. A pair $\rho$ steps from a range end that leaves it in $u$ costs about $10^{\max(0, k - 5)} \rho^{-(k + 1)}$ there.
- A guard is a range end with an outside point beyond it, other than a kink (M4b). An outside point is the point of a factor outside the range of the integral.
- The kinds of local problems: "universal", "outside" (outside or complex points only), "boundary" (a range end that takes minus the sums beyond it) and "later" (after earlier sites).
- The fold: a range end whose points all lie at least 12 steps away (`FOLD_GAP`) expands their product at the end and sums the series term by term, with weights from Hurwitz $\zeta$ and no moments (M4b).
- The error measures of the tests:
  - for kernels 2 and 3 on a line, the largest error over the outputs $\lvert y \rvert \le 1$ with the data $e^{-r^2}$, relative to $\lvert \text{exact} \rvert$, since both kernels are positive;
  - for kernels 2 and 3 on Log and Atomic grids, with the data $f = 1$, the largest errors relative to $\lvert \text{exact} \rvert$ near the grid start, near its end and away from both, where near means within $1$ in $t$ on Log grids and within $0.5$ on Atomic grids;
  - for kernels 12 to 15, the same three, relative to the output or to $\sum \lvert K f \rvert$, whichever is larger;
  - in the planner tests, relative per output.

## Global Constraints

- Criterion 2 (Section 3): "**Order.** For every built-in kernel on every grid it supports, with smooth reference data, the observed order between $h$ and $h/2$, at the outputs a fixed distance from every meeting point (Section 8), is at most $0.3$ below the order the rule predicts for the least regular site ($k + 1 + \alpha$, with the error divided by $\lvert \log h \rvert^{p}$ at sites with $p$ log factors), until the data resolution or rounding limits it." and "Near meeting points criterion 3 applies, and its exception for the Lorentzian holds here too."
- Criterion 3 (Section 3): "**Uniform accuracy.** Near merging points, grid ends and declared points the accuracy is uniform in the number of steps $n$ to the meeting: the largest error over the outputs within a fixed distance of it has an observed order of at least $k - 0.3$ between $h$ and $h/2$ (check M), until the data resolution or rounding limits it.", "The Lorentzian is the exception: with the output on a node and a fixed $a < h$, its error is proportional to $a/h$, so its observed order is $k - 1$ (checks L and P)." and "At $k = 10$ on Log grids the errors near the ends approach their order so slowly that rounding sets in first, so there they are held to tolerances (Section 14)." Tasks 5 and 6 hold them to tolerances on Atomic grids too, and Task 7 adds those grids to the sentence.
- The built-ins (Section 6.5): "| 2 | `lorentzian(a)` | $\frac{a}{\pi ((y - r)^2 + a^2)}$ | poles at $y \pm \mathrm{i} a$ | difference | `Uniform` | Voigt |", "| 3 | `soft_coulomb(eps)` | $((y - r)^2 + \varepsilon^2)^{-1/2}$ | branch points at $y \pm \mathrm{i} \varepsilon$ | difference | `Uniform` | mpmath |", and the rows 12 to 15 (`abel()`, `abel_inverse_kernel()`, `cormack(n)` and `erdelyi_kober(nu)`, natural grid `Log`), among them "| 14 | `cormack(n)` | $\frac{2r\, T_n(y/r)}{\sqrt{r^2 - y^2}}$, $r > y$ | as 12, and a pole of order $n - 1$ at $r = 0$ for $n \ge 2$ | homogeneous, $q = 0$ | `Log` | Hermite times Gaussian |". Under Grids: "Each built-in lists the grids it supports, and the accuracy tests cover exactly those." and "Kernels 12 to 16 support Atomic grids (check N); kernels 17 and 20 do not in v1 (math item 4)." Task 7 adds that kernels 2 and 3 support Uniform, Sinh, Log and Atomic grids.
- Maps (Section 4.2): "A map keeps the type of each singular point and moves its location. The factor $\lvert \varphi(t) - \varphi(\tau) \rvert^{\alpha}$ is $\lvert t - \tau \rvert^{\alpha}$ times a smooth factor, so the same weights apply in $t$ and the distortion goes into $u$ (check C)." and "The complex points $y \pm \mathrm{i} a$ of kernels 2 and 3 ($a = \varepsilon$ for kernel 3) land at $\tau = \varphi^{-1}(y + \mathrm{i} a)$, $\lambda = \lvert \operatorname{Im} \tau \rvert / h$ steps from the axis." Task 7 adds the exception of real points that the map sends off the axis (Spec changes for review, item 1).
- Reach (Section 9.1): "**Complex points** on Uniform grids are within reach at every distance, as real points are." and "On mapped grids $R$ stays until M4c: pairs beyond it go into $u$, and nearer ones raise `NotImplementedError`." Task 7 replaces the second (item 1).
- Sites (Section 10, step 5): "a declared point in the grid's real range, or, on Uniform grids, a complex point $\tau$ whose real part lies in the range of the integral. The site of $\tau$ is the node of that range nearest $\operatorname{Re} \tau$, and it joins a real site on that node (check P). A complex point beyond the range acts as an outside point (Section 9.1);" Task 7 extends it to mapped grids within $R$ (item 1).
- Cache (Section 9.5): "Moments of complex points on Uniform grids go into the cache files like all others. M4c decides whether the per-output moments on mapped grids stay in memory instead (check P)." Task 7 records the decision (item 2). Shipped tables (Section 6.5): "M4c sets them on mapped grids (Section 17)."
- Errors (Section 13): "`Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change." It checks "**Unmappable points:** a declared point that the map cannot send to $t$." Task 7 adds the real points that a map sends off the axis within $R$.
- Tests (Section 14): "As in openAbel, tolerances are 5 times the measured error, rounded up to a power of ten.", "The default run covers each kernel on its natural grid. The full matrix is marked slow.", "At $k = 10$ on Log grids, where rounding comes first, the largest errors near and far are held to tolerances at one step size instead." and "Complex points are tested from $10^{-4}$ to $10$ steps from the axis."
- M4 (Section 17): "M4c, complex points on mapped grids (item 6), with the built-ins 16 to 20, kernels 12 to 16 on Atomic grids and `Fitted`." and the M4 row's "criteria 2 and 3 for every built-in on every grid it supports". This plan is the first half of that M4c, and Task 7 names the rest M4d (item 4).
- Items 4 and 6 (Section 18): "| 4 | Non-integer gaps on Atomic grids | kernels with a point at $-y$ (12 to 17, 20) on Atomic grids | accuracy, and cost of per-site weights | Atomic support for those kernels leaves v1 |" and "| 6 | Chebyshev in a parameter | complex points on mapped grids (2, 3 on Log, Sinh, Atomic) | interpolated moments against direct ones | those kernel and grid pairs leave v1 |"; the verdict "**Item 6** passes, but v1 needs no table: per-site moments serve complex points on mapped grids, with nothing to build or ship (Sections 9.2 and 9.3; check P). Check P took closed forms at 10 to 170 ms per site. The Euler-Maclaurin route takes 30 to 150 ms per site on Uniform grids, and M4c measures it on mapped grids."; and under Not run, "`cormack(n)` with $n \ge 3$ on Atomic grids, and for $n \ge 2$ its pole at the grid start of Uniform and Sinh grids (M4)." and "Complex points on Sinh and Atomic grids end to end, where check P checked only the maps (M4c)." M4c runs items 4 and 6 end to end.
- Scope: what lies beyond M4c still raises `NotImplementedError` naming its milestone: parity (M4), extra families of the data and limit rows (M5), the FFT backend (M6). A real point that the map sends off the axis within $R$ raises it too, outside v1, with the step that moves it beyond reach.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check` and `ty check src tests`. pytest runs with `-m 'not slow' --strict-markers`, and the slow workflow with `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only.
- Git: the branch `m4c-mapped-complex-points` from an up-to-date master, with one commit per task and no attribution lines in commit messages. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **Pairs at any distance from the axis on mapped grids.** A pair within $R$ takes a site, and a farther one goes into $u$, except near range ends. The error must not jump at any distance: from $10^{-4}$ to $10$ steps from the axis on a Sinh line, at $a = 10^{-3}$ on Log and Atomic grids, and 9 steps off the axis next to both ends of Log, Sinh and user-mapped grids. Pinned in Task 2, Step 1 (`test_complex_point_within_reach_of_a_mapped_grid_is_a_site`), Task 3, Step 1 (`test_range_ends_hold_far_complex_points_within_end_reach` and `test_only_range_ends_within_end_reach_hold_far_complex_points`) and Task 5, Step 1 (`test_complex_points_hold_from_1e_4_to_10_steps_from_the_axis` on the Sinh line, `test_complex_points_on_radial_grids_reach_order_k` and `test_complex_points_on_radial_grids_are_held_to_tolerances_at_order_10`).
2. **Real points that the map sends off the axis.** Abel's $-y$ lies $\pi/h$ steps above the axis on Log grids. A site must never hold it, a range end included, and within $R$ the planner must raise a `NotImplementedError` that names the step which moves it beyond reach, never give silent errors. Pinned in Task 2, Step 1 (the `[real-sent-off-the-axis]` case of `test_planner_rejects`) and Task 3, Step 1 (`test_range_ends_leave_real_points_off_the_axis_in_u`).
3. **User maps at complex points.** A `Mapped` grid has no closed-form quotient, so `Map.ratio` must keep full precision at complex $\tau$ from $10^{-7}$ to $1.5$ off the axis, and at real points $10^{-9}$ apart. Pinned in Task 1, Step 1 (the `[mapped]` cases of `test_ratio_takes_complex_points` and `test_ratio_keeps_full_precision_for_close_points`) and Task 2, Step 1 (the `[mapped]` cases of `test_complex_point_within_reach_of_a_mapped_grid_is_a_site`).
4. **Complex points next to nodes.** On a Log grid the Lorentzian's pair at a node lies about $a^2/2$ past it in $t$, $8 \times 10^{-12}$ steps at $a = 10^{-6}$: far below a step, but above rounding. Moving it to the node must not cost $a/\pi$ of the result. Pinned in Task 4, Step 1 (`test_a_complex_point_moves_to_a_node_only_by_rounding`).
5. **Zeros of the data at $r = 0$ on Atomic grids.** Atomic grids reach $r = 0$, where the data of kernel 13 and of `cormack(3)` vanish and the kernels do not. Declared as a data form, the zero must keep their orders near the grid start. Pinned in Task 6, Step 1 (the `atomic` cases of `test_orders_on_the_supported_grids` and `test_order_10_is_held_to_tolerances`, which declare it by `declared`).

## Spec changes for review

Task 7 puts these changes into the spec, as blocks you can read there. Each follows from a measurement in this plan's scratch run. The first four need your decision.

1. **Reach on mapped grids, and end reach** (Sections 4.2, 9.1 and 10). On mapped grids the pairs move with the output, so a site that holds a pair needs moments per output. Sites hold the pairs within $R$, as check O set it, and $u$ takes the others: away from range ends that costs $2 e^{-2\pi\lambda}$, below `eps` beyond $R$. At a range end a pair $\rho$ steps away costs about $10^{\max(0, k - 5)} \rho^{-(k + 1)}$ in $u$, so range ends other than guards hold the pairs within $R_{\mathrm{end}}$ steps, in the range or past the end. A pair 9 steps off the axis then has errors up to $9.8 \times 10^{-9}$, against $1.2 \times 10^{-6}$ when the ends leave it in $u$ (Task 3). A real point that the map sends off the axis stays in $u$, and within $R$ the planner raises. **I recommend** accepting this. One alternative is that every site holds every pair, as on Uniform grids, at moments per output and site. Another is range ends that hold the real points sent off the axis: for Abel's kernel at $k = 2$ and $h = 1/32$ that changed the end errors by under 1 % ($1.67 \times 10^{-4}$ against $1.68 \times 10^{-4}$), and planning at $n = 10001$ took $42.7$ s instead of $12.6$ s.
2. **Per-output moments go into the cache files** (Sections 9.3 and 9.5). On mapped grids a complex point within $R$ takes a problem per output. For kernels 2 and 3 at $k = 6$ and $h = 1/32$ on the grids of Task 5, a problem took 64 to 75 ms on one thread on average and at most 134 ms, and its file of about 5 kB loaded in about 0.06 ms. A plan with 163 to 265 such problems then took 0.6 to 1.1 s, from memory or from the files alike. **I recommend** the cache files, as for every other problem. The alternative is memory only, as check P left open, which computes them again in every process.
3. **Zeros of the data at $r = 0$ are declared on Atomic grids** (Section 6.5, Declarations). Atomic grids reach $r = 0$. There `cormack(3)` has a pole of order 2 that the data's zero $r^3$ cancels, and kernel 13 meets the zero $r$ of its data at $y = 0$. Declared as a data form, `power(3, at=0)` for `cormack(3)`, the zero joins the site at $r = 0$. Undeclared, kernel 13 at $\theta = 0$ raises `ValueError` (the integral diverges at $y = 0$), and the order of `cormack(3)` near the grid start at $k = 6$ drops from $6.65$ to $4.24$ at $\theta = \tfrac12$ and to $5.33$ at $\theta = 0$, below the $5.7$ of criterion 3 (Task 6, Step 2). **I recommend** accepting this. The alternative leaves the zeros undeclared, with the lower orders near the grid start, and kernel 13 at $\theta = \tfrac12$ only.
4. **M4c and M4d** (Section 17). M4c, this plan, takes complex points on mapped grids, with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids. M4d takes the built-ins 16 to 20, kernel 16 on Atomic grids, `Fitted` and `cormack(n)` for $n \ge 4$. The cases under Not run name M4d. **I recommend** accepting this. The alternative is one M4c with all of them.
5. **Descriptive changes:**
   - 3: criterion 3 holds Log and Atomic grids to tolerances at $k = 10$;
   - 4.2: real points that the map sends off the axis; the pairs within $R$ take sites;
   - 6.5: kernels 2 and 3 support Uniform, Sinh, Log and Atomic grids; the zeros of the data on Atomic grids; the shipped tables on mapped grids;
   - 7: the difference quotient $Q$ at complex points, with Gauss-Legendre for user maps;
   - 9.1: the reach on mapped grids, with end reach;
   - 9.3: the Euler-Maclaurin row on mapped grids and its cost per output; the fold at range ends with points straight above them;
   - 9.5: the moments of complex points on mapped grids go into the cache files;
   - 10: step 5 on mapped grids; step 6, complex points move only by rounding; the plan time on mapped grids;
   - 13: real points that the map sends off the axis within $R$;
   - 14: Log and Atomic grids at $k = 10$; complex points on a Sinh line and on Log and Atomic grids;
   - 17: M4c and M4d;
   - 18: item 4 adds "M4c ran kernels 12 to 15 on Atomic grids end to end (below)."; item 6 gives the cost on mapped grids; the block "Run in M4c"; the cases under Not run name M4d, `cormack(n)` from $n \ge 4$, and the last case goes.

---

### Task 1: Difference quotients at complex points

**Files:**
- Modify: `src/openconv/grids.py`
- Test: `tests/test_grids.py`
- Add to git: `docs/superpowers/plans/2026-10-02-m4c-mapped-complex-points.md`

**Interfaces:**
- Consumes, from M4b: `Map(phi, dphi, inverse, quotient=None)` with `ratio(t, tau)`, the maps `exponential(r0)`, `hyperbolic(r0)` and `shifted_exponential(r0)` of `openconv.grids`, whose quotients use `exprel` of `scipy.special`, and the grids `Uniform`, `Log`, `Sinh`, `Atomic` and `Mapped`.
- Produces, in `openconv.grids`:
  - `GAUSS`: the 20 Gauss-Legendre nodes and weights on $[0, 1]$.
  - `Map.ratio(t, tau)`: $Q(t, \tau)$ for real `t` and real or complex `tau`, complex where `tau` is. Without a quotient, within $1$ of $\tau$ it is the mean of $\varphi'$ on the segment from $\tau$ to $t$ by `GAUSS`, which is $\varphi'(\tau)$ where they meet.
  - `_exprel(z)` and `_sinhc(z)`: $(e^z - 1)/z$ and $\sinh z / z$, $1$ at $z = 0$, for real or complex `z`. The quotients of the three maps take complex `tau` with them, and `_real` is gone.

**Decisions.**
- Task 2 puts $\lvert Q(t, \tau) \rvert^{\alpha}$ into $u$, and $\ln(h \lvert Q \rvert)$ into the logs, at complex $\tau$. Before this task the quotients cast $\tau$ to real with a `ComplexWarning`, off by $0.56$ to $0.77$ of $Q$ in the test.
- A user map has no quotient in closed form, and $(\varphi(t) - \varphi(\tau))/(t - \tau)$ cancels digits as $t$ nears $\tau$: $5.4 \times 10^{-8}$ of $Q$ at $10^{-9}$ apart. Within $1$ of $\tau$ the mean of $\varphi'$ by 20-point Gauss-Legendre replaces it, which is exact for polynomials up to degree 39.
- At real points the closed forms of the built-in maps give the values of M4b: real arguments still take SciPy's `exprel`.
- Measured: at most $3.7 \times 10^{-16}$ of $Q$ over the points of `test_ratio_takes_complex_points` on all five grids, from $10^{-7}$ to $1.5$ off the axis and from $10^{-7}$ to $2$ away, and $2.2 \times 10^{-16}$ at real points $10^{-9}$ apart.
- `test_ratio_keeps_full_precision_for_close_points` now covers the user map too, at node 7 ($t = 0.4$): at node 5 ($t = 0$) $\sinh$ is nearly linear and cancels no digits.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is behind 'origin/master' by 1 commit, and can be fast-forwarded.`, then the fast-forward `ab943c3..d06c9e1` (or further, over later Dependabot merges; `Already up to date.` if master has them already); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-02-m4c-mapped-complex-points.md` only; then the last commit `d06c9e1 ci: run one docs deploy at a time` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m4c-mapped-complex-points`
Expected: `Switched to a new branch 'm4c-mapped-complex-points'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-02-m4c-mapped-complex-points.md
git commit -q -m "docs: add the M4c plan (complex points on mapped grids)"
git log --oneline -1
```
Expected: the new commit `docs: add the M4c plan (complex points on mapped grids)`.

- [ ] **Step 3: Write the failing tests**

In `tests/test_grids.py`, replace:
```python
from fractions import Fraction

import numpy as np
import pytest
```
with:
```python
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest
```

In `tests/test_grids.py`, replace:
```python
    grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=0.2, n=12, t0=-1.0),
]
IDS = ["uniform", "log", "sinh", "atomic", "mapped"]


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
```
with:
```python
    grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=0.2, n=12, t0=-1.0),
]
IDS = ["uniform", "log", "sinh", "atomic", "mapped"]
PHI = [  # the maps of GRIDS in mpmath
    lambda t: t,
    lambda t: 1e-3 * mp.exp(t),
    lambda t: 0.05 * mp.sinh(t),
    lambda t: 0.05 * mp.expm1(t),
    mp.sinh,
]


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
```

In `tests/test_grids.py`, replace:
```python
    assert np.allclose(grid.map.ratio(grid.t, grid.t), grid.map.dphi(grid.t), rtol=1e-15, atol=0)


@pytest.mark.parametrize("grid", GRIDS[:4], ids=IDS[:4])
def test_ratio_keeps_full_precision_for_close_points(grid):
    tau = grid.t[5]
    t = tau + 1e-9
    exact = grid.map.dphi(tau + 0.5e-9)  # the quotient of an analytic map, to O(d^2)
    assert abs(grid.map.ratio(np.array([t]), np.array([tau]))[0] / exact - 1) < 1e-15


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
```
with:
```python
    assert np.allclose(grid.map.ratio(grid.t, grid.t), grid.map.dphi(grid.t), rtol=1e-15, atol=0)


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_ratio_keeps_full_precision_for_close_points(grid):
    tau = grid.t[7]  # where the map of Mapped is not nearly linear
    t = tau + 1e-9
    exact = grid.map.dphi(tau + 0.5e-9)  # the quotient of an analytic map, to O(d^2)
    assert abs(grid.map.ratio(np.array([t]), np.array([tau]))[0] / exact - 1) < 1e-15


@pytest.mark.parametrize(("grid", "phi"), list(zip(GRIDS, PHI, strict=True)), ids=IDS)
def test_ratio_takes_complex_points(grid, phi):
    """u holds |Q(t, tau)|^alpha for a complex point tau (spec Section 10): 1e-7 to 1.5 off the axis, 1e-7 to 2 away."""
    worst = 0.0
    with mp.workdps(40):
        for tau in (1.0 + 1e-6j, 1.0 + 3e-3j, 0.3 + 1.5j, 2.0 + 0.01j, 1e-7j):
            for d in (1e-7, 1e-4, 0.1, 2.0, -3e-6):
                t = tau.real + d
                exact = complex((phi(mp.mpf(t)) - phi(mp.mpc(tau))) / (mp.mpf(t) - mp.mpc(tau)))
                worst = max(worst, abs(grid.map.ratio(np.array([t]), np.array([tau]))[0] / exact - 1))
    assert worst < 1e-14


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
```

- [ ] **Step 4: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_grids.py`
Expected: `5 failed, 60 passed, 4 warnings`: `test_ratio_keeps_full_precision_for_close_points[mapped]` with `assert np.float64(5.431995553362157e-08) < 1e-15`; `test_ratio_takes_complex_points` with `assert np.float64(0.7749183448508019) < 1e-14` for `[log]` and `[atomic]`, `0.5563426826977954` for `[sinh]` and `0.5563426826977952` for `[mapped]`. The warnings are `ComplexWarning: Casting complex values to real discards the imaginary part`.

- [ ] **Step 5: Take complex points in the difference quotients**

In `src/openconv/grids.py`, replace:
```python
MIN_NODES = 2
MAX_NODES = 10**11  # 800 GB for the nodes alone


@dataclass(frozen=True)
```
with:
```python
MIN_NODES = 2
MAX_NODES = 10**11  # 800 GB for the nodes alone
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(20)
GAUSS = ((_NODES + 1) / 2, _WEIGHTS / 2)  # Gauss-Legendre on [0, 1], for the ratio of a user map


@dataclass(frozen=True)
```

In `src/openconv/grids.py`, replace:
```python
    quotient: Function | None = None

    def ratio(self, t: np.ndarray, tau: np.ndarray) -> np.ndarray:
        """(phi(t) - phi(tau)) / (t - tau) for real t and tau, and phi'(tau) where they meet."""
        if self.quotient is not None:
            return self.quotient(t, tau)
        t, tau = np.broadcast_arrays(np.asarray(t, float), np.asarray(tau, float))
        d = t - tau
        meet = np.abs(d) <= 1e-12 * np.maximum(1.0, np.abs(tau))
        with np.errstate(all="ignore"):
            q = (self.phi(t) - self.phi(tau)) / np.where(meet, 1.0, d)
        return np.where(meet, self.dphi(tau), q)


def _frozen(x: np.ndarray) -> np.ndarray:
```
with:
```python
    quotient: Function | None = None

    def ratio(self, t: np.ndarray, tau: np.ndarray) -> np.ndarray:
        """(phi(t) - phi(tau)) / (t - tau) for real t and real or complex tau, and phi'(tau) where they meet.

        Without a quotient, within a unit of tau it is the mean of phi' on the segment by Gauss-Legendre.
        """
        if self.quotient is not None:
            return self.quotient(t, tau)
        t, tau = np.broadcast_arrays(np.asarray(t, float), np.asarray(tau))
        d = t - tau
        near = np.abs(d) <= 1
        s, w = GAUSS
        with np.errstate(all="ignore"):
            q = (self.phi(t) - self.phi(tau)) / np.where(near, 1.0, d)
            mean = (self.dphi(tau[..., None] + d[..., None] * s) * w).sum(axis=-1)
        return np.where(near, mean, q)


def _frozen(x: np.ndarray) -> np.ndarray:
```

In `src/openconv/grids.py`, replace:
```python
    return a


def _real(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, float)


def _sinhc(x: np.ndarray) -> np.ndarray:
    return (exprel(x) + exprel(-x)) / 2


def _log(z: np.ndarray) -> np.ndarray:
```
with:
```python
    return a


def _exprel(z: np.ndarray) -> np.ndarray:
    """(e^z - 1) / z, and 1 at z = 0, for real or complex z."""
    z = np.asarray(z)
    if not np.iscomplexobj(z):
        return exprel(z)
    zero = z == 0
    return np.where(zero, 1.0, np.expm1(z) / np.where(zero, 1.0, z))


def _sinhc(z: np.ndarray) -> np.ndarray:
    """sinh(z) / z, and 1 at z = 0, for real or complex z."""
    z = np.asarray(z)
    if not np.iscomplexobj(z):
        return (exprel(z) + exprel(-z)) / 2
    zero = z == 0
    return np.where(zero, 1.0, np.sinh(z) / np.where(zero, 1.0, z))


def _log(z: np.ndarray) -> np.ndarray:
```

In `src/openconv/grids.py`, replace:
```python
        phi=lambda t: r0 * np.exp(t),
        dphi=lambda t: r0 * np.exp(t),
        inverse=lambda r: _log(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.exp(_real(tau)) * exprel(_real(t) - _real(tau)),
    )
```
with:
```python
        phi=lambda t: r0 * np.exp(t),
        dphi=lambda t: r0 * np.exp(t),
        inverse=lambda r: _log(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.exp(tau) * _exprel(np.asarray(t) - tau),
    )
```

In `src/openconv/grids.py`, replace:
```python
        phi=lambda t: r0 * np.sinh(t),
        dphi=lambda t: r0 * np.cosh(t),
        inverse=lambda r: np.arcsinh(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.cosh((_real(t) + _real(tau)) / 2) * _sinhc((_real(t) - _real(tau)) / 2),
    )
```
with:
```python
        phi=lambda t: r0 * np.sinh(t),
        dphi=lambda t: r0 * np.cosh(t),
        inverse=lambda r: np.arcsinh(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.cosh((np.asarray(t) + tau) / 2) * _sinhc((np.asarray(t) - tau) / 2),
    )
```

In `src/openconv/grids.py`, replace:
```python
        phi=lambda t: r0 * np.expm1(t),
        dphi=lambda t: r0 * np.exp(t),
        inverse=lambda r: _log1p(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.exp(_real(tau)) * exprel(_real(t) - _real(tau)),
    )
```
with:
```python
        phi=lambda t: r0 * np.expm1(t),
        dphi=lambda t: r0 * np.exp(t),
        inverse=lambda r: _log1p(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.exp(tau) * _exprel(np.asarray(t) - tau),
    )
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_grids.py`
Expected: `65 passed`, in under a second.

- [ ] **Step 7: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `987 passed, 50 deselected`, in about 533 s.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/grids.py tests/test_grids.py
git commit -q -m "feat(grids): difference quotients at complex points"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 2: Complex points within reach of a mapped grid take sites

**Files:**
- Modify: `src/openconv/trapezoid.py`
- Test: `tests/test_trapezoid.py`

**Interfaces:**
- Consumes, from Task 1: `Map.ratio(t, tau)` at complex `tau`. From M4b: in `openconv.trapezoid`, `Sites(kernel, grid, *, order=6, theta=0.0, eps=EPS, data=None, ...)` with `reach` ($R h$, the reach in $t$), `locate(power) -> (sigma, tau, far)`, `positions(i)`, `smooth(site, nodes)` and `logs(site, sets, nodes)`; `Place` with `tau`, `factor` and `pairs`, and `Site.held`. In `tests/test_trapezoid.py`, `apply`, `planned(kernel, grid, **options)` and `test_planner_rejects`.
- Produces, in `openconv.trapezoid`:
  - `Sites.locate(power)`: on mapped grids a pair within reach is no longer far, so it takes a site as on Uniform grids, and a pair beyond reach is far. A real point that the map sends off the axis is always far, and within reach it raises `NotImplementedError` "the grid's map sends the real point r = {sigma} off the axis within reach, at y = {y}: a step h below {step} moves it beyond reach", with the step $\lvert \operatorname{Im} \tau \rvert / R$. The message "complex points within reach of a mapped grid arrive in M4c" is gone.
  - `Sites.smooth` takes $\lvert Q \rvert^{\alpha}$ and `Sites.logs` takes $\ln(h \lvert Q \rvert)$ at the held points.
- Produces, in `tests/test_trapezoid.py`: `exp_lorentzian(y, b, lo, hi)` and `MAPPED`.

**Decisions.**
- A pair within $R$ steps of the axis takes a site at the node nearest $\operatorname{Re} \tau$, as on Uniform grids (Section 10, step 5). Its offset and lift change from output to output, so its moments are computed per output. Beyond $R$ it goes into $u$, which costs $2 e^{-2\pi\lambda}$ away from range ends, below `eps` (check O). Task 3 adds the range ends.
- `Map.ratio` is complex at complex $\tau$, and $\lvert r - \sigma \rvert^{\alpha} = \lvert t - \tau \rvert^{\alpha} \lvert Q(t, \tau) \rvert^{\alpha}$ at real $t$, so $u$ takes the modulus.
- A real point that the map sends off the axis is singular at $\tau$ and at $\bar\tau$ with its whole exponent, and a pair holds half of it at each (Terms). So no site holds it. It stays in $u$, which is accurate beyond $R$. Within $R$ the planner raises `NotImplementedError`, outside v1, and names the step that moves it beyond reach: $0.573$ for Abel's $-y$ on a Log grid, at $\operatorname{Im} \tau = \pi$.
- The `complex` case of `test_planner_rejects` pinned the `NotImplementedError` of M4b, so it goes. The new case `real-sent-off-the-axis` pins the new one.
- The test takes the pair $y \pm \mathrm{i} b$ with $b = \lambda h \varphi'(\operatorname{Re} \tau)$, about $\lambda$ steps off the axis, on Log, Sinh and user-mapped grids up to $r = 1$ at $h = 1/16$, with the data $e^r$ against `exp_lorentzian`. Atomic is Log shifted by $r_0$. Measured: at most $1.2 \times 10^{-7}$, at $\lambda = 10^{-4}$ and $\theta = \tfrac12$ next to the end.

- [ ] **Step 1: Write the failing tests**

In `tests/test_trapezoid.py`, replace:
```python
        breaks = sorted({y[i], *grid.r[[0, 39, 40, 41, -1]]})
        exact = quad(lambda r, v=y[i]: abs(r - v) ** -0.5 / ((r - 0.4) ** 2 + 1e-4) * poly(r), *breaks)
        assert abs(got[i] - exact) < 1e-13 * abs(exact)


def test_data_point_is_a_site_of_every_output():
```
with:
```python
        breaks = sorted({y[i], *grid.r[[0, 39, 40, 41, -1]]})
        exact = quad(lambda r, v=y[i]: abs(r - v) ** -0.5 / ((r - 0.4) ** 2 + 1e-4) * poly(r), *breaks)
        assert abs(got[i] - exact) < 1e-13 * abs(exact)


def exp_lorentzian(y, b, lo, hi):
    """int_lo^hi e^r / ((r - y)^2 + b^2) dr = Im[e^z (Ei(hi - z) - Ei(lo - z))] / b at z = y + i b: r - z stays below
    the axis, off the cut of Ei."""
    with mp.workdps(30):
        z = mp.mpc(y, b)
        return float(mp.im(mp.exp(z) * (mp.ei(hi - z) - mp.ei(lo - z))) / b)


MAPPED = [  # up to r = 1, where e^r changes by at most 7 % a step; Atomic is Log shifted by r0
    grids.Log(r0=0.05, h=1 / 16, n=49),
    grids.Sinh(r0=0.1, h=1 / 16, n=49),
    grids.Mapped(lambda t: np.sinh(t) / 10, lambda t: np.cosh(t) / 10, lambda r: np.arcsinh(10 * r), h=1 / 16, n=49),
]


@pytest.mark.parametrize("theta", [0.0, 0.5])
@pytest.mark.parametrize("lam", [1e-4, 0.3, 3.0])
@pytest.mark.parametrize("grid", MAPPED, ids=["log", "sinh", "mapped"])
def test_complex_point_within_reach_of_a_mapped_grid_is_a_site(grid, lam, theta):
    """The pair y +- i b about lam steps off the axis in t takes a site, and u holds |Q|^-2 (spec 10): e^r against Ei."""

    def width(y):
        return lam * grid.h * grid.map.dphi(np.real(grid.map.inverse(y)))

    kernel = Kernel(Term(1.0, power(-2, at=lambda y: y + 1j * width(y))))
    got = apply(planned(kernel, grid, theta=theta), np.exp(grid.r))
    y = grid.shifted(theta).r
    inside = np.flatnonzero(y <= grid.r[-1])
    exact = np.array([exp_lorentzian(y[i], width(y[i]), grid.r[0], grid.r[-1]) for i in inside])
    assert np.max(np.abs(got[inside] / exact - 1)) < 1e-6  # 1.2e-7 at lam = 1e-4 and theta = 0.5, next to the end


def test_data_point_is_a_site_of_every_output():
```

In `tests/test_trapezoid.py`, replace:
```python
        (Kernel(Term(1.0, power(-0.5, at=10.0))), unmappable(), {}, ValueError, "cannot send the point r = 10"),
        (Kernel(Term(1.0, power(-0.5, at=infinite_beyond))), GRID, {}, ValueError, "not finite at y = 0.55"),
        (
            Kernel(Term(1.0, power(-1, at=lambda y: y + 0.01j))),
            grids.Sinh(r0=0.5, h=0.05, n=30),
            {},
            NotImplementedError,
            r"complex points within reach of a mapped grid arrive in M4c: r = 0\+0\.01j at y = 0$",
        ),
        (
            Kernel(Term(1.0, power(-1, at=lambda y: y + 1j, odd=True))),
            GRID,
            {},
            ValueError,
            "the odd version needs a real point",
        ),
        (
            Kernel(Term(1.0)),
```
with:
```python
        (Kernel(Term(1.0, power(-0.5, at=10.0))), unmappable(), {}, ValueError, "cannot send the point r = 10"),
        (Kernel(Term(1.0, power(-0.5, at=infinite_beyond))), GRID, {}, ValueError, "not finite at y = 0.55"),
        (
            Kernel(Term(1.0, power(-1, at=lambda y: y + 1j, odd=True))),
            GRID,
            {},
            ValueError,
            "the odd version needs a real point",
        ),
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: -y))),
            grids.Log(r0=0.1, h=1.0, n=10),
            {},
            NotImplementedError,
            r"sends the real point r = -0\.1 off the axis within reach, at y = 0\.1: a step h below 0\.573 moves it",
        ),
        (
            Kernel(Term(1.0)),
```

In `tests/test_trapezoid.py`, replace:
```python
    ids=[
        "unmappable",
        "not-finite",
        "complex",
        "odd-complex",
        "data-extra",
        "limit-row",
        "limit-row-shifted",
```
with:
```python
    ids=[
        "unmappable",
        "not-finite",
        "odd-complex",
        "real-sent-off-the-axis",
        "data-extra",
        "limit-row",
        "limit-row-shifted",
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py`
Expected: `19 failed, 81 passed, 2 deselected`, in about 268 s. The 18 cases of `test_complex_point_within_reach_of_a_mapped_grid_is_a_site` fail with `NotImplementedError: complex points within reach of a mapped grid arrive in M4c: r = 0.05+3.125e-07j at y = 0.05` and the like, and `test_planner_rejects[real-sent-off-the-axis]` with `Regex pattern did not match.` and `Actual message: 'complex points within reach of a mapped grid arrive in M4c: r = -0.1 at y = 0.1'`.

- [ ] **Step 3: Give the pairs within reach their sites**

In `src/openconv/trapezoid.py`, replace:
```python
                f"the result form is zero or infinite at y = {self.y[limit][0]:.6g}: limit rows arrive in M5,"
                f" and an output_shift such as output_shift={self.other} moves the outputs off its points",
            )
        self.reach = math.log(2 / eps) / (2 * math.pi) * grid.h  # in t: on mapped grids, complex points nearer need M4c
        data_factors = [(p, False) for p in self.data.factors]
        self.declared = [[(p, True) for p in term.factors] + data_factors for term in kernel.terms]
        self.located = {p: self.locate(p) for p in dict.fromkeys(p for d in self.declared for p, _ in d)}
```
with:
```python
                f"the result form is zero or infinite at y = {self.y[limit][0]:.6g}: limit rows arrive in M5,"
                f" and an output_shift such as output_shift={self.other} moves the outputs off its points",
            )
        self.reach = math.log(2 / eps) / (2 * math.pi) * grid.h  # in t: mapped grids take farther complex points in u
        data_factors = [(p, False) for p in self.data.factors]
        self.declared = [[(p, True) for p in term.factors] + data_factors for term in kernel.terms]
        self.located = {p: self.locate(p) for p in dict.fromkeys(p for d in self.declared for p, _ in d)}
```

In `src/openconv/trapezoid.py`, replace:
```python
    def locate(self, power: Power) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The point in r and in t at every output, and where it is far: at infinite t, or off the real axis at order 0
        or on a mapped grid."""
        y = self.y
        sigma = power.point(y)
        bad = ~np.isfinite(sigma)
```
with:
```python
    def locate(self, power: Power) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The point in r and in t at every output, and where it is far: at infinite t, or off the real axis at order 0
        or beyond reach of a mapped grid, where the trapezoidal rule takes it in u (spec 10). A real point that the map
        sends off the axis is always far, and raises within reach."""
        y = self.y
        sigma = power.point(y)
        bad = ~np.isfinite(sigma)
```

In `src/openconv/trapezoid.py`, replace:
```python
                f"the grid's map cannot send the point r = {sigma[lost][0]:.6g} to t, at y = {y[lost][0]:.6g}",
            )
        lifted = np.imag(tau) != 0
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
```
with:
```python
                f"the grid's map cannot send the point r = {sigma[lost][0]:.6g} to t, at y = {y[lost][0]:.6g}",
            )
        lifted = np.imag(tau) != 0
        sent = lifted & ~pair  # singular at tau and its conjugate with the whole exponent, of which a pair holds half
        mapped = not isinstance(self.grid, Uniform)
        beyond = mapped & (np.abs(np.imag(tau)) >= self.reach)
        near = sent & ~beyond
        if self.order and near.any():
            raise NotImplementedError(
                f"the grid's map sends the real point r = {sigma[near][0]:.6g} off the axis within reach, at y ="
                f" {y[near][0]:.6g}: a step h below {abs(np.imag(tau[near][0])) * self.grid.h / self.reach:.3g} moves"
                " it beyond reach",
            )
        return sigma, tau, (lifted & (not self.order or beyond | sent)) | np.isinf(tau)

    def positions(self, i: int) -> dict[Power, Point | None]:
        """The exact positions in steps of the points at output i with their lifts, and None for far ones (spec 10,
```

In `src/openconv/trapezoid.py`, replace:
```python
        with np.errstate(divide="ignore", invalid="ignore"):
            for q in site.held:
                if q.factor.alpha:
                    u = u * grid.map.ratio(t, np.array(q.tau)) ** float(q.factor.alpha)
            for power in site.loose:
                u = u * power(y, r)
        bad = ~np.isfinite(u)
```
with:
```python
        with np.errstate(divide="ignore", invalid="ignore"):
            for q in site.held:
                if q.factor.alpha:
                    u = u * np.abs(grid.map.ratio(t, np.array(q.tau))) ** float(q.factor.alpha)
            for power in site.loose:
                u = u * power(y, r)
        bad = ~np.isfinite(u)
```

In `src/openconv/trapezoid.py`, replace:
```python
        t = self.grid.t[nodes]
        tau = {(q.x, q.factor.lift): q.tau for q in site.held}
        ell = [
            np.log(self.grid.h * self.grid.map.ratio(t, np.array(tau[site.held[0].x + f.at, f.lift])))
            for f in site.problem.logged
        ]
        return sum(
```
with:
```python
        t = self.grid.t[nodes]
        tau = {(q.x, q.factor.lift): q.tau for q in site.held}
        ell = [
            np.log(self.grid.h * np.abs(self.grid.map.ratio(t, np.array(tau[site.held[0].x + f.at, f.lift]))))
            for f in site.problem.logged
        ]
        return sum(
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py`
Expected: `100 passed, 2 deselected`, in about 227 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1005 passed, 50 deselected`, in about 873 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/trapezoid.py tests/test_trapezoid.py
git commit -q -m "feat(trapezoid): complex points within reach of a mapped grid take sites"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 3: Range ends hold far complex points within end reach

**Files:**
- Modify: `src/openconv/trapezoid.py`, `src/openconv/weights/kinds.py`, `src/openconv/weights/problem.py`, `src/openconv/weights/tables.py`
- Test: `tests/test_trapezoid.py`, `tests/weights/test_problem.py`, `tests/weights/test_routes.py`, `tests/weights/test_rows.py`

**Interfaces:**
- Consumes, from Task 2: `Sites.locate` and `Sites.reach`, `pair_error`'s parts `exp_lorentzian` and `MAPPED` in `tests/test_trapezoid.py`. From M4b: in `openconv.trapezoid`, `EPS`, `Point`, `Declared`, `Place`, `Sites.place(i, x, group, *, kink=False, lift=Fraction(0))`, `Sites.term`, `Sites.correct`, `Sites.layout`, `Sites.end_held`, `Sites.stencil`, `grouped`, `summed`, `singular`, `spoils` and `bends`; `Factor(alpha, at=0, logs=0, *, odd=False, unit=1, lift=0)`, `Earlier` and `Problem(factor=None, theta=0, sides=(1, -1), earlier=(), outside=(), *, lifted=())` with `kind` and `product`; `kinds.boundary` and `kinds.compute`; `tables.folds`, `FOLD_GAP` ($12$) and `FOLD_TERMS` ($40$); `routes.side(origin, s, a, own, others)` and `routes.first_node(theta, side)`. In the tests, `held`'s parts `Sites(...).sites` with `Site.output` and `Site.held`, `ABEL`, `FOLDED`, `after`, `LIFTED`, `EARLIER`, `lorentzian`, `worst` and `CTX`.
- Produces, in `openconv.trapezoid`:
  - `end_reach(k: int, eps: float) -> float`: $(10^{\max(0, k - 5)}/\varepsilon)^{1/(k + 1)}$ steps. `Sites.end_reach` holds it for the plan's order and `eps`.
  - `Sites.positions(i) -> tuple[dict[Power, Point | None], dict[Power, Point]]`: also the positions of the far complex points, "distant". A real point off the axis is not among them.
  - `Sites.remote(i, far, distant) -> tuple[list[Declared], tuple[Place, ...]]`: the far points that $u$ takes, and the places of the distant ones, with their lifts.
  - `Sites.correct(..., distant=)` and `Sites.layout(..., distant=)`: the distant places of one term.
  - `Sites.near(place, on, span, distant) -> list[Place]`: the distant places that a range end holds: less than `end_reach` steps away by `math.hypot` of the distance along the axis and the lift, in the range or past the end.
  - `Sites.end_held(i, place, on, earlier, points)`, with `points` = `(outer, beyond, later, near)`: the end also holds `near`.
- Produces, in `openconv.weights.problem`: `Problem.kind` is "boundary" for a range end with a trivial own factor and one side, without pairs of its own, that holds outside points only on its summed side or straight above it, after earlier sites or with complex outside points alone.
- Produces, in `openconv.weights.tables`: `folds(problem)` also folds points straight above the end.
- Produces, in the tests: `pair_error(grid, lam, theta)`, `ROTATED` and `held(kernel, h, k, n)` in `tests/test_trapezoid.py`; `poisson(m, at, lift, theta, terms=40)` in `tests/weights/test_rows.py`.

**Decisions.**
- Next to a range end a pair in $u$ costs far more than $2 e^{-2\pi\lambda}$. Measured on a Uniform grid on $[0, 1]$ with $h = 1/200$, the Lorentzian at $a = \lambda h$ for $\lambda = 8$ to $128$ and the data $1 + r$: left in $u$ by the ends, a pair $\rho$ steps away costs $C_k \rho^{-(k + 1)}$ near them. Above rounding, $C_k$ is $0.05$ to $0.09$ at $k = 2$, $3.7$ to $7.4$ at $k = 6$ and $4.7 \times 10^3$ to $1.5 \times 10^4$ at $k = 10$. It stays below $10^{\max(0, k - 5)}$ at every $k$ measured from $6$ to $19$, and reaches $1.3$ at $k = 5$. Held by the ends, the errors are $4 \times 10^{-16}$ to $9 \times 10^{-16}$ for $k \le 10$.
- So range ends other than guards hold the far pairs within $R_{\mathrm{end}}$ steps, where that cost reaches `eps`: $7.66 \times 10^4$, $172.3$ and $61.2$ steps at $k = 2$, $6$ and $10$. A pair past the other end of the range is that end's. On the grids of Task 2, a pair 9 steps off the axis has errors up to $9.8 \times 10^{-9}$, against $1.2 \times 10^{-6}$ when the ends leave it in $u$.
- A range end that holds complex points alone is a "boundary" problem: it takes minus the sums beyond it, as after earlier sites. Its moments differ from the sums on its side by the pair's terms of the Poisson sum. The trapezoidal rule keeps those for every output, and beyond $R$ they lie below `eps`. So the end corrects only its own terms of the sum. `test_a_grid_end_of_far_complex_points_corrects_its_own_terms` checks the difference against the Poisson sum to $10^{-36}$ (measured $6 \times 10^{-38}$).
- The fold of M4b computes the same moments, so a range end whose points all lie 12 or more steps away folds them and needs no moments, now with points straight above it too. `ahead` in `Problem.kind` and `folds` take `>= 0` for that. `test_one_side_matches_the_lorentzian_closed_form` called `compute` on such a problem, so it now calls `routes.side`.
- A real point that the map sends off the axis stays in $u$ at range ends too, since no site can hold it (Task 2). There it costs order $k + 1$, like a real point outside the range. Holding it as a pair changed Abel's end errors at $k = 2$ and $h = 1/32$ by under 1 % ($1.67 \times 10^{-4}$ against $1.68 \times 10^{-4}$), and planning at $n = 10001$ took $42.7$ s instead of $12.6$ s (Spec changes for review, item 1).
- `test_only_range_ends_within_end_reach_hold_far_complex_points` takes the pair $y e^{\pm 3 \mathrm{i}}$, which lies $3/h$ steps above the output on a Log grid. At $k = 6$ and $h = 1/32$ the ends hold it at the outputs within $\sqrt{172.3^2 - 96^2} = 143$ steps of them, and at $h = 1/64$, 192 steps off the axis, nowhere.

- [ ] **Step 1: Write the failing tests**

In `tests/test_trapezoid.py`, replace:
```python
from openconv.backends.dense import Dense
from openconv.forms import Form
from openconv.kernels import Kernel, Term, builtin, log, power
from openconv.trapezoid import Sites
from openconv.weights import cache, prefetch, tables

K = 6
```
with:
```python
from openconv.backends.dense import Dense
from openconv.forms import Form
from openconv.kernels import Kernel, Term, builtin, log, power
from openconv.trapezoid import EPS, Sites, end_reach
from openconv.weights import cache, prefetch, tables

K = 6
```

In `tests/test_trapezoid.py`, replace:
```python
]


@pytest.mark.parametrize("theta", [0.0, 0.5])
@pytest.mark.parametrize("lam", [1e-4, 0.3, 3.0])
@pytest.mark.parametrize("grid", MAPPED, ids=["log", "sinh", "mapped"])
def test_complex_point_within_reach_of_a_mapped_grid_is_a_site(grid, lam, theta):
    """The pair y +- i b about lam steps off the axis in t takes a site, and u holds |Q|^-2 (spec 10): e^r against Ei."""

    def width(y):
        return lam * grid.h * grid.map.dphi(np.real(grid.map.inverse(y)))
```
with:
```python
]


def pair_error(grid, lam, theta):
    """The largest relative error of e^r against the pair y +- i b about lam steps off the axis in t: Ei."""

    def width(y):
        return lam * grid.h * grid.map.dphi(np.real(grid.map.inverse(y)))
```

In `tests/test_trapezoid.py`, replace:
```python
    y = grid.shifted(theta).r
    inside = np.flatnonzero(y <= grid.r[-1])
    exact = np.array([exp_lorentzian(y[i], width(y[i]), grid.r[0], grid.r[-1]) for i in inside])
    assert np.max(np.abs(got[inside] / exact - 1)) < 1e-6  # 1.2e-7 at lam = 1e-4 and theta = 0.5, next to the end


def test_data_point_is_a_site_of_every_output():
```
with:
```python
    y = grid.shifted(theta).r
    inside = np.flatnonzero(y <= grid.r[-1])
    exact = np.array([exp_lorentzian(y[i], width(y[i]), grid.r[0], grid.r[-1]) for i in inside])
    return np.max(np.abs(got[inside] / exact - 1))


@pytest.mark.parametrize("theta", [0.0, 0.5])
@pytest.mark.parametrize("lam", [1e-4, 0.3, 3.0])
@pytest.mark.parametrize("grid", MAPPED, ids=["log", "sinh", "mapped"])
def test_complex_point_within_reach_of_a_mapped_grid_is_a_site(grid, lam, theta):
    """The pair takes a site, and u holds |Q|^-2 (spec 10)."""
    assert pair_error(grid, lam, theta) < 1e-6  # 1.2e-7 at lam = 1e-4 and theta = 0.5, next to the end


@pytest.mark.parametrize("theta", [0.0, 0.5])
@pytest.mark.parametrize("grid", MAPPED, ids=["log", "sinh", "mapped"])
def test_range_ends_hold_far_complex_points_within_end_reach(grid, theta):
    """The pair 9 steps off the axis lies beyond reach, in u, but within end reach of both ends, which hold it in W
    (spec 10)."""
    assert pair_error(grid, 10.0, theta) < 1e-7  # 9.8e-9, and 1.2e-6 when the ends leave it in u


@pytest.mark.parametrize(("k", "steps"), [(2, 7.66e4), (6, 172.3), (10, 61.2)])
def test_end_reach_is_where_a_complex_point_costs_eps_at_an_end(k, steps):
    """A complex point rho steps from a range end that leaves it in u costs about 10^max(0, k - 5) rho^-(k + 1)."""
    assert end_reach(k, EPS) == pytest.approx(steps, rel=1e-3)


ROTATED = Kernel(Term(1.0, power(-2, at=lambda y: y * np.exp(3j))))  # on a Log grid 3 / h steps above the output


def held(kernel, h, k, n):
    """The outputs with a site that holds a point off the axis, on a Log grid of n nodes."""
    sites = Sites(kernel, grids.Log(r0=0.01, h=h, n=n), order=k).sites
    return {s.output for s in sites if any(q.factor.lift for q in s.held)}


def test_only_range_ends_within_end_reach_hold_far_complex_points():
    """On a Log grid the pair y e^(+-3i) lies 3 / h steps above the output in t, beyond reach. At order 6 the grid
    ends hold it within end reach, 172 steps: at h = 1/32 it lies 96 steps off the axis, and hypot(143, 96) = 172.2.
    At h = 1/64 it lies 192 steps off and stays in u (spec 10)."""
    assert held(ROTATED, 1 / 32, 6, 513) == set(range(144)) | set(range(369, 513))
    assert held(ROTATED, 1 / 64, 6, 513) == set()


def test_range_ends_leave_real_points_off_the_axis_in_u():
    """Abel's -y lies pi / h steps above y on a Log grid. A real point is singular at tau and at its conjugate with its
    whole exponent, of which a pair would hold half. So no range end holds it, even at order 2, where end reach is
    7.7e4 steps, and like a real point outside the range it costs order k + 1 there (spec 9.1 and 10)."""
    assert held(ABEL, 1 / 32, 2, 257) == set()


def test_data_point_is_a_site_of_every_output():
```

In `tests/weights/test_problem.py`, replace:
```python
        (Problem(Factor(-HALF), 0, (1, -1), outside=(Factor(-1, 3, lift=2),)), "outside"),
        (Problem(Factor(0), 0, (-1,), earlier=(Earlier(Factor(0, -3), (1, -1), [0], lifted=LIFTED),)), "boundary"),
        (Problem(Factor(HALF), 0, (1, -1), earlier=EARLIER, lifted=LIFTED), "later"),
    ],
)
def test_kinds(problem, kind):
```
with:
```python
        (Problem(Factor(-HALF), 0, (1, -1), outside=(Factor(-1, 3, lift=2),)), "outside"),
        (Problem(Factor(0), 0, (-1,), earlier=(Earlier(Factor(0, -3), (1, -1), [0], lifted=LIFTED),)), "boundary"),
        (Problem(Factor(HALF), 0, (1, -1), earlier=EARLIER, lifted=LIFTED), "later"),
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, outside=(Factor(-2, 0, lift=6),)), "boundary"),
        (Problem(Factor(0), 0, (1,), outside=(Factor(-2, 0, lift=12),)), "boundary"),
        (Problem(Factor(0), HALF, (-1,), outside=(Factor(-1, -9, lift=8), Factor(-2, -30, lift=6))), "boundary"),
        (Problem(Factor(0), 0, (1,), outside=(Factor(-2, -1, lift=12),)), "outside"),
        (Problem(Factor(0), 0, (1,), outside=(Factor(-2, 3, lift=12), Factor(-HALF, -2))), "outside"),
    ],
)
def test_kinds(problem, kind):
```

In `tests/weights/test_routes.py`, replace:
```python
    [(Fraction(-61, 2), 3, 0), (Fraction(23, 10), 1, HALF), (Fraction(-61, 2), Fraction(1, 10**4), HALF)],
)
def test_one_side_matches_the_lorentzian_closed_form(c, lam, theta):
    """A pole far behind the site or ahead of it on the summed side, where the sums run past it."""
    problem = Problem(Factor(0), theta, (1,), outside=(Factor(-2, c, lift=lam),))
    assert worst(compute(problem), lorentzian(c, lam, first_node(theta, 1))) < 1e-36


@pytest.mark.parametrize(("c", "lam", "theta"), both((Fraction(-5, 2), 1, HALF), (Fraction(-3, 2), Fraction(1, 10), 0)))
```
with:
```python
    [(Fraction(-61, 2), 3, 0), (Fraction(23, 10), 1, HALF), (Fraction(-61, 2), Fraction(1, 10**4), HALF)],
)
def test_one_side_matches_the_lorentzian_closed_form(c, lam, theta):
    """A pole far behind the site or ahead of it on the summed side, where the sums run past it. A grid end that holds
    complex points alone takes the sums beyond it instead (spec 10), so the route is called directly."""
    first = first_node(theta, 1)
    got = routes.side(Fraction(0), 1, first, Factor(0), (Factor(-2, c, lift=lam),))
    assert worst(got, lorentzian(c, lam, first)) < 1e-36


@pytest.mark.parametrize(("c", "lam", "theta"), both((Fraction(-5, 2), 1, HALF), (Fraction(-3, 2), Fraction(1, 10), 0)))
```

In `tests/weights/test_rows.py`, replace:
```python
import pytest

from openconv.weights import Earlier, Factor, Problem, cache, compute, moments, prefetch, solve, tables, weights
from openconv.weights.routes import CTX, value
from openconv.weights.tables import REFERENCE, ROWS, by_powers, far_points, interpolated, needed, powers, row

HALF = Fraction(1, 2)
```
with:
```python
import pytest

from openconv.weights import Earlier, Factor, Problem, cache, compute, moments, prefetch, solve, tables, weights
from openconv.weights.routes import CTX, first_node, side, value
from openconv.weights.tables import REFERENCE, ROWS, by_powers, far_points, interpolated, needed, powers, row

HALF = Fraction(1, 2)
```

In `tests/weights/test_rows.py`, replace:
```python
    "logs": after(HALF, Factor(-1, 13, logs=2, lift=HALF)),
    "with a data site": after(HALF, Factor(-2, 20, lift=2), Factor(-HALF, 14)),
    "right end": after(0, Factor(-2, 12, lift=Fraction(1, 3)), side=-1),
}
```
with:
```python
    "logs": after(HALF, Factor(-1, 13, logs=2, lift=HALF)),
    "with a data site": after(HALF, Factor(-2, 20, lift=2), Factor(-HALF, 14)),
    "right end": after(0, Factor(-2, 12, lift=Fraction(1, 3)), side=-1),
    "far pair over the end": Problem(Factor(0), 0, (1,), outside=(Factor(-2, 0, lift=12),)),
    "far pairs, right end": Problem(Factor(0), HALF, (-1,), outside=(Factor(-1, -9, lift=8), Factor(-2, -30, lift=6))),
}
```

In `tests/weights/test_rows.py`, replace:
```python
    weights(problem, range(6))


def test_complex_points_take_no_rows():
    """A real point beyond 31 steps leaves the moments of a site with complex points to its own problem."""
    problem = Problem(Factor(-HALF), HALF, (1,), outside=(Factor(-HALF, -40),), lifted=(Factor(-2, -HALF, lift=1),))
```
with:
```python
    weights(problem, range(6))


def poisson(m, at, lift, theta, terms=40):
    """sum_n g(n + theta) - int g for g = x^m / ((x - at)^2 + lift^2), from the transform of x^m P, (i d/dw)^m P^,
    at w = 2 pi k, k != 0."""
    a, b, c = (CTX.mpf(v.numerator) / v.denominator for v in map(Fraction, (at, lift, theta)))
    total = CTX.zero
    for k in range(1, terms):
        w = 2 * CTX.pi * k
        total += (-1j * (b + 1j * a)) ** m * CTX.exp(-(b + 1j * a) * w) * CTX.expj(w * c)
        total += (1j * (b - 1j * a)) ** m * CTX.exp(-(b - 1j * a) * w) * CTX.expj(-w * c)
    return CTX.re(total) * CTX.pi / b


@pytest.mark.parametrize(("theta", "at", "lift"), [(0, 0, 6), (HALF, -9, 8), (HALF, -30, 6)])
def test_a_grid_end_of_far_complex_points_corrects_its_own_terms(theta, at, lift):
    """Without earlier sites, a grid end that holds a far complex point takes minus the sums beyond it. These moments
    differ from the sums on its side by the point's terms of the Poisson sum, which the trapezoidal rule keeps and
    leaves below eps at least R steps off the axis (spec 9.1 and 10)."""
    s = 1 if at >= 0 else -1
    problem = Problem(Factor(0), theta, (s,), outside=(Factor(-2, at, lift=lift),))
    direct = side(Fraction(0), s, first_node(problem.theta, s), Factor(0), problem.outside)
    for m, (d, z) in enumerate(zip(direct, compute(problem), strict=True)):
        want = poisson(m, at, lift, theta)
        assert abs(d - z - want) < 1e-36 * max(abs(d), abs(want))  # 6e-38


def test_complex_points_take_no_rows():
    """A real point beyond 31 steps leaves the moments of a site with complex points to its own problem."""
    problem = Problem(Factor(-HALF), HALF, (1,), outside=(Factor(-HALF, -40),), lifted=(Factor(-2, -HALF, lift=1),))
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/test_trapezoid.py tests/weights/test_problem.py tests/weights/test_routes.py tests/weights/test_rows.py`
Expected: `7 failed, 95 passed, 27 deselected, 1 error`, in about 95 s. Collecting `tests/test_trapezoid.py` fails with `ImportError: cannot import name 'end_reach' from 'openconv.trapezoid'`. `test_kinds[problem11-boundary]` fails with `assert 'later' == 'boundary'`, and `[problem12-boundary]` and `[problem13-boundary]` with `assert 'outside' == 'boundary'`. `test_a_grid_end_after_far_complex_points_folds_their_series[far pairs, right end]` fails with `1.866614282539981277110711401411668931079643e-18` over `0.0000004661614755404175908184761685078192766307475` against `1e-20`. The three cases of `test_a_grid_end_of_far_complex_points_corrects_its_own_terms` fail with differences of `4.441323133108990149764653199585326416609344e-17`, `1.1616310709776367376831511530994001096795e-22` and `4.441323133108989773038195996748030198586897e-17` against `1e-36` times the moments.

- [ ] **Step 3: Hold the far pairs at range ends**

In `src/openconv/trapezoid.py`, replace:
```python
                f" and an output_shift such as output_shift={self.other} moves the outputs off its points",
            )
        self.reach = math.log(2 / eps) / (2 * math.pi) * grid.h  # in t: mapped grids take farther complex points in u
        data_factors = [(p, False) for p in self.data.factors]
        self.declared = [[(p, True) for p in term.factors] + data_factors for term in kernel.terms]
        self.located = {p: self.locate(p) for p in dict.fromkeys(p for d in self.declared for p, _ in d)}
```
with:
```python
                f" and an output_shift such as output_shift={self.other} moves the outputs off its points",
            )
        self.reach = math.log(2 / eps) / (2 * math.pi) * grid.h  # in t: mapped grids take farther complex points in u
        self.end_reach = end_reach(order, eps)  # in steps: range ends hold the farther ones nearer than this
        data_factors = [(p, False) for p in self.data.factors]
        self.declared = [[(p, True) for p in term.factors] + data_factors for term in kernel.terms]
        self.located = {p: self.locate(p) for p in dict.fromkeys(p for d in self.declared for p, _ in d)}
```

In `src/openconv/trapezoid.py`, replace:
```python
            )
        return sigma, tau, (lifted & (not self.order or beyond | sent)) | np.isinf(tau)

    def positions(self, i: int) -> dict[Power, Point | None]:
        """The exact positions in steps of the points at output i with their lifts, and None for far ones (spec 10,
        step 5)."""
        h, t0 = self.grid.h, self.grid.t0
        known = [i + self.shift]
        out: dict[Power, Point | None] = {}
        for power, (_, tau, far) in self.located.items():
            if far[i]:
                out[power] = None
                continue
            t = float(np.real(tau[i]))
            x = (t - t0) / h
```
with:
```python
            )
        return sigma, tau, (lifted & (not self.order or beyond | sent)) | np.isinf(tau)

    def positions(self, i: int) -> tuple[dict[Power, Point | None], dict[Power, Point]]:
        """The exact positions in steps of the points at output i with their lifts, None for far ones, and those of the
        far complex points, which range ends hold within end reach (spec 10, step 5)."""
        h, t0 = self.grid.h, self.grid.t0
        known = [i + self.shift]
        out: dict[Power, Point | None] = {}
        distant: dict[Power, Point] = {}
        for power, (sigma, tau, far) in self.located.items():
            out[power] = None
            if not np.isfinite(tau[i]):
                continue
            t = float(np.real(tau[i]))
            x = (t - t0) / h
```

In `src/openconv/trapezoid.py`, replace:
```python
            at = on if abs(x - on) <= tol else next((p for p in known if abs(x - p) <= tol), Fraction(x))
            if at not in known:
                known.append(at)
            out[power] = (at, Fraction(abs(float(np.imag(tau[i]))) / h))
        return out

    def output(self, i: int) -> set[int]:
        """Finds the sites of output i, and returns the nodes that T leaves out for it (spec 10, steps 5 and 7)."""
        n, x_y = self.grid.n, i + self.shift
        at = self.positions(i)
        real = [x for x, lift in filter(None, at.values()) if not lift]
        left = {0, n - 1} | {int(x) for x in real if x.denominator == 1 and 0 <= x < n}
        if x_y.denominator == 1 and x_y < n and any(self.kernel.support_of(t) != "all" for t in self.kernel.terms):
```
with:
```python
            at = on if abs(x - on) <= tol else next((p for p in known if abs(x - p) <= tol), Fraction(x))
            if at not in known:
                known.append(at)
            point = (at, Fraction(abs(float(np.imag(tau[i]))) / h))
            if not far[i]:
                out[power] = point
            elif point[1] and np.imag(sigma[i]):  # a real point off the axis stays in u (locate)
                distant[power] = point
        return out, distant

    def output(self, i: int) -> set[int]:
        """Finds the sites of output i, and returns the nodes that T leaves out for it (spec 10, steps 5 and 7)."""
        n, x_y = self.grid.n, i + self.shift
        at, distant = self.positions(i)
        real = [x for x, lift in filter(None, at.values()) if not lift]
        left = {0, n - 1} | {int(x) for x in real if x.denominator == 1 and 0 <= x < n}
        if x_y.denominator == 1 and x_y < n and any(self.kernel.support_of(t) != "all" for t in self.kernel.terms):
```

In `src/openconv/trapezoid.py`, replace:
```python
        kinks = {x for g in groups for (x, lift), group in g.items() if not lift and kinked(*kernel_power(group))}
        start = len(self.sites)
        for index in range(len(self.declared)):
            self.term(i, index, at, kinks, left)
        self.merge(i, start)
        return left
```
with:
```python
        kinks = {x for g in groups for (x, lift), group in g.items() if not lift and kinked(*kernel_power(group))}
        start = len(self.sites)
        for index in range(len(self.declared)):
            self.term(i, index, (at, distant), kinks, left)
        self.merge(i, start)
        return left
```

In `src/openconv/trapezoid.py`, replace:
```python
        self,
        i: int,
        index: int,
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
```
with:
```python
        self,
        i: int,
        index: int,
        points: tuple[dict[Power, Point | None], dict[Power, Point]],
        kinks: set[Fraction],
        left: set[int],
    ) -> None:
        """The sites of one term at output i, and the left-out nodes where C adds the plain rule (spec 10, step 7).

        A complex point in the range takes the node nearest Re tau as its site, which T leaves out (spec 10, step 5).
        A far one is distant: range ends hold it within end reach, and u takes it elsewhere.
        """
        lo, hi = self.span(self.kernel.terms[index], i + self.shift)
        if lo >= hi:
            return
        at, distant = points
        groups, far = grouped(self.declared[index], at)
        far, remote = self.remote(i, far, distant)
        real = {x: group for (x, lift), group in groups.items() if not lift}
        places = {x: self.place(i, x, group, kink=x in kinks) for x, group in real.items()}
        if self.skips(i, index, real, places, (lo, hi)):
```

In `src/openconv/trapezoid.py`, replace:
```python
            elif lo < j < hi:
                self.nodes.append((i, j, index, 1.0))
        if self.order:
            self.correct(i, index, (lo, hi), places, lifted=tuple(outer), far=tuple(far))

    def correct(  # noqa: PLR0913
        self,
```
with:
```python
            elif lo < j < hi:
                self.nodes.append((i, j, index, 1.0))
        if self.order:
            self.correct(i, index, (lo, hi), places, lifted=tuple(outer), far=tuple(far), distant=remote)

    def remote(
        self,
        i: int,
        far: list[Declared],
        distant: dict[Power, Point],
    ) -> tuple[list[Declared], tuple[Place, ...]]:
        """The far points that u takes, and the places of the distant ones, which range ends may hold (spec 10)."""
        apart: dict[Point, list[Declared]] = {}
        for d in (d for d in far if d[0] in distant):
            apart.setdefault(distant[d[0]], []).append(d)
        places = tuple(self.place(i, x, group, lift=lift) for (x, lift), group in apart.items())
        return [d for d in far if d[0] not in distant], places

    def correct(  # noqa: PLR0913
        self,
```

In `src/openconv/trapezoid.py`, replace:
```python
        *,
        lifted: tuple[Place, ...],
        far: tuple[Declared, ...],
    ) -> None:
        """The sites of one term in the order of spec 9.1, each with its problem, stencil and split of the factors.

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
```
with:
```python
        *,
        lifted: tuple[Place, ...],
        far: tuple[Declared, ...],
        distant: tuple[Place, ...],
    ) -> None:
        """The sites of one term in the order of spec 9.1, each with its problem, stencil and split of the factors.

        lifted holds the complex points outside the range, which act as outside points. A range end with outside
        points beyond it that are no kinks is a guard: its site comes first and holds them (spec 9.1). distant holds
        the far complex points.
        """
        lo, hi = span
        inner = [p for x, p in places.items() if lo <= x <= hi]
        inner += [self.place(i, x, []) for x in span if x not in places]
        outer = [p for x, p in places.items() if not lo <= x <= hi and not p.factor.trivial] + list(lifted)
        every = [q for p in (*places.values(), *lifted, *distant) for q in p.flat]
        guards = {x for x in span if any(not bends(q) and (q.x < lo) == (x == lo) for q in outer)}
        while True:  # a kink within a stencil makes the range end beyond it a guard, and the sites start over
            found = self.layout(i, index, span, (inner, outer, every), guards=guards, far=far, distant=distant)
            if isinstance(found, Fraction):
                guards.add(found)
                continue
```

In `src/openconv/trapezoid.py`, replace:
```python
        *,
        guards: set[Fraction],
        far: tuple[Declared, ...],
    ) -> list[Site] | Fraction:
        """The sites of one term with the guards first, or the range end that must guard a kink within a stencil.

        A site holds the outside points beyond its summed range, which the earlier one-sided sites cut (spec 9.1).
        """
        lo, hi = span
        inner, outer, every = points
```
with:
```python
        *,
        guards: set[Fraction],
        far: tuple[Declared, ...],
        distant: tuple[Place, ...],
    ) -> list[Site] | Fraction:
        """The sites of one term with the guards first, or the range end that must guard a kink within a stencil.

        A site holds the outside points beyond its summed range, which the earlier one-sided sites cut (spec 9.1). A
        range end other than a guard holds the distant points near it, and u takes them elsewhere (spec 10).
        """
        lo, hi = span
        inner, outer, every = points
```

In `src/openconv/trapezoid.py`, replace:
```python
            a, b = summed(on, [(q.x - place.x, s) for q, s, *_ in earlier])
            beyond = [q for q in outer if not a <= q.x - place.x <= b]
            end = place.rank == END and place.x not in guards
            held = self.end_held(i, place, on, earlier, (outer, beyond, later)) if end else beyond
            loose = [q for q in outer if q not in held] + later
            base, offsets = self.stencil(i, place, singular(loose))
            hull = (base + offsets[0], base + offsets[-1])
            for q in (q for q in outer if q not in held and spoils(q, hull)):
```
with:
```python
            a, b = summed(on, [(q.x - place.x, s) for q, s, *_ in earlier])
            beyond = [q for q in outer if not a <= q.x - place.x <= b]
            end = place.rank == END and place.x not in guards
            near = self.near(place, on, span, distant) if end else []
            held = self.end_held(i, place, on, earlier, (outer, beyond, later, near)) if end else beyond
            loose = [q for q in outer if q not in held] + later + [q for q in distant if q not in held]
            base, offsets = self.stencil(i, place, singular(loose))
            hull = (base + offsets[0], base + offsets[-1])
            for q in (q for q in outer if q not in held and spoils(q, hull)):
```

In `src/openconv/trapezoid.py`, replace:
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
with:
```python
            out.append(Site(i, index, problem, base, offsets, mine, loose_powers, tuple(data)))
        return out

    def near(
        self,
        place: Place,
        on: tuple[int, ...],
        span: tuple[Fraction, Fraction],
        distant: tuple[Place, ...],
    ) -> list[Place]:
        """The distant points that a range end holds: within end reach, in the range or past the end. The end corrects
        its own terms of the trapezoidal sum, and those of a point in the range stay with the sum (spec 10)."""
        lo, hi = span
        return [
            q
            for q in distant
            if on[0] * (q.x - place.x) <= hi - lo and math.hypot(q.x - place.x, q.factor.lift) < self.end_reach
        ]

    def end_held(
        self,
        i: int,
        place: Place,
        on: tuple[int, ...],
        earlier: list[Done],
        points: tuple[list[Place], list[Place], list[Place], list[Place]],
    ) -> list[Place]:
        """The outside points that a range end other than a guard holds: without earlier sites those off its summed
        side, those beyond its summed range that lie within its stencil (spec 9.1), and the distant points near it
        (spec 10). points: outer, beyond, later, near."""
        outer, beyond, later, near = points
        a, b = summed(on, [])
        plain = [] if any(not q.trivial for q, *_ in earlier) else [q for q in outer if not a <= q.x - place.x <= b]
        base, offsets = self.stencil(i, place, singular([q for q in outer if q not in plain] + later))
        hull = (base + offsets[0], base + offsets[-1])
        held = plain + [q for q in beyond if q not in plain and spoils(q, hull)] + near
        if earlier and any(on[0] * (q.x - place.x) < 0 for q in held):  # a later problem holds what earlier ones hold
            held += [q for *_, h in earlier for q in h if q not in held]
        return held
```

In `src/openconv/trapezoid.py`, replace:
```python
            )


def polynomial(p: Power) -> bool:
    """Whether a factor is a polynomial in r, smooth everywhere: no logs, an integer power, odd with odd powers."""
    return p.logs == 0 and p.alpha >= 0 and float(p.alpha).is_integer() and (int(p.alpha) % 2 == 1) == p.odd
```
with:
```python
            )


def end_reach(k: int, eps: float) -> float:
    """The steps within which a range end of order k holds a far complex point: one rho steps away that u takes costs
    about 10^max(0, k - 5) rho^-(k + 1) there, as measured at k up to 10 (spec 9.1)."""
    return (10 ** max(0, k - 5) / eps) ** (1 / (k + 1))


def polynomial(p: Power) -> bool:
    """Whether a factor is a polynomial in r, smooth everywhere: no logs, an integer power, odd with odd powers."""
    return p.logs == 0 and p.alpha >= 0 and float(p.alpha).is_integer() and (int(p.alpha) % 2 == 1) == p.odd
```

In `src/openconv/weights/kinds.py`, replace:
```python
def boundary(problem: Problem) -> list[Mp]:
    """A grid end after earlier sites: minus the moments of the complement, less the end's node (spec 9.1)."""
    product = problem.product
    s = -problem.sides[0]
    z = [-t for t in side(Fraction(0), s, first_node(problem.theta, s), Factor(0), product)]
```
with:
```python
def boundary(problem: Problem) -> list[Mp]:
    """A grid end after earlier sites or of far complex points alone: minus the moments of the complement, less the
    end's node (spec 9.1 and 10)."""
    product = problem.product
    s = -problem.sides[0]
    z = [-t for t in side(Fraction(0), s, first_node(problem.theta, s), Factor(0), product)]
```

In `src/openconv/weights/problem.py`, replace:
```python
    @property
    def kind(self) -> str:
        """universal, outside (outside points or complex points only), boundary (a grid end after earlier sites,
        holding outside points on its summed side only) or later."""
        if not self.earlier:
            return "outside" if self.outside or self.lifted else "universal"
        ahead = all(self.sides[0] * f.at > 0 for f in self.outside)
        if self.factor.trivial and len(self.sides) == 1 and ahead and not self.lifted:
            return "boundary"
        return "later"

    def canon(self) -> tuple[object, ...]:
```
with:
```python
    @property
    def kind(self) -> str:
        """universal, outside (outside points or complex points only), boundary (a grid end holding outside points on
        its summed side only, after earlier sites or complex ones far off the axis alone) or later."""
        ahead = all(self.sides[0] * f.at >= 0 for f in self.outside)  # a complex point may lie straight above the end
        alone = bool(self.outside) and all(f.lift for f in self.outside)
        if self.factor.trivial and len(self.sides) == 1 and ahead and not self.lifted and (self.earlier or alone):
            return "boundary"
        if not self.earlier:
            return "outside" if self.outside or self.lifted else "universal"
        return "later"

    def canon(self) -> tuple[object, ...]:
```

In `src/openconv/weights/tables.py`, replace:
```python
REFERENCE = 1024
DEGREE = 5
FIRST_ROW_GAP = 32  # tables in n run up to n = 31
FOLD_GAP = 12  # a grid end whose earlier points all lie this many steps behind it or more folds their series
FOLD_TERMS = 40  # the terms fall like (m + r)! / (2 pi rho)^(m + r): 2e-21 of the weights at rho = 12, k = 19
_ROWS: dict[tuple[str, tuple[int, ...], int], list[list[Mp]]] = {}
_BASES: dict[tuple[Fraction, int, tuple[int, ...], int], list[list[Mp]]] = {}
```
with:
```python
REFERENCE = 1024
DEGREE = 5
FIRST_ROW_GAP = 32  # tables in n run up to n = 31
FOLD_GAP = 12  # a grid end whose points all lie this many steps away or more on its summed side folds their series
FOLD_TERMS = 40  # the terms fall like (m + r)! / (2 pi rho)^(m + r): 2e-21 of the weights at rho = 12, k = 19
_ROWS: dict[tuple[str, tuple[int, ...], int], list[list[Mp]]] = {}
_BASES: dict[tuple[Fraction, int, tuple[int, ...], int], list[list[Mp]]] = {}
```

In `src/openconv/weights/tables.py`, replace:
```python
def folds(problem: Problem) -> bool:
    """Whether a grid end after complex points takes the folded series: its earlier points all lie behind it, at
    least FOLD_GAP steps away."""
    if problem.kind != "boundary" or not any(f.lift for f in problem.product):
        return False
    s = -problem.sides[0]
    return all(-s * f.at > 0 and math.hypot(-s * f.at, f.lift) >= FOLD_GAP for f in problem.product)


def bases(theta: Fraction, s: int, stencil: tuple[int, ...], k: int) -> list[list[Mp]]:
```
with:
```python
def folds(problem: Problem) -> bool:
    """Whether a grid end that holds complex points takes the folded series: every point it holds lies on its summed
    side or straight above it, at least FOLD_GAP steps away."""
    if problem.kind != "boundary" or not any(f.lift for f in problem.product):
        return False
    s = -problem.sides[0]
    return all(-s * f.at >= 0 and math.hypot(-s * f.at, f.lift) >= FOLD_GAP for f in problem.product)


def bases(theta: Fraction, s: int, stencil: tuple[int, ...], k: int) -> list[list[Mp]]:
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py tests/weights/test_problem.py tests/weights/test_routes.py tests/weights/test_rows.py`
Expected: `213 passed, 29 deselected`, in about 310 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1026 passed, 50 deselected`, in about 800 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/trapezoid.py src/openconv/weights/kinds.py src/openconv/weights/problem.py src/openconv/weights/tables.py tests/test_trapezoid.py tests/weights/test_problem.py tests/weights/test_routes.py tests/weights/test_rows.py
git commit -q -m "feat(trapezoid): range ends hold far complex points within end reach"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 4: Complex points move to nodes only by rounding

**Files:**
- Modify: `src/openconv/trapezoid.py`
- Test: `tests/test_trapezoid.py`

**Interfaces:**
- Consumes, from Task 3: `Sites.positions(i)`. From M4b: `SNAP` ($10^{-12}$ steps) and `Sites.lattice` in `openconv.trapezoid`; `lorentzian(a)` of `openconv.kernels.builtin`. In `tests/test_trapezoid.py`, `apply`, `planned` and `exp_lorentzian`.
- Produces, in `openconv.trapezoid`: `NOISE` ($4u$, in steps): `Sites.positions` moves a complex point to a node or to a known point only within `NOISE` times the scale of `SNAP`, $\max(1, (\lvert t \rvert + \lvert t_0 \rvert)/h)$. Real points keep `SNAP`.

**Decisions.**
- `SNAP` lets positions within $10^{-12}$ steps coincide (Section 10, step 7). That suits real points. A complex point moved by $s$ steps changes the result by about $s/\lambda$, since its weights vary on the scale of its lift. On a Log grid the Lorentzian's pair at a node lies $a^2/2$ past it in $t$, $8 \times 10^{-12}$ steps at $a = 10^{-6}$ and $h = 1/16$, where $\lambda = 1.6 \times 10^{-5}$. `SNAP` put it on the node and cost $3.2 \times 10^{-7}$ of the result at the last output.
- `NOISE` keeps only the moves that rounding $t$ and $t_0$ causes, so that a pair on a node stays on it. The error at that output drops to $6.6 \times 10^{-11}$.

- [ ] **Step 1: Write the failing test**

In `tests/test_trapezoid.py`, replace:
```python
    whole exponent, of which a pair would hold half. So no range end holds it, even at order 2, where end reach is
    7.7e4 steps, and like a real point outside the range it costs order k + 1 there (spec 9.1 and 10)."""
    assert held(ABEL, 1 / 32, 2, 257) == set()


def test_data_point_is_a_site_of_every_output():
```
with:
```python
    whole exponent, of which a pair would hold half. So no range end holds it, even at order 2, where end reach is
    7.7e4 steps, and like a real point outside the range it costs order k + 1 there (spec 9.1 and 10)."""
    assert held(ABEL, 1 / 32, 2, 257) == set()


def test_a_complex_point_moves_to_a_node_only_by_rounding():
    """On Log the Lorentzian's pair at the end node lies a^2 / 2 past it in t, 8e-12 steps at a = 1e-6, beyond rounding.
    Moving it to the node would cost a / pi (spec 10, step 7)."""
    grid = grids.Log(r0=math.exp(-6), h=1 / 16, n=97)
    got = apply(planned(builtin.lorentzian(1e-6), grid), np.exp(grid.r))[-1]
    exact = exp_lorentzian(grid.r[-1], 1e-6, grid.r[0], grid.r[-1]) * 1e-6 / math.pi
    assert abs(got / exact - 1) < 1e-9  # 6.6e-11, and 3.2e-7 at the node


def test_data_point_is_a_site_of_every_output():
```

- [ ] **Step 2: Run it to see it fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py`
Expected: `1 failed, 111 passed, 2 deselected`, in about 367 s: `test_a_complex_point_moves_to_a_node_only_by_rounding` fails with `assert np.float64(3.1840654290959947e-07) < 1e-09`.

- [ ] **Step 3: Move complex points only by rounding**

In `src/openconv/trapezoid.py`, replace:
```python
EPS = 10 * np.finfo(float).eps
MAX_EXP = math.log(np.finfo(float).max)  # e^u is finite below this
SNAP = 1e-12  # in steps: points and nodes closer than this coincide (spec 10, step 7)
DENOMINATOR = 1000  # an output shift within SNAP of a fraction with this denominator or less is that fraction
MAX_GROWTH = 100  # terms over value at the nodes of an output: past 150, kernel 4 at order 6 loses to order 0
KERNEL, DATA, KINK, END = 0, 1, 2, 3  # the ranks of sites: kernel points, data points, kinks, range ends (spec 9.1)
```
with:
```python
EPS = 10 * np.finfo(float).eps
MAX_EXP = math.log(np.finfo(float).max)  # e^u is finite below this
SNAP = 1e-12  # in steps: points and nodes closer than this coincide (spec 10, step 7)
NOISE = 4 * np.finfo(float).eps  # in steps, like SNAP: complex points move only by rounding, a move s costs s / lift
DENOMINATOR = 1000  # an output shift within SNAP of a fraction with this denominator or less is that fraction
MAX_GROWTH = 100  # terms over value at the nodes of an output: past 150, kernel 4 at order 6 loses to order 0
KERNEL, DATA, KINK, END = 0, 1, 2, 3  # the ranks of sites: kernel points, data points, kinks, range ends (spec 9.1)
```

In `src/openconv/trapezoid.py`, replace:
```python
            out[power] = None
            if not np.isfinite(tau[i]):
                continue
            t = float(np.real(tau[i]))
            x = (t - t0) / h
            tol = SNAP * max(1.0, (abs(t) + abs(t0)) / h)
            on = Fraction(round(x * self.lattice), self.lattice)
            at = on if abs(x - on) <= tol else next((p for p in known if abs(x - p) <= tol), Fraction(x))
            if at not in known:
                known.append(at)
            point = (at, Fraction(abs(float(np.imag(tau[i]))) / h))
            if not far[i]:
                out[power] = point
            elif point[1] and np.imag(sigma[i]):  # a real point off the axis stays in u (locate)
```
with:
```python
            out[power] = None
            if not np.isfinite(tau[i]):
                continue
            t, lift = float(np.real(tau[i])), abs(float(np.imag(tau[i]))) / h
            x = (t - t0) / h
            tol = (NOISE if lift else SNAP) * max(1.0, (abs(t) + abs(t0)) / h)
            on = Fraction(round(x * self.lattice), self.lattice)
            at = on if abs(x - on) <= tol else next((p for p in known if abs(x - p) <= tol), Fraction(x))
            if at not in known:
                known.append(at)
            point = (at, Fraction(lift))
            if not far[i]:
                out[power] = point
            elif point[1] and np.imag(sigma[i]):  # a real point off the axis stays in u (locate)
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py`
Expected: `112 passed, 2 deselected`, in about 325 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1027 passed, 50 deselected`, in about 671 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/trapezoid.py tests/test_trapezoid.py
git commit -q -m "fix(trapezoid): complex points move to nodes only by rounding"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 5: Kernels 2 and 3 on a Sinh line and on Log and Atomic grids

**Files:**
- Test: `tests/test_builtins.py`

**Interfaces:**
- Consumes, from Tasks 1 to 4: complex points on Sinh, Log and Atomic grids through `oc.Conv`. From M4b: in `tests/test_builtins.py`, `NEAR` (kernels 2 and 3: the kernel at $a$, $K f$ at $a$ and the integral of $K f$ over the line), `A`, `LIFTS`, `THETAS`, `line(h)`, `line_exact(name, y, a)`, `order(coarse, fine)`, `_moments`, and `Sites` and `prefetch`, which the file imports; the grids `oc.grids.Sinh(r0, h, n, t0)`, `oc.grids.Log(r0, h, n)` and `oc.grids.Atomic(r0, h, n)`.
- Produces, in `tests/test_builtins.py`:
  - `LIFTED` per line, `A_RADIAL` and `RADIAL_10`;
  - `sinh_line(h)`, `log_grid(h)`, `atomic_grid(h)`, `LINES`, `RADIAL` (the grid and the distance in $t$ that counts as near an end) and `ONE` (the result of kernel 2 or 3 for $f = 1$);
  - the fixtures `line_name` (the uniform line, and the Sinh line in the slow job) and `radial_name` (Log and Atomic, in the slow job), which compute the moments of their grid in parallel;
  - `line_error(name, a, h, k, theta, *, line="uniform")` and `radial_errors(name, grid, h, k, theta)`;
  - `test_complex_points_on_radial_grids_reach_order_k` and `test_complex_points_on_radial_grids_are_held_to_tolerances_at_order_10`.

**Decisions.**
- Kernels 2 and 3 support Uniform, Sinh, Log and Atomic grids (Section 6.5, which Task 7 amends). Their natural grid is Uniform, so the default run keeps the uniform line, and the Sinh line and the Log and Atomic grids run in the slow job (Section 14). Each grid's fixture computes its moments in parallel, so the default run computes none for the slow grids.
- The Sinh line runs the line tests of M4b: criterion 3 at $a = 10^{-4}$ between $h = 1/8$ and $1/16$, and the lifts $10^{-4}$, $1$ and $10$ steps at $h = 1/16$ (Section 14). It runs from about $-22$ to $22$, so that $e^{-r^2}$ lies below rounding over the end stencils of order 10.
- Measured on the Sinh line: the orders are $1.98$ to $2.13$, $5.74$ to $5.93$ and $9.88$ to $10.51$ for $k = 2$, $6$ and $10$, and the Lorentzian with $\theta = 0$ gives $1.00$, $4.85$ and $8.99$, order $k - 1$ as criterion 3 allows. The step in $r$ grows to $\sqrt2\, h$ at $\lvert y \rvert = 1$, so the errors at the lifts $10^{-4}$ and $1$ are larger than on the uniform line: at most $4.7 \times 10^{-5}$, $7.1 \times 10^{-9}$ and $1.2 \times 10^{-11}$ for $k = 2$, $6$ and $10$ at $\theta = 0$, and $2.8 \times 10^{-3}$, $3.4 \times 10^{-7}$ and $9.8 \times 10^{-10}$ at $\theta = \tfrac12$. `LIFTED` holds the bounds per line: 5 times the largest error, rounded up to a power of ten. At 10 steps only rounding remains, $4.4 \times 10^{-16}$.
- On Log and Atomic grids the tests take $a = 10^{-3}$ (`A_RADIAL`) and the data $f = 1$, whose result is closed form (`ONE`). In $t$ that data is $\varphi'(t)$, smooth to the grid end, so the orders settle at coarse steps, as $e^{-r^2}$ does not near the end. The Log grid ends at $r = 0.8$ and spans 8 in $t$, and the Atomic grid runs from $r = 0$ to about $0.8$. At $h = 1/16$ the pairs lie from $0.02$ steps off the axis at the grid end to $21$ at the start of the Log grid, and up to $1.6$ on the Atomic grid. So the Log grid has pairs within $R$, beyond it, and within end reach of its start.
- Measured between $h = 1/8$ and $1/16$, near the start, near the end and away from both: at $k = 2$ the orders are $2.66$ to $3.04$, $2.03$ to $2.25$ and $1.96$ to $2.50$, and at $k = 6$ $5.81$ to $7.50$, $5.97$ to $6.14$ and $5.85$ to $6.72$. The Lorentzian with $\theta = 0$ gives $1.31$ and $5.25$ near the end, order $k - 1$.
- At $k = 10$ the errors reach rounding before they settle, as for kernels 12 to 15 on Log grids (criterion 3), so they are held to tolerances at $h = 1/16$. Measured: at most $4.4 \times 10^{-13}$ at $\theta = 0$ and $6.4 \times 10^{-15}$ at $\theta = \tfrac12$. At $\theta = 0$ the last output lies on the grid end, where rounding $t$ costs $\tfrac{2}{\pi}\, \mathrm{ulp}(t)\, \varphi'(t)/(2a) = 4.5 \times 10^{-13}$ of the result at $t = 8$. `RADIAL_10` is 5 times the largest error, rounded up to a power of ten.
- Step 2 runs the tests on the code of Task 2. Then the start of the Log grid leaves its far pairs in $u$, and the errors at $k = 10$ reach $4.0 \times 10^{-12}$ near it, above the bound $10^{-13}$ at $\theta = \tfrac12$. Task 4 changes none of these cases. Its own test pins it.

- [ ] **Step 1: Write the tests**

In `tests/test_builtins.py`, replace:
```python
"""The built-in kernels 1 to 11 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""

import functools
import math
```
with:
```python
"""The built-in kernels 1 to 11 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform.

In the slow job kernels 2 and 3 also run on a Sinh line and on Log and Atomic grids, where their complex points move
with the output.
"""

import functools
import math
```

In `tests/test_builtins.py`, replace:
```python
THETAS = (0.0, 0.5)
A = 1e-4  # a and eps of kernels 2 and 3 where their orders are measured: below both steps, so near the axis
LIFTS = (1e-4, 1.0, 10.0)  # the distances of the complex points from the axis in steps, at the step 1/16
LIFTED = {  # the bounds for (k, theta) at the lifts 1e-4 and 1: 5 times the largest error, rounded up to a power of ten
    (2, 0.0): 1e-3,
    (2, 0.5): 1e-2,
    (6, 0.0): 1e-8,
    (6, 0.5): 1e-6,
    (10, 0.0): 1e-12,
    (10, 0.5): 1e-10,
}


@dataclass(frozen=True)
```
with:
```python
THETAS = (0.0, 0.5)
A = 1e-4  # a and eps of kernels 2 and 3 where their orders are measured: below both steps, so near the axis
LIFTS = (1e-4, 1.0, 10.0)  # the distances of the complex points from the axis in steps, at the step 1/16
LIFTED = {  # the bounds per line for (k, theta) at the lifts 1e-4 and 1: 5 times the largest error, rounded up to a
    # power of ten. The Sinh line's step in r grows to 1.41 h at |y| = 1, where its errors at order 10 reach 50 to 200
    # times those of the uniform line.
    "uniform": {(2, 0.0): 1e-3, (2, 0.5): 1e-2, (6, 0.0): 1e-8, (6, 0.5): 1e-6, (10, 0.0): 1e-12, (10, 0.5): 1e-10},
    "sinh": {(2, 0.0): 1e-3, (2, 0.5): 1e-1, (6, 0.0): 1e-7, (6, 0.5): 1e-5, (10, 0.0): 1e-10, (10, 0.5): 1e-8},
}
A_RADIAL = 1e-3  # a and eps of kernels 2 and 3 on Log and Atomic grids, with the data f = 1
RADIAL_10 = {0.0: 1e-11, 0.5: 1e-13}  # the bounds at order 10 and h = 1/16: 5 times the largest error, rounded up


@dataclass(frozen=True)
```

In `tests/test_builtins.py`, replace:
```python
    return oc.grids.Uniform(h=h, n=round(12 / h) + 1, start=-6.0)


LINE = {2: 1 / 16, 6: 1 / 16}  # the coarse steps of kernel 4 on the line
POINT = oc.Form(oc.power(0.5, at=0))  # the data sqrt(r) exp(-r^2)


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of every plan below, computed in parallel: Conv computes what is missing one by one."""
    plans = [
        (case.kernel, uniform(case, step), k, theta, None)
        for case in CASES.values()
```
with:
```python
    return oc.grids.Uniform(h=h, n=round(12 / h) + 1, start=-6.0)


def sinh_line(h):
    """The Sinh grid with r0 = 1 from about -22 to 22: its step in r grows from h at r = 0 to 22 h at the ends, so
    exp(-r^2) lies below rounding over the end stencils of order 10 from h = 1/8."""
    m = round(math.asinh(22) / h)
    return oc.grids.Sinh(r0=1.0, h=h, n=2 * m + 1, t0=-m * h)


def log_grid(h):
    """The Log grid that ends at r = 0.8 and spans 8 in t."""
    return oc.grids.Log(r0=0.8 * math.exp(-8), h=h, n=round(8 / h) + 1)


def atomic_grid(h):
    """The Atomic grid with r0 = 0.01 from r = 0 to about 0.8, which spans 4.375 in t."""
    return oc.grids.Atomic(r0=0.01, h=h, n=round(4.375 / h) + 1)


LINES = {"uniform": line, "sinh": sinh_line}
RADIAL = {"log": (log_grid, 1.0), "atomic": (atomic_grid, 0.5)}  # and the distance in t that counts as near an end
ONE = {  # the integral of kernel 2 or 3 at a times f = 1 over r from lo to hi
    "lorentzian": lambda y, a, lo, hi: (np.arctan((hi - y) / a) + np.arctan((y - lo) / a)) / np.pi,
    "soft_coulomb": lambda y, a, lo, hi: np.arcsinh((hi - y) / a) + np.arcsinh((y - lo) / a),
}


LINE = {2: 1 / 16, 6: 1 / 16}  # the coarse steps of kernel 4 on the line
POINT = oc.Form(oc.power(0.5, at=0))  # the data sqrt(r) exp(-r^2)


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of the plans below, computed in parallel: Conv computes what is missing one by one. Those of
    kernels 2 and 3 come with their grids."""
    plans = [
        (case.kernel, uniform(case, step), k, theta, None)
        for case in CASES.values()
```

In `tests/test_builtins.py`, replace:
```python
        (CASES["exponential"].kernel, line(s), k, t, None) for k, h in LINE.items() for s in (h, h / 2) for t in THETAS
    ]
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
        [
            p
```
with:
```python
        (CASES["exponential"].kernel, line(s), k, t, None) for k, h in LINE.items() for s in (h, h / 2) for t in THETAS
    ]
    plans += [(CASES["exponential"].kernel, uniform(CASES["exponential"], 1 / 64), 6, 0.0, POINT)]
    prefetch(
        [
            p
```

In `tests/test_builtins.py`, replace:
```python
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
with:
```python
        return float(NEAR[name][2](mp.mpf(y), mp.mpf(a)))


def line_error(name, a, h, k, theta, *, line="uniform"):  # noqa: PLR0913
    """The largest error of kernel 2 or 3 over the outputs |y| <= 1 on the line, relative to |exact|."""
    grid = LINES[line](h)
    conv = oc.Conv(NEAR[name][0](a), grid, order=k, output_shift=theta)
    near = np.abs(conv.y) <= 1
    exact = np.array([line_exact(name, float(v), a) for v in conv.y[near]])
    return np.max(np.abs(conv.execute(np.exp(-(grid.r**2)))[near] / exact - 1))


@pytest.fixture(scope="module", params=["uniform", pytest.param("sinh", marks=pytest.mark.slow)])
def line_name(request):
    """A line for kernels 2 and 3, after their moments on it are computed in parallel. The uniform line is their
    natural grid, and the Sinh line runs in the slow job (spec Section 14)."""
    near = [(A, 1 / 8), (A, 1 / 16)] + [(lift / 16, 1 / 16) for lift in LIFTS]
    prefetch(
        [
            p
            for make, _, _ in NEAR.values()
            for a, h in near
            for k in (2, 6, 10)
            for theta in THETAS
            for p in Sites(make(a), LINES[request.param](h), order=k, theta=theta).needed()
        ],
    )
    return request.param


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6, 10])
@pytest.mark.parametrize("name", NEAR)
def test_complex_points_near_the_axis_reach_order_k(name, k, theta, line_name):
    """Criterion 3 at a = 1e-4, below both steps. With the outputs on nodes the Lorentzian reaches k - 1 (check L)."""
    expected = k - 1 if name == "lorentzian" and theta == 0 else k
    coarse, fine = (line_error(name, A, h, k, theta, line=line_name) for h in (1 / 8, 1 / 16))
    assert order(coarse, fine) >= expected - 0.3


@pytest.mark.parametrize("lift", LIFTS)
@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6, 10])
@pytest.mark.parametrize("name", NEAR)
def test_complex_points_hold_from_1e_4_to_10_steps_from_the_axis(name, k, theta, lift, line_name):
    """Spec Section 14. At 10 steps from the axis the kernels are smooth on the grid, so only rounding remains."""
    tolerance = 1e-14 if lift == 10 else LIFTED[line_name][k, theta]
    assert line_error(name, lift / 16, 1 / 16, k, theta, line=line_name) < tolerance


def radial_errors(name, grid, h, k, theta):
    """The largest errors of kernel 2 or 3 with f = 1 near the start, near the end and away, relative to |exact|."""
    make, d = RADIAL[grid]
    grid = make(h)
    conv = oc.Conv(NEAR[name][0](A_RADIAL), grid, order=k, output_shift=theta)
    inside = conv.y <= grid.r[-1]
    exact = ONE[name](conv.y[inside], A_RADIAL, grid.r[0], grid.r[-1])
    error = np.abs(conv.execute(np.ones(grid.n))[inside] / exact - 1)
    t = (grid.t + theta * h)[inside]
    start, end = t <= grid.t[0] + d, t >= grid.t[-1] - d
    return error[start].max(), error[end].max(), error[~(start | end)].max()


@pytest.fixture(scope="module", params=[pytest.param(name, marks=pytest.mark.slow) for name in RADIAL])
def radial_name(request):
    """A Log or Atomic grid for kernels 2 and 3, after their moments on it are computed in parallel. Both run in the
    slow job (spec Section 14)."""
    steps = [(1 / 8, 2), (1 / 16, 2), (1 / 8, 6), (1 / 16, 6), (1 / 16, 10)]
    prefetch(
        [
            p
            for make, _, _ in NEAR.values()
            for h, k in steps
            for theta in THETAS
            for p in Sites(make(A_RADIAL), RADIAL[request.param][0](h), order=k, theta=theta).needed()
        ],
    )
    return request.param


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6])
@pytest.mark.parametrize("name", NEAR)
def test_complex_points_on_radial_grids_reach_order_k(name, radial_name, k, theta):
    """Criterion 3 near both ends and away from them, between h = 1/8 and 1/16, with the Lorentzian's exception.

    The data f = 1 is phi'(t) in t, so the orders settle at coarse steps, as exp(-r^2) does not near the grid end.
    """
    expected = k - 1 if name == "lorentzian" and theta == 0 else k
    coarse, fine = (radial_errors(name, radial_name, h, k, theta) for h in (1 / 8, 1 / 16))
    assert all(order(c, f) >= expected - 0.3 for c, f in zip(coarse, fine, strict=True))


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("name", NEAR)
def test_complex_points_on_radial_grids_are_held_to_tolerances_at_order_10(name, radial_name, theta):
    """With the outputs on nodes the last output lies on the grid end, where rounding t costs 2/pi ulp(t) phi'(t) / 2a
    of the result."""
    assert max(radial_errors(name, radial_name, 1 / 16, 10, theta)) < RADIAL_10[theta]
```

- [ ] **Step 2: Run them without Tasks 3 and 4**

Run:
```bash
git checkout HEAD~2 -- src
nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/test_builtins.py
git checkout HEAD -- src
git status --short
```
Expected: `2 failed, 219 passed`, in about 264 s: `test_complex_points_on_radial_grids_are_held_to_tolerances_at_order_10[log-lorentzian-0.5]` fails with `assert np.float64(3.9535041906901824e-12) < 1e-13`, and `[log-soft_coulomb-0.5]` with `assert np.float64(3.3217872896784684e-13) < 1e-13`. Then `git status --short` prints ` M tests/test_builtins.py` only.

- [ ] **Step 3: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/test_builtins.py`
Expected: `221 passed`, in about 207 s.

- [ ] **Step 4: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1027 passed, 122 deselected`, in about 675 s.

- [ ] **Step 5: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add tests/test_builtins.py
git commit -q -m "test(builtins): kernels 2 and 3 on a Sinh line and on Log and Atomic grids"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 6: Kernels 12 to 15 on Atomic grids

**Files:**
- Test: `tests/test_builtins_log.py`

**Interfaces:**
- Consumes, from M4b: in `tests/test_builtins_log.py`, `CASES` of `Case(kernel, data, smooth, reference, alpha, steps, tolerances)`, `gaussian(y, top)`, `hermite(y, top)`, `TOP`, `THETAS`, `STEP_10`, `ORIGIN`, `order(coarse, fine)`, `_moments`, `test_orders_on_the_natural_grid` and `test_order_10_is_held_to_tolerances`, and `Sites` and `prefetch`, which the file imports; `oc.Form`, `oc.power(alpha, at=...)`, `oc.Conv(kernel, grid, *, order, output_shift, data)`, and `grid.map.inverse` and `grid.map.dphi`.
- Produces, in `tests/test_builtins_log.py`:
  - `Case.zero`, the order of the data's zero at $r = 0$, in place of `Case.data`: the data is $r^{\mathrm{zero}} e^{-r^2}$. `Case.steps` and `Case.tolerances` are per grid. `SPAN` and `D` go.
  - `log_grid(h)`, `atomic_grid(h)`, `GRIDS` (the grid and the distance in $t$ that counts as near an end) and `declared(case, grid)`;
  - `errors(case, grid, h, k, theta)` and the fixture `grid` (Log, and Atomic in the slow job), which computes the moments of its grid in parallel;
  - `test_orders_on_the_supported_grids`, in place of `test_orders_on_the_natural_grid`, and `test_order_10_is_held_to_tolerances` on both grids.

**Decisions.**
- Kernels 12 to 16 support Atomic grids (Section 6.5, check N), and item 4 runs them there end to end. This task runs kernels 12 to 15, and M4d kernel 16 (Spec changes for review, item 4). Their natural grid is Log, so the Atomic cases run in the slow job (Section 14).
- No code changes: the point $-y$ of these kernels is real, and on Atomic grids M4b planned it already. The tests pass on master too. For $y > r_0$ the map sends $-y$ off the axis at $\operatorname{Im} \tau = \pi$, $\pi/h$ steps, beyond $R$ at every step of the tests, so it stays in $u$ (Task 2).
- The Atomic grid with $r_0 = 0.01$ runs from $r = 0$ to about $0.8$, as the Log grid ends at $0.8$. Near an end means within $0.5$ in $t$, as for kernels 2 and 3 (Task 5).
- Atomic grids reach $r = 0$, where the data of kernel 13 ($r e^{-r^2}$) and of `cormack(3)` ($r^3 e^{-r^2}$) vanish. Kernel 13 is $1/r$ at $y = 0$, and `cormack(3)` has a pole of order 2 at $r = 0$. On Atomic grids the tests declare the zero as a data form, `Form(power(zero, at=0))` (`declared`), and run the data $e^{-r^2}$ with it. Undeclared, kernel 13 at $\theta = 0$ raises `ValueError: the integral diverges at y = 0: the exponents at r = 0 add up to -1`, and the order of `cormack(3)` near the start at $k = 6$ drops to $4.24$ at $\theta = \tfrac12$ and $5.33$ at $\theta = 0$ (Step 2), below the $5.7$ of criterion 3. Declared, it is $6.65$.
- The outputs run from $r > 0$: at $y = 0$ the exact result of `cormack(3)` is 0. The measure $\sum \lvert K f \rvert$ takes the trapezoidal weights $h \varphi'(t)$, which are $h r$ on Log grids only.
- The steps on Atomic grids are $1/16$ at $k = 2$, and $1/32$ at $k = 6$, $1/64$ for `cormack(3)`. Measured near the start, near the end and away from both, at $\theta = 0$, then $\tfrac12$:
  - `abel()` and `abel_inverse_kernel()`: $2.96$, $1.95$, $2.63$ and $2.87$, $1.95$, $2.58$ at $k = 2$; $7.03$, $5.96$, $6.85$ and $7.03$, $5.96$, $6.99$ at $k = 6$;
  - `cormack(3)`: $3.09$, $2.34$, $2.40$ and $3.09$, $2.48$, $2.36$ at $k = 2$; $6.65$, $7.28$, $6.80$ and $6.65$, $7.93$, $6.36$ at $k = 6$;
  - `erdelyi_kober(0.25)`: $3.52$, $1.96$, $2.28$ and $2.37$, $1.93$, $2.27$ at $k = 2$; $7.43$, $6.08$, $6.57$ and $7.42$, $6.11$, $6.06$ at $k = 6$.
- At $k = 10$ and $h = 1/32$ the errors are held to tolerances, as on Log grids. Measured near the start, near the end and away from both: $2.6 \times 10^{-14}$, $3.5 \times 10^{-12}$ and $7.5 \times 10^{-14}$ for `abel()` and `abel_inverse_kernel()`; $1.9 \times 10^{-13}$, $1.2 \times 10^{-11}$ and $1.9 \times 10^{-13}$ for `cormack(3)`; $2.7 \times 10^{-15}$, $1.6 \times 10^{-12}$ and $1.9 \times 10^{-14}$ for `erdelyi_kober(0.25)`. The tolerances are 5 times the largest error, rounded up to a power of ten.
- The Atomic fixture plans in about 30 s and computes the moments in about 118 s.

- [ ] **Step 1: Write the tests**

In `tests/test_builtins_log.py`, replace:
```python
"""The built-in kernels 12 to 15 (spec Sections 3, 6.5 and 14): formulas, references and orders on Log."""

import math
from dataclasses import dataclass
```
with:
```python
"""The built-in kernels 12 to 15 (spec Sections 3, 6.5 and 14): formulas, references and orders on Log and Atomic."""

import math
from dataclasses import dataclass
```

In `tests/test_builtins_log.py`, replace:
```python
Y = np.array([[0.3], [1.1], [2.0]])
R = np.array([[0.1, 0.7, 1.1, 1.6, 2.4]])
NU, N = 0.25, 3
TOP, SPAN, D = 0.8, 8.0, 1.0  # the grid ends at r = TOP and spans SPAN in t, and near means within D in t of an end
THETAS = (0.0, 0.5)
STEP_10 = 1 / 32  # at order 10 the errors reach rounding before they settle to their order: they are held to tolerances
ORIGIN = oc.grids.Uniform(h=0.1, n=13)  # a grid from r = 0, where cormack's pole and the points +-y meet at y = 0
```
with:
```python
Y = np.array([[0.3], [1.1], [2.0]])
R = np.array([[0.1, 0.7, 1.1, 1.6, 2.4]])
NU, N = 0.25, 3
TOP = 0.8  # the grids end at r = TOP or near it
THETAS = (0.0, 0.5)
STEP_10 = 1 / 32  # at order 10 the errors reach rounding before they settle to their order: they are held to tolerances
ORIGIN = oc.grids.Uniform(h=0.1, n=13)  # a grid from r = 0, where cormack's pole and the points +-y meet at y = 0
```

In `tests/test_builtins_log.py`, replace:
```python
@dataclass(frozen=True)
class Case:
    """A built-in with smooth data, K f and its integral from y to top in mpmath, and the steps its orders need."""

    kernel: oc.Kernel
    data: Callable[[np.ndarray], np.ndarray]
    smooth: Callable  # K(y, r) f(r) / (r - y)^alpha for r > y, smooth up to r = y
    reference: Callable  # of y and top
    alpha: float  # the exponent of the site at y: criterion 2 predicts the order k + 1 + alpha
    steps: dict[int, float]  # the coarse step for the orders 2 and 6, past the data resolution and above rounding
    tolerances: tuple[float, float]  # of the largest errors near the ends and away from them at order 10 and STEP_10


def gaussian(y, top):
```
with:
```python
@dataclass(frozen=True)
class Case:
    """A built-in with the data r^zero exp(-r^2), K f and its integral from y to top in mpmath, and per grid the steps
    its orders need."""

    kernel: oc.Kernel
    zero: int  # the order of the data's zero at r = 0, which Atomic grids reach and declare
    smooth: Callable  # K(y, r) f(r) / (r - y)^alpha for r > y, smooth up to r = y
    reference: Callable  # of y and top
    alpha: float  # the exponent of the site at y: criterion 2 predicts the order k + 1 + alpha
    steps: dict[str, dict[int, float]]  # the coarse steps for the orders 2 and 6, past the data resolution
    tolerances: dict[str, tuple[float, float]]  # of the largest errors near the ends and away at order 10 and STEP_10


def gaussian(y, top):
```

In `tests/test_builtins_log.py`, replace:
```python
CASES = {
    "abel": Case(
        oc.kernels.abel(),
        lambda r: np.exp(-(r**2)),
        lambda y, r: 2 * r * (r + y) ** -0.5 * mp.exp(-(r**2)),
        gaussian,
        -0.5,
        {2: 1 / 64, 6: 1 / 32},
        (1e-10, 1e-12),
    ),
    "abel_inverse_kernel": Case(
        oc.kernels.abel_inverse_kernel(),
        lambda r: r * np.exp(-(r**2)),
        lambda y, r: (r + y) ** -0.5 * r * mp.exp(-(r**2)),
        lambda y, top: gaussian(y, top) / 2,
        -0.5,
        {2: 1 / 64, 6: 1 / 32},
        (1e-10, 1e-12),
    ),
    "cormack": Case(
        oc.kernels.cormack(N),
        lambda r: r**N * np.exp(-(r**2)),
        lambda y, r: 2 * r * mp.chebyt(N, y / r) * (r + y) ** -0.5 * r**N * mp.exp(-(r**2)),
        hermite,
        -0.5,
        {2: 1 / 32, 6: 1 / 64},
        (1e-10, 1e-11),
    ),
    "erdelyi_kober": Case(
        oc.kernels.erdelyi_kober(NU),
        lambda r: np.exp(-(r**2)),
        lambda y, r: 2 * r * (r + y) ** (NU - 1) / mp.gamma(NU) * mp.exp(-(r**2)),
        lambda y, top: mp.exp(-(y**2)) * mp.gammainc(NU, 0, top**2 - y**2, regularized=True),
        NU - 1,
        {2: 1 / 32, 6: 1 / 32},
        (1e-10, 1e-13),
    ),
}


def log_grid(h):
    return oc.grids.Log(r0=TOP * math.exp(-SPAN), h=h, n=round(SPAN / h) + 1)


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of the plans below, computed in parallel: they count positions in steps, so h/2 needs those of h."""
    prefetch(
        [
            p
            for case in CASES.values()
            for k, step in [*case.steps.items(), (10, STEP_10)]
            for theta in THETAS
            for p in Sites(case.kernel, log_grid(step), order=k, theta=theta).needed()
        ]
        + [p for n in range(5) for p in Sites(oc.kernels.cormack(n), ORIGIN).needed()],
    )


def order(coarse, fine):
```
with:
```python
CASES = {
    "abel": Case(
        oc.kernels.abel(),
        0,
        lambda y, r: 2 * r * (r + y) ** -0.5 * mp.exp(-(r**2)),
        gaussian,
        -0.5,
        {"log": {2: 1 / 64, 6: 1 / 32}, "atomic": {2: 1 / 16, 6: 1 / 32}},
        {"log": (1e-10, 1e-12), "atomic": (1e-10, 1e-12)},
    ),
    "abel_inverse_kernel": Case(
        oc.kernels.abel_inverse_kernel(),
        1,
        lambda y, r: (r + y) ** -0.5 * r * mp.exp(-(r**2)),
        lambda y, top: gaussian(y, top) / 2,
        -0.5,
        {"log": {2: 1 / 64, 6: 1 / 32}, "atomic": {2: 1 / 16, 6: 1 / 32}},
        {"log": (1e-10, 1e-12), "atomic": (1e-10, 1e-12)},
    ),
    "cormack": Case(
        oc.kernels.cormack(N),
        N,
        lambda y, r: 2 * r * mp.chebyt(N, y / r) * (r + y) ** -0.5 * r**N * mp.exp(-(r**2)),
        hermite,
        -0.5,
        {"log": {2: 1 / 32, 6: 1 / 64}, "atomic": {2: 1 / 16, 6: 1 / 64}},
        {"log": (1e-10, 1e-11), "atomic": (1e-10, 1e-12)},
    ),
    "erdelyi_kober": Case(
        oc.kernels.erdelyi_kober(NU),
        0,
        lambda y, r: 2 * r * (r + y) ** (NU - 1) / mp.gamma(NU) * mp.exp(-(r**2)),
        lambda y, top: mp.exp(-(y**2)) * mp.gammainc(NU, 0, top**2 - y**2, regularized=True),
        NU - 1,
        {"log": {2: 1 / 32, 6: 1 / 32}, "atomic": {2: 1 / 16, 6: 1 / 32}},
        {"log": (1e-10, 1e-13), "atomic": (1e-11, 1e-13)},
    ),
}


def log_grid(h):
    """The Log grid that ends at r = TOP and spans 8 in t."""
    return oc.grids.Log(r0=TOP * math.exp(-8), h=h, n=round(8 / h) + 1)


def atomic_grid(h):
    """The Atomic grid with r0 = 0.01 from r = 0 to about TOP, which spans 4.375 in t."""
    return oc.grids.Atomic(r0=0.01, h=h, n=round(4.375 / h) + 1)


GRIDS = {"log": (log_grid, 1.0), "atomic": (atomic_grid, 0.5)}  # and the distance in t that counts as near an end


def declared(case, grid):
    """The data's zero at r = 0 as a form on Atomic grids, which reach r = 0, and no form on Log grids."""
    return oc.Form(oc.power(case.zero, at=0)) if grid == "atomic" and case.zero else None


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of cormack on the grid from r = 0, computed in parallel: Conv computes what is missing one by one."""
    prefetch([p for n in range(5) for p in Sites(oc.kernels.cormack(n), ORIGIN).needed()])


def order(coarse, fine):
```

In `tests/test_builtins_log.py`, replace:
```python
        assert abs(case.reference(v, top) / quad - 1) < 1e-31


def errors(case, h, k, theta):
    """The largest errors near the grid start, near its end and away from both, relative to the output or to sum |K f|."""
    grid = log_grid(h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta)
    inside = conv.y < grid.r[-1]
    y, f = conv.y[inside], case.data(grid.r)
    with mp.workdps(30):
        top = mp.mpf(grid.r[-1])
        exact = np.array([float(case.reference(mp.mpf(v), top)) for v in y])
    size = np.abs(case.kernel(y[:, None], grid.r[None, :]) * f) @ (grid.h * grid.r)
    error = np.abs(conv.execute(f)[inside] - exact) / np.maximum(np.abs(exact), size)
    t = np.log(y / grid.r0)
    start, end = t <= D, t >= SPAN - D
    return error[start].max(), error[end].max(), error[~(start | end)].max()


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6])
@pytest.mark.parametrize("name", CASES)
def test_orders_on_the_natural_grid(name, k, theta):
    """Criterion 3 within D of each grid end and criterion 2 away from them, between the steps h and h/2."""
    case = CASES[name]
    (start, end, far), (start_fine, end_fine, far_fine) = (
        errors(case, h, k, theta) for h in (case.steps[k], case.steps[k] / 2)
    )
    assert order(start, start_fine) >= k - 0.3
    assert order(end, end_fine) >= k - 0.3
    assert order(far, far_fine) >= k + 1 + case.alpha - 0.3
```
with:
```python
        assert abs(case.reference(v, top) / quad - 1) < 1e-31


def errors(case, grid, h, k, theta):
    """The largest errors near the grid start, near its end and away from both, relative to the output or to sum |K f|.

    The outputs run from r > 0, where the exact result of cormack is 0, to the grid end.
    """
    make, d = GRIDS[grid]
    form, grid = declared(case, grid), make(h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta, data=form)
    inside = (conv.y > 0) & (conv.y < grid.r[-1])
    y, f = conv.y[inside], grid.r**case.zero * np.exp(-(grid.r**2))
    with mp.workdps(30):
        top = mp.mpf(grid.r[-1])
        exact = np.array([float(case.reference(mp.mpf(v), top)) for v in y])
    size = np.abs(case.kernel(y[:, None], grid.r[None, :]) * f) @ (grid.h * grid.map.dphi(grid.t))
    got = conv.execute(np.exp(-(grid.r**2)) if form else f)[inside]
    error = np.abs(got - exact) / np.maximum(np.abs(exact), size)
    t = np.real(grid.map.inverse(y))
    start, end = t <= grid.t[0] + d, t >= grid.t[-1] - d
    return error[start].max(), error[end].max(), error[~(start | end)].max()


@pytest.fixture(scope="module", params=["log", pytest.param("atomic", marks=pytest.mark.slow)])
def grid(request):
    """A grid for kernels 12 to 15, after their moments on it are computed in parallel. Log is their natural grid, and
    Atomic runs in the slow job (spec Section 14)."""
    make, _ = GRIDS[request.param]
    plans = [(case, k, s) for case in CASES.values() for k, h in case.steps[request.param].items() for s in (h, h / 2)]
    plans += [(case, 10, STEP_10) for case in CASES.values()]
    prefetch(
        [
            p
            for case, k, h in plans
            for theta in THETAS
            for p in Sites(case.kernel, make(h), order=k, theta=theta, data=declared(case, request.param)).needed()
        ],
    )
    return request.param


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6])
@pytest.mark.parametrize("name", CASES)
def test_orders_on_the_supported_grids(name, grid, k, theta):
    """Criterion 3 near each grid end and criterion 2 away from them, between the steps h and h/2."""
    case = CASES[name]
    h = case.steps[grid][k]
    (start, end, far), (start_fine, end_fine, far_fine) = (errors(case, grid, s, k, theta) for s in (h, h / 2))
    assert order(start, start_fine) >= k - 0.3
    assert order(end, end_fine) >= k - 0.3
    assert order(far, far_fine) >= k + 1 + case.alpha - 0.3
```

In `tests/test_builtins_log.py`, replace:
```python
@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("name", CASES)
def test_order_10_is_held_to_tolerances(name, theta):
    """At order 10 on Log the errors approach their order so slowly that rounding sets in first (criterion 3)."""
    start, end, far = errors(CASES[name], STEP_10, 10, theta)
    assert start < CASES[name].tolerances[0]
    assert end < CASES[name].tolerances[0]
    assert far < CASES[name].tolerances[1]
```
with:
```python
@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("name", CASES)
def test_order_10_is_held_to_tolerances(name, grid, theta):
    """At order 10 the errors approach their order so slowly that rounding sets in first (criterion 3)."""
    start, end, far = errors(CASES[name], grid, STEP_10, 10, theta)
    near, away = CASES[name].tolerances[grid]
    assert start < near
    assert end < near
    assert far < away
```

- [ ] **Step 2: Run cormack's Atomic cases with its zero undeclared**

Run:
```bash
sed -i 's/ and case.zero else None/ and case.zero == 1 else None/' tests/test_builtins_log.py
nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" -k "atomic and cormack" tests/test_builtins_log.py
sed -i 's/ and case.zero == 1 else None/ and case.zero else None/' tests/test_builtins_log.py
git diff --stat
```
Expected: `2 failed, 4 passed, 75 deselected`, in about 238 s: `test_orders_on_the_supported_grids[atomic-cormack-6-0.0]` fails with `assert 5.326713298088852 >= (6 - 0.3)`, and `[atomic-cormack-6-0.5]` with `assert 4.243211207830174 >= (6 - 0.3)`, both near the grid start. Then `git diff --stat` prints `1 file changed, 80 insertions(+), 51 deletions(-)`.

- [ ] **Step 3: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/test_builtins_log.py`
Expected: `81 passed`, in about 222 s.

- [ ] **Step 4: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1027 passed, 146 deselected`, in about 595 s.

- [ ] **Step 5: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add tests/test_builtins_log.py
git commit -q -m "test(builtins): kernels 12 to 15 on Atomic grids"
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
   openAbel's tables are named as in 0.7.0. That release dropped `coeffs_inv_sqrt_sing` as unused; it remains in openAbel's history.
2. **Order.** For every built-in kernel on every grid it supports, with smooth reference data, the observed order between $h$ and $h/2$, at the outputs a fixed distance from every meeting point (Section 8), is at most $0.3$ below the order the rule predicts for the least regular site ($k + 1 + \alpha$, with the error divided by $\lvert \log h \rvert^{p}$ at sites with $p$ log factors), until the data resolution or rounding limits it. It can be higher: for kernel 8 with $\nu = \tfrac12$, $\theta = 0$ and $k = 10$ it is $11.55$ at the distance $0.5$ from the grid start, where the rule predicts $k + \tfrac12$ (check M). It can also approach the prediction slowly. For kernel 7 with $\alpha = \tfrac12$, $\theta = \tfrac12$ and $k = 6$ the rule predicts $6.5$. At the distance $0.5$ from the grid end, the end's error term, of order $k + 1$, is not yet small against the power's and partly cancels it, so the order there is $6.07$ between $h = 1/16$ and $1/32$ and $6.20$ between $1/32$ and $1/64$. On a line with no grid end near, it is $6.50$ at every step. The tests take $h = 1/8$, where the far order is $6.99$ (Section 14). Near meeting points criterion 3 applies, and its exception for the Lorentzian holds here too.
3. **Uniform accuracy.** Near merging points, grid ends and declared points the accuracy is uniform in the number of steps $n$ to the meeting: the largest error over the outputs within a fixed distance of it has an observed order of at least $k - 0.3$ between $h$ and $h/2$ (check M), until the data resolution or rounding limits it. It can exceed the error far away, where the order is higher, by a factor that grows as $h \to 0$: for kernel 8 with $\nu = \tfrac12$, $\theta = 0$, $k = 10$ and $h = 1/64$ it is $4 \times 10^{-21}$ at $n = 1$ and $8 \times 10^{-24}$ at $n = 64$. For the Abel kernel with $k = 6$ and $h = 1/64$ it is $10^{-13}$ at every $n$ (check F). The Lorentzian is the exception: with the output on a node and a fixed $a < h$, its error is proportional to $a/h$, so its observed order is $k - 1$ (checks L and P). At $k = 10$ on Log grids the errors near the ends approach their order so slowly that rounding sets in first, so there they are held to tolerances (Section 14).
4. **Per-output FMM accuracy.** Every FMM output is within $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert + 10\, u \sum_j \kappa_{ij} \lvert K_{ij} f_j \rvert$ of the exact sum of the float64 terms that the backend keeps, including the tails of exponentially decaying kernels. This holds on non-uniform source and target points too (Section 19).
   - $u$ is the machine epsilon, and $\kappa_{ij} \lvert K_{ij} \rvert = \lvert K_{ij} \rvert + \lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert$ at $(s_i, t_j)$: rounding the points changes each term by that much, so no backend beats the second term.
   - Where the bound underflows, the error is below the smallest normal float.
```
with:
```markdown
   openAbel's tables are named as in 0.7.0. That release dropped `coeffs_inv_sqrt_sing` as unused; it remains in openAbel's history.
2. **Order.** For every built-in kernel on every grid it supports, with smooth reference data, the observed order between $h$ and $h/2$, at the outputs a fixed distance from every meeting point (Section 8), is at most $0.3$ below the order the rule predicts for the least regular site ($k + 1 + \alpha$, with the error divided by $\lvert \log h \rvert^{p}$ at sites with $p$ log factors), until the data resolution or rounding limits it. It can be higher: for kernel 8 with $\nu = \tfrac12$, $\theta = 0$ and $k = 10$ it is $11.55$ at the distance $0.5$ from the grid start, where the rule predicts $k + \tfrac12$ (check M). It can also approach the prediction slowly. For kernel 7 with $\alpha = \tfrac12$, $\theta = \tfrac12$ and $k = 6$ the rule predicts $6.5$. At the distance $0.5$ from the grid end, the end's error term, of order $k + 1$, is not yet small against the power's and partly cancels it, so the order there is $6.07$ between $h = 1/16$ and $1/32$ and $6.20$ between $1/32$ and $1/64$. On a line with no grid end near, it is $6.50$ at every step. The tests take $h = 1/8$, where the far order is $6.99$ (Section 14). Near meeting points criterion 3 applies, and its exception for the Lorentzian holds here too.
3. **Uniform accuracy.** Near merging points, grid ends and declared points the accuracy is uniform in the number of steps $n$ to the meeting: the largest error over the outputs within a fixed distance of it has an observed order of at least $k - 0.3$ between $h$ and $h/2$ (check M), until the data resolution or rounding limits it. It can exceed the error far away, where the order is higher, by a factor that grows as $h \to 0$: for kernel 8 with $\nu = \tfrac12$, $\theta = 0$, $k = 10$ and $h = 1/64$ it is $4 \times 10^{-21}$ at $n = 1$ and $8 \times 10^{-24}$ at $n = 64$. For the Abel kernel with $k = 6$ and $h = 1/64$ it is $10^{-13}$ at every $n$ (check F). The Lorentzian is the exception: with the output on a node and a fixed $a < h$, its error is proportional to $a/h$, so its observed order is $k - 1$ (checks L and P). At $k = 10$ on Log and Atomic grids the errors near the ends approach their order so slowly that rounding sets in first, so there they are held to tolerances (Section 14).
4. **Per-output FMM accuracy.** Every FMM output is within $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert + 10\, u \sum_j \kappa_{ij} \lvert K_{ij} f_j \rvert$ of the exact sum of the float64 terms that the backend keeps, including the tails of exponentially decaying kernels. This holds on non-uniform source and target points too (Section 19).
   - $u$ is the machine epsilon, and $\kappa_{ij} \lvert K_{ij} \rvert = \lvert K_{ij} \rvert + \lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert$ at $(s_i, t_j)$: rounding the points changes each term by that much, so no backend beats the second term.
   - Where the bound underflows, the error is below the smallest normal float.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
g(y) = \int K\bigl(y, \varphi(t)\bigr)\, f\bigl(\varphi(t)\bigr)\, \varphi'(t)\, \mathrm{d}t .
$$

A map keeps the type of each singular point and moves its location. The factor $\lvert \varphi(t) - \varphi(\tau) \rvert^{\alpha}$ is $\lvert t - \tau \rvert^{\alpha}$ times a smooth factor, so the same weights apply in $t$ and the distortion goes into $u$ (check C).

Where a declared point lands decides the weight class. Take Abel's $r = -y$:
```
with:
```markdown
g(y) = \int K\bigl(y, \varphi(t)\bigr)\, f\bigl(\varphi(t)\bigr)\, \varphi'(t)\, \mathrm{d}t .
$$

A map keeps the type of each singular point and moves its location. The factor $\lvert \varphi(t) - \varphi(\tau) \rvert^{\alpha}$ is $\lvert t - \tau \rvert^{\alpha}$ times a smooth factor, so the same weights apply in $t$ and the distortion goes into $u$ (check C). A real point that the map sends off the axis, such as Abel's $-y$ on a Log grid, is the exception: since $\varphi(\bar\tau) = \varphi(\tau)$, its factor has the exponent $\alpha$ at $\tau$ and at $\bar\tau$, where $\lvert t - \tau \rvert^{\alpha}$ has $\alpha/2$ at each, so it stays in $u$ (Section 10, step 5).

Where a declared point lands decides the weight class. Take Abel's $r = -y$:
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- on a Log grid it lies at $t = s + \mathrm{i}\pi$, and universal weights serve every $y$ (check G);
- on an Atomic grid it lies at $t = \ln(1 - y/r_0)$: between nodes for $y < r_0$, where the weights are computed per site, and $\pi/h$ steps off the axis for $y > r_0$, where universal weights serve (check N).

The complex points $y \pm \mathrm{i} a$ of kernels 2 and 3 ($a = \varepsilon$ for kernel 3) land at $\tau = \varphi^{-1}(y + \mathrm{i} a)$, $\lambda = \lvert \operatorname{Im} \tau \rvert / h$ steps from the axis. On Log and Atomic grids $\lambda = \arctan(a/Y)/h$, with $Y = y$ or $r_0 + y$, and $\operatorname{Re} \tau$ lies about $h \lambda^2 / 2$ steps past the output. So their offset from the nodes changes from output to output, and their weights are computed per site (check P). Sinh grids behave the same way for $y \gg r_0$.

### 4.3 Singular data and singular results
```
with:
```markdown
- on a Log grid it lies at $t = s + \mathrm{i}\pi$, and universal weights serve every $y$ (check G);
- on an Atomic grid it lies at $t = \ln(1 - y/r_0)$: between nodes for $y < r_0$, where the weights are computed per site, and $\pi/h$ steps off the axis for $y > r_0$, where universal weights serve (check N).

The complex points $y \pm \mathrm{i} a$ of kernels 2 and 3 ($a = \varepsilon$ for kernel 3) land at $\tau = \varphi^{-1}(y + \mathrm{i} a)$, $\lambda = \lvert \operatorname{Im} \tau \rvert / h$ steps from the axis. On Log and Atomic grids $\lambda = \arctan(a/Y)/h$, with $Y = y$ or $r_0 + y$, and $\operatorname{Re} \tau$ lies about $h \lambda^2 / 2$ steps past the output. So their offset from the nodes changes from output to output, and their weights are computed per site (check P). Sinh grids behave the same way for $y \gg r_0$. Within $R$ steps of the axis they take sites as on Uniform grids, and farther out $u$ takes them, except near range ends (Section 9.1).

### 4.3 Singular data and singular results
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Special functions.** $r_< = \min(r, y)$ and $r_> = \max(r, y)$. The modified spherical Bessel functions are $i_l(x) = \sqrt{\pi/(2x)}\, I_{l + 1/2}(x)$ and $k_l(x) = \sqrt{2/(\pi x)}\, K_{l + 1/2}(x)$, so kernel 19 tends to kernel 18 as $\kappa \to 0$. In kernel 20, $K(m)$ is the complete elliptic integral of the first kind with parameter $m$, as in `scipy.special.ellipk`.
- **References.** Every closed-form reference agrees with mpmath quadrature at $y = 0.3$ and $1.7$.
- **Grids.** Each built-in lists the grids it supports, and the accuracy tests cover exactly those. The natural grid is the grid of its default test and its example. Kernels 12 to 16 support Atomic grids (check N); kernels 17 and 20 do not in v1 (math item 4).
- **Declarations.** Check K (math item 1) fixed them. Kernel 4 is declared as a kink (rule 5): the terms $\cosh(\kappa (r - y))$ and $-\sinh(\kappa (r - y))/(r - y)$ times `power(1, at=y)`, and `value` for the kernel. The kink gives order $k + 2$ away from grid ends, where two pieces would give $k + 1$; grid ends give $k + 1$ at every output. The terms grow like $e^{\kappa \lvert r - y \rvert}$ and cancel, so the rule takes them only near the kink: at $\kappa = 10$ on $[0, 3]$ with $h = 1/64$ the largest error is $1.4 \times 10^{-7}$, against $0.31$ from the terms alone. Near grid ends the terms grow to about $e^{(k - 1) \kappa h}$ times the kernel on the stencils. At $k = 6$ and $h = 1/64$ the end outputs have errors of $3.1 \times 10^{-4}$ at $\kappa h = 1/2$ and $7.7 \times 10^{-2}$ at $\kappa h = 1$, against $1.3 \times 10^{-5}$ and $1.6 \times 10^{-4}$ inside. Past a growth of about 150 the ends lose to order 0, so the planner raises past 100 (Section 13). Kernel 11 is kernel 10 on a grid from $-1$ to $1$. With a data point other than at the right grid end and $\theta > 0$, the point of the last output of kernels 10 and 11 lies past the grid end, on a side that the data point sums over, so the right grid end guards it (Section 9.1). With $\theta = 0$ that output lies on the grid end and diverges (Section 13). Kernels 18 and 19 are declared as two pieces with their own support. Kernels 7, 9, 10, 17 and 20 are declared by their factor at $y$; kernel 20 takes the coefficient of $\log \lvert r - y \rvert$ from $K(m)$ and the rest from `value`. On a Log grid the point $-y$ of kernels 17 and 20 lies at $t = s + \mathrm{i}\pi$, far from the axis. Kernels 12 and 15 declare the zero of $2r$ at $r = 0$, as the hand-made Abel kernel of Section 5.3 does, and kernel 14 declares its pole there for $n \ge 2$. Left in $u$, the zero costs kernel 12 up to half an order near the axis of an Atomic grid, and the pole drops kernel 14's order there to about 1 (check N). At $y = 0$ the kernel is $2 T_n(0)$, yet the exponents at $r = 0$ add up to $-n$. For odd $n$ the coefficient is zero there. For even $n \ge 2$ the term $2 T_n(0)\, r/\sqrt{r^2 - y^2}$ (kernel 12 times $T_n(0)$) splits off, so the rest is zero there too. The planner leaves out a term whose coefficient is zero on its range (Section 10).
- **Shipped tables.** Built-ins ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ (Section 9.5). Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), and those of the complex points (2, 3). On Uniform grids these are one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ at the complex site, and one set per gap at the grid ends less than 12 steps from the pair. Grid ends farther away fold the series of the pair and need no moments (Section 9.3). M4c sets them on mapped grids (Section 17).

## 7. Grids
```
with:
```markdown
- **Special functions.** $r_< = \min(r, y)$ and $r_> = \max(r, y)$. The modified spherical Bessel functions are $i_l(x) = \sqrt{\pi/(2x)}\, I_{l + 1/2}(x)$ and $k_l(x) = \sqrt{2/(\pi x)}\, K_{l + 1/2}(x)$, so kernel 19 tends to kernel 18 as $\kappa \to 0$. In kernel 20, $K(m)$ is the complete elliptic integral of the first kind with parameter $m$, as in `scipy.special.ellipk`.
- **References.** Every closed-form reference agrees with mpmath quadrature at $y = 0.3$ and $1.7$.
- **Grids.** Each built-in lists the grids it supports, and the accuracy tests cover exactly those. The natural grid is the grid of its default test and its example. Kernels 2 and 3 support Uniform, Sinh, Log and Atomic grids. Kernels 12 to 16 support Atomic grids (check N); kernels 17 and 20 do not in v1 (math item 4).
- **Declarations.** Check K (math item 1) fixed them. Kernel 4 is declared as a kink (rule 5): the terms $\cosh(\kappa (r - y))$ and $-\sinh(\kappa (r - y))/(r - y)$ times `power(1, at=y)`, and `value` for the kernel. The kink gives order $k + 2$ away from grid ends, where two pieces would give $k + 1$; grid ends give $k + 1$ at every output. The terms grow like $e^{\kappa \lvert r - y \rvert}$ and cancel, so the rule takes them only near the kink: at $\kappa = 10$ on $[0, 3]$ with $h = 1/64$ the largest error is $1.4 \times 10^{-7}$, against $0.31$ from the terms alone. Near grid ends the terms grow to about $e^{(k - 1) \kappa h}$ times the kernel on the stencils. At $k = 6$ and $h = 1/64$ the end outputs have errors of $3.1 \times 10^{-4}$ at $\kappa h = 1/2$ and $7.7 \times 10^{-2}$ at $\kappa h = 1$, against $1.3 \times 10^{-5}$ and $1.6 \times 10^{-4}$ inside. Past a growth of about 150 the ends lose to order 0, so the planner raises past 100 (Section 13). Kernel 11 is kernel 10 on a grid from $-1$ to $1$. With a data point other than at the right grid end and $\theta > 0$, the point of the last output of kernels 10 and 11 lies past the grid end, on a side that the data point sums over, so the right grid end guards it (Section 9.1). With $\theta = 0$ that output lies on the grid end and diverges (Section 13). Kernels 18 and 19 are declared as two pieces with their own support. Kernels 7, 9, 10, 17 and 20 are declared by their factor at $y$; kernel 20 takes the coefficient of $\log \lvert r - y \rvert$ from $K(m)$ and the rest from `value`. On a Log grid the point $-y$ of kernels 17 and 20 lies at $t = s + \mathrm{i}\pi$, far from the axis. Kernels 12 and 15 declare the zero of $2r$ at $r = 0$, as the hand-made Abel kernel of Section 5.3 does, and kernel 14 declares its pole there for $n \ge 2$. Left in $u$, the zero costs kernel 12 up to half an order near the axis of an Atomic grid, and the pole drops kernel 14's order there to about 1 (check N). At $y = 0$ the kernel is $2 T_n(0)$, yet the exponents at $r = 0$ add up to $-n$. For odd $n$ the coefficient is zero there. For even $n \ge 2$ the term $2 T_n(0)\, r/\sqrt{r^2 - y^2}$ (kernel 12 times $T_n(0)$) splits off, so the rest is zero there too. The planner leaves out a term whose coefficient is zero on its range (Section 10). On Atomic grids a zero of the data at $r = 0$ is declared as a data form, such as `power(3, at=0)` for `cormack(3)` (Section 8). Undeclared, kernel 13 diverges at $y = 0$ with $\theta = 0$, and near the grid start at $k = 6$ `cormack(3)` drops from order $6.65$ to $4.24$ at $\theta = \tfrac12$ and to $5.33$ at $\theta = 0$ (M4c).
- **Shipped tables.** Built-ins ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ (Section 9.5). Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), and those of the complex points (2, 3). On Uniform grids these are one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ at the complex site, and one set per gap at the grid ends less than 12 steps from the pair. Grid ends farther away fold the series of the pair and need no moments (Section 9.3). On mapped grids the pair moves with the output, so there they are one set per output at the complex site and at each range end that holds the pair without folding it (Sections 9.3 and 9.5).

## 7. Grids
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- `Sinh` and `Atomic` take `t0 = h/2` for grids that start half a step from $r = 0$ in $t$. For `Uniform`, `start` is $t_0$.
- A grid exposes `t`, `r`, `h`, `n` and its map as `grid.map`, an object with $\varphi$, $\varphi'$ and $\varphi^{-1}$ that other node layouts can reuse (Section 19). `grid.shifted(theta)` gives the grid of the outputs.
- A user map gives $\varphi$, $\varphi'$ and $\varphi^{-1}$. All three are vectorized and analytic and accept complex arguments, and $\varphi$ is increasing on the real axis. Complex arguments are needed because declared points can be complex or map to complex $t$.

**Outputs.** They sit at $\varphi(t_0 + (i + \theta) h)$ for $i = 0, \dots, n - 1$. On a Log grid the shift is a fixed ratio.
```
with:
```markdown
- `Sinh` and `Atomic` take `t0 = h/2` for grids that start half a step from $r = 0$ in $t$. For `Uniform`, `start` is $t_0$.
- A grid exposes `t`, `r`, `h`, `n` and its map as `grid.map`, an object with $\varphi$, $\varphi'$ and $\varphi^{-1}$ that other node layouts can reuse (Section 19). `grid.shifted(theta)` gives the grid of the outputs.
- A user map gives $\varphi$, $\varphi'$ and $\varphi^{-1}$. All three are vectorized and analytic and accept complex arguments, and $\varphi$ is increasing on the real axis. Complex arguments are needed because declared points can be complex or map to complex $t$.
- The distortion of a factor at $\tau$ is a power of the difference quotient $Q(t, \tau) = (\varphi(t) - \varphi(\tau))/(t - \tau)$, at real $t$ and real or complex $\tau$, with $Q = \varphi'(\tau)$ where they meet (Section 4.2). The built-in maps give $Q$ in closed form. A user map takes, within one unit of $\tau$, where the difference cancels digits, the mean of $\varphi'$ over the segment by 20-point Gauss-Legendre.

**Outputs.** They sit at $\varphi(t_0 + (i + \theta) h)$ for $i = 0, \dots, n - 1$. On a Log grid the shift is a fixed ratio.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Reach.** A site's local problem holds the earlier sites and the outside points within reach of it. Beyond reach, the site uses universal weights and the far points go into $u$. Check O sets the reach:

- **Complex points** on Uniform grids are within reach at every distance, as real points are. Check O found that a pair $\lambda$ steps from the axis left in $u$ costs about $2 e^{-2\pi\lambda}$ of the result, which set $R = \ln(2/\varepsilon)/(2\pi)$ steps with $\varepsilon$ = `eps`: $3.04$, $4.51$ and $5.97$ steps for $10^{-8}$, $10^{-12}$ and $10^{-16}$, for every $k$. That holds only on a line away from other sites. Next to a grid end that leaves the pair in $u$, the error falls only like $\lambda^{-(k + 1)}$ (M4b). For the Lorentzian with $a = \lambda h$ on $[0, 1]$, with $h = 1/200$, $\theta = 0$ and the data $1$ and $r$, the largest errors are $6.9 \times 10^{-6}$, $2.3 \times 10^{-7}$, $2.0 \times 10^{-9}$ and $3.3 \times 10^{-12}$ at $\lambda = 6$, $10$, $20$ and $50$ for $k = 6$, and $5.9 \times 10^{-6}$, $4.3 \times 10^{-8}$, $3.0 \times 10^{-11}$ and $1.4 \times 10^{-15}$ for $k = 10$, against $10^{-14}$ to $10^{-16}$ in the middle of the grid. On mapped grids $R$ stays until M4c: pairs beyond it go into $u$, and nearer ones raise `NotImplementedError`.
- **Real points and grid ends** are within reach at every distance. For Abel's kernels, leaving the point $-y$ in $u$ changes the result by 0.042 to 42 times the site's own error at $n = 64$, and by 0.042 to 9.7 times at $n = 512$. At a grid end the change falls half an order faster, but a reach in steps would still depend on $k$, `eps` and the data. Their weights come from tables in $n$ below 32 and rows in $1/n$ beyond (Section 9.3), as openAbel's do from $n = 128$ on; data points have no rows in $1/n$ yet.
- **A range end other than a guard, with an earlier site and an outside point**, such as the far end of Abel's kernel on a Uniform grid, $N$ steps from $y$ and $N + 2n$ from $-y$, holds only the earlier site's factor, and the outside point goes into $u$, as in openAbel, unless it lies within the end's stencil. Otherwise its moments would depend on two gaps. By check O, a factor left in $u$ at a grid end changes the error at order $k + 1$, the order of a regular end. M2 ran the case for Abel's kernel with $k = 6$ at $y = 0.25$, from $h = 1/32$ to $1/64$: the error falls at order $7.26$, and the change from leaving $-y$ in $u$, which makes up most of the error, at order $7.24$.
```
with:
```markdown
**Reach.** A site's local problem holds the earlier sites and the outside points within reach of it. Beyond reach, the site uses universal weights and the far points go into $u$. Check O sets the reach:

- **Complex points** on Uniform grids are within reach at every distance, as real points are. Check O found that a pair $\lambda$ steps from the axis left in $u$ costs about $2 e^{-2\pi\lambda}$ of the result, which set $R = \ln(2/\varepsilon)/(2\pi)$ steps with $\varepsilon$ = `eps`: $3.04$, $4.51$ and $5.97$ steps for $10^{-8}$, $10^{-12}$ and $10^{-16}$, for every $k$. That holds only on a line away from other sites. Next to a grid end that leaves the pair in $u$, the error falls only like $\lambda^{-(k + 1)}$ (M4b). For the Lorentzian with $a = \lambda h$ on $[0, 1]$, with $h = 1/200$, $\theta = 0$ and the data $1$ and $r$, the largest errors are $6.9 \times 10^{-6}$, $2.3 \times 10^{-7}$, $2.0 \times 10^{-9}$ and $3.3 \times 10^{-12}$ at $\lambda = 6$, $10$, $20$ and $50$ for $k = 6$, and $5.9 \times 10^{-6}$, $4.3 \times 10^{-8}$, $3.0 \times 10^{-11}$ and $1.4 \times 10^{-15}$ for $k = 10$, against $10^{-14}$ to $10^{-16}$ in the middle of the grid. On mapped grids the pairs move with the output. Sites hold those within $R$, and $u$ takes the others, except that range ends other than guards hold those within $R_{\mathrm{end}} = (10^{\max(0, k - 5)}/\varepsilon)^{1/(k + 1)}$ steps, in the range or past the end, since a pair $\rho$ steps away costs about $10^{\max(0, k - 5)} \rho^{-(k + 1)}$ there in $u$ (M4c). A real point that the map sends off the axis stays in $u$, and within $R$ the planner raises `NotImplementedError` (Section 4.2).
- **Real points and grid ends** are within reach at every distance. For Abel's kernels, leaving the point $-y$ in $u$ changes the result by 0.042 to 42 times the site's own error at $n = 64$, and by 0.042 to 9.7 times at $n = 512$. At a grid end the change falls half an order faster, but a reach in steps would still depend on $k$, `eps` and the data. Their weights come from tables in $n$ below 32 and rows in $1/n$ beyond (Section 9.3), as openAbel's do from $n = 128$ on; data points have no rows in $1/n$ yet.
- **A range end other than a guard, with an earlier site and an outside point**, such as the far end of Abel's kernel on a Uniform grid, $N$ steps from $y$ and $N + 2n$ from $-y$, holds only the earlier site's factor, and the outside point goes into $u$, as in openAbel, unless it lies within the end's stencil. Otherwise its moments would depend on two gaps. By check O, a factor left in $u$ at a grid end changes the error at order $k + 1$, the order of a regular end. M2 ran the case for Abel's kernel with $k = 6$ at $y = 0.25$, from $h = 1/32$ to $1/64$: the error falls at order $7.26$, and the change from leaving $-y$ in $u$, which makes up most of the error, at order $7.24$.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| universal | nothing else within reach | under $0.1$ s |
| table in $n$ | gaps that change by whole steps from output to output (Uniform, Sinh) | about 1 min per $\theta$: Abel-Plana for $n < 32$, the series for 35 rows in $1/n$ (check O) |
| per site | non-integer gaps (Atomic, $y < r_0$) | about 2 s per site where the gap is below 22 steps, under 0.1 s beyond (check N) |
| per site, Euler-Maclaurin | complex points on Uniform grids: one problem per $\lambda$ and $\theta$ at the complex site, one per gap at a grid end less than 12 steps from the pair, and one per output at a data point | 30 to 150 ms per complex site, 33 to 37 ms per gap, 0.8 to 2.7 s per output at a data point (M4b) |
| folded | grid ends whose earlier points, complex points among them, all lie at least 12 steps away | 1 to 4 ms per output, without moments (M4b) |

A first use of a few minutes is acceptable. Tables in $n$ run up to $n = 31$. Beyond, 35 rows of moments at $x = 1/n = i/1024$, $i = 0, \dots, 34$, come from the large-$n$ series and are interpolated in $x$ with degree 5. They are scaled as in openAbel's large tables, so that the row $x = 0$ holds the moments of the universal weights. A log at a far point takes the point's distance as its unit in the rows, which keeps them smooth in $x$. The row $x = 0$ is then zero, and the interpolated weights go back to the unit $1$. The weights solved from them agree with the direct ones to $2 \times 10^{-18}$ or better in the four cases of check O, for $\theta = 0$ and $\tfrac12$, relative to the largest weight or to the far factors at the site, whichever is larger. The second measure serves where the weights vanish, as at a grid end with $\theta = \tfrac12$ and $k = 1$. Tables in $n$ for ordered sites (Section 9.1) cost, for $m < 20$ at 40 digits on one core, 0.1 to 0.3 s per $n$ at a grid end and 6 to 12 s per gap at a data point. That is up to about 6 min for $n < 32$ per pair of $\theta$ at a data point, so the engine computes those gaps in parallel (check M). Data points have no rows in $1/n$ yet. Beyond 31 steps the series of check O serves on their unbounded sides, with finite sums between the sites: at gaps 32 and 64 it agrees with Abel-Plana to 40 digits and takes under 0.5 s per gap, against 7 to 8 s. That is one gap per output on a Uniform grid. Per-site moments on Atomic grids are computed at first use. Abel-Plana is needed only where the gap $g$ from the output to $-y$ is below 22 steps, at no more than 11 outputs per grid and $\theta$. From $g = 22$ on the series in $1/g$ serves, and from $g = 64$ on the rows of kernel 13's table in $n$, interpolated in $2/g$, which do not depend on the grid. A free exponent (kernel 15) takes Abel-Plana at every site (check N). A grid end whose earlier points, complex points among them, all lie at least 12 steps away folds their series: it expands their product at the end and sums the 40 terms beyond it as in the large-$n$ series, with the weights of each term from Hurwitz $\zeta$, cached per $\theta$, side and stencil. The folded weights agree with the solved ones to $10^{-20}$ relative to the largest weight for $k \le 19$ (M4b). Complex points have no rows in $1/n$. Neither do a guard that holds points beyond both range ends, nor a range end with two or more earlier or outside factors. They take the large-$n$ series where every other point is at least 30 steps away, under 0.1 s per output, and otherwise 1 to 3 s per output.

### 9.4 Mixed weights for extra families
```
with:
```markdown
| universal | nothing else within reach | under $0.1$ s |
| table in $n$ | gaps that change by whole steps from output to output (Uniform, Sinh) | about 1 min per $\theta$: Abel-Plana for $n < 32$, the series for 35 rows in $1/n$ (check O) |
| per site | non-integer gaps (Atomic, $y < r_0$) | about 2 s per site where the gap is below 22 steps, under 0.1 s beyond (check N) |
| per site, Euler-Maclaurin | complex points on Uniform grids: one problem per $\lambda$ and $\theta$ at the complex site, one per gap at a grid end less than 12 steps from the pair, and one per output at a data point; on mapped grids, one per output at the complex site and at each range end that holds the pair without folding it | 30 to 150 ms per complex site, 33 to 37 ms per gap, 0.8 to 2.7 s per output at a data point (M4b); on mapped grids 64 to 75 ms per output on average, up to 134 ms (M4c) |
| folded | range ends whose points, complex points among them, all lie at least 12 steps away, in the range or straight above the end | 1 to 4 ms per output, without moments (M4b) |

A first use of a few minutes is acceptable. Tables in $n$ run up to $n = 31$. Beyond, 35 rows of moments at $x = 1/n = i/1024$, $i = 0, \dots, 34$, come from the large-$n$ series and are interpolated in $x$ with degree 5. They are scaled as in openAbel's large tables, so that the row $x = 0$ holds the moments of the universal weights. A log at a far point takes the point's distance as its unit in the rows, which keeps them smooth in $x$. The row $x = 0$ is then zero, and the interpolated weights go back to the unit $1$. The weights solved from them agree with the direct ones to $2 \times 10^{-18}$ or better in the four cases of check O, for $\theta = 0$ and $\tfrac12$, relative to the largest weight or to the far factors at the site, whichever is larger. The second measure serves where the weights vanish, as at a grid end with $\theta = \tfrac12$ and $k = 1$. Tables in $n$ for ordered sites (Section 9.1) cost, for $m < 20$ at 40 digits on one core, 0.1 to 0.3 s per $n$ at a grid end and 6 to 12 s per gap at a data point. That is up to about 6 min for $n < 32$ per pair of $\theta$ at a data point, so the engine computes those gaps in parallel (check M). Data points have no rows in $1/n$ yet. Beyond 31 steps the series of check O serves on their unbounded sides, with finite sums between the sites: at gaps 32 and 64 it agrees with Abel-Plana to 40 digits and takes under 0.5 s per gap, against 7 to 8 s. That is one gap per output on a Uniform grid. Per-site moments on Atomic grids are computed at first use. Abel-Plana is needed only where the gap $g$ from the output to $-y$ is below 22 steps, at no more than 11 outputs per grid and $\theta$. From $g = 22$ on the series in $1/g$ serves, and from $g = 64$ on the rows of kernel 13's table in $n$, interpolated in $2/g$, which do not depend on the grid. A free exponent (kernel 15) takes Abel-Plana at every site (check N). A range end whose points, complex points among them, all lie at least 12 steps away, in the range or straight above the end, folds their series: it expands their product at the end and sums the 40 terms beyond it as in the large-$n$ series, with the weights of each term from Hurwitz $\zeta$, cached per $\theta$, side and stencil. The folded weights agree with the solved ones to $10^{-20}$ relative to the largest weight for $k \le 19$ (M4b). Other range ends that hold complex points take the Euler-Maclaurin route. Complex points have no rows in $1/n$. Neither do a guard that holds points beyond both range ends, nor a range end with two or more earlier or outside factors. They take the large-$n$ series where every other point is at least 30 steps away, under 0.1 s per output, and otherwise 1 to 3 s per output.

### 9.4 Mixed weights for extra families
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
### 9.5 Cache and shipped tables

- **Moments, not weights.** The engine caches moments $Z_m$ for $m < 20$. One set serves every $k \le 19$ and every stencil. At a data point the set holds the earlier sites' weights, so their stencils are part of the local problem and of the key (Section 9.1). A solve takes about $0.014$ s. Moments of complex points on Uniform grids go into the cache files like all others. M4c decides whether the per-output moments on mapped grids stay in memory instead (check P).
- **Location.** Moments go into `.npy` files in `$OPENCONV_CACHE_DIR` if it is set, and otherwise in `platformdirs.user_cache_dir("openconv")`.
- **Files.** Each file is keyed by a hash of the local problem in canonical form, including its rule and a format version, so that other rules (Section 19) and later formats get their own files. Files are written atomically (a temporary file, then a rename), so parallel processes can share the cache.
- **Shipped tables.** Built-in kernels ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$, as package data (Section 6.5). The engine generates them at release time.
```
with:
```markdown
### 9.5 Cache and shipped tables

- **Moments, not weights.** The engine caches moments $Z_m$ for $m < 20$. One set serves every $k \le 19$ and every stencil. At a data point the set holds the earlier sites' weights, so their stencils are part of the local problem and of the key (Section 9.1). A solve takes about $0.014$ s. Moments of complex points go into the cache files like all others, on mapped grids too, where they are per output: a file of about 5 kB loads in about 0.06 ms, against 64 to 75 ms on average to compute it (M4c).
- **Location.** Moments go into `.npy` files in `$OPENCONV_CACHE_DIR` if it is set, and otherwise in `platformdirs.user_cache_dir("openconv")`.
- **Files.** Each file is keyed by a hash of the local problem in canonical form, including its rule and a format version, so that other rules (Section 19) and later formats get their own files. Files are written atomically (a temporary file, then a rename), so parallel processes can share the cache.
- **Shipped tables.** Built-in kernels ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$, as package data (Section 6.5). The engine generates them at release time.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
3. **Apply the forms.** Data factors join every term, and the result factor divides every coefficient.
4. **Map** every declared point of every output to $t$: $\tau = \varphi^{-1}(\sigma(y_i))$.
5. **List the sites** of each output. A site is one of:
   - a declared point in the grid's real range, or, on Uniform grids, a complex point $\tau$ whose real part lies in the range of the integral. The site of $\tau$ is the node of that range nearest $\operatorname{Re} \tau$, and it joins a real site on that node (check P). A complex point beyond the range acts as an outside point (Section 9.1);
   - a support boundary;
   - a grid end.
```
with:
```markdown
3. **Apply the forms.** Data factors join every term, and the result factor divides every coefficient.
4. **Map** every declared point of every output to $t$: $\tau = \varphi^{-1}(\sigma(y_i))$.
5. **List the sites** of each output. A site is one of:
   - a declared point in the grid's real range, or a complex point $\tau$ whose real part lies in the range of the integral, on Uniform grids at every distance from the axis and on mapped grids within $R$ (Section 9.1). The site of $\tau$ is the node of that range nearest $\operatorname{Re} \tau$, and it joins a real site on that node (check P). A complex point beyond the range acts as an outside point (Section 9.1);
   - a support boundary;
   - a grid end.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
6. **Correct each site.**
   - Split the factors into $W$ and $u$. $W$ holds the site's own factor, those of the earlier sites within reach and those of the outside points within reach. The later sites' factors, the coefficient, the far factors, the distortion and $\varphi'$ go into $u$, and so do the kinks that Section 9.1 leaves in $u$.
   - Join the sites of all terms at a data point or grid end into one site of the kernel where they agree: the same local problem and stencil, only data factors in $W$, and the stencil inside every support. Its $u$ takes the kernel as a whole, from `value` where given (Section 6.1).
   - Take $\theta$ from the site's position relative to the nodes. At a complex point $\tau$ the offset is $\delta = (\operatorname{Re} \tau - t_j)/h$ and the distance $\lambda = \lvert \operatorname{Im} \tau \rvert / h$, with $t_j$ the site's node.
   - Choose the stencil and get the weights from the engine.
   - For each stencil node $t_j$, at offset $\ell$ from the site, add $h^{1 + p} d_\ell\, \tilde u_i(t_j)$ to $C_{ij}$. Here $\tilde u$ is $u$ without the data, and $d_\ell$ has the powers of $\log h$ summed in, with $h$ scaled at $t_j$ by the slope $\lvert \varphi(t_j) - \varphi(\tau_c) \rvert / \lvert t_j - \tau_c \rvert$ for the log at each point $\tau_c$ in $W$ (Section 4.1).
7. **Nodes on sites.** For output $i$, $T$ leaves out every node that lies on one of its sites (within $10^{-12} h$), on a declared point, a support boundary or a grid end, and the node of each of its complex sites. $C$ carries the full weight there:
```
with:
```markdown
6. **Correct each site.**
   - Split the factors into $W$ and $u$. $W$ holds the site's own factor, those of the earlier sites within reach and those of the outside points within reach. The later sites' factors, the coefficient, the far factors, the distortion and $\varphi'$ go into $u$, and so do the kinks that Section 9.1 leaves in $u$.
   - Join the sites of all terms at a data point or grid end into one site of the kernel where they agree: the same local problem and stencil, only data factors in $W$, and the stencil inside every support. Its $u$ takes the kernel as a whole, from `value` where given (Section 6.1).
   - Take $\theta$ from the site's position relative to the nodes. At a complex point $\tau$ the offset is $\delta = (\operatorname{Re} \tau - t_j)/h$ and the distance $\lambda = \lvert \operatorname{Im} \tau \rvert / h$, with $t_j$ the site's node. Positions within $10^{-12}$ steps of each other coincide, those of complex points only within rounding, since moving $\tau$ by $s$ steps changes the result by about $s/\lambda$.
   - Choose the stencil and get the weights from the engine.
   - For each stencil node $t_j$, at offset $\ell$ from the site, add $h^{1 + p} d_\ell\, \tilde u_i(t_j)$ to $C_{ij}$. Here $\tilde u$ is $u$ without the data, and $d_\ell$ has the powers of $\log h$ summed in, with $h$ scaled at $t_j$ by the slope $\lvert \varphi(t_j) - \varphi(\tau_c) \rvert / \lvert t_j - \tau_c \rvert$ for the log at each point $\tau_c$ in $W$ (Section 4.1).
7. **Nodes on sites.** For output $i$, $T$ leaves out every node that lies on one of its sites (within $10^{-12} h$), on a declared point, a support boundary or a grid end, and the node of each of its complex sites. $C$ carries the full weight there:
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
   The backend sums $\omega_j \tilde K(s_i, t_j) f_j / R(y_i)$ over the remaining pairs, with the support applied.

**Plan time.** Planning takes $0.2$ to $1$ ms per output in M3: $50$ s at $n = 10^5$ for Abel's kernel on a Log grid and $100$ s on a Sinh grid, against $13$ and $15$ ms per execute. For Abel's kernel most of it goes to the rows in $1/n$ (Section 9.3), which the engine interpolates at 40 digits once per output. M4 interpolates them for all sites at once. The planner also holds Python objects per output while it plans: for Abel's kernel on a Sinh grid at $n = 10^6$ planning takes $13$ min and peaks at $7.9$ GB, and the plan keeps $1.3$ GB after it, $1.3$ kB per output. Sites held in arrays would lower that peak; M4 takes it up with the rows in $1/n$.

$C$ is a `scipy.sparse` CSR matrix with about $k$ entries per site and a few sites per output.
```
with:
```markdown
   The backend sums $\omega_j \tilde K(s_i, t_j) f_j / R(y_i)$ over the remaining pairs, with the support applied.

**Plan time.** Planning takes $0.2$ to $1$ ms per output in M3: $50$ s at $n = 10^5$ for Abel's kernel on a Log grid and $100$ s on a Sinh grid, against $13$ and $15$ ms per execute. For Abel's kernel most of it goes to the rows in $1/n$ (Section 9.3), which the engine interpolates at 40 digits once per output. M4 interpolates them for all sites at once. The planner also holds Python objects per output while it plans: for Abel's kernel on a Sinh grid at $n = 10^6$ planning takes $13$ min and peaks at $7.9$ GB, and the plan keeps $1.3$ GB after it, $1.3$ kB per output. Sites held in arrays would lower that peak; M4 takes it up with the rows in $1/n$. On mapped grids the complex points of kernels 2 and 3 add a problem per output within $R$ and per range end that holds them: at $k = 6$ and $h = 1/32$, 163 to 265 problems at $n = 141$ to $257$, which the prefetch computes in 1.6 to 2.5 s with 16 processes. A plan then takes 0.6 to 1.1 s, from memory or from the files alike (M4c).

$C$ is a `scipy.sparse` CSR matrix with about $k$ entries per site and a few sites per output.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  - parity on a grid that does not allow it;
  - for `Sampled`, the length of `values` and $\theta$ against parity.
- **Divergent outputs.** An example is the inverse Abel kernel at $y = 0$ with $\theta = 0$, where the message suggests `output_shift=0.5`. The message suggests another shift only where a shift helps: where points that converge alone meet at the output, and where a principal value meets a grid end at the output, since it needs both sides of its point (kernels 10 and 11 with $\theta = 0$).
- **Unmappable points:** a declared point that the map cannot send to $t$.

`execute` raises `ValueError` if the length of the data does not match the grid, and `TypeError` for input that is not a numeric array.
```
with:
```markdown
  - parity on a grid that does not allow it;
  - for `Sampled`, the length of `values` and $\theta$ against parity.
- **Divergent outputs.** An example is the inverse Abel kernel at $y = 0$ with $\theta = 0$, where the message suggests `output_shift=0.5`. The message suggests another shift only where a shift helps: where points that converge alone meet at the output, and where a principal value meets a grid end at the output, since it needs both sides of its point (kernels 10 and 11 with $\theta = 0$).
- **Unmappable points:** a declared point that the map cannot send to $t$, and, outside v1, a real point that it sends off the axis within $R$ (Section 9.1).

`execute` raises `ValueError` if the length of the data does not match the grid, and `TypeError` for input that is not a numeric array.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against dense, per output; the FMM also on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources, and its growth from $N = 10^4$ to $10^6$ (criterion 5, slow);
- execute: shapes, dtypes, complex data.

**Accuracy matrix.** Every built-in runs on every grid it supports, for $k \in \{2, 6, 10\}$ and $\theta \in \{0, \tfrac12\}$, against its reference. The default run covers each kernel on its natural grid. The full matrix is marked slow. Uniform accuracy (criterion 3) is tested as the largest error over the outputs within a fixed distance of each meeting point, at two step sizes. The coarse step lies past the data resolution and above rounding, where the orders have settled: for kernel 7 at $k = 6$ it is $1/8$ (criterion 2), and for kernels 10 and 11 at $k = 10$ it is $1/7$, since their errors at the fine step are about $5 \times 10^{-15}$ and their end orders scatter from $9.67$ to $10.08$ over nearby steps. At $k = 10$ on Log grids, where rounding comes first, the largest errors near and far are held to tolerances at one step size instead. Complex points are tested from $10^{-4}$ to $10$ steps from the axis. With the output on a node, the Lorentzian's error is proportional to $\lambda = a/h$ for $\lambda < 1$, so at a fixed $a$ below $h$ its order is $k - 1$ (check L).

**openAbel cross-check.** When openAbel is installed, an optional test dependency, the Abel kernels are compared with its transforms, including mode $-2$.
```
with:
```markdown
- backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against dense, per output; the FMM also on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources, and its growth from $N = 10^4$ to $10^6$ (criterion 5, slow);
- execute: shapes, dtypes, complex data.

**Accuracy matrix.** Every built-in runs on every grid it supports, for $k \in \{2, 6, 10\}$ and $\theta \in \{0, \tfrac12\}$, against its reference. The default run covers each kernel on its natural grid. The full matrix is marked slow. Uniform accuracy (criterion 3) is tested as the largest error over the outputs within a fixed distance of each meeting point, at two step sizes. The coarse step lies past the data resolution and above rounding, where the orders have settled: for kernel 7 at $k = 6$ it is $1/8$ (criterion 2), and for kernels 10 and 11 at $k = 10$ it is $1/7$, since their errors at the fine step are about $5 \times 10^{-15}$ and their end orders scatter from $9.67$ to $10.08$ over nearby steps. At $k = 10$ on Log and Atomic grids, where rounding comes first, the largest errors near and far are held to tolerances at one step size instead. Complex points are tested from $10^{-4}$ to $10$ steps from the axis on a Uniform line and, in the slow job, on a Sinh line, and at $a = 10^{-3}$ with $f = 1$ on Log and Atomic grids. With the output on a node, the Lorentzian's error is proportional to $\lambda = a/h$ for $\lambda < 1$, so at a fixed $a$ below $h$ its order is $k - 1$ (check L).

**openAbel cross-check.** When openAbel is installed, an optional test dependency, the Abel kernels are compared with its transforms, including mode $-2$.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
## 17. Milestones

Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with the built-ins 16 to 20, kernels 12 to 16 on Atomic grids and `Fitted`. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.

| | milestone | contents | done when |
|---|---|---|---|
```
with:
```markdown
## 17. Milestones

Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and `Fitted`. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.

| | milestone | contents | done when |
|---|---|---|---|
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Item 1** passes for the order: every kernel reaches its predicted order for $k$ up to 10 at $y = 0.3$ and $1.7$, with the declarations of Section 6.5 (check K). Its uniform accuracy near grid ends passes for kernels 4, 7, 9, 10 and 11 (M4a, below) and was not run for kernels 17 to 20.
- **Item 2** passes for kernels 2 and 3, with no bound on the distance from the axis. The weights agree with Wu's coefficients, and the node on a complex site goes into $C$ (Section 10, step 7; check L). M4b ran it end to end on Uniform grids (below).
- **Item 3** passes with ordered sites (Section 9.1) for kernels 8, 11 and 16 and for data points. Criterion 3 is stated as an order (Section 3; check M).
- **Item 4** passes for kernels 12 to 16, with per-site weights for $y < r_0$ and universal weights beyond. Kernels 17 and 20 were not run, so they do not support Atomic grids in v1 (check N).
- **Item 5** sets the reach (Section 9.1) and the tables: tables in $n$ below 32, and 35 rows in $1/n$ beyond (Section 9.3; check O).
- **Item 6** passes, but v1 needs no table: per-site moments serve complex points on mapped grids, with nothing to build or ship (Sections 9.2 and 9.3; check P). Check P took closed forms at 10 to 170 ms per site. The Euler-Maclaurin route takes 30 to 150 ms per site on Uniform grids, and M4c measures it on mapped grids.
- **Item 7** passes with criterion 4 as M3 amended it (Section 3). Every output is within $0.56$ of its bound at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included: the Gaussian on Uniform and Sinh grids and on random points, `cormack(3)` on a Log grid, and $1/(t - s)$ on a Uniform grid and on random points (check T). Smaller boxes are not needed as a fallback, since admissibility splits a pair until each target is resolved or below the float64 noise (Section 11). The `Sampled` far field is M5's.
- **Item 8** passes: the limit row returns $H(0) = 2 h(0)$ exactly, and M5 builds limit rows (Section 8; check Q).
- **Item 9** sets the stencil widths (Sections 4.3 and 9.4; check R).
```
with:
```markdown
- **Item 1** passes for the order: every kernel reaches its predicted order for $k$ up to 10 at $y = 0.3$ and $1.7$, with the declarations of Section 6.5 (check K). Its uniform accuracy near grid ends passes for kernels 4, 7, 9, 10 and 11 (M4a, below) and was not run for kernels 17 to 20.
- **Item 2** passes for kernels 2 and 3, with no bound on the distance from the axis. The weights agree with Wu's coefficients, and the node on a complex site goes into $C$ (Section 10, step 7; check L). M4b ran it end to end on Uniform grids (below).
- **Item 3** passes with ordered sites (Section 9.1) for kernels 8, 11 and 16 and for data points. Criterion 3 is stated as an order (Section 3; check M).
- **Item 4** passes for kernels 12 to 16, with per-site weights for $y < r_0$ and universal weights beyond. Kernels 17 and 20 were not run, so they do not support Atomic grids in v1 (check N). M4c ran kernels 12 to 15 on Atomic grids end to end (below).
- **Item 5** sets the reach (Section 9.1) and the tables: tables in $n$ below 32, and 35 rows in $1/n$ beyond (Section 9.3; check O).
- **Item 6** passes, but v1 needs no table: per-site moments serve complex points on mapped grids, with nothing to build or ship (Sections 9.2 and 9.3; check P). Check P took closed forms at 10 to 170 ms per site. The Euler-Maclaurin route takes 30 to 150 ms per site on Uniform grids, and 64 to 75 ms per output on average on mapped grids, up to 134 ms (M4c).
- **Item 7** passes with criterion 4 as M3 amended it (Section 3). Every output is within $0.56$ of its bound at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included: the Gaussian on Uniform and Sinh grids and on random points, `cormack(3)` on a Log grid, and $1/(t - s)$ on a Uniform grid and on random points (check T). Smaller boxes are not needed as a fallback, since admissibility splits a pair until each target is resolved or below the float64 noise (Section 11). The `Sampled` far field is M5's.
- **Item 8** passes: the limit row returns $H(0) = 2 h(0)$ exactly, and M5 builds limit rows (Section 8; check Q).
- **Item 9** sets the stencil widths (Sections 4.3 and 9.4; check R).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- A pair left in $u$ at a grid end costs about $\lambda^{-(k + 1)}$ of the result, so every site holds every pair on Uniform grids (Section 9.1).
- The guards make the rule exact for polynomials of degree 4 at $k = 6$ to rounding, in cases where M4a raised: kernel 10 with a data point and $\theta = \tfrac12$, and kinks and points within stencils. A range end other than a guard that leaves an outside point in $u$ keeps order $k + 1$: $1.1 \times 10^{-9}$ and $1.3 \times 10^{-7}$ at $h = 0.05$ (Section 9.1).

**Not run.** The milestone named with each case checks it before it builds the case. A case that fails leaves v1 for the kernels and grids it concerns, as in the last column of the table.
- Uniform accuracy near grid ends for kernels 17 to 20 (item 1), since check K ran the outputs $y = 0.3$ and $1.7$ only (M4).
- Kernels 17 and 20 on Uniform and Sinh grids, where check K did not run them (M4).
- Sinh and Atomic grids with `t0 = h/2` (Section 7; M4).
- `cormack(n)` with $n \ge 3$ on Atomic grids, and for $n \ge 2$ its pole at the grid start of Uniform and Sinh grids (M4).
- A complex site within reach of the mirror of a grid end under parity (M4).
- Complex points on Sinh and Atomic grids end to end, where check P checked only the maps (M4c).

## 19. After v1: quadrature on panels
```
with:
```markdown
- A pair left in $u$ at a grid end costs about $\lambda^{-(k + 1)}$ of the result, so every site holds every pair on Uniform grids (Section 9.1).
- The guards make the rule exact for polynomials of degree 4 at $k = 6$ to rounding, in cases where M4a raised: kernel 10 with a data point and $\theta = \tfrac12$, and kinks and points within stencils. A range end other than a guard that leaves an outside point in $u$ keeps order $k + 1$: $1.1 \times 10^{-9}$ and $1.3 \times 10^{-7}$ at $h = 0.05$ (Section 9.1).

**Run in M4c.** Complex points on mapped grids pass end to end (item 6), and so do kernels 12 to 15 on Atomic grids (item 4).

- Kernels 2 and 3 pass criteria 2 and 3 on a Sinh line with $r_0 = 1$ from about $-22$ to $22$, with the tests of M4b. The observed orders are $1.98$ to $2.13$, $5.74$ to $5.93$ and $9.88$ to $10.51$, and the Lorentzian's with the outputs on nodes $1.00$, $4.85$ and $8.99$. From $10^{-4}$ to $10$ steps from the axis the relative errors at $h = 1/16$ are at most $2.8 \times 10^{-3}$, $3.4 \times 10^{-7}$ and $9.8 \times 10^{-10}$ for $k = 2$, $6$ and $10$, since the step in $r$ grows to $\sqrt2\, h$ at $\lvert y \rvert = 1$.
- On a Log grid that ends at $r = 0.8$ and spans 8 in $t$, and on an Atomic grid with $r_0 = 0.01$ up to about $0.8$, kernels 2 and 3 with $a = \varepsilon = 10^{-3}$ and the data $f = 1$ pass criterion 3 near both ends and away from them for $k = 2$ and $6$, between $h = 1/8$ and $1/16$. The observed orders are $1.96$ to $3.04$ and $5.81$ to $7.50$, and the Lorentzian's near the end with the outputs on nodes $1.31$ and $5.25$. On the Log grid the pairs lie from $0.02$ to $21$ steps from the axis. At $k = 10$ the errors are at most $4.4 \times 10^{-13}$: rounding $t$ at the grid end costs $4.5 \times 10^{-13}$ of the result there.
- A pair $\rho$ steps from a range end that leaves it in $u$ costs $C_k \rho^{-(k + 1)}$ of the result there: for the Lorentzian on $[0, 1]$ with $h = 1/200$, $C_k$ is $0.05$ to $0.09$ at $k = 2$, $3.7$ to $7.4$ at $k = 6$ and $4.7 \times 10^3$ to $1.5 \times 10^4$ at $k = 10$. It stays below $10^{\max(0, k - 5)}$ for $k$ from 6 to 19, and reaches $1.3$ at $k = 5$. This sets the end reach (Section 9.1). A pair 9 steps off the axis next to the ends of Log, Sinh and user-mapped grids then has errors up to $9.8 \times 10^{-9}$, against $1.2 \times 10^{-6}$ when the ends leave it in $u$.
- Range ends that held Abel's $-y$ on a Log grid, where the map sends it off the axis, changed the end errors at $k = 2$ and $h = 1/32$ by under 1 %, and planning at $n = 10001$ took $42.7$ s instead of $12.6$ s. It stays in $u$ (Section 4.2).
- Kernels 12 to 15 pass criteria 2 and 3 on the Atomic grid for $k = 2$ and $6$, with the zeros of the data at $r = 0$ declared (Section 6.5). The observed orders near the start are $2.37$ to $3.52$ and $6.65$ to $7.43$, near the end $1.93$ to $2.48$ and $5.96$ to $7.93$, and away from both $2.27$ to $2.63$ and $6.06$ to $6.99$. At $k = 10$ and $h = 1/32$ the errors are at most $1.2 \times 10^{-11}$ near the ends and $1.9 \times 10^{-13}$ away from them, and they are held to tolerances.
- On these Log, Atomic and Sinh grids at $k = 6$ and $h = 1/32$, kernels 2 and 3 with $a = 10^{-3}$ plan 169, 163 and 265 problems with pairs: one per output within $R$, and the rest at range ends. A problem takes 64 to 75 ms on one thread on average, and at most 134 ms. Its file holds 4.8 to 5.5 kB and loads in about 0.06 ms. The prefetch takes 1.6 to 2.5 s with 16 processes, and a plan 0.6 to 1.1 s, from memory or from the files alike. So these moments go into the cache files like all others (Section 9.5).

**Not run.** The milestone named with each case checks it before it builds the case. A case that fails leaves v1 for the kernels and grids it concerns, as in the last column of the table.
- Uniform accuracy near grid ends for kernels 17 to 20 (item 1), since check K ran the outputs $y = 0.3$ and $1.7$ only (M4d).
- Kernels 17 and 20 on Uniform and Sinh grids, where check K did not run them (M4d).
- Sinh and Atomic grids with `t0 = h/2` (Section 7; M4d).
- `cormack(n)` with $n \ge 4$ on Atomic grids, and for $n \ge 2$ its pole at the grid start of Uniform and Sinh grids (M4d).
- A complex site within reach of the mirror of a grid end under parity (M4d).

## 19. After v1: quadrature on panels
```

- [ ] **Step 2: Run every test**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `1172 passed, 1 xfailed`, in about 24 min. It runs the slow tests too, among them the FMMs at $n = 10^6$.

- [ ] **Step 3: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): describe complex points on mapped grids and kernels 12 to 15 on Atomic grids" \
  -m "Pairs within reach take sites, range ends hold the far ones within end reach, and items 4 and 6 pass end to end. M4d takes the built-ins 16 to 20, kernel 16 on Atomic grids, Fitted and cormack(n) for n >= 4."
git log --oneline -1
git status --short
```
Expected: the commit hooks pass or skip, and the new commit; `git status --short` prints nothing. This ends M4c.
