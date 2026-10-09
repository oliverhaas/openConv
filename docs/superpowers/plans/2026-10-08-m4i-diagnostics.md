# M4i: Diagnostics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Warn where a grid does not suit a kernel, report a plan with `conv.summary()`, and estimate the error of a transform with `conv.estimate_error(f)` (spec Section 13), and close the minor items that M4d to M4h left. This is the ninth part of milestone M4 (Section 17). M4j, the last, follows with one example per kernel and the slow matrix job.

**Architecture:** Task 1 adds `openconv.diagnostics` and makes each built-in a `Builtin`, a `Kernel` that carries its name, the grids its accuracy tests cover, the further grids its parity tests cover, and the largest steps that resolve its length scales. `Conv` warns before it plans where a built-in comes on another grid, and where the steps do not resolve a length scale, naming the line that plans; from Task 1 on a `UserWarning` that a test does not expect fails it. Task 2 warns where the steps do not resolve a `Fitted` kernel: where its fit, interpolated from samples a largest step apart, misses $s$ halfway between them by more than $10^{-3}$, or where its tail needs smaller steps. Task 3 adds `conv.summary()`, a text report of the kernel, the grid and the options, the backend with the memory of $T$ and $C$, the sites in each weight class with where the moments of their problems came from, and the plan timings; the moment cache keeps the origin of each problem. Task 4 adds `conv.estimate_error(f)`, which plans once, under a lock, on every second and every fourth node, and estimates the error and the observed order of every fourth output from the three transforms. Task 5 closes the minor items: the zeros at both ends in the hint on the full line, the moduli of the thin disc in the floats, and pins and comments for the FMM and the shipped moments. Task 6 measures the bounds of the warnings, the Fitted measure, the estimates against true errors and the FMM memory of narrow Gaussians, and puts them into the spec.

**Tech Stack:** Python 3.14, NumPy, SciPy, mpmath, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 5.1, 6.2, 6.3, 6.5, 10, 11, 12, 13, 14 and 17.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of master `56c3e03` with Python 3.14.8. The repository's pre-commit hooks passed over every file the tasks change and left them as they were. The Expected lines come from that run. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed after every task. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`), and in a systemd scope with `MemoryMax=12G`, so that a run that grows past 12 GB is killed and leaves the rest of the machine alone. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty cache folder of its own (`tests/conftest.py`), while the shipped moments still come from the package, so the timings include only the moments that the package does not ship.

**Terms.**
- A built-in: a kernel of the catalogue of spec Section 6.5, made by a function of `openconv.kernels` such as `gaussian(sigma)`. From Task 1 on it is a `Builtin`, a `Kernel` with its name, its grids and its scales.
- The supported grids of a built-in: the kinds of grid its accuracy tests cover, each from any start or only from $r = 0$ and half a step from it (`ORIGIN`), as `Supported` tuples in `openconv.kernels.builtin`; and under parity the further grids its parity tests cover (`parity_grids`).
- A length scale: a width of the kernel that the corrections do not handle, such as $\sigma$ of the Gaussian; a `Scale(axis, width, rule)`, whose width is the largest step that resolves it, in $r$ or, on Log and Atomic grids, in $t$.
- The largest step: the largest distance in $r$ between neighbouring nodes, which every grid of the package takes at one of its ends (`diagnostics.largest_step`).
- The Fitted measure: how far the fit of a `Fitted` kernel, interpolated with degree 5 from samples a largest step apart, misses $s$ halfway between them, relative to the largest value of $s$ (`diagnostics.interpolation`).
- A weight class: one of the five classes of spec Section 9.3, universal, table in $n$, per site, per site by Euler-Maclaurin, and folded, which `diagnostics.weight_class` gives for a group of sites.
- The origin of moments: where the process found the moments of a problem when it first needed them: shipped with the package, cached in the cache files, or computed.
- The coarse plans: the plans of `estimate_error` on the leading $m$ nodes with $m - 1$ divisible by 4, on every second and on every fourth of them, with the output shifts $\theta/2$ and $\theta/4$.
- Warnings as errors: `filterwarnings = ["error::UserWarning"]` in `pyproject.toml`, which turns every `UserWarning` that a test does not expect into an error.

## Global Constraints

- Warnings (Section 13): "**Warnings.** Built-in kernels with a length scale that the corrections do not handle warn when the grid does not resolve it: the Gaussian, the exponentials and the screened multipole. The Lorentzian and the soft Coulomb kernel do not warn: math item 2 sets no bound on the distance of their points from the axis (check L). The accuracy tests set the thresholds." Task 1 warns for kernels 1, 4, 5, 18 and 19 past the bounds that Task 6 measures (Spec changes for review, item 4).
- Grids (Section 6.5): "- **Grids.** Each built-in lists the grids it supports, and the accuracy tests cover exactly those." Task 1 lists them in each built-in and warns on other grids (item 5).
- Fitted kernels (Section 6.3): "Features narrower than a step that the panels resolve pass, and a warning where the grid does not resolve $s$ comes with the other warnings of M4." Task 2 adds that warning (item 6).
- Summary (Section 13): "**`conv.summary()`** returns a text report of:" with "- the backend and its parameters: $p$, levels, shared or per-pair operators;", "- the memory of $T$ and $C$;", "- the sites in each weight class, and where each weight set came from (shipped, cached or computed);" and "- plan timings;". Task 3 builds these, and the listing of the meeting points goes to M5 (items 2 and 9).
- Error estimate (Section 13): "**`conv.estimate_error(f)`** reruns the transform on every second and every fourth node and returns an error estimate and the observed order for each output the three grids share (every fourth output)." with "It needs $n - 1$ divisible by 4. Otherwise it uses the largest leading part that is, and says so." and "The coarse plans are built on the first call and kept." Task 4 builds it (item 7).
- Threads (Section 12): "- **Threads.** A plan holds no state that `execute` changes, so one plan can run in several threads." Task 4 builds the coarse plans once, under a lock, and they hold no such state either (item 7).
- Errors (Section 13): "**Errors.** `Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change." and "At the far end with $\theta = 0$ it needs the other shift or the zeros of the data at both ends, such as `data=oc.Form(oc.power(1, at=R), oc.power(1, at=-R))` (Section 7)." Task 5 names those zeros on the full line of parity too, where M4h named only the other shift.
- Units (Section 5.1): "| `diagnostics` | `summary`, `estimate_error` | `plan` |". Task 1 creates `openconv.diagnostics`, which `plan` calls, so the dependency runs the other way (item 12).
- Memory (Section 11): "Where it is narrower than about two leaves, the limit on the shift and the leaves, which take no rates of their own, keep many of its pairs near: the FMM then keeps up to $15$ kB per point." Task 6 measures it again on the grids of a plan and on random points (item 8).
- Scope: of the M4 row, M4i builds `summary`, `estimate_error` and the remaining errors and warnings. One example per kernel and the slow matrix job follow in M4j. Rule 3 of Section 6.2, "grid ends and data points that leave far points of the kernel in $u$ and take `value`", goes to M5 (items 1 and 3).
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check` and `ty check src tests`. pytest runs with `-m 'not slow' --strict-markers`, and the slow workflow with `-m ""`. From Task 1 on, pytest turns every `UserWarning` that a test does not expect into an error. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only. Every count and size has an upper limit with a clear `ValueError`; M4i adds no count that a user sets.
- Git: the branch `m4i-diagnostics` from an up-to-date master, with one commit per task and no attribution lines in commit messages. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **Several data sets at once.** `execute` takes data of shape $(n, m)$, a data set per column, and so does `estimate_error`. Its floor $\varepsilon \max \lvert g_1 \rvert$ must be taken per column, or a large column hides the errors of a small one. A reasonable person expects each column to get the estimate it gets alone. Pinned in Task 4, Step 1, by `test_estimate_error_takes_data_sets_in_columns`, with a column $10^{-8}$ times the other, and in Step 7, where a floor over all columns fails it.
2. **Complex data.** `execute` takes complex data, and `estimate_error` must take its real and imaginary parts alike. A reasonable person expects the estimate of $i f$ to be that of $f$. Pinned in Task 4, Step 1, by `test_estimate_error_takes_complex_data`, and in Step 8, where `estimate_error` drops the imaginary part and fails it.
3. **Where a warning points.** A warning that names a line in `openconv/plan.py` tells the user nothing about their own code, and a filter on their module does not catch it. A reasonable person expects every warning to name the line that called `Conv` or `estimate_error`. Pinned in Task 1, Step 3, by `test_the_warnings_name_the_line_that_plans`, and in Task 4, Step 1, by `test_the_warnings_of_estimate_error_name_the_line_that_calls_it`. In Task 1, Step 10 and Task 4, Step 9, `stacklevel=1` fails them.
4. **`estimate_error` under parity.** The coarse plans must take the same parity, or they estimate a different transform: on the fold, the mirror image of the data is part of the kernel. A reasonable person expects the estimate under parity to follow the true error as it does without. Pinned in Task 4, Step 1, by `test_estimate_error_follows_the_true_error_under_parity`, with kernel 5 and the even data $\cos r$, and in Step 10, where the coarse plans drop the parity and fail it.
5. **Threads.** A plan can run in several threads (Section 12), and first calls of `estimate_error` in several threads at once could each build the coarse plans. A reasonable person expects them to be built once and shared. Pinned in Task 4, Step 1, by `test_threads_share_the_plans_of_estimate_error`, with four threads, and in Step 11, where the plans are built without the lock and fail it.

## Spec changes for review

Task 6 puts these changes into the spec, as blocks you can read there. Most follow from a measurement in this plan's scratch run. The first eleven need your decision.

1. **M4i and M4j** (Section 17). The spec gives M4i `summary`, `estimate_error`, the remaining errors and warnings, one example per kernel and the slow matrix job. This plan builds the first three, with the minor items that M4d to M4h left, in six tasks. M4j, a plan of its own, gets the twenty examples with their pages in the docs, the test that runs them with the Agg backend, matplotlib in CI, and the job that runs the slow tests on each platform. **I recommend** accepting this. The alternative is one plan of about eleven tasks.
2. **The listing of the meeting points in `summary` goes to M5** (Sections 13 and 17). The spec lists the meeting points with their lowest exponents and possible terms in `summary`, with a warning for each where no family is declared. That listing needs the meeting-point prediction, which Section 17 puts in M5. **I recommend** moving the listing to M5, with the prediction. The alternative builds a part of the prediction here.
3. **Rule 3 goes to M5** (Sections 6.2 and 17). Grid ends and data points that leave far points of the kernel in $u$ and take `value` serve terms that add up to the kernel only near its points. No built-in needs them: the terms of every built-in add up to `value` at every distance. They change the local problems of grid ends and data points (Section 9.1), and until they come, terms that hold only near their points raise at a grid end, naming $(y, r)$. **I recommend** moving them to M5. The alternative is a task of its own here, for a case that no built-in meets.
4. **The bounds of the warnings** (Section 13). Each built-in with a length scale warns past a bound on the largest step. The errors near the grid ends at $k = 6$ at each bound and at 1.5 times it, from Task 6, Step 1:

   | Kernel | Warns past | Error at the bound | Error at 1.5 times the bound |
   |---|---|---|---|
   | Gaussian | $h = \sigma/2$ | $4.5 \times 10^{-4}$ | $4.5$ to $4.7 \times 10^{-3}$ |
   | Kernel 4 | $\kappa h = 1/2$ | $8.3 \times 10^{-4}$ to $1.4 \times 10^{-3}$ | $1.2$ to $2.5 \times 10^{-2}$ |
   | Kernel 5 | $h = \tau/2$ | $1.9$ to $2.3 \times 10^{-4}$ | $6.2$ to $6.5 \times 10^{-3}$ |
   | Kernels 18 and 19 | $l h = 0.3$, on Log and Atomic grids | up to $1.7 \times 10^{-4}$ at $l h = 0.31$ | up to $9.0 \times 10^{-3}$ at $0.62$ |
   | Kernel 19 with $l = 0$ | $\kappa \Delta r = 1/2$, with $\Delta r$ the largest step | $5.3$ to $6.5 \times 10^{-5}$ at $0.48$ | $1.3$ to $1.5 \times 10^{-3}$ at $0.96$ |

   A step a millionth past a bound passes (`SLACK`), so that a grid built at the bound does not warn from rounding. **I recommend** accepting these bounds. The alternative raises past each bound; but the errors grow smoothly past it, and they lie mostly at the grid ends.
5. **A built-in on a grid its tests do not cover warns** (Sections 6.5 and 13). Each built-in lists the grids of its accuracy tests: kernels 1 and 4 to 11 Uniform grids; kernels 2 and 3 Uniform and Sinh grids from any start, Log grids, and Atomic grids from $r = 0$ and half a step; kernels 12 to 15 Log grids, and Atomic and Uniform grids from $r = 0$ and half a step; kernels 16, 18 and 19 Log grids, and Atomic grids from $r = 0$ and half a step; kernel 17 Log grids, Uniform grids from $r = 0$, and Sinh grids from $r = 0$ and half a step; kernel 20 Log grids. Under parity kernels 5 and 10 add the grids of their parity tests. No built-in lists Mapped grids. On another grid it plans and warns, and the warning comes before the plan, so it also comes before an error of the plan. **I recommend** accepting this. The alternative raises, which stops plans that are accurate but untested, such as the Gaussian on the Sinh grid that `tests/test_fitted.py` runs.
6. **`Fitted` kernels warn where the steps do not resolve $s$** (Sections 6.3 and 13). The plan interpolates the fit with degree 5 from samples a largest step apart, in $r$, or in $\log r$ for homogeneous kernels, and warns where it misses $s$ halfway between them by more than $10^{-3}$ of the largest value of $s$; a `tail` warns past $\kappa h = 1/2$, as kernel 4. For a Gaussian $s$ the measure is $8.8 \times 10^{-4}$ at $h = \sigma/2$, with errors near the grid ends up to $4.8 \times 10^{-4}$, and $1.5 \times 10^{-3}$ at $0.55\,\sigma$, with errors up to $8.8 \times 10^{-4}$ (Task 6, Step 2). It misses a Gaussian bump of width $3h$ at $x = 1$: the measure is $8.9 \times 10^{-5}$, yet the errors reach $1.0 \times 10^{-2}$ near $y = 0$. **I recommend** accepting this, with the bump named in the spec. The alternative measures the transform of a test function, which costs a plan per check and still depends on the data.
7. **`estimate_error` as built** (Sections 12 and 13). The observed order is $\log_2(d_2/d_1)$ and the estimate $d_1/(2^q - 1)$, with $q$ the order clipped to $[1, k + 2]$, and at least a floor per data set. It raises below $4k + 5$ nodes, and under parity on grids that start half a step from $r = 0$; it warns where every fourth node does not resolve the kernel, and builds its plans under a lock. With $\theta = 0$ at $k = 6$ the medians of estimate over error are $1.0$ to $1.8$, and the largest estimate is $0.9$ to $5.4$ times the largest error, except kernel 18 with $l = 2$, at $0.26$. With $\theta = \tfrac12$ the medians run from $0.18$ (kernel 8) to $12$ (kernel 10), since the outputs lie at other places between the nodes of the three grids (Task 6, Step 3). **I recommend** accepting this, with the measurements in the spec. The alternative takes every third and every ninth node. In the scratch run it brought kernels 7 to 10 to medians of $0.8$ to $1.3$, but read kernel 5 up to 250 times too high and kernel 18 with $l = 2$ below half the error at 8 of 28 outputs, and it needs $9k + 10$ nodes.
8. **The FMM memory of narrow Gaussians** (Sections 10 and 11). The spec says the FMM keeps up to $15$ kB per point where a Gaussian is narrower than about two leaves. Measured at $N = 10^4$ (Task 6, Step 4), it keeps up to $10.4$ kB per point on the grids of a plan, a Sinh grid or a layout with an operator per pair, at $\varepsilon = u$ and at the default `eps`; on random points, which have no layout, up to $27.8$ kB at $u$ and $17.2$ kB at the default `eps`, 93 to 97% of it in the near field. **I recommend** writing these into Sections 10 and 11. The alternative changes the FMM so that random points stay under 15 kB, a change that no task here needs.
9. **Where the moments came from** (Section 13). `summary` gives, for the problems of each weight class, where the process found their moments when it first needed them: shipped, cached or computed. **I recommend** accepting this. The alternative adds "in memory" as a fourth origin, which after the first plan says nothing about the package or the files.
10. **Grids under 65 nodes** (Section 6.5). The sites of kernel 17 at its far end hold its point $-y$ within 64 steps on small grids, so their problems change with $n$ and do not ship. In the scratch run kernel 17 on Sinh grids with $\theta = \tfrac12$ lacked problems at $n = 9$, 17, 25, 63 and 64, and none from 65 on. **I recommend** naming the bound in the spec and in `openconv/weights/shipped.py`, with a test at 65 nodes. The alternative ships the problems of each small grid as well.
11. **Testing** (Section 14). The tests turn every `UserWarning` they do not expect into an error, and say so with `pytest.warns` or a mark where a warning is due. A test of the default run checks that every shipped moment is finite, and a damaged archive warns once. **I recommend** accepting this. The alternative lets warnings pass, where a new warning shows only in pytest's summary.
12. **Descriptive changes** carry the items above into the spec. Section 5.1 gives `diagnostics` its role and its dependencies. Section 6.2 moves rule 3 to M5, and Section 6.3 points to the warnings of Section 13. Section 6.5 adds the grid lists and the bound of 65 nodes, and corrects the count of kernel 4 to $4(k - 6)$ problems that do not ship at orders $k \ge 7$: this plan's scratch run counted $2(k - 6)$ per $\theta$ on Uniform grids of 97 and 161 nodes, where the spec says 4 at every order from $k = 7$ on, which holds at $k = 7$ only; the final review of M4h found the error. Sections 10 and 11 record the memory of item 8, Section 12 the lock, Section 13 the warnings, `summary` and `estimate_error`, Section 14 the tests, and Section 17 the split of item 1 and the two items that go to M5.

---

### Task 1: Warnings where a grid does not suit a built-in

**Files:**
- Create: `src/openconv/diagnostics.py` (`SLACK`, `support`, `names`, `origin`, `resolution`, `largest_step`)
- Modify: `src/openconv/kernels/builtin.py` (`ORIGIN`, `Supported`, the grid lists, `Scale`, `Builtin`; every built-in returns a `Builtin`)
- Modify: `src/openconv/plan.py` (the options of a plan, the warnings; new `Conv._plan`)
- Modify: `pyproject.toml` (warnings as errors)
- Test: `tests/test_diagnostics.py` (new); `tests/test_builtins_radial.py`, `tests/test_fitted.py`, `tests/test_parity.py` (marks where a warning is due)
- Add to git: `docs/superpowers/plans/2026-10-08-m4i-diagnostics.md`

**Interfaces:**
- Consumes, from M2a to M4h:
  - `openconv.Conv(kernel, grid, *, order=6, output_shift=0.0, eps=EPS, parity=None, backend="auto", data=None, result=None)`, which checks its inputs and plans in `__init__`: `mirrors.resolve(kernel, grid, parity, data)` from `openconv.parity` gives the line it plans on, with `grid`, `first`, `start`, `mirror`, `sign` and `negative`, and then come `_fit`, `Sites(...)`, `sites.rule()` and `choose(backend, rule.points, eps)`;
  - in `openconv.kernels.terms`, `Kernel(*terms, value=None, support="all", difference=False, homogeneous=None)`, a frozen dataclass with an `__init__` of its own, and `Term`, `power` and `log`; the built-ins of `openconv.kernels.builtin`, which return a `Kernel`;
  - in `openconv.grids`, `Grid` with `r`, `n`, `h`, `t0` and `map.phi`, and `Uniform`, `Sinh`, `Log` and `Atomic`; `openconv.parity.start(grid) -> Fraction`, where $r = 0$ lies in steps from the first node, 0 or $-1/2$, and 0 on a Log grid, which raises `ValueError` on a grid that starts elsewhere;
  - `openconv.trapezoid.Sites(kernel, grid, order=...).needed()` and `openconv.weights.prefetch(problems)`, which the module fixture of the new tests calls.
- Produces:
  - in `openconv.kernels.builtin`, `ORIGIN = frozenset({Fraction(0), Fraction(-1, 2)})`; `type Supported = tuple[tuple[type[Grid], frozenset[Fraction] | None], ...]`, with `None` for any start; the lists `UNIFORM`, `NEAR_AXIS`, `ABEL`, `RADIAL`, `KRAMERS_KRONIG`, `LOG`, `FOLD` and `FOLD_AND_LINE`; `Scale(axis, width, rule)`, a `NamedTuple` with `axis` `"r"` or `"t"`; and `Builtin(name, grids, *terms, parity_grids=(), scales=(), value=None, support="all", difference=False, homogeneous=None)`, a `Kernel` with `name`, `grids`, `parity_grids` and `scales`. Every built-in returns a `Builtin`.
  - `openconv.diagnostics`, with `SLACK = 1e-6`, `support(kernel, grid, parity) -> list[str]`, `resolution(kernel, grid) -> list[str]`, `largest_step(grid) -> tuple[float, float]`, the largest step in $r$ and the $r$ where it starts, `names(grids) -> str` and `origin(grid) -> Fraction | None`.
  - in `openconv.plan.Conv`, `_plan(grid, theta, options) -> list[str]`, which builds $T$ and $C$ for the options `kernel`, `order`, `eps`, `parity`, `backend`, `data` and `result` and returns the warnings where the steps do not resolve the kernel. `__init__` warns the support warnings, then calls `_plan` and warns what it returns, all with `stacklevel=2`.
  - `filterwarnings = ["error::UserWarning"]` in `pyproject.toml`.

**Decisions.**
- A `Builtin` is a `Kernel`, so everything that takes a `Kernel` takes a built-in as before. A kernel declared with `Kernel` and `Term`, or a `Fitted` kernel, carries no grids and no scales and gets none of these warnings. The name is the call that made the kernel, with its parameters to 6 digits, such as `gaussian(0.5)`, so that a message names the kernel as the user wrote it. `Kernel` is a frozen dataclass with an `__init__` of its own, so `Builtin` takes `init=False` and sets its fields with `object.__setattr__`.
- The grids (Spec changes for review, item 5). Each built-in lists the grids of its accuracy tests in M4a to M4h, and kernels 5 and 10 the further grids of their parity tests. A grid matches a listed kind without starts from any start, and a kind with starts where `parity.start` finds $r = 0$ at its first node or half a step before it, with the tolerance that parity takes. The Sinh grids of kernels 2 and 3 can start anywhere, since a Sinh grid across the whole line has $r = 0$ at a middle node. The message names the listed grids, and the kind of the grid with its first node.
- The scales (item 4). A scale in $r$ bounds the largest step in $r$: $\sigma/2$ for the Gaussian, $1/(2\kappa)$ for kernels 4 and 19, $\tau/2$ for kernel 5. A scale in $t$ bounds $h$ on Log and Atomic grids: $0.3/l$ for kernels 18 and 19 with $l > 0$, since $(r/y)^l$ changes by $e^{l h}$ per step there; on other grids these kernels get the warning of their grids. Each bound holds up to `SLACK` $= 10^{-6}$ past it, so that a grid built at the bound does not warn from the rounding of its nodes.
- The largest step. The grids of the package step most at one of their ends: Uniform grids step alike everywhere, and Sinh, Log and Atomic grids step more the farther they reach. `largest_step` compares the first and the last step and gives the larger with the $r$ where it starts, which the message names. A Mapped grid can step most inside, where `largest_step` does not look; no built-in lists Mapped grids, so a plan on one warns already that its accuracy is not known.
- When it warns. The support warning comes before the plan, so that it also comes before an error of the plan, such as kernel 20 on a Uniform grid from $r = 0$, where the plan raises at $y = r = 0$. The warnings of the steps come after a plan that succeeds: `_plan` returns them, so that a plan that raises says what to change in its error alone. `_plan` takes the options of the plan in a dict, so that Task 4 can plan coarser grids with the same options.
- Where a warning points (Review Focus 3). `warnings.warn(..., stacklevel=2)` in `Conv.__init__` names the line that calls `Conv`, so that a user sees their own line and can filter the warnings of their own module.
- Warnings as errors (item 11). From this task on, a `UserWarning` that a test does not expect fails it. Step 3 marks the tests whose plans warn from Step 6 on, where they check something else: the multipole of `tests/test_builtins_radial.py` at $l h = 0.31$, which measures the errors past the bound; in `tests/test_fitted.py` the Gaussian on a Sinh grid and the steep causal exponential; and in `tests/test_parity.py` the plans on Mapped grids, and six tests that run kernels on grids outside their accuracy tests to check the errors and points of parity.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-08-m4i-diagnostics.md` only; then the last commit `56c3e03 fix(weights): interpolate each reduced problem at its own gap, and read damaged moments as missing` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m4i-diagnostics`
Expected: `Switched to a new branch 'm4i-diagnostics'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-08-m4i-diagnostics.md
git commit -q -m "docs: add the M4i plan (diagnostics)"
git log --oneline -1
```
Expected: the commit hooks pass or skip, and the new commit `docs: add the M4i plan (diagnostics)`.

- [ ] **Step 3: Write the failing tests**

Create `tests/test_diagnostics.py`:
```python
"""Diagnostics (spec Section 13): the warnings where the grid does not suit a kernel."""

import warnings

import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

LOG = oc.grids.Log(r0=1e-3, h=1 / 16, n=129)  # from 1e-3 to 2.98
HALF = 1 / 32  # t0 of the Sinh grids of step 1/16 that start half a step from r = 0
NEAR = oc.grids.Uniform(h=0.125, n=17)  # steps far above the distance 0.01 of the points below from the axis
AXIS = [oc.kernels.lorentzian(0.01), oc.kernels.soft_coulomb(0.01)]
MULTIPOLE = {  # the grids of the multipole warnings, by their step h
    "log": lambda h: oc.grids.Log(r0=0.01, h=h, n=9),
    "atomic": lambda h: oc.grids.Atomic(r0=1.0, h=h, n=9),
}


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments that no table holds, computed in parallel: Conv computes what is missing one by one. Points near
    the axis have moments of their own, and so has each site of an Atomic grid."""
    plans = [
        *((kernel, NEAR) for kernel in AXIS),
        *((oc.kernels.multipole(10), MULTIPOLE["atomic"](h)) for h in (0.03, 0.0306)),
    ]
    prefetch([p for kernel, grid in plans for p in Sites(kernel, grid, order=6).needed()])


def quiet(kernel, grid, **options):
    """The plan, with every warning raised as an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return oc.Conv(kernel, grid, **options)


@pytest.mark.parametrize(
    ("kernel", "grid", "options", "match"),
    [
        (oc.kernels.gaussian(0.5), oc.grids.Log(r0=0.01, h=0.05, n=101), {}, "gaussian.* cover Uniform grids, not"),
        (oc.kernels.abel(), oc.grids.Sinh(r0=0.1, h=1 / 16, n=65), {}, "abel.* cover Log grids, .* not this Sinh"),
        (
            oc.kernels.kramers_kronig(),
            oc.grids.Uniform(h=0.1, n=17, start=0.05),
            {"output_shift": 0.5},
            "kramers_kronig.* Uniform grids from r = 0 and Sinh .* not this Uniform grid from r = 0.05",
        ),
        (oc.kernels.hilbert(), LOG, {"output_shift": 0.5}, "hilbert.* cover Uniform grids, not this Log grid"),
    ],
    ids=["gaussian-log", "abel-sinh", "kramers_kronig-half", "hilbert-log"],
)
def test_builtins_warn_on_grids_their_accuracy_tests_do_not_cover(kernel, grid, options, match):
    with pytest.warns(UserWarning, match=f"the accuracy tests of {match}"):
        oc.Conv(kernel, grid, **options)


@pytest.mark.parametrize(
    ("kernel", "grid", "options"),
    [
        (oc.kernels.abel(), oc.grids.Uniform(h=1 / 16, n=65), {}),
        (oc.kernels.abel(), oc.grids.Uniform(h=1 / 16, n=65, start=1 / 32), {}),
        (oc.kernels.lorentzian(0.1), oc.grids.Sinh(r0=0.1, h=1 / 16, n=17, t0=HALF), {}),
        (oc.kernels.hilbert(), LOG, {"output_shift": 0.5, "parity": "odd"}),
        (oc.kernels.hilbert(), oc.grids.Sinh(r0=0.1, h=1 / 16, n=17, t0=HALF), {"output_shift": 0.5, "parity": "odd"}),
    ],
    ids=["abel-uniform", "abel-uniform-half", "lorentzian-sinh-half", "hilbert-log-parity", "hilbert-sinh-half-parity"],
)
def test_builtins_plan_quietly_on_grids_their_accuracy_tests_cover(kernel, grid, options):
    quiet(kernel, grid, **options)


def test_parity_lists_the_grids_of_the_parity_tests_too():
    grid = oc.grids.Sinh(r0=0.1, h=1 / 16, n=65)  # the full line, which the parity tests of kernel 5 do not run
    match = "causal_exponential.* cover Uniform grids, and under parity Atomic grids from r = 0 or half a step and Log"
    with pytest.warns(UserWarning, match=match):
        oc.Conv(oc.kernels.causal_exponential(0.5), grid, parity="even")


def test_the_warnings_name_the_line_that_plans():
    """Both warnings of a plan point at the line that makes it, not at the planner."""
    with pytest.warns(UserWarning, match=r"gaussian\(0\.1\)") as record:
        oc.Conv(oc.kernels.gaussian(0.1), LOG)  # neither a Uniform grid nor steps of at most sigma / 2
    assert len(record) == 2
    assert {w.filename for w in record} == {__file__}


def test_the_support_warning_comes_before_a_plan_that_raises():
    with (
        pytest.warns(UserWarning, match="the accuracy tests of thin_disc"),
        pytest.raises(ValueError, match="the kernel is NaN at y = 0, r = 0"),
    ):
        oc.Conv(oc.kernels.thin_disc(), oc.grids.Uniform(h=0.1, n=31))


@pytest.mark.parametrize("kernel", AXIS)
def test_points_near_the_axis_need_no_step_below_their_distance(kernel):
    quiet(kernel, NEAR)


@pytest.mark.parametrize(
    ("kernel", "rule"),
    [
        (oc.kernels.gaussian(0.25), "sigma / 2"),
        (oc.kernels.exponential(4.0), r"1 / \(2 kappa\)"),
        (oc.kernels.causal_exponential(0.25), "tau / 2"),
    ],
    ids=["gaussian", "exponential", "causal_exponential"],
)
def test_length_scales_warn_past_their_threshold(kernel, rule):
    quiet(kernel, oc.grids.Uniform(h=0.125, n=41))
    with pytest.warns(UserWarning, match=f"needs steps in r of at most {rule} = 0.125, .* steps by 0.128"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.1275, n=41))


@pytest.mark.parametrize("name", MULTIPOLE)
def test_multipoles_warn_past_l_h_of_0_3(name):
    quiet(oc.kernels.multipole(10), MULTIPOLE[name](0.03))
    with pytest.warns(UserWarning, match=r"multipole\(10\) needs steps h of at most 0.3 / l = 0.03 .* h = 0.0306"):
        oc.Conv(oc.kernels.multipole(10), MULTIPOLE[name](0.0306))


def test_screened_multipoles_warn_where_kappa_steps_past_one_half():
    """On a Log grid the largest step in r is the last: kappa times it may reach 1/2."""
    grid = oc.grids.Log(r0=0.01, h=1 / 16, n=65)
    step = grid.r[-1] - grid.r[-2]
    quiet(oc.kernels.screened_multipole(0, 0.99 * 0.5 / step), grid, output_shift=0.5)
    with pytest.warns(UserWarning, match=rf"1 / \(2 kappa\) = .* at r = {grid.r[-2]:.6g}: refine the grid"):
        oc.Conv(oc.kernels.screened_multipole(0, 1.01 * 0.5 / step), grid, output_shift=0.5)
```

In `pyproject.toml`, replace:
```toml
markers = ["slow: long regression runs; select with -m slow or -m ''"]
```
with:
```toml
markers = ["slow: long regression runs; select with -m slow or -m ''"]
# A warning that a test does not expect fails it.
filterwarnings = ["error::UserWarning"]
```

From Step 6 on, the plans of some tests warn where those tests check something else. Mark them, so that the warnings do not fail them.

In `tests/test_builtins_radial.py`, replace:
```python
@pytest.mark.parametrize(("h", "bound"), [(1 / 32, 3e-4), (1 / 64, 5e-6)])
```
with:
```python
@pytest.mark.parametrize(
    ("h", "bound"),
    [
        pytest.param(1 / 32, 3e-4, marks=pytest.mark.filterwarnings("ignore:multipole")),  # past l h = 0.3 it warns
        (1 / 64, 5e-6),
    ],
)
```

In `tests/test_fitted.py`, replace:
```python
@pytest.mark.usefixtures("moments")
```
with:
```python
@pytest.mark.usefixtures("moments")
@pytest.mark.filterwarnings("ignore:the accuracy tests of gaussian")  # on the Sinh grid, which the match needs not
```

In `tests/test_fitted.py`, replace:
```python
    [
        (
            oc.kernels.causal_exponential(0.5),
```
with:
```python
    [
        pytest.param(
            oc.kernels.causal_exponential(0.5),
```

In `tests/test_fitted.py`, replace:
```python
        ),
        (oc.kernels.gaussian(0.5), Fitted(lambda x: np.exp(-2 * x**2), difference=True, tol=fitted.MACHINE), UNIFORM),
    ],
    ids=["steep", "machine_tol"],
```
with:
```python
            marks=pytest.mark.filterwarnings("ignore:causal_exponential"),  # the steps do not resolve the kernel
            id="steep",
        ),
        pytest.param(
            oc.kernels.gaussian(0.5),
            Fitted(lambda x: np.exp(-2 * x**2), difference=True, tol=fitted.MACHINE),
            UNIFORM,
            id="machine_tol",
        ),
    ],
```

In `tests/test_parity.py`, replace:
```python
    params=["atomic", "atomic_half", "log", pytest.param("mapped_half", marks=pytest.mark.slow)],
```
with:
```python
    params=[
        "atomic",
        "atomic_half",
        "log",
        pytest.param(  # Mapped grids lie outside the accuracy tests of every built-in, so these plans warn
            "mapped_half",
            marks=[pytest.mark.slow, pytest.mark.filterwarnings("ignore:the accuracy tests of")],
        ),
    ],
```

In `tests/test_parity.py`, replace:
```python
LOG = oc.grids.Log(r0=R0, h=0.1, n=61)


```
with:
```python
LOG = oc.grids.Log(r0=R0, h=0.1, n=61)


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
```

In `tests/test_parity.py`, replace:
```python
        oc.Conv(kernel, grid, parity="even")


```
with:
```python
        oc.Conv(kernel, grid, parity="even")


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
```

In `tests/test_parity.py`, replace:
```python
    assert relative(conv.execute(np.exp(-(g.r**2))), exact) < 1e-12


```
with:
```python
    assert relative(conv.execute(np.exp(-(g.r**2))), exact) < 1e-12


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
```

In `tests/test_parity.py`, replace:
```python
        oc.Conv(fitted, LOG, parity="even")


```
with:
```python
        oc.Conv(fitted, LOG, parity="even")


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
```

In `tests/test_parity.py`, replace:
```python
    assert relative(ours, theirs) < 1e-14


```
with:
```python
    assert relative(ours, theirs) < 1e-14


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
```

In `tests/test_parity.py`, replace:
```python
ROOT = oc.Kernel(oc.Term(lambda y, r: np.sqrt(np.abs(r)) * np.exp(-((y - r) ** 2))), value=root_of_r)


```
with:
```python
ROOT = oc.Kernel(oc.Term(lambda y, r: np.sqrt(np.abs(r)) * np.exp(-((y - r) ** 2))), value=root_of_r)


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
```

- [ ] **Step 4: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py`
Expected: uv first builds the package again, since `pyproject.toml` changed (`Building openconv @ file:///home/ohaas/phd/openConv`, then `Uninstalled 1 package` and `Installed 1 package`). Then `13 failed, 7 passed in 8.03s`, each failure with `Failed: DID NOT WARN. No warnings of type (<class 'UserWarning'>,) were emitted.` The seven that pass are the five cases of `test_builtins_plan_quietly_on_grids_their_accuracy_tests_cover` and the two of `test_points_near_the_axis_need_no_step_below_their_distance`, which pin plans that must stay quiet.

- [ ] **Step 5: Make each built-in a `Builtin` with its grids and scales**

In `src/openconv/kernels/builtin.py`, replace:
```python
import math
```
with:
```python
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple
```

In `src/openconv/kernels/builtin.py`, replace:
```python
from openconv.kernels.terms import Kernel, Term, log, power
```
with:
```python
from openconv.grids import Atomic, Grid, Log, Sinh, Uniform
from openconv.kernels.terms import Kernel, Term, log, power

if TYPE_CHECKING:
    from collections.abc import Callable
```

In `src/openconv/kernels/builtin.py`, replace:
```python


def gaussian(sigma: float) -> Kernel:
    """Kernel 1: exp(-(y - r)^2 / (2 sigma^2)), with no singular points."""
    s = positive("sigma", sigma)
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
with:
```python
ORIGIN = frozenset({Fraction(0), Fraction(-1, 2)})  # grids that start at r = 0 or half a step from it (spec 7)

type Supported = tuple[tuple[type[Grid], frozenset[Fraction] | None], ...]  # None: from any start

# the grids that the accuracy tests cover (spec 6.5)
UNIFORM: Supported = ((Uniform, None),)
# a Sinh grid may start anywhere: one that spans the whole line has r = 0 at a middle node, not at its first node
NEAR_AXIS: Supported = ((Uniform, None), (Sinh, None), (Log, None), (Atomic, ORIGIN))
ABEL: Supported = ((Log, None), (Atomic, ORIGIN), (Uniform, ORIGIN))
RADIAL: Supported = ((Log, None), (Atomic, ORIGIN))
KRAMERS_KRONIG: Supported = ((Log, None), (Uniform, frozenset({Fraction(0)})), (Sinh, ORIGIN))
LOG: Supported = ((Log, None),)
# the further grids that the parity tests cover (spec 14): the fold on Atomic and Log grids, the full line on Sinh grids
FOLD: Supported = ((Atomic, ORIGIN), (Log, None))
FOLD_AND_LINE: Supported = (*FOLD, (Sinh, ORIGIN))


class Scale(NamedTuple):
    """The largest step that resolves a built-in (spec 13): in r, or in t on Log and Atomic grids."""

    axis: str
    width: float
    rule: str  # the width as a formula


@dataclass(frozen=True, init=False)
class Builtin(Kernel):
    """A kernel of the catalogue (spec 6.5): its name, the grids its tests cover, without parity and under it, and the
    steps that resolve it."""

    name: str
    grids: Supported
    parity_grids: Supported
    scales: tuple[Scale, ...]

    def __init__(  # noqa: PLR0913
        self,
        name: str,
        grids: Supported,
        *terms: Term,
        parity_grids: Supported = (),
        scales: tuple[Scale, ...] = (),
        value: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        support: str = "all",
        difference: bool = False,
        homogeneous: float | None = None,
    ) -> None:
        super().__init__(*terms, value=value, support=support, difference=difference, homogeneous=homogeneous)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "grids", grids)
        object.__setattr__(self, "parity_grids", parity_grids)
        object.__setattr__(self, "scales", scales)


def gaussian(sigma: float) -> Builtin:
    """Kernel 1: exp(-(y - r)^2 / (2 sigma^2)), with no singular points."""
    s = positive("sigma", sigma)
    return Builtin(
        f"gaussian({s:.6g})",
        UNIFORM,
        Term(lambda y, r: np.exp(-((y - r) ** 2) / (2 * s**2))),
        scales=(Scale("r", s / 2, "sigma / 2"),),
        difference=True,
    )


def lorentzian(a: float) -> Builtin:
    """Kernel 2: a / (pi ((y - r)^2 + a^2)), poles at y +- i a, which one complex point declares (spec 6.1)."""
    s = positive("a", a)
    return Builtin(
        f"lorentzian({s:.6g})",
        NEAR_AXIS,
        Term(s / math.pi, power(-2, at=lambda y: y + 1j * s)),
        difference=True,
    )


def soft_coulomb(eps: float) -> Builtin:
    """Kernel 3: ((y - r)^2 + eps^2)^(-1/2), branch points at y +- i eps."""
    e = positive("eps", eps)
    return Builtin(f"soft_coulomb({e:.6g})", NEAR_AXIS, Term(1.0, power(-1, at=lambda y: y + 1j * e)), difference=True)


def exponential(kappa: float) -> Builtin:
```

In `src/openconv/kernels/builtin.py`, replace:
```python
    return Kernel(Term(even), Term(kink, power(1, at=lambda y: y)), value=value, difference=True)


def causal_exponential(tau: float) -> Kernel:
```
with:
```python
    return Builtin(
        f"exponential({k:.6g})",
        UNIFORM,
        Term(even),
        Term(kink, power(1, at=lambda y: y)),
        scales=(Scale("r", 1 / (2 * k), "1 / (2 kappa)"),),
        value=value,
        difference=True,
    )


def causal_exponential(tau: float) -> Builtin:
```

In `src/openconv/kernels/builtin.py`, replace:
```python
    return Kernel(Term(coefficient), support="r < y", difference=True)


def running_integral() -> Kernel:
    """Kernel 6: 1 for r < y, a jump at y."""
    return Kernel(Term(1.0), support="r < y", difference=True)


def riemann_liouville(nu: float) -> Kernel:
    """Kernel 8: (y - r)^(nu - 1) / Gamma(nu) for r < y, a one-sided power at y that meets the grid start."""
    v = positive("nu", nu)
    return Kernel(Term(float(rgamma(v)), power(v - 1, at=lambda y: y)), support="r < y", difference=True)


def riesz(alpha: float) -> Kernel:
```
with:
```python
    scales = (Scale("r", t / 2, "tau / 2"),)
    return Builtin(
        f"causal_exponential({t:.6g})",
        UNIFORM,
        Term(coefficient),
        parity_grids=FOLD,
        scales=scales,
        support="r < y",
        difference=True,
    )


def running_integral() -> Builtin:
    """Kernel 6: 1 for r < y, a jump at y."""
    return Builtin("running_integral()", UNIFORM, Term(1.0), support="r < y", difference=True)


def riemann_liouville(nu: float) -> Builtin:
    """Kernel 8: (y - r)^(nu - 1) / Gamma(nu) for r < y, a one-sided power at y that meets the grid start."""
    v = positive("nu", nu)
    term = Term(float(rgamma(v)), power(v - 1, at=lambda y: y))
    return Builtin(f"riemann_liouville({v:.6g})", UNIFORM, term, support="r < y", difference=True)


def riesz(alpha: float) -> Builtin:
```

In `src/openconv/kernels/builtin.py`, replace:
```python
    return Kernel(Term(1.0, power(-a, at=lambda y: y)), difference=True)


def logarithmic() -> Kernel:
    """Kernel 9: log|y - r|, a log at y."""
    return Kernel(Term(1.0, log(at=lambda y: y)), difference=True)


def hilbert() -> Kernel:
    """Kernel 10: 1 / (pi (y - r)), a principal value at y."""
    return Kernel(Term(-1 / math.pi, power(-1, at=lambda y: y, odd=True)), difference=True)


def finite_hilbert() -> Kernel:
    """Kernel 11: 1 / (pi (y - r)) on a grid from -1 to 1, where the principal value meets the ends."""
    return hilbert()


def abel() -> Kernel:
    """Kernel 12: 2r / sqrt(r^2 - y^2) for r > y, powers at y and -y, with the zero of 2r at 0 declared."""
    return Kernel(
```
with:
```python
    return Builtin(f"riesz({a:.6g})", UNIFORM, Term(1.0, power(-a, at=lambda y: y)), difference=True)


def logarithmic() -> Builtin:
    """Kernel 9: log|y - r|, a log at y."""
    return Builtin("logarithmic()", UNIFORM, Term(1.0, log(at=lambda y: y)), difference=True)


def hilbert() -> Builtin:
    """Kernel 10: 1 / (pi (y - r)), a principal value at y."""
    term = Term(-1 / math.pi, power(-1, at=lambda y: y, odd=True))
    return Builtin("hilbert()", UNIFORM, term, parity_grids=FOLD_AND_LINE, difference=True)


def finite_hilbert() -> Builtin:
    """Kernel 11: 1 / (pi (y - r)) on a grid from -1 to 1, where the principal value meets the ends."""
    term = Term(-1 / math.pi, power(-1, at=lambda y: y, odd=True))
    return Builtin("finite_hilbert()", UNIFORM, term, difference=True)


def abel() -> Builtin:
    """Kernel 12: 2r / sqrt(r^2 - y^2) for r > y, powers at y and -y, with the zero of 2r at 0 declared."""
    return Builtin(
        "abel()",
        ABEL,
```

In `src/openconv/kernels/builtin.py`, replace:
```python
def abel_inverse_kernel() -> Kernel:
    """Kernel 13: 1 / sqrt(r^2 - y^2) for r > y, powers at y and -y."""
    return Kernel(Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)), support="r > y", homogeneous=-1)


def cormack(n: int) -> Kernel:
```
with:
```python
def abel_inverse_kernel() -> Builtin:
    """Kernel 13: 1 / sqrt(r^2 - y^2) for r > y, powers at y and -y."""
    term = Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y))
    return Builtin("abel_inverse_kernel()", ABEL, term, support="r > y", homogeneous=-1)


def cormack(n: int) -> Builtin:
```

In `src/openconv/kernels/builtin.py`, replace:
```python
        return Kernel(Term(lambda y, r: 2 * chebyshev(y, r), *at_zero, *points), support="r > y", homogeneous=0)
    return Kernel(
```
with:
```python
        term = Term(lambda y, r: 2 * chebyshev(y, r), *at_zero, *points)
        return Builtin(f"cormack({m})", ABEL, term, support="r > y", homogeneous=0)
    return Builtin(
        f"cormack({m})",
        ABEL,
```

In `src/openconv/kernels/builtin.py`, replace:
```python
def erdelyi_kober(nu: float) -> Kernel:
    """Kernel 15: 2r (r^2 - y^2)^(nu - 1) / Gamma(nu) for r > y, powers at y and -y, with the zero of 2r at 0 declared."""
    v = positive("nu", nu)
    return Kernel(
```
with:
```python
def erdelyi_kober(nu: float) -> Builtin:
    """Kernel 15: 2r (r^2 - y^2)^(nu - 1) / Gamma(nu) for r > y, powers at y and -y, with the zero of 2r at 0 declared."""
    v = positive("nu", nu)
    return Builtin(
        f"erdelyi_kober({v:.6g})",
        ABEL,
```

In `src/openconv/kernels/builtin.py`, replace:
```python
def stieltjes() -> Kernel:
    """Kernel 16: 1 / (y + r), a pole at -y that meets the grid start r = 0 at y = 0."""
    return Kernel(Term(1.0, power(-1, at=lambda y: -y)), homogeneous=-1)


def kramers_kronig() -> Kernel:
    """Kernel 17: (2 / pi) r / (r^2 - y^2), a principal value at y and a pole at -y, with the zero of r at 0 declared."""
    return Kernel(
```
with:
```python
def stieltjes() -> Builtin:
    """Kernel 16: 1 / (y + r), a pole at -y that meets the grid start r = 0 at y = 0."""
    return Builtin("stieltjes()", RADIAL, Term(1.0, power(-1, at=lambda y: -y)), homogeneous=-1)


def kramers_kronig() -> Builtin:
    """Kernel 17: (2 / pi) r / (r^2 - y^2), a principal value at y and a pole at -y, with the zero of r at 0 declared."""
    return Builtin(
        "kramers_kronig()",
        KRAMERS_KRONIG,
```

In `src/openconv/kernels/builtin.py`, replace:
```python
def multipole(l: int) -> Kernel:  # noqa: E741
```
with:
```python
def multipole(l: int) -> Builtin:  # noqa: E741
```

In `src/openconv/kernels/builtin.py`, replace:
```python
    return Kernel(
        Term(lambda y, _: y ** -(m + 1), *zero, support="r < y"),
        Term(lambda y, _: y**m, power(-(m + 1), at=0), support="r > y"),
```
with:
```python
    return Builtin(
        f"multipole({m})",
        RADIAL,
        Term(lambda y, _: y ** -(m + 1), *zero, support="r < y"),
        Term(lambda y, _: y**m, power(-(m + 1), at=0), support="r > y"),
        scales=(Scale("t", 0.3 / m, "0.3 / l"),) if m else (),
```

In `src/openconv/kernels/builtin.py`, replace:
```python
def screened_multipole(l: int, kappa: float) -> Kernel:  # noqa: E741
```
with:
```python
def screened_multipole(l: int, kappa: float) -> Builtin:  # noqa: E741
```

In `src/openconv/kernels/builtin.py`, replace:
```python
    return Kernel(
        Term(inner, *zero, support="r < y"),
        Term(outer, power(-(m + 1), at=0), support="r > y"),
```
with:
```python
    steps = (Scale("t", 0.3 / m, "0.3 / l"),) if m else ()
    return Builtin(
        f"screened_multipole({m}, {k:.6g})",
        RADIAL,
        Term(inner, *zero, support="r < y"),
        Term(outer, power(-(m + 1), at=0), support="r > y"),
        scales=(*steps, Scale("r", 1 / (2 * k), "1 / (2 kappa)")),
```

In `src/openconv/kernels/builtin.py`, replace:
```python
def thin_disc() -> Kernel:
```
with:
```python
def thin_disc() -> Builtin:
```

In `src/openconv/kernels/builtin.py`, replace:
```python
    return Kernel(Term(coefficient, log(at=lambda y: y)), Term(rest), value=value, homogeneous=0)
```
with:
```python
    return Builtin("thin_disc()", LOG, Term(coefficient, log(at=lambda y: y)), Term(rest), value=value, homogeneous=0)
```

- [ ] **Step 6: Warn before and after the plan**

Create `src/openconv/diagnostics.py`:
```python
"""Diagnostics (spec Section 13): the warnings where a grid does not suit a kernel."""

from typing import TYPE_CHECKING

import numpy as np

from openconv import parity as mirrors
from openconv.grids import Atomic, Log
from openconv.kernels.builtin import Builtin

if TYPE_CHECKING:
    from fractions import Fraction

    from openconv.grids import Grid
    from openconv.kernels.builtin import Supported
    from openconv.kernels.terms import Kernel

SLACK = 1e-6  # a step this far past a width still resolves it: the rounding of the nodes


def support(kernel: Kernel, grid: Grid, parity: str | None) -> list[str]:
    """A warning for a built-in on a grid that its accuracy tests do not cover (spec 6.5), and under parity its parity
    tests neither (spec 14)."""
    if not isinstance(kernel, Builtin):
        return []
    grids = kernel.grids if parity is None else kernel.grids + kernel.parity_grids
    if any(isinstance(grid, kind) and (starts is None or origin(grid) in starts) for kind, starts in grids):
        return []
    listed = names(kernel.grids)
    if parity is not None and kernel.parity_grids:
        listed += f", and under parity {names(kernel.parity_grids)}"
    message = (
        f"the accuracy tests of {kernel.name} cover {listed}, not this {type(grid).__name__} grid from"
        f" r = {grid.r[0]:.6g}, so its accuracy here is not known (spec 6.5)"
    )
    return [message]


def names(grids: Supported) -> str:
    """The grids as a message lists them."""
    out = []
    for kind, starts in grids:
        where = "" if starts is None else " from r = 0" + (" or half a step" if len(starts) > 1 else "")
        out.append(f"{kind.__name__} grids{where}")
    return ", ".join(out[:-1]) + (" and " if len(out) > 1 else "") + out[-1]


def origin(grid: Grid) -> Fraction | None:
    """Where r = 0 lies in steps from the first node, 0 or -1/2, as parity takes it; None elsewhere (spec 7)."""
    try:
        return mirrors.start(grid)
    except ValueError:
        return None


def resolution(kernel: Kernel, grid: Grid) -> list[str]:
    """Warnings for a built-in with a length scale that the steps of the grid do not resolve (spec 13)."""
    if not isinstance(kernel, Builtin):
        return []
    out = []
    for scale in kernel.scales:
        if scale.axis == "t" and isinstance(grid, (Log, Atomic)) and grid.h > scale.width * (1 + SLACK):
            out.append(
                f"{kernel.name} needs steps h of at most {scale.rule} = {scale.width:.3g} on {type(grid).__name__}"
                f" grids, which keep its errors near 1e-3 or below at order 6, but the grid has h = {grid.h:.3g}:"
                " refine the grid (spec 13)",
            )
        if scale.axis == "r":
            step, at = largest_step(grid)
            if step > scale.width * (1 + SLACK):
                out.append(
                    f"{kernel.name} needs steps in r of at most {scale.rule} = {scale.width:.3g}, which keep its"
                    f" errors near 1e-3 or below at order 6, but the grid steps by {step:.3g} at r = {at:.6g}:"
                    " refine the grid (spec 13)",
                )
    return out


def largest_step(grid: Grid) -> tuple[float, float]:
    """The largest step in r and the r where it starts: at an end of the grid, since every map steps most there."""
    r = grid.map.phi(grid.t0 + grid.h * np.array([0.0, 1.0, grid.n - 2, grid.n - 1]))
    first, last = float(r[1] - r[0]), float(r[3] - r[2])
    return (first, float(r[0])) if first > last else (last, float(r[2]))
```

In `src/openconv/plan.py`, replace:
```python
from typing import TYPE_CHECKING
```
with:
```python
import warnings
from typing import TYPE_CHECKING, Any
```

In `src/openconv/plan.py`, replace:
```python
import numpy as np

```
with:
```python
import numpy as np

from openconv import diagnostics
```

In `src/openconv/plan.py`, replace:
```python
        self.output_grid = grid.shifted(theta)
        line = mirrors.resolve(kernel, grid, parity, data)
```
with:
```python
        options = {
            "kernel": kernel,
            "order": order,
            "eps": eps,
            "parity": parity,
            "backend": backend,
            "data": data,
            "result": result,
        }
        for message in diagnostics.support(kernel, grid, parity):  # before a plan that might raise
            warnings.warn(message, stacklevel=2)
        for message in self._plan(grid, theta, options):
            warnings.warn(message, stacklevel=2)

    def _plan(self, grid: Grid, theta: float, options: dict[str, Any]) -> list[str]:
        """Builds T and C, and returns the warnings where the steps of the grid do not resolve the kernel (spec 13)."""
        kernel, order, eps, data = options["kernel"], options["order"], options["eps"], options["data"]
        messages = diagnostics.resolution(kernel, grid)
        self.output_grid = grid.shifted(theta)
        line = mirrors.resolve(kernel, grid, options["parity"], data)
```

In `src/openconv/plan.py`, replace:
```python
            result=result,
```
with:
```python
            result=options["result"],
```

In `src/openconv/plan.py`, replace:
```python
            self._backend = choose(backend, rule.points, eps)
```
with:
```python
            self._backend = choose(options["backend"], rule.points, eps)
```

In `src/openconv/plan.py`, replace:
```python
        self.y = sites.y
```
with:
```python
        self.y = sites.y
        return messages
```

- [ ] **Step 7: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py`
Expected: `20 passed in 7.51s`.

- [ ] **Step 8: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1392 passed, 370 deselected in 1045.75s (0:17:25)`.

- [ ] **Step 9: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add pyproject.toml src/openconv/diagnostics.py src/openconv/kernels/builtin.py src/openconv/plan.py tests/test_diagnostics.py tests/test_builtins_radial.py tests/test_fitted.py tests/test_parity.py
git commit -q -m "feat(diagnostics): warn where a grid does not suit a built-in" \
  -m "Each built-in names the grids that its accuracy tests cover, and the further grids that its parity tests cover. Conv warns, before it plans, when a built-in comes on another grid, and when the steps of the grid do not resolve the length scale of the Gaussian, the exponentials or the screened multipole, or l h passes 0.3 for kernels 18 and 19." \
  -m "A UserWarning that a test does not expect now fails it."
git log --oneline -1
```
Expected: `50 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

- [ ] **Step 10: Let the support warning name the planner, to see the test catch it**

Run:
```bash
sed -i '0,/stacklevel=2/s//stacklevel=1/' src/openconv/plan.py
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py -k name_the_line
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 +-`, then `1 failed, 19 deselected in 4.10s`: `test_the_warnings_name_the_line_that_plans` fails with `Extra items in the left set:` and the path of `src/openconv/plan.py`, since the support warning now names the planner. `git status --short` then prints nothing.

---

### Task 2: Warnings where the grid does not resolve a Fitted kernel

**Files:**
- Modify: `src/openconv/diagnostics.py` (`SPREAD`, `CHUNK`, `SPAN`; new `fitted` and `interpolation`)
- Modify: `src/openconv/plan.py` (`Conv._plan` adds the warnings of the fit)
- Test: `tests/test_diagnostics.py` (two tests); `tests/test_fitted.py` (the plans that now warn)

**Interfaces:**
- Consumes, from M4e and Task 1:
  - `openconv.kernels.Fitted(smooth, *factors, difference=False, homogeneous=None, support="all", tail=None, tol=1e-14)`, with the fields `smooth`, `tail` and `tol`, and `homogeneous` from `Kernel`; `Fitted.fit(r, ends, order) -> Kernel`, whose terms share one `Panels` through their coefficients, each a `Piece` of `openconv.kernels.fitted` with `panels`, `rate`, `lo`, `hi` and `power`. `Panels` has `edges` and `__call__(x)`, which takes $x$ within the edges. With a tail $\kappa$ the panels hold $g = s\,e^{\kappa \lvert x \rvert}$, the part without the kink.
  - `openconv.plan._fit(kernel, grid, theta, order, eps, *, folded) -> Kernel`, which `Conv._plan` calls with `line.grid`, the grid the plan sums over.
  - From Task 1: `diagnostics.SLACK`, and `Conv._plan(grid, theta, options) -> list[str]`, which starts its list with `messages = diagnostics.resolution(kernel, grid)` and returns it.
- Produces:
  - in `openconv.diagnostics`, `SPREAD = 1e-3`, `CHUNK = 2**16`, `SPAN = 10`, `fitted(kernel: Fitted, fit: Kernel, grid: Grid) -> list[str]` and `interpolation(panels: Panels, step: float) -> float`.
  - `Conv._plan` adds `diagnostics.fitted(kernel, fit, line.grid)` to its messages, so the coarse plans of Task 4 warn for a Fitted kernel too.

**Decisions.**
- The measure (Spec changes for review, item 6). The corrections at the default order 6 hold for polynomials of degree 5 over six nodes. So `interpolation` samples the panels at every half step of the largest step, over the whole span of the fit, predicts each sample with degree 5 from the six samples a full step apart around it, at $\pm 1$, $\pm 3$ and $\pm 5$ half steps, and compares the prediction with the sample. The largest miss, relative to the largest value of the panels, is the measure. The weights of the prediction are $(3, -25, 150, 150, -25, 3)/256$.
- The axis and the step. A difference kernel takes $x = y - r$, so the measure steps in $r$; a homogeneous kernel takes $x = \log(r/y)$, so it steps in $\log r$. The step is the largest step of the grid on that axis, where the corrections see $s$ most coarsely. The grid is `line.grid`, so on the full line of parity the measure takes the mirrored grid.
- The threshold. A Gaussian $s$ measures $8.8 \times 10^{-4}$ at $h = \sigma/2$, the bound of kernel 1 in Task 1, and $1.5 \times 10^{-3}$ at $0.55\,\sigma$, so its Fitted twin starts to warn near $h = 0.51\,\sigma$. Task 6, Step 2 measures it with the errors of the plans.
- The tail. A `tail` $\kappa$ declares a kink of $s = G(x)\,e^{-\kappa \lvert x \rvert}$ that the panels leave out, so the tail gets the bound of kernel 4: $\kappa$ times the step at most $1/2$, up to `SLACK`.
- The cost. The samples come in batches of `CHUNK` $= 2^{16}$, each with five more on either side, so the memory stays near a few megabytes on any grid. The fit spans the offsets of the root box of the FMM on both sides of 0, and the root box is one to two times as wide as the grid, so a Uniform grid of $n$ nodes takes $4n$ to $8n$ samples, and twice as many under parity.
- When it warns. The message joins the others of `_plan`, after a plan that succeeds, and names the line that plans as in Task 1.
- The tests that now warn. In `tests/test_fitted.py` the steep causal exponential of `test_fitted_holds_s_to_rounding` warns from its Fitted twin too, and `test_fitted_plans_a_delay_that_vanishes_near_0` plans on a Sinh grid whose steps reach 28 at the far end, so the test expects the warning with `pytest.warns`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_diagnostics.py`, replace:
```python
import warnings

```
with:
```python
import warnings

import numpy as np
```

In `tests/test_diagnostics.py`, replace:
```python
import openconv as oc
```
with:
```python
import openconv as oc
from openconv.kernels import Fitted
```

In `tests/test_diagnostics.py`, replace:
```python
        oc.Conv(oc.kernels.screened_multipole(0, 1.01 * 0.5 / step), grid, output_shift=0.5)
```
with:
```python
        oc.Conv(oc.kernels.screened_multipole(0, 1.01 * 0.5 / step), grid, output_shift=0.5)


def test_fitted_kernels_warn_where_the_steps_do_not_resolve_s():
    """The Gaussian s at sigma = 1 misses 2.5e-4 of its peak halfway between samples 0.4 apart, and 2.35e-3 at 0.6."""
    kernel = Fitted(lambda x: np.exp(-(x**2) / 2), difference=True)
    quiet(kernel, oc.grids.Uniform(h=0.4, n=41))
    with pytest.warns(
        UserWarning,
        match="s of the Fitted kernel changes faster .* samples 0.6 apart in r, .* up to 0.002",
    ):
        oc.Conv(kernel, oc.grids.Uniform(h=0.6, n=41))


def test_fitted_kernels_warn_where_the_steps_do_not_resolve_the_tail():
    kernel = Fitted(lambda x: np.exp(-2 * np.abs(x)), difference=True, tail=2.0)
    quiet(kernel, oc.grids.Uniform(h=0.25, n=41))
    with pytest.warns(UserWarning, match=r"the tail 2 of the Fitted kernel needs steps in r of at most .* = 0.25"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.26, n=41))
```

In `tests/test_fitted.py`, replace:
```python
            marks=pytest.mark.filterwarnings("ignore:causal_exponential"),  # the steps do not resolve the kernel
```
with:
```python
            marks=[  # the steps do not resolve the kernel, and both plans say so
                pytest.mark.filterwarnings("ignore:causal_exponential"),
                pytest.mark.filterwarnings("ignore:s of the Fitted kernel"),
            ],
```

In `tests/test_fitted.py`, replace:
```python
    expected, got = outputs(declared, grid, 0.0), outputs(Fitted(s, difference=True), grid, 0.0)
```
with:
```python
    expected = outputs(declared, grid, 0.0)
    with pytest.warns(UserWarning, match="s of the Fitted kernel changes faster"):  # the steps reach 28 at the far end
        got = outputs(Fitted(s, difference=True), grid, 0.0)
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py tests/test_fitted.py`
Expected: `3 failed, 75 passed in 21.89s`, each failure with `Failed: DID NOT WARN. No warnings of type (<class 'UserWarning'>,) were emitted.` `test_fitted_kernels_warn_where_the_steps_do_not_resolve_s`, `test_fitted_kernels_warn_where_the_steps_do_not_resolve_the_tail` and `test_fitted_plans_a_delay_that_vanishes_near_0`.

- [ ] **Step 3: Measure the fit, and warn**

In `src/openconv/diagnostics.py`, replace:
```python
from typing import TYPE_CHECKING
```
with:
```python
from typing import TYPE_CHECKING, cast
```

In `src/openconv/diagnostics.py`, replace:
```python
    from openconv.kernels.builtin import Supported
```
with:
```python
    from openconv.kernels.builtin import Supported
    from openconv.kernels.fitted import Fitted, Panels, Piece
```

In `src/openconv/diagnostics.py`, replace:
```python
SLACK = 1e-6  # a step this far past a width still resolves it: the rounding of the nodes
```
with:
```python
SLACK = 1e-6  # a step this far past a width still resolves it: the rounding of the nodes
SPREAD = 1e-3  # the error of s interpolated halfway between steps, relative to its largest value, past which it warns
CHUNK = 2**16  # samples of s per batch
SPAN = 10  # half steps from the first of the six samples of an interpolation to the last
```

In `src/openconv/diagnostics.py`, replace:
```python
    return (first, float(r[0])) if first > last else (last, float(r[2]))
```
with:
```python
    return (first, float(r[0])) if first > last else (last, float(r[2]))


def fitted(kernel: Fitted, fit: Kernel, grid: Grid) -> list[str]:
    """Warnings for a Fitted kernel whose s, or whose tail, changes faster than the largest step resolves (spec 13)."""
    axis = "r" if kernel.homogeneous is None else "log r"
    u = grid.r if kernel.homogeneous is None else np.log(grid.r)
    step = float(np.max(np.diff(u)))
    out = []
    spread = interpolation(cast("Piece", fit.terms[0].coefficient).panels, step)  # the terms share the panels
    if spread > SPREAD:
        out.append(
            f"s of the Fitted kernel changes faster than the grid resolves: interpolated from samples {step:.3g} apart"
            f" in {axis}, it misses its values halfway between them by up to {spread:.2g} of its largest value, past"
            f" {SPREAD:g}, where the errors near the grid ends reach about {SPREAD:g} at order 6: refine the grid"
            " (spec 13)",
        )
    if kernel.tail is not None and kernel.tail * step > 0.5 * (1 + SLACK):
        out.append(
            f"the tail {kernel.tail:.6g} of the Fitted kernel needs steps in {axis} of at most 1 / (2 tail) ="
            f" {0.5 / kernel.tail:.3g}, which keep its errors near 1e-3 or below at order 6, but the grid steps by"
            f" {step:.3g}: refine the grid (spec 13)",
        )
    return out


def interpolation(panels: Panels, step: float) -> float:
    """The largest error of the panels interpolated on six samples a step apart, halfway between the middle two,
    relative to their largest value: the panels at every half step, each predicted from its neighbours."""
    lo, half = float(panels.edges[0]), step / 2
    count = int((float(panels.edges[-1]) - lo) / half) + 1
    worst = top = 0.0
    for start in range(0, count, CHUNK):
        w = panels(lo + half * np.arange(max(start - 5, 0), min(start + CHUNK + 5, count)))
        top = max(top, float(np.abs(w).max()))
        if len(w) > SPAN:
            p = (3 * (w[:-10] + w[10:]) - 25 * (w[2:-8] + w[8:-2]) + 150 * (w[4:-6] + w[6:-4])) / 256
            worst = max(worst, float(np.abs(p - w[5:-5]).max()))
    return worst / top if top > 0 else 0.0
```

In `src/openconv/plan.py`, replace:
```python
            kernel = _fit(kernel, line.grid, theta, order, eps, folded=line.sign is not None)
```
with:
```python
            fit = _fit(kernel, line.grid, theta, order, eps, folded=line.sign is not None)
            messages += diagnostics.fitted(kernel, fit, line.grid)
            kernel = fit
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py tests/test_fitted.py`
Expected: `78 passed in 17.89s`.

- [ ] **Step 5: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1394 passed, 370 deselected in 1270.50s (0:21:10)`.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/diagnostics.py src/openconv/plan.py tests/test_diagnostics.py tests/test_fitted.py
git commit -q -m "feat(diagnostics): warn where the grid does not resolve a Fitted kernel" \
  -m "The plan interpolates the fitted s with degree 5 from samples a largest step apart, in r, or in log r for homogeneous kernels, and warns where it misses s halfway between them by more than 1e-3 of its largest value. A tail warns past kappa h = 1/2, as kernel 4."
git log --oneline -1
```
Expected: `50 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 3: `conv.summary()`

**Files:**
- Modify: `src/openconv/weights/cache.py` (`_MEMO` keeps the origin of the moments; `remember` takes it; new `origin`)
- Modify: `src/openconv/trapezoid.py` (`Group.__len__` and `Group.width`)
- Modify: `src/openconv/diagnostics.py` (`CLASSES`, `weight_class`, `Clock`, `Report`, `report`, `summary`, `name`, `held`, `size`)
- Modify: `src/openconv/plan.py` (`Conv._plan` keeps the grid, the shift and the options, times its steps and keeps the report; new `Conv.summary`)
- Test: `tests/conftest.py` (the fixture `forget_moments`); `tests/test_diagnostics.py` (four tests); `tests/test_trapezoid.py`, `tests/weights/test_rows.py` (the fixture in place of their own resets)

**Interfaces:**
- Consumes, from M2a to M4h and Tasks 1 and 2:
  - in `openconv.trapezoid`, `DENOMINATOR = 1000`; `Sites.groups`, a `dict` of `Group`, and `Sites.needed() -> list[Problem]`, the problems whose moments `rule()` loads; `Group` with `problem`, `rows` (whether the group is a family with rows), `values` (an `array("d")` of the numbers of its sites), `held`, `logged` and `loose`.
  - in `openconv.weights.problem`, `Problem` with the cached properties `product`, `kind` and `key` and the field `lifted`; `Factor` with `at` and `lift`, both `Fraction`.
  - in `openconv.weights`, `tables.folds(problem) -> bool`, the caches `tables._ROWS` and `tables._FLOAT_ROWS`, and in `cache` the memory `_MEMO`, `remember(key, strings)`, which `unpack`, `load` and `store` call for shipped, cached and computed moments, and `packaged() -> dict[str, np.ndarray]`.
  - `openconv.backends.dense.Dense` with `matrix`; `openconv.backends.fmm.FMM` with `p`, `tree` (whose `depth` is the level of the leaves, with the root at level 0), `shared` and `own`, one `Own` per level with the boxes `a` of its pairs.
  - From Task 1: `Conv._plan(grid, theta, options)`, which sets `self._backend`, `self._mirror` and `self._corrections`; `Builtin.name`. From Task 2: the imports of `Fitted`, `Panels` and `Piece` in `diagnostics.py`, which now move out of `TYPE_CHECKING`, since `name` tests for `Fitted`.
- Produces:
  - in `openconv.weights.cache`, `_MEMO: dict[str, tuple[list[Mp], str]]`, `remember(key, strings, origin)` and `origin(key) -> str`, which gives `"shipped"`, `"cached"` or `"computed"`.
  - in `openconv.trapezoid.Group`, `__len__`, the number of sites, and the property `width`, the numbers each site keeps.
  - in `openconv.diagnostics`, `CLASSES`, the five classes of spec 9.3; `weight_class(group) -> str`; `Clock()` with `times: dict[str, float]` and `lap(step)`; `Report(classes, origins, timings)`, a frozen dataclass of three dicts; `report(sites, timings) -> Report`; `summary(head, backend, corrections, mirror, report) -> str`; `name(kernel) -> str`; `held(x, seen=None) -> int`; `size(n) -> str`.
  - in `openconv.plan.Conv`, the attributes `_grid`, `_theta`, `_options` and `_report`, and `summary() -> str`. Task 4 plans its coarse grids again from `_grid`, `_theta` and `_options`.
  - in `tests/conftest.py`, the fixture `forget_moments`, which empties `cache._MEMO`, `tables._ROWS` and `tables._FLOAT_ROWS` for the test and returns a function that empties them again.

**Decisions.**
- What `summary` reports (Global Constraints, Summary). The first line names the kernel, the grid and the options: a built-in by its name, a `Fitted` kernel as such, and a declared kernel by its number of terms, then the order, the output shift, `eps`, the parity, the backend asked for, and `data` and `result` where they are given. Then come $T$, dense with its shape and memory, or the FMM with $p$, its levels, shared or per-pair operators, the far pairs at rates of their own where there are any, and its memory; $C$ with its entries and memory, and the map onto the full line where parity takes it; the sites in each weight class; the moments of the problems by origin; and the time of each step of the plan.
- The memory. `held` follows the attributes, lists, tuples and dicts of the backend down to its arrays and adds their bytes, each buffer once, however many views share it. Sparse arrays count their data and index arrays. The Python objects around the arrays count nothing, since the arrays hold the memory of a plan.
- The weight class of a group (spec 9.3) follows from its problem. A family with rows takes the table in $n$, a problem that `tables.folds` takes the folded class, a problem with a point off the axis the class per site by Euler-Maclaurin, a universal problem the universal class, a problem whose points all lie at fractions of denominator up to `DENOMINATOR` the table in $n$, and the rest the class per site.
- Where the moments came from (Spec changes for review, item 9). The moment memory keeps, with the moments of each problem, where the process found them first: shipped with the package, cached in the cache files, or computed. `report` reads it for the problems of `sites.needed()`, at plan time, because the plan keeps no sites after it is built.
- The timings. A `Clock` takes a lap after the fit of a `Fitted` kernel, after the sites, after the weights and $C$, and after $T$, so `summary` names the step that took the time.
- The fixture `forget_moments`. A test that needs a plan to find no moments in memory empties the memory and the rows made from it through `monkeypatch`, which puts them back after the test. Rows whose moments are gone would outlive the test, and a later plan could not say where they came from. Four tests in `tests/test_trapezoid.py` and `tests/weights/test_rows.py` reset these caches by hand; they take the fixture now.
- The test of the origins plans the Gaussian on a Uniform grid three times: first its two problems come from the package; then, with `packaged` empty and a fresh cache folder, they are computed; then, with the memory emptied once more, they come from the files that the second plan wrote.

- [ ] **Step 1: Write the failing tests**

In `tests/conftest.py`, replace:
```python
import pytest
```
with:
```python
import pytest

from openconv.weights import cache, tables
```

In `tests/conftest.py`, replace:
```python
    """Every test session starts with an empty moment cache of its own."""
```
with:
```python
    """Every test session starts with an empty cache folder of its own, while the shipped moments still come from the
    package."""
```

In `tests/conftest.py`, replace:
```python
        yield
```
with:
```python
        yield


@pytest.fixture
def forget_moments(monkeypatch):
    """Empties the memory of moments for the test, now and at each call, and the rows made from them with it: rows
    whose moments are gone would outlive the test, and a later plan could not say where they came from (spec 13)."""

    def forget():
        monkeypatch.setattr(cache, "_MEMO", {})
        monkeypatch.setattr(tables, "_ROWS", {})
        monkeypatch.setattr(tables, "_FLOAT_ROWS", {})

    forget()
    return forget
```

In `tests/test_diagnostics.py`, replace:
```python
"""Diagnostics (spec Section 13): the warnings where the grid does not suit a kernel."""
```
with:
```python
"""Diagnostics (spec Section 13): the warnings where the grid does not suit a kernel and conv.summary()."""
```

In `tests/test_diagnostics.py`, replace:
```python
from openconv.weights import prefetch

```
with:
```python
from openconv.weights import cache, prefetch

UNIFORM = oc.grids.Uniform(h=1 / 32, n=97)  # from 0 to 3
```

In `tests/test_diagnostics.py`, replace:
```python
        oc.Conv(kernel, oc.grids.Uniform(h=0.26, n=41))
```
with:
```python
        oc.Conv(kernel, oc.grids.Uniform(h=0.26, n=41))


def test_summary_reports_a_dense_plan():
    text = oc.Conv(oc.kernels.abel(), LOG).summary()
    assert text.startswith("abel() on Log(r0=0.001, h=0.0625, n=129): order 6, output_shift 0")
    assert "T: dense, a 129 x 129 matrix, 133 kB" in text
    lines = dict(line.rsplit(maxsplit=1) for line in text.splitlines() if line.startswith("  "))
    assert {k.strip(): v for k, v in lines.items()} == {
        "universal": "128",
        "table in n": "128",
        "per site": "0",
        "per site, Euler-Maclaurin": "0",
        "folded": "0",
    }
    assert "plan time " in text


def test_summary_reports_an_fmm_plan():
    grid = oc.grids.Log(r0=1e-3, h=1 / 256, n=4001)
    text = oc.Conv(oc.kernels.abel(), grid, backend="fmm").summary()
    assert "T: FMM with p = 19, 7 levels and shared operators" in text


def test_summary_reports_the_map_onto_the_full_line():
    grid = oc.grids.Uniform(h=1 / 16, n=49)
    text = oc.Conv(oc.kernels.hilbert(), grid, parity="odd", output_shift=0.5).summary()
    assert "T: dense, a 49 x 97 matrix" in text
    assert "and the map onto the full line" in text


def test_summary_says_where_the_moments_came_from(tmp_path, monkeypatch, forget_moments):
    def moments_line(conv):
        return next(line for line in conv.summary().splitlines() if line.startswith("moments"))

    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    kernel = oc.kernels.gaussian(0.5)
    assert moments_line(oc.Conv(kernel, UNIFORM)) == "moments of 2 problems: 2 shipped, 0 cached, 0 computed"
    forget_moments()
    monkeypatch.setattr(cache, "packaged", dict)
    assert moments_line(oc.Conv(kernel, UNIFORM)) == "moments of 2 problems: 0 shipped, 0 cached, 2 computed"
    forget_moments()
    assert moments_line(oc.Conv(kernel, UNIFORM)) == "moments of 2 problems: 0 shipped, 2 cached, 0 computed"
```

In `tests/test_trapezoid.py`, replace:
```python
    assert np.max(np.abs(apply(Sites(below, GRID, order=0).rule(), f) - expected)) < 1e-15


```
with:
```python
    assert np.max(np.abs(apply(Sites(below, GRID, order=0).rule(), f) - expected)) < 1e-15


@pytest.mark.usefixtures("forget_moments")
```

In `tests/test_trapezoid.py`, replace:
```python
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "packaged", dict)
    monkeypatch.setattr(tables, "_ROWS", {})
    monkeypatch.setattr(tables, "_FLOAT_ROWS", {})
    sites = Sites(kernel, grid, theta=0.5)
```
with:
```python
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "packaged", dict)
    sites = Sites(kernel, grid, theta=0.5)
```

In `tests/test_trapezoid.py`, replace:
```python
    sites.rule()


```
with:
```python
    sites.rule()


@pytest.mark.usefixtures("forget_moments")
```

In `tests/test_trapezoid.py`, replace:
```python
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "packaged", dict)
    monkeypatch.setattr(tables, "_ROWS", {})
    monkeypatch.setattr(tables, "_FLOAT_ROWS", {})

```
with:
```python
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "packaged", dict)

```

In `tests/weights/test_rows.py`, replace:
```python
def test_needed_lists_the_moments_weights_loads(problem, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "packaged", dict)
    monkeypatch.setattr(tables, "_ROWS", {})
```
with:
```python
@pytest.mark.usefixtures("forget_moments")
def test_needed_lists_the_moments_weights_loads(problem, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "packaged", dict)
```

In `tests/weights/test_rows.py`, replace:
```python
def test_a_grid_end_that_folds_needs_no_moments(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
```
with:
```python
@pytest.mark.usefixtures("forget_moments")
def test_a_grid_end_that_folds_needs_no_moments(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py -k summary`
Expected: `4 failed, 22 deselected in 13.52s`, each with `AttributeError: 'Conv' object has no attribute 'summary'`.

- [ ] **Step 3: Keep where the moments came from**

In `src/openconv/weights/cache.py`, replace:
```python
_MEMO: dict[str, list[Mp]] = {}
```
with:
```python
_MEMO: dict[str, tuple[list[Mp], str]] = {}  # the moments in memory, and whether shipped, cached or computed
```

In `src/openconv/weights/cache.py`, replace:
```python
    return _MEMO[key]
```
with:
```python
    return _MEMO[key][0]
```

In `src/openconv/weights/cache.py`, replace:
```python
        remember(key, [s.decode() for s in found])
```
with:
```python
        remember(key, [s.decode() for s in found], "shipped")
```

In `src/openconv/weights/cache.py`, replace:
```python
        remember(key, [str(s) for s in np.load(path)])
```
with:
```python
        remember(key, [str(s) for s in np.load(path)], "cached")
```

In `src/openconv/weights/cache.py`, replace:
```python
def remember(key: str, strings: list[str]) -> None:
    with LOCK, CTX.workdps(DPS):
        _MEMO[key] = [CTX.mpf(s) for s in strings]
```
with:
```python
def remember(key: str, strings: list[str], origin: str) -> None:
    with LOCK, CTX.workdps(DPS):
        _MEMO[key] = ([CTX.mpf(s) for s in strings], origin)


def origin(key: str) -> str:
    """Where the moments of a problem in memory came from: "shipped", "cached" or "computed"."""
    return _MEMO[key][1]
```

In `src/openconv/weights/cache.py`, replace:
```python
    remember(key, strings)
```
with:
```python
    remember(key, strings, "computed")
```

- [ ] **Step 4: Count the sites, time the plan and write the report**

In `src/openconv/trapezoid.py`, replace:
```python
    def chunks(self) -> Iterator[Chunk]:
        width = 4 + 2 * (len(self.held) + len(self.logged) + sum(lifted is not None for _, lifted in self.loose))
        values = np.frombuffer(self.values).reshape(-1, width)
```
with:
```python
    def __len__(self) -> int:
        """The number of sites."""
        return len(self.values) // self.width

    @property
    def width(self) -> int:
        """The numbers a site keeps: its number, output, node and gap, and two for each point."""
        return 4 + 2 * (len(self.held) + len(self.logged) + sum(lifted is not None for _, lifted in self.loose))

    def chunks(self) -> Iterator[Chunk]:
        values = np.frombuffer(self.values).reshape(-1, self.width)
```

In `src/openconv/diagnostics.py`, replace:
```python
"""Diagnostics (spec Section 13): the warnings where a grid does not suit a kernel."""

```
with:
```python
"""Diagnostics (spec Section 13): the warnings where a grid does not suit a kernel and the report of summary."""

import time
from collections import Counter
from dataclasses import dataclass
```

In `src/openconv/diagnostics.py`, replace:
```python

from openconv import parity as mirrors
from openconv.grids import Atomic, Log
from openconv.kernels.builtin import Builtin
```
with:
```python
from scipy import sparse

from openconv import parity as mirrors
from openconv.backends.dense import Dense
from openconv.grids import Atomic, Log
from openconv.kernels.builtin import Builtin
from openconv.kernels.fitted import Fitted, Panels, Piece
from openconv.trapezoid import DENOMINATOR
from openconv.weights import cache, tables
```

In `src/openconv/diagnostics.py`, replace:
```python
    from openconv.grids import Grid
    from openconv.kernels.builtin import Supported
    from openconv.kernels.fitted import Fitted, Panels, Piece
    from openconv.kernels.terms import Kernel
```
with:
```python
    from openconv.backends.fmm import FMM
    from openconv.grids import Grid
    from openconv.kernels.builtin import Supported
    from openconv.kernels.terms import Kernel
    from openconv.trapezoid import Group, Sites
```

In `src/openconv/diagnostics.py`, replace:
```python
SPAN = 10  # half steps from the first of the six samples of an interpolation to the last
```
with:
```python
SPAN = 10  # half steps from the first of the six samples of an interpolation to the last
CLASSES = ("universal", "table in n", "per site", "per site, Euler-Maclaurin", "folded")  # spec 9.3
```

In `src/openconv/diagnostics.py`, replace:
```python
    return worst / top if top > 0 else 0.0
```
with:
```python
    return worst / top if top > 0 else 0.0


def weight_class(group: Group) -> str:
    """The class of spec 9.3 whose weights a group of sites takes."""
    problem = group.problem
    if group.rows:
        return "table in n"
    if tables.folds(problem):
        return "folded"
    factors = (*problem.product, *problem.lifted)
    if any(f.lift for f in factors):
        return "per site, Euler-Maclaurin"
    if problem.kind == "universal":
        return "universal"
    if all(f.at.denominator <= DENOMINATOR for f in factors):
        return "table in n"
    return "per site"


class Clock:
    """The time of each step of a plan, from one reading of the clock to the next."""

    def __init__(self) -> None:
        self.times: dict[str, float] = {}
        self.last = time.perf_counter()

    def lap(self, step: str) -> None:
        now = time.perf_counter()
        self.times[step] = now - self.last
        self.last = now


@dataclass(frozen=True)
class Report:
    """What summary takes from the planner, which the plan lets go: the sites in each weight class, where the moments
    of their problems came from, and the plan timings (spec 13)."""

    classes: dict[str, int]
    origins: dict[str, int]
    timings: dict[str, float]


def report(sites: Sites, timings: dict[str, float]) -> Report:
    """The report of a plan: its sites by weight class, the origins of their moments, and the timings of its steps."""
    classes: Counter[str] = Counter()
    for group in sites.groups.values():
        classes[weight_class(group)] += len(group)
    origins = Counter(cache.origin(q.key) for q in sites.needed())
    return Report(dict(classes), dict(origins), timings)


def summary(
    head: str,
    backend: Dense | FMM,
    corrections: sparse.csr_array,
    mirror: sparse.csr_array | None,
    report: Report,
) -> str:
    """The text of conv.summary() (spec 13)."""
    if isinstance(backend, Dense):
        rows, cols = backend.matrix.shape
        t = f"T: dense, a {rows:,} x {cols:,} matrix, {size(held(backend))}"
    else:
        own = sum(len(o.a) for o in backend.own)
        t = f"T: FMM with p = {backend.p}, {backend.tree.depth} levels and {'shared' if backend.shared else 'per-pair'}"
        t += " operators" + (f", {own:,} far pairs at rates of their own" if own else "") + f", {size(held(backend))}"
    c = f"C: {corrections.nnz:,} entries, {size(held(corrections))}"
    if mirror is not None:
        c += f", and the map onto the full line, {size(held(mirror))}"
    lines = [head, t, c, "sites by weight class (spec 9.3):"]
    lines += [f"  {name:<28}{report.classes.get(name, 0):>12,}" for name in CLASSES]
    found = ", ".join(f"{report.origins.get(o, 0):,} {o}" for o in ("shipped", "cached", "computed"))
    lines.append(f"moments of {sum(report.origins.values()):,} problems: {found}")
    steps = ", ".join(f"{step} {seconds:.3g} s" for step, seconds in report.timings.items())
    lines.append(f"plan time {sum(report.timings.values()):.3g} s: {steps}")
    return "\n".join(lines)


def name(kernel: Kernel) -> str:
    """The kernel as summary names it."""
    if isinstance(kernel, Builtin):
        return kernel.name
    if isinstance(kernel, Fitted):
        return "a Fitted kernel"
    count = len(kernel.terms)
    return f"a declared kernel of {count} term{'s' if count > 1 else ''}"


def held(x: object, seen: set[int] | None = None) -> int:
    """The bytes of the arrays that x holds, each buffer once, however many views share it."""
    seen = set() if seen is None else seen
    while isinstance(x, np.ndarray) and isinstance(x.base, np.ndarray):
        x = x.base
    if id(x) in seen:
        return 0
    seen.add(id(x))
    if isinstance(x, np.ndarray):
        return x.nbytes
    if isinstance(x, sparse.sparray):
        parts = [getattr(x, a) for a in ("data", "indices", "indptr", "coords", "offsets") if hasattr(x, a)]
    elif isinstance(x, (list, tuple)):
        parts = list(x)
    elif isinstance(x, dict):
        parts = list(x.values())
    else:
        parts = list(vars(x).values()) if hasattr(x, "__dict__") else []
    return sum(held(y, seen) for y in parts)


def size(n: int) -> str:
    """A number of bytes as summary prints it."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= scale:
            return f"{n / scale:.3g} {unit}"
    return f"{n} bytes"
```

In `src/openconv/plan.py`, replace:
```python
        kernel, order, eps, data = options["kernel"], options["order"], options["eps"], options["data"]
        messages = diagnostics.resolution(kernel, grid)
```
with:
```python
        self._grid, self._theta, self._options = grid, theta, options
        kernel, order, eps, data = options["kernel"], options["order"], options["eps"], options["data"]
        messages = diagnostics.resolution(kernel, grid)
        clock = diagnostics.Clock()
```

In `src/openconv/plan.py`, replace:
```python
            kernel = fit
```
with:
```python
            kernel = fit
            clock.lap("fit")
```

In `src/openconv/plan.py`, replace:
```python
        rule = sites.rule()
```
with:
```python
        clock.lap("sites")
        rule = sites.rule()
        self._mirror = line.mirror
        self._corrections = rule.corrections if line.mirror is None else (rule.corrections @ line.mirror).tocsr()
        clock.lap("weights and C")
```

In `src/openconv/plan.py`, replace:
```python
        self._mirror = line.mirror
        self._corrections = rule.corrections if line.mirror is None else (rule.corrections @ line.mirror).tocsr()
        self._n = grid.n
        self.y = sites.y
```
with:
```python
        clock.lap("T")
        self._n = grid.n
        self.y = sites.y
        self._report = diagnostics.report(sites, clock.times)
```

In `src/openconv/plan.py`, replace:
```python
        return self._backend.apply(f if self._mirror is None else self._mirror @ f) + self._corrections @ f
```
with:
```python
        return self._backend.apply(f if self._mirror is None else self._mirror @ f) + self._corrections @ f

    def summary(self) -> str:
        """A text report of the plan: the backend, the memory of T and C, the sites in each weight class with where
        their moments came from, and the plan timings (spec Section 13)."""
        o = self._options
        head = (
            f"{diagnostics.name(o['kernel'])} on {self._grid!r}: order {o['order']}, output_shift {self._theta:g},"
            f" eps {o['eps']:.3g}, parity {o['parity']}, backend {o['backend']!r}"
        )
        for name in ("data", "result"):
            if o[name] is not None:
                head += f", {name} {o[name]!r}"
        return diagnostics.summary(head, self._backend, self._corrections, self._mirror, self._report)
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py tests/test_trapezoid.py tests/weights/test_rows.py`
Expected: `202 passed, 14 deselected in 545.74s (0:09:05)`.

- [ ] **Step 6: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1398 passed, 370 deselected in 1063.58s (0:17:43)`.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights/cache.py src/openconv/trapezoid.py src/openconv/diagnostics.py src/openconv/plan.py tests/conftest.py tests/test_diagnostics.py tests/test_trapezoid.py tests/weights/test_rows.py
git commit -q -m "feat(diagnostics): conv.summary() reports the plan" \
  -m "summary() names the kernel, the grid and the options, and reports the backend with the memory of T, the entries and the memory of C and of the map onto the full line, the sites in each weight class of spec 9.3, where the moments of their problems came from (shipped, cached or computed), and the time of each step of the plan." \
  -m "The moment cache keeps where the moments of each problem came from, and the fixture forget_moments empties the caches in memory for a test."
git log --oneline -1
```
Expected: `50 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 4: `conv.estimate_error(f)`

**Files:**
- Modify: `src/openconv/diagnostics.py` (new `Estimate` and `richardson`)
- Modify: `src/openconv/plan.py` (the coarse plans and their lock; new `Conv.estimate_error`, `Conv._estimators` and `Conv._plan_coarse`)
- Test: `tests/test_diagnostics.py` (twenty tests, references in closed form, and the moments they need in the module fixture)

**Interfaces:**
- Consumes, from M2a to M4h and Tasks 1 to 3:
  - `Conv.execute(f)`, `Conv.y`, `Conv._n` and `openconv.plan._samples(f)`, which reads `f` as float64 or complex128; `Conv._plan(grid, theta, options) -> list[str]` (Task 1), which plans on any grid with the options of the plan and returns its warnings of the steps, and the attributes `_grid`, `_theta` and `_options` that it sets (Task 3).
  - the grids of `openconv.grids`, frozen dataclasses with the fields `h` and `n`, whose start and map `dataclasses.replace(grid, h=..., n=...)` keeps.
  - `mirrors.start(grid) -> Fraction` (`openconv.parity`), 0 on a Log grid and on grids with $r = 0$ at their first node.
- Produces:
  - in `openconv.diagnostics`, `Estimate(y, error, order)`, a `NamedTuple` of arrays: the outputs of every fourth node, and the estimate and the observed order of each, of shape `(len(y),)` or `(len(y), m)` like the data; `richardson(fine, half, quarter, k, eps) -> tuple[np.ndarray, np.ndarray]`, the estimate and the observed order from the three transforms at the outputs they share.
  - in `openconv.plan.Conv`, `estimate_error(f) -> Estimate`, `_estimators() -> tuple[tuple[Conv, Conv, Conv], list[str]]` and `_plan_coarse()`, with the attributes `_coarse` and `_lock`, which `_plan` sets.

**Decisions.**
- The coarse plans (Spec changes for review, item 7). They take the leading $m = n - (n - 1) \bmod 4$ nodes, then every second and every fourth of them: `dataclasses.replace(grid, h=step * grid.h, n=(m - 1) // step + 1)` with the output shift $\theta/2$ and $\theta/4$. The outputs of the three plans then meet at $t_0 + (4j + \theta) h$, every fourth output. Where $m = n$ the plan itself serves for the first; otherwise a plan on the leading $m$ nodes costs about as much as the plan itself. Each coarse plan is a `Conv` made with `Conv.__new__` and `_plan`, with the options of the plan, so it takes the same kernel, order, `eps`, parity, backend and declarations.
- The rule. With $g_1$, $g_2$ and $g_4$ the three transforms at the shared outputs, $d_1 = \lvert g_1 - g_2 \rvert$ and $d_2 = \lvert g_2 - g_4 \rvert$. The observed order is $\log_2(d_2/d_1)$ where both differences pass the floor, and NaN elsewhere. If $g_h = g + C h^q$, then $d_1 = (2^q - 1) C h^q$, so the estimate is $d_1/(2^q - 1)$, with $q$ the order clipped to $[1, k + 2]$ and NaN read as $k + 2$. An order above $k + 2$ comes from differences that cancel by chance, and one below 1 from differences that do not shrink. The estimate is at least the floor.
- The floor (Review Focus 1). $\varepsilon \max \lvert g_1 \rvert$, the level the backend aims at, taken over the outputs of each column, so a data set of small values keeps the estimate it gets alone.
- Complex data (Review Focus 2). The differences are moduli, so $i f$ gets the estimate of $f$.
- The nodes it needs. Every fourth node must leave $k + 2$ nodes, the least that a plan of order $k$ takes, so $m \ge 4k + 5$; below it raises with both numbers. Where $m < n$ it says so with a warning at every call.
- Parity (Review Focus 4). The coarse plans take the parity of the plan. A grid that starts half a step from $r = 0$ would start a quarter step from it on every second node, where parity does not plan, so `estimate_error` raises there and names the grids it takes: those that start at $r = 0$, and Log grids.
- The warnings (Review Focus 3). The plan on every fourth node steps most, so its warnings of the steps hold those of the other two. `estimate_error` keeps them with the coarse plans and repeats them at every call, with a prefix that says why they matter here, so that every estimate they concern says so, not only the first, which built the plans. They take `stacklevel=2`, so they name the line that calls `estimate_error`. The support warning of Task 1 does not come again: the coarse grids keep the kind and the start of the grid.
- A coarse plan that raises. Its `ValueError` comes again with the grid it planned on, such as kernel 4 with $\kappa = 8$, whose terms grow past 100 times the kernel at the step of every fourth node.
- Threads (Review Focus 5). `_estimators` builds the coarse plans under a lock of the plan, once, and keeps them; threads that call `estimate_error` at once wait for them and share them. The coarse plans hold no state that `execute` changes, as the plan itself (Section 12).

- [ ] **Step 1: Write the failing tests**

In `tests/test_diagnostics.py`, replace:
```python
"""Diagnostics (spec Section 13): the warnings where the grid does not suit a kernel and conv.summary()."""

import warnings
```
with:
```python
"""Diagnostics (spec Section 13): the warnings where the grid does not suit a kernel, conv.summary() and
conv.estimate_error(f)."""

import math
import warnings
from concurrent.futures import ThreadPoolExecutor
```

In `tests/test_diagnostics.py`, replace:
```python
import pytest
```
with:
```python
import pytest
from scipy import special
```

In `tests/test_diagnostics.py`, replace:
```python
HALF = 1 / 32  # t0 of the Sinh grids of step 1/16 that start half a step from r = 0
```
with:
```python
HALF = 1 / 32  # t0 of the Sinh grids of step 1/16 that start half a step from r = 0
POINT = oc.Form(oc.power(0.5, at=0))  # the data sqrt(r) e^-r
```

In `tests/test_diagnostics.py`, replace:
```python
@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments that no table holds, computed in parallel: Conv computes what is missing one by one. Points near
    the axis have moments of their own, and so has each site of an Atomic grid."""
    plans = [
        *((kernel, NEAR) for kernel in AXIS),
        *((oc.kernels.multipole(10), MULTIPOLE["atomic"](h)) for h in (0.03, 0.0306)),
    ]
    prefetch([p for kernel, grid in plans for p in Sites(kernel, grid, order=6).needed()])
```
with:
```python
def gaussian_reference(y, sigma=0.5):
    """The integral of exp(-(y - r)^2 / (2 sigma^2) - r^2) over r from 0 to 3."""
    c, m = 1 + 1 / (2 * sigma**2), y / (1 + 2 * sigma**2)
    return (
        np.exp(-c * m * (y - m))
        * np.sqrt(np.pi / c)
        / 2
        * (special.erf(np.sqrt(c) * (3 - m)) + special.erf(np.sqrt(c) * m))
    )


ESTIMATES = {  # a built-in, its data and K f in closed form, on UNIFORM
    "gaussian": (oc.kernels.gaussian(0.5), lambda r: np.exp(-(r**2)), gaussian_reference),
    "causal_exponential": (
        oc.kernels.causal_exponential(0.5),
        lambda r: np.exp(-(r**2)),
        lambda y: np.exp(1 - 2 * y) * np.sqrt(np.pi) / 2 * (special.erf(y - 1) + special.erf(1)),
    ),
    "running_integral": (
        oc.kernels.running_integral(),
        lambda r: np.exp(-(r**2)),
        lambda y: np.sqrt(np.pi) / 2 * special.erf(y),
    ),
    "riesz": (
        oc.kernels.riesz(0.5),
        np.exp,
        lambda y: (
            np.exp(y)
            * (math.gamma(0.5) * special.gammainc(0.5, y) + 2 * np.sqrt(3 - y) * special.hyp1f1(0.5, 1.5, 3 - y))
        ),
    ),
    "riemann_liouville": (
        oc.kernels.riemann_liouville(0.5),
        np.exp,
        lambda y: np.exp(y) * special.gammainc(0.5, y),
    ),
    "logarithmic": (
        oc.kernels.logarithmic(),
        np.exp,
        lambda y: np.e**3 * np.log(3 - y) - np.exp(y) * special.expi(3 - y) - np.log(y) + np.exp(y) * special.expi(-y),
    ),
}


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments that no table holds, computed in parallel: Conv computes what is missing one by one. Free exponents
    and points near the axis have moments of their own, and so has each site of an Atomic grid. The plans of
    estimate_error on every second and every fourth node need no others."""
    plans = [
        *((ESTIMATES[name][0], UNIFORM, None) for name in ("riesz", "riemann_liouville")),
        (oc.kernels.running_integral(), UNIFORM, POINT),
        *((kernel, NEAR, None) for kernel in AXIS),
        *((oc.kernels.multipole(10), MULTIPOLE["atomic"](h), None) for h in (0.03, 0.0306)),
    ]
    prefetch([p for kernel, grid, data in plans for p in Sites(kernel, grid, order=6, data=data).needed()])
```

In `tests/test_diagnostics.py`, replace:
```python
    assert moments_line(oc.Conv(kernel, UNIFORM)) == "moments of 2 problems: 0 shipped, 2 cached, 0 computed"
```
with:
```python
    assert moments_line(oc.Conv(kernel, UNIFORM)) == "moments of 2 problems: 0 shipped, 2 cached, 0 computed"


@pytest.mark.parametrize("name", ESTIMATES)
def test_estimate_error_follows_the_true_error(name):
    kernel, data, reference = ESTIMATES[name]
    conv = oc.Conv(kernel, UNIFORM)
    estimate = conv.estimate_error(data(UNIFORM.r))
    inside = (estimate.y > 0) & (estimate.y < 3)
    true = np.abs(conv.execute(data(UNIFORM.r))[::4][inside] - reference(estimate.y[inside]))
    assert 0.5 < estimate.error[inside].max() / true.max() < 5


def test_estimate_error_follows_the_true_error_on_a_log_grid():
    conv = oc.Conv(oc.kernels.abel(), LOG)
    estimate = conv.estimate_error(np.exp(-(LOG.r**2)))
    top = LOG.r[-1]
    exact = np.sqrt(np.pi) * np.exp(-(estimate.y**2)) * special.erf(np.sqrt(top**2 - estimate.y**2))
    true = np.abs(conv.execute(np.exp(-(LOG.r**2)))[::4] - exact)
    assert 0.5 < estimate.error.max() / true.max() < 5


def test_a_missing_declaration_shows_as_a_low_order():
    """sqrt(r) e^-r has the power 1/2 at r = 0: undeclared, the order falls to about 1.5."""
    kernel, f = oc.kernels.running_integral(), np.exp(-UNIFORM.r)
    undeclared = oc.Conv(kernel, UNIFORM).estimate_error(np.sqrt(UNIFORM.r) * f)
    declared = oc.Conv(kernel, UNIFORM, data=POINT).estimate_error(f)
    assert np.nanmedian(undeclared.order) < 2
    assert np.nanmedian(declared.order) > 5


def test_estimate_error_uses_the_leading_nodes_with_n_minus_1_divisible_by_4():
    grid = oc.grids.Uniform(h=1 / 32, n=99)
    conv = oc.Conv(oc.kernels.running_integral(), grid)
    with pytest.warns(UserWarning, match="uses the first 97 of the 99 nodes"):
        estimate = conv.estimate_error(np.exp(-(grid.r**2)))
    assert np.array_equal(estimate.y, conv.y[:97:4])


def test_estimate_error_needs_k_plus_2_nodes_on_every_fourth():
    conv = oc.Conv(oc.kernels.running_integral(), oc.grids.Uniform(h=0.1, n=27))
    with pytest.raises(ValueError, match="needs n >= 29 nodes for order 6"):
        conv.estimate_error(np.ones(27))


def test_estimate_error_under_parity_needs_a_grid_from_r_0():
    grid = oc.grids.Uniform(h=1 / 16, n=49, start=1 / 32)
    conv = oc.Conv(oc.kernels.hilbert(), grid, output_shift=0.5, parity="odd")
    with pytest.raises(ValueError, match="under parity needs a grid that starts at r = 0, or a Log grid"):
        conv.estimate_error(grid.r)


def test_estimate_error_warns_where_every_fourth_node_does_not_resolve_the_kernel():
    grid = oc.grids.Uniform(h=1 / 16, n=97)
    conv = quiet(oc.kernels.gaussian(0.25), grid)
    for _ in range(2):  # each call, though the plans are kept
        with pytest.warns(UserWarning, match=r"every fourth node, .* gaussian\(0.25\) needs steps in r of at most"):
            conv.estimate_error(np.exp(-(grid.r**2)))


def test_the_warnings_of_estimate_error_name_the_line_that_calls_it():
    grid = oc.grids.Uniform(h=1 / 16, n=99)
    conv = quiet(oc.kernels.gaussian(0.25), grid)
    with pytest.warns(UserWarning, match="estimate_error") as record:
        conv.estimate_error(np.exp(-(grid.r**2)))
    assert len(record) == 2  # the first 97 nodes, and every fourth node, whose step exceeds sigma / 2
    assert {w.filename for w in record} == {__file__}


def test_estimate_error_takes_data_sets_in_columns():
    """Each column gets the estimate it gets alone, with the floor of its own largest output."""
    f = np.exp(-(UNIFORM.r**2))
    conv = oc.Conv(oc.kernels.running_integral(), UNIFORM)
    both = conv.estimate_error(np.stack([f, 1e-8 * f], axis=1))
    for column, scale in enumerate((1, 1e-8)):
        alone = conv.estimate_error(scale * f)
        np.testing.assert_allclose(both.error[:, column], alone.error, rtol=1e-3, atol=1e-12 * scale)


def test_estimate_error_takes_complex_data():
    f = np.exp(-(UNIFORM.r**2))
    conv = oc.Conv(oc.kernels.running_integral(), UNIFORM)
    real, imaginary = conv.estimate_error(f), conv.estimate_error(1j * f)
    np.testing.assert_allclose(imaginary.error, real.error, rtol=1e-3, atol=1e-12)


def test_estimate_error_follows_the_true_error_under_parity():
    """cos r is even about r = 0: kernel 5 takes it on the full line from -3, whose end sets the error."""
    conv = oc.Conv(oc.kernels.causal_exponential(0.5), UNIFORM, parity="even")
    estimate = conv.estimate_error(np.cos(UNIFORM.r))
    y = estimate.y
    exact = (2 * np.cos(y) + np.sin(y) - np.exp(-2 * y - 6) * (2 * np.cos(3) - np.sin(3))) / 5
    true = np.abs(conv.execute(np.cos(UNIFORM.r))[::4] - exact)
    assert 0.5 < estimate.error.max() / true.max() < 5


def test_threads_share_the_plans_of_estimate_error(monkeypatch):
    conv = oc.Conv(oc.kernels.running_integral(), UNIFORM)
    plans = []
    real = oc.Conv._plan  # noqa: SLF001

    def spy(self, *args):
        plans.append(args[0])
        return real(self, *args)

    monkeypatch.setattr(oc.Conv, "_plan", spy)
    with ThreadPoolExecutor(4) as pool:
        estimates = list(pool.map(conv.estimate_error, [np.exp(-(UNIFORM.r**2))] * 4))
    assert [g.n for g in plans] == [49, 25]
    assert all(np.array_equal(e.error, estimates[0].error) for e in estimates)


def test_estimate_error_keeps_its_plans(monkeypatch):
    conv = oc.Conv(oc.kernels.running_integral(), UNIFORM)
    plans = []
    real = oc.Conv._plan  # noqa: SLF001

    def spy(self, *args):
        plans.append(args[0])
        return real(self, *args)

    monkeypatch.setattr(oc.Conv, "_plan", spy)
    first = conv.estimate_error(np.exp(-(UNIFORM.r**2)))
    second = conv.estimate_error(np.exp(-(UNIFORM.r**2)))
    assert [g.n for g in plans] == [49, 25]
    assert np.array_equal(first.error, second.error)


def test_estimate_error_checks_the_shape_of_f():
    conv = oc.Conv(oc.kernels.running_integral(), UNIFORM)
    with pytest.raises(ValueError, match=r"f must have shape \(n,\) or \(n, m\) with n = 97"):
        conv.estimate_error(np.ones(96))


def test_estimate_error_names_the_coarse_plan_that_raises():
    """Kernel 4's terms grow past 100 times the kernel at the step of every fourth node."""
    conv = oc.Conv(oc.kernels.exponential(8.0), UNIFORM)
    with pytest.raises(ValueError, match="estimate_error could not plan on every fourth node: "):
        conv.estimate_error(np.ones(97))
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py -k "estimate or declaration"`
Expected: `20 failed, 26 deselected in 23.83s`, each with `AttributeError: 'Conv' object has no attribute 'estimate_error'`; in the three tests that expect a warning, pytest adds `Failed: DID NOT WARN`.

- [ ] **Step 3: Estimate from three transforms**

In `src/openconv/diagnostics.py`, replace:
```python
"""Diagnostics (spec Section 13): the warnings where a grid does not suit a kernel and the report of summary."""
```
with:
```python
"""Diagnostics (spec Section 13): the warnings where a grid does not suit a kernel, the report of summary and the
error estimate of estimate_error."""
```

In `src/openconv/diagnostics.py`, replace:
```python
from typing import TYPE_CHECKING, cast
```
with:
```python
from typing import TYPE_CHECKING, NamedTuple, cast
```

In `src/openconv/diagnostics.py`, replace:
```python
    return f"{n} bytes"
```
with:
```python
    return f"{n} bytes"


class Estimate(NamedTuple):
    """The error of every fourth output and its observed order, from reruns on every second and every fourth node."""

    y: np.ndarray
    error: np.ndarray
    order: np.ndarray


def richardson(
    fine: np.ndarray,
    half: np.ndarray,
    quarter: np.ndarray,
    k: int,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The error of the outputs fine and their observed order, from the same outputs on every second and every fourth
    node: the order q from the ratio of the differences, clipped to [1, k + 2], and errors of at least eps max |g|."""
    d1, d2 = np.abs(fine - half), np.abs(half - quarter)
    floor = eps * np.max(np.abs(fine), axis=0)  # rounding: the level the backend aims at
    with np.errstate(divide="ignore", invalid="ignore"):
        order = np.where((d1 > floor) & (d2 > floor), np.log2(d2 / d1), np.nan)
    q = np.clip(np.nan_to_num(order, nan=k + 2), 1, k + 2)
    return np.maximum(d1 / (2**q - 1), floor), order
```

In `src/openconv/plan.py`, replace:
```python
import numbers
```
with:
```python
import dataclasses
import numbers
import threading
```

In `src/openconv/plan.py`, replace:
```python
from openconv.checks import as_float, count, real
```
with:
```python
from openconv.checks import as_float, count, real
from openconv.diagnostics import Estimate
```

In `src/openconv/plan.py`, replace:
```python
        self._grid, self._theta, self._options = grid, theta, options
```
with:
```python
        self._grid, self._theta, self._options = grid, theta, options
        self._coarse, self._lock = None, threading.Lock()
```

In `src/openconv/plan.py`, replace:
```python
        return diagnostics.summary(head, self._backend, self._corrections, self._mirror, self._report)
```
with:
```python
        return diagnostics.summary(head, self._backend, self._corrections, self._mirror, self._report)

    def estimate_error(self, f: ArrayLike) -> Estimate:
        """The error of every fourth output and its observed order, from the transform on every second and every
        fourth node with the output shifts theta/2 and theta/4, whose outputs coincide with these (spec Section 13).
        """
        f = _samples(f)
        if f.ndim not in (1, 2) or f.shape[0] != self._n:
            raise ValueError(f"f must have shape (n,) or (n, m) with n = {self._n}, got shape {f.shape}")
        (fine, half, quarter), messages = self._estimators()
        m = self._n - (self._n - 1) % 4
        if m < self._n:
            warnings.warn(
                f"estimate_error uses the first {m} of the {self._n} nodes, since it needs n - 1 divisible by 4",
                stacklevel=2,
            )
        for message in messages:
            warnings.warn(
                f"estimate_error plans on every fourth node, so its estimate needs that grid to resolve the kernel"
                f" too: {message}",
                stacklevel=2,
            )
        g1, g2, g4 = fine.execute(f[:m])[::4], half.execute(f[:m:2])[::2], quarter.execute(f[:m:4])
        error, order = diagnostics.richardson(g1, g2, g4, self._options["order"], self._options["eps"])
        return Estimate(fine.y[::4], error, order)

    def _estimators(self) -> tuple[tuple[Conv, Conv, Conv], list[str]]:
        """The plans on the leading n - 1 divisible by 4 nodes, on every second and on every fourth of them, and the
        warnings of the last."""
        with self._lock:
            if self._coarse is None:
                self._coarse = self._plan_coarse()
            return self._coarse

    def _plan_coarse(self) -> tuple[tuple[Conv, Conv, Conv], list[str]]:
        grid, k, theta = self._grid, self._options["order"], self._theta
        m = grid.n - (grid.n - 1) % 4
        if m < 4 * k + 5:
            raise ValueError(
                f"estimate_error needs n >= {4 * k + 5} nodes for order {k}, so that every fourth node leaves"
                f" {k + 2}, but the grid has {m} nodes with n - 1 divisible by 4",
            )
        if self._options["parity"] is not None and mirrors.start(grid) != 0:
            raise ValueError(
                "estimate_error under parity needs a grid that starts at r = 0, or a Log grid: on every second node"
                " a grid that starts half a step from r = 0 starts a quarter step from it",
            )
        plans, messages = [], []
        for step, nodes in ((1, f"the first {m} nodes"), (2, "every second node"), (4, "every fourth node")):
            if step == 1 and m == grid.n:
                plans.append(self)
                continue
            plan = Conv.__new__(Conv)
            coarse = dataclasses.replace(grid, h=step * grid.h, n=(m - 1) // step + 1)
            try:
                messages = plan._plan(coarse, theta / step, self._options)  # noqa: SLF001
            except ValueError as err:
                raise ValueError(f"estimate_error could not plan on {nodes}: {err}") from err
            plans.append(plan)
        return (plans[0], plans[1], plans[2]), messages
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py`
Expected: `46 passed in 24.61s`.

- [ ] **Step 5: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1418 passed, 370 deselected in 1432.77s (0:23:52)`.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/diagnostics.py src/openconv/plan.py tests/test_diagnostics.py
git commit -q -m "feat(diagnostics): conv.estimate_error(f) compares the transform on every second and every fourth node" \
  -m "estimate_error plans on every second and every fourth node with the output shifts theta/2 and theta/4, and returns at every fourth output the observed order log2(d2/d1) and the estimate d1/(2^q - 1), with q the order clipped to [1, k + 2], and at least eps times the largest output of each data set. It uses the leading nodes with n - 1 divisible by 4 and says so, raises below 4k + 5 nodes and under parity on a grid that starts half a step from r = 0, and repeats the warnings of its coarse plans at every call. It builds the coarse plans once, under a lock, and keeps them."
git log --oneline -1
```
Expected: `50 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

- [ ] **Step 7: Take one floor for all data sets, to see the test catch it**

Run:
```bash
sed -i 's/np.max(np.abs(fine), axis=0)/np.max(np.abs(fine))/' src/openconv/diagnostics.py
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py -k columns
git restore src/openconv/diagnostics.py
git status --short
```
Expected: `src/openconv/diagnostics.py | 2 +-`, then `1 failed, 45 deselected in 13.33s`: `test_estimate_error_takes_data_sets_in_columns` fails with `Mismatched elements: 25 / 25 (100%)`: the small column takes the floor of the large one, `1.967775605175886e-15` where it gets `1.9677756051758855e-23` alone. `git status --short` then prints nothing.

- [ ] **Step 8: Drop the imaginary part of the data, to see the test catch it**

Run:
```bash
sed -i '/def estimate_error/,/def _estimators/s/f = _samples(f)/f = np.real(_samples(f))/' src/openconv/plan.py
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py -k complex
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 +-`, then `1 failed, 45 deselected in 13.67s`: `test_estimate_error_takes_complex_data` fails with `Mismatched elements: 24 / 25 (96%)`: without its imaginary part, $i f$ is 0 and gets the estimate `0.0` where $f$ gets `3.4795932393844803e-11`. `git status --short` then prints nothing.

- [ ] **Step 9: Let the warnings of `estimate_error` name the planner, to see the test catch it**

Run:
```bash
sed -i '/def estimate_error/,/def _estimators/s/stacklevel=2,/stacklevel=1,/' src/openconv/plan.py
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py -k name_the_line_that_calls
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 4 ++--`, then `1 failed, 45 deselected in 13.48s`: `test_the_warnings_of_estimate_error_name_the_line_that_calls_it` fails with `Extra items in the left set:` and the path of `src/openconv/plan.py`. `git status --short` then prints nothing.

- [ ] **Step 10: Plan the coarse grids without the parity, to see the test catch it**

Run:
```bash
sed -i 's|plan._plan(coarse, theta / step, self._options)|plan._plan(coarse, theta / step, {**self._options, "parity": None})|' src/openconv/plan.py
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py -k "true_error_under_parity"
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 +-`, then `1 failed, 45 deselected in 18.67s`: `test_estimate_error_follows_the_true_error_under_parity` fails with `assert (np.float64(0.3123392569500473) / np.float64(3.0432767417210016e-11)) < 5`: without the parity the coarse plans compute another transform, and the estimate reaches 0.31 where the error stays below `3.1e-11`. `git status --short` then prints nothing.

- [ ] **Step 11: Build the coarse plans without the lock, to see the test catch it**

Run:
```bash
sed -i 's/        with self._lock:/        if True:/' src/openconv/plan.py
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py -k threads
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 +-`, then `1 failed, 45 deselected` in 10 to 25 s: `test_threads_share_the_plans_of_estimate_error` fails with `assert [49, 49, 49, 49, 25, 25, ...] == [49, 25]`, since each thread plans the coarse grids. The order of the sizes can change from run to run; in four runs the test failed each time. `git status --short` then prints nothing.

---

### Task 5: The minor items of M4d to M4h

**Files:**
- Modify: `src/openconv/trapezoid.py` (new `Sites.end_hint`, which `Sites.skips` calls)
- Modify: `src/openconv/kernels/builtin.py` (the moduli of `thin_disc`)
- Modify: `src/openconv/backends/fmm.py` (the comment of `POINTS`)
- Modify: `src/openconv/weights/shipped.py` (the docstring of `problems`)
- Test: `tests/test_parity.py`, `tests/test_builtins_radial.py` (one test each); `tests/test_fmm.py` (`mostly_own`, and `"gaussian-sinh"` in `FIRST`); `tests/weights/test_shipped.py` (65 nodes, one warning for a damaged archive, finite moments)

**Interfaces:**
- Consumes, from M4a to M4h:
  - in `openconv.trapezoid.Sites`, `first`, the node of the first output, above 0 only on the full line of parity; `other`, the output shift that hints suggest; and in `skips` the hint where a principal value meets a grid end. `Place.sigma` is the point as a complex number, at the far end $R$ + 0j.
  - `openconv.kernels.thin_disc()`, whose terms are the logged term and the rest, and `Term.coefficient_at(y, r)`.
  - in `tests/test_fmm.py`, `random_points`, `gauss`, `smooth_toeplitz`, the grids `UNIFORM` and `SINH`, and `FIRST`, the plans of `test_outputs_from_a_later_node_meet_criterion_4`; `FMM.far` and `FMM.own`, one entry per level with the boxes `a` of its pairs.
  - in `tests/weights/test_shipped.py`, `ABEL`, `compute`, `moments` and the damages of `DAMAGE`; `shipped.problems(n, h)`; `cache.packaged`, a `functools.cache` function that warns where it cannot read the archive.
- Produces:
  - `Sites.end_hint(place) -> str`, the hint where a principal value meets a grid end.

**Decisions.**
- The zeros at both ends (Global Constraints, Errors). Spec 13: on the full line of parity, a principal value at the far end with $\theta = 0$ needs the other shift or the zeros of the data at both ends. The data form on the full line is even or odd (spec 7), so the hint names a zero at $R$ and its mirror at $-R$, with the value of $R$ = `grid.r[-1]`. Without parity the hint stays as it is.
- The thin disc. Kernel 20 forms $4 r y / s^2$, $s = r + y$, as $4 (r/s)(y/s)$, whose factors stay at most 1, so its terms stay finite where $r y$ leaves the floats, as at $(10^{155}, 2 \cdot 10^{155})$, $(1, 10^{300})$ and $(10^{-300}, 10^{-290})$. The test checks there that the logged coefficient depends on $y/r$ alone, to $10^{-14}$, and that the rest stays finite.
- The FMM. `test_far_pairs_keep_clear_of_the_curves` pins that pairs at rates of their own outnumber the other far pairs for the narrow Gaussian of width 0.02 only. `FIRST` gains the Gaussian on a Sinh grid, whose pairs take rates of their own, with outputs from a later node. The comment of `POINTS` states what a batch holds: up to about 5 times as many doubles, 42 MB, besides two arrays the size of the data.
- The shipped moments (Spec changes for review, items 10 and 11). The docstring of `shipped.problems` names the bound of 65 nodes, and the test of the sizes that need no other problems adds 65 nodes. The process reads the archive once, so a damaged archive warns once: the test empties the memory of moments and reads again with warnings as errors. `test_the_shipped_moments_are_finite` reads every value of the archive in the default run.
- The new tests of the FMM and of the shipped moments pass before Step 3, since they pin what M4g and M4h built.

- [ ] **Step 1: Write the tests**

In `tests/test_parity.py`, replace:
```python
    assert relative(conv.execute(data(sign, g.r)), exact) < 1e-5
```
with:
```python
    assert relative(conv.execute(data(sign, g.r)), exact) < 1e-5


def test_the_full_line_names_the_zeros_at_both_ends_where_its_principal_value_meets_the_far_end():
    """With theta = 0 the last output lies on the far end R, where the principal value has one side only; the data form
    on the full line must be even or odd, so the zeros lie at both ends (spec 13)."""
    with pytest.raises(
        ValueError,
        match=(
            r"diverges at y = 3: .* moves the outputs off the grid ends, or, if the data vanish at both ends, zeros"
            r" such as data=oc\.Form\(oc\.power\(1, at=R\), oc\.power\(1, at=-R\)\) with R = grid\.r\[-1\] = 3 make it"
            r" converge$"
        ),
    ):
        oc.Conv(oc.kernels.hilbert(), oc.grids.Uniform(h=1 / 16, n=49), parity="odd")
```

In `tests/test_builtins_radial.py`, replace:
```python
    assert abs(kernel.by_terms(y, r) / exact - 1) < 1e-12


```
with:
```python
    assert abs(kernel.by_terms(y, r) / exact - 1) < 1e-12


@pytest.mark.parametrize(("y", "r"), [(1e155, 2e155), (1.0, 1e300), (1e-300, 1e-290)])
def test_thin_disc_holds_its_terms_where_r_y_leaves_the_floats(y, r):
    """The coefficient of kernel 20 depends on y / r alone, and its rest stays finite: 4 r y would overflow or
    underflow."""
    logged, rest = oc.kernels.thin_disc().terms
    y, r = np.array([y]), np.array([r])
    assert logged.coefficient_at(y, r) == pytest.approx(logged.coefficient_at(y / r, np.ones(1)), rel=1e-14)
    assert np.isfinite(rest.coefficient_at(y, r)).all()


```

In `tests/test_fmm.py`, replace:
```python
    "points",
    [
        random_points(gauss(0.3), curves=(lambda s: s + 0.3 + 0j,)),
        smooth_toeplitz(),
        random_points(gauss(0.02), curves=(lambda s: s + 0.3 + 0j,)),
```
with:
```python
    ("points", "mostly_own"),
    [
        (random_points(gauss(0.3), curves=(lambda s: s + 0.3 + 0j,)), False),
        (smooth_toeplitz(), False),
        (random_points(gauss(0.02), curves=(lambda s: s + 0.3 + 0j,)), True),
```

In `tests/test_fmm.py`, replace:
```python
def test_far_pairs_keep_clear_of_the_curves(points):
```
with:
```python
def test_far_pairs_keep_clear_of_the_curves(points, mostly_own):
```

In `tests/test_fmm.py`, replace:
```python
        assert np.all((ca + w + 0.3 < cb - w / 2) | (ca - w + 0.3 > cb + w / 2))
    assert sum(len(far.a) for far in fmm.far) > 0
```
with:
```python
        assert np.all((ca + w + 0.3 < cb - w / 2) | (ca - w + 0.3 > cb + w / 2))
    far, own = (sum(len(x.a) for x in pairs) for pairs in (fmm.far, fmm.own))
    assert far > 0
    assert (own > far) == mostly_own
```

In `tests/test_fmm.py`, replace:
```python
FIRST = {
    "gaussian": (builtin.gaussian(0.05), UNIFORM, 0.25),
```
with:
```python
FIRST = {
    "gaussian": (builtin.gaussian(0.05), UNIFORM, 0.25),
    "gaussian-sinh": (builtin.gaussian(0.05), SINH, 0.25),  # pairs with rates of their own
```

In `tests/weights/test_shipped.py`, replace:
```python
"""The moments that ship with the package (spec Section 9.5): what they hold, how they load, and their values."""

```
with:
```python
"""The moments that ship with the package (spec Section 9.5): what they hold, how they load, and their values."""

import warnings
```

In `tests/weights/test_shipped.py`, replace:
```python
@pytest.mark.parametrize(("n", "h"), [(97, 1 / 16), (161, 1 / 128), (641, 1 / 32)])
```
with:
```python
@pytest.mark.parametrize(("n", "h"), [(65, 1 / 4), (97, 1 / 16), (161, 1 / 128), (641, 1 / 32)])
```

In `tests/weights/test_shipped.py`, replace:
```python
def test_a_package_without_its_moments_computes_them(tmp_path, monkeypatch, damage):
```
with:
```python
def test_a_package_without_its_moments_computes_them(tmp_path, monkeypatch, damage):
    """It warns once (spec 13): the process reads the archive once, at the first moments it needs."""
    want = compute(ABEL)
```

In `tests/weights/test_shipped.py`, replace:
```python
            assert moments(ABEL) == compute(ABEL)
    finally:
        cache.packaged.cache_clear()
```
with:
```python
            assert moments(ABEL) == want
        monkeypatch.setattr(cache, "_MEMO", {})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert moments(ABEL) == want
    finally:
        cache.packaged.cache_clear()


def test_the_shipped_moments_are_finite():
    """The slow job alone computes them afresh: here every value of the archive is a finite number."""
    values = [float(s) for found in cache.packaged().values() for s in found]
    assert np.all(np.isfinite(values))
```

- [ ] **Step 2: Run them to see the hint and the thin disc fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_parity.py tests/test_builtins_radial.py tests/test_fmm.py tests/weights/test_shipped.py`
Expected: `4 failed, 296 passed, 127 deselected, 6 warnings in 448.87s (0:07:28)`: `test_the_full_line_names_the_zeros_at_both_ends_where_its_principal_value_meets_the_far_end` with `Regex pattern did not match.`, since the message ends with the output shift; and the three cases of `test_thin_disc_holds_its_terms_where_r_y_leaves_the_floats`, whose logged coefficient comes out `nan`, `-inf` and `nan`, with `RuntimeWarning: overflow encountered in multiply` among the warnings. The new tests of `tests/test_fmm.py` and `tests/weights/test_shipped.py` pass.

- [ ] **Step 3: Name the zeros at both ends, keep the moduli in the floats, and state the bounds**

In `src/openconv/trapezoid.py`, replace:
```python
                hint = (
                    ": a principal value needs both sides of its point, and an output_shift such as"
                    f" output_shift={self.other} moves the outputs off the grid ends"
                )
```
with:
```python
                hint = self.end_hint(place)
```

In `src/openconv/trapezoid.py`, replace:
```python
            )
        return False
```
with:
```python
            )
        return False

    def end_hint(self, place: Place) -> str:
        """The hint where a principal value meets a grid end: the other shift, and on the full line of parity, whose
        data form must be even or odd, also the zeros of the data at both ends (spec 7)."""
        hint = (
            ": a principal value needs both sides of its point, and an output_shift such as"
            f" output_shift={self.other} moves the outputs off the grid ends"
        )
        if self.first:
            hint += (
                ", or, if the data vanish at both ends, zeros such as data=oc.Form(oc.power(1, at=R),"
                f" oc.power(1, at=-R)) with R = grid.r[-1] = {place.sigma.real:.6g} make it converge"
            )
        return hint
```

In `src/openconv/kernels/builtin.py`, replace:
```python
        return ((r - y) / s) ** 2, 4 * r * y / s**2
```
with:
```python
        return ((r - y) / s) ** 2, 4 * (r / s) * (y / s)
```

In `src/openconv/backends/fmm.py`, replace:
```python
POINTS = 2**20  # points times columns times pairs per batch of pairs that take their own rates
```
with:
```python
# points times columns times pairs per batch of pairs that take their own rates: a batch holds up to about 5 times
# as many doubles at once, 42 MB, besides two arrays the size of the data
POINTS = 2**20
```

In `src/openconv/weights/shipped.py`, replace:
```python
    Other sizes and steps need no others."""
```
with:
```python
    Other steps need no others, nor other sizes from 65 nodes on: on smaller grids kernel 17 has problems at its far
    end whose point at -y lies within STEPS, which differ with n and are computed at first use."""
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_parity.py tests/test_builtins_radial.py tests/test_fmm.py tests/weights/test_shipped.py`
Expected: `300 passed, 127 deselected in 307.50s (0:05:07)`.

- [ ] **Step 5: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1425 passed, 370 deselected in 1464.69s (0:24:24)`.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/trapezoid.py src/openconv/kernels/builtin.py src/openconv/backends/fmm.py src/openconv/weights/shipped.py tests/test_parity.py tests/test_builtins_radial.py tests/test_fmm.py tests/weights/test_shipped.py
git commit -q -m "fix: name the zeros at both ends on the full line, and keep the moduli of the thin disc in the floats" \
  -m "On the full line of parity, where a principal value meets the far end with theta = 0, the error also names the zeros of the data at both ends, with R (spec 13). The thin disc forms 4 r y / (r + y)^2 as 4 (r / s) (y / s), which neither overflows nor underflows where r y leaves the floats." \
  -m "The tests pin that most far pairs of a narrow Gaussian take rates of their own, run the first outputs of a Gaussian on a Sinh grid, check that every shipped moment is finite and that a package without its moments warns once, and add grids of 65 nodes to those that need no other problems. The comments state the batch memory of POINTS and the sizes below 65 nodes that need problems of their own."
git log --oneline -1
```
Expected: `50 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 6: Measure, and amend the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 5.1, 6.2, 6.3, 6.5, 10, 11, 12, 13, 14 and 17)

**Interfaces:**
- Consumes: the code of Tasks 1 to 5.
  - `oc.Conv(kernel, grid, order=..., output_shift=..., eps=..., backend=..., data=...)` and the built-ins of `oc.kernels`, whose plans warn past the bounds of Task 1.
  - From Task 2, `diagnostics.interpolation(panels, step)`, and `openconv.plan._fit(kernel, grid, theta, order, eps, *, folded)`, whose first term holds the panels in `coefficient.panels`.
  - From Task 3, `diagnostics.held(x)`, and `Conv._backend`, an `FMM` with `close`.
  - From Task 4, `Conv.estimate_error(f)`, an `Estimate` with `y`, `error` and `order`.
  - From the tests, with `PYTHONPATH=tests`: in `test_builtins`, `CASES`, each with `kernel`, `data`, `reference` and `thetas`, and `L`; in `test_builtins_radial`, `CASES`, each with `kernel`, `zero`, `rest`, `reference(y, a, b)`, `steps` and `thetas`, `GRIDS`, `declared(case, grid)`, `errors(case, grid, h, k, theta)`, the largest errors near the grid start, near its end and away from both, `multipole_case(n, steps, tolerances)` and `screened_case(n, kappa, steps, tolerances)`; in `test_fmm`, `EPS`, `MACHINE`, `NONE`, `gauss(width)` and `random_points(kernel, n=...)`. From M3, `openconv.backends.Points`, `Layout` and `openconv.backends.fmm.FMM`.
- Produces: the spec as the user approved it with this plan (see Spec changes for review).

**Decisions.**
- The spec edits come last, so they record what Tasks 1 to 5 built and measured. The numbers in the Spec changes for review come from this plan's scratch run of the same scripts.
- Each script goes into a temporary file and runs from there. `cache.START` is forkserver, whose processes import the main module by its path, and a script piped to `python -` has none, so `prefetch` could not compute in parallel from it. Each run takes a fresh `OPENCONV_CACHE_DIR`, so a first plan finds only the moments that the package ships.
- The scripts take their cases from the tests, so they measure the plans that the tests run, and they silence the warnings of the plans past a bound.
- Step 1 gives the errors of item 4: within 0.5 of a grid end for kernels 1, 4 and 5, relative to $K f$ or to $h \sum \lvert K f \rvert$ (criterion 2), and near the grid end for kernels 18 and 19, as M4d measured them (Section 13). Step 2 gives the measure and the errors of item 6, Step 3 those of item 7, where the arguments `2 10` add the orders 2 and 10 on the Uniform grid, and Step 4 the memory of item 8.

- [ ] **Step 1: Measure the errors at the bounds of the warnings**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/bounds.py" <<'EOF'
"""The errors near the grid ends at k = 6 at the bounds of the warnings and past them (spec Section 13): kernels 1, 4
and 5 on Uniform [0, 3] with h = 1/16 and f = exp(-r^2), and kernels 18 and 19 on the grids of their tests."""

import re
import warnings

import mpmath as mp
import numpy as np
import test_builtins_radial as radial

import openconv as oc

L, H = 3, 1 / 16


def gaussian(sigma):
    def reference(y):
        c, m = 1 + 1 / (2 * sigma**2), y / (1 + 2 * sigma**2)
        return (
            mp.exp(-c * m * (y - m)) * mp.sqrt(mp.pi / c) / 2 * (mp.erf(mp.sqrt(c) * (L - m)) + mp.erf(mp.sqrt(c) * m))
        )

    return oc.kernels.gaussian(sigma), reference


def exponential(kappa):
    def reference(y):
        below = mp.exp(-kappa * y) * (mp.erfc(kappa / 2 - y) - mp.erfc(kappa / 2))
        above = mp.exp(kappa * y) * (mp.erfc(y + kappa / 2) - mp.erfc(L + kappa / 2))
        return mp.sqrt(mp.pi) / 2 * mp.exp(kappa**2 / 4) * (below + above)

    return oc.kernels.exponential(kappa), reference


def causal_exponential(tau):
    def reference(y):
        s = 1 / (2 * tau)
        return mp.exp(s**2 - y / tau) * mp.sqrt(mp.pi) / 2 * (mp.erf(y - s) + mp.erf(s))

    return oc.kernels.causal_exponential(tau), reference


UNIFORM = {  # a built-in and its K f in mpmath, from the ratio of h to its length scale, and the ratios
    "gaussian, h / sigma": (lambda x: gaussian(H / x), (0.5, 0.75)),
    "exponential, kappa h": (lambda x: exponential(x / H), (0.5, 0.75, 1.0)),
    "causal_exponential, h / tau": (lambda x: causal_exponential(H / x), (0.5, 0.75)),
}


def near_ends(kernel, reference, theta):
    """The largest error within 0.5 of a grid end, relative to K f or to the sum of |K f| (criterion 2)."""
    grid = oc.grids.Uniform(h=H, n=round(L / H) + 1)
    try:
        conv = oc.Conv(kernel, grid, output_shift=theta)
    except ValueError as err:
        return f"raises, the terms reach {re.search(r'reach (\S+) times', str(err)).group(1)} times the kernel"
    inside = (conv.y > 0) & (conv.y < L)
    y, f = conv.y[inside], np.exp(-(grid.r**2))
    with mp.workdps(30):
        exact = np.array([float(reference(mp.mpf(v))) for v in y])
    size = H * np.abs(kernel(y[:, None], grid.r[None, :]) * f).sum(axis=1)
    error = np.abs(conv.execute(f)[inside] - exact) / np.maximum(np.abs(exact), size)
    return f"{error[(y <= 0.5) | (y >= L - 0.5)].max():.1e}"


def main() -> None:
    warnings.simplefilter("ignore")  # the plans past the bounds warn
    for name, (make, ratios) in UNIFORM.items():
        for ratio in ratios:
            kernel, reference = make(ratio)
            got = [near_ends(kernel, reference, theta) for theta in (0, 0.5)]
            print(f"{name} = {ratio}: {got[0]} with theta = 0, {got[1]} with theta = 1/2", flush=True)
    for grid in ("log", "atomic", "atomic_half"):
        for l in (5, 10, 20):  # noqa: E741
            case = radial.multipole_case(l, {}, {})
            got = [radial.errors(case, grid, lh / l, 6, 0.0)[1] for lh in (0.31, 0.62)]
            print(f"multipole({l}) on {grid}, l h = 0.31 and 0.62: {got[0]:.1e} and {got[1]:.1e}", flush=True)
    for grid in ("atomic", "log"):
        make, _ = radial.GRIDS[grid]
        for kappa in (10, 20, 40):
            reach = kappa * np.max(np.diff(make(H).r))
            error = radial.errors(radial.screened_case(0, kappa, {}, {}), grid, H, 6, 0.0)[1]
            print(f"screened_multipole(0, {kappa}) on {grid}, kappa dr = {reach:.2f}: {error:.1e}", flush=True)
        case = radial.screened_case(5, 1.0, {}, {})
        got = [radial.errors(case, grid, lh / 5, 6, 0.0)[1] for lh in (0.31, 0.62)]
        print(f"screened_multipole(5, 1) on {grid}, l h = 0.31 and 0.62: {got[0]:.1e} and {got[1]:.1e}", flush=True)


if __name__ == "__main__":
    main()
EOF
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 env PYTHONPATH=tests OPENCONV_CACHE_DIR="$tmp/cache" uv run python "$tmp/bounds.py"
rm -rf "$tmp"
```
Expected: after about 10 min:
```text
gaussian, h / sigma = 0.5: 4.5e-04 with theta = 0, 4.5e-04 with theta = 1/2
gaussian, h / sigma = 0.75: 4.5e-03 with theta = 0, 4.7e-03 with theta = 1/2
exponential, kappa h = 0.5: 8.3e-04 with theta = 0, 1.4e-03 with theta = 1/2
exponential, kappa h = 0.75: 1.2e-02 with theta = 0, 2.5e-02 with theta = 1/2
exponential, kappa h = 1.0: raises, the terms reach 148 times the kernel with theta = 0, raises, the terms reach 148 times the kernel with theta = 1/2
causal_exponential, h / tau = 0.5: 2.3e-04 with theta = 0, 1.9e-04 with theta = 1/2
causal_exponential, h / tau = 0.75: 6.5e-03 with theta = 0, 6.2e-03 with theta = 1/2
multipole(5) on log, l h = 0.31 and 0.62: 1.7e-04 and 7.7e-03
multipole(10) on log, l h = 0.31 and 0.62: 1.3e-04 and 4.9e-03
multipole(20) on log, l h = 0.31 and 0.62: 1.0e-04 and 3.8e-03
multipole(5) on atomic, l h = 0.31 and 0.62: 4.1e-05 and 1.7e-03
multipole(10) on atomic, l h = 0.31 and 0.62: 3.7e-05 and 1.3e-03
multipole(20) on atomic, l h = 0.31 and 0.62: 3.1e-05 and 1.1e-03
multipole(5) on atomic_half, l h = 0.31 and 0.62: 1.6e-04 and 9.0e-03
multipole(10) on atomic_half, l h = 0.31 and 0.62: 1.3e-04 and 5.2e-03
multipole(20) on atomic_half, l h = 0.31 and 0.62: 1.1e-04 and 4.1e-03
screened_multipole(0, 10) on atomic, kappa dr = 0.48: 5.3e-05
screened_multipole(0, 20) on atomic, kappa dr = 0.96: 1.3e-03
screened_multipole(0, 40) on atomic, kappa dr = 1.93: 2.3e+00
screened_multipole(5, 1) on atomic, l h = 0.31 and 0.62: 4.3e-05 and 1.7e-03
screened_multipole(0, 10) on log, kappa dr = 0.48: 6.5e-05
screened_multipole(0, 20) on log, kappa dr = 0.97: 1.5e-03
screened_multipole(0, 40) on log, kappa dr = 1.94: 2.4e+00
screened_multipole(5, 1) on log, l h = 0.31 and 0.62: 1.7e-04 and 8.0e-03
```

- [ ] **Step 2: Measure the Fitted warning against the errors**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/fitted.py" <<'EOF'
"""The measure of the Fitted warning against the errors of Fitted Gaussians at k = 6 on Uniform [0, 3] with h = 1/16
and f = exp(-r^2) (spec Section 13)."""

import warnings

import mpmath as mp
import numpy as np

import openconv as oc
from openconv import diagnostics
from openconv.plan import _fit
from openconv.trapezoid import EPS

L, H = 3, 1 / 16
GRID = oc.grids.Uniform(h=H, n=round(L / H) + 1)
CASES = {  # the width sigma of s and its centre
    "a Gaussian with h / sigma = 0.5": (2 * H, 0.0),
    "a Gaussian with h / sigma = 0.55": (H / 0.55, 0.0),
    "a Gaussian bump at x = 1 with sigma = 3 h": (3 * H, 1.0),
}


def gaussian(sigma, centre):
    return lambda x: np.exp(-((x - centre) ** 2) / (2 * sigma**2))


def reference(y, sigma, centre):
    """The integral of exp(-(y - centre - r)^2 / (2 sigma^2) - r^2) over r from 0 to L."""
    y -= centre
    c, m = 1 + 1 / (2 * sigma**2), y / (1 + 2 * sigma**2)
    return mp.exp(-c * m * (y - m)) * mp.sqrt(mp.pi / c) / 2 * (mp.erf(mp.sqrt(c) * (L - m)) + mp.erf(mp.sqrt(c) * m))


def errors(sigma, centre, theta):
    """The largest errors within 0.5 of y = 0, within 0.5 of y = 3 and between, relative to K f or to h sum |K f|."""
    s = gaussian(sigma, centre)
    conv = oc.Conv(oc.kernels.Fitted(s, difference=True), GRID, output_shift=theta)
    inside = conv.y <= L
    y, f = conv.y[inside], np.exp(-(GRID.r**2))
    with mp.workdps(30):
        exact = np.array([float(reference(mp.mpf(v), sigma, centre)) for v in y])
    size = H * np.abs(s(y[:, None] - GRID.r[None, :]) * f).sum(axis=1)
    error = np.abs(conv.execute(f)[inside] - exact) / np.maximum(np.abs(exact), size)
    return error[y <= 0.5].max(), error[y >= L - 0.5].max(), error[(y > 0.5) & (y < L - 0.5)].max()


def main() -> None:
    warnings.simplefilter("ignore")  # the plans past the bound warn
    for name, (sigma, centre) in CASES.items():
        fit = _fit(oc.kernels.Fitted(gaussian(sigma, centre), difference=True), GRID, 0.0, 6, EPS, folded=False)
        measure = diagnostics.interpolation(fit.terms[0].coefficient.panels, H)
        for theta in (0.0, 0.5):
            start, end, between = errors(sigma, centre, theta)
            print(
                f"{name}, theta = {theta}: measure {measure:.2g}, errors {start:.1e} near y = 0, {end:.1e} near y = 3,"
                f" {between:.1e} between",
                flush=True,
            )


if __name__ == "__main__":
    main()
EOF
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 env PYTHONPATH=tests OPENCONV_CACHE_DIR="$tmp/cache" uv run python "$tmp/fitted.py"
rm -rf "$tmp"
```
Expected: in a few seconds, six lines:
```text
a Gaussian with h / sigma = 0.5, theta = 0.0: measure 0.00088, errors 4.8e-04 near y = 0, 4.3e-04 near y = 3, 1.2e-05 between
a Gaussian with h / sigma = 0.5, theta = 0.5: measure 0.00088, errors 4.3e-04 near y = 0, 4.5e-04 near y = 3, 3.8e-05 between
a Gaussian with h / sigma = 0.55, theta = 0.0: measure 0.0015, errors 8.8e-04 near y = 0, 8.1e-04 near y = 3, 1.6e-05 between
a Gaussian with h / sigma = 0.55, theta = 0.5: measure 0.0015, errors 7.3e-04 near y = 0, 6.8e-04 near y = 3, 1.9e-05 between
a Gaussian bump at x = 1 with sigma = 3 h, theta = 0.0: measure 8.9e-05, errors 1.0e-02 near y = 0, 1.6e-08 near y = 3, 1.7e-04 between
a Gaussian bump at x = 1 with sigma = 3 h, theta = 0.5: measure 8.9e-05, errors 8.8e-03 near y = 0, 8.4e-09 near y = 3, 1.8e-04 between
```

- [ ] **Step 3: Compare the estimates with the true errors**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/estimate.py" <<'EOF'
"""estimate_error against the true error at k = 6 (spec Section 13): kernels 1 and 4 to 10 on Uniform [0, 3] with
h = 1/32, the running integral of sqrt(r) e^-r with and without its point at 0 declared, and kernels 16 to 20 on the
grids of their tests."""

import dataclasses
import sys
import warnings

import mpmath as mp
import numpy as np
import test_builtins
import test_builtins_radial as radial

import openconv as oc

UNIFORM = oc.grids.Uniform(h=1 / 32, n=97)
NAMES = ("gaussian", "exponential", "causal_exponential", "running_integral", "riesz", "riemann_liouville")
NAMES += ("logarithmic", "hilbert")


def compare(name, conv, f, reference, inside):
    """The median of estimate over error, the largest estimate over the largest error, the outputs whose estimate
    falls below half their error, and the median observed order. An error below the rounding of K f counts as that
    rounding."""
    estimate = conv.estimate_error(f)
    keep = inside(estimate.y)
    y, error = estimate.y[keep], estimate.error[keep]
    with mp.workdps(30):
        exact = np.array([float(reference(mp.mpf(v))) for v in y])
    true = np.abs(conv.execute(f)[::4][keep] - exact)
    ratio = error / np.maximum(true, np.finfo(float).eps * np.abs(exact) + np.finfo(float).tiny)
    print(
        f"{name}: median {np.median(ratio):.2f}, largest {error.max() / true.max():.2f}, below half"
        f" {np.sum(error < true / 2)} of {keep.sum()}, order {np.nanmedian(estimate.order[keep]):.2f}",
        flush=True,
    )


def uniform(k):
    for theta in (0.0, 0.5):
        for name in NAMES:
            case = test_builtins.CASES[name]
            if theta in case.thetas:
                conv = oc.Conv(case.kernel, UNIFORM, order=k, output_shift=theta)
                compare(f"{name}, k = {k}, theta = {theta}", conv, case.data(UNIFORM.r), case.reference, interior)
        for form in (None, oc.Form(oc.power(0.5, at=0))):
            conv = oc.Conv(oc.kernels.running_integral(), UNIFORM, order=k, output_shift=theta, data=form)
            f = np.exp(-UNIFORM.r) * (np.sqrt(UNIFORM.r) if form is None else 1)
            name = f"sqrt(r) e^-r {'undeclared' if form is None else 'declared'}, k = {k}, theta = {theta}"
            compare(name, conv, f, lambda y: mp.gammainc(1.5, 0, y), interior)


def interior(y):
    return (y > 0) & (y < test_builtins.L)


def main() -> None:
    warnings.simplefilter("ignore")  # every fourth node of the Gaussian's grid does not resolve it
    for k in (6, *map(int, sys.argv[1:])):
        uniform(k)
    for name, case in radial.CASES.items():
        grid_name = next(iter(case.steps))  # the natural grid
        make, _ = radial.GRIDS[grid_name]
        grid = make(case.steps[grid_name][6])
        grid = dataclasses.replace(grid, n=grid.n - (grid.n - 1) % 4)
        form = radial.declared(case, grid_name)
        f = case.rest(grid.r) if form else grid.r**case.zero * case.rest(grid.r)
        a, b = mp.mpf(grid.r[0]), mp.mpf(grid.r[-1])
        for theta in case.thetas:
            conv = oc.Conv(case.kernel, grid, output_shift=theta, data=form)
            label = f"{name} on {grid_name}, n = {grid.n}, theta = {theta}"
            compare(label, conv, f, lambda y, a=a, b=b, case=case: case.reference(y, a, b), lambda y, b=b: y <= b)


if __name__ == "__main__":
    main()
EOF
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 env PYTHONPATH=tests OPENCONV_CACHE_DIR="$tmp/cache" uv run python "$tmp/estimate.py" 2 10
rm -rf "$tmp"
```
Expected: after about 17 min:
```text
gaussian, k = 6, theta = 0.0: median 1.62, largest 2.55, below half 5 of 23, order 7.45
exponential, k = 6, theta = 0.0: median 1.11, largest 1.48, below half 1 of 23, order 6.97
causal_exponential, k = 6, theta = 0.0: median 1.16, largest 0.93, below half 0 of 23, order 6.89
running_integral, k = 6, theta = 0.0: median 1.50, largest 1.43, below half 0 of 23, order 6.26
riesz, k = 6, theta = 0.0: median 1.06, largest 0.88, below half 0 of 23, order 6.86
riemann_liouville, k = 6, theta = 0.0: median 1.02, largest 0.94, below half 1 of 23, order 6.43
logarithmic, k = 6, theta = 0.0: median 1.07, largest 0.93, below half 0 of 23, order 6.80
sqrt(r) e^-r undeclared, k = 6, theta = 0.0: median 0.99, largest 1.05, below half 0 of 23, order 1.52
sqrt(r) e^-r declared, k = 6, theta = 0.0: median 1.16, largest 2.02, below half 0 of 23, order 7.47
gaussian, k = 6, theta = 0.5: median 1.52, largest 19.84, below half 4 of 24, order 7.37
exponential, k = 6, theta = 0.5: median 1.13, largest 1.43, below half 1 of 24, order 6.94
causal_exponential, k = 6, theta = 0.5: median 1.19, largest 1.47, below half 0 of 24, order 6.87
running_integral, k = 6, theta = 0.5: median 1.51, largest 1.65, below half 0 of 24, order 6.26
riesz, k = 6, theta = 0.5: median 0.51, largest 1.08, below half 12 of 24, order 8.09
riemann_liouville, k = 6, theta = 0.5: median 0.18, largest 0.50, below half 19 of 24, order 8.25
logarithmic, k = 6, theta = 0.5: median 1.10, largest 0.76, below half 1 of 24, order 6.72
hilbert, k = 6, theta = 0.5: median 11.57, largest 7.92, below half 1 of 24, order 6.64
sqrt(r) e^-r undeclared, k = 6, theta = 0.5: median 0.99, largest 0.99, below half 0 of 24, order 1.52
sqrt(r) e^-r declared, k = 6, theta = 0.5: median 1.42, largest 1.54, below half 0 of 24, order 7.29
gaussian, k = 2, theta = 0.0: median 0.94, largest 0.99, below half 0 of 23, order 3.17
exponential, k = 2, theta = 0.0: median 1.18, largest 0.81, below half 0 of 23, order 2.66
causal_exponential, k = 2, theta = 0.0: median 1.01, largest 0.99, below half 0 of 23, order 2.99
running_integral, k = 2, theta = 0.0: median 1.01, largest 1.01, below half 0 of 23, order 2.99
riesz, k = 2, theta = 0.0: median 1.11, largest 0.78, below half 7 of 23, order 3.50
riemann_liouville, k = 2, theta = 0.0: median 0.99, largest 0.99, below half 0 of 23, order 2.52
logarithmic, k = 2, theta = 0.0: median 1.02, largest 1.02, below half 0 of 23, order 2.96
sqrt(r) e^-r undeclared, k = 2, theta = 0.0: median 0.97, largest 1.02, below half 0 of 23, order 1.54
sqrt(r) e^-r declared, k = 2, theta = 0.0: median 1.11, largest 1.08, below half 4 of 23, order 2.70
gaussian, k = 2, theta = 0.5: median 0.94, largest 1.01, below half 1 of 24, order 3.16
exponential, k = 2, theta = 0.5: median 0.94, largest 1.17, below half 0 of 24, order 3.86
causal_exponential, k = 2, theta = 0.5: median 2.64, largest 2.36, below half 2 of 24, order 3.45
running_integral, k = 2, theta = 0.5: median 0.89, largest 2.37, below half 5 of 24, order 3.13
riesz, k = 2, theta = 0.5: median 0.85, largest 1.76, below half 4 of 24, order 2.51
riemann_liouville, k = 2, theta = 0.5: median 0.72, largest 9.92, below half 0 of 24, order 4.38
logarithmic, k = 2, theta = 0.5: median 0.17, largest 2.06, below half 17 of 24, order 4.70
hilbert, k = 2, theta = 0.5: median 205.02, largest 643.15, below half 0 of 24, order 3.57
sqrt(r) e^-r undeclared, k = 2, theta = 0.5: median 0.98, largest 1.08, below half 0 of 24, order 1.54
sqrt(r) e^-r declared, k = 2, theta = 0.5: median 2.64, largest 7.26, below half 0 of 24, order 3.46
gaussian, k = 10, theta = 0.0: median 1.39, largest 4.23, below half 7 of 23, order 11.04
exponential, k = 10, theta = 0.0: median 2.81, largest 4.52, below half 0 of 23, order 9.98
causal_exponential, k = 10, theta = 0.0: median 2.50, largest 1.99, below half 0 of 23, order 10.36
running_integral, k = 10, theta = 0.0: median 0.49, largest 0.48, below half 20 of 23, order 11.56
riesz, k = 10, theta = 0.0: median 14.46, largest 13.83, below half 0 of 23, order nan
riemann_liouville, k = 10, theta = 0.0: median 48.19, largest 24.75, below half 0 of 23, order nan
logarithmic, k = 10, theta = 0.0: median 21.99, largest 13.18, below half 0 of 23, order nan
sqrt(r) e^-r undeclared, k = 10, theta = 0.0: median 0.99, largest 1.00, below half 0 of 23, order 1.51
sqrt(r) e^-r declared, k = 10, theta = 0.0: median 14.60, largest 15.75, below half 0 of 23, order nan
gaussian, k = 10, theta = 0.5: median 1.44, largest 3.54, below half 7 of 24, order 11.02
exponential, k = 10, theta = 0.5: median 2.74, largest 4.97, below half 0 of 24, order 9.98
causal_exponential, k = 10, theta = 0.5: median 2.64, largest 3.09, below half 0 of 24, order 10.35
running_integral, k = 10, theta = 0.5: median 0.49, largest 0.48, below half 20 of 24, order 11.56
riesz, k = 10, theta = 0.5: median 16.48, largest 13.85, below half 0 of 24, order nan
riemann_liouville, k = 10, theta = 0.5: median 45.56, largest 11.07, below half 0 of 24, order nan
logarithmic, k = 10, theta = 0.5: median 20.58, largest 13.18, below half 0 of 24, order nan
hilbert, k = 10, theta = 0.5: median 51.55, largest 9.70, below half 0 of 24, order nan
sqrt(r) e^-r undeclared, k = 10, theta = 0.5: median 0.99, largest 1.01, below half 0 of 24, order 1.51
sqrt(r) e^-r declared, k = 10, theta = 0.5: median 14.99, largest 15.75, below half 0 of 24, order nan
stieltjes on log, n = 129, theta = 0.0: median 1.53, largest 2.05, below half 0 of 33, order 6.13
stieltjes on log, n = 129, theta = 0.5: median 1.53, largest 1.87, below half 0 of 32, order 6.14
kramers_kronig on log, n = 257, theta = 0.5: median 1.16, largest 16.13, below half 2 of 64, order 6.62
multipole-0 on log, n = 257, theta = 0.0: median 1.79, largest 3.34, below half 1 of 65, order 5.71
multipole-0 on log, n = 257, theta = 0.5: median 1.79, largest 3.81, below half 0 of 64, order 5.71
multipole-2 on log, n = 257, theta = 0.0: median 1.80, largest 0.26, below half 6 of 65, order 5.71
multipole-2 on log, n = 257, theta = 0.5: median 1.75, largest 5.28, below half 2 of 64, order 5.98
screened-0 on atomic, n = 141, theta = 0.0: median 1.80, largest 1.98, below half 0 of 36, order 5.87
screened-0 on atomic, n = 141, theta = 0.5: median 1.83, largest 1.99, below half 0 of 35, order 5.83
screened-1 on atomic, n = 141, theta = 0.0: median 1.49, largest 5.40, below half 1 of 36, order 6.20
screened-1 on atomic, n = 141, theta = 0.5: median 1.48, largest 24.45, below half 3 of 35, order 6.23
thin_disc on log, n = 65, theta = 0.0: median 1.32, largest 1.34, below half 0 of 17, order 6.18
thin_disc on log, n = 65, theta = 0.5: median 1.32, largest 1.10, below half 0 of 16, order 6.19
```

- [ ] **Step 4: Measure the FMM memory of narrow Gaussians**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/memory.py" <<'EOF'
"""Bytes per point of the FMM for narrow Gaussians at N = 10^4 (spec Section 11): on a Sinh grid through Conv, on a
layout with an operator per pair, and on random points, which have no layout."""

import warnings

import numpy as np
from test_fmm import EPS, MACHINE, NONE, gauss, random_points

import openconv as oc
from openconv.backends import Layout, Points
from openconv.backends.fmm import FMM
from openconv.diagnostics import held

N = 10_000


def largest(sizes, n):
    """The most bytes per point, where they occur, and the share of the near field."""
    width, (total, near) = max(sizes.items(), key=lambda item: item[1][0])
    return f"up to {total / n / 1e3:.1f} kB per point at {width}, {near / total:.0%} of it near"


def main() -> None:
    warnings.simplefilter("ignore")  # the narrow Gaussians are not resolved by the grid
    for name, eps, n in (("u", MACHINE, 10_240), ("the default eps", EPS, 9728)):
        grid, sizes = oc.grids.Sinh(r0=0.01, h=8 / N, n=N), {}
        for sigma in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3):
            fmm = oc.Conv(oc.kernels.gaussian(sigma), grid, eps=eps, backend="fmm")._backend  # noqa: SLF001
            sizes[f"sigma {sigma}"] = held(fmm), held(fmm.close)
        print(f"Sinh grid at {name}: {largest(sizes, N)}", flush=True)
        h, i, sizes = 1 / n, np.arange(n), {}
        for steps in (8, 12, 16, 20, 24):
            points = Points(i * h, i * h, np.full(n, h), gauss(steps * h), NONE, layout=Layout(0.0, h, 0.0))
            fmm = FMM(points, eps)
            sizes[f"width {steps} steps"] = held(fmm), held(fmm.close)
        print(f"layout at {name}: {largest(sizes, n)}", flush=True)
        sizes = {}
        for width in (0.002, 0.0025, 0.003, 0.004, 0.005):
            fmm = FMM(random_points(gauss(width), n=N), eps)
            sizes[f"width {width}"] = held(fmm), held(fmm.close)
        print(f"random points at {name}: {largest(sizes, N)}", flush=True)


if __name__ == "__main__":
    main()
EOF
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 env PYTHONPATH=tests OPENCONV_CACHE_DIR="$tmp/cache" uv run python "$tmp/memory.py"
rm -rf "$tmp"
```
Expected: after about a minute:
```text
Sinh grid at u: up to 10.4 kB per point at sigma 0.1, 91% of it near
layout at u: up to 9.6 kB per point at width 16 steps, 94% of it near
random points at u: up to 27.8 kB per point at width 0.004, 97% of it near
Sinh grid at the default eps: up to 5.8 kB per point at sigma 0.05, 56% of it near
layout at the default eps: up to 9.7 kB per point at width 16 steps, 95% of it near
random points at the default eps: up to 17.2 kB per point at width 0.0025, 93% of it near
```

- [ ] **Step 5: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| `plan` | `Conv`: checks, takes parity, applies forms, maps points to $t$, calls the rule and the backend | all of the above |
| `backends` | apply $T$ from kernel values in $t$ at given points with quadrature weights: dense, FMM, FFT (comparison) | NumPy, SciPy |
| `diagnostics` | `summary`, `estimate_error` | `plan` |
```
with:
```markdown
| `plan` | `Conv`: checks, takes parity, applies forms, maps points to $t$, calls the rule, the backend and the diagnostics | the other units |
| `backends` | apply $T$ from kernel values in $t$ at given points with quadrature weights: dense, FMM, FFT (comparison) | NumPy, SciPy |
| `diagnostics` | the warnings of Section 13, the text of `summary` and the estimate of `estimate_error`, which `Conv` calls | `grids`, `kernels`, `parity`, `trapezoid`, `weights`, `backends` |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
3. **Terms near the points.** The terms add up to the kernel near every declared point. When they hold only near the points, pass `value`. An example is $A \log \lvert r - y \rvert + B$ with $A$ and $B$ from series that converge only near $y$. The rule takes the terms one by one wherever a site holds a point of the kernel, and the planner checks there that they add up to `value` (Section 13). Grid ends and data points hold the kernel's real points other than kinks at every distance (Section 9.1). So until they can leave far points in $u$ and take `value` (M4, Section 17), the terms must also add up to `value` on their stencils.
```
with:
```markdown
3. **Terms near the points.** The terms add up to the kernel near every declared point. When they hold only near the points, pass `value`. An example is $A \log \lvert r - y \rvert + B$ with $A$ and $B$ from series that converge only near $y$. The rule takes the terms one by one wherever a site holds a point of the kernel, and the planner checks there that they add up to `value` (Section 13). Grid ends and data points hold the kernel's real points other than kinks at every distance (Section 9.1). So until they can leave far points in $u$ and take `value` (M5, Section 17), the terms must also add up to `value` on their stencils.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **What the fit raises for** (Section 13). A panel that is not resolved at $1/1024$ of the smallest grid step raises, naming the point. Such a jump or kink of $s$ is a point the rule does not correct (rule 1 of Section 6.2), so it is declared as a factor, or the kernel with `Kernel` and `Term`. Features narrower than a step that the panels resolve pass, and a warning where the grid does not resolve $s$ comes with the other warnings of M4. The panels halve down to $1/1024$ of the smallest step and the check across $0$ to the smallest step, so a kink that they resolve there passes, and so does `tail` on a smooth $s$: on graded grids, whose smallest step lies far below the others, and at a `tol` of $10^{-8}$ and above, such an $s$ gives errors up to $3 \times 10^{-4}$, without an error or a warning (M4e review). The fit also raises where $s$ is not smooth across $0$, where the black box is not finite or returns complex values or another shape, past $10^6$ panels, and where steps of the grid round to $0$ in float64, since the panels take their scale from the smallest step.
```
with:
```markdown
- **What the fit raises for** (Section 13). A panel that is not resolved at $1/1024$ of the smallest grid step raises, naming the point. Such a jump or kink of $s$ is a point the rule does not correct (rule 1 of Section 6.2), so it is declared as a factor, or the kernel with `Kernel` and `Term`. Features narrower than a step that the panels resolve pass, with a warning where the grid does not resolve $s$ (Section 13). The panels halve down to $1/1024$ of the smallest step and the check across $0$ to the smallest step, so a kink that they resolve there passes, and so does `tail` on a smooth $s$: on graded grids, whose smallest step lies far below the others, and at a `tol` of $10^{-8}$ and above, such an $s$ gives errors up to $3 \times 10^{-4}$, without an error or a warning (M4e review). The fit also raises where $s$ is not smooth across $0$, where the black box is not finite or returns complex values or another shape, past $10^6$ panels, and where steps of the grid round to $0$ in float64, since the panels take their scale from the smallest step.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Grids.** Each built-in lists the grids it supports, and the accuracy tests cover exactly those. The natural grid is the grid of its default test and its example. Kernels 2 and 3 support Uniform, Sinh, Log and Atomic grids, the Sinh and Atomic grids also from half a step (Section 7). Kernels 12 to 15 support Log grids, and Atomic and Uniform grids from $r = 0$ and from half a step (check N). They do not support Sinh grids in v1: near the far end of a Sinh grid their orders at $k = 6$ scatter below $k$, also where $-y$ is left in the coefficient, and the cause is open (Section 18). Kernels 16, 18 and 19 support Log grids, and Atomic grids from $r = 0$ and from half a step. Kernel 17 supports Log grids, Uniform grids from $r = 0$, and Sinh grids from $r = 0$ and from half a step, all with $\theta = \tfrac12$ (Section 13). Kernel 20 supports Log grids only: its coefficient behaves like $r \log r$ at $r = 0$, so it is not smooth at the start of the other grids (rule 4 of Section 6.2). Kernels 17 and 20 do not support Atomic grids in v1 (math item 4). Under parity (Section 7) each built-in plans on the grids it supports that parity allows, with these exceptions. Kernels 16 and 17 raise: the full line holds their point $-y$, and the fold mirrors it onto $y$, where the integral diverges. Kernel 20 raises, since its coefficient has no value at $r < 0$. Kernels 12 to 15 lie on $r > y$, and parity leaves them as they are. Kernels 18 and 19 take their formulas at $r < 0$ with $r_< = r$, so at $y = 0$ the inner piece at $r < 0$, $r^l / 0^{l + 1}$, has no value, and the planner suggests an output shift. Under the fold the inner piece and its image cancel for odd $l$ with even data and for even $l$ with odd data, and the planner raises (Section 13). So does kernel 4 with odd data where the outputs come near $r = 0$, since its image cancels it there (Section 7).
- **Declarations.** Check K (math item 1) fixed them. Kernel 4 is declared as a kink (rule 5): the terms $\cosh(\kappa (r - y))$ and $-\sinh(\kappa (r - y))/(r - y)$ times `power(1, at=y)`, and `value` for the kernel. The kink gives order $k + 2$ away from grid ends, where two pieces would give $k + 1$; grid ends give $k + 1$ at every output. The terms grow like $e^{\kappa \lvert r - y \rvert}$ and cancel, so the rule takes them only near the kink: at $\kappa = 10$ on $[0, 3]$ with $h = 1/64$ the largest error is $1.4 \times 10^{-7}$, against $0.31$ from the terms alone. Near grid ends the terms grow to about $e^{(k - 1) \kappa h}$ times the kernel on the stencils. At $k = 6$ and $h = 1/64$ the end outputs have errors of $3.1 \times 10^{-4}$ at $\kappa h = 1/2$ and $7.7 \times 10^{-2}$ at $\kappa h = 1$, against $1.3 \times 10^{-5}$ and $1.6 \times 10^{-4}$ inside. Past a growth of about 150 the ends lose to order 0, so the planner raises past 100 (Section 13). Kernel 11 is kernel 10 on a grid from $-1$ to $1$. With a data point other than at the right grid end and $\theta > 0$, the point of the last output of kernels 10 and 11 lies past the grid end, on a side that the data point sums over, so the right grid end guards it (Section 9.1). With $\theta = 0$ that output lies on the grid end and diverges (Section 13). Kernels 18 and 19 are declared as two pieces with their own support: the piece for $r < y$ declares the zero $r^l$ at $r = 0$ for $l \ge 1$, odd for odd $l$, since parity takes the formulas at $r < 0$, where $r_< = r$ (Section 7), and the piece for $r > y$ the pole $r^{-(l + 1)}$ there. Left in $u$, the zero drops kernel 18's order near the start of an Atomic grid at $k = 6$ to $4.64$ at $l = 4$ and $3.52$ to $3.58$ at $l = 6$ (M4d). Kernels 7, 9 and 10 are declared by their factor at $y$. Kernel 16 declares its pole at $-y$, and kernel 17 its principal value at $y$, its pole at $-y$ and the zero of $r$ at $r = 0$. Kernel 20 is two terms in closed form: $\log \lvert r - y \rvert$ times $-8r K(m_1)/(\pi (r + y))$ with $m_1 = ((r - y)/(r + y))^2$, and a rest that is smooth at $y$, with `value` for the kernel. Its terms grow with $\lvert \log r \rvert$ and cancel, so units in which the grid ends near $r = 1$ keep them small: on a Log grid from $10^{-6}$ to $10^6$ with $h = 1/8$ they reach 116 times `value`, past the limit of Section 13, and from $10^{-12}$ to $1$ at most 16 times. On a Log grid the point $-y$ lies at $t = s + \mathrm{i}\pi$, far from the axis: kernel 17 declares it, and kernel 20, which supports Log grids only, does not. Kernels 12 and 15 declare the zero of $2r$ at $r = 0$, as the hand-made Abel kernel of Section 5.3 does, and kernel 14 declares its pole there for $n \ge 2$. Left in $u$, the zero costs kernel 12 up to half an order near the axis of an Atomic grid, and the pole drops kernel 14's order there to about 1 (check N). At $y = 0$ the kernel is $2 T_n(0)$, yet the exponents at $r = 0$ add up to $-n$. For odd $n$ the coefficient is zero there. For even $n \ge 2$ the term $2 T_n(0)\, r/\sqrt{r^2 - y^2}$ (kernel 12 times $T_n(0)$) splits off, so the rest is zero there too. The planner leaves out a term whose coefficient is zero on its range (Section 10). On grids that start at $r = 0$ or half a step from it, a zero of the data at $r = 0$ is declared as a data form, such as `power(3, at=0)` for `cormack(3)` and `power(1, at=0)` for kernel 16 with the data $r e^{-r}$ (Section 8). Undeclared, kernel 13 diverges at $y = 0$ with $\theta = 0$, and near the grid start at $k = 6$ `cormack(3)` drops from order $6.65$ to $4.24$ at $\theta = \tfrac12$ and to $5.33$ at $\theta = 0$ (M4c). On the Atomic and Uniform grids from half a step it drops to $4.29$ and $3.99$, and kernel 16 at $k = 2$ to $1.66$ to $1.90$ on the Atomic grid from half a step (M4d).
- **Shipped tables.** Built-ins ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ at the default order $k = 6$ (Section 9.5): those of every row and of every other problem of kernels 1, 4 to 6, 9 to 13, 16, 17 and 20 whose points all lie on the axis within 64 steps of its site, 964 problems. At other orders a first plan computes the problems of sites after earlier sites, whose stencils are part of the problem (Section 9.1): 63 of kernel 17 at every order, and 4 of kernel 4 from $k = 7$ on. A problem whose points lie farther away, rows aside, belongs to one output and is computed at first use: on Uniform and Sinh grids kernel 17 keeps up to two per output, at its grid ends and where a site holds both $y$ and $-y$, so that a first plan on a Sinh grid of 161 nodes computes 289 problems in 75 s (M4h). Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), those of the powers at $r = 0$ whose exponents depend on $n$ or $l$ (14, 18, 19), and those of the complex points (2, 3). On Uniform grids these are one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ at the complex site, and one set per gap at the grid ends less than 12 steps from the pair. Grid ends farther away fold the series of the pair and need no moments (Section 9.3). On mapped grids the pair moves with the output, so there they are one set per output at the complex site and at each range end that holds the pair without folding it (Sections 9.3 and 9.5).
```
with:
```markdown
- **Grids.** Each built-in lists the grids it supports, and the accuracy tests cover exactly those. On another grid it plans, and warns that its accuracy there is not known (Section 13). The natural grid is the grid of its default test and its example. Kernels 1 and 4 to 11 support Uniform grids. Kernels 2 and 3 support Uniform and Sinh grids from any start, such as lines with $r = 0$ in their middle, Log grids, and Atomic grids from $r = 0$ and from half a step (Section 7). Kernels 12 to 15 support Log grids, and Atomic and Uniform grids from $r = 0$ and from half a step (check N). They do not support Sinh grids in v1: near the far end of a Sinh grid their orders at $k = 6$ scatter below $k$, also where $-y$ is left in the coefficient, and the cause is open (Section 18). Kernels 16, 18 and 19 support Log grids, and Atomic grids from $r = 0$ and from half a step. Kernel 17 supports Log grids, Uniform grids from $r = 0$, and Sinh grids from $r = 0$ and from half a step, all with $\theta = \tfrac12$ (Section 13). Kernel 20 supports Log grids only: its coefficient behaves like $r \log r$ at $r = 0$, so it is not smooth at the start of the other grids (rule 4 of Section 6.2). Kernels 17 and 20 do not support Atomic grids in v1 (math item 4). Kernels 5 and 10 support further grids under parity, which their parity tests cover (Section 14): the fold on Log grids and on Atomic grids from $r = 0$ and from half a step, and for kernel 10 also the full line on Sinh grids from $r = 0$ and from half a step. No built-in supports Mapped grids. Under parity (Section 7) each built-in plans on the grids it supports that parity allows, with these exceptions. Kernels 16 and 17 raise: the full line holds their point $-y$, and the fold mirrors it onto $y$, where the integral diverges. Kernel 20 raises, since its coefficient has no value at $r < 0$. Kernels 12 to 15 lie on $r > y$, and parity leaves them as they are. Kernels 18 and 19 take their formulas at $r < 0$ with $r_< = r$, so at $y = 0$ the inner piece at $r < 0$, $r^l / 0^{l + 1}$, has no value, and the planner suggests an output shift. Under the fold the inner piece and its image cancel for odd $l$ with even data and for even $l$ with odd data, and the planner raises (Section 13). So does kernel 4 with odd data where the outputs come near $r = 0$, since its image cancels it there (Section 7).
- **Declarations.** Check K (math item 1) fixed them. Kernel 4 is declared as a kink (rule 5): the terms $\cosh(\kappa (r - y))$ and $-\sinh(\kappa (r - y))/(r - y)$ times `power(1, at=y)`, and `value` for the kernel. The kink gives order $k + 2$ away from grid ends, where two pieces would give $k + 1$; grid ends give $k + 1$ at every output. The terms grow like $e^{\kappa \lvert r - y \rvert}$ and cancel, so the rule takes them only near the kink: at $\kappa = 10$ on $[0, 3]$ with $h = 1/64$ the largest error is $1.4 \times 10^{-7}$, against $0.31$ from the terms alone. Near grid ends the terms grow to about $e^{(k - 1) \kappa h}$ times the kernel on the stencils. At $k = 6$ and $h = 1/64$ the end outputs have errors of $3.1 \times 10^{-4}$ at $\kappa h = 1/2$ and $7.7 \times 10^{-2}$ at $\kappa h = 1$, against $1.3 \times 10^{-5}$ and $1.6 \times 10^{-4}$ inside. Past a growth of about 150 the ends lose to order 0, so the planner raises past 100 (Section 13). Kernel 11 is kernel 10 on a grid from $-1$ to $1$. With a data point other than at the right grid end and $\theta > 0$, the point of the last output of kernels 10 and 11 lies past the grid end, on a side that the data point sums over, so the right grid end guards it (Section 9.1). With $\theta = 0$ that output lies on the grid end and diverges (Section 13). Kernels 18 and 19 are declared as two pieces with their own support: the piece for $r < y$ declares the zero $r^l$ at $r = 0$ for $l \ge 1$, odd for odd $l$, since parity takes the formulas at $r < 0$, where $r_< = r$ (Section 7), and the piece for $r > y$ the pole $r^{-(l + 1)}$ there. Left in $u$, the zero drops kernel 18's order near the start of an Atomic grid at $k = 6$ to $4.64$ at $l = 4$ and $3.52$ to $3.58$ at $l = 6$ (M4d). Kernels 7, 9 and 10 are declared by their factor at $y$. Kernel 16 declares its pole at $-y$, and kernel 17 its principal value at $y$, its pole at $-y$ and the zero of $r$ at $r = 0$. Kernel 20 is two terms in closed form: $\log \lvert r - y \rvert$ times $-8r K(m_1)/(\pi (r + y))$ with $m_1 = ((r - y)/(r + y))^2$, and a rest that is smooth at $y$, with `value` for the kernel. Its terms grow with $\lvert \log r \rvert$ and cancel, so units in which the grid ends near $r = 1$ keep them small: on a Log grid from $10^{-6}$ to $10^6$ with $h = 1/8$ they reach 116 times `value`, past the limit of Section 13, and from $10^{-12}$ to $1$ at most 16 times. On a Log grid the point $-y$ lies at $t = s + \mathrm{i}\pi$, far from the axis: kernel 17 declares it, and kernel 20, which supports Log grids only, does not. Kernels 12 and 15 declare the zero of $2r$ at $r = 0$, as the hand-made Abel kernel of Section 5.3 does, and kernel 14 declares its pole there for $n \ge 2$. Left in $u$, the zero costs kernel 12 up to half an order near the axis of an Atomic grid, and the pole drops kernel 14's order there to about 1 (check N). At $y = 0$ the kernel is $2 T_n(0)$, yet the exponents at $r = 0$ add up to $-n$. For odd $n$ the coefficient is zero there. For even $n \ge 2$ the term $2 T_n(0)\, r/\sqrt{r^2 - y^2}$ (kernel 12 times $T_n(0)$) splits off, so the rest is zero there too. The planner leaves out a term whose coefficient is zero on its range (Section 10). On grids that start at $r = 0$ or half a step from it, a zero of the data at $r = 0$ is declared as a data form, such as `power(3, at=0)` for `cormack(3)` and `power(1, at=0)` for kernel 16 with the data $r e^{-r}$ (Section 8). Undeclared, kernel 13 diverges at $y = 0$ with $\theta = 0$, and near the grid start at $k = 6$ `cormack(3)` drops from order $6.65$ to $4.24$ at $\theta = \tfrac12$ and to $5.33$ at $\theta = 0$ (M4c). On the Atomic and Uniform grids from half a step it drops to $4.29$ and $3.99$, and kernel 16 at $k = 2$ to $1.66$ to $1.90$ on the Atomic grid from half a step (M4d).
- **Shipped tables.** Built-ins ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ at the default order $k = 6$ (Section 9.5): those of every row and of every other problem of kernels 1, 4 to 6, 9 to 13, 16, 17 and 20 whose points all lie on the axis within 64 steps of its site, 964 problems. They serve every step, and every grid from 65 nodes on: on smaller grids the sites of kernel 17 at its far end hold its point $-y$ within 64 steps, so their problems change with $n$ and are computed at first use (M4i). At other orders a first plan computes the problems of sites after earlier sites, whose stencils are part of the problem (Section 9.1): 63 of kernel 17 at every order, and $4 (k - 6)$ of kernel 4 from $k = 7$ on. A problem whose points lie farther away, rows aside, belongs to one output and is computed at first use: on Uniform and Sinh grids kernel 17 keeps up to two per output, at its grid ends and where a site holds both $y$ and $-y$, so that a first plan on a Sinh grid of 161 nodes computes 289 problems in 75 s (M4h). Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), those of the powers at $r = 0$ whose exponents depend on $n$ or $l$ (14, 18, 19), and those of the complex points (2, 3). On Uniform grids these are one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ at the complex site, and one set per gap at the grid ends less than 12 steps from the pair. Grid ends farther away fold the series of the pair and need no moments (Section 9.3). On mapped grids the pair moves with the output, so there they are one set per output at the complex site and at each range end that holds the pair without folding it (Sections 9.3 and 9.5).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| FMM | `"auto"` above $n = 2000$ | $N p$ | shared operators: small; per pair: $15$ to $30\, N p$ bytes, and $0.5$ to $2$ kB per point for the near field and the leaves; a Gaussian up to $280\, N p$ bytes, and up to $15$ kB per point where it is narrower than two leaves, at the default `eps`; more at larger `eps` (Section 11) |
```
with:
```markdown
| FMM | `"auto"` above $n = 2000$ | $N p$ | shared operators: small; per pair: $15$ to $30\, N p$ bytes, and $0.5$ to $2$ kB per point for the near field and the leaves; a Gaussian up to $280\, N p$ bytes, and where it is narrower than two leaves up to $10.4$ kB per point on the grids of a plan and $27.8$ kB on random points, at $\varepsilon = u$ and at the default `eps`; more at larger `eps` (Section 11) |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  All other kernels store an operator per far pair. At $N = 10^5$ with $p = 20$ they take $39$ to $61$ MB, $0.28$ to $0.43$ times $70\, N p$ bytes, and at $10^6$ $0.3$ to $0.5$ GB. With the rate $0$ alone the Gaussian's values spread over many orders across a box far out, and its pairs split down to boxes of about $\sigma^2$ over their distance: with $\sigma = 0.05$ on a Sinh grid its operators took $2.3$ times $70\, N p$ bytes at $N = 2 \times 10^4$ and $23$ times at $10^5$. With rates of their own they take $0.8$ and $0.64$ times, and at $10^5$ the FMM keeps $101$ MB instead of $4.5$ GB, its setup takes $0.9$ s instead of $35$ s and its apply $73$ ms instead of $371$ ms; at $10^6$ it keeps $127$ MB. With $p = 20$ the Gaussian's operators take most where it is about $1.8$ leaves of $p$ points wide: $3.4$ times $70\, N p$ bytes at $N = 10240$, the most of any width in scans from $30$ to $120$ steps at $N = 2560$ to $81920$ and from $10$ to $200$ steps at $10^5$. At the default `eps`, with $p = 19$, they take most at $2$ leaves: $3.9$ times at $N = 9728$, the most in scans of up to $114$ steps at $N = 9728$ to $77824$ and from $10$ to $200$ steps at $10^5$ (criterion 5). Where it is narrower than about two leaves, the limit on the shift and the leaves, which take no rates of their own, keep many of its pairs near: the FMM then keeps up to $15$ kB per point. At larger `eps` the leaves shrink with $p$, while the drop rule, which keeps terms down to the smallest normal float, reaches as far in points, so more of the Gaussian's pairs fall on each leaf: from $10^{-12}$ to $10^{-6}$ its operators take up to about $8$ kB per point, $14$ times $70\, N p$ bytes at $10^{-6}$ and $N = 32768$. With $p = 4$, for `eps` above $3.5 \times 10^{-4}$, the FMM keeps far more, mostly in the near field, as before M4g: $56$ kB per point with $\sigma = 0.05$ on a Sinh grid at $N = 2 \times 10^4$, where the default `eps` keeps $3.9$ kB, and $126$ kB per point at $400$ steps on a layout at $N = 32768$.
```
with:
```markdown
  All other kernels store an operator per far pair. At $N = 10^5$ with $p = 20$ they take $39$ to $61$ MB, $0.28$ to $0.43$ times $70\, N p$ bytes, and at $10^6$ $0.3$ to $0.5$ GB. With the rate $0$ alone the Gaussian's values spread over many orders across a box far out, and its pairs split down to boxes of about $\sigma^2$ over their distance: with $\sigma = 0.05$ on a Sinh grid its operators took $2.3$ times $70\, N p$ bytes at $N = 2 \times 10^4$ and $23$ times at $10^5$. With rates of their own they take $0.8$ and $0.64$ times, and at $10^5$ the FMM keeps $101$ MB instead of $4.5$ GB, its setup takes $0.9$ s instead of $35$ s and its apply $73$ ms instead of $371$ ms; at $10^6$ it keeps $127$ MB. With $p = 20$ the Gaussian's operators take most where it is about $1.8$ leaves of $p$ points wide: $3.4$ times $70\, N p$ bytes at $N = 10240$, the most of any width in scans from $30$ to $120$ steps at $N = 2560$ to $81920$ and from $10$ to $200$ steps at $10^5$. At the default `eps`, with $p = 19$, they take most at $2$ leaves: $3.9$ times at $N = 9728$, the most in scans of up to $114$ steps at $N = 9728$ to $77824$ and from $10$ to $200$ steps at $10^5$ (criterion 5). Where it is narrower than about two leaves, the limit on the shift and the leaves, which take no rates of their own, keep many of its pairs near: at $N = 10^4$ the FMM then keeps up to $10.4$ kB per point on the grids of a plan, a Sinh grid or a layout with an operator per pair, and on random points, which have no layout, up to $27.8$ kB at $\varepsilon = u$ and $17.2$ kB at the default `eps`, mostly in the near field (M4i). At larger `eps` the leaves shrink with $p$, while the drop rule, which keeps terms down to the smallest normal float, reaches as far in points, so more of the Gaussian's pairs fall on each leaf: from $10^{-12}$ to $10^{-6}$ its operators take up to about $8$ kB per point, $14$ times $70\, N p$ bytes at $10^{-6}$ and $N = 32768$. With $p = 4$, for `eps` above $3.5 \times 10^{-4}$, the FMM keeps far more, mostly in the near field, as before M4g: $56$ kB per point with $\sigma = 0.05$ on a Sinh grid at $N = 2 \times 10^4$, where the default `eps` keeps $3.9$ kB, and $126$ kB per point at $400$ steps on a layout at $N = 32768$.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Threads.** A plan holds no state that `execute` changes, so one plan can run in several threads.
```
with:
```markdown
- **Threads.** A plan holds no state that `execute` changes, so one plan can run in several threads. `estimate_error` builds its coarse plans once, under a lock, and they hold none either (Section 13).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Warnings.** Built-in kernels with a length scale that the corrections do not handle warn when the grid does not resolve it: the Gaussian, the exponentials and the screened multipole. The Lorentzian and the soft Coulomb kernel do not warn: math item 2 sets no bound on the distance of their points from the axis (check L). The accuracy tests set the thresholds. Kernel 4 at $k = 6$ needs $\kappa h \le 1/2$ for errors below $10^{-3}$ at the end outputs (Section 6.5), and the planner raises where its terms grow past 100 times the kernel. Kernel 18 at $k = 6$ on Log grids needs $l h \le 0.3$, since $(r/y)^l$ changes by $e^{l h}$ per step: its errors near the grid end reach $1.1$ to $1.7 \times 10^{-4}$ at $l h = 0.31$ and $1.9$ to $3.0 \times 10^{-6}$ at $0.16$ with $\theta = 0$, for $l = 5$, $10$ and $20$ alike (M4d). So it warns past $l h = 0.3$ as well. If the moments that ship with the package cannot be read, the engine warns once, naming the file and the error, and computes them at first use (Section 9.5).

**`conv.summary()`** returns a text report of:

- the backend and its parameters: $p$, levels, shared or per-pair operators;
- the memory of $T$ and $C$;
- the sites in each weight class, and where each weight set came from (shipped, cached or computed);
- plan timings;
- the meeting points with their lowest exponents and possible terms, next to the declared families, and a warning for each meeting point where no family is declared.

**`conv.estimate_error(f)`** reruns the transform on every second and every fourth node and returns an error estimate and the observed order for each output the three grids share (every fourth output).

- The coarse plans use output shifts $\theta/2$ and $\theta/4$, so their outputs coincide with the fine ones.
- It needs $n - 1$ divisible by 4. Otherwise it uses the largest leading part that is, and says so.
- A wrong or missing declaration shows up as an order below the expected one. Within a few coarse steps of a grid end or a meeting point the observed order can be as low as $k$ without a wrong declaration, and for the Lorentzian with $a < h$ and the outputs on nodes it is $k - 1$ at every output (criterion 3).
- The coarse plans are built on the first call and kept.
```
with:
```markdown
**Warnings.** `Conv` warns at plan time (`UserWarning`) where it plans but cannot vouch for the accuracy, with a message that says what to change. It warns for:

- **Grids that the accuracy tests do not cover.** A built-in on a grid that it does not support (Section 6.5) plans and warns, naming the grids it supports, and under parity also those its parity tests cover. No built-in supports Mapped grids. The warning comes before the plan, so it also comes before an error of the plan, as for kernel 20 on a grid from $r = 0$.
- **Length scales that the steps do not resolve.** The corrections handle the points of a kernel, not its length scales. The Gaussian and kernels 4, 5, 18 and 19 warn past a bound on the largest step, and the message names the bound, the step and where the grid takes it. The Lorentzian and the soft Coulomb kernel do not warn: math item 2 sets no bound on the distance of their points from the axis (check L). The accuracy tests at $k = 6$ set the bounds, at errors near the grid ends of about $10^{-3}$ or below: for kernels 1, 4 and 5 on a Uniform grid from 0 to 3 with $h = 1/16$ and $f = e^{-r^2}$, and for kernels 18 and 19 on the grids of their tests (M4i):
  - the Gaussian needs $h \le \sigma/2$: its errors near the ends are $4.5 \times 10^{-4}$ there, and $4.5$ to $4.7 \times 10^{-3}$ at $1.5$ times the bound;
  - kernel 4 needs $\kappa h \le 1/2$: $8.3 \times 10^{-4}$ with $\theta = 0$ and $1.4 \times 10^{-3}$ with $\theta = \tfrac12$, and $1.2$ and $2.5 \times 10^{-2}$ at $1.5$ times the bound (Section 6.5). At $\kappa h = 1$ its terms grow to 148 times the kernel, and the planner raises past 100 times;
  - kernel 5 needs $h \le \tau/2$: $1.9$ to $2.3 \times 10^{-4}$, and $6.2$ to $6.5 \times 10^{-3}$ at $1.5$ times the bound;
  - kernel 18 needs $l h \le 0.3$ on Log and Atomic grids, since $(r/y)^l$ changes by $e^{l h}$ per step. With $\theta = 0$, for $l = 5$, $10$ and $20$, its errors near the grid end on Log grids reach $1.0$ to $1.7 \times 10^{-4}$ at $l h = 0.31$ and $3.8$ to $7.7 \times 10^{-3}$ at $0.62$ (M4i), and $1.9$ to $3.0 \times 10^{-6}$ at $0.16$ (M4d); on Atomic grids from $r = 0$, $3.1$ to $4.1 \times 10^{-5}$ and $1.1$ to $1.7 \times 10^{-3}$, and from half a step, $1.1$ to $1.6 \times 10^{-4}$ and $4.1$ to $9.0 \times 10^{-3}$ (M4i);
  - kernel 19 needs the same $l h$, where it follows kernel 18 ($4.3 \times 10^{-5}$ and $1.7 \times 10^{-3}$ on Atomic grids, $1.7 \times 10^{-4}$ and $8.0 \times 10^{-3}$ on Log grids, for $l = 5$ and $\kappa = 1$), and $\kappa \Delta r \le 1/2$ for the largest step $\Delta r$, as kernel 4: with $l = 0$ its errors are $5.3$ and $6.5 \times 10^{-5}$ on Atomic and Log grids at $\kappa \Delta r = 0.48$, $1.3$ and $1.5 \times 10^{-3}$ at $0.96$, and above 2 at $1.9$ (M4i).
- **`Fitted` kernels whose $s$ the steps do not resolve.** The plan interpolates the fit with degree 5 from samples a largest grid step apart, in $r$, or in $\log r$ for homogeneous kernels, and warns where it misses $s$ halfway between them by more than $10^{-3}$ of the largest value of $s$. For a Gaussian $s$ that happens just past the bound of the built-in: at $h = \sigma/2$ the measure is $8.8 \times 10^{-4}$, with errors near the grid ends up to $4.8 \times 10^{-4}$, and at $0.55\,\sigma$ it is $1.5 \times 10^{-3}$, with errors up to $8.8 \times 10^{-4}$ (M4i). A `tail` $\kappa$ warns past $\kappa h = 1/2$, with $h$ the largest step in the same variable, as kernel 4. The measure looks at $s$ alone, so it passes narrow features away from $0$: a Gaussian bump of width $\sigma = 3h$ at $x = 1$ measures $8.9 \times 10^{-5}$ and gives errors up to $1.0 \times 10^{-2}$ at the outputs near $y = 0$, which meet only its tail, and up to $1.8 \times 10^{-4}$ elsewhere (M4i).
- **Shipped moments.** If the moments that ship with the package cannot be read, the engine warns once, naming the file and the error, and computes them at first use (Section 9.5).
- **`estimate_error`** repeats the warnings of its plan on every fourth node, at every call, and warns where it uses a leading part of the grid (below).

**`conv.summary()`** returns a text report of the plan:

- the kernel, the grid and the options of the plan;
- the backend and its parameters: $p$, levels, shared or per-pair operators, and the far pairs that take rates of their own (Section 11);
- the memory of $T$ and $C$, and under parity of the map onto the full line, as the bytes of their arrays;
- the sites in each weight class of Section 9.3, and for how many of their problems the process found the moments shipped or cached, or computed them, when it first needed them;
- plan timings: the fit of a `Fitted` kernel, the sites, the weights and $C$, and $T$.

The listing of the meeting points, with their lowest exponents and possible terms next to the declared families, and a warning for each meeting point where no family is declared, comes with the meeting-point prediction of M5 (Section 17).

**`conv.estimate_error(f)`** reruns the transform on every second and every fourth node and returns an error estimate and the observed order for each output the three grids share (every fourth output), as `Estimate(y, error, order)`: the outputs, and for data of shape $(n, m)$ a row per output and a column per data set.

- The coarse plans take the kernel and the options of the plan, with the output shifts $\theta/2$ and $\theta/4$, so their outputs coincide with the fine ones.
- It needs $n - 1$ divisible by 4. Otherwise it uses the largest leading part that is, and says so in a warning. It raises below $4k + 5$ nodes, where every fourth node leaves fewer than $k + 2$, and under parity on a grid that starts half a step from $r = 0$: on every second node that grid starts a quarter step from it, which parity does not take (Section 7).
- With $g_1$, $g_2$ and $g_4$ the outputs on the three grids, $d_1 = \lvert g_1 - g_2 \rvert$ and $d_2 = \lvert g_2 - g_4 \rvert$, the observed order is $\log_2(d_2/d_1)$, NaN where $d_1$ or $d_2$ is at most the floor $\varepsilon \max \lvert g_1 \rvert$, the largest over the outputs of each data set. The estimate is $d_1 / (2^q - 1)$, with $q$ the order clipped to $[1, k + 2]$ and $k + 2$ where it is NaN, and at least the floor.
- A wrong or missing declaration shows up as an order below the expected one: the running integral of $\sqrt{r}\, e^{-r}$ on a Uniform grid has the median order $1.5$ undeclared and $7.5$ with the point at $0$ declared, at $k = 6$ (M4i). Within a few coarse steps of a grid end or a meeting point the observed order can be as low as $k$ without a wrong declaration, and for the Lorentzian with $a < h$ and the outputs on nodes it is $k - 1$ at every output (criterion 3).
- **Measured** (M4i) against the true errors of kernels 1 and 4 to 10 on a Uniform grid from 0 to 3 with $h = 1/32$, and of kernels 16 to 20 on the grids of their tests:
  - At $k = 6$ with $\theta = 0$ the outputs lie on nodes of all three grids, and the estimate follows the error. Over the outputs, the median of estimate over error is $1.0$ to $1.6$ on the Uniform grid and $1.3$ to $1.8$ on the radial ones. The largest estimate is $0.9$ to $2.6$ times the largest error on the Uniform grid and $1.3$ to $5.4$ times on the radial ones, except kernel 18 with $l = 2$, whose largest error lies at the grid end, where the estimate falls to $0.26$ of it, and to $0.05$ a coarse step before. Single outputs can be off further where the leading error term changes sign.
  - At $k = 6$ with $\theta = \tfrac12$ the outputs lie $\tfrac12$, $\tfrac14$ and $\tfrac18$ of a step from the nodes of the three grids, where the rule's errors differ, so the estimate is a guide to the order of magnitude. The medians run from $0.18$ (kernel 8) to $12$ (kernel 10) on the Uniform grid and from $1.2$ to $1.8$ on the radial ones. The largest estimate reaches $20$ times the largest error for the Gaussian, and $16$ and $24$ times for kernels 17 and 19.
  - On the Uniform grid at $k = 2$ the medians are $0.94$ to $1.2$ with $\theta = 0$, and from $0.17$ (kernel 9) to $205$ (kernel 10) with $\theta = \tfrac12$. At $k = 10$ they are $1.4$ to $2.8$ for kernels 1, 4 and 5. The errors of kernels 6 to 10 lie at the rounding of double there, where the estimate is its floor: about half the error for kernel 6, and $14$ to $52$ times it in the median for kernels 7 to 10, since at the default `eps` the floor is ten times the unit roundoff of the largest output.
- The coarse plans warn as the plan does where every fourth node does not resolve the kernel (the warnings above), at every call: a grid that resolves the kernel can leave every fourth node short of it, and the estimate then does not hold.
- The coarse plans are built on the first call and kept, and threads share them.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  - the shipped moments: their keys against the problems the built-ins need in the default run, every moment computed afresh in the slow job, and a package whose archive is missing or damaged;
- planner: small cases against mpmath quadrature, including a complex site $10^{-4}$ steps from the axis, whose float64 rounding stays near machine precision (check L); the bytes it holds per output, the first site it names where the kernel is not finite, and the same $C$ at any chunk size;
- backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against dense, per output; the FMM also on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources, and its growth from $N = 10^4$ to $10^6$ (criterion 5, slow), with the Gaussian's per-pair operators at the width where they take most, at $\varepsilon = u$ and at the default `eps`; on every backend, zero terms outside the support even where the kernel is not zero;
- execute: shapes, dtypes, complex data.
```
with:
```markdown
  - the shipped moments: their keys against the problems the built-ins need in the default run, every moment a finite number, every moment computed afresh in the slow job, and a package whose archive is missing or damaged, which warns once;
- planner: small cases against mpmath quadrature, including a complex site $10^{-4}$ steps from the axis, whose float64 rounding stays near machine precision (check L); the bytes it holds per output, the first site it names where the kernel is not finite, and the same $C$ at any chunk size;
- backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against dense, per output; the FMM also on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources, and its growth from $N = 10^4$ to $10^6$ (criterion 5, slow), with the Gaussian's per-pair operators at the width where they take most, at $\varepsilon = u$ and at the default `eps`; on every backend, zero terms outside the support even where the kernel is not zero;
- diagnostics: each warning of Section 13 at its bound and past it, a built-in on the grids its tests cover and on others, with parity, the warning before an error, and the line a warning names; `summary` on the dense backend, on the FMM and under parity, with moments shipped, cached and computed; `estimate_error` against the true error of six built-ins with $\theta = 0$, of the Abel kernel on a Log grid and of kernel 5 under parity, with data sets in columns and complex data, a missing declaration, its leading part, its errors and warnings, and its plans kept and shared by threads;
- execute: shapes, dtypes, complex data.

**Warnings.** The tests turn every `UserWarning` they do not expect into an error (`filterwarnings` in `pyproject.toml`), so a plan that starts to warn fails the tests that make it. A test where a warning is due says so: with `pytest.warns` where the warning is the behavior under test, and with a `filterwarnings` mark where it checks something else on a grid that warns.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error`, the remaining errors and warnings, one example per kernel and the slow matrix job. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```
with:
```markdown
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| M4 | Catalogue | the other built-ins, `Fitted`, parity, the remaining errors and warnings, `summary`, `estimate_error`, moments at complex points by Euler-Maclaurin (Section 9.2), the shipped tables, FMM rates of their own for the pairs of kernels that decay faster than any exponential, the rows in $1/n$ for all sites at once and the planner's sites in arrays (Section 10), outside points on summed sides and within the stencils of range ends, and kinks within stencils (Section 9.1), grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), one example per kernel, the slow matrix job | criteria 2 and 3 for every built-in on every grid it supports |
| M5 | Chains | extra families, `Sampled` kernels (with the FMM interpolation), limit rows, meeting-point prediction, result-form warnings, the chain examples | criterion 6 |
```
with:
```markdown
| M4 | Catalogue | the other built-ins, `Fitted`, parity, the remaining errors and warnings, `summary`, `estimate_error`, moments at complex points by Euler-Maclaurin (Section 9.2), the shipped tables, FMM rates of their own for the pairs of kernels that decay faster than any exponential, the rows in $1/n$ for all sites at once and the planner's sites in arrays (Section 10), outside points on summed sides and within the stencils of range ends, and kinks within stencils (Section 9.1), one example per kernel, the slow matrix job | criteria 2 and 3 for every built-in on every grid it supports |
| M5 | Chains | extra families, `Sampled` kernels (with the FMM interpolation), limit rows, meeting-point prediction with its listing in `summary` (Section 13), result-form warnings, grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), the chain examples | criterion 6 |
```

- [ ] **Step 6: Run every test**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `1795 passed in 2795.30s (0:46:35)`.

- [ ] **Step 7: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): M4i results, the warnings, summary and estimate_error" \
  -m "Section 13 records the warnings with their bounds and the errors measured at them, summary as built, and estimate_error with its rule and its estimates against the true errors. Section 5.1 gives the diagnostics unit its place, Section 12 the lock of the coarse plans, and Sections 10 and 11 the FMM memory of narrow Gaussians." \
  -m "Section 6.3 points to the Fitted warning, and Section 6.5 lists the grids of each built-in, names the bound of 65 nodes for the shipped moments and corrects the count of kernel 4. Section 14 lists the new tests and warnings as errors, and Section 17 splits M4i and M4j and, with Section 6.2, moves rule 3 and the listing of the meeting points to M5."
git log --oneline -1
git status --short
```
Expected: the commit hooks pass or skip, and the new commit. `git status --short` then prints nothing. This ends M4i.
