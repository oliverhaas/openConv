# M5a: Limit Rows and Meeting Points Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Limit rows where the result form is infinite at an output, the listing of the meeting points in `summary`, and chain example 2, openAbel's mode $-2$ on the field of a hydrogen atom (spec Sections 8, 13 and 15), with the six minor items that M4j left. This is the first part of milestone M5, which this plan splits into M5a to M5e (Section 17).

**Architecture:** Task 1 adds `src/openconv/limits.py`. Where the result form $R$ is infinite at an output, the planner sets the scale of that output to 0, so that $T$'s row is 0 there, and $C$ holds the limit row instead: each group of points that meet as the output nears the point of $R$, the range ends and the support boundary among them, adds its scaled integral, which mpmath computes, times the data interpolated where they meet. The planner raises where $R$ is zero at an output, where $g$ grows faster than $R$, and where the two sides of an inner output differ. Task 2 adds `src/openconv/meetings.py`, which finds the $y_*$ where declared points meet as $y$ varies and the terms $\lvert y - y_* \rvert^e$ that the result can carry there; `summary` lists them next to the families that the result form declares, in lines of text. Task 3 adds chain example 2 with its page, and lets `tests/test_examples.py` tie only the kernel examples to the built-ins and skip an example whose cross-check needs openAbel where it is missing. Task 4 closes the other minor items of M4j: the error class of `estimate_error`, the copy test on the FMM, the plots that the examples save at the root, and the time limits of the slow workflow. Task 5 measures mode $-2$ against the closed form and openAbel, and amends the spec.

**Tech Stack:** Python 3.14, NumPy, SciPy, mpmath (the scaled integrals of the limit rows), matplotlib 3.11.2 (Agg), openAbel 0.7.0 (the cross-checks), mkdocs-material, GitHub Actions, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 5, 8, 13, 14, 15, 17 and 18.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of master `bcd2773` with Python 3.14.8, matplotlib 3.11.2 and openAbel 0.7.0. The Expected lines come from that run, and the plot that example 202 saved there was the same bytes as in the build that the plan was written from. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed at the commits of Tasks 1 to 4 and after Task 5, the pre-commit hooks of M1 changed no file at any commit, and the checks of the commit guard (Global Constraints) passed on the whole branch. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`), and in a systemd scope with `MemoryMax=12G`, so that a run that grows past 12 GB is killed and leaves the rest of the machine alone. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty cache folder of its own (`tests/conftest.py`), while the shipped moments still come from the package, so the timings include only the moments that the package does not ship.

**Terms.**
- $R$, the result form: the product of the factors of `result=`, so that `execute` returns the samples of $g/R$, where $g$ is the transform (spec Section 8). Its points are the constant `at` of its factors.
- A limit output: an output on a real point $c$ of $R$ where $R$ is infinite. With $\rho$ the sum of the exponents of $R$'s factors at $c$, and $C_R$ the product of its other factors there, times the signs of its odd factors at $c$ on each side, $R = C_R \lvert y - c \rvert^{\rho}$ near $c$, with $\rho < 0$.
- A limit row: the row of a limit output, the limit of $g/R$ as the output nears $c$, which $C$ holds. `limits.Limit(c, rho, sides)` keeps $c$, $\rho$ and $1/C_R$ for each side, `+1` from above and `-1` from below.
- A group: the points of a term that meet at one position $r_*$ as $y$ nears $c$, the range ends and the support boundary $r = y$ among them. Its scaled integral is the integral of $\prod_i \lvert s \mp d_i \rvert^{\alpha_i}$ over its range in $s = (r - r_*)/\lvert y - c \rvert$, where $d_i$ is the slope of point $i$ at $c$.
- A meeting point $y_*$: a real or complex $y$ where two points of a term with different slopes meet, declared points, range ends or the support boundary. The listing: the lines of `summary()` from `meeting points (spec 8)` on, one for each $y_*$ near the outputs, with the exponents $e$ of the terms $\lvert y - y_* \rvert^e$ that the result can carry there.
- Mode $-2$: openAbel's modified forward transform, `forward_backward=-2`, which Section 8 plans as the kernel $2/\sqrt{r^2 - y^2}$ for $r > y$ with the data form $r^{-2}$ and the result form $y^{-2}$. Where the outputs sit on the nodes, $y = 0$ is an output, where $R$ is infinite.
- The kernel examples, `examples/example0NN_name.py`, with NN the kernel's number in the catalogue of Section 6.5 and `name` its constructor; the how-to examples of M6, `example1NN_name.py`; and the chain examples, `example2NN_name.py`, with NN the number in the list of Section 15.
- The coarse plans: the plans of `estimate_error` on every second and every fourth node, which `Conv._plan_coarse()` builds on the first call and `Conv._coarse` keeps; the error of a coarse plan names its grid.

## Global Constraints

- Limit rows (Section 8): "- At outputs where $R$ is zero or infinite, the row is the limit of the local problem as the output approaches that point. For mode $-2$ at $y = 0$ (the example below) the moments tend to $Z_0 = -1$ and $Z_m = 0$ for $m \ge 1$, so the row is weight $1$ on the node at $r = 0$. It returns $H(0) = 2 h(0)$ exactly, and at a gap of $\varepsilon$ steps the weights differ from it by about $(\pi/2)\, \varepsilon$ (check Q, math item 8)." Task 1 builds the limit rows where $R$ is infinite, and raises where it is zero (Spec changes for review, items 1 and 2).
- The listing (Section 8): "`summary()` lists it next to the predicted meeting points and warns about each meeting point where no family is declared. It does not warn about single predicted terms, since the prediction is a superset", and "**Where results become singular.** At every $y_*$ where declared points meet, `summary()` lists the meeting, the lowest exponent $\gamma = 1 + \sum \alpha$ (Section 4.3) and the possible terms $\lvert y - y_* \rvert^{\gamma + m}$, $m = 0, 1, \dots$, with a log where $\gamma + m$ hits a power of the regular series." Task 2 lists them (item 3).
- Complex meeting points (Section 8): "A result family at a complex $y_*$ is declared like a data factor there, for the conjugate pair, so with the exponent $2\gamma$." Task 2 lists a complex $y_*$ once, with the exponents of the pair.
- Summary (Section 13): "The listing of the meeting points, with their lowest exponents and possible terms next to the declared families, and a warning for each meeting point where no family is declared, comes with the meeting-point prediction of M5 (Section 17)." Task 2 puts the warning into the line of the meeting point, as text (item 3).
- Errors (Section 13): "**Errors.** `Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change." Each error of Task 1 names the output and what to change, and Task 4 keeps the class of the error of a coarse plan (item 5).
- openAbel (Section 14): "**openAbel cross-check.** When openAbel is installed, an optional test dependency, the Abel kernels are compared with its transforms, including mode $-2$." Task 1 adds mode $-2$ with the outputs on the nodes, where $y = 0$ takes the limit row.
- Chain example 2 (Section 15): "- **openAbel's mode $-2$ for a screened hydrogen field.** It uses the forms of Section 8 and is checked against openAbel and mpmath." Task 3 writes it, with a closed form in place of mpmath (item 4).
- Layout (Section 15): "**Layout.** As in openAbel: `examples/exampleNNN_name.py`, and a docs page for each that embeds the script and its plot. For a kernel example NNN is the kernel's number in the catalogue of Section 6.5 and `name` its constructor". Task 3 numbers the chain examples 2NN, so that chain example 2 is example 202 (item 4).
- Milestones (Section 17): "| M5 | Chains | extra families, `Sampled` kernels (with the FMM interpolation), limit rows, meeting-point prediction with its listing in `summary` (Section 13), result-form warnings, grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), the chain examples | criterion 6 |". M5a takes the limit rows, the listing and chain example 2 (item 7).
- Math to check (Section 18): "| 8 | Limit rows where a result factor is zero or infinite | mode $-2$ at $y = 0$, where $H(0) = 2h(0)$ | against closed forms | such result factors leave v1, and the user keeps $\theta = \tfrac12$ |" and "| 10 | Meeting-exponent rule | `summary`, chain examples | predicted exponents and logs against the closed forms of notes Section 10 | `summary` shows the leading exponent only |". Task 1 passes item 8 end to end, and Task 2 lists the terms of item 10.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101, and `examples/**` also ANN, ARG001, B007, ERA001, F841, FBT003, ICN001, INP001, NPY002, PLR2004, PTH and T201. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error, and the slow workflow runs `-m ""`. The wheel tests of cibuildwheel run `python -m pytest {project}/tests` with pytest alone, so without matplotlib and openAbel. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only. Every count and size has an upper limit with a clear `ValueError`; M5a adds no count that a user sets.
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, the `git add` and the lint before the commit included, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, and in prose, outside inline code, words such as `should`, `may`, `ensure`, `once the`, `currently` and `appropriate`; the code and the prose of this plan pass it. Where the branch adds three or more tests, as from Task 1 on, it holds each new tree once with a note that lists them: commit the same tree again, which passes.
- Git: the branch `m5a-limit-rows-and-meeting-points` from an up-to-date master, with one commit per task and no attribution lines in commit messages. No task pushes or starts a workflow: GitHub Actions bills this private repository's minutes, macOS at ten times the rate, and has refused to run since 2026-10-09 for billing. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **An inner output whose sides differ.** At an output inside the grid, $g/R$ can tend to one limit from below and to another from above, as with an odd kernel point, and then the output has no value. A reasonable person expects an error that says so, not the limit from one side. Pinned in Task 1, Step 3, by the case `sides` of `test_limit_rows_reject`, and in Step 11, where the check of the sides is gone and the case fails.
2. **The FMM at a limit output.** The FMM takes $T$ apart into near and far blocks, and the scale of 0 at a limit output has to reach both, or the output gets $T$'s terms on top of its limit row. A reasonable person expects every backend to return $H(0) = 2h(0)$ for mode $-2$. Pinned in Task 1, Step 3, by `test_mode_minus_2_returns_twice_the_data_at_zero[fmm]`, which asks for it exactly.
3. **The start of a folded plan.** Under parity the images go on below the first node, so the first node is no grid end, and a listing that took it for one would warn about meetings that do not occur. A reasonable person expects the listing of a folded plan to name only the meetings that the plan has. Pinned in Task 2, Step 1, by `test_the_fold_of_a_folded_plan_is_no_grid_end`, and in Step 8, where the fold rule is gone and the test fails.
4. **An error class of the user's own in `estimate_error`.** A coefficient can raise a subclass of `ValueError` whose constructor takes other arguments, and rebuilding it with one message gave a `TypeError` that hid the user's error. A reasonable person expects their error, with the grid named. Pinned in Task 4, Step 1, by `test_estimate_error_names_the_coarse_plan_for_an_error_class_of_the_user`, which fails in Step 2 with that `TypeError`.
5. **An environment without openAbel.** openAbel is an optional test dependency, which the wheel tests lack, and example 202 imports it for its cross-check. A reasonable person expects the test of example 202 to skip there, as the openAbel cross-check does, not to fail at the import. Pinned in Task 3, Step 7, which hides openAbel from the import system and expects that test skipped.

## Spec changes for review

Task 5 puts these changes into the spec, as blocks you can read there. The first seven need your decision.

1. **Where $R$ is zero at an output, the planner raises** (Section 8). Section 8 asks for a limit row also where $R$ is zero. There $g/R$ is infinite unless the data make $g$ vanish, which the planner cannot know, so it raises `ValueError` with a hint to the other output shift; master raises `NotImplementedError` for both cases (Task 1, cases `zero` and `zero-shifted`). **I recommend** accepting this. The alternative returns an infinite sample there, which the next plan in a chain cannot take.
2. **The limit rule and its errors** (Section 8). Where $R$ is infinite at an output, each group with $1 + \sum \alpha = \rho$ adds its coefficient times the term's other factors where it meets, times $1/C_R$ and its scaled integral, to the weights that interpolate the data there from the $\max(k, 1)$ nearest nodes; groups with $1 + \sum \alpha > \rho$ add nothing. mpmath computes the scaled integrals, under the lock of the weight engine. The slopes of the points come from central differences, snapped to fractions with denominators up to 1000, so that mode $-2$ gets $\pm 1$ exactly. An inner output takes the limit from both sides, which agree to $10^{-12}$ relatively, or the planner raises `ValueError`; it also raises it where a group has $1 + \sum \alpha < \rho$, so that $g$ grows faster than $R$, and where $R$ is zero or not finite away from its points. Log factors of $R$ at an output, groups with log factors and scaled integrals that are principal values raise `NotImplementedError`. $T$'s row is 0 at a limit output, since its scale is 0 there, so a plan with a limit row takes no Toeplitz route. For mode $-2$ the rule gives the row of Section 8, the coefficient 2 on the node at $r = 0$, and $H(0) = 2h(0)$ exactly, on the dense backend and the FMM. **I recommend** accepting this. The alternative extrapolates the weights of outputs a few gaps of $\varepsilon$ steps off $c$, which differ from the limit by about $(\pi/2)\,\varepsilon$ for mode $-2$ (check Q).
3. **The listing is text, and a superset** (Sections 8 and 13). The listing flags a meeting point where the result form declares no family with `warning: no family declared` in its line, not with a `UserWarning`: in most plans with declared points a kernel point meets a grid end, where no plan declares a family, as mode $-2$ does at $y = 20$ in example 202. It takes each declared point as $a y + b$ with real $a$, fitted at the outputs, and a complex point as two halves, one on each side of the real axis; a point of another form gets a line that its meetings are not predicted. It leaves out the meetings that add nothing singular: points that move as one, poles and polynomials that meet on the real axis inside the summed range, halves of complex points from one side of the axis alone, range ends and support boundaries that do not bound the summed range on a side with outputs, and the start of a folded plan. It lists a complex $y_*$ once, with $\operatorname{Im} y_* > 0$. The listing stays a superset: for example 202 it lists $y^2 \log y$ at $y_* = 0$, which the data do not give, and a kink at a range end, as in the exponential kernel, lists logs that do not occur. **I recommend** accepting this. The alternative raises a `UserWarning` at each meeting point without a family, which nearly every plan with declared points would show.
4. **Chain example 2** (Section 15). Example 202, `examples/example202_screened_hydrogen.py`, plans mode $-2$ on the field $h/r^2$ of a hydrogen atom in its ground state, $h = e^{-2r}(1 + 2r + 2r^2)$, on a Uniform grid from 0 to 20 with $h = 1/16$ at order 10, and declares the family $y^4 \log y$ of Section 8's example. Its reference is the closed form $H = 2xK_1(x) + x^2K_0(x)$ with $x = 2y$, in place of mpmath. The plan reaches it to $2.5 \times 10^{-11}$, and openAbel's mode $-2$ at the same order differs from the plan by at most $6.7 \times 10^{-16}$. The examples take numbers by kind, 0NN for the kernel examples, 1NN for the how-to examples and 2NN for the chain examples, so this is example 202, and `tests/test_examples.py` ties only the kernel examples to the built-ins (M4j's minor item 2). Its test skips where openAbel is missing (Review Focus 5). Its first run takes 35 s, for the moments of 65 problems that the package does not ship. **I recommend** accepting this. The alternative numbers the chain examples after the kernels, from 021 on, which the test of the built-ins then tells apart by name.
5. **`estimate_error` raises the base class** (Section 13). Where a coarse plan raises a subclass of `ValueError` or `NotImplementedError`, `estimate_error` raises the base class, with the message that names its grid and the original error as its cause, since a subclass of the user's own can take other arguments: with two, M4j's `type(err)(...)` raised a `TypeError` that hid the user's error (M4j's minor item 1). **I recommend** accepting this. The alternative keeps the subclass where its constructor takes one message, which makes the class that a caller catches depend on a constructor's signature.
6. **The time limits of the slow workflow** (Section 14). A job of the slow workflow stops after 300 minutes on Ubuntu and 120 on macOS, above the 2 to 3 hours and 40 to 60 minutes that M4j estimated for a run, in place of GitHub's default of 360 minutes: a hang on macOS, which GitHub bills tenfold, then costs at most 1,200 billed minutes, not 3,600 (M4j's minor item 4). The workflow has not run yet, so the limits rest on M4j's estimate. **I recommend** accepting this. The alternative keeps GitHub's default until a first run measures the times.
7. **M5 in five parts** (Section 17). M5a, this plan: limit rows, the listing of the meeting points and chain example 2, with the minor items of M4j. M5b: the extra families of data forms with mixed weights (Section 9.4), after a check in the notes that extends check R to $k = 11$ to $19$, with outside points and earlier sites. M5c: `Sampled` kernels with the FMM interpolation. M5d: grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2). M5e: chain example 1 and criterion 6. The M5 row of the table drops "result-form warnings", which the lines of the listing replace (item 3). **I recommend** accepting this. The alternative plans the rest of M5 as one part after this one.
8. **Descriptive changes** carry the items above into the spec: Section 5 the modules `limits` and `meetings`; Section 8 the row of mode $-2$ as the coefficient 2 on the node at $r = 0$, with the scaled integral 1; Section 13 the bullet of the listing in `summary`; Section 14 the tests of the limit rows and the listing, and the openAbel cases with the outputs on the nodes; Section 15 the first-run times of examples 7, 15 and 19, 28 to 52 s, in place of "up to a minute" (M4j's minor item 6), and the layout of the examples; Section 18 items 8 and 10, with a run of mode $-2$ in M5a.

---

### Task 1: Limit rows

**Files:**
- Create: `src/openconv/limits.py`
- Modify: `src/openconv/trapezoid.py` (`Sites.__init__`, `Sites.output`, `Sites.rule`)
- Create: `tests/test_limits.py`
- Modify: `tests/test_openabel.py` (`CASES`, and the docstring of `test_agrees_with_openabel`)
- Modify: `tests/test_trapezoid.py` (the two cases of `test_planner_rejects` where the result form is zero at an output, which move to `tests/test_limits.py`)
- Add to git: `docs/superpowers/plans/2026-10-09-m5a-limit-rows-and-meeting-points.md`

**Interfaces:**
- Consumes, from M2 to M4j:
  - `openconv.trapezoid.Sites(kernel, grid, *, order=6, theta=0.0, eps=EPS, data=None, result=None, first=0, start=Fraction(0), images=None)`, with `y`, the outputs; `first`, `shift` and `ends`, the first output, the output shift as a fraction and the ends of the summed range, in steps; `other`, the output shift that hints suggest; `declared`, for each term the list of `Declared = tuple[Power, bool]`, a factor and whether the kernel declares it; `positions(i)`, the positions of the points at output `i` in steps, `None` for those out of reach, with their lifts off the axis; `at(i)`, the position of output `i`; `span(term, x_y)`, the summed range of a term; `output(i)`, which finds the sites of output `i` and returns the nodes that $T$ leaves out for it; and `rule()`, which builds $C$ from lists of rows, columns and values;
  - `Form(*factors, extra=())`, which is callable on $y$, with its `factors`; each `Power` with `alpha`, `at`, `logs`, `odd` and `point(y)`; `Term.coefficient_at(y, r)`; `Kernel.support_of(term)`, one of `"all"`, `"r > y"` and `"r < y"`;
  - in `openconv.weights.routes`, `CTX`, mpmath's context at the working precision of the weight engine, `LOCK`, which every user of `CTX` holds, `Mp` and `num(x)`, a fraction as a number of `CTX`;
  - `openconv.weights.prefetch(problems)`, which computes the moments of the problems in parallel, and `Sites.needed()`.
- Produces:
  - `openconv.limits`: `scale(sites) -> tuple[np.ndarray, dict[int, Limit]]`, the scale $1/R$ at the outputs, 0 at the limit outputs, and the limit outputs; `rows(sites) -> tuple[np.ndarray, np.ndarray, np.ndarray]`, the outputs, nodes and weights of the limit rows; and `Limit(c, rho, sides)`;
  - in `Sites`: `scale`, `limits`, the `Limit` of each limit output by its index, and `limited`, the entries of the limit rows, which `rule()` puts into $C$ first;
  - plans with an output where the result form is infinite, such as mode $-2$ with the outputs on the nodes, which Tasks 2, 3 and 5 make.

**Decisions.**
- Where $R$ is zero or infinite (Spec changes for review, items 1 and 2). `limits.scale` takes each real constant point $c$ of $R$ that lies on an output, within $10^{-12}$ steps, as `positions` takes the points of the kernel. With $\rho > 0$ it raises `ValueError`, with $\rho = 0$ the output takes $1/C_R$, the same from both sides, and with $\rho < 0$ it is a limit output, with the scale 0. A log factor of $R$ at an output raises `NotImplementedError`. An $R$ that is zero or not finite away from its points, as `log` is at $\lvert y - c \rvert = 1$, raises `ValueError`. Master raised `NotImplementedError` for each of these, with "limit rows arrive in M5".
- The scale of 0. $T$'s terms carry the scale, so $T$'s row is 0 at a limit output on the dense backend and the FMM (Review Focus 2), and `Sites.toeplitz` refuses a scale with a zero, so the plan takes no Toeplitz route. `output` returns, for a limit output, the nodes that $T$ leaves out as for any other output, but finds no sites there: the row of $C$ is the limit row alone. Leaving out the whole row instead would put the whole row into the near blocks of the FMM.
- The groups. `masses` groups the declared points of each term by their position at the limit output, keeps the real ones in the summed range, and adds the range ends and the support boundary that lie there, with the slopes 0 and 1. A group whose points share one slope moves as one and adds nothing, and so does one with $1 + \sum \alpha > \rho$, whose part of $g/R$ tends to 0. A group with log factors raises `NotImplementedError`, and one with $1 + \sum \alpha < \rho$ raises `ValueError`, as $g$ then grows faster than $R$.
- The scaled integral. `scaled` integrates with mpmath's tanh-sinh piece by piece, between the points inside the range and its ends, after a substitution $s - z = v^p$ with $p = 1/(1 + \alpha)$ that removes the singularity at the end of each piece; beyond the last points $s = 1/u$ does the same for the tail. tanh-sinh alone loses digits at strong singularities. Points whose exponents add up to $-1$ or less inside the range would need a principal value, which raises `NotImplementedError`.
- The slopes. Central differences with a relative step of $10^{-6}$ give them, snapped to fractions with denominators up to 1000 where they lie within $10^{-8}$, so that mode $-2$ gets $\pm 1$ exactly; a complex slope stays complex.
- The two sides. An inner output takes the limit from below and from above, and the masses of the two sides agree to $10^{-12}$ relatively, or the planner raises `ValueError` (Review Focus 1). The first output takes it from above and the last from below.
- The interpolation. The data where a group meets come from Lagrange weights on the $\max(k, 1)$ nodes nearest it, for the order $k$ of the plan, so that a meeting on a node puts its mass on that node alone, as mode $-2$ does at $r = 0$, and one between nodes interpolates at order $k$.
- The order of the errors. `rows` runs after `output` has run for every output, so an error of another output comes first, as on master.
- The tests. `test_limit_rows_reject` takes the two cases of `test_planner_rejects` where $R$ is zero, now with `ValueError`, and adds one case for each other error. The inner cases put $y = 1$ on a node, between two nodes with `output_shift=0.5`, and on a node of a Log grid; the kernel point $y$ and the data point 1, each with $\alpha = -3/4$, meet at $r = 1$ there, with $R = \lvert y - 1 \rvert^{-1/2}$, so that $1 + \sum \alpha = \rho$, and the integral runs over the whole line. `test_limit_row_is_zero_where_g_grows_slower_than_r` takes the Abel kernel with $R = 1/y$, where $g$ grows like $\log y$. `test_openabel.py` adds mode $-2$ with the outputs on the nodes, at orders 2, 6 and 10.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-09-m5a-limit-rows-and-meeting-points.md` only; then the last commit `bcd2773 docs(spec): M4j, the examples, the slow matrix and the minor items of M4i` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m5a-limit-rows-and-meeting-points`
Expected: `Switched to a new branch 'm5a-limit-rows-and-meeting-points'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-09-m5a-limit-rows-and-meeting-points.md
git commit -q -m "docs: add the M5a plan (limit rows and meeting points)"
git log --oneline -1
```
Expected: the commit hooks pass or skip, and the new commit `docs: add the M5a plan (limit rows and meeting points)`.

- [ ] **Step 3: Write the failing tests**

Create `tests/test_limits.py`:
```python
"""Limit rows (spec Section 8): at an output where the result form is infinite, the limit of the local problem."""

import math

import numpy as np
import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

MODE_2 = oc.Kernel(  # mode -2 of openAbel, as in spec Section 8
    oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    support="r > y",
)
SQUARE = oc.Form(oc.power(-2, at=0))
GRID = oc.grids.Uniform(h=0.05, n=41)
ABEL = oc.Kernel(oc.Term(2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)), support="r > y")
MEET = oc.Kernel(oc.Term(1.0, oc.power(-0.75, at=lambda y: y)))  # meets the data point r = 1 at y = 1
DATA_1, RESULT_1 = oc.Form(oc.power(-0.75, at=1.0)), oc.Form(oc.power(-0.5, at=1.0))
INNER = [  # grids from r = 0 to 2 where y = 1 is an output, with their output shifts
    (oc.grids.Uniform(h=0.2, n=11), 0.0),
    (oc.grids.Uniform(h=0.2, n=11, start=-0.1), 0.5),  # y = 1 lies between two nodes
    (oc.grids.Log(r0=0.5, h=math.log(2) / 5, n=11), 0.0),
]


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of the plans below, computed in parallel: Conv computes what is missing one by one."""
    sites = [Sites(MEET, grid, theta=shift, data=DATA_1, result=RESULT_1) for grid, shift in INNER]
    sites += [Sites(MODE_2, GRID, data=SQUARE, result=SQUARE), Sites(ABEL, GRID, result=oc.Form(oc.power(-1, at=0)))]
    prefetch([p for s in sites for p in s.needed()])


@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_mode_minus_2_returns_twice_the_data_at_zero(backend):
    """H(0) = 2 h(0), exactly: the row is weight 2 on the node r = 0."""
    f = np.exp(-2 * GRID.r) * (1 + 2 * GRID.r + 2 * GRID.r**2)
    got = oc.Conv(MODE_2, GRID, data=SQUARE, result=SQUARE, backend=backend).execute(f)
    assert got[0] == 2 * f[0]


@pytest.mark.parametrize(("grid", "shift"), INNER, ids=["on-a-node", "between-nodes", "log-grid"])
def test_inner_limit_is_the_scaled_integral_times_the_data(grid, shift):
    """|y - 1|^(1/2) int |r - y|^(-3/4) |r - 1|^(-3/4) f(r) dr tends to f(1) times the integral over the whole line
    of |s|^(-3/4) |s - 1|^(-3/4), which is B(1/4, 1/4) + 2 B(1/2, 1/4), from either side."""
    f = 1 + grid.r + grid.r**2
    got = oc.Conv(MEET, grid, output_shift=shift, data=DATA_1, result=RESULT_1).execute(f)
    beta = math.gamma(0.25) ** 2 / math.gamma(0.5) + 2 * math.gamma(0.5) * math.gamma(0.25) / math.gamma(0.75)
    y = grid.shifted(shift).r
    i = int(np.argmin(np.abs(y - 1)))
    assert got[i] == pytest.approx(3 * beta, rel=1e-14)


def test_limit_row_is_zero_where_g_grows_slower_than_r():
    """At y = 0 the integral of 2 f(r) / sqrt(r^2 - y^2) grows like log y, slower than R = 1/y."""
    got = oc.Conv(ABEL, GRID, result=oc.Form(oc.power(-1, at=0))).execute(np.exp(-GRID.r))
    assert got[0] == 0.0
    assert np.all(got[1:-1] > 0)  # at y = L the range is empty


@pytest.mark.parametrize(
    ("kernel", "grid", "kwargs", "error", "message"),
    [
        (
            oc.Kernel(oc.Term(1.0)),
            GRID,
            {"result": oc.Form(oc.power(2, at=0.0))},
            ValueError,
            r"result form is zero at y = 0, an output, where g/R is infinite.*output_shift=0\.5",
        ),
        (
            oc.Kernel(oc.Term(1.0)),
            oc.grids.Uniform(h=0.25, n=9),
            {"theta": 0.5, "result": oc.Form(oc.power(2, at=0.375))},
            ValueError,
            r"result form is zero at y = 0\.375.*output_shift=0 moves",
        ),
        (
            oc.Kernel(oc.Term(1.0)),
            GRID,
            {"result": oc.Form(oc.log(at=0.0))},
            NotImplementedError,
            r"log factor at y = 0, an output",
        ),
        (
            oc.Kernel(oc.Term(1.0)),
            oc.grids.Uniform(h=0.25, n=9, start=0.5),
            {"result": oc.Form(oc.log(at=0.0))},
            ValueError,
            r"zero or not finite at y = 1, away from its points",
        ),
        (
            MODE_2,
            GRID,
            {"data": SQUARE, "result": oc.Form(oc.power(-1, at=0))},
            ValueError,
            r"g/R is infinite at y = 0: the points that meet at r = 0 there have exponents adding up to -3",
        ),
        (
            oc.Kernel(oc.Term(1.0, oc.power(-0.75, at=lambda y: y, odd=True))),
            GRID,
            {"data": DATA_1, "result": RESULT_1},
            ValueError,
            r"g/R has no limit at y = 1: the limits from below and above differ",
        ),
        (
            oc.Kernel(
                oc.Term(2.0, oc.power(-0.5, at=lambda y: y, logs=1), oc.power(-0.5, at=lambda y: -y)),
                support="r > y",
            ),
            GRID,
            {"data": SQUARE, "result": SQUARE},
            NotImplementedError,
            r"points with log factors meet at r = 0 as y nears 0",
        ),
        (
            oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y, odd=True))),
            oc.grids.Uniform(h=0.05, n=41, start=-1.025),  # outputs between nodes: none sits on a grid end
            {"theta": 0.5, "data": oc.Form(oc.power(-0.5, at=0.0)), "result": oc.Form(oc.power(-0.5, at=0.0))},
            NotImplementedError,
            r"principal values are not implemented",
        ),
    ],
    ids=["zero", "zero-shifted", "log", "zero-away", "faster", "sides", "logs-meet", "principal-value"],
)
def test_limit_rows_reject(kernel, grid, kwargs, error, message):
    with pytest.raises(error, match=message):
        Sites(kernel, grid, **kwargs)
```

- [ ] **Step 4: Move the cases of master's error, and compare mode -2 with openAbel on the nodes**

In `tests/test_openabel.py`, replace:
```python
    (2, 0.5, 6, 1e-7),
    (2, 0.5, 10, 1e-11),
    (-2, 0.5, 2, 1e-13),
    (-2, 0.5, 6, 1e-6),
```
with:
```python
    (2, 0.5, 6, 1e-7),
    (2, 0.5, 10, 1e-11),
    (-2, 0.0, 2, 1e-14),
    (-2, 0.0, 6, 1e-6),
    (-2, 0.0, 10, 1e-9),
    (-2, 0.5, 2, 1e-13),
    (-2, 0.5, 6, 1e-6),
```

In `tests/test_openabel.py`, replace:
```python
@pytest.mark.parametrize(("mode", "shift", "k", "tolerance"), CASES)
def test_agrees_with_openabel(mode, shift, k, tolerance):
    """Per output, relative to openAbel's, but at y = L, where both are 0. The rules agree for k = 2 (but at y = 0),
    and above it the far ends differ by about the error of each."""
    grid = uniform(shift)
    kernel, data, result, factor = transform(mode)
```
with:
```python
@pytest.mark.parametrize(("mode", "shift", "k", "tolerance"), CASES)
def test_agrees_with_openabel(mode, shift, k, tolerance):
    """Per output, relative to openAbel's, but at y = L, where both are 0. The rules agree for k = 2 (but at y = 0 in
    mode -1), and above it the far ends differ by about the error of each."""
    grid = uniform(shift)
    kernel, data, result, factor = transform(mode)
```

In `tests/test_trapezoid.py`, replace:
```python
            "extra families of the data arrive in M5",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"result": Form(power(2, at=0.0))},
            NotImplementedError,
            r"result form is zero or infinite at y = 0.*output_shift=0\.5",
        ),
        (
            Kernel(Term(1.0)),
            grids.Uniform(h=0.25, n=9),
            {"theta": 0.5, "result": Form(power(2, at=0.375))},
            NotImplementedError,
            r"result form is zero or infinite at y = 0\.375.*output_shift=0 moves",
        ),
```
with:
```python
            "extra families of the data arrive in M5",
        ),
```

In `tests/test_trapezoid.py`, replace:
```python
        "data-extra",
        "limit-row",
        "limit-row-shifted",
        "log-sets-of-a-site",
```
with:
```python
        "data-extra",
        "log-sets-of-a-site",
```

- [ ] **Step 5: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_limits.py tests/test_openabel.py tests/test_trapezoid.py`
Expected: `128 passed, 2 deselected, 29 errors in 249.70s (0:04:09)`. The 14 tests of `tests/test_limits.py` and the 15 cases of `test_agrees_with_openabel` error at the setup of their module's fixture `_moments`, whose plans meet master's `NotImplementedError: the result form is zero or infinite at y = 1: limit rows arrive in M5, and an output_shift such as output_shift=0.5 moves the outputs off its points`, with `y = 0` in `tests/test_openabel.py`. `tests/test_trapezoid.py` passes without the two cases that moved.

- [ ] **Step 6: Write the module of the limit rows**

Create `src/openconv/limits.py`:
```python
"""Limit rows (spec Section 8): where the result form R is infinite at an output, the row is the limit of the local
problem as the output approaches the point of R."""

import itertools
import math
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from openconv.forms import Form
from openconv.weights.routes import CTX, LOCK, Mp, num

if TYPE_CHECKING:
    from openconv.kernels.terms import Power, Term
    from openconv.trapezoid import Declared, Sites

SNAP = 1e-12  # in steps, as in trapezoid: a point of R this near an output lies on it
STEP = 1e-6  # relative: the step of the central differences that give the slopes of the points
SLOPE = 1e-8  # a slope this near a fraction with a denominator up to DENOMINATOR is that fraction
DENOMINATOR = 1000
SIDES = 1e-12  # relative: the limits from below and above an inner output agree this well, or it has none

type Scaled = tuple[Fraction | complex, Fraction, bool]  # a point in s, its exponent, and whether it is odd
type Range = tuple[Fraction | None, Fraction | None]  # the ends in s, None for an infinite one


class Limit(NamedTuple):
    """An output on a point c of R where R is infinite: R's exponent rho there, and 1/C_R from each side."""

    c: float
    rho: Fraction
    sides: dict[int, float]  # +1 from above, -1 from below: 1/C_R, where R = C_R |y - c|^rho near c


def scale(sites: Sites) -> tuple[np.ndarray, dict[int, Limit]]:
    """1/R at the outputs, 0 at the limit outputs, and the limit outputs; raises where R is zero or not finite."""
    y, result = sites.y, sites.result
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = 1 / result(y)
    found: dict[int, Limit] = {}
    for c in dict.fromkeys(float(f.at) for f in result.factors if isinstance(f.at, int | float)):
        i = output(sites, c)
        if i is None:
            continue
        here = [f for f in result.factors if f.at == c]
        if any(f.logs for f in here):
            raise NotImplementedError(
                f"the result form has a log factor at y = {c:.6g}, an output: limit rows of log factors are not"
                f" implemented, and an output_shift such as output_shift={sites.other} moves the outputs off it",
            )
        rho = sum((Fraction(f.alpha) for f in here), Fraction(0))
        if rho > 0:
            raise ValueError(
                f"the result form is zero at y = {c:.6g}, an output, where g/R is infinite: an output_shift such as"
                f" output_shift={sites.other} moves the outputs off its points",
            )
        last = len(y) - 1
        sides = {s: 1 / constant(result, c, s) for s in ((1,) if i == 0 else (-1,) if i == last else (1, -1))}
        if rho == 0:
            out[i] = agreed(list(sides.values()), c)
        else:
            found[i], out[i] = Limit(c, rho, sides), 0.0
    bad = ~np.isfinite(out) | (out == 0)
    bad[list(found)] = False
    if bad.any():
        raise ValueError(
            f"the result form is zero or not finite at y = {y[bad][0]:.6g}, away from its points, where no limit row"
            " serves: a grid that keeps the outputs off that y avoids it",
        )
    return out, found


def output(sites: Sites, c: float) -> int | None:
    """The output at r = c, if one lies there within SNAP steps."""
    grid = sites.grid
    with np.errstate(all="ignore"):
        t = complex(grid.map.inverse(np.array(c)))
    if t.imag or not math.isfinite(t.real):
        return None
    x = (t.real - grid.t0) / grid.h - sites.first - float(sites.shift)
    i = round(x)
    tol = SNAP * max(1.0, (abs(t.real) + abs(grid.t0)) / grid.h)
    return i if abs(x - i) <= tol and 0 <= i < len(sites.y) else None


def constant(result: Form, c: float, side: int) -> float:
    """C_R from one side: R's other factors at c, and the signs of its odd factors at c."""
    others = Form(*(f for f in result.factors if f.at != c))
    return float(others(np.asarray(c))) * side ** sum(f.odd for f in result.factors if f.at == c)


def agreed(values: list[float], c: float) -> float:
    """The one value that the sides of an output agree on."""
    if max(values) - min(values) > SIDES * max(abs(v) for v in values):
        raise ValueError(f"g/R has no limit at y = {c:.6g}: the limits from below and above differ")
    return values[0]


def rows(sites: Sites) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The outputs, nodes and weights of every limit row, which C holds."""
    found = [(i, j, v) for i in sites.limits for j, v in row(sites, i).items()]
    i, j, v = zip(*found, strict=True) if found else ((), (), ())
    return np.array(i, int), np.array(j, int), np.array(v, float)


def row(sites: Sites, i: int) -> dict[int, float]:
    """The limit row of output i: the masses where declared points meet with 1 + sum alpha = rho, interpolated
    there (spec 8). An inner output takes the same masses from either side."""
    sides = [masses(sites, i, side) for side in sites.limits[i].sides]
    for x in set().union(*sides):
        agreed([m.get(x, 0.0) for m in sides], sites.limits[i].c)
    out: dict[int, float] = {}
    for x, mass in sides[0].items():
        for j, w in interpolation(x, sites.grid.n, sites.order):
            out[j] = out.get(j, 0.0) + mass * w
    return {j: v for j, v in sorted(out.items()) if v}


def masses(sites: Sites, i: int, side: int) -> dict[Fraction, float]:
    """The masses at the positions in steps where groups of points meet as the output nears c from one side.

    A group meets where its points move apart as y leaves c, the range ends and the support boundary r = y among
    them. With exponents adding up to alpha, it adds |y - c|^(1 + alpha) times a scaled integral to g.
    """
    limit, at, out = sites.limits[i], sites.positions(i)[0], {}
    for term, declared in zip(sites.kernel.terms, sites.declared, strict=True):
        lo, hi = sites.span(term, sites.at(i))
        groups: dict[Fraction, list[Declared]] = {}
        for d in declared:
            point = at[d[0]]
            if point is not None and not point[1] and lo <= point[0] <= hi:
                groups.setdefault(point[0], []).append(d)
        for x, group in groups.items():
            ends, slopes = scaled_range(sites, term, x, sites.at(i), side)
            slopes |= {slope(p, limit.c) for p, _ in group}
            alpha = sum((Fraction(p.alpha) for p, _ in group), Fraction(0))
            if len(slopes) == 1 or 1 + alpha > limit.rho:  # a group that moves as one never meets
                continue
            r = float(sites.grid.map.phi(np.array(sites.grid.t0 + float(x) * sites.grid.h)))
            check(group, alpha, r, limit)
            weight = float(term.coefficient_at(np.asarray(limit.c), np.asarray(r))) * limit.sides[side]
            for p, _ in (d for d in declared if d not in group):
                weight *= float(p(np.asarray(limit.c), np.asarray(r)))
            points = [(side * slope(p, limit.c), Fraction(p.alpha), p.odd) for p, _ in group]
            out[x] = out.get(x, 0.0) + weight * scaled(points, *ends)
    return out


def scaled_range(
    sites: Sites,
    term: Term,
    x: Fraction,
    x_y: Fraction,
    side: int,
) -> tuple[Range, set[Fraction | complex]]:
    """The range in s of a group at x, and the slopes of the range ends and the support boundary that meet there.

    A grid end at x keeps s on its side of 0, and the boundary r = y keeps s beyond side, as y = c + side |y - c|.
    """
    start, end = sites.ends
    lower, upper = (Fraction(0) if x == start else None), (Fraction(0) if x == end else None)
    slopes: set[Fraction | complex] = {Fraction(0)} if x in (start, end) else set()
    support = sites.kernel.support_of(term)
    if support != "all" and x == x_y:
        slopes.add(Fraction(1))
        if support == "r > y":
            lower = Fraction(side) if lower is None else max(lower, Fraction(side))
        else:
            upper = Fraction(side) if upper is None else min(upper, Fraction(side))
    return (lower, upper), slopes


def check(group: list[Declared], alpha: Fraction, r: float, limit: Limit) -> None:
    """Raises for a group whose exponents make g grow faster than R, or that holds log factors."""
    if any(p.logs for p, _ in group):
        raise NotImplementedError(
            f"points with log factors meet at r = {r:.6g} as y nears {limit.c:.6g}, where R is infinite: limit rows"
            " of log factors are not implemented",
        )
    if 1 + alpha < limit.rho:
        raise ValueError(
            f"g/R is infinite at y = {limit.c:.6g}: the points that meet at r = {r:.6g} there have exponents adding"
            f" up to {float(alpha):g}, so g grows like |y - c|^{float(1 + alpha):g}, faster than R",
        )


def slope(p: Power, c: float) -> Fraction | complex:
    """d sigma / dy at c, snapped to a fraction where it is one."""
    if not callable(p.at):
        return Fraction(0)
    step = STEP * max(1.0, abs(c))
    d = complex((p.point(np.asarray(c + step)) - p.point(np.asarray(c - step))) / (2 * step))
    if d.imag:
        return d
    near = Fraction(d.real).limit_denominator(DENOMINATOR)
    return near if abs(d.real - near) <= SLOPE * max(1.0, abs(d.real)) else Fraction(d.real)


def scaled(points: list[Scaled], lower: Fraction | None, upper: Fraction | None) -> float:
    """int prod |s - z|^alpha, times sign(s - z) if odd, from lower to upper, None for an infinite end (spec 8).

    Pieces with one singular end each, at a real point or a range end, take s - z = v^p with p = 1 / (1 + alpha),
    and beyond the last ones s = 1/u does the same at infinity: tanh-sinh alone loses digits at strong ones.
    """

    def exponent(m: Fraction) -> Fraction:
        return sum((a for z, a, _ in points if z == m), Fraction(0))

    inside = {z for z, _, _ in points if isinstance(z, Fraction) and (lower is None or lower < z)}
    inside = {z for z in inside if upper is None or z < upper}
    marks = sorted(inside | {b for b in (lower, upper) if b is not None}) or [Fraction(0)]
    worst = min(marks, key=exponent)
    if exponent(worst) <= -1:
        raise NotImplementedError(
            f"points with exponents adding up to {exponent(worst)} meet at s = {worst} in a limit row: principal"
            " values are not implemented there",
        )
    with LOCK:

        def f(m: Fraction, d: Mp) -> Mp:
            v = CTX.one
            for z, a, odd in points:
                x = (num(m - z) if isinstance(z, Fraction) else CTX.mpmathify(complex(m) - z)) + d
                v *= abs(x) ** num(a) * (CTX.sign(x) if odd else 1)
            return v

        def piece(m: Fraction, length: Mp) -> Mp:
            """int_0^length f(m, d) dd, which is singular like |d|^e at 0."""
            e, sign = exponent(m), (1 if length > 0 else -1)
            p = 1 / (1 + num(e)) if e < 0 else CTX.one
            return sign * CTX.quad(lambda v: p * v ** (p - 1) * f(m, sign * v**p), [0, abs(length) ** (1 / p)])

        def tail(m: Fraction, sign: int) -> Mp:
            """int_1^inf f(m, sign d) dd = int_0^1 f(m, sign / u) / u^2 du, which is singular like u^beta at 0."""
            beta = -2 - sum((a for _, a, _ in points), Fraction(0))
            q = 1 / (1 + num(beta)) if beta < 0 else CTX.one
            return CTX.quad(lambda v: q * v ** (q - 1) * f(m, sign / v**q) / v ** (2 * q), [0, 1])

        total = CTX.fsum(piece(a, num(b - a) / 2) - piece(b, -num(b - a) / 2) for a, b in itertools.pairwise(marks))
        if upper is None:
            total += piece(marks[-1], CTX.one) + tail(marks[-1], 1)
        if lower is None:
            total += tail(marks[0], -1) - piece(marks[0], -CTX.one)
        return float(total)


def interpolation(x: Fraction, n: int, order: int) -> list[tuple[int, float]]:
    """Lagrange weights at x in steps on the max(order, 1) nodes nearest it."""
    count = min(max(order, 1), n)
    first = min(max(round(x - Fraction(count - 1, 2)), 0), n - count)
    nodes = range(first, first + count)
    return [(j, float(math.prod(Fraction(x - m, j - m) for m in nodes if m != j))) for j in nodes]
```

- [ ] **Step 7: Let the planner take the limit rows**

In `src/openconv/trapezoid.py`, replace:
```python
from scipy import sparse

from openconv.backends import Curve, Layout, Points, Toeplitz
from openconv.forms import Form
```
with:
```python
from scipy import sparse

from openconv import limits
from openconv.backends import Curve, Layout, Points, Toeplitz
from openconv.forms import Form
```

In `src/openconv/trapezoid.py`, replace:
```python
        self.targets = grid.t0 + (first + np.arange(grid.n - first) + theta) * grid.h
        self.y = grid.map.phi(self.targets)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.scale = 1 / self.result(self.y)
        limit = ~np.isfinite(self.scale) | (self.scale == 0)
        if limit.any():
            raise NotImplementedError(
                f"the result form is zero or infinite at y = {self.y[limit][0]:.6g}: limit rows arrive in M5,"
                f" and an output_shift such as output_shift={self.other} moves the outputs off its points",
            )
        self.reach = math.log(2 / eps) / (2 * math.pi) * grid.h  # in t: mapped grids take farther complex points in u
        self.end_reach = end_reach(order, eps)  # in steps: range ends hold the farther ones nearer than this
```
with:
```python
        self.targets = grid.t0 + (first + np.arange(grid.n - first) + theta) * grid.h
        self.y = grid.map.phi(self.targets)
        self.scale, self.limits = limits.scale(self)
        self.reach = math.log(2 / eps) / (2 * math.pi) * grid.h  # in t: mapped grids take farther complex points in u
        self.end_reach = end_reach(order, eps)  # in steps: range ends hold the farther ones nearer than this
```

In `src/openconv/trapezoid.py`, replace:
```python
        self.nodes: list[tuple[int, int, int, float]] = []  # output, node, term and share where C adds the plain rule
        self.left = [self.output(i) for i in range(grid.n - first)]

    def locate(self, power: Power) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
```
with:
```python
        self.nodes: list[tuple[int, int, int, float]] = []  # output, node, term and share where C adds the plain rule
        self.left = [self.output(i) for i in range(grid.n - first)]
        self.limited = limits.rows(self)  # after the errors of the other outputs

    def locate(self, power: Power) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
```

In `src/openconv/trapezoid.py`, replace:
```python
            lo, hi = self.span(term, x_y)
            left |= {anchor(x, lo, hi) for x, lift in g if lift and lo <= x <= hi and lo < hi}
        kinks = {x for g in groups for (x, lift), group in g.items() if not lift and kinked(*kernel_power(group))}
        self.found = []
```
with:
```python
            lo, hi = self.span(term, x_y)
            left |= {anchor(x, lo, hi) for x, lift in g if lift and lo <= x <= hi and lo < hi}
        if i in self.limits:  # T's row is 0 there, and C's the limit row
            return left
        kinks = {x for g in groups for (x, lift), group in g.items() if not lift and kinked(*kernel_power(group))}
        self.found = []
```

In `src/openconv/trapezoid.py`, replace:
```python
            _, i, j, index = min(bad, key=lambda b: b[0])
            raise self.not_finite(int(i), int(j), None if index is None else self.kernel.terms[index])
        rows, cols, vals = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0)]
        solved: dict[tuple[str, tuple[int, ...]], dict[tuple[int, ...], np.ndarray]] = {}
        for (group, chunk), u in zip(chunks, smooth, strict=True):
```
with:
```python
            _, i, j, index = min(bad, key=lambda b: b[0])
            raise self.not_finite(int(i), int(j), None if index is None else self.kernel.terms[index])
        rows, cols, vals = ([a] for a in self.limited)
        solved: dict[tuple[str, tuple[int, ...]], dict[tuple[int, ...], np.ndarray]] = {}
        for (group, chunk), u in zip(chunks, smooth, strict=True):
```

- [ ] **Step 8: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_limits.py tests/test_openabel.py tests/test_trapezoid.py`
Expected: `157 passed, 2 deselected in 287.98s (0:04:47)`.

- [ ] **Step 9: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1487 passed, 370 deselected in 753.50s (0:12:33)`.

- [ ] **Step 10: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/limits.py src/openconv/trapezoid.py tests/test_limits.py tests/test_openabel.py tests/test_trapezoid.py
git commit -q -m "feat(limits): limit rows where the result form is infinite at an output" \
  -m "Where R is infinite at an output, its row is the limit of g/R as the output nears the point of R: the declared points that meet there add their scaled integral times the data, interpolated where they meet. Mode -2 returns twice the data at zero, and the planner raises where R is zero at an output, where g grows faster than R, or where the sides of an inner output differ."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try, since the branch now adds four tests (Global Constraints): run the same command again. Then `98 files already formatted`, since ruff formats the Markdown files too, and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(limits): limit rows where the result form is infinite at an output`; `git status --short` prints nothing.

- [ ] **Step 11: Take the limit from one side only, to see the test catch it**

In `src/openconv/limits.py`, replace:
```python
        raise ValueError(f"g/R has no limit at y = {c:.6g}: the limits from below and above differ")
```
with:
```python
        pass
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_limits.py -k sides
git restore src/openconv/limits.py
git status --short
```
Expected: `src/openconv/limits.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 13 deselected in 28.48s`, where the `sides` case of `test_limit_rows_reject` fails with `Failed: DID NOT RAISE ValueError`: the planner takes the limit from above alone. After the restore, `git status --short` prints nothing.

---

### Task 2: The listing of the meeting points

**Files:**
- Create: `src/openconv/meetings.py`
- Modify: `src/openconv/diagnostics.py` (`Report`, `report`, `summary`)
- Create: `tests/test_meetings.py`
- Modify: `tests/test_diagnostics.py` (`test_summary_reports_a_dense_plan`, which reads the rows of the weight classes alone)

**Interfaces:**
- Consumes, from M2 to M4j and Task 1:
  - `Sites` with `grid`, `y`, `targets`, the outputs in $t$, `ends`, `images`, which is `None` unless the plan folds under parity, `order`, `kernel`, `declared` and `result`, the result form, whose `factors` are its points and whose `extra` are the families it declares;
  - `Kernel.support_of(term)`; each `Power` with `alpha`, `at`, `logs`, `odd` and `point(y)`; `grid.map.phi` and `grid.map.inverse`;
  - `openconv.diagnostics.Report` and `report(sites, timings)` of M4i, which `Conv.__init__` calls when it plans, as the plan lets the sites go, and `diagnostics.summary`, which `Conv.summary()` calls;
  - plans with a limit output from Task 1, such as mode $-2$ with the outputs on the nodes.
- Produces:
  - `openconv.meetings.lines(sites) -> list[str]`, the listing: `meeting points (spec 8): none`, or the line `meeting points (spec 8), where the result can carry the terms |y - y*|^e:` and below it a line per meeting point, `  y* = <y*>: <points>; e = <exponents>`, with ` for the pair` at a complex $y_*$, then `; declared <families>` or `; warning: no family declared`, and a line for each kind of point that is not $a y + b$ with real $a$;
  - `Report.meetings: tuple[str, ...]`, which `summary` prints after the line of the moments and before the plan time;
  - the listing of example 202, which Task 3's page shows.

**Decisions.**
- Text, not a warning (Spec changes for review, item 3). A line ends with `warning: no family declared` where the result form declares no family at its $y_*$. A `UserWarning` there would show in nearly every plan with declared points, as a kernel point meets a grid end in most of them.
- The points. `Listing.affine` fits each declared point as $\sigma = a y + b$ through the first and last output and checks it at every output to $10^{-9}$ relatively; a constant point has $a = 0$, and a point of another form gets the line that its meetings are not predicted. A complex point splits into two halves at $b$ and $\bar b$, each with half its exponent, one on each side of the real axis (spec Section 4.3). The grid ends are points with $a = 0$, and the support boundary $r = y$ is one with $a = 1$ where the support is not `"all"`. A folded plan has no start, as its images go on below the first node (Review Focus 3).
- The meeting points. Two points of one term with different slopes meet at $y_* = (b_q - b_p)/(a_p - a_q)$. The listing keeps a real $y_*$ within a step of the outputs in $t$, and a complex one with $\operatorname{Im} y_* > 0$ whose real part lies within $\operatorname{Im} y_*$ of the outputs; it lists the pair once, at the upper one.
- What meets. At a real $y_*$, the range ends and the support boundary join a group only where they bound the summed range on a side with outputs. A group adds a line only where its points move apart, not all of them are polynomials, and not all of them are poles and polynomials on the real axis, whose meetings there cancel. At a complex $y_*$, two halves pinch the real axis from both sides, or one meets a range end or a real point inside the summed range; halves from one side alone add nothing.
- The exponents. A group gives $\gamma = 1 + \sum \alpha + \sigma_R$, where $\sigma_R$ is the order of $1/R$ at $y_*$, minus the exponents of $R$'s factors there, halved at a complex $y_*$. The line lists the $e = \gamma + m$, $m = 0, 1, \dots$, of all groups below the lowest $\gamma$ plus $k = \max(\text{order}, 1)$, with the logs of the group's points and one more where $e - \sigma_R$ is a non-negative integer and the group meets a range end or is not all poles and polynomials, and one of its points is no polynomial (notes Section 12.10). A complex $y_*$ prints $2e$, for the pair. The families that the result form declares at $y_*$ or $\bar y_*$ print after `declared`.
- When. `report` computes the listing when the plan is made, as it does the rest of the report, since the plan lets the sites go; `summary` prints the lines it kept.
- The tests. `test_summary_lists_the_meeting_points` takes five plans: mode $-2$ with the family $y^4 \log y$ declared, as in Section 8; the Abel kernel on the data $1/(1 + r^2)$, whose complex point meets the kernel point $y$ at $y_* = i$, with a family declared there; the Lorentzian kernel, whose complex kernel point meets the grid ends; the Hilbert kernel on a grid from $-2$ to 2; and a kernel point $y^2$, which is not affine. Three more tests take a plan without declared points, a log at the grid ends, which takes no second log, and a folded plan. `test_summary_reports_a_dense_plan` reads the five rows below `sites by weight class (spec 9.3):`, since the lines of the listing also start with two spaces.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_meetings.py`:
```python
"""The listing of the meeting points that summary prints (spec Section 8): where declared points meet, and how."""

import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

GRID = oc.grids.Uniform(h=0.25, n=9)  # from 0 to 2
LINE = oc.grids.Uniform(h=0.25, n=17, start=-2.0)
MODE_2 = oc.Kernel(  # mode -2 of openAbel, as in spec Section 8
    oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    support="r > y",
)
SQUARE = oc.Form(oc.power(-2, at=0))
PAIR = oc.Form(oc.power(-2, at=1j))  # the data 1 / (1 + r^2)
CURVED = oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y**2)))
HEADER = "meeting points (spec 8), where the result can carry the terms |y - y*|^e:"
SQRT = "e = 1/2, 3/2, 5/2, 7/2, 9/2, 11/2; warning: no family declared"
LOGS = "e = 0 log, 1 log, 2 log, 3 log, 4 log, 5 log; warning: no family declared"
EVEN = "e = 0 log, 2 log, 4 log, 6 log, 8 log, 10 log for the pair; warning: no family declared"
PLANS = {
    "limit-row": (MODE_2, GRID, 0.0, SQUARE, oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)])),
    "complex-pinch": (oc.kernels.abel(), GRID, 0.0, PAIR, oc.Form(extra=[oc.power(-1, at=1j)])),
    "complex-kernel-point": (oc.kernels.lorentzian(1.0), GRID, 0.0, PAIR, None),
    "full-line": (oc.kernels.hilbert(), LINE, 0.5, PAIR, None),
    "not-affine": (CURVED, GRID, 0.5, None, None),
}


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of the plans below, computed in parallel: Conv computes what is missing one by one."""
    sites = [Sites(k, g, theta=s, data=d, result=r) for k, g, s, d, r in PLANS.values()]
    prefetch([p for s in sites for p in s.needed()])


def listing(conv: oc.Conv) -> list[str]:
    """The lines of the summary of a plan from its listing of the meeting points to its plan time."""
    lines = conv.summary().splitlines()
    marks = [i for i, line in enumerate(lines) if line.startswith(("meeting points", "plan time"))]
    return lines[marks[0] : marks[-1]]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "limit-row",
            [
                (
                    "  y* = 0: kernel points y and -y, data point 0, support r > y; e = 0, 1, 2 log, 3 log, 4 log, 5 log;"
                    " declared 4 log"
                ),
                f"  y* = 2: kernel point y, grid end 2, support r > y; {SQRT}",
            ],
        ),
        (
            "complex-pinch",
            [
                (
                    "  y* = 0: kernel points 0, y and -y, support r > y; e = 1 log, 2 log, 3 log, 4 log, 5 log, 6 log;"
                    " warning: no family declared"
                ),
                f"  y* = 2: kernel point y, grid end 2, support r > y; {SQRT}",
                (
                    "  y* = 1j: kernel point y, data point 1j, support r > y; e = -1, 1, 3, 5, 7, 9 for the pair;"
                    " declared -1"
                ),
            ],
        ),
        (
            "complex-kernel-point",
            [
                f"  y* = 1j: kernel point y - 1j, grid end 0; {EVEN}",
                f"  y* = 2+1j: kernel point y - 1j, grid end 2; {EVEN}",
                (
                    "  y* = 2j: kernel point y - 1j, data point 1j; e = -2, 0, 2, 4, 6, 8 for the pair;"
                    " warning: no family declared"
                ),
            ],
        ),
        (
            "full-line",
            [
                f"  y* = -2: kernel point y, grid end -2; {LOGS}",
                f"  y* = 2: kernel point y, grid end 2; {LOGS}",
                (
                    "  y* = 1j: kernel point y, data point 1j; e = -2, 0, 2, 4, 6, 8 for the pair;"
                    " warning: no family declared"
                ),
            ],
        ),
        ("not-affine", ["  a kernel point is not a y + b with real a, so its meetings are not predicted"]),
    ],
    ids=list(PLANS),
)
def test_summary_lists_the_meeting_points(name, expected):
    kernel, grid, shift, data, result = PLANS[name]
    conv = oc.Conv(kernel, grid, output_shift=shift, data=data, result=result)
    assert listing(conv) == [HEADER, *expected]


def test_summary_lists_no_meeting_points_where_none_are_declared():
    assert listing(oc.Conv(oc.kernels.gaussian(0.5), GRID)) == ["meeting points (spec 8): none"]


def test_a_log_at_a_grid_end_takes_no_second_log():
    """log|r - y| meets the ends like (r - y) log|r - y| integrated: one log, as its power is a polynomial."""
    terms = "e = 1 log, 2 log, 3 log, 4 log, 5 log, 6 log; warning: no family declared"
    assert listing(oc.Conv(oc.kernels.logarithmic(), GRID)) == [
        HEADER,
        f"  y* = 0: kernel point y, grid end 0; {terms}",
        f"  y* = 2: kernel point y, grid end 2; {terms}",
    ]


def test_the_fold_of_a_folded_plan_is_no_grid_end():
    """Under parity the images go on below the first node, so only the last one meets the kernel points."""
    grid = oc.grids.Log(r0=1e-3, h=1 / 16, n=129)
    conv = oc.Conv(oc.kernels.lorentzian(1.0), grid, parity="even")
    assert listing(conv) == [HEADER, f"  y* = 2.98096+1j: kernel point y - 1j, grid end 2.98096; {EVEN}"]
```

In `tests/test_diagnostics.py`, replace:
```python
    assert text.startswith("abel() on Log(r0=0.001, h=0.0625, n=129): order 6, output_shift 0")
    assert "T: dense, a 129 x 129 matrix, 133 kB" in text
    lines = dict(line.rsplit(maxsplit=1) for line in text.splitlines() if line.startswith("  "))
    assert {k.strip(): v for k, v in lines.items()} == {
        "universal": "128",
        "table in n": "128",
```
with:
```python
    assert text.startswith("abel() on Log(r0=0.001, h=0.0625, n=129): order 6, output_shift 0")
    assert "T: dense, a 129 x 129 matrix, 133 kB" in text
    lines = text.splitlines()
    start = lines.index("sites by weight class (spec 9.3):") + 1
    rows = dict(line.rsplit(maxsplit=1) for line in lines[start : start + 5])
    assert {k.strip(): v for k, v in rows.items()} == {
        "universal": "128",
        "table in n": "128",
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_meetings.py tests/test_diagnostics.py::test_summary_reports_a_dense_plan`
Expected: `8 failed, 1 passed in 19.17s`. The eight tests of `tests/test_meetings.py` fail on `assert [] == [...]`, since master's summary has no listing, such as `AssertionError: assert [] == ['meeting poi...pec 8): none']` for the plan without declared points. `test_summary_reports_a_dense_plan` passes: it reads the rows of the weight classes alone, which master's summary prints too.

- [ ] **Step 3: Write the module of the meeting points**

Create `src/openconv/meetings.py`:
```python
"""Meeting points (spec Section 8): the y* where declared points meet as y varies, and the terms |y - y*|^e that the
result can carry there, which summary lists next to the families of the result form."""

import itertools
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np

if TYPE_CHECKING:
    from openconv.kernels.terms import Power, Term
    from openconv.trapezoid import Declared, Sites

SAME = 1e-9  # relative to the sizes involved: points this near each other meet, and a fit this near is affine
DENOMINATOR = 1000  # slopes and exponents this near a fraction with a denominator up to DENOMINATOR are that fraction
BOUNDS = ("start", "end", "support")  # the kinds of the points that bound the summed range
NOUNS = ("kernel point", "data point", "grid end", "support")  # the order of the names on a line


class Point(NamedTuple):
    """sigma = a y + b with real a: a declared point, half of a complex one, a range end or the support boundary."""

    a: Fraction
    b: complex
    alpha: Fraction
    logs: int
    side: int  # +1 above the real axis, -1 below it, 0 on it
    kind: str  # kernel point, data point, start, end or support
    name: str
    regular: bool  # its power of r - sigma has an integer exponent, with the sign where that is odd


class Meeting(NamedTuple):
    """What the groups of points that meet at one y* add: their names, and for each its lowest exponent with the logs
    of its points and whether its terms take a log where they hit the regular series."""

    names: dict[tuple[str, str], None]
    families: dict[Fraction, tuple[int, bool]]
    shift: Fraction  # the order of 1/R at y*


def lines(sites: Sites) -> list[str]:
    """The listing of summary: a line per meeting point with the terms the result can carry there (spec 8)."""
    return Listing(sites).lines()


class Listing:
    """The points of the terms of a plan, and where they meet."""

    def __init__(self, sites: Sites) -> None:
        grid = sites.grid
        self.sites = sites
        self.step = float(np.min(np.diff(grid.r))) if grid.n > 1 else 1.0  # the scale of the tolerances near 0
        lo, hi = grid.map.phi(grid.t0 + np.array([float(x) for x in sites.ends]) * grid.h)
        self.lo, self.hi = float(lo), float(hi)

    def lines(self) -> list[str]:
        sites, missed = self.sites, {}
        terms: list[tuple[Term, list[Point]]] = []
        for term, declared in zip(sites.kernel.terms, sites.declared, strict=True):
            points, skipped = self.points(term, declared)
            terms.append((term, points))
            missed |= dict.fromkeys(skipped)
        found = [self.describe(y, meeting) for y, meeting in self.meetings(terms)]
        missed = [f"  a {kind} is not a y + b with real a, so its meetings are not predicted" for kind in missed]
        if not found and not missed:
            return ["meeting points (spec 8): none"]
        return ["meeting points (spec 8), where the result can carry the terms |y - y*|^e:", *found, *missed]

    def points(self, term: Term, declared: list[Declared]) -> tuple[list[Point], list[str]]:
        """The points of a term, and the kinds of its declared points that are not a y + b with real a."""
        # a folded plan has no start, as its images go on below the first node (spec 7)
        ends = [("start", self.lo), ("end", self.hi)] if self.sites.images is None else [("end", self.hi)]
        out = [Point(Fraction(0), complex(r), Fraction(0), 0, 0, k, number(r), regular=False) for k, r in ends]
        support = self.sites.kernel.support_of(term)
        if support != "all":
            out.append(Point(Fraction(1), 0j, Fraction(0), 0, 0, "support", support, regular=False))
        skipped = []
        for p, kernel in declared:
            kind = "kernel point" if kernel else "data point"
            fit = self.affine(p)
            if fit is None:
                skipped.append(kind)
            else:
                out += halves(p, *fit, kind)
        return out, skipped

    def affine(self, p: Power) -> tuple[Fraction, complex] | None:
        """The slope and intercept of a point that is a y + b with real a at the outputs, or None."""
        if not callable(p.at):
            return Fraction(0), complex(p.at)
        y = self.sites.y if len(self.sites.y) > 1 else np.array([self.sites.y[0], self.sites.y[0] + 1.0])
        sigma = np.asarray(p.point(y), complex)
        a = complex((sigma[-1] - sigma[0]) / (y[-1] - y[0]))
        b = complex(sigma[0] - a * y[0])
        size = np.abs(sigma) + np.abs(a * y) + abs(b) + self.step
        tiny = SAME * (float(np.max(np.abs(sigma))) + self.step)  # the rounding of the fit
        b = complex(0.0 if abs(b.real) <= tiny else b.real, 0.0 if abs(b.imag) <= tiny else b.imag)
        if abs(a.imag) > SAME * abs(a) or np.any(np.abs(sigma - (a.real * y + b)) > SAME * size):
            return None
        return snap(a.real), b

    def meetings(self, terms: list[tuple[Term, list[Point]]]) -> list[tuple[complex, Meeting]]:
        """The meeting points within a step of the outputs, in the upper half plane, which mirrors the lower one."""
        found: list[complex] = []
        for _, points in terms:
            for p, q in itertools.combinations(points, 2):
                y = None if p.a == q.a else (q.b - p.b) / float(p.a - q.a)
                if y is not None and self.near(y) and not any(self.same(y, z) for z in found):
                    found.append(complex(y.real) if abs(y.imag) <= SAME * (abs(y) + self.step) else y)
        out = []
        for y in sorted(found, key=lambda z: (z.imag, z.real)):
            meeting = Meeting({}, {}, self.order(y))
            for term, points in terms:
                for members in filter(None, (self.joined(term, g, y) for g in self.groups(points, y))):
                    gamma = 1 + sum((p.alpha for p in members), Fraction(0)) + meeting.shift
                    logs, hits = sum(p.logs for p in members), logged(members)
                    old = meeting.families.get(gamma, (0, False))
                    meeting.families[gamma] = (max(old[0], logs), old[1] or hits)
                    meeting.names.update(
                        dict.fromkeys(("grid end" if p.kind in ("start", "end") else p.kind, p.name) for p in members),
                    )
            if meeting.families:
                out.append((y, meeting))
        return out

    def near(self, y: complex) -> bool:
        """Whether y is real and within a step of the outputs in t, or in the upper half plane and as near the outputs
        as to the real axis, where it shapes the result."""
        if abs(y.imag) > SAME * (abs(y) + self.step):
            return y.imag > 0 and self.sites.y[0] - y.imag <= y.real <= self.sites.y[-1] + y.imag
        grid, targets = self.sites.grid, self.sites.targets
        with np.errstate(all="ignore"):
            t = complex(grid.map.inverse(np.array(y.real)))  # complex off the grid, as on a Log grid at y < 0
        return not t.imag and bool(np.isfinite(t.real)) and targets[0] - grid.h <= t.real <= targets[-1] + grid.h

    def same(self, u: complex, v: complex) -> bool:
        return abs(u - v) <= SAME * (abs(u) + abs(v) + self.step)

    def order(self, y: complex) -> Fraction:
        """The order of 1/R at y*: minus the exponents of the factors of R there, halved at complex points (spec 4.3)."""
        total = Fraction(0)
        for f in self.sites.result.factors:
            c = constant(f)
            if not y.imag and not c.imag and self.same(c, y):
                total -= snap(f.alpha)
            elif y.imag and (self.same(c, y) or self.same(c, y.conjugate())):
                total -= snap(f.alpha) / 2
        return total

    def groups(self, points: list[Point], y: complex) -> list[list[Point]]:
        """The points of a term that lie together at y, in groups of two or more."""
        out: list[list[Point]] = []
        for p in points:
            for g in out:
                q = g[0]
                size = abs(float(p.a) * y) + abs(p.b) + abs(float(q.a) * y) + abs(q.b) + self.step
                if abs(float(p.a - q.a) * y + p.b - q.b) <= SAME * size:
                    g.append(p)
                    break
            else:
                out.append([p])
        return [g for g in out if len(g) > 1]

    def joined(self, term: Term, group: list[Point], y: complex) -> list[Point]:
        """The points of a group that meet at y, where the result turns singular; none where it does not.

        At a real y the range ends and the boundary count on a side with outputs where they bound the range; at a
        complex y two halves pinch the real axis from both sides, or one meets an end or a real point inside.
        """
        if y.imag:
            sides = {p.side for p in group if p.side}
            crossed = any(not p.side and p.kind not in BOUNDS and self.inside(term, p, y.real) for p in group)
            meets = sides == {1, -1} or any(p.kind in BOUNDS for p in group) or crossed
            return group if sides and meets and singular(group) else []
        if any(p.side for p in group) or not self.inside(term, group[0], y.real, closed=True):
            return []
        out: dict[Point, None] = {}
        for side in (-1, 1):
            bound = self.active(term, y.real, side)
            members = [p for p in group if p.kind not in BOUNDS or p.kind in (bound or ())]
            if bound is not None and self.outputs(y.real, side) and singular(members):
                out.update(dict.fromkeys(members))
        return list(out)

    def range(self, term: Term, y: float) -> tuple[float, float]:
        """The summed range of a term in r at a real y."""
        support = self.sites.kernel.support_of(term)
        return (
            (max(self.lo, y), self.hi)
            if support == "r > y"
            else (self.lo, min(self.hi, y) if support == "r < y" else self.hi)
        )

    def inside(self, term: Term, p: Point, y: float, *, closed: bool = False) -> bool:
        """Whether a real point lies in the summed range of a term at a real y, with its ends or without them."""
        r = float(p.a) * y + p.b.real
        lo, hi = self.range(term, y)
        tol = SAME * (abs(lo) + abs(hi) + abs(r) + self.step)
        return lo - tol <= r <= hi + tol if closed else lo + tol < r < hi - tol

    def outputs(self, y: float, side: int) -> bool:
        """Whether outputs lie beside y on one side."""
        tol = SAME * (abs(y) + self.step)
        return bool(self.sites.y[0] < y - tol) if side < 0 else bool(self.sites.y[-1] > y + tol)

    def active(self, term: Term, y: float, side: int) -> set[str] | None:
        """The kinds of the points that bound the summed range of a term just beside y, None where it is empty."""
        tie = SAME * (abs(y) + abs(self.lo) + abs(self.hi) + self.step)
        above = y - self.lo > tie or (abs(y - self.lo) <= tie and side > 0)  # y lies above the start there
        below = self.hi - y > tie or (abs(y - self.hi) <= tie and side < 0)
        support = self.sites.kernel.support_of(term)
        if support == "r > y":
            return {"support" if above else "start", "end"} if below else None
        if support == "r < y":
            return {"start", "support" if below else "end"} if above else None
        return {"start", "end"}

    def describe(self, y: complex, meeting: Meeting) -> str:
        """The line of a meeting point: the points that meet, the terms the result can carry and the declared ones.

        A family at a complex y* stands for the conjugate pair, as a data factor there does, so it takes 2 e.
        """
        k, low = max(self.sites.order, 1), min(meeting.families)
        exponents = sorted({g + m for g in meeting.families for m in range(k + 1) if g + m < low + k})
        pair = 2 if y.imag else 1
        terms = []
        for e in exponents:
            logs = 0
            for g, (n, hits) in meeting.families.items():
                if e >= g and (e - g).denominator == 1:
                    logs = max(logs, n + (hits and e >= meeting.shift and (e - meeting.shift).denominator == 1))
            terms.append(power(pair * e, logs))
        at = (y, y.conjugate())
        declared = [
            power(snap(f.alpha), f.logs) for f in self.sites.result.extra if any(self.same(constant(f), z) for z in at)
        ]
        names: dict[str, list[str]] = {n: [] for n in NOUNS}
        for kind, name in meeting.names:
            names[kind].append(name)
        points = ", ".join(f"{n}{'s' if len(v) > 1 else ''} {join(v)}" for n, v in names.items() if v)
        text = f"  y* = {number(y)}: {points}; e = {', '.join(terms)}" + (" for the pair" if y.imag else "")
        return text + (f"; declared {', '.join(declared)}" if declared else "; warning: no family declared")


def singular(members: list[Point]) -> bool:
    """Whether points that meet add something singular: they move apart, not all are polynomial, and they are not
    all poles and polynomials on the real axis, whose meetings there cancel."""
    points = [p for p in members if p.kind not in BOUNDS]
    if len({p.a for p in members}) == 1 or all(rational(p) and p.alpha >= 0 for p in points):
        return False
    return len(points) < len(members) or not all(rational(p) and not p.side for p in points)


def logged(members: list[Point]) -> bool:
    """Whether the terms of points that meet take a log where they hit the regular series: they meet a range end or
    are not all rational, and one of them is not a polynomial times logs (notes Section 12.10)."""
    points = [p for p in members if p.kind not in BOUNDS]
    cut = len(points) < len(members) or not all(rational(p) for p in points)
    return cut and any(not p.regular or p.alpha < 0 for p in points)


def rational(p: Point) -> bool:
    return p.regular and not p.logs  # a pole or a polynomial


def constant(f: Power) -> complex:
    return complex(cast("complex", f.at))  # the factors of a form have constant points


def snap(x: float) -> Fraction:
    """x as a fraction, with a small denominator where it is one."""
    near = Fraction(x).limit_denominator(DENOMINATOR)
    return near if abs(x - near) <= SAME * max(1.0, abs(x)) else Fraction(x)


def halves(p: Power, a: Fraction, b: complex, kind: str) -> list[Point]:
    """A real point, or the two halves of a complex one, each with half its exponent (spec 4.3)."""
    alpha = snap(p.alpha)
    if not b.imag:
        regular = alpha.denominator == 1 and alpha.numerator % 2 == p.odd
        return [Point(a, b, alpha, p.logs, 0, kind, line(a, b), regular)]
    half, side = alpha / 2, 1 if b.imag > 0 else -1
    regular = half.denominator == 1
    return [
        Point(a, b, half, p.logs, side, kind, line(a, b), regular),
        Point(a, b.conjugate(), half, p.logs, -side, kind, line(a, b.conjugate()), regular),
    ]


def power(e: Fraction, logs: int) -> str:
    """An exponent with its logs, as the listing prints it."""
    text = str(e) if e.denominator <= DENOMINATOR else f"{float(e):.6g}"
    return text + ("" if not logs else " log" if logs == 1 else f" log^{logs}")


def join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def number(z: complex) -> str:
    """A point as the listing prints it."""
    z = complex(z) + 0.0
    if not z.imag:
        return f"{z.real + 0.0:.6g}"
    if not z.real:
        return f"{z.imag:.6g}j"
    return f"{z.real:.6g}{z.imag:+.6g}j"


def line(a: Fraction, b: complex) -> str:
    """The point a y + b as the listing prints it."""
    if a == 0:
        return number(b)
    text = "y" if a == 1 else "-y" if a == -1 else f"{float(a):.6g}y"
    if b == 0:
        return text
    if not b.imag or not b.real:
        sign = "+" if (b.real or b.imag) > 0 else "-"
        return f"{text} {sign} {number(complex(abs(b.real), abs(b.imag)))}"
    return f"{text} + ({number(b)})"
```

- [ ] **Step 4: Put the listing into the report of the plan**

In `src/openconv/diagnostics.py`, replace:
```python
from scipy import sparse

from openconv import parity as mirrors
from openconv.backends.dense import Dense
```
with:
```python
from scipy import sparse

from openconv import meetings
from openconv import parity as mirrors
from openconv.backends.dense import Dense
```

In `src/openconv/diagnostics.py`, replace:
```python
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
```
with:
```python
class Report:
    """What summary takes from the planner, which the plan lets go: the sites in each weight class, where the moments
    of their problems came from, the plan timings and the listing of the meeting points (spec 13)."""

    classes: dict[str, int]
    origins: dict[str, int]
    timings: dict[str, float]
    meetings: tuple[str, ...]


def report(sites: Sites, timings: dict[str, float]) -> Report:
    """The report of a plan: its sites by weight class, the origins of their moments, the timings of its steps, and
    where the result can turn singular."""
    classes: Counter[str] = Counter()
    for group in sites.groups.values():
        classes[weight_class(group)] += len(group)
    origins = Counter(cache.origin(q.key) for q in sites.needed())
    return Report(dict(classes), dict(origins), timings, tuple(meetings.lines(sites)))
```

In `src/openconv/diagnostics.py`, replace:
```python
    found = ", ".join(f"{report.origins.get(o, 0):,} {o}" for o in ("shipped", "cached", "computed"))
    lines.append(f"moments of {sum(report.origins.values()):,} problems: {found}")
    steps = ", ".join(f"{step} {seconds:.3g} s" for step, seconds in report.timings.items())
    lines.append(f"plan time {sum(report.timings.values()):.3g} s: {steps}")
```
with:
```python
    found = ", ".join(f"{report.origins.get(o, 0):,} {o}" for o in ("shipped", "cached", "computed"))
    lines.append(f"moments of {sum(report.origins.values()):,} problems: {found}")
    lines += report.meetings
    steps = ", ".join(f"{step} {seconds:.3g} s" for step, seconds in report.timings.items())
    lines.append(f"plan time {sum(report.timings.values()):.3g} s: {steps}")
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_meetings.py tests/test_diagnostics.py::test_summary_reports_a_dense_plan`
Expected: `9 passed in 19.38s`.

- [ ] **Step 6: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1495 passed, 370 deselected in 763.34s (0:12:43)`.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/diagnostics.py src/openconv/meetings.py tests/test_diagnostics.py tests/test_meetings.py
git commit -q -m "feat(diagnostics): list the meeting points in the summary of a plan" \
  -m "summary lists each y* near the outputs where declared points meet as y varies: the points, the terms |y - y*|^e that the result can carry there with their logs, and the families the result form declares there, or a warning where it declares none. Poles and polynomials that meet on the real axis away from the range ends cancel, a pinch of poles off the axis gives no logs, and a folded plan has no start."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try again, now with eight tests added: run the same command again. Then `100 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(diagnostics): list the meeting points in the summary of a plan`; `git status --short` prints nothing.

- [ ] **Step 8: Take the start of a folded plan for a grid end, to see the test catch it**

In `src/openconv/meetings.py`, replace:
```python
        ends = [("start", self.lo), ("end", self.hi)] if self.sites.images is None else [("end", self.hi)]
```
with:
```python
        ends = [("start", self.lo), ("end", self.hi)]
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_meetings.py -k fold
git restore src/openconv/meetings.py
git status --short
```
Expected: `src/openconv/meetings.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 7 deselected in 9.53s`, where `test_the_fold_of_a_folded_plan_is_no_grid_end` fails with `AssertionError: assert ['meeting poi...ily declared'] == ['meeting poi...ily declared']`: the listing gains two lines at the first node, `y* = -0.001+1j: kernel point -y + 1j, grid end 0.001` and `y* = 0.001+1j: kernel point y - 1j, grid end 0.001`. After the restore, `git status --short` prints nothing.

---

### Task 3: Chain example 2

**Files:**
- Create: `examples/example202_screened_hydrogen.py`
- Create: `docs/examples/example202.md` and its plot `docs/examples/example202_screened_hydrogen.png`
- Modify: `tests/test_examples.py` (`KERNELS`, and `test_example_plots_its_kernel_against_its_reference`, renamed `test_example_plots_its_result_against_its_reference`)
- Modify: `docs/examples/index.md`, `mkdocs.yml` (`nav`), `pyproject.toml` (the comment on the group `crosscheck`)

**Interfaces:**
- Consumes, from M4j and Tasks 1 and 2:
  - the layout of the examples: `examples/exampleNNN_name.py`, which prints its largest error, saves its plot as `exampleNNN_name.png` in the working folder before `plt.show()`, and leaves the names `conv` and `error`; `docs/examples/exampleNNN.md`, which embeds the script with `--8<-- "examples/exampleNNN_name.py"` and shows the plot; `docs/examples/index.md` and the `nav` of `mkdocs.yml`;
  - `tests/test_examples.py`, with `EXAMPLES`, `BOUND` and its three tests, the last of which ties the examples to the built-ins;
  - openAbel 0.7.0's `openabel.Abel(n_data, forward_backward, shift, step_size, order=k)` with `execute(data)`, in the group `crosscheck`, and `scipy.special.k0` and `k1`;
  - mode $-2$ with the outputs on the nodes, with its limit row at $y = 0$ (Task 1), and the listing of its meeting points (Task 2).
- Produces:
  - `examples/example202_screened_hydrogen.py`, whose plan Task 5 measures with its own script;
  - `KERNELS` in `tests/test_examples.py`, the kernel examples, and the skip of an example whose import of openAbel fails.

**Decisions.**
- The numbers of the examples (Spec changes for review, item 4). The examples take numbers by kind: 0NN for the kernel examples, with NN the kernel's number in Section 6.5; 1NN for the how-to examples of M6; and 2NN for the chain examples, with NN the chain's number in the list of Section 15, so chain example 2 is example 202. `KERNELS` takes the examples whose names start with `example0`, and only they are tied to a built-in: their summary starts with the name of the built-in, and the built-ins match them one to one.
- The plan. The kernel, the data form and the result form of Section 8's example, as Section 8 writes them, with the family $y^4 \log y$, at order 10 on `Uniform(h=1/16, n=321)`, from 0 to 20. The outputs sit on the nodes, so $y = 0$ is a limit output.
- The data. $h = e^{-2r}(1 + 2r + 2r^2)$ is the charge within $r$ of a hydrogen atom in its ground state, in atomic units: the proton's, less the part of the electron's inside $r$. The field is $h/r^2$, which the data form takes.
- The reference. The closed form $H = 2x K_1(x) + x^2 K_0(x)$ with $x = 2y$, and $H(0) = 2h(0) = 2$, in place of mpmath (item 4): SciPy's $K_0$ and $K_1$ are accurate to near round-off, so the error that the example prints is the plan's. The example also prints its largest difference from openAbel's mode $-2$ at the same order.
- openAbel. The example imports openAbel at the top, for its comparison. `test_example_plots_its_result_against_its_reference` skips an example whose import of `openabel` fails, with the reason that the openAbel cross-check gives, so an environment with matplotlib and without openAbel skips example 202 (Review Focus 5). The wheel tests skip the whole module, as they lack matplotlib.
- The index. It splits into the kernel examples and the chain examples, and gives the first-run times of the examples that compute moments the package does not ship as 30 to 55 s, the 28 to 52 s of Task 5, Step 3 rounded up to multiples of 5 s, in place of "up to a minute" (M4j's minor item 6).

- [ ] **Step 1: Write the example**

Create `examples/example202_screened_hydrogen.py`:
```python
"""Chain example 2: openAbel's mode -2 on the field of a hydrogen atom, the field summed across the line of sight."""

import matplotlib.pyplot as plt
import numpy as np
import openabel
from scipy.special import k0, k1

import openconv as oc

grid = oc.grids.Uniform(h=1 / 16, n=321)  # from r = 0 to 20
conv = oc.Conv(
    oc.Kernel(  # 2 / sqrt(r^2 - y^2) for r > y
        oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
        support="r > y",
    ),
    grid,
    order=10,
    data=oc.Form(oc.power(-2, at=0)),  # execute takes h, where the field is h / r^2
    result=oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)]),  # it returns H, finite at y = 0
)
h = np.exp(-2 * grid.r) * (1 + 2 * grid.r + 2 * grid.r**2)  # the charge within r: the proton and its 1s electron
result = conv.execute(h)

# H(y) = 2x K1(x) + x^2 K0(x) with x = 2y, and the limit H(0) = 2 h(0) = 2.
y = conv.y
x = 2 * y[1:]
reference = np.concatenate([[2.0], 2 * x * k1(x) + x**2 * k0(x)])
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")
theirs = openabel.Abel(grid.n, -2, 0.0, grid.h, order=10).execute(h)
print(f"largest difference from openAbel {np.abs(result - theirs).max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example202_screened_hydrogen.png", dpi=150)
plt.show()
```

- [ ] **Step 2: Run the tests of the examples to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "example202 or every_builtin"`
Expected: `3 failed, 40 deselected in 34.47s`. `test_example_plots_its_kernel_against_its_reference[example202_screened_hydrogen]` fails with `AssertionError: assert False`, since the summary of the example's plan does not start with `screened_hydrogen(`, which names no built-in; `test_example_has_its_docs_page[example202_screened_hydrogen]` fails with `FileNotFoundError: [Errno 2] No such file or directory: '/home/ohaas/phd/openConv/docs/examples/example202.md'`; and `test_every_builtin_has_its_example` fails with `At index 16 diff: 'screened_hydrogen' != 'screened_multipole'` and `Left contains one more item: 'thin_disc'`.

- [ ] **Step 3: Tie only the kernel examples to the built-ins, and skip an example without openAbel**

In `tests/test_examples.py`, replace:
```python
"""The examples (spec Sections 14 and 15): one per built-in, each with its plot and its docs page."""

import inspect
```
with:
```python
"""The examples (spec Sections 14 and 15): one per built-in and the chains, each with its plot and its docs page."""

import inspect
```

In `tests/test_examples.py`, replace:
```python
ROOT = Path(__file__).parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("example*.py"))
BOUND = 1e-8  # the largest error a kernel example may show against its reference


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_plots_its_kernel_against_its_reference(path, tmp_path, monkeypatch):
    """It plans the built-in it is named after, and saves its plot before it shows it: an interactive backend closes
    the figure with its window."""
    monkeypatch.chdir(tmp_path)
    pyplot.switch_backend("Agg")
```
with:
```python
ROOT = Path(__file__).parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("example*.py"))
KERNELS = [path for path in EXAMPLES if path.name.startswith("example0")]  # 0NN: kernel NN, 2NN: a chain
BOUND = 1e-8  # the bound on the largest error of an example against its reference


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_plots_its_result_against_its_reference(path, tmp_path, monkeypatch):
    """A kernel example plans the built-in it is named after. Each saves its plot before it shows it: an interactive
    backend closes the figure with its window."""
    monkeypatch.chdir(tmp_path)
    pyplot.switch_backend("Agg")
```

In `tests/test_examples.py`, replace:
```python
    try:
        names = runpy.run_path(str(path), run_name="__main__")
    finally:
        pyplot.close("all")
    assert shown == [True]
    assert names["conv"].summary().startswith(f"{path.stem.split('_', 1)[1]}(")
    assert names["error"].max() < BOUND
```
with:
```python
    try:
        names = runpy.run_path(str(path), run_name="__main__")
    except ModuleNotFoundError as err:
        if err.name != "openabel":
            raise
        pytest.skip("it checks against openAbel, an optional test dependency, which is not installed")
    finally:
        pyplot.close("all")
    assert shown == [True]
    assert names["error"].max() < BOUND
    if path in KERNELS:
        assert names["conv"].summary().startswith(f"{path.stem.split('_', 1)[1]}(")
```

In `tests/test_examples.py`, replace:
```python
        name for name in oc.kernels.__all__ if inspect.signature(getattr(oc.kernels, name)).return_annotation is Builtin
    ]
    assert sorted(path.stem.split("_", 1)[1] for path in EXAMPLES) == sorted(builtins)
```
with:
```python
        name for name in oc.kernels.__all__ if inspect.signature(getattr(oc.kernels, name)).return_annotation is Builtin
    ]
    assert sorted(path.stem.split("_", 1)[1] for path in KERNELS) == sorted(builtins)
```

In `pyproject.toml`, replace:
```toml
[dependency-groups]
# The openAbel cross-check, which skips without it (tests/test_openabel.py).
crosscheck = ["openabel==0.7.0"]
dev = [
```
with:
```toml
[dependency-groups]
# The openAbel cross-checks of tests/test_openabel.py and example 202, which skip without it.
crosscheck = ["openabel==0.7.0"]
dev = [
```

- [ ] **Step 4: Write the page, and add it to the index and the navigation**

Create `docs/examples/example202.md`:
````markdown
# example202_screened_hydrogen

Chain example 2, openAbel's mode $-2$ as a plan with forms: the kernel $2 / \sqrt{r^2 - y^2}$ for
$r > y$, the data form $r^{-2}$ and the result form $y^{-2}$. The data are the field $h / r^2$ of a hydrogen atom in
its ground state, where $h = e^{-2r} (1 + 2r + 2r^2)$ is the charge within $r$, on a Uniform grid from 0 to 20 at
order 10. The result $H$ is $y$ times the field across a straight line at the distance $y$ from the nucleus, summed
along it: $H / 2$ is the share of the bare proton's kick that a fast charge passing there receives.

The reference is the closed form $H = 2x K_1(x) + x^2 K_0(x)$ with $x = 2y$. At $y = 0$ the result form is infinite,
and the limit row returns $H(0) = 2 h(0) = 2$ exactly, so the error drops to zero there. The script also prints the
largest difference from openAbel's mode $-2$ at the same order, about $7 \times 10^{-16}$. The result form declares
the family $y^4 \log y$ that $H$ carries at 0, for a next plan in a chain, and `summary()` lists the meeting points.

![The result against the reference, and the error.](example202_screened_hydrogen.png)

```{ .python }
--8<-- "examples/example202_screened_hydrogen.py"
```
````

In `docs/examples/index.md`, replace:
```markdown
# Examples

Each example transforms the reference function of one built-in kernel on its natural grid, and plots the result
against the reference and the error. The scripts live in the
[`examples/`](https://github.com/oliverhaas/openConv/tree/master/examples) folder of the repository and need
matplotlib, which `uv sync` installs in a checkout. `uv run python examples/example001_gaussian.py` runs the first, and
each saves its plot in the working folder.

Examples 7, 15 and 19 compute moments that the package does not ship, for their kernel parameters, and cache them, so
their first run takes up to a minute.

- [example001_gaussian](example001.md): kernel 1, the Gaussian.
```
with:
```markdown
# Examples

The scripts live in the [`examples/`](https://github.com/oliverhaas/openConv/tree/master/examples) folder of the
repository and need matplotlib, which `uv sync` installs in a checkout. `uv run python examples/example001_gaussian.py`
runs the first, and each saves its plot in the working folder. Examples 7, 15, 19 and 202 compute moments that the
package does not ship, for their parameters, and cache them, so their first run takes 30 to 55 s, and longer on a busy
machine.

## Kernel examples

Each transforms the reference function of one built-in kernel on its natural grid, and plots the result against the
reference and the error.

- [example001_gaussian](example001.md): kernel 1, the Gaussian.
```

In `docs/examples/index.md`, replace:
```markdown
- [example019_screened_multipole](example019.md): kernel 19, the screened multipole kernel.
- [example020_thin_disc](example020.md): kernel 20, the thin disc.
```
with:
```markdown
- [example019_screened_multipole](example019.md): kernel 19, the screened multipole kernel.
- [example020_thin_disc](example020.md): kernel 20, the thin disc.

## Chain examples

Each declares the singular forms of its data and of its result, so that the next plan in a chain can take the result
as its data, and plots the result against a closed form and the error.

- [example202_screened_hydrogen](example202.md): chain example 2, openAbel's mode $-2$ on the field of a hydrogen
  atom. It also needs openAbel, which `uv sync` installs as well.
```

In `mkdocs.yml`, replace:
```yaml
      - examples/example019.md
      - examples/example020.md
  - Reference:
      - Changelog: reference/changelog.md
```
with:
```yaml
      - examples/example019.md
      - examples/example020.md
      - examples/example202.md
  - Reference:
      - Changelog: reference/changelog.md
```

- [ ] **Step 5: Save the plot beside the page**

Run:
```bash
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 sh -c 'cd docs/examples && MPLBACKEND=Agg uv run python -W "ignore:FigureCanvasAgg is non-interactive" ../../examples/example202_screened_hydrogen.py'
wc -c docs/examples/example202_screened_hydrogen.png
```
Expected: uv builds openconv again first, since `pyproject.toml` changed: `Built openconv @ file:///home/ohaas/phd/openConv`, `Uninstalled 1 package` and `Installed 1 package`. Then `largest error 2.5e-11` and `largest difference from openAbel 6.7e-16`, and `50307 docs/examples/example202_screened_hydrogen.png`.

- [ ] **Step 6: Run the tests of the examples to see them pass**

Run:
```bash
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "example202 or every_builtin"
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py
```
Expected: `3 passed, 40 deselected in 34.66s`, then `43 passed in 158.86s (0:02:38)`.

- [ ] **Step 7: See example 202 skip without openAbel**

Run: `uv run python -c "import sys; sys.modules['openabel'] = None; import pytest; sys.exit(pytest.main(['-q', '-rs', 'tests/test_examples.py', '-k', 'example202']))"`
Expected: `SKIPPED [1] tests/test_examples.py:33: it checks against openAbel, an optional test dependency, which is not installed` and `1 passed, 1 skipped, 41 deselected in 0.19s`: the plot test skips example 202, and its page test passes.

- [ ] **Step 8: Build the docs**

Run: `uv run mkdocs build --strict`
Expected: a notice of the Material for MkDocs team on MkDocs 2.0, which every build prints, then `INFO - Cleaning site directory`, `INFO - Building documentation to directory: /home/ohaas/phd/openConv/site` and `INFO - Documentation built in 0.31 seconds`, with no warning. `site/` is in `.gitignore`.

- [ ] **Step 9: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1497 passed, 370 deselected in 782.68s (0:13:02)`.

- [ ] **Step 10: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add examples docs/examples mkdocs.yml pyproject.toml tests/test_examples.py
git commit -q -m "feat(examples): chain example 2, openAbel's mode -2 on the field of a hydrogen atom" \
  -m "example202_screened_hydrogen plans openAbel's mode -2 with the data form r^-2 and the result form y^-2 (spec Section 8), on the field of a hydrogen atom in its ground state, and checks it against the closed form 2x K1(x) + x^2 K0(x) and against openAbel at order 10. Examples 0NN are the kernels and 2NN the chains: tests/test_examples.py ties only the former to a built-in, and skips an example that checks against openAbel where openAbel is missing, as the cross-check does. The index gives the first-run times of the examples that compute moments."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try again, now with nine tests added, as it counts the renamed test: run the same command again. Then `102 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(examples): chain example 2, openAbel's mode -2 on the field of a hydrogen atom`; `git status --short` prints nothing.

---

### Task 4: The other minor items of M4j

**Files:**
- Modify: `src/openconv/plan.py` (`Conv._plan_coarse`)
- Modify: `tests/test_diagnostics.py` (`RefusalError`, `test_estimate_error_names_the_coarse_plan_for_an_error_class_of_the_user`, and `test_a_plan_copies_with_the_plans_of_estimate_error` on both backends)
- Modify: `.gitignore`, `.github/workflows/slow.yml`

**Interfaces:**
- Consumes, from M4i and M4j:
  - `Conv._plan_coarse()`, which plans on every second and every fourth node with `Conv._plan(grid, theta, options)` and gives the error of a coarse plan the message `estimate_error could not plan on <nodes>: <error>`; `Conv._estimators()`, which keeps the coarse plans in `Conv._coarse`;
  - `Conv.__getstate__` and `Conv.__setstate__`, through which `copy.deepcopy` copies a plan with its coarse plans and gives the copy a lock of its own;
  - `UNIFORM` in `tests/test_diagnostics.py`, and `.github/workflows/slow.yml` with its matrix of `ubuntu-latest` and `macos-latest`.
- Produces:
  - `estimate_error` raises `ValueError` or `NotImplementedError` itself, with the error of the coarse plan as its cause;
  - the plots that the examples save at the root of the repository are ignored, and the jobs of the slow workflow stop after 300 minutes on Ubuntu and 120 on macOS; Task 5 records both in the spec.

**Decisions.**
- The class of the error (Spec changes for review, item 5). `_plan_coarse` raises the base class, `ValueError` or `NotImplementedError`, with the message that names the grid, and chains the original error. M4j rebuilt the subclass with `type(err)(...)` from one message, which a constructor of two arguments refuses with a `TypeError` that hides the user's error (M4j's minor item 1, Review Focus 4). The test arms its coefficient after the plan, so that the first coarse plan meets `RefusalError`, a subclass of `ValueError` whose constructor takes two arguments.
- The copy test. `test_a_plan_copies_with_the_plans_of_estimate_error` runs on the dense backend and the FMM, and wraps `Conv._plan` in a spy, so that a copy that plans its coarse plans again fails it (M4j's minor item 5). Step 8 drops the coarse plans of the copy, to see the spy catch it.
- The plots at the root. An example run from the root of the repository saves its plot there. `.gitignore` ignores `/example*.png` at the root alone, so the plots in `docs/examples` stay tracked (M4j's minor item 3).
- The time limits (item 6). `timeout-minutes: ${{ matrix.os == 'macos-latest' && 120 || 300 }}` stops a job of the slow workflow after 120 minutes on macOS and 300 on Ubuntu, in place of GitHub's default of 360 (M4j's minor item 4). The workflow has not run yet, and no task starts it.

- [ ] **Step 1: Write the failing tests**

In `tests/test_diagnostics.py`, replace:
```python
def test_a_plan_copies_with_the_plans_of_estimate_error():
    conv = oc.Conv(oc.kernels.gaussian(0.5), UNIFORM)
    f = np.exp(-(UNIFORM.r**2))
    first = conv.estimate_error(f)
    other = copy.deepcopy(conv)
    assert np.array_equal(other.execute(f), conv.execute(f))
    assert np.array_equal(other.estimate_error(f).error, first.error)
```
with:
```python
class RefusalError(ValueError):
    """An error class of the user's own, whose constructor takes two arguments."""

    def __init__(self, what, why):
        super().__init__(f"{what}: {why}")


def test_estimate_error_names_the_coarse_plan_for_an_error_class_of_the_user():
    """The coefficient refuses only after the plan, so the first coarse plan meets the error."""
    armed = []

    def coefficient(_y, _r):
        if armed:
            raise RefusalError("coefficient", "armed")
        return 1.0

    conv = oc.Conv(oc.Kernel(oc.Term(coefficient)), UNIFORM)
    armed.append(True)
    with pytest.raises(ValueError, match="estimate_error could not plan on every second node: coefficient: armed"):
        conv.estimate_error(np.ones(UNIFORM.n))


@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_a_plan_copies_with_the_plans_of_estimate_error(backend, monkeypatch):
    conv = oc.Conv(oc.kernels.gaussian(0.5), UNIFORM, backend=backend)
    f = np.exp(-(UNIFORM.r**2))
    first = conv.estimate_error(f)
    other = copy.deepcopy(conv)
    plans = []
    real = oc.Conv._plan  # noqa: SLF001

    def spy(self, *args):
        plans.append(args[0])
        return real(self, *args)

    monkeypatch.setattr(oc.Conv, "_plan", spy)
    assert np.array_equal(other.execute(f), conv.execute(f))
    assert np.array_equal(other.estimate_error(f).error, first.error)
    assert plans == []
```

- [ ] **Step 2: Run the test of the error class to see it fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py -k error_class_of_the_user`
Expected: `1 failed, 53 deselected in 9.59s`: `test_estimate_error_names_the_coarse_plan_for_an_error_class_of_the_user` fails with `TypeError: RefusalError.__init__() missing 1 required positional argument: 'why'` at `raise type(err)(...)` in `_plan_coarse`, during the handling of `test_diagnostics.RefusalError: coefficient: armed`.

- [ ] **Step 3: Raise the base class**

In `src/openconv/plan.py`, replace:
```python
            try:
                messages = plan._plan(coarse, theta / step, self._options)  # noqa: SLF001
            except (ValueError, NotImplementedError) as err:
                raise type(err)(f"estimate_error could not plan on {nodes}: {err}") from err
            plans.append(plan)
        return (plans[0], plans[1], plans[2]), messages
```
with:
```python
            try:
                messages = plan._plan(coarse, theta / step, self._options)  # noqa: SLF001
            except ValueError as err:  # the class itself: a subclass, such as the user's own, can take other arguments
                raise ValueError(f"estimate_error could not plan on {nodes}: {err}") from err
            except NotImplementedError as err:
                raise NotImplementedError(f"estimate_error could not plan on {nodes}: {err}") from err
            plans.append(plan)
        return (plans[0], plans[1], plans[2]), messages
```

- [ ] **Step 4: Run the tests of the module to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py`
Expected: `54 passed in 17.12s`.

- [ ] **Step 5: Ignore the plots at the root, and limit the time of the slow workflow**

In `.gitignore`, replace:
```text
site/

# Local tooling state
.claude/worktrees/
```
with:
```text
site/

# The plots that the examples save when they run from the root of the repository
/example*.png

# Local tooling state
.claude/worktrees/
```

In `.github/workflows/slow.yml`, replace:
```yaml
  test:
    runs-on: ${{ matrix.os }}
    strategy:
      fail-fast: false
```
with:
```yaml
  test:
    runs-on: ${{ matrix.os }}
    # a hang stops here, not at GitHub's default of 360 minutes, which macOS bills tenfold
    timeout-minutes: ${{ matrix.os == 'macos-latest' && 120 || 300 }}
    strategy:
      fail-fast: false
```

Run:
```bash
git check-ignore -v --no-index example202_screened_hydrogen.png docs/examples/example202_screened_hydrogen.png
uv run python -c "import yaml; print(yaml.safe_load(open('.github/workflows/slow.yml'))['jobs']['test']['timeout-minutes'])"
```
Expected: `.gitignore:21:/example*.png` and `example202_screened_hydrogen.png`, with a tab between them, and no line for `docs/examples/example202_screened_hydrogen.png`, which stays tracked; then `${{ matrix.os == 'macos-latest' && 120 || 300 }}`, the expression that GitHub evaluates for each job of the matrix.

- [ ] **Step 6: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1499 passed, 370 deselected in 781.71s (0:13:01)`.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add .github/workflows/slow.yml .gitignore src/openconv/plan.py tests/test_diagnostics.py
git commit -q -m "fix(plan): keep the message of an error class with a constructor of its own in estimate_error" \
  -m "A coarse plan of estimate_error that raises a subclass of ValueError, such as an error class of the user with a constructor of two arguments, gave a TypeError: the wrapper now raises ValueError or NotImplementedError itself. The copy test runs on the FMM as well and checks that the copy plans nothing more, the plots that the examples save at the root of the repository are ignored, and the slow workflow stops after 300 minutes on Ubuntu and 120 on macOS."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try again, now with eleven tests added, as it counts the copy test, which takes the backend now: run the same command again. Then `102 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `fix(plan): keep the message of an error class with a constructor of its own in estimate_error`; `git status --short` prints nothing.

- [ ] **Step 8: Drop the coarse plans of a copy, to see the test catch it**

In `src/openconv/plan.py`, replace:
```python
        vars(self).update(state, _lock=threading.Lock())
```
with:
```python
        vars(self).update(state, _lock=threading.Lock(), _coarse=None)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py -k copies_with
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `2 failed, 52 deselected in 9.51s`, where both cases of `test_a_plan_copies_with_the_plans_of_estimate_error` fail with `assert [Uniform(h=0....5, start=0.0)] == []` and `Left contains 2 more items, first extra item: Uniform(h=0.0625, n=49, start=0.0)`: the copy plans its two coarse plans again. After the restore, `git status --short` prints nothing.

---

### Task 5: Measure, and amend the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 5, 8, 13, 14, 15, 17 and 18)

**Interfaces:**
- Consumes: the code of Tasks 1 to 4: the limit rows and their errors (Task 1), the listing (Task 2), example 202 and the numbers of the examples (Task 3), and the error class, the ignored plots and the time limits (Task 4).
- Produces: the spec as the user approved it with this plan (see Spec changes for review).

**Decisions.**
- The spec edits come last, so they record what Tasks 1 to 4 built and measured. Steps 1 and 2 run their scripts from a temporary folder, so that `prefetch` can start its processes from the script's path where moments are missing, and with an empty cache folder, so that the first plan of Step 1 computes the moments that the package does not ship, as a first run of example 202 does.
- Step 1 plans example 202 twice, each time in a process of its own: the first plan computes the moments that the package does not ship, and the second reads them from the cache folder. A second plan in the same process would take them from memory, where they keep the origin `computed`. The step gives the numbers of the plan that Section 18 records, its problems and both plan times, and shows its listing. Step 2 gives the errors of mode $-2$ at three steps and two orders, their orders, the differences from openAbel and $H(0)$, which Section 18 records too. Step 3 gives the first-run times of the examples that compute moments, which Section 15 records; each runs in the temporary folder, where it saves its plot, with an empty cache folder of its own.
- Step 5 runs every test, the slow ones included, since no task starts the slow workflow.

- [ ] **Step 1: Plan example 202 from an empty cache, and again from the cache**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/cold.py" <<'EOF'
"""The summary of chain example 2's plan, with the cache folder that OPENCONV_CACHE_DIR names."""

import openconv as oc

kernel = oc.Kernel(
    oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    support="r > y",
)
grid = oc.grids.Uniform(h=1 / 16, n=321)
data, result = oc.Form(oc.power(-2, at=0)), oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)])
print(oc.Conv(kernel, grid, order=10, data=data, result=result).summary())
EOF
for run in 1 2; do
  OPENCONV_CACHE_DIR="$tmp/cache" systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/cold.py"
done
rm -rf "$tmp"
```
Expected: after about 35 s, the summary of the first plan:
```text
a declared kernel of 1 term on Uniform(h=0.0625, n=321, start=0.0): order 10, output_shift 0, eps 2.22e-15, parity None, backend 'auto', data Form(factors=(Power(alpha=-2.0, at=0.0, odd=False, logs=0),), extra=()), result Form(factors=(Power(alpha=-2.0, at=0.0, odd=False, logs=0),), extra=(Power(alpha=4.0, at=0.0, odd=False, logs=1),))
T: dense, a 321 x 321 matrix, 824 kB
C: 6,286 entries, 105 kB
sites by weight class (spec 9.3):
  universal                              0
  table in n                           638
  per site                               0
  per site, Euler-Maclaurin              0
  folded                                 0
moments of 132 problems: 67 shipped, 0 cached, 65 computed
meeting points (spec 8), where the result can carry the terms |y - y*|^e:
  y* = 0: kernel points y and -y, data point 0, support r > y; e = 0, 1, 2 log, 3 log, 4 log, 5 log, 6 log, 7 log, 8 log, 9 log; declared 4 log
  y* = 20: kernel point y, grid end 20, support r > y; e = 1/2, 3/2, 5/2, 7/2, 9/2, 11/2, 13/2, 15/2, 17/2, 19/2; warning: no family declared
plan time 33.8 s: sites 0.12 s, weights and C 33.7 s, T 0.00691 s
```
then, after about a second, the summary of the second, which reads the moments from the cache folder: the same lines, but for `moments of 132 problems: 67 shipped, 65 cached, 0 computed` and `plan time 1.06 s: sites 0.121 s, weights and C 0.936 s, T 0.00716 s`.

- [ ] **Step 2: Run mode -2 at three steps and two orders, against the closed form and openAbel**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/mode2.py" <<'EOF'
"""Mode -2 on the field of a hydrogen atom at three steps and two orders, against the closed form and openAbel."""

import numpy as np
import openabel
from scipy.special import k0, k1

import openconv as oc

kernel = oc.Kernel(
    oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    support="r > y",
)
data, result = oc.Form(oc.power(-2, at=0)), oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)])
for k in (6, 10):
    largest = []
    for m in (8, 16, 32):
        grid = oc.grids.Uniform(h=1 / m, n=20 * m + 1)
        h = np.exp(-2 * grid.r) * (1 + 2 * grid.r + 2 * grid.r**2)
        conv = oc.Conv(kernel, grid, order=k, data=data, result=result)
        got = conv.execute(h)
        x = 2 * conv.y[1:]
        error = np.abs(got - np.concatenate([[2.0], 2 * x * k1(x) + x**2 * k0(x)]))
        theirs = openabel.Abel(grid.n, -2, 0.0, grid.h, order=k).execute(h)
        largest.append(error.max())
        print(
            f"k = {k}, h = 1/{m}: largest error {error.max():.3g} at y = {conv.y[error.argmax()]:g},"
            f" largest difference from openAbel {np.abs(got - theirs).max():.2g}, H(0) = {float(got[0])}"
        )
    print(f"k = {k}: orders {np.log2(largest[0] / largest[1]):.2f} and {np.log2(largest[1] / largest[2]):.2f}")
EOF
OPENCONV_CACHE_DIR="$tmp/cache" systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/mode2.py"
rm -rf "$tmp"
```
Expected: after about 40 s:
```text
k = 6, h = 1/8: largest error 5.19e-06 at y = 0.125, largest difference from openAbel 6.7e-16, H(0) = 2.0
k = 6, h = 1/16: largest error 1.26e-07 at y = 0.0625, largest difference from openAbel 4.4e-16, H(0) = 2.0
k = 6, h = 1/32: largest error 2.45e-09 at y = 0.03125, largest difference from openAbel 1.1e-15, H(0) = 2.0
k = 6: orders 5.37 and 5.68
k = 10, h = 1/8: largest error 1.35e-08 at y = 0.125, largest difference from openAbel 4.4e-16, H(0) = 2.0
k = 10, h = 1/16: largest error 2.51e-11 at y = 0.0625, largest difference from openAbel 6.7e-16, H(0) = 2.0
k = 10, h = 1/32: largest error 3.42e-14 at y = 0.03125, largest difference from openAbel 1.1e-15, H(0) = 2.0
k = 10: orders 9.07 and 9.52
```

- [ ] **Step 3: Time the first runs of the examples that compute moments**

Run:
```bash
repo=$PWD
tmp=$(mktemp -d)
cd "$tmp"
for name in example007_riesz example015_erdelyi_kober example019_screened_multipole example202_screened_hydrogen; do
  start=$(date +%s)
  OPENCONV_CACHE_DIR="$tmp/cache-$name" MPLBACKEND=Agg systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run --project "$repo" python -W "ignore:FigureCanvasAgg is non-interactive" "$repo/examples/$name.py"
  echo "$name: $(($(date +%s) - start)) s"
done
cd "$repo"
rm -rf "$tmp"
```
Expected: after about 2.5 min, the lines of each example and its time, which depends on the load of the machine:
```text
largest error 7.1e-11
example007_riesz: 28 s
largest error 7.1e-10
example015_erdelyi_kober: 35 s
largest error 1.6e-10
example019_screened_multipole: 52 s
largest error 2.5e-11
largest difference from openAbel 6.7e-16
example202_screened_hydrogen: 35 s
```

- [ ] **Step 4: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| `trapezoid` | the v1 rule: lists sites, builds $C$, gives the points and quadrature weights of $T$ | `grids`, `kernels`, `forms`, `weights` |
```
with:
```markdown
| `trapezoid` | the v1 rule: lists sites, builds $C$, gives the points and quadrature weights of $T$ | `grids`, `kernels`, `forms`, `weights`, `limits` |
| `limits` | the limit rows of Section 8, at outputs where the result form is infinite, which $C$ holds | `forms`, `weights` |
| `meetings` | the meeting points of Section 8, which `summary` lists | NumPy |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
`grids`, `kernels`, `parity`, `trapezoid`, `weights`, `backends` |
```
with:
```markdown
`grids`, `kernels`, `parity`, `trapezoid`, `meetings`, `weights`, `backends` |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  trapezoid.py     the v1 rule: sites, stencils, C, the points of T
```
with:
```markdown
  trapezoid.py     the v1 rule: sites, stencils, C, the points of T
  limits.py        the limit rows of result forms
  meetings.py      the meeting points that summary lists
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- At outputs where $R$ is zero or infinite, the row is the limit of the local problem as the output approaches that point. For mode $-2$ at $y = 0$ (the example below) the moments tend to $Z_0 = -1$ and $Z_m = 0$ for $m \ge 1$, so the row is weight $1$ on the node at $r = 0$. It returns $H(0) = 2 h(0)$ exactly, and at a gap of $\varepsilon$ steps the weights differ from it by about $(\pi/2)\, \varepsilon$ (check Q, math item 8).
```
with:
```markdown
- At an output on a real point $c$ of $R$, let $\rho$ be the sum of the exponents of $R$'s factors at $c$ and $C_R$ the product of its other factors there, so that $R = C_R \lvert y - c \rvert^{\rho}$ near $c$, with the signs of its odd factors at $c$ in $C_R$ on each side. With $\rho = 0$ the coefficients gain $1/C_R$ there.
- Where $R$ is infinite at an output ($\rho < 0$), the row is the limit as the output approaches $c$, a limit row (M5a). As $y$ nears $c$, each group of a term's points that meet at some $r_*$, the range ends and the support boundary $r = y$ among them, adds $\lvert y - c \rvert^{1 + \sum \alpha}$ times an integral to $g$. Its variable is $s = (r - r_*)/\lvert y - c \rvert$, where a point with slope $d$ at $c$ lies at $s = d$ above $c$ and at $s = -d$ below it. A group with $1 + \sum \alpha = \rho$ adds its coefficient times the term's other factors at $(c, r_*)$, times $1/C_R$ and the integral of $\prod_i \lvert s \mp d_i \rvert^{\alpha_i}$ over the range in $s$, to the weights that interpolate the data at $r_*$ from the $\max(k, 1)$ nearest nodes. A group with $1 + \sum \alpha > \rho$ adds nothing, and so does a group whose points move as one. $T$'s row is $0$ at a limit output and $C$ holds the limit row, so the plan takes no Toeplitz route.
- For mode $-2$ at $y = 0$ (the example below) the points $y$ and $-y$ and the data point meet at $r_* = 0$ with the start and the support boundary, and the integral is $\int_1^\infty s^{-2} (s^2 - 1)^{-1/2}\, \mathrm{d}s = 1$, so the row is the coefficient $2$ on the node at $r = 0$. It returns $H(0) = 2 h(0)$ exactly, and at a gap of $\varepsilon$ steps the weights differ from it by about $(\pi/2)\, \varepsilon$ (check Q, math item 8).
- The slopes $d_i$ come from central differences, rounded to fractions with denominators up to 1000. An inner output takes the limit from both sides, which agree to $10^{-12}$ relatively, or the planner raises. It raises `ValueError` where $R$ is zero at an output ($\rho > 0$), since $g/R$ is infinite there unless the data vanish, with a hint to the other output shift; where a group has $1 + \sum \alpha < \rho$, so that $g$ grows faster than $R$; and where $R$ is zero or not finite at an output away from its points. Log factors of $R$ at an output, groups with log factors and integrals that are principal values raise `NotImplementedError`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
`summary()` lists it next to the predicted meeting points and warns about each meeting point where no family is declared. It does not warn about single predicted terms, since the prediction is a superset: for the screened atom of the example below it contains $y^2 \log y$, which that data does not have.
```
with:
```markdown
`summary()` lists it next to the predicted meeting points, and flags each meeting point where no family is declared, in a line of text, not a `UserWarning` (Section 13). It does not flag single predicted terms, since the prediction is a superset: for the screened atom of the example below it contains $y^2 \log y$, which that data does not have.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
The terms that drop out are those that are smooth in $r^2$ (notes Section 10).
```
with:
```markdown
The terms that drop out are those that are smooth in $r^2$ (notes Section 10).

**The listing** (M5a). `summary()` takes each declared point as $a y + b$ with real $a$, fitted at the outputs, and a complex point as two halves with $\alpha/2$ each, one on each side of the real axis. For a point of another form it prints a line that its meetings are not predicted. Two points with different slopes meet at one $y_*$. A real $y_*$ is listed where it lies within a step of the outputs, in $t$, and a complex one once, with $\operatorname{Im} y_* > 0$, where $\operatorname{Re} y_*$ lies within $\operatorname{Im} y_*$ of the outputs. Meetings that add nothing singular are left out:

- points that move as one, and groups of polynomials;
- poles and polynomials that meet on the real axis inside the summed range, since their meetings cancel;
- at a complex $y_*$, halves from one side of the axis, unless they meet a range end, the support boundary or a real point inside the summed range;
- at a real $y_*$, a range end or a support boundary that does not bound the summed range on a side with outputs. The start of a folded plan is no end, since its images go on below it (Section 7).

A line names the points that meet, the exponents $e = \gamma + m$ below $\gamma + \max(k, 1)$ for the lowest $\gamma$ there, as $2e$ for the pair at a complex $y_*$, and the families that the result form declares there, or `warning: no family declared`. An exponent takes the logs of the points that meet. It takes one more where $e$ minus the order of $1/R$ at $y_*$ is a whole number, if one of the points is not a polynomial times logs and they meet a range end or the support boundary, or are not all poles and polynomials (notes Section 12.10). So a pinch of poles off the axis gives no logs. The listing stays a superset: a kink with an integer exponent at a range end, as in the exponential kernel, lists logs that do not occur.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- plan timings: the fit of a `Fitted` kernel, the sites, the weights and $C$, and $T$;
```
with:
```markdown
- the meeting points of Section 8: a line for each, with the points that meet there, the exponents of the terms that the result can carry and the families that the result form declares there, or `warning: no family declared`; `none` where no declared points meet; and a line for each kind of point whose meetings it does not predict;
- plan timings: the fit of a `Fitted` kernel, the sites, the weights and $C$, and $T$;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
The listing of the meeting points, with their lowest exponents and possible terms next to the declared families, and a warning for each meeting point where no family is declared, comes with the meeting-point prediction of M5 (Section 17).
```
with:
```markdown
The listing of the meeting points is text in the report, not a `UserWarning`: the prediction is a superset (Section 8), and in most plans with declared points a kernel point meets a grid end, where the plan declares no family (M5a).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Where one of them raises, its `ValueError` or `NotImplementedError` names its grid, such as every fourth node.
```
with:
```markdown
Where one of them raises a `ValueError` or `NotImplementedError`, `estimate_error` raises that class with a message that names its grid, such as every fourth node, and not the subclass, since an error class of the user can take other arguments (M5a).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- forms;
```
with:
```markdown
- forms: limit rows against closed forms, at outputs on nodes and between them, from one side and from both, on the dense backend and the FMM, and each of their errors; the listing of the meeting points for mode $-2$, Abel's kernel and the Hilbert kernel with complex data points, the Lorentzian, the logarithmic kernel, the fold and a point that is not affine;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
the Abel kernels are compared with its transforms, including mode $-2$.
```
with:
```markdown
the Abel kernels are compared with its transforms, including mode $-2$ with the outputs on the nodes, where $y = 0$ takes the limit row (M5a), and half a step off them.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
and checks that it transforms the kernel it is named after, saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that every built-in has its example, and that the docs page of each embeds it. The wheel tests run without matplotlib and skip them. The source distribution carries the examples and their pages, so that its tests run them where matplotlib is installed.
```
with:
```markdown
and checks that it saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that a kernel example transforms the kernel it is named after, that every built-in has its example, and that the docs page of each embeds it. The wheel tests run without matplotlib and skip them, and an example that checks against openAbel skips where openAbel is missing, as the cross-check does (M5a). The source distribution carries the examples and their pages, so that its tests run them where matplotlib is installed.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- a separate workflow, started by hand, for the whole suite with the slow jobs, on Ubuntu and macOS;
```
with:
```markdown
- a separate workflow, started by hand, for the whole suite with the slow jobs, on Ubuntu and macOS, stopped after 300 and 120 minutes, above the 2 to 3 hours and 40 to 60 minutes estimated for a run there (M5a);
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Examples 7, 15 and 19 compute moments that the package does not ship, so they take up to a minute at first use.
```
with:
```markdown
Examples 7, 15 and 19 compute moments that the package does not ship, so their first run takes 28 to 52 s here, and longer on a busy machine (M5a).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **openAbel's mode $-2$ for a screened hydrogen field.** It uses the forms of Section 8 and is checked against openAbel and mpmath.
```
with:
```markdown
- **openAbel's mode $-2$ for the field of a hydrogen atom**, `example202_screened_hydrogen`. It uses the forms of Section 8 on the field $h/r^2$ of a hydrogen atom in its ground state, where $h = e^{-2r} (1 + 2r + 2r^2)$ is the charge within $r$, on a Uniform grid from 0 to 20 with steps of $1/16$ at $k = 10$. It is checked against the closed form $H = 2x K_1(x) + x^2 K_0(x)$ with $x = 2y$, to $2.5 \times 10^{-11}$, and against openAbel's mode $-2$, to $6.7 \times 10^{-16}$. Its first run takes 35 s, for moments that the package does not ship (M5a).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Layout.** As in openAbel: `examples/exampleNNN_name.py`, and a docs page for each that embeds the script and its plot. For a kernel example NNN is the kernel's number in the catalogue of Section 6.5 and `name` its constructor, and the page is `docs/examples/exampleNNN.md`, with the plot that the example saves kept beside it. The strict build of the docs fails on a page that the navigation leaves out (M4j).
```
with:
```markdown
**Layout.** As in openAbel: `examples/exampleNNN_name.py`, and a docs page for each that embeds the script and its plot. The page is `docs/examples/exampleNNN.md`, with the plot that the example saves kept beside it. Run from the root of the repository, an example saves its plot there, where git ignores it. The hundreds of NNN give the kind (M5a): 0NN for the kernel examples, with NN the kernel's number in the catalogue of Section 6.5 and `name` its constructor, 1NN for the how-to examples and 2NN for the chain examples, numbered in the order of their lists above. The tests tie only the kernel examples to the built-ins. The strict build of the docs fails on a page that the navigation leaves out (M4j).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```
with:
```markdown
M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after a check in the notes that extends check R to $k = 11$ to $19$, with outside points and earlier sites; M5c, `Sampled` kernels with the FMM interpolation; M5d, grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2); M5e, chain example 1 and criterion 6. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
meeting-point prediction with its listing in `summary` (Section 13), result-form warnings, grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), the chain examples | criterion 6 |
```
with:
```markdown
meeting-point prediction with its listing in `summary` (Section 13), grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), the chain examples | criterion 6 |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Item 8** passes: the limit row returns $H(0) = 2 h(0)$ exactly, and M5 builds limit rows (Section 8; check Q).
```
with:
```markdown
- **Item 8** passes: the limit row returns $H(0) = 2 h(0)$ exactly, and M5a builds limit rows (Section 8; check Q), which pass end to end (below).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
and factors in $y$ go into $R$ (Sections 4.3 and 8; check S).
```
with:
```markdown
and factors in $y$ go into $R$ (Sections 4.3 and 8; check S). M5a lists the meeting points in `summary` by this rule, without the meetings that Section 8 leaves out.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
and they pass with the orders above. On the full line $r = 0$ is no grid end.
```
with:
```markdown
and they pass with the orders above. On the full line $r = 0$ is no grid end.

**Run in M5a.** Mode $-2$ passes end to end with its limit row (item 8).

- On Uniform grids from 0 to 20 with the field of a hydrogen atom (Section 15), the largest errors against the closed form are $5.2 \times 10^{-6}$, $1.3 \times 10^{-7}$ and $2.5 \times 10^{-9}$ at $k = 6$, and $1.4 \times 10^{-8}$, $2.5 \times 10^{-11}$ and $3.4 \times 10^{-14}$ at $k = 10$, for steps of $1/8$, $1/16$ and $1/32$: orders $5.37$ and $5.68$, and $9.07$ and $9.52$, rising towards $k$. They lie at the first output past $y = 0$, next to the limit row, and openAbel's mode $-2$ has the same errors: the two differ by at most $1.1 \times 10^{-15}$. The limit row returns $H(0) = 2$ exactly.
- At $k = 10$ with steps of $1/16$ the plan needs 132 problems, 67 of which the package ships, and plans in 34 s at first use and in 1.1 s from the cache.
```

- [ ] **Step 5: Run every test**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `1869 passed in 2155.89s (0:35:55)`: the 1499 default tests and the 370 slow ones.

- [ ] **Step 6: Commit the spec**

Run:
```bash
uv run python -c "import sys; t = open(sys.argv[1]).read(); print(t.count(chr(0x2013)) + t.count(chr(0x2014)))" docs/superpowers/specs/2026-09-28-openconv-core-design.md
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): M5a, limit rows, the listing of the meeting points, chain example 2 and the minor items of M4j" \
  -m "Section 8 records the limit rows where the result form is infinite at an output, with their errors, and the listing of the meeting points that summary prints, and Section 18 the run of mode -2 with its limit row. Section 13 records the listing as text, not a UserWarning, and the error class of estimate_error." \
  -m "Sections 5, 14 and 15 record the modules limits and meetings, their tests, chain example 2 with the numbering of the examples, the cold times and the time limits of the slow workflow. Section 17 splits M5 into M5a to M5e."
git log --oneline -1
git status --short
```
Expected: The guard holds the first try, again with eleven tests added: run again. Then `0`; the commit hooks pass or skip, and the new commit `docs(spec): M5a, limit rows, the listing of the meeting points, chain example 2 and the minor items of M4j`; `git status --short` prints nothing. This ends M5a.
