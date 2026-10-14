# M5d: Far Points Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Data points and range ends that leave the far real points of the kernel and the data in $u$, from a real reach in steps that follows from the order and `eps`, so that $u$ takes the kernel from `value` there (spec Section 6.2, rule 3, and Section 9.1, Reach). This is the fourth part of milestone M5 (Section 17). Task 1 first closes the two items of code that M5c left, and Task 3 the third, in the spec.

**Architecture:** Task 1 fixes M5c: `limits.masses` raises where a limit row reads a coefficient of the kernel that is not finite, as that of a `Sampled` kernel between samples that its polynomials do not hold, and `Conv.execute` names the first sample on a zero node that is not finite, also in a later column of samples of shape $(n, m)$. Task 2 adds real reach to `trapezoid.py`: `real_reach(k, eps)` from the constants `LEAVE`, and `leavable(q)` for the points that the constants hold for. `Sites.out_of_reach` gives each site the earlier sites that it leaves in $u$, and makes the sites that keep one another agree; `Sites.output` lays out the sites of an output again, with pairs pinned, where one term keeps a data point that another leaves, or where a site leaves a point within its stencil. The shipped moments move to grids of 201 nodes, so that range ends lie past real reach there. Task 3 counts the problems, measures the errors and plan times, and amends the spec.

**Tech Stack:** Python 3.14, NumPy, SciPy, mpmath (the exact results of Task 2's tests and Task 3), openAbel (Task 3, mode $-2$), pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 6.2, 6.4, 6.5, 8, 9.1, 9.4, 9.5, 10, 13, 17 and 18.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of `3dae00c` with Python 3.14.8, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1 and openAbel 0.7.0, and the Expected lines come from that run. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed at the commits of Tasks 1 and 2 and after Task 3, the pre-commit hooks of M1 changed no file at any commit, and the checks of the commit guard (Global Constraints) passed on the whole branch. Tests and scripts run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`). They run in a systemd scope with `MemoryMax=4G` (`6G` for `-m ""` and for the shipped moments, `2G` or `4G` for the scripts of Task 3), so that a run that grows past it is killed and leaves the rest of the machine alone, under `choom -n 1000`, so that the kernel kills that run first when the machine runs short of memory, and under `timeout`. Look at `free -h` before a long run: other sessions share the 31 GB. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty cache folder of its own (`tests/conftest.py`), while the shipped moments still come from the package.

**Terms.**
- Hold, keep and leave: a site holds a point where its local problem takes the point's factor in $w$ (spec Section 9.1), and leaves it in $u$ otherwise. A site keeps an earlier site that it holds.
- Real reach: $R_{\mathrm{real}} = \max\bigl(k, (k - 1)/2 + (C_k/\varepsilon)^{1/(k + 1)}\bigr)$ steps, with $\varepsilon$ = `eps` and $C_k$ = `LEAVE[k - 1]`: 163.4 steps at the default order 6 and `eps`, 55.3 at $k = 10$, $3.5 \times 10^4$ at $k = 2$, and 11.8 at $k = 6$ with `eps` $= 10^{-6}$. A real point $\rho$ steps from a range end that leaves it in $u$ changes the result by at most $C_k (\rho - (k - 1)/2)^{-(k + 1)}$ of $h \sum \lvert K D f \rvert$, so by less than $\varepsilon$ of it past real reach. Order 0 has no sites, and its real reach is infinite.
- Leavable points: kernel points and data points on the axis, without complex pairs or lift, with $-1 \le \alpha \le \tfrac12$ and at most two logs, the points that the sweeps for `LEAVE` measured. Only data points and range ends other than guards, without pairs, leave them. Guards, kinks, complex points and the points outside the summed range stay within reach at every distance, as in M5c.
- Agree: a site that keeps an earlier site keeps all that the earlier site keeps, and the earlier site keeps all before it that the site keeps (`Sites.out_of_reach`). Then the problem of the earlier site is the part of the later problem from which the engine recomputes the earlier weights.
- Pinned pairs: pairs (place of a site, place of an earlier data point or kernel point) that the sites of an output keep. Where a data point or range end keeps a data point in one term and leaves it in another, or where a site leaves a point within the hull of its stencil (`spoils`), `Sites.output` lays out the output again with those pairs pinned.

## Global Constraints

- Rule 3 (Section 6.2): "The rule takes the terms one by one wherever a site holds a point of the kernel, and the planner checks there that they add up to `value` (Section 13). Grid ends and data points hold the kernel's real points other than kinks at every distance (Section 9.1). So until they can leave far points in $u$ and take `value` (M5, Section 17), the terms must also add up to `value` on their stencils." Task 2 lets them leave far points past real reach (Spec changes for review, item 1).
- Reach (Section 9.1): "**Real points and grid ends** are within reach at every distance. For Abel's kernels, leaving the point $-y$ in $u$ changes the result by 0.042 to 42 times the site's own error at $n = 64$, and by 0.042 to 9.7 times at $n = 512$. At a grid end the change falls half an order faster, but a reach in steps would still depend on $k$, `eps` and the data." Task 2 takes a reach in steps from $k$ and `eps`, for the points that the sweeps measured (items 1 and 2).
- Earlier sites (Section 9.1): "**Earlier sites:** the offset $\theta$ and the stencil of each earlier site within reach, from which the engine recomputes its weights." and "If it holds a point behind it after earlier sites, it also holds the points that they hold, since its problem is then a later one." Task 2 makes the sites that keep one another agree (item 3).
- Points in $u$ within a stencil (Section 9.1): "A point left in $u$ within a stencil, a kink only strictly within, raises `NotImplementedError`, since $u$ is not smooth there." Task 2 keeps the points that real reach would leave within a stencil (item 3).
- The plan (Section 10): "Join the sites of all terms at a data point or grid end into one site of the kernel where they agree: the same local problem and stencil, only data factors in $W$, and the stencil inside every support. Its $u$ takes the kernel as a whole, from `value` where given (Section 6.1)." Task 2 lets the terms agree past real reach (item 3).
- Errors (Section 13): "terms against `value` wherever the rule takes them one by one (rule 3 of Section 6.2), with the message naming the $(y, r)$; where a support ends at $r = y$, `value` can take either side;". Task 2 names real reach in the message.
- Shipped tables (Section 9.5): "Built-in kernels ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ at $k = 6$, as package data (Section 6.5)". Task 2 lists them on grids of 201 nodes (item 4).
- Limit rows (Section 8): "It raises `ValueError` where $R$ is zero at an output ($\rho > 0$), since $g/R$ is infinite there unless the data vanish, with a hint to the other output shift; where a group has $1 + \sum \alpha < \rho$, so that $g$ grows faster than $R$; and where $R$ is zero or not finite at an output away from its points." Task 1 raises where a limit row reads a kernel that is not finite (item 5).
- Zeros (Section 9.4): "and `execute` raises `ValueError` where such a sample is not finite, naming its $r$, its value and the order (M5c)." Task 1 names the first value there that is not finite, in any column.
- Milestones (Section 17): "M5d, grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2); M5e, chain example 1 and criterion 6."
- Limits (Section 13): "Grids and kernels check their own parameters when they are made, and every count has an upper limit". M5d adds no count that a caller sets: real reach follows from $k$ and `eps`, `LEAVE` holds the orders 1 to 19 that the order limit allows, and each new layout of an output in `Sites.output` pins at least one more pair, of which an output has finitely many.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error, and the slow workflow runs `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only. Every count and size has an upper limit with a clear `ValueError`; M5d adds none (above).
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, the `git add` and the lint before the commit included, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, and in prose, outside inline code, words such as `should`, `may`, `ensure`, `once the`, `currently` and `appropriate`; the code and the prose of this plan pass it. Where the branch adds three or more tests, as from Task 2 on, it holds each new tree once with a note that lists them: commit the same tree again, which passes.
- Git: the branch `m5d-far-points` from an up-to-date master, with one commit per task and no attribution lines in commit messages. No task pushes or starts a workflow: GitHub Actions bills this private repository's minutes, macOS at ten times the rate, and has refused to run since 2026-10-09 for billing. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **Kernel 20 over twelve decades.** On a Log grid from $10^{-6}$ to $10^6$ with $h = 1/8$ the terms of kernel 20 reach 116 times `value` at the output $10^{-6}$, past the limit of Section 13, so the planner raises. Past real reach the range ends must take `value`, and the plan must give the potential of the disc. Pinned in Task 2, Step 1, by `test_thin_disc_takes_value_at_range_ends_past_real_reach`, and in Step 9, where real reach is infinite and the test fails with the error of the growth limit.
2. **Data points that keep one another.** Two data points 8 steps apart, at 20.3 and 28.3 steps on a grid of 61 nodes with `eps` $= 10^{-6}$, where real reach is 11.8 steps: at some outputs one lies past real reach of $y$ and the other within it. The engine recomputes the weights of the earlier one from the problem of the later one (Section 9.1, Earlier sites), so where the two hold different points, the later correction rests on earlier weights that the plan does not use. The two must hold the same points. Pinned in Task 2, Step 1, by `test_data_points_that_keep_one_another_keep_the_same_points`, and in Step 10, where the sites do not iterate to agree and the test fails.
3. **A far data point that one term keeps.** Kernel 4 is $\cosh \kappa (r - y)$ plus $\lvert r - y \rvert$ times a smooth factor, a kink at $y$. In the kink term the range ends keep the kink at every distance, and through it the data point, while in the $\cosh$ term they would leave the data point past real reach. Sites that differ do not join, so the rule takes the two terms one by one at the ends, where each grows past the kernel. The terms must join there, as they do where the ends hold the data point at every distance. Pinned in Task 2, Step 1, by `test_range_ends_keep_a_far_data_point_in_every_term_where_one_term_keeps_it`, and in Step 11, where only the stencils pin pairs and the test fails.
4. **A far point within a stencil.** At `eps` $= 10^{-3}$ real reach is 6 steps at order 6. A family of the data at $r = 0$ makes node 0 void, so the end at 0 takes a stencil from node 1 to node 8, and the outputs at 6.5 and 7.5 steps lie past real reach but within that stencil. Left in $u$, $\lvert r - y \rvert^{-1/2}$ is singular within the stencil, where the weights of the end take $u$ as a polynomial. The end must keep the points within its stencil. Pinned in Task 2, Step 1, by `test_range_ends_keep_the_points_within_their_stencils`, and in Step 12, where only the terms pin pairs and the test fails.
5. **Exponents outside the measured range.** The sweeps behind `LEAVE` measured the exponents $-\tfrac{9}{10}$ to $\tfrac12$ and $1/(r - y)$. A point outside them, such as $\lvert r - y \rvert^{3/4}$, must stay within reach at every distance, as before M5d, and not go into $u$ on a bound that no run measured. Pinned in Task 2, Step 1, by the case `0.75` of `test_range_ends_leave_the_point_y_in_u_past_real_reach`, and in Step 13, where exponents up to 1 count as measured and the case fails.

## Spec changes for review

Task 3 puts these changes into the spec, as blocks you can read there. The first five need your decision. I recommend accepting each of them; each names the alternative.

1. **Real reach** (Sections 6.2 and 9.1). A data point or range end other than a guard leaves an earlier site in $u$ from $R_{\mathrm{real}} = \max\bigl(k, (k - 1)/2 + (C_k/\varepsilon)^{1/(k + 1)}\bigr)$ steps on, since a real point $\rho$ steps away changes the result there by at most $C_k (\rho - (k - 1)/2)^{-(k + 1)}$ of $h \sum \lvert K D f \rvert$: 163 steps at the default order and `eps`, 55 at $k = 10$, $3.5 \times 10^4$ at $k = 2$ and 12 at $k = 6$ with `eps` $= 10^{-6}$. Each $C_k$ is twice the largest change that sweeps of range ends found, times $(\rho - (k - 1)/2)^{k + 1}$, rounded up to two digits; the sweeps ran while this plan was written, Section 9.1 lists their cases, and the plan does not run them again. Nearer, the sites hold the points as in M5c, so at the default order and `eps` grids of up to 164 nodes plan as before. The alternative keeps every real point within reach at every distance, as Section 9.1 says now: kernel 20 on a Log grid from $10^{-6}$ to $10^6$ with $h = 1/8$ keeps raising, and each output of a finer grid needs problems of its own.
2. **What a site leaves** (Section 9.1). Only data points and range ends other than guards, without pairs, leave points, and only kernel points and data points on the axis with $-1 \le \alpha \le \tfrac12$, at most two logs and no lift, the cases that the sweeps measured. Guards, kinks, complex points and the points outside the summed range stay within reach at every distance, and kernel points and kinks keep every earlier site. Data points take the constants of range ends: at $k = 6$, with a data point 2.7 steps from the far end of a Uniform grid of 101 nodes, for the kernels $\lvert r - y \rvert^{-1/2}$, $1/(r - y)$ and $\log \lvert r - y \rvert$, a first version of the planner changed the result by up to $3.6 (\rho - 5/2)^{-7}$ where the data point left $y$, below $C_6 = 6.2$. The alternative measures more exponents and kinds of points first, such as $\lvert r - y \rvert^{3/4}$, which the range ends now hold at every distance.
3. **Sites that agree** (Sections 9.1 and 10). A site that keeps an earlier site keeps all that the earlier site keeps, and the earlier site keeps all before it that the site keeps. A site keeps the points within its stencil, and a data point that a data point or range end keeps in one term, it keeps in every term: else the sites of the output start over with those pairs pinned. Past real reach of the kernel's points the sites of all terms then agree and join, and $u$ takes `value`. The first version of item 2 changed the result by up to $11 (\rho - 5/2)^{-7}$ at the first output, where the data point left $y$ that the range end after it held, above $C_6$. The alternative lets each site and each term decide alone, which breaks the bound of item 1 where sites keep one another, and takes the terms one by one where one term keeps a point.
4. **Shipped moments on grids of 201 nodes** (Sections 6.5 and 9.5). `shipped.N = 201`, so that on Sinh grids from $r = 0$ the far end of kernel 17 lies past real reach of the first outputs and leaves $y$ and $-y$ there: the package ships 998 problems in 550 kB, the 964 of 161 nodes and 34 more. Grids of 65 to 164 nodes need 964 of them, and grids from 165 nodes on all of them. A first plan of kernel 17 on a Sinh grid of 401 nodes then takes 134 problems from the package and computes 532 in 160 s, against 99 and 769 in 166 s with every point held. The alternative keeps 161 nodes, and every first plan on a grid of 165 nodes or more computes the 34 rows.
5. **A limit row that reads a kernel that is not finite** (Sections 6.4, 8 and 13). `limits.masses` raises `ValueError` where a limit row reads a coefficient of the kernel that is not finite, naming $y$, $r$ and the value, the cause for a `Sampled` kernel (between samples that its polynomials do not hold, and with fewer than 17 samples it holds none) and the other output shift. M5c left this as a minor item: `Sampled(np.ones(15), form=Form(power(-0.75, at=0)))` with a data point and a result point at 0.7 on a grid of 8 nodes gave nan at $y = 0.7$, without a message. The alternative returns nan at that output without a word.
6. **Descriptive changes** carry the items above into the spec: Section 6.2, rule 3; Section 6.4, the limit row that reads a `Sampled` kernel between samples; Section 6.5, kernel 20 on Log grids over twelve decades, the shipped problems and the first plan on 401 nodes; Section 8, the error of item 5; Section 9.1, the range end that holds the earlier sites that Reach keeps, and Reach: real points and grid ends, real reach and sites that agree; Section 9.4, `execute` names the first sample that is not finite, in any column of samples of shape $(n, m)$ (the second minor item of M5c, Task 1); Section 9.5, the archive and its grids; Section 10, the far points in $u$ and the terms that agree; Section 13, the message of the terms against `value`, which names real reach, and the error of item 5; Section 17, the M5d sentence; Section 18, a paragraph **Run in M5d.**, and the bullets of chain example 2 back under **Run in M5a.**, where M5c's paragraph had split them off (the third minor item of M5c).

---

### Task 1: The follow-ups of M5c

**Files:**
- Modify: `src/openconv/limits.py` (`masses`)
- Modify: `src/openconv/plan.py` (`Conv.execute`)
- Modify: `tests/test_sampled.py` (one new test)
- Modify: `tests/test_families.py` (one new test)
- Add to git: `docs/superpowers/plans/2026-10-13-m5d-far-points.md`

**Interfaces:**
- Consumes, from M1 to M5c:
  - in `openconv.limits`: `masses(sites, i, side) -> dict[Fraction, float]`, the weights of the limit row of output `i` from one side (Section 8), which reads `term.coefficient_at(c, r)`; `sites.other`, the other output shift;
  - in `openconv.plan`: `Conv.execute(f)`, which checks the samples on the zeros of log families that mix no rows (`self._zeros`, M5c);
  - in `openconv.kernels`: `Sampled(values, form=...)`, which is nan between samples that its polynomials of degree 16 do not hold (Section 6.4).
- Produces: no new names. `masses` raises `ValueError` where a coefficient of the kernel is not finite, and `execute` names the first value that is not finite in a sample on the zeros.

**Decisions.**
- A limit row that reads a kernel that is not finite (M5c minor item 1, Spec changes for review, item 5). The final review of M5c found that `Sampled(np.ones(15), form=Form(power(-0.75, at=0)))` on `Uniform(h=0.2, n=8)` at order 4, with the output shift 0.5, the data `power(-0.75, at=0.7)` and the result `power(-0.5, at=0.7)`, gives nan at the output $y = 0.7$ without a message, where 13.6936 is the result. The limit row of that output reads the kernel at $r - y = 0$, between samples, where 15 samples hold no polynomial. `masses` now raises `ValueError` there, naming $y$, $r$ and the value, the cause for a `Sampled` kernel and the other output shift, which moves the outputs off the points of $R$. A check in `Sampled` would miss a `Kernel` whose coefficient is nan at the point; this one covers both.
- A nan in a later column (M5c minor item 2). For samples of shape $(n, m)$ the message of `execute` named the first value in the row of the node, which is finite where only a later column is not. It now names the first value that is not finite.
- The tests. `test_sampled.py` checks the case of the review, and `test_families.py` a stack of two columns on the zero of a log family, whose first column is finite there.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-13-m5d-far-points.md` only; then the last commit `3dae00c fix(sampled): read no sample where a kernel family is infinite, and set up the near field in one sort` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m5d-far-points`
Expected: `Switched to a new branch 'm5d-far-points'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-13-m5d-far-points.md
git commit -q -m "docs: add the M5d plan (far points)"
git log --oneline -1
```
Expected: the commit hooks pass or skip, and the new commit `docs: add the M5d plan (far points)`.

- [ ] **Step 3: Write the failing tests**

In `tests/test_sampled.py`, replace:
```python
        oc.Conv(kernel, oc.grids.Uniform(h=0.2, n=11), order=4, data=data, result=result)


def test_sampled_family_without_room_names_the_nodes_it_needs():
```
with:
```python
        oc.Conv(kernel, oc.grids.Uniform(h=0.2, n=11), order=4, data=data, result=result)


def test_a_limit_row_that_reads_a_sampled_kernel_between_its_samples_raises():
    """|r - y|^(-3/4) meets the data's |r - 0.7|^(-3/4) at the output y = 0.7, where the limit row takes the kernel at
    r - y = 0, between its samples: 15 samples are too few for its polynomials of degree 16 (spec 6.4)."""
    kernel = Sampled(np.ones(15), form=oc.Form(oc.power(-0.75, at=0)))
    data, result = oc.Form(oc.power(-0.75, at=0.7)), oc.Form(oc.power(-0.5, at=0.7))
    with pytest.raises(ValueError, match=r"the limit row at y = 0\.7 takes the kernel's coefficient at r = 0\.7"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.2, n=8), order=4, output_shift=0.5, data=data, result=result)


def test_sampled_family_without_room_names_the_nodes_it_needs():
```

In `tests/test_families.py`, replace:
```python
        conv.execute(x)


def test_a_nan_on_a_log_family_that_mixes_no_rows_is_not_read_on_a_void_node():
```
with:
```python
        conv.execute(x)


def test_a_nan_in_a_later_column_of_two_dimensional_samples_is_named():
    """Samples of shape (n, m) take one message for the node: it names the first sample there that is not finite."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 1 + np.abs(GRID.r - NODE) ** 6 * np.log(np.abs(GRID.r - NODE))
    conv = oc.Conv(RUNNING, GRID, data=oc.Form(extra=[power(6, at=NODE, logs=1)]))
    two = np.stack([np.where(np.isnan(x), 1.0, x), x], axis=1)
    with pytest.raises(ValueError, match=r"the sample at r = 0\.35 is nan"):
        conv.execute(two)


def test_a_nan_on_a_log_family_that_mixes_no_rows_is_not_read_on_a_void_node():
```

- [ ] **Step 4: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py tests/test_families.py -k "between_its_samples or later_column"`
Expected: `2 failed, 82 deselected in 70.81s (0:01:10)`. The test of the limit row fails with `Failed: DID NOT RAISE ValueError`: the plan is made. The test of the later column fails with `AssertionError: Regex pattern did not match.`, since the message names `the sample at r = 0.35 is 1.0`, the finite value of the first column.

- [ ] **Step 5: Raise where a limit row reads a kernel that is not finite**

In `src/openconv/limits.py`, replace:
```python
            weight = float(term.coefficient_at(np.asarray(limit.c), np.asarray(r))) * limit.sides[side]
```
with:
```python
            coefficient = float(term.coefficient_at(np.asarray(limit.c), np.asarray(r)))
            if not math.isfinite(coefficient):
                raise ValueError(
                    f"the limit row at y = {limit.c:.6g} takes the kernel's coefficient at r = {r:.6g}, which is"
                    f" {coefficient}: a Sampled kernel is nan between samples that its polynomials of degree 16 do not"
                    " hold, and with fewer than 17 samples it holds none (spec 6.4); an output_shift such as"
                    f" output_shift={sites.other} moves the outputs off the points of R",
                )
            weight = coefficient * limit.sides[side]
```

- [ ] **Step 6: Name the first value that is not finite**

In `src/openconv/plan.py`, replace:
```python
            raise ValueError(
                f"the sample at r = {self._grid.r[bad[0]]:.6g} is {np.ravel(f[bad[0]])[0]}: it lies on an extra family"
```
with:
```python
            row = np.ravel(f[bad[0]])
            value = row[~np.isfinite(row)][0]
            raise ValueError(
                f"the sample at r = {self._grid.r[bad[0]]:.6g} is {value}: it lies on an extra family"
```

- [ ] **Step 7: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py tests/test_families.py -k "between_its_samples or later_column"`
Expected: `2 passed, 82 deselected in 0.22s`.

- [ ] **Step 8: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1636 passed, 376 deselected`, after about 17 minutes.

- [ ] **Step 9: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/limits.py src/openconv/plan.py tests/test_families.py tests/test_sampled.py
git commit -q -m "fix: M5c follow-ups: a limit row between samples, a nan in a later column" \
  -m "masses raises ValueError where a limit row takes a coefficient of the kernel that is not finite, as that of a Sampled kernel between samples that its polynomials do not hold, and names the other output shift. execute names the first value that is not finite in a sample on the zeros, also in a later column of samples of shape (n, m)."
git log --oneline -1
git status --short
```
Expected: `107 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `fix: M5c follow-ups: a limit row between samples, a nan in a later column`; `git status --short` prints nothing.

- [ ] **Step 10: Let the check pass nan, to see the test catch it**

In `src/openconv/limits.py`, replace:
```python
            if not math.isfinite(coefficient):
```
with:
```python
            if math.isinf(coefficient):
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py -k between_its_samples
git restore src/openconv/limits.py
git status --short
```
Expected: `src/openconv/limits.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 52 deselected in 70.65s (0:01:10)`, where the test fails with `Failed: DID NOT RAISE ValueError`: the plan is made, and its output at $y = 0.7$ is nan. After the restore, `git status --short` prints nothing.

- [ ] **Step 11: Name the first value of the row again, to see the test catch it**

In `src/openconv/plan.py`, replace:
```python
            value = row[~np.isfinite(row)][0]
```
with:
```python
            value = row[0]
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_families.py -k later_column
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 30 deselected in 0.06s`, where the test fails with `AssertionError: Regex pattern did not match.`: the message names the finite value 1.0 of the first column. After the restore, `git status --short` prints nothing.

---

### Task 2: Far points past real reach

**Files:**
- Modify: `src/openconv/trapezoid.py` (`LEAVE`, `real_reach`, `leavable`, `Sites.__init__`, `Sites.output`, `Sites.layout`, the new `Sites.out_of_reach`, and the message of `Sites.check_value`)
- Modify: `src/openconv/weights/shipped.py` (`N`)
- Regenerate: `src/openconv/weights/shipped.npz`
- Modify: `tests/test_trapezoid.py` (seven new tests, 12 cases)
- Modify: `tests/test_builtins_radial.py` (one new test)
- Modify: `tests/test_plan.py` (the message of the case `value`)

**Interfaces:**
- Consumes, from M1 to M5c:
  - in `openconv.trapezoid`: `Sites(kernel, grid, order, theta, *, eps, data, ...)` with `ends`, `declared`, `nodes`, `end_reach`, `needed()`, `output(i)`, `term(...)`, `layout(...)` and `merge(i, sites)`; `Place` with `x`, `rank`, `factor` (with `alpha`, `logs` and `lift`), `pairs` and `trivial`; the ranks `KERNEL`, `DATA`, `KINK` and `END`; `spoils(q, hull)`, `end_reach(k, eps)` and `EPS`, the default `eps`;
  - in `openconv.weights.shipped`: `N`, and the module run as `python -m openconv.weights.shipped`, which lists the problems on grids of `N` nodes and writes their moments to `shipped.npz` in the package;
  - in `tests/test_trapezoid.py`: the helpers `every_site`, `sites_at`, `held`, `planned`, `apply` and `quad`, and `GRID` and `K`; in `tests/test_builtins_radial.py`: `disc(c, y)`, the potential of a uniform disc of radius $c$.
- Produces:
  - in `openconv.trapezoid`: `LEAVE`, the constants $C_1$ to $C_{19}$; `real_reach(k: int, eps: float) -> float`; `leavable(q: Place) -> bool`;
  - `Sites.real_reach: float`; `Sites.out_of_reach(ordered: list[Place], guards: set[Fraction]) -> list[set[Place]]`; `Sites.pinned: set[tuple[Fraction, Fraction]]`, and per term `Sites.keeps` and `Sites.spoiled`, which `output` fills for each layout;
  - `shipped.N = 201`, and an archive of 998 problems. The scripts of Task 3 set `trapezoid.real_reach` to infinity, to compare with every point held at every distance.

**Decisions.**
- Real reach (Spec changes for review, item 1). `real_reach(k, eps)` is $\max\bigl(k, (k - 1)/2 + (C_k/\varepsilon)^{1/(k + 1)}\bigr)$ steps, infinite at order 0, which takes no sites. The constants come from sweeps of range ends that ran while this plan was written, with the cases that Task 3 lists in Section 9.1: each is twice the largest change, times $(\rho - (k - 1)/2)^{k + 1}$, rounded up to two digits. No sweep measured points within $k$ steps, so real reach is at least $k$. `Sites.real_reach` holds it, and the message of the terms against `value` names it (Section 13).
- What a site leaves (item 2). `leavable(q)` holds for kernel points and data points without pairs or lift, with $-1 \le \alpha \le \tfrac12$ and at most two logs. Only data points and range ends other than guards, without pairs, leave earlier sites; kernel points and kinks keep every earlier site, and the points outside the summed range follow the rules of M4, since they are not among the ordered sites of a term.
- Sites that agree (item 3). `out_of_reach(ordered, guards)` gives each site of a term the earlier sites that it leaves: those past real reach, leavable, not on a guard and not pinned. Then it iterates: where a site keeps an earlier one, the site keeps what the earlier one keeps, and the earlier one keeps what the site keeps before it. `layout` takes the left sites out of the earlier ones, so their points go into $u$, and records which data points the data points and range ends keep (`keeps`) and the left points within the hull of a stencil (`spoiled`, by `spoils`). `output` lays out the sites of all terms, pins the pairs that one term keeps and another leaves and the spoiled ones, and lays out again until it pins none. Each layout pins at least one more pair, so the loop ends.
- Shipped moments on 201 nodes (item 4). `shipped.N = 201`, so that the shipped problems include those of range ends past real reach: 998, 34 more than on 161 nodes. Step 5 writes the archive afresh; Task 3, Step 1, counts the problems by grid.
- The tests. `test_trapezoid.py` checks real reach at four pairs of $k$ and `eps`; the outputs whose range ends hold $y$ for $\lvert r - y \rvert^{-1/2}$ and $\lvert r - y \rvert^{3/4}$ at `eps` $= 10^{-6}$; two data points that keep one another; an end that keeps the points within its stencil at `eps` $= 10^{-3}$; $\log \lvert r - y \rvert$ against a `value` that differs from it by up to 1 far from $y$, at range ends and at a data point past real reach, against mpmath; that 801 nodes need no more problems than 201; and kernel 4 with a data point 30 steps from the range ends. `test_builtins_radial.py` checks kernel 20 on a Log grid from $10^{-6}$ to $10^6$ against the potential of the disc, and `test_plan.py` the new message.

- [ ] **Step 1: Write the failing tests**

In `tests/test_trapezoid.py`, replace:
```python
    assert end_reach(k, EPS) == pytest.approx(steps, rel=1e-3)


ROTATED = Kernel(Term(1.0, power(-2, at=lambda y: y * np.exp(3j))))  # on a Log grid 3 / h steps above the output
```
with:
```python
    assert end_reach(k, EPS) == pytest.approx(steps, rel=1e-3)


@pytest.mark.parametrize(("k", "eps", "steps"), [(2, EPS, 3.534e4), (6, EPS, 163.4), (10, EPS, 55.33), (6, 1e-2, 6)])
def test_real_reach_is_where_a_real_point_costs_eps_at_a_range_end(k, eps, steps):
    """A real point rho steps from a data point or range end that leaves it in u costs at most
    C_k (rho - (k - 1) / 2)^-(k + 1) of the sum of |K D f|; within k steps C_k is not measured (spec 9.1)."""
    assert trapezoid.real_reach(k, eps) == pytest.approx(steps, rel=1e-3)


ROTATED = Kernel(Term(1.0, power(-2, at=lambda y: y * np.exp(3j))))  # on a Log grid 3 / h steps above the output
```

In `tests/test_trapezoid.py`, replace:
```python
    assert held(ABEL, 1 / 32, 2, 257) == set()
```
with:
```python
    assert held(ABEL, 1 / 32, 2, 257) == set()


ROOT = Kernel(Term(1.0, power(-0.5, at=lambda y: y)))
SIXTY = grids.Uniform(h=1 / 60, n=61)


def holding(sites, rank):
    """The outputs whose site of the rank holds the kernel's point y, by the place of the site in steps."""
    outputs = {}
    for s in (s for s in sites if s.held[0].rank == rank):
        found = outputs.setdefault(round(float(s.held[0].x), 1), set())
        if any(q.rank == trapezoid.KERNEL for q in s.held[1:]):
            found.add(s.output)
    return outputs


@pytest.mark.parametrize(
    ("alpha", "outputs"),
    [(-0.5, {0: set(range(12)), 60: set(range(48, 61))}), (0.75, {0: set(range(60)), 60: set(range(61))})],
)
def test_range_ends_leave_the_point_y_in_u_past_real_reach(alpha, outputs):
    """At eps = 1e-6 real reach is 11.8 steps at order 6: the ends hold |r - y|^(-1/2) within it, and the end at 60
    guards the last output, past the range. LEAVE holds for exponents up to 1/2, so they hold |r - y|^(3/4) at every
    distance (spec 9.1)."""
    sites = every_site(Kernel(Term(1.0, power(alpha, at=lambda y: y))), SIXTY, order=K, theta=0.5, eps=1e-6)
    assert holding(sites, trapezoid.END) == outputs


def test_data_points_that_keep_one_another_keep_the_same_points():
    """The data point at 28.3 steps keeps the one at 20.3, 8 steps away, within real reach. So the two hold y where
    either does, and the problem of the first is a prefix of the problem of the second (spec 9.1)."""
    data = Form(power(-0.5, at=20.3 / 60), power(-0.5, at=28.3 / 60))
    sites = every_site(ROOT, SIXTY, order=K, theta=0.5, eps=1e-6, data=data)
    assert holding(sites, trapezoid.DATA) == {20.3: set(range(8, 40)) | {60}, 28.3: set(range(8, 40)) | {60}}


def test_range_ends_keep_the_points_within_their_stencils():
    """At eps = 1e-3 real reach is 6 steps at order 6. The family at 0 makes node 0 void, so the stencil of the end at 0
    spans nodes 1 to 8, and the end keeps y up to the output at 7.5 steps (spec 9.1 and 9.4)."""
    sites = every_site(ROOT, GRID, order=K, theta=0.5, eps=1e-3, data=Form(extra=[power(-0.5, at=0)]))
    assert holding(sites, trapezoid.END)[0] == set(range(8))


def bump(y, r):
    """log|r - y| + exp(-2 / (r - y)^2): the log alone near y, where the rest is flat to every order."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = r - y
        return np.log(np.abs(x)) + np.where(x == 0, 0.0, np.exp(-2 / np.where(x == 0, 1.0, x) ** 2))


@pytest.mark.parametrize(("data", "theta"), [(None, 0.5), (1.5, 0.0)], ids=["range-ends", "data-point"])
def test_sites_past_real_reach_take_value(data, theta):
    """The term log|r - y| falls short of value by up to 1 far from y. Range ends and data points past real reach,
    11.8 steps, leave y in u, which takes value (rule 3 and spec 9.1)."""
    kernel = Kernel(Term(1.0, log(at=lambda y: y)), value=bump)
    grid = grids.Uniform(h=0.02, n=101)
    form = None if data is None else Form(power(-0.5, at=data))
    got = apply(planned(kernel, grid, theta=theta, eps=1e-6, data=form), 1 / (1 + grid.r))

    def integrand(r, v):
        rest = mp.exp(-2 / (r - v) ** 2) if r != v else 0
        weight = 1 if data is None else abs(r - data) ** -0.5
        return (mp.log(abs(r - v)) + rest) * weight / (1 + r)

    def exact(v):
        inside = [x for x in (v, data) if x is not None and 0 < x < 2]
        return quad(partial(integrand, v=v), *sorted({0.0, 2.0, *inside}))

    y = grid.shifted(theta).r
    assert max(abs(g - exact(v)) for g, v in zip(got, y, strict=True)) < 1e-7  # at most 2.6e-8


def test_a_finer_grid_needs_no_more_moment_problems_past_real_reach():
    """At order 6 and the default eps real reach is 163 steps. Past it the sites leave y and the data point in u, so
    800 steps need no more problems than 200, where every output lies within reach (spec 9.1)."""

    def needed(n):
        sites = Sites(ROOT, grids.Uniform(h=1 / (n - 1), n=n), order=K, theta=0.5, data=Form(power(-0.5, at=0.3001)))
        return len(sites.needed())

    assert needed(801) <= needed(201)
```

In `tests/test_trapezoid.py`, replace:
```python
    assert sites_at(sites, 0) == {(0, 0), (0, 1), (20, None)}


UNIFORM = grids.Uniform(h=0.05, n=40, start=-1.0)
```
with:
```python
    assert sites_at(sites, 0) == {(0, 0), (0, 1), (20, None)}


def test_range_ends_keep_a_far_data_point_in_every_term_where_one_term_keeps_it():
    """At eps = 1e-6 the grid ends lie past real reach of the data point at 30 steps. Kernel 4's kink term keeps it at
    both ends through the kink at y, so the cosh term keeps it too, and the terms merge there (spec 9.1 and 10)."""
    sites = every_site(builtin.exponential(2.0), SIXTY, eps=1e-6, data=Form(power(0.5, at=0.5)))
    assert sites_at(sites, 20) == {(0, None), (20, 1), (30, None), (60, None)}


UNIFORM = grids.Uniform(h=0.05, n=40, start=-1.0)
```

In `tests/test_builtins_radial.py`, replace:
```python
    assert np.isfinite(rest.coefficient_at(y, r)).all()


@pytest.mark.parametrize("y", [0.3, 1.7])
```
with:
```python
    assert np.isfinite(rest.coefficient_at(y, r)).all()


def test_thin_disc_takes_value_at_range_ends_past_real_reach():
    """On Log from r0 = 1e-6 with h = 1/8 the terms of kernel 20 reach 116 times value at the far range ends. Past real
    reach, 163 steps, the ends take value, and within it the terms reach 87 times value (rule 3 and spec 9.1)."""
    grid = oc.grids.Log(r0=1e-6, h=1 / 8, n=222)
    got = oc.Conv(oc.kernels.thin_disc(), grid).execute(np.ones(grid.n))
    with mp.workdps(20):
        exact = np.array([float(disc(grid.r[-1], mp.mpf(y)) - disc(grid.r[0], mp.mpf(y))) for y in grid.r])
    assert np.max(np.abs(got / exact - 1)) < 1e-7  # at most 5.3e-8


@pytest.mark.parametrize("y", [0.3, 1.7])
```

In `tests/test_plan.py`, replace:
```python
            r"the terms add up to 4\.47214 but value is 8\.94427 at y = 0, r = 0\.05: the terms must add up to value",
```
with:
```python
            (
                r"the terms add up to 4\.47214 but value is 8\.94427 at y = 0, r = 0\.05: the terms must add up"
                r" to value where the rule takes them one by one: near their points, at data points and range ends"
                r" within 163\.4 steps of them, and at every distance from points outside the range \(rule 3 and"
                r" spec 9\.1\)$"
            ),
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py tests/test_builtins_radial.py "tests/test_plan.py::test_conv_rejects[value]" -k "real_reach or keep_one_another or keep_the_points or keep_a_far or conv_rejects"`
Expected: `12 failed, 2 passed, 298 deselected in 122.29s (0:02:02)`. The four cases of the test of real reach stop at `AttributeError: module 'openconv.trapezoid' has no attribute 'real_reach'`. Without it the range ends and data points hold $y$ at every distance. So the case `-0.5`, the test of the data points that keep one another and the test of the stencils find sites that hold $y$ at outputs past real reach too (the end at 0 of the stencil test from the output 8 on: `Extra items in the left set: 8`); both cases of `test_sites_past_real_reach_take_value` stop at rule 3, with `ValueError: the terms add up to 0.636577 but value is 1.20785 at y = 0.01, r = 1.9` at the range ends and `0.378436 but value is 0.769744 at y = 0, r = 1.46` at the data point; 801 nodes need 2438 problems against 638 on 201 (`assert 2438 <= 638`); and kernel 20 stops at the limit of Section 13, with `ValueError: at y = 1e-06 the terms reach 116 times value`. The case `value` of `test_conv_rejects` finds the old message. The case `0.75` and the test of kernel 4 pass: the range ends hold those points at every distance before this task and after it, and Steps 11 and 13 show that the tests catch a change there.

- [ ] **Step 3: Add real reach and the points it holds for**

In `src/openconv/trapezoid.py`, replace:
```python
KINK_REACH = 1.0  # in t: nearer a range end, a kink bends u like (t - t_q)^alpha; farther, the map dominates
```
with:
```python
KINK_REACH = 1.0  # in t: nearer a range end, a kink bends u like (t - t_q)^alpha; farther, the map dominates
LEAVE = (  # C_k for k = 1 to 19: a real point rho steps away that u takes costs C_k (rho - (k - 1) / 2)^-(k + 1)
    0.099,
    0.098,
    0.16,
    0.39,
    1.5,
    6.2,
    32,
    190,
    1.4e3,
    1.3e4,
    1.5e5,
    2e6,
    2.8e7,
    4.7e8,
    7.6e9,
    1.5e11,
    2.9e12,
    6.2e13,
    1.4e15,
)
```

In `src/openconv/trapezoid.py`, replace:
```python
        self.end_reach = end_reach(order, eps)  # in steps: range ends hold the farther ones nearer than this
```
with:
```python
        self.end_reach = end_reach(order, eps)  # in steps: range ends hold the farther ones nearer than this
        self.real_reach = real_reach(order, eps)  # in steps: data points and range ends leave real points past this
```

In `src/openconv/trapezoid.py`, replace:
```python
                " the terms must add up to value near their points and at the ends of the range, where the rule"
                " takes them one by one (rule 3)",
```
with:
```python
                " the terms must add up to value where the rule takes them one by one: near their points, at data"
                f" points and range ends within {self.real_reach:.4g} steps of them, and at every distance from points"
                " outside the range (rule 3 and spec 9.1)",
```

In `src/openconv/trapezoid.py`, replace:
```python
        return "a finer grid or a lower order makes the terms smaller"
```
with:
```python
        return "a finer grid or a lower order makes the terms smaller"


def real_reach(k: int, eps: float) -> float:
    """The steps from which a data point or range end of order k leaves a real point of the kernel or the data in u:
    one rho steps away costs at most C_k (rho - (k - 1) / 2)^-(k + 1) of the sum of |K D f| (spec 9.1). Order 0 takes
    no sites."""
    if not k:
        return math.inf
    return max(k, (k - 1) / 2 + (LEAVE[k - 1] / eps) ** (1 / (k + 1)))


def leavable(q: Place) -> bool:
    """Whether a site can leave the place in u past real reach: LEAVE holds for such points only (spec 9.1)."""
    f = q.factor
    measured = -1 <= f.alpha <= Fraction(1, 2) and f.logs <= 2  # noqa: PLR2004
    return q.rank in (KERNEL, DATA) and not q.pairs and not f.lift and measured
```

- [ ] **Step 4: Let the sites leave far points and agree**

In `src/openconv/trapezoid.py`, replace:
```python
        self.found = []
        for index in range(len(self.declared)):
            self.term(i, index, (at, distant), kinks, left)
```
with:
```python
        self.pinned: set[tuple[Fraction, Fraction]] = set()
        count, split = len(self.nodes), True
        while split:  # a site keeps the points within its stencil, and a data point it keeps in one term in all
            self.found, self.keeps, self.spoiled = [], {}, {}
            del self.nodes[count:]
            for index in range(len(self.declared)):
                self.term(i, index, (at, distant), kinks, left)
            kept = {pair for keeps in self.keeps.values() for pair, k in keeps.items() if k}
            dropped = {pair for keeps in self.keeps.values() for pair, k in keeps.items() if not k}
            split = kept & dropped | {pair for pairs in self.spoiled.values() for pair in pairs}
            self.pinned |= split
```

In `src/openconv/trapezoid.py`, replace:
```python
        ordered = sorted(inner, key=lambda p: (p.x not in guards, p.x in guards and p.x in ends, p.rank, p.x))
```
with:
```python
        ordered = sorted(inner, key=lambda p: (p.x not in guards, p.x in guards and p.x in ends, p.rank, p.x))
        gone = self.out_of_reach(ordered, guards)
        self.keeps[index] = {  # the data points that the data points and range ends keep, by position
            (s.x, q.x): q not in gone[n]
            for n, s in enumerate(ordered)
            if s.rank in (DATA, END)
            for q in ordered[:n]
            if q.rank == DATA
        }
        spoiled = self.spoiled[index] = set()  # the sites and the left points within their stencils, by position
```

In `src/openconv/trapezoid.py`, replace:
```python
            earlier = [d for d in done if not d[0].trivial or d[0].x in guards]
```
with:
```python
            left = [q for q in ordered[:number] if q in gone[number]]
            earlier = [d for d in done if (not d[0].trivial or d[0].x in guards) and d[0] not in gone[number]]
```

In `src/openconv/trapezoid.py`, replace:
```python
            loose = [q for q in outer if q not in held] + later + [q for q in distant if q not in held]
```
with:
```python
            loose = [q for q in outer if q not in held] + later + [q for q in distant if q not in held] + left
```

In `src/openconv/trapezoid.py`, replace:
```python
                )
            late = bool(earlier) and any(on[0] * (q.x - place.x) < 0 for q in held)  # its problem is a later one
```
with:
```python
                )
            spoiled |= {(place.x, q.x) for q in left if spoils(q, hull)}
            late = bool(earlier) and any(on[0] * (q.x - place.x) < 0 for q in held)  # its problem is a later one
```

In `src/openconv/trapezoid.py`, replace:
```python
        return out

    def check_sets(self, i: int, place: Place, problem: Problem) -> None:
```
with:
```python
        return out

    def out_of_reach(self, ordered: list[Place], guards: set[Fraction]) -> list[set[Place]]:
        """The earlier sites that each site leaves in u: a data point or range end other than a guard leaves those past
        real reach (spec 9.1). A site that keeps an earlier one keeps what that one keeps, and that one keeps what the
        site keeps, so the earlier problems are the prefixes of the later ones that weights.kinds rebuilds."""
        earlier = [[q for q in ordered[:n] if not q.trivial or q.x in guards] for n in range(len(ordered))]
        left = [
            {
                q
                for q in earlier[n]
                if q.x not in guards
                and leavable(q)
                and abs(q.x - s.x) >= self.real_reach
                and (s.x, q.x) not in self.pinned
            }
            if s.rank in (DATA, END) and s.x not in guards and not s.pairs
            else set()
            for n, s in enumerate(ordered)
        ]
        number = {q: n for n, q in enumerate(ordered)}
        changed = True
        while changed:
            changed = False
            for n, before in enumerate(earlier):
                for m in (number[q] for q in before if q not in left[n]):
                    kept, undo = set(earlier[m]) - left[m], left[m] - left[n]
                    if left[n] & kept or undo:
                        left[n] -= kept
                        left[m] -= undo
                        changed = True
        return left

    def check_sets(self, i: int, place: Place, problem: Problem) -> None:
```

- [ ] **Step 5: List the shipped problems on 201 nodes and compute their moments**

In `src/openconv/weights/shipped.py`, replace:
```python
N = 161  # outputs enough for every gap below STEPS on each grid
```
with:
```python
N = 201  # outputs enough for every gap below STEPS on each grid, and range ends past real reach
```

Run:
```bash
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python -m openconv.weights.shipped
sha256sum src/openconv/weights/shipped.npz
git diff --stat src/openconv/weights/shipped.npz
```
Expected: `998 problems in 96.8 s to /home/ohaas/phd/openConv/src/openconv/weights/shipped.npz`, with 16 processes on the 16 cores of `taskset`; then `5659004fce54e677ee06704120b3872ba0cf53a41f309da230c5e03bfb32aa17  src/openconv/weights/shipped.npz`, the archive of the replay to the byte, since `numpy.savez_compressed` writes no time; then `src/openconv/weights/shipped.npz | Bin 539790 -> 549551 bytes` and `1 file changed, 0 insertions(+), 0 deletions(-)`.

- [ ] **Step 6: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py tests/test_builtins_radial.py "tests/test_plan.py::test_conv_rejects[value]" -k "real_reach or keep_one_another or keep_the_points or keep_a_far or conv_rejects"`
Expected: `14 passed, 298 deselected in 42.29s`.

- [ ] **Step 7: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1649 passed, 376 deselected`, after about 18 minutes.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/trapezoid.py src/openconv/weights/shipped.npz src/openconv/weights/shipped.py tests/test_builtins_radial.py tests/test_plan.py tests/test_trapezoid.py
git commit -q -m "feat(trapezoid): data points and range ends leave far real points in u past real reach" \
  -m "A data point or range end of order k leaves a real point of the kernel or the data in u from real_reach(k, eps) steps on, 163 at the default order and eps: a point rho steps away costs at most C_k (rho - (k - 1) / 2)^-(k + 1) of the sum of |K D f|, with C_k from sweeps (LEAVE). Guards, kinks, pairs, complex points and factors with alpha outside [-1, 1/2] or more than two logs stay in W. A site keeps the points within its stencil, and a data point or range end that keeps a data point in one term keeps it in every term, so that past real reach the sites of all terms can agree, join and take value. The shipped moments add the 34 rows of the far end of kernel 17 on Sinh grids from r = 0, which keeps the zero of r there (N = 201)."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try, since the branch now adds ten tests (Global Constraints): run the same command again. Then `107 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(trapezoid): data points and range ends leave far real points in u past real reach`; `git status --short` prints nothing.

- [ ] **Step 9: Hold every real point at every distance, to see the thin disc raise**

In `src/openconv/trapezoid.py`, replace:
```python
        self.real_reach = real_reach(order, eps)  # in steps: data points and range ends leave real points past this
```
with:
```python
        self.real_reach = math.inf  # in steps: data points and range ends leave real points past this
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_builtins_radial.py -k past_real_reach
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 159 deselected in 0.22s`, where the test fails with `ValueError: at y = 1e-06 the terms reach 116 times value where the rule takes them one by one (rule 3), but at most 100 times keeps the errors of the rule small`, and the hint to units. After the restore, `git status --short` prints nothing.

- [ ] **Step 10: Let the sites decide alone, to see the data points disagree**

In `src/openconv/trapezoid.py`, replace:
```python
        changed = True
        while changed:
```
with:
```python
        changed = False
        while changed:
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py -k keep_one_another
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 150 deselected in 0.11s`, where the test fails: the data point at 28.3 steps holds $y$ from the output 16 on, though it keeps the one at 20.3, which holds $y$ from the output 8 on. After the restore, `git status --short` prints nothing.

- [ ] **Step 11: Pin only the points within stencils, to see kernel 4 split at the ends**

In `src/openconv/trapezoid.py`, replace:
```python
            split = kept & dropped | {pair for pairs in self.spoiled.values() for pair in pairs}
```
with:
```python
            split = {pair for pairs in self.spoiled.values() for pair in pairs}
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py -k keep_a_far
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 150 deselected in 0.29s`, where the test fails: the sites at the range ends 0 and 60 stay one per term, `(0, 0)`, `(0, 1)`, `(60, 0)` and `(60, 1)`, instead of one joined site each. After the restore, `git status --short` prints nothing.

- [ ] **Step 12: Pin only the points that the terms disagree on, to see a stencil spoiled**

In `src/openconv/trapezoid.py`, replace:
```python
            split = kept & dropped | {pair for pairs in self.spoiled.values() for pair in pairs}
```
with:
```python
            split = kept & dropped
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py -k keep_the_points
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 150 deselected in 0.09s`, where the test fails: the end at 0 holds $y$ only up to the output 5, so the outputs 6 and 7 leave it in $u$ within the stencil of nodes 1 to 8. After the restore, `git status --short` prints nothing.

- [ ] **Step 13: Count exponents up to 1 as measured, to see the end leave $\lvert r - y \rvert^{3/4}$**

In `src/openconv/trapezoid.py`, replace:
```python
    measured = -1 <= f.alpha <= Fraction(1, 2) and f.logs <= 2  # noqa: PLR2004
```
with:
```python
    measured = -1 <= f.alpha <= 1 and f.logs <= 2  # noqa: PLR2004
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py -k leave_the_point_y
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 1 passed, 149 deselected in 0.10s`, where the case `0.75` fails: the ends hold $\lvert r - y \rvert^{3/4}$ only within 11.8 steps, as they do $\lvert r - y \rvert^{-1/2}$. After the restore, `git status --short` prints nothing.

---

### Task 3: Measurements and the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 6.2, 6.4, 6.5, 8, 9.1, 9.4, 9.5, 10, 13, 17 and 18)

**Interfaces:**
- Consumes, from Tasks 1 and 2 and from M1 to M5c:
  - in `openconv.trapezoid`: `real_reach`, which the scripts replace with a function that returns infinity, to hold every point at every distance, as before Task 2; `MAX_GROWTH`; `Sites(kernel, grid, order, theta, *, data)` with `kernel`, `grid`, the outputs `y`, `needed()` and `check_value(i, j)`, which checks the terms against `value` at the outputs `i` and the nodes `j`, arrays of indices;
  - in `openconv.weights.shipped`: `problems(n: int = N, h: float = STEP) -> dict[str, Problem]`;
  - in `openconv`: `Conv(kernel, grid, ...)` with `execute(f)` and `summary()`, whose line `moments of ...` counts the problems that the package ships, the cache holds and the plan computes; `Kernel`, with `terms` and `support_of(term)`, and `Term`, `Form` and `power`, where a kernel and its terms take arrays as `(y, r)`; the built-ins `exponential(kappa)`, `thin_disc()` and `kramers_kronig()`; the grids `Uniform`, `Log` and `Sinh`; in `openconv.kernels.terms`, `inside(support, y, r)`;
  - in openAbel 0.7.0: `Abel(n, -2, 0.0, h, order=k).execute(f)`, its mode $-2$.
- Produces: the spec with items 1 to 6 of the Spec changes for review. No code.

**Decisions.**
- The counts (item 4). Step 1 lists the problems of $\lvert r - y \rvert^{-1/2}$ with the data $\lvert r - 0.3001 \rvert^{-1/2}$ at $k = 6$ on $[0, 1]$ with 201, 401 and 801 nodes, with far points left in $u$ and with every point held, and compares the problems that ship with those that grids of other sizes and steps need.
- The errors (items 1 to 3). Step 2 runs kernel 4 at $\kappa = 2$ and 10 and the kernel $\lvert r - y \rvert^{-1/2}$ on 61 nodes at `eps` $= 10^{-6}$, where real reach is 11.8 steps, against mpmath; then kernel 20 on Log grids from $10^{-6}$ to $10^6$ against the potential of the disc. Each runs with far points left in $u$ and with every point held. With $y$ held, the terms of kernel 20 pass the limit of Section 13, so the script lifts `MAX_GROWTH` too, to show the errors.
- The plan times (item 4). Step 3 makes the first plan of kernel 17 on Sinh grids of 161 and 401 nodes, each with an empty cache folder, and on 401 nodes also with every point held, as before Task 2. Then it plans chain example 2 twice with one cache folder.
- The examples. Step 4 runs the 21 examples and mode $-2$ at $k = 6$ and 10, so that Sections 15 and 18 keep their numbers.
- The spec. The blocks of Step 5 carry items 1 to 6 into the spec.

- [ ] **Step 1: Count the problems**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/problems.py" <<'EOF'
"""Counts the moment problems of |r - y|^(-1/2) with the data |r - 0.3001|^(-1/2) at order 6, with far points left in u
and with every point held."""

import math

from openconv import grids, trapezoid
from openconv.forms import Form
from openconv.kernels import Kernel, Term, power


def main():
    kernel = Kernel(Term(1.0, power(-0.5, at=lambda y: y)))
    for mode in ("leave", "hold"):
        if mode == "hold":
            trapezoid.real_reach = lambda _k, _eps: math.inf
        for n in (201, 401, 801):
            grid = grids.Uniform(h=1 / (n - 1), n=n)
            sites = trapezoid.Sites(kernel, grid, order=6, theta=0.5, data=Form(power(-0.5, at=0.3001)))
            print(f"{mode}: n = {n}: {len(sites.needed())} problems")


if __name__ == "__main__":
    main()
EOF
cat > "$tmp/grids.py" <<'EOF'
"""Whether the problems that ship, listed on grids of 201 nodes, serve other sizes and steps (spec 9.5)."""

from openconv.weights import shipped


def main():
    base = set(shipped.problems())
    print(f"n = 201: {len(base)} problems")
    for n in (40, 64, 65, 100, 164, 165, 300, 401):
        keys = set(shipped.problems(n))
        print(f"n = {n}: {len(keys)} problems, {len(keys - base)} not listed")
    for steps in (32, 128):
        keys = set(shipped.problems(201, 1 / steps))
        print(f"h = 1/{steps}: {len(keys)} problems, {len(keys - base)} not listed")


if __name__ == "__main__":
    main()
EOF
cap="systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31"
for script in problems grids; do
  OPENCONV_CACHE_DIR="$tmp/cache" $cap uv run python "$tmp/$script.py"
done
rm -rf "$tmp"
```
Expected: after about 20 seconds,
```text
leave: n = 201: 638 problems
leave: n = 401: 672 problems
leave: n = 801: 464 problems
hold: n = 201: 638 problems
hold: n = 401: 1238 problems
hold: n = 801: 2438 problems
n = 201: 998 problems
n = 40: 990 problems, 49 not listed
n = 64: 965 problems, 1 not listed
n = 65: 964 problems, 0 not listed
n = 100: 964 problems, 0 not listed
n = 164: 964 problems, 0 not listed
n = 165: 998 problems, 0 not listed
n = 300: 998 problems, 0 not listed
n = 401: 998 problems, 0 not listed
h = 1/32: 998 problems, 0 not listed
h = 1/128: 998 problems, 0 not listed
```
The range ends of 401 and 801 nodes leave $y$ in $u$ from 163 steps on, so these grids need 672 and 464 problems instead of 1238 and 2438; on 801 nodes the data point lies past real reach of the grid start too. Grids of 65 to 164 nodes need 964 of the 998 problems that ship, and larger grids and other steps all of them. On 40 and 64 nodes the far end of kernel 17 holds its point $-y$ within 64 steps, so 49 and 1 problems are computed at first use (Section 6.5).

- [ ] **Step 2: Measure the errors**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/far.py" <<'EOF'
"""Kernel 4 and |r - y|^(-1/2) on [0, 1] with 61 nodes and the data |r - 1/2|^(1/2) / (1 + r), at eps = 1e-6, where
real reach is 11.8 steps: the largest error against mpmath, with far points left in u and with every point held."""

import mpmath as mp
import numpy as np

import openconv as oc
from openconv import trapezoid

KERNELS = {  # the kernel and its value by mpmath
    "exponential(2)": (oc.kernels.exponential(2.0), lambda r, y: mp.exp(-2 * abs(r - y))),
    "exponential(10)": (oc.kernels.exponential(10.0), lambda r, y: mp.exp(-10 * abs(r - y))),
    "|r - y|^(-1/2)": (oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y))), lambda r, y: abs(r - y) ** -0.5),
}


def integral(value, y):
    """The integral of value(r, y) |r - 1/2|^(1/2) / (1 + r) over [0, 1], by mpmath."""
    return mp.quad(lambda r: value(r, y) * abs(r - 0.5) ** 0.5 / (1 + r), sorted({0, 0.5, y, 1}))


def main():
    grid = oc.grids.Uniform(h=1 / 60, n=61)
    exact = {}
    with mp.workdps(20):
        for name, (_, value) in KERNELS.items():
            exact[name] = np.array([float(integral(value, y)) for y in map(float, grid.r)])
    for mode in ("leave", "hold"):
        if mode == "hold":
            trapezoid.real_reach = lambda _k, _eps: np.inf
        for name, (kernel, _) in KERNELS.items():
            got = oc.Conv(kernel, grid, eps=1e-6, data=oc.Form(oc.power(0.5, at=0.5))).execute(1 / (1 + grid.r))
            print(f"{mode}: {name}, largest error {np.max(np.abs(got / exact[name] - 1)):.3g}")


if __name__ == "__main__":
    main()
EOF
cat > "$tmp/disc.py" <<'EOF'
"""Kernel 20 on Log grids from 1e-6 to 1e6 with the data 1: the growth of its terms and the largest error against the
disc, with range ends that leave y past real reach (python disc.py leave) or hold it (python disc.py hold)."""

import sys

import mpmath as mp
import numpy as np

import openconv as oc
from openconv import trapezoid
from openconv.kernels.terms import inside

CHECK, GROWN = trapezoid.Sites.check_value, [0.0]


def spy(self, i, j):
    """The largest growth over the outputs, as check_value takes it, before it checks."""
    y, r = self.y[i], self.grid.r[j]
    with np.errstate(all="ignore"):
        k = self.kernel(y, r)
        terms = sum(np.abs(np.where(inside(self.kernel.support_of(t), y, r), t(y, r), 0.0)) for t in self.kernel.terms)
    finite = np.isfinite(k) & np.isfinite(terms)
    top = np.zeros(len(self.y)), np.zeros(len(self.y))
    np.maximum.at(top[0], i[finite], terms[finite])
    np.maximum.at(top[1], i[finite], np.abs(k[finite]))
    GROWN[0] = max(GROWN[0], np.max(top[0] / top[1]))
    return CHECK(self, i, j)


def disc(c, y):
    """The integral of 4r / (r + y) K(4ry / (r + y)^2) from 0 to c: the potential of a uniform disc of radius c."""
    if y <= c:
        return 4 * c * mp.ellipe((y / c) ** 2)
    m = (c / y) ** 2
    return 4 * y * (mp.ellipe(m) - (1 - m) * mp.ellipk(m))


def main():
    mode = sys.argv[1]
    if mode == "hold":
        trapezoid.real_reach = lambda _k, _eps: np.inf
        trapezoid.MAX_GROWTH = np.inf
    trapezoid.Sites.check_value = spy
    for steps in (4, 8, 16):
        n = round(np.log(1e12) * steps) + 1
        grid = oc.grids.Log(r0=1e-6, h=1 / steps, n=n)
        GROWN[0] = 0.0
        try:
            got = oc.Conv(oc.kernels.thin_disc(), grid).execute(np.ones(n))
        except ValueError as error:
            print(f"{mode}: h = 1/{steps}, n = {n}: growth {GROWN[0]:.3g}, raises: {str(error).split(':')[0]}")
            continue
        with mp.workdps(20):
            exact = np.array([float(disc(grid.r[-1], mp.mpf(y)) - disc(grid.r[0], mp.mpf(y))) for y in grid.r])
        largest = np.max(np.abs(got / exact - 1))
        print(f"{mode}: h = 1/{steps}, n = {n}: growth {GROWN[0]:.3g}, largest error {largest:.3g}")


if __name__ == "__main__":
    main()
EOF
cap="systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31"
OPENCONV_CACHE_DIR="$tmp/cache" $cap uv run python "$tmp/far.py"
for mode in leave hold; do
  OPENCONV_CACHE_DIR="$tmp/cache" $cap uv run python "$tmp/disc.py" $mode
done
rm -rf "$tmp"
```
Expected: after about 13 minutes,
```text
leave: exponential(2), largest error 5.29e-11
leave: exponential(10), largest error 5.19e-08
leave: |r - y|^(-1/2), largest error 4.03e-08
hold: exponential(2), largest error 3.62e-11
hold: exponential(10), largest error 5.65e-08
hold: |r - y|^(-1/2), largest error 5.04e-11
leave: h = 1/4, n = 112: growth 133, raises: at y = 1e-06 the terms reach 133 times value where the rule takes them one by one (rule 3), but at most 100 times keeps the errors of the rule small
leave: h = 1/8, n = 222: growth 87.2, largest error 5.31e-08
leave: h = 1/16, n = 443: growth 41.3, largest error 5.45e-10
hold: h = 1/4, n = 112: growth 133, largest error 4.38e-06
hold: h = 1/8, n = 222: growth 116, largest error 5.31e-08
hold: h = 1/16, n = 443: growth 103, largest error 5.45e-10
```
For kernel 4 the kink at $y$ keeps the data point at every distance, so the range ends keep it in both terms, and the errors stay close to those with every point held. For $\lvert r - y \rvert^{-1/2}$ the range ends and the data point leave $y$ in $u$ past real reach, and the error grows to $4.0 \times 10^{-8}$, below `eps` of $h \sum \lvert K D f \rvert$ (Section 9.1). Kernel 20 raises with $h = 1/4$, where all 111 steps of the grid lie within real reach. With $h = 1/8$ and $1/16$ the range ends past real reach cut the growth from 116 and 103 to 87 and 41, below the limit of 100, with the errors of $y$ held.

- [ ] **Step 3: Time the first plans**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/first_plan.py" <<'EOF'
"""The first plan of kernel 17 on a Sinh grid of N nodes, with far points left in u (python first_plan.py N leave) or
every point held (python first_plan.py N hold), and the cache folder that OPENCONV_CACHE_DIR names."""

import math
import sys
import time

import openconv as oc
from openconv import trapezoid


def main():
    n, mode = int(sys.argv[1]), sys.argv[2]
    if mode == "hold":
        trapezoid.real_reach = lambda _k, _eps: math.inf
    start = time.perf_counter()
    conv = oc.Conv(oc.kernels.kramers_kronig(), oc.grids.Sinh(r0=0.1, h=1 / 64, n=n), output_shift=0.5)
    seconds = time.perf_counter() - start
    line = next(s for s in conv.summary().splitlines() if s.startswith("moments"))
    print(f"{mode}: n = {n}: first plan {seconds:.1f} s, {line}")


if __name__ == "__main__":
    main()
EOF
cat > "$tmp/cold.py" <<'EOF'
"""The moments line of the summary of chain example 2's plan, with the cache folder that OPENCONV_CACHE_DIR names."""

import openconv as oc


def main():
    kernel = oc.Kernel(
        oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
        support="r > y",
    )
    grid = oc.grids.Uniform(h=1 / 16, n=321)
    data, result = oc.Form(oc.power(-2, at=0)), oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)])
    text = oc.Conv(kernel, grid, order=10, data=data, result=result).summary()
    print(next(s for s in text.splitlines() if s.startswith("moments")))


if __name__ == "__main__":
    main()
EOF
cap="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31"
for args in "161 leave" "401 leave" "401 hold"; do
  rm -rf "$tmp/cache"
  OPENCONV_CACHE_DIR="$tmp/cache" $cap uv run python "$tmp/first_plan.py" $args
done
rm -rf "$tmp/cache"
for run in cold warm; do
  OPENCONV_CACHE_DIR="$tmp/cache" $cap uv run python "$tmp/cold.py"
done
rm -rf "$tmp"
```
Expected: after about 7 minutes,
```text
leave: n = 161: first plan 74.3 s, moments of 388 problems: 99 shipped, 0 cached, 289 computed
leave: n = 401: first plan 160.2 s, moments of 666 problems: 134 shipped, 0 cached, 532 computed
hold: n = 401: first plan 166.2 s, moments of 868 problems: 99 shipped, 0 cached, 769 computed
moments of 132 problems: 67 shipped, 0 cached, 65 computed
moments of 132 problems: 67 shipped, 65 cached, 0 computed
```
On 161 nodes the first plan is that of M4h. On 401 nodes the far end leaves $y$ and $-y$ past real reach, so the plan takes 134 problems from the package and computes 532, against 99 and 769 with every point held. The plan times depend on the load of the machine. Chain example 2 computes its 65 problems in the first plan and none in the second.

- [ ] **Step 4: Run the examples and mode $-2$**

Run:
```bash
repo=$(pwd); tmp=$(mktemp -d)
cat > "$tmp/mode2.py" <<'EOF'
"""Mode -2 on the field of a hydrogen atom at three steps and two orders, against the closed form and openAbel."""

import numpy as np
import openabel
from scipy.special import k0, k1

import openconv as oc


def main():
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
                f" largest difference from openAbel {np.abs(got - theirs).max():.2g}, H(0) = {float(got[0])}",
            )
        print(f"k = {k}: orders {np.log2(largest[0] / largest[1]):.2f} and {np.log2(largest[1] / largest[2]):.2f}")


if __name__ == "__main__":
    main()
EOF
cap="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31"
cd "$tmp"
for path in "$repo"/examples/example*.py; do
  out=$(OPENCONV_CACHE_DIR="$tmp/cache" MPLBACKEND=Agg $cap uv run -q --project "$repo" python -W "ignore:FigureCanvasAgg is non-interactive" "$path" 2>&1 | tr '\n' ' ')
  echo "$(basename "$path" .py): ${out% }"
done
OPENCONV_CACHE_DIR="$tmp/cache" $cap uv run -q --project "$repo" python "$tmp/mode2.py"
cd "$repo" && rm -rf "$tmp"
```
Expected: after about 3 minutes,
```text
example001_gaussian: largest error 1.1e-09
example002_lorentzian: largest error 5.1e-11
example003_soft_coulomb: largest error 5.1e-11
example004_exponential: largest error 5.9e-11
example005_causal_exponential: largest error 8.2e-11
example006_running_integral: largest error 4.8e-11
example007_riesz: largest error 7.1e-11
example008_riemann_liouville: largest error 4.0e-11
example009_logarithmic: largest error 3.6e-11
example010_hilbert: largest error 1.4e-10
example011_finite_hilbert: largest error 1.9e-11
example012_abel: largest error 1.2e-09
example013_abel_inverse_kernel: largest error 5.7e-12
example014_cormack: largest error 6.9e-10
example015_erdelyi_kober: largest error 7.1e-10
example016_stieltjes: largest error 9.8e-14
example017_kramers_kronig: largest error 5.8e-12
example018_multipole: largest error 1.4e-09
example019_screened_multipole: largest error 1.6e-10
example020_thin_disc: largest error 7.0e-11
example202_screened_hydrogen: largest error 2.5e-11 largest difference from openAbel 6.7e-16
k = 6, h = 1/8: largest error 5.19e-06 at y = 0.125, largest difference from openAbel 6.7e-16, H(0) = 2.0
k = 6, h = 1/16: largest error 1.26e-07 at y = 0.0625, largest difference from openAbel 4.4e-16, H(0) = 2.0
k = 6, h = 1/32: largest error 2.45e-09 at y = 0.03125, largest difference from openAbel 1.1e-15, H(0) = 2.0
k = 6: orders 5.37 and 5.68
k = 10, h = 1/8: largest error 1.35e-08 at y = 0.125, largest difference from openAbel 4.4e-16, H(0) = 2.0
k = 10, h = 1/16: largest error 2.51e-11 at y = 0.0625, largest difference from openAbel 6.7e-16, H(0) = 2.0
k = 10, h = 1/32: largest error 3.42e-14 at y = 0.03125, largest difference from openAbel 1.1e-15, H(0) = 2.0
k = 10: orders 9.07 and 9.52
```
The examples run in a temporary folder, since each writes its figure to the current folder. They print the largest errors of M4j, and example 202 those of M5a. Mode $-2$ gives the errors and orders of Section 18 (M5a), and openAbel's mode $-2$ agrees to $1.1 \times 10^{-15}$: for kernels 12 to 15 the point $y$ ends the support $r > y$, a guard, so the range ends hold it at every distance.

- [ ] **Step 5: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
3. **Terms near the points.** The terms add up to the kernel near every declared point. When they hold only near the points, pass `value`. An example is $A \log \lvert r - y \rvert + B$ with $A$ and $B$ from series that converge only near $y$. The rule takes the terms one by one wherever a site holds a point of the kernel, and the planner checks there that they add up to `value` (Section 13). Grid ends and data points hold the kernel's real points other than kinks at every distance (Section 9.1). So until they can leave far points in $u$ and take `value` (M5, Section 17), the terms must also add up to `value` on their stencils.
```
with:
```
3. **Terms near the points.** The terms add up to the kernel near every declared point. When they hold only near the points, pass `value`. An example is $A \log \lvert r - y \rvert + B$ with $A$ and $B$ from series that converge only near $y$. The rule takes the terms one by one wherever a site holds a point of the kernel, and the planner checks there that they add up to `value` (Section 13). Data points and range ends leave the kernel's real points in $u$ past real reach, 163 steps at the default order and `eps`, where the sites of all terms agree and $u$ takes the kernel from `value` (Section 9.1, M5d). Nearer, and for the points that Section 9.1 keeps at every distance, the terms must also add up to `value` on their stencils.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Interpolation.** $T$ and the corrections use the samples as they are. The FMM far field needs kernel values between samples. It interpolates them with barycentric polynomials of degree 16 through the 17 samples around the nearest one, in log scale where these samples have one sign and the log polynomial holds them, since near a zero of the samples the linear one holds them better. Each polynomial is checked against the one of degree 14 half a step to each side of its sample: where the two differ by more than $\varepsilon$, relative to the largest sample of the polynomial or in log scale, above the rounding of the samples times the Lebesgue constant, the sample is not held. The kernel is NaN between samples that are not held and beyond the samples, so admissibility leaves those pairs to the near field (Section 11), which sums them directly, and the plan warns (Section 13). Item 7 of Section 18 measures the error.
```
with:
```
**Interpolation.** $T$ and the corrections use the samples as they are. The FMM far field needs kernel values between samples. It interpolates them with barycentric polynomials of degree 16 through the 17 samples around the nearest one, in log scale where these samples have one sign and the log polynomial holds them, since near a zero of the samples the linear one holds them better. Each polynomial is checked against the one of degree 14 half a step to each side of its sample: where the two differ by more than $\varepsilon$, relative to the largest sample of the polynomial or in log scale, above the rounding of the samples times the Lebesgue constant, the sample is not held. The kernel is NaN between samples that are not held and beyond the samples, so admissibility leaves those pairs to the near field (Section 11), which sums them directly, and the plan warns (Section 13). A limit row that reads the kernel there raises `ValueError`, with the hint to the other output shift (Section 8, M5d). Item 7 of Section 18 measures the error.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- **Declarations.** Check K (math item 1) fixed them. Kernel 4 is declared as a kink (rule 5): the terms $\cosh(\kappa (r - y))$ and $-\sinh(\kappa (r - y))/(r - y)$ times `power(1, at=y)`, and `value` for the kernel. The kink gives order $k + 2$ away from grid ends, where two pieces would give $k + 1$; grid ends give $k + 1$ at every output. The terms grow like $e^{\kappa \lvert r - y \rvert}$ and cancel, so the rule takes them only near the kink: at $\kappa = 10$ on $[0, 3]$ with $h = 1/64$ the largest error is $1.4 \times 10^{-7}$, against $0.31$ from the terms alone. Near grid ends the terms grow to about $e^{(k - 1) \kappa h}$ times the kernel on the stencils. At $k = 6$ and $h = 1/64$ the end outputs have errors of $3.1 \times 10^{-4}$ at $\kappa h = 1/2$ and $7.7 \times 10^{-2}$ at $\kappa h = 1$, against $1.3 \times 10^{-5}$ and $1.6 \times 10^{-4}$ inside. Past a growth of about 150 the ends lose to order 0, so the planner raises past 100 (Section 13). Kernel 11 is kernel 10 on a grid from $-1$ to $1$. With a data point other than at the right grid end and $\theta > 0$, the point of the last output of kernels 10 and 11 lies past the grid end, on a side that the data point sums over, so the right grid end guards it (Section 9.1). With $\theta = 0$ that output lies on the grid end and diverges (Section 13). Kernels 18 and 19 are declared as two pieces with their own support: the piece for $r < y$ declares the zero $r^l$ at $r = 0$ for $l \ge 1$, odd for odd $l$, since parity takes the formulas at $r < 0$, where $r_< = r$ (Section 7), and the piece for $r > y$ the pole $r^{-(l + 1)}$ there. Left in $u$, the zero drops kernel 18's order near the start of an Atomic grid at $k = 6$ to $4.64$ at $l = 4$ and $3.52$ to $3.58$ at $l = 6$ (M4d). Kernels 7, 9 and 10 are declared by their factor at $y$. Kernel 16 declares its pole at $-y$, and kernel 17 its principal value at $y$, its pole at $-y$ and the zero of $r$ at $r = 0$. Kernel 20 is two terms in closed form: $\log \lvert r - y \rvert$ times $-8r K(m_1)/(\pi (r + y))$ with $m_1 = ((r - y)/(r + y))^2$, and a rest that is smooth at $y$, with `value` for the kernel. Its terms grow with $\lvert \log r \rvert$ and cancel, so units in which the grid ends near $r = 1$ keep them small: on a Log grid from $10^{-6}$ to $10^6$ with $h = 1/8$ they reach 116 times `value`, past the limit of Section 13, and from $10^{-12}$ to $1$ at most 16 times. On a Log grid the point $-y$ lies at $t = s + \mathrm{i}\pi$, far from the axis: kernel 17 declares it, and kernel 20, which supports Log grids only, does not. Kernels 12 and 15 declare the zero of $2r$ at $r = 0$, as the hand-made Abel kernel of Section 5.3 does, and kernel 14 declares its pole there for $n \ge 2$. Left in $u$, the zero costs kernel 12 up to half an order near the axis of an Atomic grid, and the pole drops kernel 14's order there to about 1 (check N). At $y = 0$ the kernel is $2 T_n(0)$, yet the exponents at $r = 0$ add up to $-n$. For odd $n$ the coefficient is zero there. For even $n \ge 2$ the term $2 T_n(0)\, r/\sqrt{r^2 - y^2}$ (kernel 12 times $T_n(0)$) splits off, so the rest is zero there too. The planner leaves out a term whose coefficient is zero on its range (Section 10). On grids that start at $r = 0$ or half a step from it, a zero of the data at $r = 0$ is declared as a data form, such as `power(3, at=0)` for `cormack(3)` and `power(1, at=0)` for kernel 16 with the data $r e^{-r}$ (Section 8). Undeclared, kernel 13 diverges at $y = 0$ with $\theta = 0$, and near the grid start at $k = 6$ `cormack(3)` drops from order $6.65$ to $4.24$ at $\theta = \tfrac12$ and to $5.33$ at $\theta = 0$ (M4c). On the Atomic and Uniform grids from half a step it drops to $4.29$ and $3.99$, and kernel 16 at $k = 2$ to $1.66$ to $1.90$ on the Atomic grid from half a step (M4d).
- **Shipped tables.** Built-ins ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ at the default order $k = 6$ (Section 9.5): those of every row and of every other problem of kernels 1, 4 to 6, 9 to 13, 16, 17 and 20 whose points all lie on the axis within 64 steps of its site, 964 problems. They serve every step, and every grid from 65 nodes on: on smaller grids the sites of kernel 17 at its far end hold its point $-y$ within 64 steps, so their problems change with $n$ and are computed at first use (M4i). At other orders a first plan computes the problems of sites after earlier sites, whose stencils are part of the problem (Section 9.1): 63 of kernel 17 at every order, and $4 (k - 6)$ of kernel 4 from $k = 7$ on. A problem whose points lie farther away, rows aside, belongs to one output and is computed at first use: on Uniform and Sinh grids kernel 17 keeps up to two per output, at its grid ends and where a site holds both $y$ and $-y$, so that a first plan on a Sinh grid of 161 nodes computes 289 problems in 75 s (M4h). Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), those of the powers at $r = 0$ whose exponents depend on $n$ or $l$ (14, 18, 19), and those of the complex points (2, 3). On Uniform grids these are one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ at the complex site, and one set per gap at the grid ends less than 12 steps from the pair. Grid ends farther away fold the series of the pair and need no moments (Section 9.3). On mapped grids the pair moves with the output, so there they are one set per output at the complex site and at each range end that holds the pair without folding it (Sections 9.3 and 9.5).
```
with:
```
- **Declarations.** Check K (math item 1) fixed them. Kernel 4 is declared as a kink (rule 5): the terms $\cosh(\kappa (r - y))$ and $-\sinh(\kappa (r - y))/(r - y)$ times `power(1, at=y)`, and `value` for the kernel. The kink gives order $k + 2$ away from grid ends, where two pieces would give $k + 1$; grid ends give $k + 1$ at every output. The terms grow like $e^{\kappa \lvert r - y \rvert}$ and cancel, so the rule takes them only near the kink: at $\kappa = 10$ on $[0, 3]$ with $h = 1/64$ the largest error is $1.4 \times 10^{-7}$, against $0.31$ from the terms alone. Near grid ends the terms grow to about $e^{(k - 1) \kappa h}$ times the kernel on the stencils. At $k = 6$ and $h = 1/64$ the end outputs have errors of $3.1 \times 10^{-4}$ at $\kappa h = 1/2$ and $7.7 \times 10^{-2}$ at $\kappa h = 1$, against $1.3 \times 10^{-5}$ and $1.6 \times 10^{-4}$ inside. Past a growth of about 150 the ends lose to order 0, so the planner raises past 100 (Section 13). Kernel 11 is kernel 10 on a grid from $-1$ to $1$. With a data point other than at the right grid end and $\theta > 0$, the point of the last output of kernels 10 and 11 lies past the grid end, on a side that the data point sums over, so the right grid end guards it (Section 9.1). With $\theta = 0$ that output lies on the grid end and diverges (Section 13). Kernels 18 and 19 are declared as two pieces with their own support: the piece for $r < y$ declares the zero $r^l$ at $r = 0$ for $l \ge 1$, odd for odd $l$, since parity takes the formulas at $r < 0$, where $r_< = r$ (Section 7), and the piece for $r > y$ the pole $r^{-(l + 1)}$ there. Left in $u$, the zero drops kernel 18's order near the start of an Atomic grid at $k = 6$ to $4.64$ at $l = 4$ and $3.52$ to $3.58$ at $l = 6$ (M4d). Kernels 7, 9 and 10 are declared by their factor at $y$. Kernel 16 declares its pole at $-y$, and kernel 17 its principal value at $y$, its pole at $-y$ and the zero of $r$ at $r = 0$. Kernel 20 is two terms in closed form: $\log \lvert r - y \rvert$ times $-8r K(m_1)/(\pi (r + y))$ with $m_1 = ((r - y)/(r + y))^2$, and a rest that is smooth at $y$, with `value` for the kernel. Its terms grow with $\lvert \log r \rvert$ and cancel, so units in which the grid ends near $r = 1$ keep them small: on a Log grid from $10^{-6}$ to $10^6$ with $h = 1/4$, $1/8$ and $1/16$, sites that hold $y$ at every distance take terms of up to 133, 116 and 103 times `value`, past the limit of Section 13, and from $10^{-12}$ to $1$ at most 16 times with $h = 1/8$. Range ends past real reach leave $y$ in $u$ and take `value` (Section 9.1), and the terms reach 133, 87 and 41 times `value`. The grid of $h = 1/4$ spans 111 steps, all within real reach, and the planner raises there. With $h = 1/8$ and $1/16$ the plans miss the potential of the disc by $5.3 \times 10^{-8}$ and $5.5 \times 10^{-10}$ relatively, as they do with $y$ held at every distance and no limit (M5d). On a Log grid the point $-y$ lies at $t = s + \mathrm{i}\pi$, far from the axis: kernel 17 declares it, and kernel 20, which supports Log grids only, does not. Kernels 12 and 15 declare the zero of $2r$ at $r = 0$, as the hand-made Abel kernel of Section 5.3 does, and kernel 14 declares its pole there for $n \ge 2$. Left in $u$, the zero costs kernel 12 up to half an order near the axis of an Atomic grid, and the pole drops kernel 14's order there to about 1 (check N). At $y = 0$ the kernel is $2 T_n(0)$, yet the exponents at $r = 0$ add up to $-n$. For odd $n$ the coefficient is zero there. For even $n \ge 2$ the term $2 T_n(0)\, r/\sqrt{r^2 - y^2}$ (kernel 12 times $T_n(0)$) splits off, so the rest is zero there too. The planner leaves out a term whose coefficient is zero on its range (Section 10). On grids that start at $r = 0$ or half a step from it, a zero of the data at $r = 0$ is declared as a data form, such as `power(3, at=0)` for `cormack(3)` and `power(1, at=0)` for kernel 16 with the data $r e^{-r}$ (Section 8). Undeclared, kernel 13 diverges at $y = 0$ with $\theta = 0$, and near the grid start at $k = 6$ `cormack(3)` drops from order $6.65$ to $4.24$ at $\theta = \tfrac12$ and to $5.33$ at $\theta = 0$ (M4c). On the Atomic and Uniform grids from half a step it drops to $4.29$ and $3.99$, and kernel 16 at $k = 2$ to $1.66$ to $1.90$ on the Atomic grid from half a step (M4d).
- **Shipped tables.** Built-ins ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ at the default order $k = 6$ (Section 9.5): those of every row and of every other problem of kernels 1, 4 to 6, 9 to 13, 16, 17 and 20 whose points all lie on the axis within 64 steps of its site, 998 problems. They serve every step, and every grid from 65 nodes on: on smaller grids the sites of kernel 17 at its far end hold its point $-y$ within 64 steps, so their problems change with $n$ and are computed at first use (M4i). Grids of 65 to 164 nodes need 964 of them. The other 34 are rows in $1/n$ of kernel 17's far end on Sinh grids from $r = 0$, which leaves $y$ and $-y$ past real reach and keeps the zero of $r$ at $r = 0$ (M5d). At other orders a first plan computes the problems of sites after earlier sites, whose stencils are part of the problem (Section 9.1): 63 of kernel 17 at every order, and $4 (k - 6)$ of kernel 4 from $k = 7$ on. A problem whose points lie farther away, rows aside, belongs to one output and is computed at first use: on Uniform and Sinh grids kernel 17 keeps up to two per output, at its grid ends and where a site holds both $y$ and $-y$, so that a first plan on a Sinh grid of 161 nodes computes 289 problems in 75 s (M4h). On 401 nodes the far end leaves $y$ and $-y$ past real reach at 237 outputs, and a first plan takes 134 problems from the package and computes 532 in 160 s, against 99 and 769 in 166 s with them held at every distance (M5d). Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), those of the powers at $r = 0$ whose exponents depend on $n$ or $l$ (14, 18, 19), and those of the complex points (2, 3). On Uniform grids these are one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ at the complex site, and one set per gap at the grid ends less than 12 steps from the pair. Grid ends farther away fold the series of the pair and need no moments (Section 9.3). On mapped grids the pair moves with the output, so there they are one set per output at the complex site and at each range end that holds the pair without folding it (Sections 9.3 and 9.5).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- The slopes $d_i$ come from central differences, rounded to fractions with denominators up to 1000. An inner output takes the limit from both sides, which agree to $10^{-12}$ relatively, or the planner raises. It raises `ValueError` where $R$ is zero at an output ($\rho > 0$), since $g/R$ is infinite there unless the data vanish, with a hint to the other output shift; where a group has $1 + \sum \alpha < \rho$, so that $g$ grows faster than $R$; and where $R$ is zero or not finite at an output away from its points. Log factors of $R$ at an output, groups with log factors and integrals that are principal values raise `NotImplementedError`.
```
with:
```
- The slopes $d_i$ come from central differences, rounded to fractions with denominators up to 1000. An inner output takes the limit from both sides, which agree to $10^{-12}$ relatively, or the planner raises. It raises `ValueError` where $R$ is zero at an output ($\rho > 0$), since $g/R$ is infinite there unless the data vanish, with a hint to the other output shift; where a group has $1 + \sum \alpha < \rho$, so that $g$ grows faster than $R$; where $R$ is zero or not finite at an output away from its points; and where a limit row reads a coefficient of the kernel that is not finite, such as that of a `Sampled` kernel between samples that its polynomials do not hold (Section 6.4), with the hint to the other output shift (M5d). Log factors of $R$ at an output, groups with log factors and integrals that are principal values raise `NotImplementedError`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- A range end other than a guard holds the earlier sites' factors and the outside points within its stencil, and puts the other outside points into $u$. That costs order $k + 1$, the order of a regular end (Reach, below). If it holds a point behind it after earlier sites, it also holds the points that they hold, since its problem is then a later one. Otherwise, on Uniform grids, it leaves the kinks outside its stencil in $u$, earlier sites among them, and keeps their data factors in $w$: a kink outside a stencil is a polynomial on it. On mapped grids a kink is no polynomial in $t$, so there a range end keeps the kinks of earlier sites whole, and it also holds the kinks beyond its summed range within `KINK_REACH` $= 1$ in $t$. Nearer than that, a kink bends $u$ like $(t - t_q)^{\alpha}$; farther, the variation of the map dominates, and range ends that held the kinks at every distance lost order (M4d).
```
with:
```
- A range end other than a guard holds the factors of the earlier sites that Reach (below) keeps, and the outside points within its stencil, and puts the other outside points into $u$. That costs order $k + 1$, the order of a regular end (Reach, below). If it holds a point behind it after earlier sites, it also holds the points that they hold, since its problem is then a later one. Otherwise, on Uniform grids, it leaves the kinks outside its stencil in $u$, earlier sites among them, and keeps their data factors in $w$: a kink outside a stencil is a polynomial on it. On mapped grids a kink is no polynomial in $t$, so there a range end keeps the kinks of earlier sites whole, and it also holds the kinks beyond its summed range within `KINK_REACH` $= 1$ in $t$. Nearer than that, a kink bends $u$ like $(t - t_q)^{\alpha}$; farther, the variation of the map dominates, and range ends that held the kinks at every distance lost order (M4d).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- **Real points and grid ends** are within reach at every distance. For Abel's kernels, leaving the point $-y$ in $u$ changes the result by 0.042 to 42 times the site's own error at $n = 64$, and by 0.042 to 9.7 times at $n = 512$. At a grid end the change falls half an order faster, but a reach in steps would still depend on $k$, `eps` and the data. Their weights come from tables in $n$ below 32 and rows in $1/n$ beyond (Section 9.3), as openAbel's do from $n = 128$ on; data points have no rows in $1/n$ yet.
```
with:
```
- **Real points and grid ends** are within reach of kernel points and kinks at every distance, and the points outside the summed range are within reach of kernel points and data points at every distance. For Abel's kernels, leaving the point $-y$ in $u$ changes the result by 0.042 to 42 times the site's own error at $n = 64$, and by 0.042 to 9.7 times at $n = 512$. Their weights come from tables in $n$ below 32 and rows in $1/n$ beyond (Section 9.3), as openAbel's do from $n = 128$ on; data points have no rows in $1/n$ yet.
- **Real reach** (M5d). A data point or range end other than a guard leaves an earlier site in $u$ that lies $\rho \ge R_{\mathrm{real}}$ steps away, with $R_{\mathrm{real}} = \max\bigl(k, (k - 1)/2 + (C_k/\varepsilon)^{1/(k + 1)}\bigr)$ and $\varepsilon$ = `eps`, since in $u$ such a point changes the result by at most $C_k (\rho - (k - 1)/2)^{-(k + 1)}$ of $h \sum \lvert K D f \rvert$. That is 163 steps at the default order and `eps`, 55 at $k = 10$, 40 at $k = 19$, $3.5 \times 10^4$ at $k = 2$, and 12 at $k = 6$ with `eps` $= 10^{-6}$; order 0 has no sites. $C_1$ to $C_{19}$ are 0.099, 0.098, 0.16, 0.39, 1.5, 6.2, 32, 190, 1400, $1.3 \times 10^4$, $1.5 \times 10^5$, $2 \times 10^6$, $2.8 \times 10^7$, $4.7 \times 10^8$, $7.6 \times 10^9$, $1.5 \times 10^{11}$, $2.9 \times 10^{12}$, $6.2 \times 10^{13}$ and $1.4 \times 10^{15}$. Each is twice the largest change, times $(\rho - (k - 1)/2)^{k + 1}$, where a range end leaves $y$ at $\rho \ge k$ steps, rounded up to two digits: at the far end of Uniform grids of 12 to 238 nodes with $n \ge 2k + 4$, and of Log grids from $r_0 = 1$ with $h = 1/20$ for $k = 2$, 6, 10, 14 and 19, with $\theta = \tfrac12$, the data $1/(1 + r)$ and the kernels $\lvert r - y \rvert^{\alpha}$ for $\alpha = -\tfrac{9}{10}$, $-\tfrac34$, $-\tfrac12$ and $\tfrac12$, $\log \lvert r - y \rvert$, $\log^2 \lvert r - y \rvert$, $\lvert r - y \rvert^{-1/2} \log \lvert r - y \rvert$ and $1/(r - y)$, less the changes below $2 \times 10^{-14}$, which rounding makes. So a site leaves only kernel points and data points on the axis with $-1 \le \alpha \le \tfrac12$ and at most two log powers, and a site of complex points neither leaves points nor is left. Guards, kinks and the other points stay within reach at every distance. Data points take the constants of range ends. At $k = 6$, with a data point 2.7 steps from the far end of a Uniform grid of 101 nodes, for the kernels $\lvert r - y \rvert^{-1/2}$, $1/(r - y)$ and $\log \lvert r - y \rvert$ with the data exponents $-\tfrac12$, $-\tfrac12$ and $\tfrac12$, a first version of the planner changed the result by up to $3.6 (\rho - 5/2)^{-7}$ where the data point left $y$, and by $11 (\rho - 5/2)^{-7}$ at the first output, where the data point left $y$ that the range end after it held. The rules of the next item exclude that.
- **Sites that agree** (M5d). A site that keeps an earlier site keeps all that the earlier site keeps, and the earlier site keeps all before it that the site keeps, so that the earlier site's problem is the part of the site's problem from which the engine recomputes the earlier weights (Earlier sites, above). A site keeps the left points within its stencil, and a data point or range end that keeps a data point in one term keeps it in every term: else the sites of the output start over with those points kept. Past real reach of the kernel's points the sites of all terms then agree and join, and $u$ takes `value` (Section 10). For $\lvert r - y \rvert^{-1/2}$ with the data $\lvert r - 0.3001 \rvert^{-1/2}$ at $k = 6$ on $[0, 1]$, the planner lists 638, 672 and 464 problems on 201, 401 and 801 nodes, and 638, 1238 and 2438 with every point held at every distance: on 801 nodes the data point lies past real reach of the grid start.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Which families.** Families with $\gamma_c \ge k$ need no correction, and order 0 corrects none, but a family that is infinite at its point keeps its check of convergence at every order (Section 10). Through `Conv` the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, where the plain rule misses by up to $0.21$, and to $3.8 \times 10^{-13}$ with two families on $n = 41$ (M5b). A family that needs no correction has no absorber, so the plan reads its sample on its node, as for the smooth part: for a log family numpy gives $0 \cdot \log 0$ there as nan, and `execute` raises `ValueError` where such a sample is not finite, naming its $r$, its value and the order (M5c).
```
with:
```
**Which families.** Families with $\gamma_c \ge k$ need no correction, and order 0 corrects none, but a family that is infinite at its point keeps its check of convergence at every order (Section 10). Through `Conv` the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, where the plain rule misses by up to $0.21$, and to $3.8 \times 10^{-13}$ with two families on $n = 41$ (M5b). A family that needs no correction has no absorber, so the plan reads its sample on its node, as for the smooth part: for a log family numpy gives $0 \cdot \log 0$ there as nan, and `execute` raises `ValueError` where such a sample is not finite, naming its $r$, its first value that is not finite, in any column of samples of shape $(n, m)$, and the order (M5c, M5d).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- **Shipped tables.** Built-in kernels ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ at $k = 6$, as package data (Section 6.5): `src/openconv/weights/shipped.npz`, 540 kB, under the keys of the files. `python -m openconv.weights.shipped` lists the problems and computes their moments afresh, in 95 s on 16 processes, and the archive is committed with the code. The engine looks in memory, then in the package, then in the files, and computes last; shipped moments never go into the files. A test of the default run fails when the keys of the archive differ from those of the problems the built-ins need, and the slow job computes every shipped moment again (M4h).
```
with:
```
- **Shipped tables.** Built-in kernels ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ at $k = 6$, as package data (Section 6.5): `src/openconv/weights/shipped.npz`, 550 kB, under the keys of the files. `python -m openconv.weights.shipped` lists the problems on grids of 201 nodes, so that range ends lie past real reach (M5d), and computes their moments afresh, in 97 s on 16 processes, and the archive is committed with the code. The engine looks in memory, then in the package, then in the files, and computes last; shipped moments never go into the files. A test of the default run fails when the keys of the archive differ from those of the problems the built-ins need, and the slow job computes every shipped moment again (M4h).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
   - Split the factors into $W$ and $u$. $W$ holds the site's own factor, those of the earlier sites within reach and those of the outside points within reach. The later sites' factors, the coefficient, the far factors, the distortion and $\varphi'$ go into $u$, and so do the kinks that Section 9.1 leaves in $u$.
   - Join the sites of all terms at a data point or grid end into one site of the kernel where they agree: the same local problem and stencil, only data factors in $W$, and the stencil inside every support. Its $u$ takes the kernel as a whole, from `value` where given (Section 6.1).
```
with:
```
   - Split the factors into $W$ and $u$. $W$ holds the site's own factor, those of the earlier sites within reach and those of the outside points within reach. The later sites' factors, the coefficient, the far factors, the distortion and $\varphi'$ go into $u$, and so do the kinks that Section 9.1 leaves in $u$ and the real points that data points and range ends leave there past real reach.
   - Join the sites of all terms at a data point or grid end into one site of the kernel where they agree: the same local problem and stencil, only data factors in $W$, and the stencil inside every support. Its $u$ takes the kernel as a whole, from `value` where given (Section 6.1). A data point or range end that keeps a data point in one term keeps it in every term (Section 9.1, M5d), so past real reach of the kernel's points the sites of all terms can agree.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
  - terms against `value` wherever the rule takes them one by one (rule 3 of Section 6.2), with the message naming the $(y, r)$; where a support ends at $r = y$, `value` can take either side;
```
with:
```
  - terms against `value` wherever the rule takes them one by one (rule 3 of Section 6.2), with the message naming the $(y, r)$ and real reach in steps; where a support ends at $r = y$, `value` can take either side;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
  - for `Sampled` (Section 6.4): `values` that are not one-dimensional, real and finite; the length of `values` against the offsets of the plan, with the message naming the count and the offsets it needs; $\theta$ against parity; the grid, Uniform for a difference kernel and Log for a homogeneous one; a factor or family of the form away from the kernel's point; and parity of the data, which folds a homogeneous kernel;
```
with:
```
  - for `Sampled` (Section 6.4): `values` that are not one-dimensional, real and finite; the length of `values` against the offsets of the plan, with the message naming the count and the offsets it needs; $\theta$ against parity; the grid, Uniform for a difference kernel and Log for a homogeneous one; a factor or family of the form away from the kernel's point; parity of the data, which folds a homogeneous kernel; and a limit row that reads a coefficient of the kernel that is not finite (Section 8);
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after checks U and V in the notes, which extend check R to $k = 11$ to $19$, with outside points and earlier sites, and place the absorbers; M5c, `Sampled` kernels with the FMM interpolation and the extra families of their forms, with the minor items M5b left; M5d, grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2); M5e, chain example 1 and criterion 6. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```
with:
```
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after checks U and V in the notes, which extend check R to $k = 11$ to $19$, with outside points and earlier sites, and place the absorbers; M5c, `Sampled` kernels with the FMM interpolation and the extra families of their forms, with the minor items M5b left; M5d, grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), with the minor items M5c left; M5e, chain example 1 and criterion 6. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Run in M5a.** Mode $-2$ passes end to end with its limit row (item 8).

**Run in M5b.** The absorbers of item 9 pass end to end through `Conv`: the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, and to $3.8 \times 10^{-13}$ with two on $n = 41$. Under parity it stays exact to $10^{-12}$ with a family on a node of the half line whose two images round apart on the full line (final review). Not run: mapped grids, the FMM, exponents near $-1$, two or more log powers, Atomic grids and complex points.
```
with:
```
**Run in M5a.** Mode $-2$ passes end to end with its limit row (item 8).

- On Uniform grids from 0 to 20 with the field of a hydrogen atom (Section 15), the largest errors against the closed form are $5.2 \times 10^{-6}$, $1.3 \times 10^{-7}$ and $2.5 \times 10^{-9}$ at $k = 6$, and $1.4 \times 10^{-8}$, $2.5 \times 10^{-11}$ and $3.4 \times 10^{-14}$ at $k = 10$, for steps of $1/8$, $1/16$ and $1/32$: orders $5.37$ and $5.68$, and $9.07$ and $9.52$, rising towards $k$. They lie at the first output past $y = 0$, next to the limit row, and openAbel's mode $-2$ has the same errors: the two differ by at most $1.1 \times 10^{-15}$. The limit row returns $H(0) = 2$ exactly.
- At $k = 10$ with steps of $1/16$ the plan needs 132 problems, 67 of which the package ships, and plans in 34 s at first use and in 1.1 s from the cache.

**Run in M5b.** The absorbers of item 9 pass end to end through `Conv`: the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, and to $3.8 \times 10^{-13}$ with two on $n = 41$. Under parity it stays exact to $10^{-12}$ with a family on a node of the half line whose two images round apart on the full line (final review). Not run: mapped grids, the FMM, exponents near $-1$, two or more log powers, Atomic grids and complex points.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Run in M5c.** The `Sampled` far field passes item 7 (above). A family of a `Sampled` kernel passes end to end through `Conv` where the absorbers resolve it: $\kappa = e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ with data $e^{-r} \cos r$ at $k = 6$ gains a factor of 3.4 to 10 on $n = 61$ and loses on $n = 31$ (Section 6.4). Not run: kernel families on the FMM, on Log grids and under parity, and two or more families of the kernel.

- On Uniform grids from 0 to 20 with the field of a hydrogen atom (Section 15), the largest errors against the closed form are $5.2 \times 10^{-6}$, $1.3 \times 10^{-7}$ and $2.5 \times 10^{-9}$ at $k = 6$, and $1.4 \times 10^{-8}$, $2.5 \times 10^{-11}$ and $3.4 \times 10^{-14}$ at $k = 10$, for steps of $1/8$, $1/16$ and $1/32$: orders $5.37$ and $5.68$, and $9.07$ and $9.52$, rising towards $k$. They lie at the first output past $y = 0$, next to the limit row, and openAbel's mode $-2$ has the same errors: the two differ by at most $1.1 \times 10^{-15}$. The limit row returns $H(0) = 2$ exactly.
- At $k = 10$ with steps of $1/16$ the plan needs 132 problems, 67 of which the package ships, and plans in 34 s at first use and in 1.1 s from the cache.
```
with:
```
**Run in M5c.** The `Sampled` far field passes item 7 (above). A family of a `Sampled` kernel passes end to end through `Conv` where the absorbers resolve it: $\kappa = e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ with data $e^{-r} \cos r$ at $k = 6$ gains a factor of 3.4 to 10 on $n = 61$ and loses on $n = 31$ (Section 6.4). Not run: kernel families on the FMM, on Log grids and under parity, and two or more families of the kernel.

**Run in M5d.** Data points and range ends leave far real points in $u$ past real reach (Section 9.1), and the plans keep their accuracy.

- Kernel 4 on $[0, 1]$ with 61 nodes, the data $\lvert r - \tfrac12 \rvert^{1/2}/(1 + r)$ and `eps` $= 10^{-6}$, where real reach is 12 steps: the data point lies 30 steps from the range ends, and the kink at $y$ keeps it at every distance, so the range ends keep it in both terms and the terms join there. Against mpmath the largest errors are $5.3 \times 10^{-11}$ at $\kappa = 2$ and $5.2 \times 10^{-8}$ at $\kappa = 10$, and $3.6 \times 10^{-11}$ and $5.7 \times 10^{-8}$ with every point held at every distance. For $\lvert r - y \rvert^{-1/2}$ with the same data the range ends and the data point leave $y$ in $u$ past real reach, and the largest error is $4.0 \times 10^{-8}$, against $5.0 \times 10^{-11}$ with $y$ held at every distance, below `eps` of $h \sum \lvert K D f \rvert$ as Section 9.1 bounds it.
- Kernel 20 on Log grids from $10^{-6}$ to $10^6$ with $h = 1/8$ and $1/16$: the terms reach 87 and 41 times `value` where the rule takes them one by one, below the limit of Section 13, and the errors are those with $y$ held at every distance (Section 6.5).
- Kernel 17 on Sinh grids from $r = 0$: a first plan computes the same 289 problems on 161 nodes, and 532 instead of 769 on 401 nodes (Section 6.5).
- The 20 kernel examples of Section 15 print the largest errors of M4j. Chain example 2, with the field of a hydrogen atom, plans the 132 problems of M5a and gives its errors and orders, and openAbel's mode $-2$ agrees to $1.1 \times 10^{-15}$: for kernels 12 to 15 the point $y$ ends the support $r > y$, a guard, so the range ends hold it at every distance.
- Not run: data points on mapped grids, under parity, on the FMM and next to complex points; absorbers with points left in $u$; and the sweep of data points (Section 9.1) on the final planner.
```

Run: `git diff --stat`
Expected: `.../specs/2026-09-28-openconv-core-design.md | 42 +++++++++++++---------` and `1 file changed, 26 insertions(+), 16 deletions(-)`.

- [ ] **Step 6: Run every test**

Run: `systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `2025 passed in 3116.08s (0:51:56)`.

- [ ] **Step 7: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): data points and range ends that leave far points past real reach, from the M5d runs"
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try again: run the same command again. Then the commit hooks pass or skip, and the new commit `docs(spec): data points and range ends that leave far points past real reach, from the M5d runs`; `git status --short` prints nothing.
