# M5e: Chain Example 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Chain example 1 of spec Section 15, the self-convolution of $e^{-r}$ in the plane in four plans, and criterion 6 of Section 3, with the split of `Sampled` kernels with extra families that its third plan needs (Section 6.4). This is the last part of milestone M5 (Section 17). Task 1 first closes the four minor items that M5d left.

**Architecture:** Task 1 fixes M5d: `Sites.output` finds the data points that range ends keep in one term before it lays out the stencils, with a dry pass of `Sites.term` over each term, and `limits.masses`, `Sites.check_value` and `Sites.smaller` name the causes in their messages. Task 2 splits a difference `Sampled` kernel whose form has extra families, no factors and the support `"all"` into $g + \sum_i c_i F_i$ when the plan binds it (`kernels/sampled.py`, `_split`): the members $F_i$ of the families are factors at $r = y$, and $g$ and the $c_i$ are fitted to the samples nearest $x = 0$, with the reach within which two fits agree. `bind` takes the order. Task 3 lets range ends leave the members at $y$ in $u$ past the reach of the split (`Sites.left_by_end`), and the absorbers too where their stencils stay away from $y$ (`Sites.dropped`). Task 4 adds chain example 1, its docs page and the tests of criterion 6. Task 5 measures the errors and plan times and amends the spec.

**Tech Stack:** Python 3.14, NumPy (`numpy.polynomial.legendre`), SciPy (`special.k0`, `k1` and `kn`, `integrate.quad`), mpmath (the exact results of Tasks 3 and 5), matplotlib (Task 4), pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 3, 6.4, 8, 9.1, 9.4, 10, 13, 14, 15, 17 and 18.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of `d2785fb` with Python 3.14.8, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1 and matplotlib 3.11.2, and the Expected lines come from that run. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed at the commits of Tasks 1 to 4 and after Task 5, the pre-commit hooks of M1 changed no file at any commit, and the checks of the commit guard (Global Constraints) passed on the whole branch. Tests and scripts run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`). They run in a systemd scope with `MemoryMax=4G` (`6G` for `-m ""`), so that a run that grows past it is killed and leaves the rest of the machine alone, under `choom -n 1000`, so that the kernel kills that run first when the machine runs short of memory, and under `timeout`. Look at `free -h` before a long run: other sessions share the 31 GB. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty cache folder of its own (`tests/conftest.py`), while the shipped moments still come from the package.

**Terms.**
- Hold, keep and leave: a site holds a point where its local problem takes the point's factor in $W$ (spec Section 9.1), and leaves it in $u$ otherwise. A site keeps an earlier site that it holds.
- Real reach: `Sites.real_reach`, 163.4 steps at the default order 6 and `eps` (M5d). Range ends leave kernel points and data points on the axis past it in $u$, where $u$ takes `value`. Data points keep every point at every distance.
- The split: a difference `Sampled` kernel whose form has extra families, no factors and the support `"all"` binds as $\kappa = g + \sum_i c_i F_i$ (Task 2). The members $F_i = \lvert x \rvert^\gamma \log^j \lvert x \rvert$, $j = 0, \dots, m$, of each family $\lvert x \rvert^\gamma \log^m \lvert x \rvert$, without $j = 0$ where $\gamma \ge 0$ is an even integer, are factors at $r = y$, and $g$ and the $c_i$ are smooth coefficients. The bound kernel's `value` is the samples, with $g(0)$ at $x = 0$.
- The fit: least squares on the $M = \min(16, n_s)$ samples nearest $x = 0$ on each side, with $n_s$ the samples on the shorter side, in the Legendre polynomials of $x / (M h)$: 8 for each $c_i$ and the rest for $g$. A second fit with 10 polynomials for each $c_i$ shows where the first holds.
- Reach of the split: the steps $X$ from $x = 0$ within which the two fits give each $c_i$ to $10^{-2}$. `Bound.reach` holds $X h$, a distance, and `Sites.split_reach` holds it in the steps of the plan, at least $k + 2$, for the coarse plans of `estimate_error` too. A plan raises where $X < k + 2$.
- The hull: the absorbers of an output leave the members at $y$ in $u$ only where each of their stencils stays at least $k + 2$ steps from $y$ (Task 3).

## Global Constraints

- Extra families (Section 6.4): "**Extra families.** The form's extra families, $\kappa = g_0 + \lvert x \rvert^\gamma \log^m \lvert x \rvert\, b_0$ with smooth $g_0$ and $b_0$, lie at $r = y$ for the output $y$, and the absorbers of Section 9.4 correct them as families of the data there. Since their point moves with $y$, each output solves mixed weights of its own" Task 2 splits a difference kernel instead (Spec changes for review, item 1).
- Later (Section 6.4): "**Later.** Fitting $g_0$ and $b_0$ once from the samples would give a kernel of two terms, with the family as a factor at $r = y$, whose weights the outputs of a Uniform grid share." Task 2 does this (item 1).
- Real reach (Section 9.1): "So a range end leaves only kernel points and data points on the axis with $-1 \le \alpha \le \tfrac12$ and at most two log powers, and a site of complex points neither leaves points nor is left." Task 3 lets range ends leave the members of a split too, past its reach (item 2).
- Sites that agree (Section 9.1): "A site keeps the left points within its stencil, and a range end that keeps a data point in one term keeps it in every term: else the sites of the output start over with those points kept." Task 1 finds those data points before the stencils (item 6).
- Families of the kernel (Section 9.4): "**Families of the kernel.** The extra families of a `Sampled` kernel (Section 6.4) lie at $r = y$, and the absorbers take them as families of the data, with the same widths." Task 3 lets the absorbers leave the members of a split in $u$ past its reach (item 3).
- Chains (Section 8): "**Chains.** The samples a plan returns are the samples the next plan takes, when: the next plan's data form is the previous plan's result form; its grid is the previous `output_grid`." Plan 3 of chain example 1 takes the samples that plan 2 returns with the family of plan 2 alone as its data form (item 4).
- Limit rows (Section 8): "and where a limit row reads a coefficient of the kernel that is not finite, such as that of a `Sampled` kernel between samples that its polynomials do not hold (Section 6.4), with the hint to the other output shift (M5d)." Task 1 names the cause for other kernels (item 6).
- Errors (Section 13): "terms against `value` wherever the rule takes them one by one (rule 3 of Section 6.2), with the message naming the $(y, r)$ and real reach in steps;" and "or, for a homogeneous kernel with log factors, units in which the grid ends near $r = 1$ (kernels 4 and 20, Section 6.5)". Task 1 rewords both messages (item 6).
- Chain example 1 (Section 15): "**2D radial convolution through projections.** The self-convolution of $e^{-r}$ in the plane, in four plans: 1. the Abel transform $P = 2yK_1(y)$; 2. the derivative $P' = -2yK_0(y)$, from $2y \int_y^\infty f'(r)/\sqrt{r^2 - y^2}\,\mathrm{d}r$ with $f'$ supplied; 3. the convolution $P' * P$, with $P$ as a `Sampled` kernel; 4. $-1/\pi$ times the inverse Abel kernel applied to the result. Each step declares its forms, and the reference is $\pi r^2 K_2(r)/4$." Task 4 adds it (item 5).
- Criterion 6 (Section 3): "6. **Chains.** The chain examples (Section 15) reach the accuracy of their single plans when the forms are declared. When a declared family is removed, `estimate_error` shows the lower order." Task 4 tests both parts (item 5).
- Examples (Section 14): "The default run executes every example with the Agg backend, and checks that it saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that a kernel example transforms the kernel it is named after, that every built-in has its example, and that the docs page of each embeds it." Example 201 passes these checks, and Task 4 adds those of criterion 6.
- Milestones (Section 17): "M5e, chain example 1 and criterion 6."
- Limits (Section 13): "Grids and kernels check their own parameters when they are made, and every count has an upper limit". M5e adds no count that a caller sets: the fit takes at most `FIT` = 16 samples a side, which caps a split at 2 members, and more members raise `ValueError` with a hint.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error, and the slow workflow runs `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only. Every count and size has an upper limit with a clear `ValueError` (above).
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, the `git add` and the lint before the commit included, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, docstrings of more than 3 non-blank lines, and in prose, outside inline code, words such as `should`, `may`, `ensure`, `once the`, `currently` and `appropriate`; the code and the prose of this plan pass it. Where a commit adds tests or module-level helpers, it can hold the new tree once with a note that lists them: commit the same tree again, which passes.
- Git: the branch `m5e-chain-example-1` from an up-to-date master, with one commit per task and no attribution lines in commit messages. No task pushes or starts a workflow: GitHub Actions bills this private repository's minutes, macOS at ten times the rate, and has refused to run since 2026-10-09 for billing. Prose and comments use no en or em dashes.

## Review Focus

1. **Range ends far from $y$ next to a split kernel.** In plan 3 of chain example 1 on the full line $[-4, 4]$ the range ends lie up to 128 steps from $y$ at $h = 1/32$, far past the reach of the split. The $c_i$ are Legendre series in $x / (M h)$, fitted within $M$ steps of $x = 0$, so a range end that holds the members at $y$ reads them far outside the fit. Past the reach the range ends must leave the members in $u$, which takes the kernel from the samples, and the plan must keep its order. Pinned in Task 3, Step 1, by `test_a_split_sampled_kernel_holds_the_order_of_its_plan`, and in Step 7, where range ends never leave a member and the test fails with `ValueError`: the terms reach 107 and 131 times `value` at $y = 0$, past the limit of 100 (rule 3).
2. **An absorber stencil near $y$.** On the half line $[0, 4]$ with $h = 1/8$ the absorbers of the data family $\log r$ at $r = 0$ take stencils of up to 18 nodes from $r = 0$, so for some outputs the member at $y$ lies near or within a stencil, where $u$ is not smooth. The absorbers must hold the members there. Pinned in Task 3, Step 1, by the slow test `test_a_split_sampled_kernel_keeps_the_factor_at_y_where_an_absorber_stencil_comes_near_y`, and in Step 8, where the absorbers leave the members in $u$ whatever their stencils, and the test fails with an error of $9.62$.
3. **A sample at $x = 0$ that the family makes meaningless.** Where a member is infinite or $0 \cdot \log 0$ at $x = 0$, the sample there carries no information that the fit needs, and a caller can pass any number there. `value` must take $g(0)$ from the fit, whatever the sample holds. Pinned in Task 2, Step 1, by `test_a_family_splits_a_sampled_kernel_into_terms_that_add_up_to_its_samples`, which passes 0 at $x = 0$ for the value 2, and in Step 9, where `value` keeps the sample and the test fails.
4. **Samples that hold the coefficient too briefly.** At $h = 0.1$ the kernel $e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ changes within a few steps, and the two fits of its coefficient agree only 4 steps from $x = 0$, while order 6 corrects up to 8 steps from $y$. The plan must raise, naming the member, the steps and the order, and not take a coefficient that the samples do not hold. Pinned in Task 2, Step 1, by `test_a_sampled_family_whose_coefficient_the_samples_hold_too_briefly_raises`, and in Step 10, where the plan does not check the reach and the test fails with `DID NOT RAISE`.
5. **A far data point that range ends keep in one term.** Kernel 4 at $\kappa = 2$ with a data point at 30 steps on a grid of 61 nodes: the range ends keep the data point in the kink term at every distance, and so in the $\cosh$ term too (M5d). Before Task 1 the sites found that only after they had taken their problems, and laid out each output a second time. Pinned in Task 1, Step 3, by `test_range_ends_find_the_data_points_they_keep_before_the_sites_take_their_problems`, and in Step 10, where the dry pass is left out and the test fails.

## Spec changes for review

Task 5 puts these changes into the spec, as blocks you can read there. The first five need your decision. I recommend accepting each of them; each names the alternative.

1. **The split** (Section 6.4). A difference `Sampled` kernel with extra families, no factors in its form and the support `"all"` splits into $g + \sum_i c_i F_i$ when the plan binds it, with the members $F_i$ as factors at $r = y$, so the usual sites correct them with weights that the outputs of a Uniform grid share, as the Later paragraph of M5c proposed. The fit (Terms) takes `FIT` = 16 samples a side, `SPLIT` = 4 pairs of Legendre polynomials for each member and `AGREE` = $10^{-2}$; `value` is the samples, with $g(0)$ at $x = 0$. For $\kappa = e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ with the data $e^{-r} \cos r$ on $[0, 3]$ at $k = 6$, the largest error on $n = 61$ is $1.2 \times 10^{-8}$ at $\theta = 0$ and $\tfrac12$, where the absorbers of M5c gave $8.8 \times 10^{-6}$ and $1.6 \times 10^{-6}$ and the samples alone $3.0 \times 10^{-5}$ and $1.6 \times 10^{-5}$; on $n = 121$ it is $1.0 \times 10^{-10}$. On $n = 31$ the reach is 4 steps at $\theta = 0$ and 3 at $\theta = \tfrac12$, below $k + 2$, so the plan raises, where M5c planned it with an error of $3.8 \times 10^{-3}$. Kernels with factors in their form, homogeneous kernels and supports on one side keep the absorbers of M5c. The alternative keeps the absorbers for every `Sampled` kernel, with errors 100 to 1000 times larger and mixed weights for each output.
2. **Members past the reach** (Sections 6.4 and 9.1). Range ends leave the members of a split at $y$ in $u$ past the reach of the split, which each plan takes in its own steps, at least $k + 2$: $u$ takes the kernel from the samples there. Data points and kinks keep the members at every distance, as in M5d. For plan 3 of chain example 1 on the full line $[-4, 4]$ at $k = 6$ the largest error is $3.0 \times 10^{-6}$ and $1.7 \times 10^{-8}$ at $h = 1/16$ and $1/32$, against $6.0 \times 10^{-3}$, $5.4 \times 10^{-4}$ and $4.4 \times 10^{-5}$ at $h = 1/16$, $1/32$ and $1/64$ without the family. The alternative holds the members at every distance, where the range ends read the $c_i$ far outside their fit (Review Focus, item 1).
3. **Absorbers past the reach** (Section 9.4). Where all absorbers of an output lie at least the reach of the split from $y$, they hold only the usual sites within that reach of an absorber, and the members that the other usual sites hold go into $u$. They hold all usual sites where a site that they keep holds the members at $y$, and where one of their stencils comes within $k + 2$ steps of $y$ (the hull). On the half line $[0, 4]$ with $\log r$ at $r = 0$, plan 3 of chain example 1 misses by $2.23 \times 10^{-3}$, $1.67 \times 10^{-4}$, $2.75 \times 10^{-5}$ and $3.88 \times 10^{-6}$ at $h = 1/8$, $1/16$, $1/32$ and $1/64$. Without the hull the absorbers gave $9.6$, $6.7$ and $4.7$ at $h = 1/8$, $1/10$ and $1/12$, without an error or a warning. With the reach of the split as the hull in place of $k + 2$ steps they gave $2.1 \times 10^{-2}$, $3.0 \times 10^{-4}$, $1.6 \times 10^{-6}$ and $2.7 \times 10^{-7}$, and chain example 1 held all usual sites at 14 outputs and missed by $5.7 \times 10^{-9}$ in place of $4.6 \times 10^{-9}$. The alternative takes the reach of the split as the hull, 15 times closer on the finest grids and 10 times farther on the coarsest.
4. **The data form of a chain step** (Section 8, Chains). A plan that transforms the samples $g/R$ that the previous plan returns takes the extra families of the previous result form, without its factors, as its data form. Plan 3 of chain example 1 convolves $P' = y\,g$, which plan 2 returns with the result form $1/y$ and the family $\log y$, so its data form declares $\log \lvert r \rvert$ alone. The alternative passes the factor too, which declares a data form that the samples do not have.
5. **Chain example 1 and criterion 6** (Sections 3, 14 and 15). `examples/example201_plane_convolution.py` runs the four plans at the default order 6 on a Uniform grid from 0 to 32 with steps of $1/32$, with plan 1 on a grid to 65, since plan 3 takes $P$ at the offsets of the full line. It misses $\pi \rho^2 K_2(\rho)/4$ by $4.6 \times 10^{-9}$, and each plan on exact data reaches at most $1.7 \times 10^{-8}$. The tests check criterion 6: the chain stays within the largest error of its plans on exact data, and on a grid from 0 to 16 with steps of $1/32$ the median order that `estimate_error` shows for plan 3 lies between 6 and 8 with both families, and between 1 and 3.5 without the family of the kernel or of the data (measured: 6.58, 1.96 and 3.00). The alternative runs the example at order 8, with $2.1 \times 10^{-10}$ in 107 s at first use against about 90 s, or pins the medians, which the coarse plans of `estimate_error` do not hold to two digits without the family of the kernel.
6. **The follow-ups of M5d** (Sections 8, 9.1 and 13). The four minor items: the dry pass that finds the data points that range ends keep in one term before the stencils (on 10001 nodes with a data point the layout takes 11.8 s, where it took 15.7 s, with the same rule to the bit in five cases); the message of the terms against `value`, which names the points that range ends leave past real reach, since $\lvert r - y \rvert^{3/4}$ is not among them; the hint to a finer grid for homogeneous kernels with log factors; and the cause in the message of a limit row that reads a coefficient that is not finite, which names a `Sampled` kernel only for a `Sampled` kernel.
7. **Descriptive changes** carry the items above into the spec: Section 6.4, Extra families and Later; Section 8, Chains and the limit rows; Section 9.1, Real reach and Sites that agree; Section 9.4, Families of the kernel and Past the reach of a split; Section 10, step 6; Section 13, the messages and the errors of `Sampled` kernels; Section 14, Examples; Section 15, chain example 1; Section 17, the M5e sentence and the table row of M5; Section 18, a paragraph **Run in M5e.**

---

### Task 1: The follow-ups of M5d

**Files:**
- Modify: `src/openconv/trapezoid.py` (`Sites.output`, `Sites.term`, `Sites.correct`, `Sites.layout`, `Sites.check_value`, `Sites.smaller`; new `Sites.split` and `Sites.kept`)
- Modify: `src/openconv/limits.py` (`masses`)
- Modify: `tests/test_trapezoid.py` (one new test)
- Modify: `tests/test_limits.py` (one new test)
- Modify: `tests/test_plan.py` (one new case of `test_conv_rejects`, two cases with new messages)
- Add to git: `docs/superpowers/plans/2026-10-20-m5e-chain-example-1.md`

**Interfaces:**
- Consumes, from M1 to M5d:
  - in `openconv.trapezoid`: `Sites(kernel, grid, order, theta, *, data, eps)`, whose `output(i)` lays out the sites of output `i` term by term with `term(i, index, points, kinks, left)`, which calls `correct(...)`, which calls `layout(...)`; `layout` sorts the places of a term in the order of their sites, takes `out_of_reach(ordered, guards)`, the earlier places that each leaves in $u$, and notes in `self.keeps[index]` the data points that data points and range ends keep, by position; `output` starts over while one term keeps a data point that another leaves (`self.pinned`); `check_sets(i, place, problem)` checks the problem of each site, and `merge(i, sites)` joins the sites of an output; `real_reach`, in steps; `check_value(i, j)` and `smaller(...)`, which word the errors of Section 13;
  - in `openconv.limits`: `masses(sites, i, side) -> dict[Fraction, float]`, which raises `ValueError` where a limit row reads a coefficient of the kernel that is not finite (M5d);
  - in `openconv.kernels.sampled`: `Lattice`, the coefficient of a bound `Sampled` kernel.
- Produces: `Sites.split() -> set[tuple[Fraction, Fraction]]`, the pins of one pass; `Sites.kept(index, inner, guards) -> tuple[list[Place], list[set[Place]]]`, the ordered places and the places each leaves, which notes `self.keeps[index]`; the keyword `dry` of `Sites.term` and `Sites.correct`, which only notes the keeps. No public name changes.

**Decisions.**
- The layout of outputs with a data point (M5d minor item 1, Spec changes for review, item 6). Kernel 4 keeps a data point at every distance in its kink term, so the range ends keep it in its $\cosh$ term too, and `output` found that only after the sites of both terms had taken their problems: each output was laid out twice. The minor item proposed to carry the pins from output to output. A pass over the places of each term, which only sorts them and notes the keeps, finds them for each output before any stencil, with no state carried between outputs. It runs where the kernel has two or more terms and the data have factors. With `exponential(2)` and one data point on 10001 nodes the layout takes 11.8 s, where it took 15.7 s, and in the five cases measured the rule is the same to the bit.
- The message of the terms against `value` (M5d minor item 2). It said that range ends take the terms one by one within real reach, also where a range end holds the point at every distance, as for $\lvert r - y \rvert^{3/4}$. It now says that range ends leave the terms to `value` only past real reach, from kernel and data points on the axis with exponents from $-1$ to $\tfrac12$ and at most two log powers.
- The hint for homogeneous kernels with log factors (M5d minor item 3). The minor item said that for `thin_disc` on `Log(r0=1e-6, h=1/4, n=112)` the hint suggests units the grid already has. That grid ends near $10^6$, so units in which it ends near $r = 1$ still help, and the hint keeps them. It adds the second way: a finer grid puts the range ends past real reach, where the rule takes `value`.
- The cause in the message of a limit row (M5d minor item 4). The message named a `Sampled` kernel for every kernel with a coefficient that is not finite at $r = y$. It now does so only where the coefficient is a `Lattice`, and says for other kernels that the coefficients must be finite where the rule takes them.
- The tests. `test_trapezoid.py` counts the problems that the sites check against the sites that `merge` joins for kernel 4 with a data point: the layout runs once per output. `test_limits.py` checks the message for a kernel that is nan at $r = y$ and not a `Sampled` kernel. `test_plan.py` adds the case $\lvert r - y \rvert^{3/4}$, whose `value` adds 1 past 0.9 from $y$, at 180 steps and more, and checks the new messages.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-20-m5e-chain-example-1.md` only; then the last commit `d2785fb fix(trapezoid): data points keep every point at every distance; only range ends leave far points` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m5e-chain-example-1`
Expected: `Switched to a new branch 'm5e-chain-example-1'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-20-m5e-chain-example-1.md
git commit -q -m "docs: add the M5e plan (chain example 1)"
git log --oneline -1
```
Expected: the commit hooks pass or skip, and the new commit `docs: add the M5e plan (chain example 1)`.

- [ ] **Step 3: Write the failing tests**

In `tests/test_trapezoid.py`, replace:
```python
import tracemalloc
```
with:
```python
import tracemalloc
from collections import Counter
```

In `tests/test_trapezoid.py`, replace:
```python
    assert sites_at(sites, 20) == {(0, None), (20, 1), (30, None), (60, None)}


UNIFORM = grids.Uniform(h=0.05, n=40, start=-1.0)
```
with:
```python
    assert sites_at(sites, 20) == {(0, None), (20, 1), (30, None), (60, None)}


def test_range_ends_find_the_data_points_they_keep_before_the_sites_take_their_problems(monkeypatch):
    """Kernel 4 keeps the data point at 30 steps in both terms at the grid ends. The planner finds that before any
    stencil, so each site of an output takes its problem once (spec 9.1)."""
    built, found = [], []
    check, merge = Sites.check_sets, Sites.merge
    monkeypatch.setattr(Sites, "check_sets", lambda self, i, *args: built.append(i) or check(self, i, *args))
    monkeypatch.setattr(Sites, "merge", lambda self, i, sites: found.extend([i] * len(sites)) or merge(self, i, sites))
    Sites(builtin.exponential(2.0), SIXTY, order=K, eps=1e-6, data=Form(power(0.5, at=0.5)))
    assert Counter(built) == Counter(found)


UNIFORM = grids.Uniform(h=0.05, n=40, start=-1.0)
```

In `tests/test_limits.py`, replace:
```python
        Sites(kernel, grid, **kwargs)
```
with:
```python
        Sites(kernel, grid, **kwargs)


def test_a_limit_row_that_reads_a_coefficient_that_is_not_finite_names_no_sampled_kernel():
    """The coefficient is nan at r = y, which T never reads off the outputs: the limit row at y = 0.7 reads it there."""
    kernel = oc.Kernel(oc.Term(lambda y, r: np.where(abs(r - y) < 1e-9, np.nan, 1.0), oc.power(-0.75, at=lambda y: y)))
    data, result = oc.Form(oc.power(-0.75, at=0.7)), oc.Form(oc.power(-0.5, at=0.7))
    with pytest.raises(ValueError, match=r"at r = 0\.7, which is nan: the coefficients must be finite where") as error:
        oc.Conv(kernel, oc.grids.Uniform(h=0.2, n=8), order=4, output_shift=0.5, data=data, result=result)
    assert "Sampled" not in str(error.value)
```

In `tests/test_plan.py`, replace:
```python
    return 2 * np.abs(r - y) ** -0.5


@pytest.mark.parametrize(
```
with:
```python
    return 2 * np.abs(r - y) ** -0.5


def one_more_far_away(y, r):
    """|r - y|^(3/4), plus 1 past 0.9 from y: a range end holds the point at every distance, past real reach too."""
    return np.abs(r - y) ** 0.75 + (np.abs(r - y) > 0.9)


@pytest.mark.parametrize(
```

In `tests/test_plan.py`, replace:
```python
                r" to value where the rule takes them one by one: near their points, at data points, at range ends"
                r" within 163\.4 steps of them, and at every distance from points outside the range \(rule 3 and"
                r" spec 9\.1\)$"
            ),
```
with:
```python
                r" to value where the rule takes them one by one: near their points, at data points, and at range"
                r" ends, which leave them to value only past 163\.4 steps from kernel and data points on the axis with"
                r" exponents from -1 to 1/2 and at most two log powers \(rule 3 and spec 9\.1\)$"
            ),
        ),
        (
            (
                oc.Kernel(oc.Term(1.0, oc.power(0.75, at=lambda y: y)), value=one_more_far_away),
                oc.grids.Uniform(h=1 / 200, n=201),
            ),
            {},
            ValueError,
            r"at y = \S+, r = \S+: .* range ends, which leave them to value only past 163\.4 steps from kernel and data",
```

In `tests/test_plan.py`, replace:
```python
            r"the terms reach \S+ times value .* the kernel is homogeneous, so units in which the grid ends near r = 1",
```
with:
```python
            (
                r"the terms reach \S+ times value .* the kernel is homogeneous, so units in which the grid ends near"
                r" r = 1 make its log terms smaller, or a finer grid puts the range ends past real reach, 163\.4 steps,"
                r" where the rule takes value$"
            ),
```

In `tests/test_plan.py`, replace:
```python
        "value",
```
with:
```python
        "value",
        "value-past-real-reach",
```

- [ ] **Step 4: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py::test_range_ends_find_the_data_points_they_keep_before_the_sites_take_their_problems tests/test_limits.py::test_a_limit_row_that_reads_a_coefficient_that_is_not_finite_names_no_sampled_kernel "tests/test_plan.py::test_conv_rejects[value]" "tests/test_plan.py::test_conv_rejects[value-past-real-reach]" "tests/test_plan.py::test_conv_rejects[value-growth-units]"`
Expected: `5 failed in 49.76s`. The test of the layout fails with `AssertionError`: the sites of each output take their problems twice. The test of the limit row and the three cases of `test_conv_rejects` fail with `AssertionError: Regex pattern did not match.`: the messages are still those of M5d.

- [ ] **Step 5: Find the data points that range ends keep before the stencils, and reword the two messages of the planner**

In `src/openconv/trapezoid.py`, replace:
```python
        count, split = len(self.nodes), True
```
with:
```python
        count, self.keeps, self.spoiled = len(self.nodes), {}, {}
        for index in range(len(self.declared) if len(self.declared) > 1 and self.data.factors else 0):
            self.term(i, index, (at, distant), kinks, left, dry=True)  # the data points a range end keeps in one term
        self.pinned, split = self.split(), True
```

In `src/openconv/trapezoid.py`, replace:
```python
            kept = {pair for keeps in self.keeps.values() for pair, k in keeps.items() if k}
            dropped = {pair for keeps in self.keeps.values() for pair, k in keeps.items() if not k}
            split = kept & dropped | {pair for pairs in self.spoiled.values() for pair in pairs}
            self.pinned |= split
        self.keep(self.merge(i, self.found))
        return left
```
with:
```python
            split = self.split()
            self.pinned |= split
        self.keep(self.merge(i, self.found))
        return left

    def split(self) -> set[tuple[Fraction, Fraction]]:
        """The range ends and data points, by position, that one term keeps and another leaves, and the sites and the
        left points within their stencils."""
        kept = {pair for keeps in self.keeps.values() for pair, k in keeps.items() if k}
        dropped = {pair for keeps in self.keeps.values() for pair, k in keeps.items() if not k}
        return kept & dropped | {pair for pairs in self.spoiled.values() for pair in pairs}
```

In `src/openconv/trapezoid.py`, replace:
```python
    def term(
```
with:
```python
    def term(  # noqa: PLR0913
```

In `src/openconv/trapezoid.py`, replace:
```python
        left: set[int],
```
with:
```python
        left: set[int],
        *,
        dry: bool = False,
```

In `src/openconv/trapezoid.py`, replace:
```python
                families=families,
```
with:
```python
                families=families,
                dry=dry,
```

In `src/openconv/trapezoid.py`, replace:
```python
        families: dict[Fraction, tuple[Factor, ...]],
    ) -> None:
```
with:
```python
        families: dict[Fraction, tuple[Factor, ...]],
        dry: bool = False,  # only find the points that each site keeps
    ) -> None:
```

In `src/openconv/trapezoid.py`, replace:
```python
        guards = {x for x in span if any(not (self.affine and bends(q)) and (q.x < lo) == (x == lo) for q in outer)}
```
with:
```python
        guards = {x for x in span if any(not (self.affine and bends(q)) and (q.x < lo) == (x == lo) for q in outer)}
        if dry:
            self.kept(index, inner, guards)
            return
```

In `src/openconv/trapezoid.py`, replace:
```python
        ends = self.ends  # of two guards, the one inside the grid comes first: no point crosses it on-grid
        ordered = sorted(inner, key=lambda p: (p.x not in guards, p.x in guards and p.x in ends, p.rank, p.x))
        gone = self.out_of_reach(ordered, guards)
        self.keeps[index] = {  # the data points that the data points and range ends keep, by position
            (s.x, q.x): q not in gone[n]
            for n, s in enumerate(ordered)
            if s.rank in (DATA, END)
            for q in ordered[:n]
            if q.rank == DATA
        }
```
with:
```python
        ordered, gone = self.kept(index, inner, guards)
```

In `src/openconv/trapezoid.py`, replace:
```python
        return out

    def out_of_reach(self, ordered: list[Place], guards: set[Fraction]) -> list[set[Place]]:
```
with:
```python
        return out

    def kept(self, index: int, inner: list[Place], guards: set[Fraction]) -> tuple[list[Place], list[set[Place]]]:
        """The places of one term in the order of their sites, and the earlier ones that each leaves in u. It notes the
        data points that the data points and range ends keep, by position."""
        ends = self.ends  # of two guards, the one inside the grid comes first: no point crosses it on-grid
        ordered = sorted(inner, key=lambda p: (p.x not in guards, p.x in guards and p.x in ends, p.rank, p.x))
        gone = self.out_of_reach(ordered, guards)
        self.keeps[index] = {
            (s.x, q.x): q not in gone[n]
            for n, s in enumerate(ordered)
            if s.rank in (DATA, END)
            for q in ordered[:n]
            if q.rank == DATA
        }
        return ordered, gone

    def out_of_reach(self, ordered: list[Place], guards: set[Fraction]) -> list[set[Place]]:
```

In `src/openconv/trapezoid.py`, replace:
```python
                f" points, at range ends within {self.real_reach:.4g} steps of them, and at every distance from points"
                " outside the range (rule 3 and spec 9.1)",
```
with:
```python
                f" points, and at range ends, which leave them to value only past {self.real_reach:.4g} steps from"
                " kernel and data points on the axis with exponents from -1 to 1/2 and at most two log powers (rule 3"
                " and spec 9.1)",
```

In `src/openconv/trapezoid.py`, replace:
```python
            return "the kernel is homogeneous, so units in which the grid ends near r = 1 make its log terms smaller"
```
with:
```python
            return (
                "the kernel is homogeneous, so units in which the grid ends near r = 1 make its log terms smaller, or a"
                f" finer grid puts the range ends past real reach, {self.real_reach:.4g} steps, where the rule takes value"
            )
```

- [ ] **Step 6: Name the cause in the message of a limit row**

In `src/openconv/limits.py`, replace:
```python
from openconv.forms import Form
```
with:
```python
from openconv.forms import Form
from openconv.kernels.sampled import Lattice
```

In `src/openconv/limits.py`, replace:
```python
                raise ValueError(
                    f"the limit row at y = {limit.c:.6g} takes the kernel's coefficient at r = {r:.6g}, which is"
                    f" {coefficient}: a Sampled kernel is nan between samples that its polynomials of degree 16 do not"
                    " hold, and with fewer than 17 samples it holds none (spec 6.4); an output_shift such as"
                    f" output_shift={sites.other} moves the outputs off the points of R",
```
with:
```python
                why = (
                    "a Sampled kernel is nan between samples that its polynomials of degree 16 do not hold, and with"
                    " fewer than 17 samples it holds none (spec 6.4)"
                    if isinstance(term.coefficient, Lattice)
                    else "the coefficients must be finite where the rule takes them (spec 13)"
                )
                raise ValueError(
                    f"the limit row at y = {limit.c:.6g} takes the kernel's coefficient at r = {r:.6g}, which is"
                    f" {coefficient}: {why}; an output_shift such as output_shift={sites.other} moves the outputs off"
                    " the points of R",
```

- [ ] **Step 7: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py::test_range_ends_find_the_data_points_they_keep_before_the_sites_take_their_problems tests/test_limits.py::test_a_limit_row_that_reads_a_coefficient_that_is_not_finite_names_no_sampled_kernel "tests/test_plan.py::test_conv_rejects[value]" "tests/test_plan.py::test_conv_rejects[value-past-real-reach]" "tests/test_plan.py::test_conv_rejects[value-growth-units]"`
Expected: `5 passed in 49.73s`.

- [ ] **Step 8: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1652 passed, 378 deselected in 1098.63s (0:18:18)`, after about 18 minutes.

- [ ] **Step 9: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/limits.py src/openconv/trapezoid.py tests/test_limits.py tests/test_plan.py tests/test_trapezoid.py
git commit -q -m "fix(trapezoid): find the data points that range ends keep before the stencils; name the causes in three messages"
git log --oneline -1
git status --short
```
Expected: `107 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `fix(trapezoid): find the data points that range ends keep before the stencils; name the causes in three messages`; `git status --short` prints nothing.

- [ ] **Step 10: Leave out the pass before the stencils, to see the test catch it**

In `src/openconv/trapezoid.py`, replace:
```python
        for index in range(len(self.declared) if len(self.declared) > 1 and self.data.factors else 0):
```
with:
```python
        for index in range(0):
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py -k find_the_data_points
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 153 deselected in 0.17s`, where the test fails with `AssertionError`: the sites check more problems than `merge` joins, since the sites of each output take their problems twice. After the restore, `git status --short` prints nothing.

- [ ] **Step 11: Name a `Sampled` kernel for other kernels, to see the test catch it**

In `src/openconv/limits.py`, replace:
```python
                    if isinstance(term.coefficient, Lattice)
```
with:
```python
                    if not isinstance(term.coefficient, Lattice)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_limits.py -k names_no_sampled_kernel
git restore src/openconv/limits.py
git status --short
```
Expected: `src/openconv/limits.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 21 deselected in 40.95s`, where the test fails with `AssertionError: Regex pattern did not match.`: the message names a `Sampled` kernel. After the restore, `git status --short` prints nothing.

---

### Task 2: The split of `Sampled` kernels with extra families

**Files:**
- Modify: `src/openconv/kernels/sampled.py` (the constants `FIT`, `SPLIT` and `AGREE`; `Sampled.bind`; `Bound`; `_bound`; new `_split`, `_members`, `_nearest`, `_fit`, `_reach`, `_name` and `_Legendre`)
- Modify: `src/openconv/plan.py` (`Conv.__init__`, which passes the order to `bind`)
- Modify: `tests/test_sampled.py` (the test of an extra family, three new tests, one test moved to `test_families.py`)
- Modify: `tests/test_families.py` (the moved test, on a data family)
- Modify: `tests/test_fmm.py` (two calls of `bind`)

**Interfaces:**
- Consumes, from M5c:
  - in `openconv.kernels.sampled`: `Sampled`, whose `bind(grid, theta, first=0, *, eps, folded=False) -> Bound` reads the samples at the offsets of the plan; `_unread(samples, at, tol, extra)`, which puts 0 at the kernel's point where a family is infinite or takes a log; `_lattice(samples, start, h, *, tol, sign, power, eps) -> Lattice`; `_bound(kernel, lattice) -> Bound`, the lattice times the form's factors, with `families`, the form's extra families, which the absorbers of Section 9.4 correct at $r = y$;
  - in `openconv.kernels.terms`: `Kernel(*terms, value=None, support, difference, homogeneous)`, `Term(coefficient, *factors)`, `Power(alpha, at, odd, logs)` with `of(x)`, and `Kernel.by_terms(y, r)` next to `Kernel(y, r)`, which takes `value`;
  - in `openconv.plan`: `Conv.__init__`, which binds a `Sampled` kernel on the grid of its line.
- Produces:
  - `Sampled.bind(grid, theta, first=0, *, order, eps, folded=False) -> Bound`, with the required keyword `order`, the order of the plan;
  - `Bound.reach: float | None`, the distance from $x = 0$ within which the coefficients of a split hold, and `None` without a split; Task 3 takes it in the steps of each plan;
  - a split `Bound`: the terms `Term(g)` and `Term(_Legendre(c_i, width), F_i)` for each member $F_i$, `value` and `lattice` the samples with $g(0)$ at $x = 0$, and `families == ()`;
  - `FIT = 16`, `SPLIT = 4` and `AGREE = 1e-2` in `openconv.kernels.sampled`.

**Decisions.**
- The scope (Spec changes for review, item 1). The split takes a difference kernel whose form has extra families, no factors and the support `"all"`, as plan 3 of chain example 1 needs. Kernels with factors in their form, homogeneous kernels and supports on one side keep the absorbers of M5c, with their accuracy.
- The members. A family $\lvert x \rvert^\gamma \log^m \lvert x \rvert$ gives the members with $j = 0, \dots, m$ log powers, without $j = 0$ where $\gamma \ge 0$ is an even integer: that member is a polynomial, which $g$ holds. The fit of $f$ members takes at least $2 + 5f$ samples a side and at most `FIT`, so more than two members raise `ValueError`, with the hint to a form with fewer families or logs.
- The fit. The $M = \min(16, n_s)$ samples nearest $x = 0$ on each side, without $x = 0$, where a member is infinite or $0 \cdot \log 0$, give a least squares fit in the Legendre polynomials of $t = x / (M h)$: $2 \cdot \text{SPLIT} = 8$ for each $c_i$, and for $g$ all others but 2, with each column scaled to 1. $g(0)$ is the polynomial of $g$ at $t = 0$.
- The reach. A second fit with 10 polynomials for each $c_i$ shows where the first holds: from $x = 0$ outward on each side, the reach $X$ ends a step before the two fits first differ by more than `AGREE`, relative to the largest $\lvert c_i \rvert$ so far or, where that is larger, to the largest sample over the largest $\lvert F_i \rvert$. Order $k$ needs the coefficients up to $k + 2$ steps from $y$, so `bind` takes the order and raises where $X < k + 2$, with the member, $X$ and the order in the message. On $h = 0.1$ the reach of the kernel of M5c's test is 4 steps at $\theta = 0$ and 3 at $\theta = \tfrac12$, so the plan raises, where M5c planned it with an error of $3.8 \times 10^{-3}$.
- `value`. The bound kernel's `value` is the samples, with $g(0)$ at $x = 0$ in place of the sample there, which a caller can set to any number where a member is infinite or takes $0 \cdot \log 0$ (Review Focus, item 3). The lattice of $g$ takes $g(0)$ there too: the rule takes the plain node $r = y$ from the term of $g$, and the near field of the FMM adds `value` there and takes it off again.
- `Bound.reach` is the distance $X h$, not a count of steps: the coarse plans of `estimate_error` take the same bound kernel on every second and fourth node, and each plan takes the reach in its own steps (Task 3).
- The families of a split. `families` is empty: the members are factors of the terms, which the usual sites correct, so the absorbers of Section 9.4 take no family of the kernel. The M5c test `test_sampled_family_without_room_names_the_nodes_it_needs`, which took the absorbers of a family of the kernel, loses its subject. The absorbers of a data family between two nodes give the same message, so the test moves to `test_families.py`, with the data family $x^2 \log \lvert x \rvert$ at $r = 0.45$ on $h = 0.1$ and $n = 11$ at order 8, which needs 14 nodes where 11 are free. It passes before this task.
- The tests. `test_sampled_takes_an_extra_family_of_its_samples` now asks for an error 1000 times below that of the samples alone, where the absorbers of M5c gave 10 times. `test_a_family_splits_a_sampled_kernel_into_terms_that_add_up_to_its_samples` takes $P = 2 \lvert x \rvert K_1(\lvert x \rvert)$ of chain example 1 with 0 at $x = 0$: `by_terms` and `value` give the samples, and 2 at $x = 0$. `test_a_sampled_family_on_too_few_samples_raises` and `test_a_sampled_family_whose_coefficient_the_samples_hold_too_briefly_raises` pin the two checks of the fit. `test_fmm.py` passes `order=0` to `bind`: none of its kernels has an extra family, so the order changes nothing there.

- [ ] **Step 1: Write the failing tests**

In `tests/test_sampled.py`, replace:
```python
import pytest
```
with:
```python
import pytest
from scipy import special
```

In `tests/test_sampled.py`, replace:
```python
WIDE = oc.grids.Uniform(h=0.1, n=21)  # the absorbers of a kernel's family span 18 nodes: the kernel is smooth there
```
with:
```python
WIDE = oc.grids.Uniform(h=0.1, n=21)  # the fit of a kernel's family takes 16 samples a side: the kernel is smooth there
```

In `tests/test_sampled.py`, replace:
```python
    """kappa = e^(-x^2 / 8) (1 + x^2 log|x|): declaring the family x^2 log|x| at x = 0 corrects for it at r = y, 10
    times closer than the samples alone (spec 6.4), where the rest of the kernel and the data are smooth over the
    18 nodes of its absorbers."""
```
with:
```python
    """kappa = e^(-x^2 / 8) (1 + x^2 log|x|): declaring the family x^2 log|x| at x = 0 splits the kernel into
    g + c x^2 log|x|, with c fitted from the samples nearest x = 0, 1000 times closer than the samples alone (spec 6.4)."""
```

In `tests/test_sampled.py`, replace:
```python
    assert errors[0] < errors[1] / 10
```
with:
```python
    assert errors[0] < errors[1] / 1000


def test_a_family_splits_a_sampled_kernel_into_terms_that_add_up_to_its_samples():
    """kappa = 2 |x| K_1(|x|) = g + c x^2 log|x| (chain example 1): the terms add up to the samples, and the fit gives
    g(0) where the family has its point, whatever the sample there holds (spec 6.4)."""
    grid = oc.grids.Uniform(h=1 / 16, n=65)
    x = np.arange(-(grid.n - 1), grid.n) * grid.h
    exact = np.where(x == 0, 2.0, 2 * np.abs(x) * special.k1(np.where(x == 0, 1.0, np.abs(x))))
    values = exact[grid.n - 1 :].copy()
    values[0] = 0.0
    kernel = Sampled(values, parity="even", form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
    bound = kernel.bind(grid, 0.0, order=6, eps=1e-10)
    np.testing.assert_allclose(bound.by_terms(np.zeros_like(x), -x), exact, rtol=1e-12)
    np.testing.assert_allclose(bound(np.zeros_like(x), -x), exact, rtol=1e-12)


def test_a_sampled_family_on_too_few_samples_raises():
    """The fit of a family's coefficient needs 7 samples on each side of x = 0, but a grid of 6 nodes holds 5."""
    kernel = Sampled(np.ones(11), form=oc.Form(extra=[oc.power(0.5, at=0)]))
    with pytest.raises(ValueError, match=r"holds 5 samples on each side of x = 0, but the fit of 1 family member"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.1, n=6), order=2)


def test_a_sampled_family_whose_coefficient_the_samples_hold_too_briefly_raises():
    """kappa = e^(-2 x^2) (1 + x^2 log|x|) at h = 0.1: the fits of the coefficient agree only 4 steps from x = 0, but
    order 6 corrects up to 8 steps from it (spec 6.4)."""
    grid = oc.grids.Uniform(h=0.1, n=31)
    x = lattice(grid, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.exp(-2 * x**2) * (1 + np.where(x == 0, 0.0, x**2 * np.log(np.abs(x))))
    kernel = Sampled(values, form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
    with pytest.raises(ValueError, match=r"only 4 steps from x = 0, .* but order 6 needs 8: a finer grid"):
        oc.Conv(kernel, grid, order=6)
```

In `tests/test_sampled.py`, replace:
```python
        oc.Conv(kernel, oc.grids.Uniform(h=0.2, n=8), order=4, output_shift=0.5, data=data, result=result)


def test_sampled_family_without_room_names_the_nodes_it_needs():
    """The absorbers at r = y take the nearest free nodes on both sides: at order 8 the first output finds 11 of 14."""
    kernel = Sampled(np.ones(21), form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
    with pytest.raises(ValueError, match=r"extra families, whose weights need 14 nodes, but the grid has 11 free"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.1, n=11), order=8, output_shift=0.5)
```
with:
```python
        oc.Conv(kernel, oc.grids.Uniform(h=0.2, n=8), order=4, output_shift=0.5, data=data, result=result)
```

In `tests/test_families.py`, replace:
```python
        oc.Conv(RUNNING, oc.grids.Uniform(h=0.05, n=12), order=6, data=oc.Form(extra=[power(0.5, at=0.0)]))


@pytest.mark.parametrize(
```
with:
```python
        oc.Conv(RUNNING, oc.grids.Uniform(h=0.05, n=12), order=6, data=oc.Form(extra=[power(0.5, at=0.0)]))


def test_an_absorber_between_two_nodes_without_room_names_the_nodes_it_needs():
    """The absorber of a family between two nodes takes the nearest free nodes on both sides: at order 8 it needs 14,
    but the grid has 11."""
    data = oc.Form(extra=[power(2, at=0.45, logs=1)])
    with pytest.raises(ValueError, match=r"whose weights need 14 nodes, but the grid has 11 free ones"):
        oc.Conv(GAUSSIAN, oc.grids.Uniform(h=0.1, n=11), order=8, data=data)


@pytest.mark.parametrize(
```

In `tests/test_fmm.py`, replace:
```python
        points = rule(kernel.bind(grid, theta, eps=eps), grid, theta)
```
with:
```python
        points = rule(kernel.bind(grid, theta, order=0, eps=eps), grid, theta)
```

In `tests/test_fmm.py`, replace:
```python
    points = rule(kernel.bind(grid, 0.0, eps=MACHINE), grid, 0.0)
```
with:
```python
    points = rule(kernel.bind(grid, 0.0, order=0, eps=MACHINE), grid, 0.0)
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/test_sampled.py::test_sampled_takes_an_extra_family_of_its_samples tests/test_sampled.py::test_a_family_splits_a_sampled_kernel_into_terms_that_add_up_to_its_samples tests/test_sampled.py::test_a_sampled_family_on_too_few_samples_raises tests/test_sampled.py::test_a_sampled_family_whose_coefficient_the_samples_hold_too_briefly_raises tests/test_families.py::test_an_absorber_between_two_nodes_without_room_names_the_nodes_it_needs tests/test_fmm.py::test_every_output_meets_criterion_4_on_sampled_kernels tests/test_fmm.py::test_the_near_field_of_every_pair_of_leaves_sets_up_in_seconds`
Expected: `11 failed, 1 passed in 13.41s`. Eight tests fail with `TypeError: Sampled.bind() got an unexpected keyword argument 'order'`: the test of the split, the six cases of criterion 4 on `Sampled` kernels and the test of the near field. The test of an extra family fails at `assert errors[0] < errors[1] / 1000`, and the two tests of the checks fail with `Failed: DID NOT RAISE ValueError`. The moved test of `test_families.py` passes. (`-m ""` selects the slow test of `test_fmm.py` too.)

- [ ] **Step 3: Split the kernel when the plan binds it**

In `src/openconv/kernels/sampled.py`, replace:
```python
import numpy as np
```
with:
```python
import numpy as np
from numpy.polynomial import legendre
```

In `src/openconv/kernels/sampled.py`, replace:
```python
MAX_FAMILIES = 8  # extra families of the form, as for data forms: each adds rows to the absorbers at r = y
```
with:
```python
MAX_FAMILIES = 8  # extra families of the form, as for data forms: each adds rows to the absorbers at r = y
FIT = 16  # samples on each side of x = 0 that fit the coefficients of the families of a difference kernel
SPLIT = 4  # pairs of Legendre polynomials per coefficient; the fit with one pair more shows where it holds (spec 6.4)
AGREE = 1e-2  # the two fits of a coefficient agree to this, relative to it, within the reach of the split
```

In `src/openconv/kernels/sampled.py`, replace:
```python
    def bind(self, grid: Grid, theta: float, first: int = 0, *, eps: float, folded: bool = False) -> Bound:
```
with:
```python
    def bind(  # noqa: PLR0913
        self,
        grid: Grid,
        theta: float,
        first: int = 0,
        *,
        order: int,
        eps: float,
        folded: bool = False,
    ) -> Bound:
```

In `src/openconv/kernels/sampled.py`, replace:
```python
            start, sign = (lo + theta) * h, -1.0 if sum(p.odd for p in self.form.factors) % 2 else 1.0
```
with:
```python
            start, sign = (lo + theta) * h, -1.0 if sum(p.odd for p in self.form.factors) % 2 else 1.0
            if self.form.extra and not self.form.factors and self.support == "all":
                return _split(self, samples, start, h, tol=tol, order=order, eps=eps)
```

In `src/openconv/kernels/sampled.py`, replace:
```python
    """A Sampled kernel on the lattice of a plan: terms whose coefficient is the lattice (spec 6.4)."""

    lattice: Lattice
    families: tuple[Power, ...]  # the form's extra families at r = y, which the planner corrects as the data's
```
with:
```python
    """A Sampled kernel on the lattice of a plan: terms whose coefficient is the lattice, or the split of a difference
    kernel with extra families into g + sum c_i F_i, whose value is the lattice (spec 6.4)."""

    lattice: Lattice
    families: tuple[Power, ...]  # the form's extra families at r = y, which the planner corrects as the data's
    reach: float | None  # in x, where the split's coefficients hold; None without a split
```

In `src/openconv/kernels/sampled.py`, replace:
```python
    return bound
```
with:
```python
    object.__setattr__(bound, "reach", None)
    return bound


def _split(  # noqa: PLR0913
    kernel: Sampled,
    samples: np.ndarray,
    start: float,
    h: float,
    *,
    tol: float,
    order: int,
    eps: float,
) -> Bound:
    """The kernel as g + sum c_i F_i, its family members F_i as factors at r = y and g, c_i fitted from the samples
    nearest x = 0 (spec 6.4). Its value is the samples, with g(0) where the families take x = 0."""
    steps = start / h + np.arange(len(samples))
    members = _members(kernel.form.extra)
    m, near = _nearest(steps, tol, members)
    x, width = steps[near] * h, m * h
    fits = [_fit(x, samples[near], members, polynomials, width) for polynomials in (SPLIT, SPLIT + 1)]
    reach, member = _reach(fits, np.abs(samples[near]).max(), [np.abs(f.of(x)).max() for f in members], m)
    if reach < order + 2:
        raise ValueError(
            f"the samples of the Sampled kernel hold the coefficient of its family member {_name(members[member])}"
            f" only {max(reach, 0)} steps from x = 0, where the fits with {2 * SPLIT} and {2 * SPLIT + 2} Legendre"
            f" polynomials agree, but order {order} needs {order + 2}: a finer grid, a lower order or a form without"
            " the family (spec 6.4)",
        )
    g0, coefficients = fits[0]
    at = steps * h
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        g = samples - sum(legendre.legval(at / width, c) * f.of(at) for c, f in zip(coefficients, members, strict=True))
    value = np.array(samples)
    g[np.abs(steps) <= tol] = value[np.abs(steps) <= tol] = g0
    lattice = _lattice(value, start, h, tol=tol, sign=1.0, power=None, eps=eps)
    smooth = _lattice(g, start, h, tol=tol, sign=1.0, power=None, eps=eps)
    terms = [Term(_Legendre(tuple(c), width), f) for c, f in zip(coefficients, members, strict=True)]
    bound = Bound(Term(smooth), *terms, value=lattice, support=kernel.support, difference=True)
    object.__setattr__(bound, "lattice", lattice)
    object.__setattr__(bound, "families", ())
    object.__setattr__(bound, "reach", reach * h)
    return bound


def _members(extra: tuple[Power, ...]) -> list[Power]:
    """The members |x|^alpha log^j|x|, j up to logs, of the families that are not polynomials: factors at r = y."""
    out = []
    for p in extra:
        polynomial = p.alpha >= 0 and float(p.alpha).is_integer() and int(p.alpha) % 2 == 0  # g holds x^alpha
        out += [Power(p.alpha, own, odd=False, logs=j) for j in range(1 if polynomial else 0, p.logs + 1)]
    return out


def _nearest(steps: np.ndarray, tol: float, members: list[Power]) -> tuple[int, np.ndarray]:
    """The m samples nearest x = 0 on each side, which the fits take: the polynomial of g needs 2 at least."""
    above, below = np.flatnonzero(steps > tol), np.flatnonzero(steps < -tol)[::-1]
    count, need, f = min(len(above), len(below)), 2 + (SPLIT + 1) * len(members), len(members)
    if need > FIT:
        raise ValueError(
            f"the fit of {f} family members of the Sampled kernel needs {need} samples on each side of x = 0, but it"
            f" takes at most {FIT}: a form with fewer families or logs (spec 6.4)",
        )
    if count < need:
        raise ValueError(
            f"the plan holds {count} samples on each side of x = 0, but the fit of {f} family"
            f" member{'s' if f > 1 else ''} of the Sampled kernel needs {need}: a grid of more nodes or a form without"
            " the family (spec 6.4)",
        )
    m = min(FIT, count)
    return m, np.concatenate([below[:m][::-1], above[:m]])


def _fit(
    x: np.ndarray,
    values: np.ndarray,
    members: list[Power],
    polynomials: int,
    width: float,
) -> tuple[float, list[np.ndarray]]:
    """g(0) and the Legendre series in x / width of each member's coefficient, from the least squares fit of the values
    by a polynomial plus the members times polynomials, with each column scaled to 1."""
    t = x / width
    smooth = len(x) - 2 - 2 * polynomials * len(members)
    columns = [f.of(x)[:, None] * legendre.legvander(t, 2 * polynomials - 1) for f in members]
    a = np.hstack([legendre.legvander(t, smooth - 1), *columns])
    norm = np.abs(a).max(0)
    coefficients = np.linalg.lstsq(a / norm, values, rcond=None)[0] / norm
    return float(legendre.legval(0.0, coefficients[:smooth])), np.split(coefficients[smooth:], len(members))


def _reach(fits: list[tuple[float, list[np.ndarray]]], top: float, sizes: list[float], m: int) -> tuple[int, int]:
    """The steps from x = 0 within which the two fits of each coefficient agree to AGREE, relative to the largest
    |c_i| so far or to the samples over the member (top / size); and the member that holds the least."""
    steps, out = np.arange(m + 1), (m, 0)
    for i, size in enumerate(sizes):
        for side in (1, -1):
            first, second = (legendre.legval(side * steps / m, fit[1][i]) for fit in fits)
            with np.errstate(divide="ignore", invalid="ignore"):  # samples of 0 give 0 / 0, which agrees
                d = np.abs(first - second) / np.maximum(np.maximum.accumulate(np.abs(first)), top / size)
            bad = np.flatnonzero(d > AGREE)
            if len(bad) and bad[0] - 1 < out[0]:
                out = (int(bad[0]) - 1, i)
    return out


def _name(f: Power) -> str:
    logs = "" if not f.logs else " log|x|" if f.logs == 1 else f" log^{f.logs}|x|"
    return (f"|x|^{f.alpha:g}" + logs) if f.alpha else logs.strip()


@dataclass(frozen=True)
class _Legendre:
    """A family member's coefficient: a Legendre series in x / width at x = y - r."""

    coefficients: tuple[float, ...]
    width: float

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        return legendre.legval((np.asarray(y, float) - np.asarray(r, float)) / self.width, self.coefficients)
```

- [ ] **Step 4: Pass the order of the plan to `bind`**

In `src/openconv/plan.py`, replace:
```python
            kernel = kernel.bind(line.grid, theta, line.first, eps=eps, folded=line.sign is not None)
```
with:
```python
            kernel = kernel.bind(line.grid, theta, line.first, order=order, eps=eps, folded=line.sign is not None)
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/test_sampled.py::test_sampled_takes_an_extra_family_of_its_samples tests/test_sampled.py::test_a_family_splits_a_sampled_kernel_into_terms_that_add_up_to_its_samples tests/test_sampled.py::test_a_sampled_family_on_too_few_samples_raises tests/test_sampled.py::test_a_sampled_family_whose_coefficient_the_samples_hold_too_briefly_raises tests/test_families.py::test_an_absorber_between_two_nodes_without_room_names_the_nodes_it_needs tests/test_fmm.py::test_every_output_meets_criterion_4_on_sampled_kernels tests/test_fmm.py::test_the_near_field_of_every_pair_of_leaves_sets_up_in_seconds`
Expected: `12 passed in 277.44s (0:04:37)`.

- [ ] **Step 6: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1655 passed, 378 deselected in 1156.87s (0:19:16)`, after about 19 minutes.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/kernels/sampled.py src/openconv/plan.py tests/test_families.py tests/test_fmm.py tests/test_sampled.py
git commit -q -m "feat(sampled): split a difference kernel with extra families into g + c x^2 log|x| terms fitted near x = 0"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that lists the six tests that the branch adds and the module-level helpers of `sampled.py`; then run the same command again. Then `107 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(sampled): split a difference kernel with extra families into g + c x^2 log|x| terms fitted near x = 0`; `git status --short` prints nothing.

- [ ] **Step 8: Leave out the split, to see the tests catch it**

In `src/openconv/kernels/sampled.py`, replace:
```python
            if self.form.extra and not self.form.factors and self.support == "all":
```
with:
```python
            if False:
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py -k "takes_an_extra_family or splits_a_sampled_kernel"
git restore src/openconv/kernels/sampled.py
git status --short
```
Expected: `src/openconv/kernels/sampled.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `2 failed, 53 deselected in 5.70s`. The test of an extra family fails at `assert errors[0] < errors[1] / 1000`: without the split the error is $7.0 \times 10^{-6}$, only 17 times below that of the samples alone. The test of the split fails with `AssertionError: Not equal to tolerance`: the terms hold the sample 0 at $x = 0$, index 64, where the kernel is 2. After the restore, `git status --short` prints nothing.

- [ ] **Step 9: Keep the sample at $x = 0$ in `value`, to see the test catch it**

In `src/openconv/kernels/sampled.py`, replace:
```python
    g[np.abs(steps) <= tol] = value[np.abs(steps) <= tol] = g0
```
with:
```python
    g[np.abs(steps) <= tol] = g0
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py -k splits_a_sampled_kernel
git restore src/openconv/kernels/sampled.py
git status --short
```
Expected: `src/openconv/kernels/sampled.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 54 deselected in 0.21s`. The test fails with `AssertionError: Not equal to tolerance`: `value` holds the sample 0 at $x = 0$, index 64, where the kernel is 2. After the restore, `git status --short` prints nothing.

- [ ] **Step 10: Leave out the check of the reach, to see the test catch it**

In `src/openconv/kernels/sampled.py`, replace:
```python
    if reach < order + 2:
```
with:
```python
    if reach < 0:
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py -k too_briefly
git restore src/openconv/kernels/sampled.py
git status --short
```
Expected: `src/openconv/kernels/sampled.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 54 deselected in 0.07s`, where the test fails with `AssertionError: Regex pattern did not match.`: the plan takes coefficients that the samples hold only 4 steps from $x = 0$, until the check of rule 3 raises at $y = 0$, where the terms reach $5.49 \times 10^4$ times `value`. After the restore, `git status --short` prints nothing.

- [ ] **Step 11: Leave out the check of the samples, to see the test catch it**

In `src/openconv/kernels/sampled.py`, replace:
```python
    if count < need:
```
with:
```python
    if count < 0:
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py -k too_few_samples
git restore src/openconv/kernels/sampled.py
git status --short
```
Expected: `src/openconv/kernels/sampled.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 54 deselected in 0.05s`. The test fails with `AssertionError: Regex pattern did not match.`: on 5 samples a side the fit of $g$ gets a negative degree, and NumPy raises `ValueError: deg must be non-negative`. After the restore, `git status --short` prints nothing.

---

### Task 3: Range ends and absorbers past the reach of a split

**Files:**
- Modify: `src/openconv/trapezoid.py` (`Sites.__init__`, `Sites.out_of_reach` and `Sites.absorbers`; new `Sites.left_by_end`, `Sites.dropped` and `Sites.absorber_sites`, which takes the old body of `Sites.absorbers`)
- Modify: `tests/test_sampled.py` (helpers for a kernel with a family and for chain example 1, three new tests, and two tests of Task 2 that take the helpers)

**Interfaces:**
- Consumes:
  - from Task 2, in `openconv.kernels.sampled`: `Bound`, with `reach: float | None`, the distance from $x = 0$ within which the coefficients of a split hold;
  - from M5d and Task 1, in `openconv.trapezoid`: `Sites.__init__`, with `real_reach` in steps; `Sites.out_of_reach(ordered, guards) -> list[set[Place]]`, the earlier places that each range end leaves in $u$, with `leavable(q)`, the points that range ends leave past real reach; `Place`, with `x` in steps, `factor`, `data`, `rank` (`KERNEL`, `DATA` or `END`), `pairs` and the property `kernel`; `Site`, with `base`, `offsets`, `held` and `problem.whole`; `Sites.at(i)`, the output `i` in steps; `stations(families, span)`, the stations of the absorbers; `Sites.absorbers(i, index, span, points, families, *, far, distant) -> list[Site]`, which `Sites.correct` calls after the usual sites of a term.
- Produces: `Sites.split_reach: int | None`, the reach of a split in the steps of the plan, at least $k + 2$, and `None` without a split; `Sites.left_by_end(end, q) -> bool`; `Sites.dropped(i, span, points, families, distant)`, the points and distant places of the absorbers past the reach of a split, or `None`; `Sites.absorber_sites(...)`, the absorbers of M5c under a new name, with the signature of `Sites.absorbers`. No public name changes.

**Decisions.**
- Range ends past the reach (Spec changes for review, item 2). A range end leaves the member of a split at $y$ in $u$ where it lies at least `split_reach` steps away, and where the place holds no data factor, no complex points and no lift: there $u$ takes the kernel from `value`, the samples. `left_by_end` adds this to the rule of M5d. The only kernel places of a split lie at $y$, so it checks the rank and not the position. Data places and kinks keep the members at every distance, as they keep every point in M5d.
- `split_reach` is `Bound.reach` in the steps of each plan, at least $k + 2$, so the coarse plans of `estimate_error` on every second and fourth node take it in their own steps.
- No cut of the $c_i$. The $c_i$ stay Legendre series at every distance. A cut to 0 past twice the reach, tried in development, gave $2.2 \times 10^{-7}$ for plan 3 of chain example 1 on $[-4, 4]$ at $h = 1/32$, against $1.7 \times 10^{-8}$ without it. Data places and kinks far from $y$ read the $c_i$ far outside the fit; where that makes the terms grow past `value`, the growth check of M5d raises.
- Absorbers past the reach (item 3). The absorbers of a term hold every point that its usual sites hold (Section 9.4), so absorbers far from $y$ held the members at $y$ too, and read the $c_i$ far outside the fit. Where every station of the absorbers lies at least `split_reach` steps from $y$, `dropped` keeps the usual sites within `split_reach` of a station, if none of them holds a member at $y$, and moves the kernel places that the other usual sites hold to the distant places, which $u$ takes.
- The hull. Where a stencil of the absorbers laid out so comes within $k + 2$ steps of $y$, $u$ is not smooth there, so `absorbers` lays them out again with all usual sites. On the half line $[0, 4]$ the hull of $k + 2$ steps gives $2.2 \times 10^{-3}$, $1.7 \times 10^{-4}$, $2.8 \times 10^{-5}$ and $3.9 \times 10^{-6}$ at $h = 1/8$, $1/16$, $1/32$ and $1/64$; the reach of the split as the hull gave $2.1 \times 10^{-2}$, $3.0 \times 10^{-4}$, $1.6 \times 10^{-6}$ and $2.7 \times 10^{-7}$, and no hull $9.6$ at $h = 1/8$, without an error or a warning (Review Focus, item 2).
- The tests. The reference of chain example 1 is `scipy.integrate.quad`, cut at $r = 0$ and $r = y$, with `epsabs=1e-13` and `epsrel=1e-12`: at `epsabs=1e-15` it raised `IntegrationWarning`. `test_a_split_sampled_kernel_holds_the_order_of_its_plan` runs plan 3 on $[-4, 4]$, the grid $[0, 4]$ with odd parity, at $h = 1/16$ and $1/32$, below $10^{-5}$ and $5 \times 10^{-8}$, where it measures $3.0 \times 10^{-6}$ and $1.7 \times 10^{-8}$: the range ends lie up to 128 steps from $y$. `test_a_split_sampled_kernel_keeps_the_factor_at_y_where_an_absorber_stencil_comes_near_y` runs plan 3 on the half line at $h = 1/8$, below $10^{-2}$, where it measures $2.2 \times 10^{-3}$. It takes 204 s at first use in the run of `test_sampled.py` (171 s alone), so it carries the slow mark; the default suite keeps the rule of the range ends through the test before it. `test_a_split_sampled_kernel_beats_its_samples_alone` takes the kernel of item 1 at $h = 0.05$ on $[0, 3]$ at $\theta = 0$ and $\tfrac12$, below $5 \times 10^{-8}$, where it measures $1.2 \times 10^{-8}$ and the samples alone $3.0 \times 10^{-5}$ and $1.6 \times 10^{-5}$. The helpers `with_family` and `with_family_exact` give the kernel of the M5c test and its exact result for a scale and an end of the grid, so that test and the test of a short reach of Task 2 take them too.

- [ ] **Step 1: Write the failing tests**

In `tests/test_sampled.py`, replace:
```python
"""Sampled kernels (spec Section 6.4): the kernel from its samples at the offsets of the plan, against the built-ins."""

import math
```
with:
```python
"""Sampled kernels (spec Section 6.4): the kernel from its samples at the offsets of the plan, against the built-ins."""

import itertools
import math
```

In `tests/test_sampled.py`, replace:
```python
from scipy import special
```
with:
```python
from scipy import integrate, special
```

In `tests/test_sampled.py`, replace:
```python
def test_sampled_takes_an_extra_family_of_its_samples():
    """kappa = e^(-x^2 / 8) (1 + x^2 log|x|): declaring the family x^2 log|x| at x = 0 splits the kernel into
    g + c x^2 log|x|, with c fitted from the samples nearest x = 0, 1000 times closer than the samples alone (spec 6.4)."""
    x = lattice(WIDE, 0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.exp(-(x**2) / 8) * (1 + np.where(x == 0, 0.0, x**2 * np.log(np.abs(x))))

    def exact(y):
        def integrand(r):
            d = y - r
            return mp.exp(-(d**2) / 8) * (1 + (0 if d == 0 else d**2 * mp.log(abs(d)))) * mp.exp(-r) * mp.cos(r)

        with mp.workdps(20):
            y = mp.mpf(float(y))
            return float(mp.quad(integrand, sorted({mp.mpf(0), mp.mpf(2), *([y] if y < 2 else [])})))

    errors = []
    for form in (oc.Form(extra=[oc.power(2, at=0, logs=1)]), None):
        conv = oc.Conv(Sampled(values, form=form), WIDE, order=6, output_shift=0.5)
        errors.append(np.max(np.abs(conv.execute(smooth(WIDE.r)) - [exact(y) for y in conv.y])))
    assert errors[0] < errors[1] / 1000
```
with:
```python
def with_family(x, scale):
    """kappa = e^(-scale x^2) (1 + x^2 log|x|) at the offsets x."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.exp(-scale * x**2) * (1 + np.where(x == 0, 0.0, x**2 * np.log(np.abs(x))))


def with_family_exact(y, scale, top):
    """The integral of e^(-scale (y - r)^2) (1 + (y - r)^2 log|y - r|) e^(-r) cos r over 0 < r < top, to 20 digits."""

    def integrand(r):
        d = y - r
        return mp.exp(-scale * d**2) * (1 + (0 if d == 0 else d**2 * mp.log(abs(d)))) * mp.exp(-r) * mp.cos(r)

    with mp.workdps(20):
        y = mp.mpf(float(y))
        return float(mp.quad(integrand, sorted({mp.mpf(0), mp.mpf(top), *([y] if 0 < y < top else [])})))


def test_sampled_takes_an_extra_family_of_its_samples():
    """kappa = e^(-x^2 / 8) (1 + x^2 log|x|): declaring the family x^2 log|x| at x = 0 splits the kernel into
    g + c x^2 log|x|, with c fitted from the samples nearest x = 0, 1000 times closer than the samples alone (spec 6.4)."""
    values = with_family(lattice(WIDE, 0.5), 1 / 8)
    errors = []
    for form in (oc.Form(extra=[oc.power(2, at=0, logs=1)]), None):
        conv = oc.Conv(Sampled(values, form=form), WIDE, order=6, output_shift=0.5)
        expected = [with_family_exact(y, 1 / 8, 2.0) for y in conv.y]
        errors.append(np.max(np.abs(conv.execute(smooth(WIDE.r)) - expected)))
    assert errors[0] < errors[1] / 1000


def chain_kernel(grid, count):
    """P = 2|x| K_1(|x|) of chain example 1, even, at the offsets 0 to count - 1 steps."""
    x = np.arange(count) * grid.h
    values = np.where(x == 0, 2.0, 2 * x * special.k1(np.where(x == 0, 1.0, x)))
    return Sampled(values, parity="even", form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))


def chain_data(r):
    """P' = -2 r K_0(|r|) of chain example 1, odd, with the family r log|r| at r = 0."""
    a = np.abs(r)
    return np.where(a == 0, 0.0, -2 * r * special.k0(np.where(a == 0, 1.0, a)))


def chain_exact(y, lo, hi):
    """The integral of P'(r) P(y - r) over lo < r < hi, cut at r = 0 and r = y."""

    def integrand(r):
        d = abs(y - r)
        return float(chain_data(np.array(r))) * (2.0 if d == 0 else 2 * d * float(special.k1(d)))

    cuts = sorted({lo, hi, *(c for c in (0.0, float(y)) if lo < c < hi)})
    return sum(
        integrate.quad(integrand, a, b, limit=400, epsabs=1e-13, epsrel=1e-12)[0] for a, b in itertools.pairwise(cuts)
    )


@pytest.mark.parametrize(("n", "bound"), [(65, 1e-5), (129, 5e-8)])
def test_a_split_sampled_kernel_holds_the_order_of_its_plan(n, bound):
    """F' = P' * P of chain example 1 on [-4, 4], with the family x^2 log|x| of P at r = y and log|r| of P' at r = 0:
    range ends past the reach of the split take the samples, the terms nearer y (spec 6.4)."""
    grid = oc.grids.Uniform(h=4 / (n - 1), n=n)
    kernel = chain_kernel(grid, 2 * grid.n - 1)  # data parity takes the offsets of the full line
    conv = oc.Conv(kernel, grid, order=6, parity="odd", data=oc.Form(extra=[oc.log(at=0)]))
    got = conv.execute(chain_data(grid.r))
    assert np.max(np.abs(got - [chain_exact(y, -4.0, 4.0) for y in conv.y])) < bound


@pytest.mark.slow
def test_a_split_sampled_kernel_keeps_the_factor_at_y_where_an_absorber_stencil_comes_near_y():
    """F' = P' * P of chain example 1 on [0, 4] at h = 1/8, with log r at r = 0. Past the reach of the split the
    absorbers leave the factor at y to u. Where a stencil comes within order + 2 steps of y they keep it (spec 9.4)."""
    grid = oc.grids.Uniform(h=1 / 8, n=33)
    conv = oc.Conv(chain_kernel(grid, grid.n), grid, order=6, data=oc.Form(extra=[oc.log(at=0)]))
    got = conv.execute(chain_data(grid.r))
    assert np.max(np.abs(got - [chain_exact(y, 0.0, 4.0) for y in conv.y])) < 1e-2


@pytest.mark.parametrize(("theta", "bound"), [(0.0, 5e-8), (0.5, 5e-8)])
def test_a_split_sampled_kernel_beats_its_samples_alone(theta, bound):
    """kappa = e^(-2 x^2) (1 + x^2 log|x|) at h = 0.05 on [0, 3]: the split keeps order 6, where the samples alone
    leave the family to the trapezoid rule, with 3e-5 and 1.6e-5 measured at theta 0 and 1/2 (spec 6.4)."""
    grid = oc.grids.Uniform(h=0.05, n=61)
    kernel = Sampled(with_family(lattice(grid, theta), 2), form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
    conv = oc.Conv(kernel, grid, order=6, output_shift=theta)
    got = conv.execute(smooth(grid.r))
    assert np.max(np.abs(got - [with_family_exact(y, 2, 3.0) for y in conv.y])) < bound
```

In `tests/test_sampled.py`, replace:
```python
    x = lattice(grid, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.exp(-2 * x**2) * (1 + np.where(x == 0, 0.0, x**2 * np.log(np.abs(x))))
    kernel = Sampled(values, form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
```
with:
```python
    kernel = Sampled(with_family(lattice(grid, 0.0), 2), form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/test_sampled.py::test_a_split_sampled_kernel_holds_the_order_of_its_plan tests/test_sampled.py::test_a_split_sampled_kernel_keeps_the_factor_at_y_where_an_absorber_stencil_comes_near_y tests/test_sampled.py::test_a_split_sampled_kernel_beats_its_samples_alone tests/test_sampled.py::test_sampled_takes_an_extra_family_of_its_samples tests/test_sampled.py::test_a_sampled_family_whose_coefficient_the_samples_hold_too_briefly_raises`
Expected: `5 failed, 2 passed in 90.29s (0:01:30)`. The five new cases fail with `ValueError` from the check of rule 3: at $y = 0$ and $y = 0.025$ the terms reach 107 to $2.14 \times 10^4$ times `value`, since range ends and absorbers keep the members at $y$ at every distance and read the $c_i$ far outside the fit. The two tests of Task 2 pass. (`-m ""` selects the slow test too.)

- [ ] **Step 3: Let range ends and absorbers leave the members at $y$ past the reach of the split**

In `src/openconv/trapezoid.py`, replace:
```python
        self.real_reach = real_reach(order, eps)  # in steps: range ends leave real points past this
```
with:
```python
        self.real_reach = real_reach(order, eps)  # in steps: range ends leave real points past this
        split = isinstance(kernel, Bound) and kernel.reach is not None
        self.split_reach = max(round(kernel.reach / grid.h), order + 2) if split else None  # in steps (spec 6.4)
```

In `src/openconv/trapezoid.py`, replace:
```python
            {
                q
                for q in earlier[n]
                if q.x not in guards
                and leavable(q)
                and abs(q.x - s.x) >= self.real_reach
                and (s.x, q.x) not in self.pinned
            }
```
with:
```python
            {q for q in earlier[n] if q.x not in guards and self.left_by_end(s, q) and (s.x, q.x) not in self.pinned}
```

In `src/openconv/trapezoid.py`, replace:
```python
        return left

    def check_sets(self, i: int, place: Place, problem: Problem) -> None:
```
with:
```python
        return left

    def left_by_end(self, end: Place, q: Place) -> bool:
        """Whether a range end leaves the earlier place q in u: past real reach, or the factor of a split kernel at y
        past the reach of the split, where the samples hold the kernel (spec 6.4 and 9.1)."""
        d = abs(q.x - end.x)
        if leavable(q) and d >= self.real_reach:
            return True
        split = self.split_reach is not None and d >= self.split_reach
        return split and q.rank == KERNEL and q.data.trivial and not q.pairs and not q.factor.lift

    def check_sets(self, i: int, place: Place, problem: Problem) -> None:
```

In `src/openconv/trapezoid.py`, replace:
```python
        """The absorbers of one term after its usual sites, which hold every point the usual sites hold: each makes the
        whole rule exact for its families and keeps it exact for the earlier ones (spec 9.4)."""
```
with:
```python
        """The absorbers of one term after its usual sites (spec 9.4). Past the reach of a split from y, they take the
        usual sites near their stations only, and u the factors of the others, unless a stencil comes near y."""
        dropped = self.dropped(i, span, points, families, distant)
        if dropped is not None:
            out = self.absorber_sites(i, index, span, dropped[0], families, far=far, distant=dropped[1])
            y = self.at(i)
            if all(max(s.base + s.offsets[0] - y, y - s.base - s.offsets[-1]) >= self.order + 2 for s in out):
                return out
        return self.absorber_sites(i, index, span, points, families, far=far, distant=distant)

    def dropped(
        self,
        i: int,
        span: tuple[Fraction, Fraction],
        points: tuple[list[Site], list[Place], list[Place]],
        families: dict[Fraction, tuple[Factor, ...]],
        distant: tuple[Place, ...],
    ) -> tuple[tuple[list[Site], list[Place], list[Place]], tuple[Place, ...]] | None:
        """The points and distant places of the absorbers past the reach of a split from y: the usual sites within reach
        of a station, if none holds the factor at y, and the kernel places that the others hold go into u."""
        usual, outer, every = points
        y, reach = self.at(i), self.split_reach
        stops = [x for x, _ in stations(families, span)]
        if reach is None or any(abs(x - y) < reach for x in stops):
            return None
        kept = [s for s in usual if any(abs(s.held[0].x - x) < reach for x in stops)]
        if any(f.at == y - s.held[0].x and not f.lift and not f.trivial for s in kept for f in s.problem.whole):
            return None
        mine = {q for s in kept for q in s.held}
        ids = {id(s) for s in kept}
        moved = [q for s in usual if id(s) not in ids for q in s.held if q not in mine and not q.kernel.trivial]
        moved = list(dict.fromkeys(moved))
        points = (kept, [q for q in outer if q not in moved], every)
        return points, (*distant, *(q for q in moved if q not in distant))

    def absorber_sites(  # noqa: PLR0913
        self,
        i: int,
        index: int,
        span: tuple[Fraction, Fraction],
        points: tuple[list[Site], list[Place], list[Place]],
        families: dict[Fraction, tuple[Factor, ...]],
        *,
        far: tuple[Declared, ...],
        distant: tuple[Place, ...],
    ) -> list[Site]:
        """The absorbers after the usual sites, which hold every point the usual sites hold: each makes the whole rule
        exact for its families and keeps it exact for the earlier ones (spec 9.4)."""
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/test_sampled.py::test_a_split_sampled_kernel_holds_the_order_of_its_plan tests/test_sampled.py::test_a_split_sampled_kernel_keeps_the_factor_at_y_where_an_absorber_stencil_comes_near_y tests/test_sampled.py::test_a_split_sampled_kernel_beats_its_samples_alone tests/test_sampled.py::test_sampled_takes_an_extra_family_of_its_samples tests/test_sampled.py::test_a_sampled_family_whose_coefficient_the_samples_hold_too_briefly_raises`
Expected: `7 passed in 356.68s (0:05:56)`.

- [ ] **Step 5: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1659 passed, 379 deselected in 1207.16s (0:20:07)`, after about 20 minutes.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/trapezoid.py tests/test_sampled.py
git commit -q -m "feat(trapezoid): range ends and absorbers past the reach of a split leave its factor at y in u, unless a stencil comes near y"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that lists the tests that the branch adds and the module-level helpers of `sampled.py`; then run the same command again. Then `107 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(trapezoid): range ends and absorbers past the reach of a split leave its factor at y in u, unless a stencil comes near y`; `git status --short` prints nothing.

- [ ] **Step 7: Let range ends keep the members at every distance, to see the tests catch it**

In `src/openconv/trapezoid.py`, replace:
```python
        split = self.split_reach is not None and d >= self.split_reach
```
with:
```python
        split = False
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py -k "holds_the_order or beats_its_samples"
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `4 failed, 56 deselected in 0.70s`. Each case fails with `ValueError` from the check of rule 3: the range ends hold the members at $y$ and read the $c_i$ far outside the fit, so the terms reach 107 to $2.14 \times 10^4$ times `value` at $y = 0$ and $y = 0.025$. After the restore, `git status --short` prints nothing.

- [ ] **Step 8: Leave out the hull, to see the slow test catch it**

In `src/openconv/trapezoid.py`, replace:
```python
            if all(max(s.base + s.offsets[0] - y, y - s.base - s.offsets[-1]) >= self.order + 2 for s in out):
```
with:
```python
            if True:
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/test_sampled.py -k keeps_the_factor
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 59 deselected in 171.82s (0:02:51)`. The test fails at `assert np.float64(9.619641011353032) < 0.01`: without the hull the absorbers leave the members in $u$ where their stencils come near $y$, and the plan misses by 9.62, without an error or a warning. After the restore, `git status --short` prints nothing.

- [ ] **Step 9: Let the absorbers hold all usual sites, to see the tests catch it**

In `src/openconv/trapezoid.py`, replace:
```python
        if reach is None or any(abs(x - y) < reach for x in stops):
```
with:
```python
        if True:
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py -k holds_the_order
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `2 failed, 58 deselected in 0.68s`. Both cases fail with `ValueError` from the check of rule 3: the absorbers hold the members at $y$ from far away and read the $c_i$ far outside the fit, so the terms reach 106 and 104 times `value` at $y = 3.5625$ and $y = 3.71875$. After the restore, `git status --short` prints nothing.

---

### Task 4: Chain example 1 and criterion 6

**Files:**
- Create: `examples/example201_plane_convolution.py`
- Create: `docs/examples/example201.md`
- Create: `docs/examples/example201_plane_convolution.png` (the plot that the example saves, Step 6)
- Modify: `docs/examples/index.md` (the chain example, and the time of a first run)
- Modify: `mkdocs.yml` (the page in the navigation)
- Modify: `tests/test_examples.py` (the helper `run`, the tests of criterion 6)

**Interfaces:**
- Consumes:
  - from Tasks 2 and 3: the split of a `Sampled` kernel with extra families, and the range ends and absorbers that leave its members past the reach;
  - from M1 to M5d, in `openconv`: `Conv(kernel, grid, *, order, output_shift, parity, data, result)` with `execute(f)`, `y` and `estimate_error(f)`, whose result has the field `order`; `kernels.abel()`, `kernels.abel_inverse_kernel()` and `kernels.Sampled(values, *, parity, form)`; `Form(*factors, extra=...)`, `power(alpha, at, *, logs)` and `log(at)`; `grids.Uniform(h, n)`;
  - in `tests/test_examples.py`: `ROOT`, `EXAMPLES`, `KERNELS` and `BOUND`.
- Produces: `examples/example201_plane_convolution.py`, which leaves the names `grid`, `wide`, `form`, `projection`, `slope`, `derivative`, `kernel`, `convolved`, `result_form`, `conv`, `result`, `y`, `reference` and `error`; the helper `run(path, tmp_path, monkeypatch)` in `tests/test_examples.py`, which runs an example and returns the names it leaves and, for each plot it shows, whether it saved the plot first.

**Decisions.**
- The example (Spec changes for review, item 5). Four plans at the default order 6 on a Uniform grid from 0 to 32 with steps of $1/32$, where $e^{-r}$ is below rounding: 1. `abel()` with the result form of the family $y^2 \log y$; 2. `abel_inverse_kernel()` on $-2 e^{-r}$ with the result form $1/y$ and the family $\log y$, which returns $P'$; 3. `Sampled` with the samples of plan 1, even, and its form, on the odd data of plan 2; 4. $-1/\pi$ times `abel_inverse_kernel()` half a step off the nodes, where the kernel $1/r$ at $y = 0$ would make the integral diverge, with the result form of the family $r^4 \log r$ for a next plan. The reference is $\pi \rho^2 K_2(\rho)/4$.
- Plan 1 runs on a grid to 65. Plan 3 takes $P$ at the offsets of the full line, up to 64. On a grid to 64, $P$ bends near the end of the grid, where $e^{-r}$ stops, the polynomials of the FMM miss 11 samples near $x = 63.6$ and the plan warns, which fails the test of the example; the error stays $4.6 \times 10^{-9}$.
- The data form of plan 3 (item 4) takes the extra families of plan 2's result form without its factor: plan 2 returns the samples $g/R = P'$, without the factor $1/y$.
- The order. At order 6 the example misses by $4.6 \times 10^{-9}$, below the bound $10^{-8}$ of the examples, in about 90 s at first use; order 8 gives $2.1 \times 10^{-10}$ in 107 s.
- Criterion 6, first part. `test_chain_example_1_reaches_the_accuracy_of_its_single_plans` runs the example and each plan on exact data: $P$ against $2yK_1(y)$, $P'$ against $-2yK_0(y)$, plan 3 with the exact $P$ as its kernel on the exact $P'$ against $F' = -\frac{\pi^2}{4} r (1 + r) e^{-r}$, and plan 4 on the exact $F'$ against the reference. The chain stays within the largest of the four errors, which are $6.2 \times 10^{-13}$, $3.4 \times 10^{-13}$, $1.7 \times 10^{-8}$ and $2.5 \times 10^{-10}$.
- Criterion 6, second part. `test_chain_example_1_estimate_shows_the_lower_order_of_a_family_left_out` runs plan 3 on $[0, 16]$ at $h = 1/32$: the median order that `estimate_error` shows lies between 6 and 8 with both families, and between 1 and 3.5 without the family of the kernel or of the data, where 6.58, 1.96 and 3.00 are measured. The test bounds the medians and does not pin them: without the family of the kernel, the coarse plans of `estimate_error` on every second and fourth node are not yet asymptotic. At $y = 1$ that plan misses by $+1.0 \times 10^{-5}$, $-1.3 \times 10^{-5}$ and $-1.6 \times 10^{-6}$ at $h = 1/8$, $1/16$ and $1/32$, the same with the dense backend and the FMM.
- `run(path, tmp_path, monkeypatch)` takes the body of the test of every example, so that the test of criterion 6 reads the names the example leaves.
- The page follows that of example 202: the four plans, the reference, the errors, the plot and the script. The index names example 201 among the examples that compute moments at first use, now 30 to 90 s.

- [ ] **Step 1: Write the failing tests**

In `tests/test_examples.py`, replace:
```python
import pytest
```
with:
```python
import numpy as np
import pytest
from scipy import special
```

In `tests/test_examples.py`, replace:
```python
BOUND = 1e-8  # the bound on the largest error of an example against its reference
```
with:
```python
BOUND = 1e-8  # the bound on the largest error of an example against its reference
CHAIN = ROOT / "examples" / "example201_plane_convolution.py"


def run(path, tmp_path, monkeypatch):
    """The names an example leaves, run in tmp_path, and for each plot it shows whether it saved the plot first."""
    monkeypatch.chdir(tmp_path)
    pyplot.switch_backend("Agg")
    shown = []
    monkeypatch.setattr(pyplot, "show", lambda: shown.append((tmp_path / f"{path.stem}.png").is_file()))
    try:
        return runpy.run_path(str(path), run_name="__main__"), shown
    except ModuleNotFoundError as err:
        if err.name != "openabel":
            raise
        pytest.skip("it checks against openAbel, an optional test dependency, which is not installed")
    finally:
        pyplot.close("all")
```

In `tests/test_examples.py`, replace:
```python
    monkeypatch.chdir(tmp_path)
    pyplot.switch_backend("Agg")
    shown = []
    monkeypatch.setattr(pyplot, "show", lambda: shown.append((tmp_path / f"{path.stem}.png").is_file()))
    try:
        names = runpy.run_path(str(path), run_name="__main__")
    except ModuleNotFoundError as err:
        if err.name != "openabel":
            raise
        pytest.skip("it checks against openAbel, an optional test dependency, which is not installed")
    finally:
        pyplot.close("all")
```
with:
```python
    names, shown = run(path, tmp_path, monkeypatch)
```

In `tests/test_examples.py`, replace:
```python
    assert sorted(path.stem.split("_", 1)[1] for path in KERNELS) == sorted(builtins)
```
with:
```python
    assert sorted(path.stem.split("_", 1)[1] for path in KERNELS) == sorted(builtins)


def exact_projection(x):
    """P = 2|x| K_1(|x|), the Abel transform of e^-r."""
    a = np.abs(x)
    return np.where(a == 0, 2.0, 2 * a * special.k1(np.where(a == 0, 1.0, a)))


def exact_derivative(r):
    """P' = -2 r K_0(|r|), odd."""
    a = np.abs(r)
    return np.where(a == 0, 0.0, -2 * r * special.k0(np.where(a == 0, 1.0, a)))


def test_chain_example_1_reaches_the_accuracy_of_its_single_plans(tmp_path, monkeypatch):
    """Criterion 6: the chain misses its reference by no more than its least accurate plan misses on exact data."""
    names, _ = run(CHAIN, tmp_path, monkeypatch)
    grid, form, slope, conv = names["grid"], names["form"], names["slope"], names["conv"]
    x, r = names["wide"].r[: 2 * grid.n - 1], grid.r
    convolved = -(np.pi**2 / 4) * r * (1 + r) * np.exp(-r)  # F' = P' * P
    kernel = oc.kernels.Sampled(exact_projection(x), parity="even", form=form)
    plan = oc.Conv(kernel, grid, parity="odd", data=oc.Form(extra=slope.extra))
    errors = [
        np.abs(names["projection"][: 2 * grid.n - 1] - exact_projection(x)).max(),
        np.abs(names["derivative"] - exact_derivative(r)).max(),
        np.abs(plan.execute(exact_derivative(r)) - convolved).max(),
        np.abs(-conv.execute(convolved) / np.pi - names["reference"]).max(),
    ]
    assert names["error"].max() <= max(errors)


@pytest.mark.parametrize(
    ("family", "data", "lowest", "highest"),
    [(True, True, 6, 8), (False, True, 1, 3.5), (True, False, 1, 3.5)],
    ids=["declared", "without-kernel-family", "without-data-family"],
)
def test_chain_example_1_estimate_shows_the_lower_order_of_a_family_left_out(family, data, lowest, highest):
    """Criterion 6: plan 3 of chain example 1 on [0, 16] at h = 1/32. The median order that estimate_error shows is 6.6
    with both families, 2.0 without x^2 log|x| of P and 3.0 without log|r| of P'."""
    grid = oc.grids.Uniform(h=1 / 32, n=513)
    form = oc.Form(extra=[oc.power(2, at=0, logs=1)]) if family else None
    kernel = oc.kernels.Sampled(exact_projection(np.arange(2 * grid.n - 1) * grid.h), parity="even", form=form)
    conv = oc.Conv(kernel, grid, parity="odd", data=oc.Form(extra=[oc.log(at=0)]) if data else None)
    assert lowest < np.nanmedian(conv.estimate_error(exact_derivative(grid.r)).order) < highest
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "example201 or chain_example_1"`
Expected: `1 failed, 3 passed, 43 deselected in 110.26s (0:01:50)`. The test of the accuracy fails with `FileNotFoundError`: the example does not exist yet. The three cases of the test of the estimate pass, since plan 3 takes only the code of Tasks 2 and 3.

- [ ] **Step 3: Write the example**

Create `examples/example201_plane_convolution.py`:
```python
"""Chain example 1: the self-convolution of e^-r in the plane, from its projections, in four plans."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import kn

import openconv as oc

grid = oc.grids.Uniform(h=1 / 32, n=1025)  # from r = 0 to 32, where e^-r is below rounding
wide = oc.grids.Uniform(h=grid.h, n=2 * grid.n + 31)  # to 65: P takes the offsets of the full line, up to 64

# 1. The projection P = 2y K1(y) of f = e^-r, the Abel transform, with the family y^2 log y at y = 0.
form = oc.Form(extra=[oc.power(2, at=0, logs=1)])
projection = oc.Conv(oc.kernels.abel(), wide, result=form).execute(np.exp(-wide.r))

# 2. Its derivative P' = 2y times the integral of f'(r) / sqrt(r^2 - y^2) for r > y, here -2y K0(y).
# The result form 1/y returns y times the integral, as openAbel's mode -2 does, with the family log y at y = 0.
slope = oc.Form(oc.power(-1, at=0), extra=[oc.log(at=0)])
derivative = oc.Conv(oc.kernels.abel_inverse_kernel(), grid, result=slope).execute(-2 * np.exp(-grid.r))

# 3. The derivative of P * P is P' * P on the full line: P' is odd, P an even Sampled kernel.
# The data are the samples P' that plan 2 returns, so the data form takes its families without its factor 1/y.
kernel = oc.kernels.Sampled(projection[: 2 * grid.n - 1], parity="even", form=form)
convolved = oc.Conv(kernel, grid, parity="odd", data=oc.Form(extra=slope.extra)).execute(derivative)

# 4. The inverse Abel transform, -1/pi times the integral of the derivative over sqrt(r^2 - y^2) for r > y.
# The outputs lie half a step off the nodes: at y = 0 the kernel is 1/r, whose integral diverges for most data.
result_form = oc.Form(extra=[oc.power(4, at=0, logs=1)])  # the family r^4 log r, for a next plan
conv = oc.Conv(oc.kernels.abel_inverse_kernel(), grid, output_shift=0.5, result=result_form)
result = -conv.execute(convolved) / np.pi

# The self-convolution of e^-r in the plane is pi r^2 K2(r) / 4.
y = conv.y
reference = np.pi * y**2 * kn(2, y) / 4
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example201_plane_convolution.png", dpi=150)
plt.show()
```

- [ ] **Step 4: Write its docs page, and add it to the index and the navigation**

Create `docs/examples/example201.md`:
````markdown
# example201_plane_convolution

Chain example 1, the self-convolution $g = f * f$ of $f = e^{-r}$ in the plane, through projections. The projection
of a radial function along a line is its Abel transform, and the projection of a convolution in the plane is the
convolution of the projections on the line. The script runs four plans on a Uniform grid from 0 to 32 with steps of
$1/32$ at the default order 6, and each declares the forms of its data and of its result:

1. The Abel transform $P = 2y K_1(y)$, with the family $y^2 \log y$ at $y = 0$. It runs on a grid to 65, since plan 3
   takes $P$ at the offsets of the full line, up to 64, and $P$ bends near the end of a grid, where $f$ stops.
2. The derivative $P' = -2y K_0(y)$, as $2y \int_y^\infty f'(r) / \sqrt{r^2 - y^2}\,\mathrm{d}r$ with $f'$ supplied.
   The result form $1/y$ returns $y$ times the integral, as openAbel's mode $-2$ does, with the family $\log y$.
3. The derivative $F' = P' * P$ of $F = P * P$, on the full line: $P'$ is odd, and $P$ is an even `Sampled` kernel
   with its family. The data are the samples $P'$ that plan 2 returns, so the data form takes the families of plan 2
   without its factor $1/y$.
4. The inverse Abel transform $g = -\frac{1}{\pi} \int_\rho^\infty F'(y) / \sqrt{y^2 - \rho^2}\,\mathrm{d}y$, half a
   step off the nodes. Its result form declares the family $\rho^4 \log \rho$ of $g$, for a next plan.

The reference is the closed form $g = \pi \rho^2 K_2(\rho) / 4$. The largest error is $4.6 \times 10^{-9}$. Each plan
on exact data reaches $6.2 \times 10^{-13}$, $3.4 \times 10^{-13}$, $1.7 \times 10^{-8}$ and $2.5 \times 10^{-10}$, so
the chain keeps the accuracy of its least accurate plan. The families matter: without the family of the kernel $P$ in
plan 3, the largest error is $8.9 \times 10^{-5}$, and without the family of the data $P'$, $3.7 \times 10^{-6}$.

![The result against the reference, and the error.](example201_plane_convolution.png)

```{ .python }
--8<-- "examples/example201_plane_convolution.py"
```
````

In `docs/examples/index.md`, replace:
```
runs the first, and each saves its plot in the working folder. Examples 7, 15, 19 and 202 compute moments that the
package does not ship, for their parameters, and cache them, so their first run takes 30 to 55 s, and longer on a busy
machine.
```
with:
```
runs the first, and each saves its plot in the working folder. Examples 7, 15, 19, 201 and 202 compute moments that
the package does not ship, for their parameters, and cache them, so their first run takes 30 to 90 s, and longer on a
busy machine.
```

In `docs/examples/index.md`, replace:
```
as its data, and plots the result against a closed form and the error.

- [example202_screened_hydrogen](example202.md): chain example 2, openAbel's mode $-2$ on the field of a hydrogen
```
with:
```
as its data, and plots the result against a closed form and the error.

- [example201_plane_convolution](example201.md): chain example 1, the self-convolution of $e^{-r}$ in the plane
  through its projections, in four plans.
- [example202_screened_hydrogen](example202.md): chain example 2, openAbel's mode $-2$ on the field of a hydrogen
```

In `mkdocs.yml`, replace:
```
      - examples/example020.md
```
with:
```
      - examples/example020.md
      - examples/example201.md
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "example201 or chain_example_1"`
Expected: `6 passed, 43 deselected in 167.36s (0:02:47)`.

- [ ] **Step 6: Save the plot of the example for its page**

Run:
```bash
cache=$(mktemp -d)
(cd docs/examples && OPENCONV_CACHE_DIR="$cache" MPLBACKEND=Agg systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python -W "ignore:FigureCanvasAgg is non-interactive" ../../examples/example201_plane_convolution.py)
rm -rf "$cache"
wc -c < docs/examples/example201_plane_convolution.png
git status --short
```
Expected: `largest error 4.6e-09`, after about 87 s with an empty cache folder; then `50343`, the size of the plot in bytes; then `git status --short` lists `M docs/examples/index.md`, `M mkdocs.yml` and `M tests/test_examples.py`, and `??` for `docs/examples/example201.md`, `docs/examples/example201_plane_convolution.png` and `examples/example201_plane_convolution.py`.

- [ ] **Step 7: Build the docs**

Run:
```bash
site=$(mktemp -d)
uv run mkdocs build --strict --site-dir "$site"
rm -rf "$site"
```
Expected: the notice of the Material for MkDocs team on MkDocs 2.0, then `INFO    -  Documentation built in 0.37 seconds`; no line starts with `WARNING`, which `--strict` turns into an error.

- [ ] **Step 8: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1665 passed, 379 deselected in 1323.91s (0:22:03)`, after about 22 minutes.

- [ ] **Step 9: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add docs/examples/example201.md docs/examples/example201_plane_convolution.png docs/examples/index.md examples/example201_plane_convolution.py mkdocs.yml tests/test_examples.py
git commit -q -m "feat(examples): chain example 1, the self-convolution of e^-r in the plane in four plans, with criterion 6"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that lists the tests that the branch adds and the module-level helpers of `sampled.py`; then run the same command again. Then `109 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(examples): chain example 1, the self-convolution of e^-r in the plane in four plans, with criterion 6`; `git status --short` prints nothing.

- [ ] **Step 10: Leave out the form of the kernel in plan 3, to see the tests catch it**

In `examples/example201_plane_convolution.py`, replace:
```python
kernel = oc.kernels.Sampled(projection[: 2 * grid.n - 1], parity="even", form=form)
```
with:
```python
kernel = oc.kernels.Sampled(projection[: 2 * grid.n - 1], parity="even", form=None)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "plots_its_result_against_its_reference and example201 or reaches_the_accuracy"
git restore examples/example201_plane_convolution.py
git status --short
```
Expected: `examples/example201_plane_convolution.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `2 failed, 47 deselected in 90.26s (0:01:30)`. The test of the example fails at `assert np.float64(8.869172987591156e-05) < 1e-08`, and the test of criterion 6 at `assert np.float64(8.869172987591156e-05) <= np.float64(1.6888037857043514e-08)`: without the family of the kernel the chain misses by $8.9 \times 10^{-5}$, while its least accurate plan on exact data misses by $1.7 \times 10^{-8}$. After the restore, `git status --short` prints nothing.

- [ ] **Step 11: Leave out the terms of the split, to see the test of the orders catch it**

In `src/openconv/kernels/sampled.py`, replace:
```python
    terms = [Term(_Legendre(tuple(c), width), f) for c, f in zip(coefficients, members, strict=True)]
```
with:
```python
    terms = []
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k estimate_shows
git restore src/openconv/kernels/sampled.py
git status --short
```
Expected: `src/openconv/kernels/sampled.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 2 passed, 46 deselected in 2.46s`. The case `declared` fails at `assert 6 < np.float64(1.9587882504628928)`: without the terms of the split the family of the kernel goes unused, and the median order falls to 2.0, as without that family. The two other cases pass, since their orders stay between 1 and 3.5 either way. After the restore, `git status --short` prints nothing.

---

### Task 5: Measurements and the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 6.4, 8, 9.1, 9.4, 10, 13, 14, 15, 17 and 18)

**Interfaces:**
- Consumes, from Tasks 1 to 4 and from M1 to M5d, in `openconv`: `Conv(kernel, grid, *, order, output_shift, parity, data, result, backend)` with `execute(f)`, `y` and `estimate_error(f)`, whose result has the field `order`; `kernels.Sampled(values, *, parity, form)`, `kernels.abel()`, `kernels.abel_inverse_kernel()` and `kernels.gaussian(sigma)`; `Form(*factors, extra=...)`, `power(alpha, at, *, logs)` and `log(at)`; `grids.Uniform(h, n)`; `examples/example201_plane_convolution.py` and its plot `docs/examples/example201_plane_convolution.png` (Task 4).
- Produces: the spec with items 1 to 7 of the Spec changes for review. No code.

**Decisions.**
- The split (item 1). Step 1 runs $\kappa = e^{-2x^2} (1 + F(x))$ with $F = x^2 \log \lvert x \rvert$, $\log \lvert x \rvert$ and $\lvert x \rvert^{1/2}$ and the data $e^{-r} \cos r$ on $[0, 3]$ at $k = 6$, against mpmath, with the family declared, and on 61 nodes with the samples alone too. The errors of the absorbers of M5c on that kernel are those of the M5c spec.
- Members past the reach (item 2) and the half line (item 3). Step 2 runs plan 3 of chain example 1 on $[-4, 4]$ under odd parity, with the family of the kernel and without it, and on $[0, 4]$ without parity, against `scipy.integrate.quad`; and the Gaussian $e^{-(y - r)^2}$ on $[0, 4]$ with the same data, for the limit that a family of the data at a range end sets.
- Criterion 6 (item 5). Step 3 gives the median orders of the test of Task 4, and the error at $y = 1$ without the family of the kernel at $h = 1/8$, $1/16$ and $1/32$, on the dense backend and the FMM.
- The example (item 5). Step 4 runs the chain at $k = 6$ and 8: the time of each plan and its warnings, the errors of the chain and of each plan on exact data, and the chain without the family of the kernel or of the data in plan 3. Then it runs the example twice with one cache folder, and compares its plot with that of Task 4.
- Numbers of development. The spec also gives numbers of alternatives that the plan does not take, from runs during the development of Tasks 1 to 4 with the alternative in place: the reach of the split as the hull, and no hull (item 3); the layout without the pass of Task 1 (item 6); and the moments of the absorbers next to a split kernel by the Euler-Maclaurin route, 23.9 s against 53.5 s for plan 3 of chain example 1 on 65 nodes, which M5e leaves for later (Section 6.4, Later). The terms up to $5 \times 10^4$ times `value` that range ends take where they hold the members at every distance (Section 9.1) are those of Task 3, Step 7.
- The spec. The blocks of Step 5 carry items 1 to 7 into the spec, in 17 places.

- [ ] **Step 1: Measure the split**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/split.py" <<'EOF'
"""The split of Sampled kernels (spec 6.4): kappa = e^(-2 x^2) (1 + F(x)) with the family F at x = 0 and the data
e^-r cos r on [0, 3] at k = 6, against mpmath, with the family declared and with the samples alone."""

import mpmath as mp
import numpy as np

import openconv as oc

FAMILIES = {  # F in floats and in mpmath, and its family
    "x^2 log|x|": (lambda x: x**2 * np.log(np.abs(x)), lambda d: d**2 * mp.log(abs(d)), oc.power(2, at=0, logs=1)),
    "log|x|": (lambda x: np.log(np.abs(x)), lambda d: mp.log(abs(d)), oc.log(at=0)),
    "|x|^(1/2)": (lambda x: np.sqrt(np.abs(x)), lambda d: mp.sqrt(abs(d)), oc.power(0.5, at=0)),
}


def error(name, n, theta, declared):
    f, exact_f, family = FAMILIES[name]
    grid = oc.grids.Uniform(h=3 / (n - 1), n=n)
    x = (np.arange(2 * n - 1) - (n - 1) + theta) * grid.h
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.exp(-2 * x**2) * (1 + np.where(x == 0, 0.0, f(x)))
    kernel = oc.kernels.Sampled(values, form=oc.Form(extra=[family]) if declared else None)
    try:
        conv = oc.Conv(kernel, grid, order=6, output_shift=theta)
    except ValueError as err:
        return f"raises: {str(err)[:118]}"

    def exact(y):
        def integrand(r):
            d = y - r
            return mp.exp(-2 * d**2) * (1 + (0 if d == 0 else exact_f(d))) * mp.exp(-r) * mp.cos(r)

        with mp.workdps(20):
            y = mp.mpf(float(y))
            return float(mp.quad(integrand, sorted({mp.mpf(0), mp.mpf(3), *([y] if 0 < y < 3 else [])})))

    got = conv.execute(np.exp(-grid.r) * np.cos(grid.r))
    return f"{np.max(np.abs(got - [exact(y) for y in conv.y])):.2e}"


for name, n, theta in [("x^2 log|x|", n, theta) for n in (31, 61, 121) for theta in (0.0, 0.5)] + [
    (name, n, 0.0) for name in ("log|x|", "|x|^(1/2)") for n in (61, 121)
]:
    alone = f", samples alone {error(name, n, theta, declared=False)}" if n == 61 else ""
    print(f"{name} n {n} theta {theta:g}: declared {error(name, n, theta, declared=True)}{alone}", flush=True)
EOF
OPENCONV_CACHE_DIR="$tmp/cache" systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/split.py"
rm -rf "$tmp"
```
Expected: after about 3 minutes,
```text
x^2 log|x| n 31 theta 0: declared raises: the samples of the Sampled kernel hold the coefficient of its family member |x|^2 log|x| only 4 steps from x = 0, wher
x^2 log|x| n 31 theta 0.5: declared raises: the samples of the Sampled kernel hold the coefficient of its family member |x|^2 log|x| only 3 steps from x = 0, wher
x^2 log|x| n 61 theta 0: declared 1.22e-08, samples alone 2.99e-05
x^2 log|x| n 61 theta 0.5: declared 1.22e-08, samples alone 1.60e-05
x^2 log|x| n 121 theta 0: declared 1.02e-10
x^2 log|x| n 121 theta 0.5: declared 1.01e-10
log|x| n 61 theta 0: declared 1.73e-07, samples alone 2.93e-01
log|x| n 121 theta 0: declared 2.96e-09
|x|^(1/2) n 61 theta 0: declared 3.03e-08, samples alone 7.64e-03
|x|^(1/2) n 121 theta 0: declared 3.66e-10
```
On 31 nodes the two fits agree only 4 and 3 steps from $x = 0$, below $k + 2 = 8$, so the plan raises, where M5c planned the kernel with an error of $3.8 \times 10^{-3}$ (Review Focus, item 4). On 61 nodes the split misses by $1.2 \times 10^{-8}$, against $3.0 \times 10^{-5}$ and $1.6 \times 10^{-5}$ with the samples alone and $8.8 \times 10^{-6}$ and $1.6 \times 10^{-6}$ with the absorbers of M5c. From 61 to 121 nodes the errors fall by factors of 120, 58 and 83 for the three families, near $2^6 = 64$, so the members $\log \lvert x \rvert$ and $\lvert x \rvert^{1/2}$ converge at order 6 too.

- [ ] **Step 2: Measure plan 3 of chain example 1 on the full line and the half line**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/line.py" <<'EOF'
"""Plan 3 of chain example 1, F' = P' * P with P' = -2 r K_0(|r|), at k = 6 on [-4, 4] under odd parity and on [0, 4]
without it, with log r declared at r = 0, against scipy's quad; and the Gaussian e^-(y - r)^2 on [0, 4]."""

import itertools
import math
import time

import numpy as np
from scipy import integrate, special

import openconv as oc


def projection(x):
    a = np.abs(x)
    return np.where(a == 0, 2.0, 2 * a * special.k1(np.where(a == 0, 1.0, a)))


def derivative(r):
    a = np.abs(r)
    return np.where(a == 0, 0.0, -2 * r * special.k0(np.where(a == 0, 1.0, a)))


def exact(kernel, y, lo, hi):
    cuts = sorted({lo, hi, *(c for c in (0.0, float(y)) if lo < c < hi)})
    pieces = itertools.pairwise(cuts)
    f = lambda r: float(derivative(np.array(r))) * float(kernel(np.array(y - r)))  # noqa: E731
    return sum(integrate.quad(f, a, b, limit=400, epsabs=1e-13, epsrel=1e-12)[0] for a, b in pieces)


def run(name, n, *, full, family):
    grid = oc.grids.Uniform(h=4 / (n - 1), n=n)
    data = oc.Form(extra=[oc.log(at=0)])
    if name == "Gaussian":
        kernel, reference = oc.kernels.gaussian(math.sqrt(0.5)), lambda d: np.exp(-(d**2))
    else:
        samples = projection(np.arange(2 * n - 1 if full else n) * grid.h)
        form = oc.Form(extra=[oc.power(2, at=0, logs=1)]) if family else None
        kernel, reference = oc.kernels.Sampled(samples, parity="even", form=form), projection
    start = time.perf_counter()
    conv = oc.Conv(kernel, grid, order=6, parity="odd" if full else None, data=data)
    seconds = time.perf_counter() - start
    lo = -4.0 if full else 0.0
    error = np.max(np.abs(conv.execute(derivative(grid.r)) - [exact(reference, y, lo, 4.0) for y in conv.y]))
    line = "[-4, 4]" if full else "[0, 4]"
    kind = f"family {'declared' if family else 'left out'}" if name == "P" else name
    print(f"{line} h 1/{(n - 1) // 4} {kind}: {error:.2e}, plan {seconds:.1f} s", flush=True)


for n in (65, 129):
    run("P", n, full=True, family=True)
for n in (65, 129, 257):
    run("P", n, full=True, family=False)
for n in (33, 65, 129, 257):
    run("P", n, full=False, family=True)
for n in (65, 129):
    run("Gaussian", n, full=False, family=False)
EOF
OPENCONV_CACHE_DIR="$tmp/cache" systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/line.py"
rm -rf "$tmp"
```
Expected: after about 12 minutes,
```text
[-4, 4] h 1/16 family declared: 3.03e-06, plan 54.5 s
[-4, 4] h 1/32 family declared: 1.69e-08, plan 23.2 s
[-4, 4] h 1/16 family left out: 5.98e-03, plan 0.0 s
[-4, 4] h 1/32 family left out: 5.40e-04, plan 0.1 s
[-4, 4] h 1/64 family left out: 4.44e-05, plan 0.4 s
[0, 4] h 1/8 family declared: 2.23e-03, plan 207.7 s
[0, 4] h 1/16 family declared: 1.67e-04, plan 131.2 s
[0, 4] h 1/32 family declared: 2.75e-05, plan 147.2 s
[0, 4] h 1/64 family declared: 3.88e-06, plan 158.0 s
[0, 4] h 1/16 Gaussian: 7.45e-04, plan 0.0 s
[0, 4] h 1/32 Gaussian: 2.96e-06, plan 0.1 s
```
On the full line the range ends leave the members past the reach of the split (item 2), and the split misses by $3.0 \times 10^{-6}$ and $1.7 \times 10^{-8}$, 2000 and 32000 times less than the kernel without its family, whose errors fall at order 3.5. On the half line the family $\log r$ of the data lies at the range end $r = 0$, where the absorbers correct it, and the errors fall by factors of 13, 6 and 7 per halving of $h$; the Gaussian with the same data misses by $7.4 \times 10^{-4}$ at $h = 1/16$ (Section 6.4, Later). There the absorbers of each output solve mixed weights of their own, so a plan takes 2 to 4 minutes; the plan times depend on the load of the machine.

- [ ] **Step 3: Measure the orders that `estimate_error` shows**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/orders.py" <<'EOF'
"""Criterion 6: the median order that estimate_error shows for plan 3 of chain example 1 on [0, 16] at h = 1/32, and
the error at y = 1 without the family of the kernel at h = 1/8, 1/16 and 1/32."""

import time

import numpy as np
from scipy import special

import openconv as oc


def projection(x):
    a = np.abs(x)
    return np.where(a == 0, 2.0, 2 * a * special.k1(np.where(a == 0, 1.0, a)))


def derivative(r):
    a = np.abs(r)
    return np.where(a == 0, 0.0, -2 * r * special.k0(np.where(a == 0, 1.0, a)))


def plan(steps, *, family, data, **kwargs):
    grid = oc.grids.Uniform(h=1 / steps, n=16 * steps + 1)
    form = oc.Form(extra=[oc.power(2, at=0, logs=1)]) if family else None
    kernel = oc.kernels.Sampled(projection(np.arange(2 * grid.n - 1) * grid.h), parity="even", form=form)
    data_form = oc.Form(extra=[oc.log(at=0)]) if data else None
    return grid, oc.Conv(kernel, grid, parity="odd", data=data_form, **kwargs)


for name, family, data in (("declared", True, True), ("no kernel family", False, True), ("no data family", True, False)):
    start = time.perf_counter()
    grid, conv = plan(32, family=family, data=data)
    order = np.nanmedian(conv.estimate_error(derivative(grid.r)).order)
    print(f"{name}: median order {order:.2f}, {time.perf_counter() - start:.1f} s", flush=True)
for backend in ("dense", "fmm"):
    for steps in (8, 16, 32):
        grid, conv = plan(steps, family=False, data=True, backend=backend)
        got = conv.execute(derivative(grid.r))[steps]
        error = got + np.pi**2 / 2 / np.e
        print(f"no kernel family {backend} h 1/{steps}: error at y = {grid.r[steps]:g} {error:+.2e}", flush=True)
EOF
OPENCONV_CACHE_DIR="$tmp/cache" systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/orders.py"
rm -rf "$tmp"
```
Expected: after about 2 minutes,
```text
declared: median order 6.58, 117.8 s
no kernel family: median order 1.96, 0.6 s
no data family: median order 3.00, 0.6 s
no kernel family dense h 1/8: error at y = 1 +1.04e-05
no kernel family dense h 1/16: error at y = 1 -1.27e-05
no kernel family dense h 1/32: error at y = 1 -1.57e-06
no kernel family fmm h 1/8: error at y = 1 +1.04e-05
no kernel family fmm h 1/16: error at y = 1 -1.27e-05
no kernel family fmm h 1/32: error at y = 1 -1.57e-06
```
These are the medians of the test of Task 4. Without the family of the kernel the error at $y = 1$ changes sign between $h = 1/8$ and $1/16$, and falls at order 3 from $1/16$ on, the same on both backends: the coarse plans of `estimate_error` on every second and fourth node are not yet asymptotic, so its median is 1.96 and not 3.

- [ ] **Step 4: Run the chain and the example**

Run:
```bash
repo=$(pwd); tmp=$(mktemp -d)
cat > "$tmp/chain.py" <<'EOF'
"""Chain example 1 (spec 15) at order k: the time of each plan, the error of the chain and of each plan on exact
data, and the chain without the family of the kernel or of the data in plan 3."""

import sys
import time
import warnings

import numpy as np
from scipy import special

import openconv as oc

k = int(sys.argv[1])
grid = oc.grids.Uniform(h=1 / 32, n=1025)
wide = oc.grids.Uniform(h=grid.h, n=2 * grid.n + 31)
form = oc.Form(extra=[oc.power(2, at=0, logs=1)])
slope = oc.Form(oc.power(-1, at=0), extra=[oc.log(at=0)])
times, caught = [], []


def timed(*args, **kwargs):
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        conv = oc.Conv(*args, order=k, **kwargs)
    times.append(time.perf_counter() - start)
    caught.extend(str(w.message)[:90] for w in seen)
    return conv


def third(samples, kernel_form, data_form):
    return timed(oc.kernels.Sampled(samples, parity="even", form=kernel_form), grid, parity="odd", data=data_form)


x, r = wide.r[: 2 * grid.n - 1], grid.r
projection = timed(oc.kernels.abel(), wide, result=form).execute(np.exp(-wide.r))[: 2 * grid.n - 1]
derivative = timed(oc.kernels.abel_inverse_kernel(), grid, result=slope).execute(-2 * np.exp(-r))
convolved = third(projection, form, oc.Form(extra=slope.extra)).execute(derivative)
last = timed(oc.kernels.abel_inverse_kernel(), grid, output_shift=0.5, result=oc.Form(extra=[oc.power(4, at=0, logs=1)]))
reference = np.pi * last.y**2 * special.kn(2, last.y) / 4
print(f"k {k}: plans {' + '.join(f'{t:.1f}' for t in times)} s, warnings {caught}", flush=True)


def error(f):
    return np.abs(-last.execute(f) / np.pi - reference).max()


exact_p = np.where(x == 0, 2.0, 2 * x * special.k1(np.where(x == 0, 1.0, x)))
exact_dp = np.where(r == 0, 0.0, -2 * r * special.k0(np.where(r == 0, 1.0, r)))
exact_f = -(np.pi**2 / 4) * r * (1 + r) * np.exp(-r)
singles = [
    np.abs(projection - exact_p).max(),
    np.abs(derivative - exact_dp).max(),
    np.abs(third(exact_p, form, oc.Form(extra=slope.extra)).execute(exact_dp) - exact_f).max(),
    error(exact_f),
]
print(f"k {k}: largest error {error(convolved):.2e}, plans on exact data {' '.join(f'{e:.2e}' for e in singles)}")
print(f"k {k}: without the kernel family {error(third(projection, None, oc.Form(extra=slope.extra)).execute(derivative)):.2e}")
print(f"k {k}: without the data family {error(third(projection, form, None).execute(derivative)):.2e}")
EOF
cap="systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31"
for k in 6 8; do
  OPENCONV_CACHE_DIR="$tmp/cache$k" $cap uv run python "$tmp/chain.py" $k
done
mkdir "$tmp/example" && cd "$tmp/example"
for run in cold warm; do
  start=$SECONDS
  OPENCONV_CACHE_DIR="$tmp/cache" MPLBACKEND=Agg $cap uv run -q --project "$repo" python -W "ignore:FigureCanvasAgg is non-interactive" "$repo/examples/example201_plane_convolution.py"
  echo "$run: $((SECONDS - start)) s"
done
cmp example201_plane_convolution.png "$repo/docs/examples/example201_plane_convolution.png" && echo "plot identical"
cd "$repo" && rm -rf "$tmp"
```
Expected: after about 5 minutes,
```text
k 6: plans 1.2 + 15.7 + 68.2 + 0.6 s, warnings []
k 6: largest error 4.62e-09, plans on exact data 6.19e-13 3.42e-13 1.69e-08 2.53e-10
k 6: without the kernel family 8.87e-05
k 6: without the data family 3.67e-06
k 8: plans 1.4 + 16.2 + 87.2 + 0.8 s, warnings []
k 8: largest error 2.10e-10, plans on exact data 4.44e-16 1.79e-13 1.43e-09 2.36e-12
k 8: without the kernel family 7.91e-05
k 8: without the data family 3.67e-06
largest error 4.6e-09
cold: 89 s
largest error 4.6e-09
warm: 4 s
plot identical
```
At $k = 6$ the chain misses by $4.6 \times 10^{-9}$, within the largest error of its plans on exact data, $1.7 \times 10^{-8}$ of plan 3 (criterion 6), and without a warning. Without the family of the kernel in plan 3 it misses by $8.9 \times 10^{-5}$, and without that of the data by $3.7 \times 10^{-6}$. At $k = 8$ it misses by $2.1 \times 10^{-10}$. Plan 3 takes most of a first run, for the moments of its absorbers; the example takes a few seconds from the cache, and its plot is that of Task 4 to the byte.

- [ ] **Step 5: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Extra families.** The form's extra families, $\kappa = g_0 + \lvert x \rvert^\gamma \log^m \lvert x \rvert\, b_0$ with smooth $g_0$ and $b_0$, lie at $r = y$ for the output $y$, and the absorbers of Section 9.4 correct them as families of the data there. Since their point moves with $y$, each output solves mixed weights of its own: at $k = 6$ a plan with a fresh cache takes 8 to 14 s on $n = 31$ and 16 to 26 s on $n = 61$ (M5c). The absorbers span 18 to 40 nodes, so a family helps only where $g_0$, $b_0$ and the data are smooth on that scale. For $\kappa = e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ and data $e^{-r} \cos r$ on $[0, 3]$ at $k = 6$, the family brings the largest error on $n = 61$ from $3.0 \times 10^{-5}$ to $8.8 \times 10^{-6}$ at $\theta = 0$, and from $1.6 \times 10^{-5}$ to $1.6 \times 10^{-6}$ at $\theta = \tfrac12$, but on $n = 31$ it raises it from $2.4 \times 10^{-4}$ to $3.8 \times 10^{-3}$ (M5c). `estimate_error` shows it on $n = 61$, with $1.4 \times 10^{-5}$ and $1.8 \times 10^{-6}$; on $n = 31$ it cannot plan on every fourth node. A family that is infinite at $x = 0$ leaves the sample there unread: the trapezoid sum skips the node at $r = y$ for that output, and the absorbers do not use it.
```
with:
```
**Extra families.** The form's extra families, $\kappa = g_0 + \sum \lvert x \rvert^\gamma \log^m \lvert x \rvert\, b$ with smooth $g_0$ and $b$, lie at $x = 0$, so at $r = y$ for the output $y$. The plan corrects them in one of two ways:

- **The split** (M5e). A difference kernel with the support `"all"` and no factors in its form splits into $\kappa = g + \sum_i c_i F_i$ when the plan binds it, with smooth $g$ and $c_i$. The members $F_i$ are $\lvert x \rvert^\gamma \log^j \lvert x \rvert$ for $j = 0, \dots, m$ of each family, without $j = 0$ where $\gamma \ge 0$ is an even integer, since $g$ holds $x^\gamma$. The plan fits $g$ and the $c_i$ to the $M = \min(16, n_s)$ samples nearest $x = 0$ on each side, with $n_s$ the samples on the shorter side, and without the sample at $x = 0$. The fit is least squares in the Legendre polynomials of $x/(Mh)$, 8 for each of the $f$ members and $2M - 2 - 8f$ for $g$, with each column scaled to 1. A second fit with 10 polynomials for each member shows where the first holds. The reach of the split is the distance from $x = 0$, up to $M$ steps, within which the two fits give each $c_i$ to $10^{-2}$, relative to the largest $\lvert c_i \rvert$ up to there, or to the largest sample over the largest $\lvert F_i \rvert$ where that is larger. Each plan takes the reach in its own steps, at least $k + 2$. The plans of `estimate_error` do so too, so they take the $c_i$ up to 4 times past the reach.
  - The fit needs $2 + 5f$ samples on each side, so it takes at most 2 members, such as the family $x^2 \log \lvert x \rvert$, and raises for more, with the hint to a form with fewer families or logs. It also raises where a side holds fewer samples, and where the reach is below $k + 2$ steps (Section 13).
  - $g$ and the $c_i F_i$ are the terms of the kernel, with the members as factors at $r = y$, so the usual sites of Section 9.1 correct them, and the absorbers do not take them. `value` is the samples, with $g(0)$ at $x = 0$, where a member is infinite or $0 \cdot \log 0$. Range ends leave the members in $u$ past the reach, and so do absorbers whose stencils stay $k + 2$ steps from $y$ (Sections 9.1 and 9.4): there $u$ takes the kernel from the samples. This is the kernel of two terms that M5c left for later, and the outputs of a Uniform grid share its weights.
  - For $\kappa = e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ and the data $e^{-r} \cos r$ on $[0, 3]$ at $k = 6$, the largest error is $1.2 \times 10^{-8}$ on $n = 61$ at $\theta = 0$ and $\tfrac12$, and $1.0 \times 10^{-10}$ on $n = 121$, against $3.0 \times 10^{-5}$ and $1.6 \times 10^{-5}$ with the samples alone. On $n = 31$ the reach is 4 steps at $\theta = 0$ and 3 at $\theta = \tfrac12$, below $k + 2 = 8$, and the plan raises. With the family $\log \lvert x \rvert$ or $\lvert x \rvert^{1/2}$ in place of $x^2 \log \lvert x \rvert$ the errors are $1.7 \times 10^{-7}$ and $3.0 \times 10^{-8}$ on $n = 61$, and $3.0 \times 10^{-9}$ and $3.7 \times 10^{-10}$ on $n = 121$, against $0.29$ and $7.6 \times 10^{-3}$ with the samples alone. In chain example 1 `estimate_error` shows the median order $6.6$ with the family of the kernel and $2.0$ without it (criterion 6, Section 18).
- **Absorbers** (M5c). Homogeneous kernels, and kernels with factors in their form or a support on one side, take the families as families of the data at $r = y$, which the absorbers of Section 9.4 correct. Since their point moves with $y$, each output solves mixed weights of its own: at $k = 6$ a plan with a fresh cache takes 8 to 14 s on $n = 31$ and 16 to 26 s on $n = 61$. The absorbers span 18 to 40 nodes, so a family helps only where $g_0$, $b$ and the data are smooth on that scale. For the kernel above, the absorbers brought the largest error on $n = 61$ from $3.0 \times 10^{-5}$ to $8.8 \times 10^{-6}$ at $\theta = 0$, and from $1.6 \times 10^{-5}$ to $1.6 \times 10^{-6}$ at $\theta = \tfrac12$, but on $n = 31$ they raised it from $2.4 \times 10^{-4}$ to $3.8 \times 10^{-3}$. A family that is infinite at $x = 0$ leaves the sample there unread: the trapezoid sum skips the node at $r = y$ for that output, and the absorbers do not use it.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Later.** Fitting $g_0$ and $b_0$ once from the samples would give a kernel of two terms, with the family as a factor at $r = y$, whose weights the outputs of a Uniform grid share. With the exact $g_0$ and $b_0$ the run above misses by $1.1 \times 10^{-8}$ on $n = 61$, and by $1.2 \times 10^{-6}$ on $n = 31$.
```
with:
```
**Later.**

- The split for homogeneous kernels, kernels with factors in their form and supports on one side, which keep the absorbers.
- Data points and kinks next to a split kernel. They keep the members at every distance (Section 9.1), where the fitted $c_i$ grow, so the check of Section 13 can reject the terms there.
- A family of the data at a range end next to a split kernel, such as $\log r$ at $r = 0$ for $F' = P' * P$ of chain example 1 on $[0, 4]$ without parity, at $k = 6$. The largest errors are $1.7 \times 10^{-4}$ and $2.8 \times 10^{-5}$ at $h = 1/16$ and $1/32$, against $3.0 \times 10^{-6}$ and $1.7 \times 10^{-8}$ on the full line, where $r = 0$ is no range end. The absorbers at range ends set this limit for other kernels too: the Gaussian $e^{-(y - r)^2}$ with the same data gives $7.4 \times 10^{-4}$ and $3.0 \times 10^{-6}$.
- A check for points left in $u$ within the stencils of absorbers, as Section 9.1 has for the usual sites. Without the bound of Section 9.4 on the stencils near $y$, the absorbers of the case above gave errors of $9.6$, $6.7$ and $4.7$ at $h = 1/8$, $1/10$ and $1/12$, without an error or a warning.
- Moments by the Euler-Maclaurin route for the absorbers next to a split kernel. The tail integrals of Abel-Plana take most of a first plan: plan 3 of chain example 1 on 65 nodes takes 53.5 s, and 23.9 s with the Euler-Maclaurin route, at the same accuracy.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- The slopes $d_i$ come from central differences, rounded to fractions with denominators up to 1000. An inner output takes the limit from both sides, which agree to $10^{-12}$ relatively, or the planner raises. It raises `ValueError` where $R$ is zero at an output ($\rho > 0$), since $g/R$ is infinite there unless the data vanish, with a hint to the other output shift; where a group has $1 + \sum \alpha < \rho$, so that $g$ grows faster than $R$; where $R$ is zero or not finite at an output away from its points; and where a limit row reads a coefficient of the kernel that is not finite, such as that of a `Sampled` kernel between samples that its polynomials do not hold (Section 6.4), with the hint to the other output shift (M5d). Log factors of $R$ at an output, groups with log factors and integrals that are principal values raise `NotImplementedError`.
```
with:
```
- The slopes $d_i$ come from central differences, rounded to fractions with denominators up to 1000. An inner output takes the limit from both sides, which agree to $10^{-12}$ relatively, or the planner raises. It raises `ValueError` where $R$ is zero at an output ($\rho > 0$), since $g/R$ is infinite there unless the data vanish, with a hint to the other output shift; where a group has $1 + \sum \alpha < \rho$, so that $g$ grows faster than $R$; where $R$ is zero or not finite at an output away from its points; and where a limit row reads a coefficient of the kernel that is not finite, with the message naming the cause and the hint to the other output shift (M5d, M5e): for a `Sampled` kernel the samples that its polynomials do not hold (Section 6.4), and for other kernels the coefficients, which must be finite where the rule takes them. Log factors of $R$ at an output, groups with log factors and integrals that are principal values raise `NotImplementedError`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- its grid is the previous `output_grid`.
```
with:
```
- its grid is the previous `output_grid`.

The next plan then transforms $g$. A plan that transforms the returned samples $g/R$ themselves takes the extra families of the previous result form without its factors as its data form. Plan 3 of chain example 1 convolves the samples $P' = y\,g$ that plan 2 returns, whose result form has the factor $1/y$ and the family $\log y$, so its data form declares the family alone (Section 15, M5e).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- **Real reach** (M5d). A range end other than a guard leaves an earlier site in $u$ that lies $\rho \ge R_{\mathrm{real}}$ steps away, with $R_{\mathrm{real}} = \max\bigl(k, (k - 1)/2 + (C_k/\varepsilon)^{1/(k + 1)}\bigr)$ and $\varepsilon$ = `eps`, since in $u$ such a point changes the result by at most $C_k (\rho - (k - 1)/2)^{-(k + 1)}$ of $h \sum \lvert K D f \rvert$. That is 163 steps at the default order and `eps`, 55 at $k = 10$, 40 at $k = 19$, $3.5 \times 10^4$ at $k = 2$, and 12 at $k = 6$ with `eps` $= 10^{-6}$; order 0 has no sites. $C_1$ to $C_{19}$ are 0.099, 0.098, 0.16, 0.39, 1.5, 6.2, 32, 190, 1400, $1.3 \times 10^4$, $1.5 \times 10^5$, $2 \times 10^6$, $2.8 \times 10^7$, $4.7 \times 10^8$, $7.6 \times 10^9$, $1.5 \times 10^{11}$, $2.9 \times 10^{12}$, $6.2 \times 10^{13}$ and $1.4 \times 10^{15}$. Each is twice the largest change, times $(\rho - (k - 1)/2)^{k + 1}$, where a range end leaves $y$ at $\rho \ge k$ steps, rounded up to two digits: at the far end of Uniform grids of 12 to 238 nodes with $n \ge 2k + 4$, and of Log grids from $r_0 = 1$ with $h = 1/20$ for $k = 2$, 6, 10, 14 and 19, with $\theta = \tfrac12$, the data $1/(1 + r)$ and the kernels $\lvert r - y \rvert^{\alpha}$ for $\alpha = -\tfrac{9}{10}$, $-\tfrac34$, $-\tfrac12$ and $\tfrac12$, $\log \lvert r - y \rvert$, $\log^2 \lvert r - y \rvert$, $\lvert r - y \rvert^{-1/2} \log \lvert r - y \rvert$ and $1/(r - y)$, less the changes below $2 \times 10^{-14}$, which rounding makes. So a range end leaves only kernel points and data points on the axis with $-1 \le \alpha \le \tfrac12$ and at most two log powers, and a site of complex points neither leaves points nor is left. Guards, kinks and the other points stay within reach at every distance. A data point keeps every point at every distance: where it leaves $y$ in $u$, its own error and that of the site of $y$, whose $W$ each take the other's factor as smooth, fall more slowly than the bound. With a data point at $r = \tfrac12$ on a Uniform grid of 161 nodes, at $k = 2$ and `eps` $= 10^{-2}$, where real reach is 2.6 steps, a version of the planner in which data points left $y$ changed the result by 0.73 times the bound at 2.6 to 4 steps and by 5.4 times at 32 to 64 steps for $\lvert r - y \rvert^{-1/2}$ with the data exponent $-\tfrac12$, and by 5.2 times at 32 to 64 steps with the data exponent $\tfrac12$. At $k = 1$ on 41 nodes, $\lvert r - y \rvert^{-1/2} \log^2 \lvert r - y \rvert$ with the data exponent $-\tfrac12$ missed the plan that holds every point by 6.6 `eps` of $h \sum \lvert K D f \rvert$.
- **Sites that agree** (M5d). A site that keeps an earlier site keeps all that the earlier site keeps, and the earlier site keeps all before it that the site keeps, so that the earlier site's problem is the part of the site's problem from which the engine recomputes the earlier weights (Earlier sites, above). A site keeps the left points within its stencil, and a range end that keeps a data point in one term keeps it in every term: else the sites of the output start over with those points kept. Past real reach of the kernel's points the sites of all terms at a range end then agree and join, and $u$ takes `value` (Section 10). For $\lvert r - y \rvert^{-1/2}$ with the data $\lvert r - 0.3001 \rvert^{-1/2}$ at $k = 6$ on $[0, 1]$, the planner lists 638, 905 and 937 problems on 201, 401 and 801 nodes, and 638, 1238 and 2438 with every point held at every distance: on 801 nodes the data point lies past real reach of the grid start.
```
with:
```
- **Real reach** (M5d). A range end other than a guard leaves an earlier site in $u$ that lies $\rho \ge R_{\mathrm{real}}$ steps away, with $R_{\mathrm{real}} = \max\bigl(k, (k - 1)/2 + (C_k/\varepsilon)^{1/(k + 1)}\bigr)$ and $\varepsilon$ = `eps`, since in $u$ such a point changes the result by at most $C_k (\rho - (k - 1)/2)^{-(k + 1)}$ of $h \sum \lvert K D f \rvert$. That is 163 steps at the default order and `eps`, 55 at $k = 10$, 40 at $k = 19$, $3.5 \times 10^4$ at $k = 2$, and 12 at $k = 6$ with `eps` $= 10^{-6}$; order 0 has no sites. $C_1$ to $C_{19}$ are 0.099, 0.098, 0.16, 0.39, 1.5, 6.2, 32, 190, 1400, $1.3 \times 10^4$, $1.5 \times 10^5$, $2 \times 10^6$, $2.8 \times 10^7$, $4.7 \times 10^8$, $7.6 \times 10^9$, $1.5 \times 10^{11}$, $2.9 \times 10^{12}$, $6.2 \times 10^{13}$ and $1.4 \times 10^{15}$. Each is twice the largest change, times $(\rho - (k - 1)/2)^{k + 1}$, where a range end leaves $y$ at $\rho \ge k$ steps, rounded up to two digits: at the far end of Uniform grids of 12 to 238 nodes with $n \ge 2k + 4$, and of Log grids from $r_0 = 1$ with $h = 1/20$ for $k = 2$, 6, 10, 14 and 19, with $\theta = \tfrac12$, the data $1/(1 + r)$ and the kernels $\lvert r - y \rvert^{\alpha}$ for $\alpha = -\tfrac{9}{10}$, $-\tfrac34$, $-\tfrac12$ and $\tfrac12$, $\log \lvert r - y \rvert$, $\log^2 \lvert r - y \rvert$, $\lvert r - y \rvert^{-1/2} \log \lvert r - y \rvert$ and $1/(r - y)$, less the changes below $2 \times 10^{-14}$, which rounding makes. So a range end leaves only kernel points and data points on the axis with $-1 \le \alpha \le \tfrac12$ and at most two log powers, and a site of complex points neither leaves points nor is left. Guards, kinks and the other points stay within reach at every distance. A data point keeps every point at every distance: where it leaves $y$ in $u$, its own error and that of the site of $y$, whose $W$ each take the other's factor as smooth, fall more slowly than the bound. With a data point at $r = \tfrac12$ on a Uniform grid of 161 nodes, at $k = 2$ and `eps` $= 10^{-2}$, where real reach is 2.6 steps, a version of the planner in which data points left $y$ changed the result by 0.73 times the bound at 2.6 to 4 steps and by 5.4 times at 32 to 64 steps for $\lvert r - y \rvert^{-1/2}$ with the data exponent $-\tfrac12$, and by 5.2 times at 32 to 64 steps with the data exponent $\tfrac12$. At $k = 1$ on 41 nodes, $\lvert r - y \rvert^{-1/2} \log^2 \lvert r - y \rvert$ with the data exponent $-\tfrac12$ missed the plan that holds every point by 6.6 `eps` of $h \sum \lvert K D f \rvert$. The members of a split `Sampled` kernel at $r = y$ (Section 6.4) leave nearer (M5e): a range end other than a guard leaves the place of $y$ in $u$ past the reach of the split, at least $k + 2$ steps, where the place holds kernel factors only, with no data factor and no complex pair, on the axis. There $u$ takes the kernel from the samples. Within the reach the range ends hold the members. Past it the fitted coefficients grow like the polynomials they are, and range ends that held the members at every distance took terms up to $5 \times 10^4$ times `value`, past the limit of Section 13.
- **Sites that agree** (M5d). A site that keeps an earlier site keeps all that the earlier site keeps, and the earlier site keeps all before it that the site keeps, so that the earlier site's problem is the part of the site's problem from which the engine recomputes the earlier weights (Earlier sites, above). A site keeps the left points within its stencil, and a range end that keeps a data point in one term keeps it in every term: else the sites of the output start over with those points kept. Where a kernel of two or more terms meets data factors, a pass over the places of each term finds those data points before the stencils (M5e), so the sites start over only for left points within stencils. With a data point on 10001 nodes the layout then takes 11.8 s, where it took 15.7 s, and in the five cases measured the rule is the same to the bit. Past real reach of the kernel's points the sites of all terms at a range end then agree and join, and $u$ takes `value` (Section 10). For $\lvert r - y \rvert^{-1/2}$ with the data $\lvert r - 0.3001 \rvert^{-1/2}$ at $k = 6$ on $[0, 1]$, the planner lists 638, 905 and 937 problems on 201, 401 and 801 nodes, and 638, 1238 and 2438 with every point held at every distance: on 801 nodes the data point lies past real reach of the grid start.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Families of the kernel.** The extra families of a `Sampled` kernel (Section 6.4) lie at $r = y$, and the absorbers take them as families of the data, with the same widths. The families of the data and of the kernel mix: each pair adds the term times both, with its own meetings. A family of the kernel that is infinite at $r = y$ blocks that node for its output only: the absorbers do not use it and the trapezoid sum skips it, where a void node is void for every output.
```
with:
```
**Families of the kernel.** The extra families of a `Sampled` kernel that does not split (Section 6.4) lie at $r = y$, and the absorbers take them as families of the data, with the same widths. A split kernel has no families: its members are factors at $r = y$. The families of the data and of the kernel mix: each pair adds the term times both, with its own meetings. A family of the kernel that is infinite at $r = y$ blocks that node for its output only: the absorbers do not use it and the trapezoid sum skips it, where a void node is void for every output.

**Past the reach of a split** (M5e). Where all absorbers of an output lie at least the reach of a split kernel from $y$ (Section 6.4), they hold only the usual sites within that reach of an absorber, and the members that the other usual sites hold go into $u$, which takes the kernel from the samples there. The absorbers hold all usual sites where a site that they keep holds the members at $y$, and where one of their stencils comes within $k + 2$ steps of $y$, since $u$ is not smooth there. For $F' = P' * P$ of chain example 1 on $[0, 4]$, with the family $\log r$ of the data at $r = 0$, at $k = 6$, the largest errors are $2.2 \times 10^{-3}$, $1.7 \times 10^{-4}$, $2.8 \times 10^{-5}$ and $3.9 \times 10^{-6}$ at $h = 1/8$, $1/16$, $1/32$ and $1/64$. With the reach of the split as the bound in place of $k + 2$ steps they are $2.1 \times 10^{-2}$, $3.0 \times 10^{-4}$, $1.6 \times 10^{-6}$ and $2.7 \times 10^{-7}$, and chain example 1 holds all usual sites at 14 outputs and misses by $5.7 \times 10^{-9}$ in place of $4.6 \times 10^{-9}$. Within the reach of an absorber the absorbers hold the members at $y$, with mixed weights for each output: plan 3 of chain example 1 takes 70 s at first use on 1025 nodes, most of it in the tail integrals of Abel-Plana (Section 6.4, Later).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
   - Split the factors into $W$ and $u$. $W$ holds the site's own factor, those of the earlier sites within reach and those of the outside points within reach. The later sites' factors, the coefficient, the far factors, the distortion and $\varphi'$ go into $u$, and so do the kinks that Section 9.1 leaves in $u$ and the real points that range ends leave there past real reach.
```
with:
```
   - Split the factors into $W$ and $u$. $W$ holds the site's own factor, those of the earlier sites within reach and those of the outside points within reach. The later sites' factors, the coefficient, the far factors, the distortion and $\varphi'$ go into $u$, and so do the kinks that Section 9.1 leaves in $u$, the real points that range ends leave there past real reach, and the members of a split `Sampled` kernel that range ends and absorbers leave there past the reach of the split (Sections 6.4 and 9.4).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
  - terms against `value` wherever the rule takes them one by one (rule 3 of Section 6.2), with the message naming the $(y, r)$ and real reach in steps; where a support ends at $r = y$, `value` can take either side;
  - terms that grow past 100 times `value` at the nodes of an output where the rule takes them one by one, since the errors of the rule grow with them, with the message naming the $y$ and suggesting a finer grid or a lower order, or, for a homogeneous kernel with log factors, units in which the grid ends near $r = 1$ (kernels 4 and 20, Section 6.5), or, where the image of a folded kernel cancels the kernel, the full line on a Uniform or Sinh grid (Section 7). The planner checks the terms against `value` before it computes weights, so a rejected plan computes no moments;
```
with:
```
  - terms against `value` wherever the rule takes them one by one (rule 3 of Section 6.2), with the message naming the $(y, r)$, real reach in steps and the points that range ends leave past it (M5e); where a support ends at $r = y$, `value` can take either side;
  - terms that grow past 100 times `value` at the nodes of an output where the rule takes them one by one, since the errors of the rule grow with them, with the message naming the $y$ and suggesting a finer grid or a lower order, or, for a homogeneous kernel with log factors, units in which the grid ends near $r = 1$ (kernels 4 and 20, Section 6.5) or a finer grid, which puts the range ends past real reach, where the rule takes `value` (M5e), or, where the image of a folded kernel cancels the kernel, the full line on a Uniform or Sinh grid (Section 7). The planner checks the terms against `value` before it computes weights, so a rejected plan computes no moments;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
  - for `Sampled` (Section 6.4): `values` that are not one-dimensional, real and finite; the length of `values` against the offsets of the plan, with the message naming the count and the offsets it needs; $\theta$ against parity; the grid, Uniform for a difference kernel and Log for a homogeneous one; a factor or family of the form away from the kernel's point; parity of the data, which folds a homogeneous kernel; and a limit row that reads a coefficient of the kernel that is not finite (Section 8);
```
with:
```
  - for `Sampled` (Section 6.4): `values` that are not one-dimensional, real and finite; the length of `values` against the offsets of the plan, with the message naming the count and the offsets it needs; $\theta$ against parity; the grid, Uniform for a difference kernel and Log for a homogeneous one; a factor or family of the form away from the kernel's point; parity of the data, which folds a homogeneous kernel; a limit row that reads a coefficient of the kernel that is not finite (Section 8); and for the split (M5e), more than 2 members, which need more than 16 samples on each side of $x = 0$, fewer samples on a side than the fit needs, with the message naming both counts, and a reach below $k + 2$ steps, with the message naming the member, the steps and the order;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Examples.** The default run executes every example with the Agg backend, and checks that it saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that a kernel example transforms the kernel it is named after, that every built-in has its example, and that the docs page of each embeds it. The wheel tests run without matplotlib and skip them, and an example that checks against openAbel skips where openAbel is missing, as the cross-check does (M5a). The source distribution carries the examples and their pages, so that its tests run them where matplotlib is installed.
```
with:
```
**Examples.** The default run executes every example with the Agg backend, and checks that it saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that a kernel example transforms the kernel it is named after, that every built-in has its example, and that the docs page of each embeds it. For chain example 1 they check criterion 6 (M5e): with exact data for each plan the chain stays within the largest of their errors, and on a Uniform grid from 0 to 16 with steps of $1/32$ the median order that `estimate_error` shows for plan 3 lies between 6 and 8 with both families declared, and between 1 and 3.5 without the family of the kernel or of the data. The wheel tests run without matplotlib and skip them, and an example that checks against openAbel skips where openAbel is missing, as the cross-check does (M5a). The source distribution carries the examples and their pages, so that its tests run them where matplotlib is installed.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- **2D radial convolution through projections.** The self-convolution of $e^{-r}$ in the plane, in four plans:
  1. the Abel transform $P = 2yK_1(y)$;
  2. the derivative $P' = -2yK_0(y)$, from $2y \int_y^\infty f'(r)/\sqrt{r^2 - y^2}\,\mathrm{d}r$ with $f'$ supplied;
  3. the convolution $P' * P$, with $P$ as a `Sampled` kernel;
  4. $-1/\pi$ times the inverse Abel kernel applied to the result.

  Each step declares its forms, and the reference is $\pi r^2 K_2(r)/4$.
```
with:
```
- **2D radial convolution through projections**, `example201_plane_convolution`. The self-convolution of $e^{-r}$ in the plane, in four plans on a Uniform grid from 0 to 32 with steps of $1/32$ at $k = 6$:
  1. the Abel transform $P = 2yK_1(y)$, with the family $y^2 \log y$, on a grid to 65: plan 3 takes $P$ at the offsets of the full line, up to 64, and on a grid to 64 $P$ bends near the end, where $f$ stops, so the FMM polynomials do not hold its samples there and the plan warns;
  2. the derivative $P' = -2yK_0(y)$, from $2y \int_y^\infty f'(r)/\sqrt{r^2 - y^2}\,\mathrm{d}r$ with $f'$ supplied, with the result factor $1/y$ and the family $\log y$;
  3. the convolution $P' * P$ on the full line, with $P$ as an even `Sampled` kernel with its family, and the family $\log \lvert r \rvert$ of the data (Section 8, Chains);
  4. $-1/\pi$ times the inverse Abel kernel applied to the result, half a step off the nodes, with the family $\rho^4 \log \rho$ of the result.

  Each step declares its forms, and the reference is $\pi r^2 K_2(r)/4$. The largest error is $4.6 \times 10^{-9}$, and the four plans on exact data reach $6.2 \times 10^{-13}$, $3.4 \times 10^{-13}$, $1.7 \times 10^{-8}$ and $2.5 \times 10^{-10}$ (criterion 6). Without the family of the kernel in plan 3 the largest error is $8.9 \times 10^{-5}$, and without that of the data $3.7 \times 10^{-6}$. At $k = 8$ it is $2.1 \times 10^{-10}$, with a first run of 107 s. At $k = 6$ the first run takes about 90 s, 70 s of it in plan 3, for moments that the package does not ship, and 5 s from the cache (M5e).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after checks U and V in the notes, which extend check R to $k = 11$ to $19$, with outside points and earlier sites, and place the absorbers; M5c, `Sampled` kernels with the FMM interpolation and the extra families of their forms, with the minor items M5b left; M5d, grid ends that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), with the minor items M5c left; M5e, chain example 1 and criterion 6. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```
with:
```
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after checks U and V in the notes, which extend check R to $k = 11$ to $19$, with outside points and earlier sites, and place the absorbers; M5c, `Sampled` kernels with the FMM interpolation and the extra families of their forms, with the minor items M5b left; M5d, grid ends that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), with the minor items M5c left; M5e, chain example 1 and criterion 6, with the split of `Sampled` kernels with extra families (Section 6.4) and the minor items M5d left. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
| M5 | Chains | extra families, `Sampled` kernels (with the FMM interpolation), limit rows, meeting-point prediction with its listing in `summary` (Section 13), grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), the chain examples | criterion 6 |
```
with:
```
| M5 | Chains | extra families, `Sampled` kernels (with the FMM interpolation), limit rows, meeting-point prediction with its listing in `summary` (Section 13), range ends that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), the split of `Sampled` kernels with extra families, the chain examples | criterion 6 |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- Not run: data points on mapped grids, under parity, on the FMM and next to complex points; and absorbers with points left in $u$.

## 19. After v1: quadrature on panels
```
with:
```
- Not run: data points on mapped grids, under parity, on the FMM and next to complex points; and absorbers with points left in $u$.

**Run in M5e.** The split of `Sampled` kernels (Section 6.4) and chain example 1 pass end to end, and so does criterion 6.

- The kernel of M5c with the split misses by $1.2 \times 10^{-8}$ on $n = 61$ and by $1.0 \times 10^{-10}$ on $n = 121$, where the absorbers missed by $8.8 \times 10^{-6}$ and $1.6 \times 10^{-6}$ on $n = 61$ at $\theta = 0$ and $\tfrac12$. The members $\log \lvert x \rvert$ and $\lvert x \rvert^{1/2}$ converge at order 6 too (Section 6.4).
- Chain example 1 misses by $4.6 \times 10^{-9}$ on its grid, within the largest error of its plans on exact data, $1.7 \times 10^{-8}$ (Section 15). On a Uniform grid from 0 to 16 with steps of $1/32$, the median order that `estimate_error` shows for plan 3 is $6.58$ with both families declared, $1.96$ without the family of the kernel and $3.00$ without that of the data. Without the family of the kernel the coarse plans are not yet asymptotic: at $y = 1$ the errors are $1.0 \times 10^{-5}$, $-1.3 \times 10^{-5}$ and $-1.6 \times 10^{-6}$ at $h = 1/8$, $1/16$ and $1/32$, order 3 from $1/16$ on, on the dense backend and the FMM alike. On the full line $[-4, 4]$ the largest error of plan 3 is $6.0 \times 10^{-3}$, $5.4 \times 10^{-4}$ and $4.4 \times 10^{-5}$ at $h = 1/16$, $1/32$ and $1/64$ without the family of the kernel, and $3.0 \times 10^{-6}$ and $1.7 \times 10^{-8}$ at $1/16$ and $1/32$ with it.
- On the half line $[0, 4]$, with the family of the data at a range end, the errors fall more slowly (Section 6.4, Later), and the absorbers need the bound of $k + 2$ steps from $y$ (Section 9.4).
- Not run: two members, and data points and kinks next to a split kernel.

## 19. After v1: quadrature on panels
```

Run: `git diff --stat`
Expected: `.../specs/2026-09-28-openconv-core-design.md | 61 +++++++++++++++-------` and `1 file changed, 42 insertions(+), 19 deletions(-)`.

- [ ] **Step 6: Run every test**

Run: `systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `2044 passed in 3576.89s (0:59:36)`.

- [ ] **Step 7: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): M5e, the split of Sampled kernels, chain example 1 and criterion 6"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that lists the tests that the branch adds and the module-level helpers of `sampled.py`; then run the same command again. Then the commit hooks pass or skip, and the new commit `docs(spec): M5e, the split of Sampled kernels, chain example 1 and criterion 6`; `git status --short` prints nothing.
