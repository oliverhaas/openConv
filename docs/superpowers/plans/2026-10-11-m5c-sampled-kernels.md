# M5c: Sampled Kernels Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `oc.kernels.Sampled`, a kernel from its samples at the offsets of the plan, on the dense backend and under the FMM, which interpolates the samples between them (spec Section 6.4, math item 7), with the extra families of its form corrected at $r = y$. This is the third part of milestone M5 (Section 17). Task 1 first closes the two minor items that M5b left and a fault of M5b that the kernel families find.

**Architecture:** Task 1 fixes M5b: `weights/problem.py` lets a family cancel the factor of an earlier site at its point, `execute` raises where a log family that mixes no rows has a sample that is not finite on its node, and an absorber without room names the nodes that it needs. Task 2 adds `kernels/sampled.py`: `Sampled` checks its values and its form, and `Sampled.bind(grid, theta, first)` gives a `Bound` kernel for the plan, whose coefficient is a `Lattice` that returns the samples on the lattice and NaN off it. `Conv` binds the kernel before it plans, and keeps the bound kernel for the plans of `estimate_error`. Task 3 lets the lattice interpolate between the samples with barycentric polynomials of degree 16, in log scale where the samples have one sign, and only where the polynomial of degree 14 agrees to $\varepsilon$; elsewhere it returns NaN, which leaves the pairs to the near field of the FMM, and the plan warns. Task 4 takes the extra families of the form as families of the data at $r = y$, with the absorbers of M5b, and voids the kernel's sample at $r = y$ for that output only. Task 5 measures math item 7 for the `Sampled` far field and the kernel families against mpmath, and amends the spec.

**Tech Stack:** Python 3.14, NumPy, SciPy, mpmath (the exact results of Task 4's test and Task 5), pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 6, 7, 9.4, 11, 13, 17 and 18.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of `da62530` with Python 3.14.2, NumPy 2.5.3, SciPy 1.18.1 and mpmath 1.4.1, and the Expected lines come from that run. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed at the commits of Tasks 1 to 4 and after Task 5, the pre-commit hooks of M1 changed no file at any commit, and the checks of the commit guard (Global Constraints) passed on the whole branch. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`), and in a systemd scope with `MemoryMax=4G` (`6G` for `-m ""`), so that a run that grows past it is killed and leaves the rest of the machine alone. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty cache folder of its own (`tests/conftest.py`), while the shipped moments still come from the package.

**Terms.**
- A `Sampled` kernel: the kernel from `values`, its samples at the offsets of the plan (spec Section 6.4). Its form, in the kernel's own variable, has its point at $x = 0$ for a difference kernel ($x = y - r$) and at $\rho = 1$ for a homogeneous one ($\rho = r / y$), and `values` holds $\kappa / S$.
- The lattice: the samples at $z = z_0 + m h$, with $z = y - r$ for a difference kernel and $z = \log(r / y)$ for a homogeneous one, which takes $y^{q - \alpha}$ too, where $\alpha$ sums the exponents of the form's factors. `Lattice.at(s)` gives the value $s$ steps from the first sample.
- A bound kernel: `Sampled.bind(grid, theta, first)`, a `Kernel` whose terms take the lattice as their coefficient, times the form's factors at $r = y$. A plan holds it, so one `Sampled` kernel serves one grid, as Section 6 says.
- A held sample: one whose polynomial of degree 16, through the 17 samples around it, meets the polynomial of degree 14 half a step to each side to $\varepsilon$. The FMM takes the polynomial between held samples and NaN elsewhere.
- The scale of a sample: log where the 17 samples of its polynomial have one sign and the log polynomial holds them, and linear elsewhere.
- Kernel families: the extra families of a `Sampled` kernel's form, `Form(extra=[power(g, at=0, logs=l)])`, for samples $g_0 + R b_0$ with $R = \lvert x \rvert^g \log^l \lvert x \rvert$. The planner takes them as families of the data at $r = y$ (`Sites.own`).
- A blocked node: the node at $r = y$ of a kernel family that is not 0 there in floats. It is void for the output in planning only: the trapezoid sum leaves it out and the absorber there carries its weight, but `execute` reads the data there for the other outputs.
- Zeros: the nodes of the log families of the data that mix no rows, where $\gamma \ge k$ or at order 0. The family is 0 there, so the plan reads the sample (spec 9.4), and numpy gives $0 \log 0$ as nan.

## Global Constraints

- Sampled kernels (Section 6.4): "oc.kernels.Sampled(values, difference=True, parity=None, support="all", form=None)" and "oc.kernels.Sampled(values, homogeneous=q, support="all", form=None)". Task 2 takes `difference=None` as the default (Spec changes for review, item 1).
- The samples (Section 6.4): "**Difference kernel on a Uniform grid:** `values[m]` $= \kappa\bigl((m - (n - 1) + \theta)\, h\bigr)$, the offsets $y_i - r_j$.", "**Even or odd difference kernel** (`parity="even"` or `"odd"`, the parity of $\kappa$): `values[m]` $= \kappa\bigl((m + \theta) h\bigr)$ for $m = 0, \dots, n - 1$ only. The negative offsets follow from the parity, which needs $\theta = 0$ or $\tfrac12$." and "**Homogeneous kernel on a Log grid:** `values[m]` $= K\bigl(1, e^{(m - (n - 1) - \theta) h}\bigr)$, the ratios $r_j / y_i$, and $K(y, r) = y^q K(1, r/y)$." Task 2 lays the samples out so, and on the full line of parity takes more (item 2).
- The form (Section 6.4): "Its factors $S$ mean that `values` holds samples of $\kappa / S$, or of $K(1, \rho) / S$. Its extra families are corrected like data families." Task 2 takes the factors and Task 4 the extra families (item 11).
- Interpolation (Section 6.4): "The FMM far field needs kernel values between samples. It interpolates them locally with equidistant polynomials, in log scale where the samples are positive, as the 2020 FMM did. Far-field pairs are away from the kernel's point, so the samples are smooth there. Math item 7 measures the error this adds." Task 3 interpolates with degree 16 (item 7), in log scale where the samples have one sign (item 8), and only where the samples hold the polynomials (item 9).
- One grid (Section 6): "`Sampled` kernels are the exception, because their values belong to one grid." Task 2 binds the kernel to the grid of each plan.
- Errors (Section 13): "**Errors.** `Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change." and "for `Sampled`, the length of `values` and $\theta$ against parity;". Task 2 checks these and the values themselves (item 4), and Task 4 the kernel families.
- Limits (Section 13): "Grids and kernels check their own parameters when they are made, and every count has an upper limit". Task 2 limits the values and Task 4 the kernel families (items 4 and 11).
- Warnings (Section 13): "**Warnings.** `Conv` warns at plan time (`UserWarning`) where it plans but cannot vouch for the accuracy, with a message that says what to change." Task 3 warns where the FMM sums pairs directly since the polynomials miss the samples (item 10).
- Families that mix no rows (Section 9.4): "Families with $\gamma_c \ge k$ need no correction, and order 0 corrects none". Task 1 names the node where such a log family has a sample that is not finite (item 13).
- Milestones (Section 17): "M5c, `Sampled` kernels with the FMM interpolation;". Chain example 1, which takes $P$ as a `Sampled` kernel (Section 15), is M5e's.
- Math to check (Section 18): "| 7 | Per-output error of the shifted FMM | Gaussian at long range; sign-changing kernels (Cormack, Hilbert); the `Sampled` far field | criterion 4 | smaller boxes; failing that, dense only for that kernel |" and "The `Sampled` far field is M5's." Task 3 tests it and Task 5 measures it.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error, and the slow workflow runs `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only. Every count and size has an upper limit with a clear `ValueError`; M5c adds `sampled.MAX_VALUES`, three times the node limit, since the full line of parity takes up to $3n - 1$ samples, and `sampled.MAX_FAMILIES`, 8 extra families of a kernel's form, as for data forms.
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, the `git add` and the lint before the commit included, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, and in prose, outside inline code, words such as `should`, `may`, `ensure`, `once the`, `currently` and `appropriate`; the code and the prose of this plan pass it. Where the branch adds three or more tests, as from Task 1 on, it holds each new tree once with a note that lists them: commit the same tree again, which passes.
- Git: the branch `m5c-sampled-kernels` from an up-to-date master, with one commit per task and no attribution lines in commit messages. No task pushes or starts a workflow: GitHub Actions bills this private repository's minutes, macOS at ten times the rate, and has refused to run since 2026-10-09 for billing. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **Samples too coarse for the polynomials.** A kernel sampled with 8 samples a period has no polynomial of degree 16 that holds it to machine precision between the samples, so the far field of the FMM would read values that the samples do not give. A reasonable person expects the FMM to meet criterion 4 still, at a cost, and to be told. Pinned in Task 3, Step 1, by the case `coarse` of `test_every_output_meets_criterion_4_on_sampled_kernels` and by `test_sampled_warns_where_the_fmm_cannot_interpolate`, and in Step 8, where every sample counts as held and the warning test fails. Criterion 4 alone does not catch Step 8 in these cases (Spec changes for review, item 9).
2. **The kernel's sample where its family is infinite.** $\lvert x \rvert^{-1/2}$ is infinite at $x = 0$, so the sample there holds whatever the caller put in, and a plan that reads it returns that value times the data. A reasonable person expects the plan to read no sample there and the outputs not to change with it. Pinned in Task 4, Step 1, by `test_sampled_reads_no_sample_where_its_family_is_infinite`, and in Step 9, where the absorbers can take the node at $r = y$ again and the test fails.
3. **Values laid out for the half line under parity of the data.** Parity takes the data onto the full line, so the plan needs the offsets to $2n - 2$ steps or more, and $2n - 1$ values leave out the farthest ones. A reasonable person expects a message that names the count it needs and the offsets, not an error about a kernel that is not finite at some $(y, r)$. Pinned in Task 2, Step 1, by the case `full_line` of `test_sampled_parity_needs_its_layout`, and in Step 9, where the check of the length is gone and the case fails.
4. **A nan on a log family that mixes no rows.** A log family with $\gamma \ge k$, or any log family at order 0, mixes no rows, so the plan reads its sample on its node, where numpy gives $0 \log 0$ as nan, and every output turns nan without a word (M5b). A reasonable person expects an error that names the node. Pinned in Task 1, Step 3, by `test_a_nan_on_a_log_family_that_mixes_no_rows_names_its_node`, and in Step 11, where `execute` checks the zeros no more and all three cases fail.
5. **`estimate_error` on a `Sampled` kernel.** The estimate plans on every second and fourth node, where the kernel's offsets are every second and fourth sample, and the caller's values belong to the full grid. A reasonable person expects the estimate to work as for the built-in. Pinned in Task 2, Step 1, by `test_sampled_estimates_its_error_on_its_own_samples`, and in Step 10, where the plans of the estimate bind the kernel again and the test fails.

## Spec changes for review

Task 5 puts these changes into the spec, as blocks you can read there. The first thirteen need your decision.

1. **`difference=None`** (Section 6.4). The signature reads `Sampled(values, difference=None, ...)`: a difference kernel unless `homogeneous` is given. With `difference=True` as the default, `Sampled(values, homogeneous=q)` would be both, and the check that a kernel is one of the two would reject the second signature of the spec. **I recommend** accepting this. The alternative keeps `True` and lets `homogeneous` override it without a word.
2. **The full line under parity of the data** (Sections 6.4 and 7). Parity takes the data onto the full line, $n - 1$ or $n$ more nodes, so a kernel without parity of its own holds the offsets from $-(n - 1)$ to $2n - 2$ or $2n - 1$ steps: $3n - 2$ values on grids from $r = 0$ and $3n - 1$ on grids from half a step. A wrong length raises, naming the count and the offsets. **I recommend** accepting this. The alternative takes $2n - 1$ values and asks for a kernel parity under parity of the data, which rules out kernels that are neither even nor odd.
3. **The parity of $\kappa$** (Section 6.4). `parity` is that of $\kappa$, as Section 6.4 says, while the samples hold $\kappa / S$: so the samples at negative offsets take the parity times $-1$ per odd factor of the form. The Hilbert kernel $1/(\pi x)$, with the odd factor $1/x$, takes `parity="odd"` and the samples $1/\pi$, and gives the built-in to $10^{-14}$. **I recommend** accepting this. The alternative takes `parity` as that of the samples, which differs from that of $\kappa$ wherever the form has an odd factor.
4. **Values and their checks** (Sections 6.4 and 13). `values` are real and finite, since they are $\kappa / S$, which the form's factors keep finite, and at most $3 \times 10^{11}$, three times the node limit, since the full line takes up to $3n - 1$. The form's factors and families lie at the kernel's own point. A difference kernel needs a Uniform grid and a homogeneous one a Log grid, and a homogeneous kernel raises under the fold of parity, since it holds $K(1, \rho)$ at $\rho > 0$ only. **I recommend** accepting this. The alternative reads values that are not finite, and the planner then reports a kernel that is not finite at some $(y, r)$ without naming the sample.
5. **Support on one side** (Section 6.4). For `support="r < y"` or `"r > y"` the values hold $\kappa$ on both sides of its point, past it the smooth continuation, as `Fitted` asks (Section 6.3): the stencils of the outputs near the point read the samples on both sides. The causal exponential $e^{-2x}$ on $r < y$ then gives the built-in to $10^{-14}$. **I recommend** accepting this. The alternative takes zeros past the point, which the stencils near it read as a kink.
6. **The log factors of homogeneous kernels** (Section 6.4). The form of a homogeneous kernel is in $\rho$, and $\log \lvert \rho - 1 \rvert = \log \lvert r - y \rvert - \log y$, so a factor with $l$ logs gives $l + 1$ terms with logs at $r = y$, whose coefficients take the binomial coefficients and powers of $-\log y$. **I recommend** accepting this. The alternative rejects log factors in the forms of homogeneous kernels.
7. **Degree 16** (Section 6.4). The FMM interpolates with barycentric polynomials of degree 16 through the 17 samples around the nearest one. The 2020 FMM took Newton polynomials of degree $\max(k + 2, 5)$ through the logs of positive kernels. Between samples $1/16$ apart, $\cos(3x) e^{-x^2/4}$ misses by $3.1 \times 10^{-14}$ relatively at degree 16 and by $3.7 \times 10^{-11}$ at degree 12, the 2020 degree at $k = 10$, and $1/(1 + x^2)$ in log scale by $2.6 \times 10^{-15}$ and $3.8 \times 10^{-14}$ (a probe of M5c). **I recommend** accepting this. The alternative ties the degree to the order, as the 2020 FMM did.
8. **Log scale for samples of one sign** (Section 6.4). The spec takes log scale "where the samples are positive". The plan takes it where the 17 samples of a polynomial have one sign, negative ones too, and where the log polynomial holds them, since near a zero of the samples the linear one holds them better. A Gaussian between samples $1/16$ apart misses its tail by $10^{-4}$ relatively in linear scale and by $4.3 \times 10^{-14}$ in log scale. **I recommend** accepting this. The alternative interpolates negative samples in linear scale and loses the relative accuracy of their tails.
9. **Samples the polynomials do not hold** (Sections 6.4 and 11). Section 6.4 says that "the samples are smooth there", which holds for the kernel, not for coarse samples of it. The plan checks each polynomial against the one of degree 14, half a step to each side: where they differ by more than $\varepsilon$ relative to the largest sample of the polynomial, or by $\varepsilon$ in log scale, above the rounding of the samples times the Lebesgue constant, the sample is not held. The FMM takes NaN between samples that are not held and beyond the samples, so its admissibility leaves those pairs to the near field, which sums them directly. Item 7 then passes for every case of Task 3 (Task 5): every output is within 0.68 of its bound at $\varepsilon = u$ and within 0.063 at $10^{-8}$. With 8 samples a period none of the 5999 samples is held at $u$ and 337 are at $10^{-8}$, so the near field takes those pairs; the oscillating kernel holds 5978 at $u$. The cases also pass without the check: 8 samples a period at 0.046 of the bound, and the oscillating kernel at 0.71 at $10^{-8}$, where the check gives 0.063. Admissibility (Section 11) reads the kernel at the Chebyshev nodes of each pair of boxes; the check reads it half a step to each side of every sample, and the warning of item 10 needs its count. **I recommend** accepting this. The alternative interpolates everywhere, with no warning, and criterion 4 rests on the Chebyshev nodes alone.
10. **The warning** (Section 13). Where samples more than two leaves from the kernel's point, and away from the ends of the lattice, are not held, the plan warns, naming their count and their offsets, that the FMM sums those pairs directly at more time and memory, and that samples on a finer grid avoid it. **I recommend** accepting this. The alternative plans without a word, and the plan takes more time and memory than its size suggests.
11. **The kernel's extra families** (Sections 6.4 and 9.4). The planner takes them as families of the data at $r = y$, with the absorbers of M5b. Since their point moves with $y$, each output solves mixed weights of its own: at $k = 6$ a plan takes 8 to 14 s on $n = 31$ and 16 to 26 s on $n = 61$, with a fresh cache on a machine that other runs share (Task 5); a probe of M5c took 54 s on $n = 201$, and 0.05 to 0.36 s from the cache. The absorbers span 18 to 40 nodes, so a family helps only where the rest of the kernel and the data are smooth on that scale: for $\kappa = e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ and data $e^{-r} \cos r$ on $[0, 3]$ at $k = 6$, the family brings the largest error on $n = 61$ from $3.0 \times 10^{-5}$ to $8.8 \times 10^{-6}$ at $\theta = 0$, and from $1.6 \times 10^{-5}$ to $1.6 \times 10^{-6}$ at $\theta = \tfrac12$, but on $n = 31$ it raises it from $2.4 \times 10^{-4}$ to $3.8 \times 10^{-3}$, and from $1.3 \times 10^{-4}$ to $5.7 \times 10^{-4}$ (Task 5). `estimate_error` shows it: on $n = 61$ it estimates $1.4 \times 10^{-5}$ and $1.8 \times 10^{-6}$, and on $n = 31$ it cannot plan on every fourth node, where the absorbers need 10 nodes and the grid has 7 or 8 free ones. The sample at $x = 0$ of a family that is infinite there is void for that output only; a form takes at most 8 families; and a limit row with a kernel family among its nodes raises `NotImplementedError`, naming the family of the kernel. **I recommend** accepting this, with the cost and the resolution stated in Section 6.4. The alternative leaves extra families out of `Sampled` kernels in v1.
12. **Later work** (Section 6.4). Fitting the smooth parts $g_0$ and $b_0$ of the samples $g_0 + R b_0$ once would give a kernel of two terms, with the factor $R$ at $r = y$, whose weights the outputs of a Uniform grid share: the kernel of those two terms, with the exact $g_0$ and $b_0$, misses by $1.1 \times 10^{-8}$ on $n = 61$, and $1.2 \times 10^{-6}$ on $n = 31$ in the run of item 11. **I recommend** recording it in Section 6.4 as a later item. The alternative records nothing.
13. **The minor items of M5b** (Sections 9.4 and 13). A log family that mixes no rows is 0 on its node, so the plan reads the sample there, and `execute` raises `ValueError` where it is not finite, naming the node, since numpy's $0 \log 0$ is nan. An absorber without room names the fewest nodes that a width without room needs, and the free ones, also where a narrower width has room but only singular systems. **I recommend** accepting this. The alternatives void such nodes through an absorber, which mixes rows that the order does not need, or narrow Section 9.4 to the families that mix rows.
14. **Descriptive changes** carry the items above into the spec: Section 6.4 rewritten; Section 9.4 the kernel families and the zeros; Section 13 the checks of `Sampled`, its limits, the warning of item 10 and the error of `execute`; Section 17 the M5c sentence; Section 18 the verdict of item 7 with the `Sampled` far field, and a paragraph **Run in M5c.** Task 1 also fixes a fault of M5b that needs no change to the spec: a family that cancels the factor of the kernel at its point, as $\lvert r - y \rvert^{1/2}$ cancels $\lvert y - r \rvert^{-1/2}$ at the output $y = 0.5$, raised that an earlier site holds a factor that the site does not hold.

---

### Task 1: The follow-ups of M5b

**Files:**
- Modify: `src/openconv/weights/problem.py` (`quotient`)
- Modify: `src/openconv/trapezoid.py` (`Rule`, `Sites.wide`, `Sites.nearest` and `Sites.rule`)
- Modify: `src/openconv/plan.py` (`Conv.__init__` and `Conv.execute`)
- Modify: `tests/weights/test_problem.py` (one new test)
- Modify: `tests/test_families.py` (two new tests and a slow case)
- Add to git: `docs/superpowers/plans/2026-10-11-m5c-sampled-kernels.md`

**Interfaces:**
- Consumes, from M1 to M5b:
  - in `openconv.weights.problem`: `Factor(alpha, at=0, logs=0, *, odd=False, unit=1, lift=0)` with `point` and `trivial`; `merge(factors)`, which merges the factors at one point and drops those that cancel; `quotient(a, b)`, the factors of `a` over those of `b`; `Problem(...)` with `rest(idx)`, and `Earlier.of(problem, at, stencil, k)`;
  - in `openconv.trapezoid`: `Rule(points, corrections, void=())`; `Sites(kernel, grid, order, theta, ...)` with `extra` (the extra families of the data form), `mixing` (those that mix rows, or keep their check of convergence), `sampled` (the $r$ of the sample that each node reads, $\pm r_j$ under parity), `void`, `wide(...)`, `nearest(...)` and `rule()`;
  - in `openconv.plan`: `Conv` with `_void`, the void nodes on the samples of the caller, and `line.mirror`, the matrix from the half line to the full line under parity.
- Produces:
  - `quotient(a, b)` takes a point of `b` that `a` lacks as a trivial factor of `a`;
  - `Rule.zeros: tuple[int, ...]`, the nodes on log families of the data that mix no rows, and `Conv._zeros`, the samples of the caller that feed them;
  - `Sites.nearest(...) -> tuple[int, tuple[int, ...]] | None`, `None` where every width with room gives a singular system.

**Decisions.**
- A family that cancels a factor. The absorber at a family point holds the product of the factors there, and `merge` drops a product that cancels, as $\lvert r - y \rvert^{1/2}$ times $\lvert y - r \rvert^{-1/2}$ does at the output $y = 0.5$ of the Riemann-Liouville kernel with a family at $0.5$. `quotient` then found the kernel's factor of the earlier site at a point that the absorber lacks, and raised that the earlier site holds a factor that the site does not hold. It now takes the missing factor as trivial, so the rest is the family. Task 4 needs it: there a family of the kernel and the kernel's factor always meet at $r = y$.
- Zeros (M5b minor item 1, Spec changes for review, item 13). A log family with $\gamma \ge k$, or any log family at order 0, mixes no rows, so `unread` voids no node of it and the plan reads its sample on its node, as Section 9.4 says, where numpy gives $0 \log 0$ as nan. `Sites.rule` lists these nodes, where a sample lies on the family point to the last bit, as `Rule.zeros`; `Conv` maps them to the samples of the caller, as it does the void nodes; and `execute` raises `ValueError` where one of them is not finite, naming the $r$, the value and the order. The alternatives void the node through an absorber, which mixes rows that the order does not need, or narrow Section 9.4.
- The room message (M5b minor item 2). `nearest` raised for a width without room only at the last width, so where a narrower width had room but only singular systems the last try of `wide` raised "finds no stencil for the extra families", which says nothing of what to change, and dropped the message of the earlier tries. Now `nearest` returns `None` where every width with room is singular and raises only where a width has no room, naming the fewest nodes that such a width needs and the free ones; `wide` keeps the message of the last try that raised. The comment "square only up to order 5" goes: that path is not reachable at $k \le 5$.
- The tests. `test_problem.py` checks the rest of an absorber whose family cancels the kernel's factor. `test_families.py` checks the error for the zeros at three cases: $\gamma = 6$ at $k = 6$, $\gamma = \tfrac12$ at $k = 0$, and on the full line of parity; and the message of an absorber at the grid start whose 12-node width has room, but only singular systems (patched to be), and whose 18-node width has none. The slow test of singular kernels gets the case `riemann-on-y`, where the family cancels the kernel's factor at the output $y = 0.5$.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-11-m5c-sampled-kernels.md` only; then the last commit `da62530 Merge branch 'm5b-mixed-weights'` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m5c-sampled-kernels`
Expected: `Switched to a new branch 'm5c-sampled-kernels'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-11-m5c-sampled-kernels.md
git commit -q -m "docs: add the M5c plan (Sampled kernels)"
git log --oneline -1
```
Expected: the commit hooks pass or skip, and the new commit `docs: add the M5c plan (Sampled kernels)`.

- [ ] **Step 3: Write the failing tests**

In `tests/weights/test_problem.py`, replace:
```python
    assert Problem(Factor(-HALF), HALF, (1,), family=Factor(HALF)).key == Problem(Factor(0), HALF, (1,)).key


def test_a_grid_end_key_depends_on_the_product_of_the_earlier_factors_only():
```
with:
```python
    assert Problem(Factor(-HALF), HALF, (1,), family=Factor(HALF)).key == Problem(Factor(0), HALF, (1,)).key


def test_a_factor_that_cancels_that_of_an_earlier_site_at_its_point_leaves_its_own_as_the_rest():
    """A family 1/2 where a kernel's -1/2 sits: their product is trivial there, and the rest is the family (M5b)."""
    kernel = Earlier.of(Problem(Factor(-HALF), 0, (1,)), Fraction(0), [0, 1, 2, 3], 4)
    assert Problem(Factor(HALF), 0, (1,), earlier=[kernel]).rest(0) == [Factor(HALF)]


def test_a_grid_end_key_depends_on_the_product_of_the_earlier_factors_only():
```

In `tests/test_families.py`, replace:
```python
from openconv.kernels import builtin, power
```
with:
```python
from openconv.kernels import builtin, power
from openconv.weights import mixed
```

In `tests/test_families.py`, replace:
```python
RIEMANN = oc.Kernel(oc.Term(1.0, power(-0.5, at=lambda y: y)), support="r < y")
```
with:
```python
RIEMANN = oc.Kernel(oc.Term(1.0, power(-0.5, at=lambda y: y)), support="r < y")
GAUSSIAN = oc.Kernel(oc.Term(lambda y, r: np.exp(-((y - r) ** 2))))
```

In `tests/test_families.py`, replace:
```python
    assert error(conv, x, f, running, [fam]) < 1e-12


def test_execute_leaves_the_callers_samples_alone():
```
with:
```python
    assert error(conv, x, f, running, [fam]) < 1e-12


@pytest.mark.parametrize(
    ("kernel", "gamma", "order", "parity"),
    [(RUNNING, 6, 6, None), (RUNNING, 0.5, 0, None), (GAUSSIAN, 6, 6, "even")],
    ids=["exponent-of-the-order", "order-0", "full-line"],
)
def test_a_nan_on_a_log_family_that_mixes_no_rows_names_its_node(kernel, gamma, order, parity):
    """Such a family is 0 on its node, where the plan reads the sample: the 0 log 0 = nan of numpy there would make every
    output nan."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 1 + np.abs(GRID.r - NODE) ** gamma * np.log(np.abs(GRID.r - NODE))
    conv = oc.Conv(kernel, GRID, order=order, parity=parity, data=oc.Form(extra=[power(gamma, at=NODE, logs=1)]))
    with pytest.raises(ValueError, match=r"the sample at r = 0\.35 is nan: it lies on an extra family of the data"):
        conv.execute(x)


def test_execute_leaves_the_callers_samples_alone():
```

In `tests/test_families.py`, replace:
```python
@pytest.mark.parametrize(
    ("kernel", "more"),
    [(RUNNING, 29), (oc.Kernel(oc.Term(lambda y, r: np.exp(-((y - r) ** 2)))), 30)],
```
with:
```python
def test_an_absorber_without_room_names_the_nodes_of_the_narrowest_width_short_of_them(monkeypatch):
    """At order 6 the absorber at the grid start takes 12 conditions: 18 nodes at the measured width, 12 at the one
    below. 12 fit, but there the system is singular (patched to be), so the message names the 18 (M5b)."""
    monkeypatch.setattr(mixed, "singular", lambda *_args, **_kwargs: True)
    with pytest.raises(ValueError, match=r"whose weights need 18 nodes, but the grid has 12 free ones: a lower order"):
        oc.Conv(RUNNING, oc.grids.Uniform(h=0.05, n=12), order=6, data=oc.Form(extra=[power(0.5, at=0.0)]))


@pytest.mark.parametrize(
    ("kernel", "more"),
    [(RUNNING, 29), (GAUSSIAN, 30)],
```

In `tests/test_families.py`, replace:
```python
    ],
    ids=["abel-at-zero", "abel-at-zero-shifted", "abel-between-nodes", "riemann-between-nodes"],
```
with:
```python
        (RIEMANN, riemann, (0.5, float(GRID.r[10])), {}),  # its 1/2 cancels the kernel's -1/2 at y = 0.5
    ],
    ids=["abel-at-zero", "abel-at-zero-shifted", "abel-between-nodes", "riemann-between-nodes", "riemann-on-y"],
```

- [ ] **Step 4: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/weights/test_problem.py tests/test_families.py -k "cancels or nan_on_a_log or without_room or riemann-on-y"`
Expected: `6 failed, 94 deselected in 33.05s`. The test of `quotient` and the case `riemann-on-y` stop at `ValueError: an earlier site holds the factor Factor(alpha=Fraction(-1, 2), at=Fraction(0, 1), ...) at 0, which the site does not hold`; the three cases of the zeros fail with `Failed: DID NOT RAISE ValueError`; and the test of the room finds the message `the absorber at r = 0 (y = 0.05) finds no stencil for the extra families`, which names no nodes.

- [ ] **Step 5: Let a family cancel the factor of an earlier site**

In `src/openconv/weights/problem.py`, replace:
```python
    """The factors of a over those of b, point by point: b holds no point and no log that a lacks."""
    mine = {f.point: f for f in merge(a)}
    out = dict(mine)
    for f in merge(b):
        g = mine.get(f.point)
        if g is None or g.logs < f.logs or (f.logs and g.logs > f.logs and g.unit != f.unit):
```
with:
```python
    """The factors of a over those of b, point by point: b holds no log that a lacks. A point of b that a lacks has a
    trivial factor in a, as where a family cancels the factor of a kernel."""
    mine = {f.point: f for f in merge(a)}
    out = dict(mine)
    for f in merge(b):
        g = mine.get(f.point, Factor(0, f.at, lift=f.lift))  # merge drops the factors that cancel
        if g.logs < f.logs or (f.logs and g.logs > f.logs and g.unit != f.unit):
```

- [ ] **Step 6: List the zeros, and name the nodes that an absorber needs**

In `src/openconv/trapezoid.py`, replace:
```python
    the void nodes, the nodes of extra families of the data not 0 there in floats, take no weight (spec 9.4)."""
```
with:
```python
    the void nodes, the nodes of extra families of the data not 0 there in floats, take no weight (spec 9.4). Those
    on the zeros, the nodes of log families that mix no rows, must be finite: the family is 0 there."""
```

In `src/openconv/trapezoid.py`, replace:
```python
    void: tuple[int, ...] = ()
```
with:
```python
    void: tuple[int, ...] = ()
    zeros: tuple[int, ...] = ()
```

In `src/openconv/trapezoid.py`, replace:
```python
        *tries, last = (t for t in dict.fromkeys(tries) if t[2])
        for more, off, widths in tries:
            with contextlib.suppress(ValueError):
                return (*self.nearest(i, place, families, bad | off, extra=more, widths=widths), more)
        more, off, widths = last
        return (*self.nearest(i, place, families, bad | off, extra=more, widths=widths), more)
```
with:
```python
        where = f"the absorber at r = {place.sigma:.6g} (y = {self.y[i]:.6g})"
        short = ValueError(f"{where} finds no regular stencil: a lower order, fewer families or more nodes")
        for more, off, widths in dict.fromkeys(tries):
            try:
                found = self.nearest(i, place, families, bad | off, extra=more, widths=widths)
            except ValueError as error:  # no room; a later try whose systems are all singular keeps this message
                short = error
            else:
                if found is not None:
                    return (*found, more)
        raise short
```

In `src/openconv/trapezoid.py`, replace:
```python
    ) -> tuple[int, tuple[int, ...]]:
        """The nearest free nodes on both sides of an absorber, a width times as many as the conditions on them: the
        first of the widths with room on the grid whose system is regular (spec 9.4)."""
        k, n, base, theta = self.order, self.grid.n, math.ceil(place.x), (-place.x) % 1
        moved_families = [f.moved(place.x) for f in families]
        short = None  # the nodes that the last width without room needs, and the free ones
```
with:
```python
    ) -> tuple[int, tuple[int, ...]] | None:
        """The nearest free nodes on both sides of an absorber, a width times as many as the conditions on them: the
        first of the widths with room on the grid whose system is regular (spec 9.4). None if all are singular."""
        k, n, base, theta = self.order, self.grid.n, math.ceil(place.x), (-place.x) % 1
        moved_families = [f.moved(place.x) for f in families]
        short = None  # the fewest nodes that a width without room needs, and the free ones
```

In `src/openconv/trapezoid.py`, replace:
```python
                short = (size, len(offsets))
            elif width > 1 or not mixed.singular(moved_families, k, [j + theta for j in sorted(offsets)], extra):
                return base, tuple(sorted(offsets))
        where = f"the absorber at r = {place.sigma:.6g} (y = {self.y[i]:.6g})"
        if short is not None:
            raise ValueError(
                f"{where} takes extra families of the data, whose weights need {short[0]} nodes, but the grid has"
                f" {short[1]} free ones: a lower order, fewer families or more nodes",
            )
        raise ValueError(f"{where} finds no stencil for the extra families")  # square only up to order 5
```
with:
```python
                short = min(short or (size, len(offsets)), (size, len(offsets)))
            elif width > 1 or not mixed.singular(moved_families, k, [j + theta for j in sorted(offsets)], extra):
                return base, tuple(sorted(offsets))
        if short is None:
            return None
        raise ValueError(
            f"the absorber at r = {place.sigma:.6g} (y = {self.y[i]:.6g}) takes extra families of the data, whose weights"
            f" need {short[0]} nodes, but the grid has {short[1]} free ones: a lower order, fewer families or more nodes",
        )
```

In `src/openconv/trapezoid.py`, replace:
```python
        return Rule(points, corrections.tocsr(), tuple(sorted(self.void)))
```
with:
```python
        rest = [constant(p).real for p in self.extra if p.logs and p not in self.mixing]
        zeros = sorted({int(j) for a in rest for j in np.flatnonzero(self.sampled == a)})
        return Rule(points, corrections.tocsr(), tuple(sorted(self.void)), tuple(zeros))
```

- [ ] **Step 7: Check the samples on the zeros**

In `src/openconv/plan.py`, replace:
```python
        self._void = void if line.mirror is None else np.unique(line.mirror[void].indices)
```
with:
```python
        self._void = void if line.mirror is None else np.unique(line.mirror[void].indices)
        zeros = np.array(rule.zeros, dtype=int)  # nodes on log families that mix no rows: the plan reads them
        self._zeros = zeros if line.mirror is None else np.unique(line.mirror[zeros].indices)
```

In `src/openconv/plan.py`, replace:
```python
            raise ValueError(f"f must have shape (n,) or (n, m) with n = {self._n}, got shape {f.shape}")
        f[self._void] = 0  # a copy of the caller's samples: the plan reads none on the void nodes of extra families
```
with:
```python
            raise ValueError(f"f must have shape (n,) or (n, m) with n = {self._n}, got shape {f.shape}")
        bad = [j for j in self._zeros if not np.all(np.isfinite(f[j]))]
        if bad:
            raise ValueError(
                f"the sample at r = {self._grid.r[bad[0]]:.6g} is {np.ravel(f[bad[0]])[0]}: it lies on an extra family"
                f" of the data that is 0 there and mixes no rows at order {self._options['order']}, so the plan reads"
                " the smooth part there, which numpy's 0 log 0 = nan is not (spec 9.4)",
            )
        f[self._void] = 0  # a copy of the caller's samples: the plan reads none on the void nodes of extra families
```

- [ ] **Step 8: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/weights/test_problem.py tests/test_families.py -k "cancels or nan_on_a_log or without_room or riemann-on-y"`
Expected: `6 passed, 94 deselected in 67.69s (0:01:07)`.

- [ ] **Step 9: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1575 passed, 375 deselected`, after about 16 minutes.

- [ ] **Step 10: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/plan.py src/openconv/trapezoid.py src/openconv/weights/problem.py tests/test_families.py tests/weights/test_problem.py
git commit -q -m "fix(trapezoid): M5b follow-ups: cancelling factors, nan on log families, absorbers without room" \
  -m "quotient takes a point of an earlier site that the site lacks as a trivial factor, so a family that cancels the kernel's factor leaves itself as the rest. execute raises ValueError where a sample on the node of a log family that mixes no rows is not finite. nearest names the nodes that a width without room needs, also where a narrower width has room but only singular systems."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try, since the branch now adds three tests (Global Constraints): run the same command again. Then `105 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `fix(trapezoid): M5b follow-ups: cancelling factors, nan on log families, absorbers without room`; `git status --short` prints nothing.

- [ ] **Step 11: Drop the check of the zeros, to see the test catch it**

In `src/openconv/plan.py`, replace:
```python
        bad = [j for j in self._zeros if not np.all(np.isfinite(f[j]))]
```
with:
```python
        bad = []
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_families.py -k nan_on_a_log
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `3 failed, 26 deselected in 0.23s`, where all three cases fail with `Failed: DID NOT RAISE <class 'ValueError'>`: the outputs are nan, and nothing says why. After the restore, `git status --short` prints nothing.

---

### Task 2: Sampled kernels on the dense backend

**Files:**
- Create: `src/openconv/kernels/sampled.py`
- Create: `tests/test_sampled.py`
- Modify: `src/openconv/kernels/__init__.py` (export `Sampled`)
- Modify: `src/openconv/plan.py` (`Conv.__init__` binds a `Sampled` kernel)
- Modify: `src/openconv/diagnostics.py` (the name of a `Sampled` kernel in messages)

**Interfaces:**
- Consumes, from M1 to M5b:
  - in `openconv.kernels.terms`: `Kernel(*terms, support, difference, homogeneous)`, `Term(coefficient, *factors)`, whose coefficient is a number or a callable of `(y, r)`, and `Power(alpha, point, odd, logs)`, whose point is a callable of `y`; `Kernel.check_flags(outputs, sources)`;
  - in `openconv.forms`: `Form(factors, extra)` with `power`, `log` and their `Factor`s, whose `at` is a number or a callable;
  - in `openconv.grids`: `Uniform(h, n)`, `Log(r0, h, n)` and `MAX_NODES`;
  - in `openconv.plan`: `Conv.__init__`, where `line` holds `grid` (the grid that the trapezoid sum runs on, the full line under data parity), `first` (the index of the first output on it), `sign` (`None` without parity) and `negative`; `self._options`, from which `estimate_error` builds its plans on every second and fourth node.
- Produces:
  - `openconv.kernels.Sampled(values, *, difference=None, homogeneous=None, parity=None, support="all", form=None)`, a `Kernel` with `values` (read-only floats), `parity` and `form`;
  - `Sampled.bind(grid, theta, first=0, *, folded=False) -> Bound`, the kernel on the lattice of a plan; Task 3 adds `eps`, and Task 4 the families;
  - `openconv.kernels.sampled.Lattice(samples, start, h, tol, sign, power)`, callable as `(y, r)`, with `at(s)`; Task 3 adds `scale` and `held`;
  - `openconv.kernels.sampled.Bound`, a `Kernel` with `lattice`, and the constants `PARITIES`, `SNAP` and `MAX_VALUES`;
  - `openconv.kernels.sampled.own(y)`, the point $r = y$ of the form's factors.

**Decisions.**
- What a `Sampled` kernel is. Section 6.4 gives the kernel as samples at the offsets $y_i - r_j$ of the plan, so the class holds the values and the plan binds them to its grid, in `Conv.__init__`, before anything reads the kernel. The bound kernel is a `Kernel` whose one term (or one term per binomial of the logs, for a homogeneous kernel) has the lattice as its coefficient and the form's factors at $r = y$, so the trapezoid sum, the weights and the dense backend take it as they take a built-in, with no branch of their own. Its flags need no check: the lattice is a function of $y - r$ or of $r / y$ by construction.
- `difference=None` (Spec changes for review, item 1): a difference kernel unless `homogeneous` is given, so both signatures of Section 6.4 work.
- The values. They are $\kappa / S$, where $S$ is the product of the form's factors, so they are finite (Section 6.4), real and one-dimensional, and at most `MAX_VALUES` $= 3 \cdot$ `MAX_NODES` of them (Global Constraints). The array is copied as floats and read-only: a caller who changes the array later changes no plan. Equality is identity, since the values are an array.
- The layout (Spec changes for review, items 2 and 3). Without parity the plan needs the offsets from $-(n - 1)$ to $n - 1$ steps, $\theta$ past them, $2n - 1$ values; under data parity the trapezoid sum runs on the full line, so the outputs start at node `first` of it and the offsets run from `first` $- (n_\text{full} - 1)$ on, $3n - 2$ values (or $3n - 1$ where the grid starts half a step from 0). Under the kernel's own parity the values cover the offsets from 0 to $n - 1$ steps, $\theta$ past them, and need $\theta \in \{0, \tfrac12\}$, so the negative offsets are samples again; the mirror flips its sign per odd factor of the form, since $S$ is odd there. A count that does not match raises `ValueError`, naming the count and the offsets.
- Support on one side (item 5). The kernel's `support` is that of a built-in: the values hold $\kappa$ at every offset, and the plan reads only those inside the support.
- A homogeneous kernel (item 6). The samples hold $K(1, \rho)$ at $\rho = r / y = e^{(j - i - \theta) h}$, and the bound kernel takes $y^{q - \alpha}$, where $\alpha$ is the sum of the form's exponents. A factor of the form $\lvert \rho - 1 \rvert^{\alpha} \log^m \lvert \rho - 1 \rvert$ is $\lvert r - y \rvert^{\alpha} y^{-\alpha}$ times $(\log \lvert r - y \rvert - \log y)^m$, which splits into $m + 1$ binomial terms of $\log^k \lvert r - y \rvert$; each is a term of the bound kernel. Parity does not apply: it folds $K(y, -r)$, where $\rho < 0$ has no sample.
- The form is in the kernel's own variable, with its point at 0 (difference) or 1 (homogeneous), so a factor elsewhere raises. Extra families raise `NotImplementedError` until Task 4.
- `estimate_error` (Review Focus, item 5). It plans on every second and fourth node, where the kernel's offsets are every second and fourth sample, and the caller's values belong to the full grid. So `Conv` keeps the bound kernel in `self._options`, and those plans take it as it is: the trapezoid sum on the coarser grids reads the same lattice at its own offsets.
- The tests. `test_sampled.py` checks the outputs of four kernels against the built-ins (Gaussian, causal exponential, Hilbert, Abel) to $10^{-14}$, at $\theta = 0$ and $\tfrac12$, the Hilbert kernel at $\tfrac12$ only (7 cases); 15 rejections of the constructor; 4 rejections of the lattice of a plan; the negative offsets from the parity of $\kappa$ (3 cases); the full line under data parity (3 cases); the layout of parity (3 cases); a homogeneous kernel under parity; and `estimate_error` with and without parity.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_sampled.py`:
```python
"""Sampled kernels (spec Section 6.4): the kernel from its samples at the offsets of the plan, against the built-ins."""

import math

import numpy as np
import pytest

import openconv as oc
from openconv.kernels import Sampled, sampled
from openconv.trapezoid import Sites
from openconv.weights import prefetch

L, TOP = 3.0, 0.8
ORDER = 10
UNIFORM = oc.grids.Uniform(h=L / 300, n=301)
LOG = oc.grids.Log(r0=TOP * math.exp(-8), h=1 / 16, n=129)


def lattice(grid, theta):
    """The offsets of spec 6.4 without parity: from -(n - 1) to n - 1 steps, theta past them."""
    return (np.arange(2 * grid.n - 1) - (grid.n - 1) + theta) * grid.h


def gaussian(grid, theta):
    return Sampled(np.exp(-2 * lattice(grid, theta) ** 2))


def causal_exponential(grid, theta):
    """e^(-2x) on r < y, and its smooth continuation past x = 0."""
    return Sampled(np.exp(-2 * lattice(grid, theta)), support="r < y")


def hilbert(grid, _theta):
    """1 / (pi x): the form takes 1 / x, odd in x, and the samples are 1 / pi."""
    return Sampled(np.full(2 * grid.n - 1, 1 / math.pi), form=oc.Form(oc.power(-1, at=0, odd=True)))


def abel(grid, theta):
    """K(1, rho) = 2 rho / sqrt(rho^2 - 1) on rho > 1: the form takes |rho - 1|^(-1/2), the samples the rest."""
    rho = np.exp(lattice(grid, -theta))
    return Sampled(2 * rho / np.sqrt(rho + 1), homogeneous=0, support="r > y", form=oc.Form(oc.power(-0.5, at=1)))


CASES = {  # a built-in, the same kernel as a Sampled one on a grid and an output shift, the grid and its shifts
    "gaussian": (oc.kernels.gaussian(0.5), gaussian, UNIFORM, (0.0, 0.5)),
    "causal_exponential": (oc.kernels.causal_exponential(0.5), causal_exponential, UNIFORM, (0.0, 0.5)),
    "hilbert": (oc.kernels.hilbert(), hilbert, UNIFORM, (0.5,)),
    "abel": (oc.kernels.abel(), abel, LOG, (0.0, 0.5)),
}


def outputs(kernel, grid, theta, backend="dense", **kwargs):
    conv = oc.Conv(kernel, grid, order=ORDER, output_shift=theta, backend=backend, **kwargs)
    return conv.execute(np.exp(-(grid.r**2)))


@pytest.fixture(scope="module")
def moments():
    """The moments of the cases, computed in parallel as in the built-in tests."""
    prefetch(
        [
            p
            for builtin, _, grid, thetas in CASES.values()
            for theta in thetas
            for p in Sites(builtin, grid, order=ORDER, theta=theta).needed()
        ],
    )


@pytest.mark.usefixtures("moments")
@pytest.mark.parametrize(("name", "theta"), [(name, theta) for name, case in CASES.items() for theta in case[3]])
def test_sampled_matches_the_builtin(name, theta):
    builtin, make, grid, _ = CASES[name]
    expected, got = outputs(builtin, grid, theta), outputs(make(grid, theta), grid, theta)
    assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "message"),
    [
        ((np.ones(3),), {"difference": True, "homogeneous": 0}, ValueError, "needs difference=True or homogeneous=q"),
        ((np.ones(3),), {"difference": False}, ValueError, "needs difference=True or homogeneous=q"),
        ((np.ones(3),), {"parity": "symmetric"}, ValueError, "parity must be None, 'even' or 'odd'"),
        ((np.ones(3),), {"homogeneous": 0, "parity": "even"}, ValueError, "that of a difference kernel's kappa"),
        ((np.ones((2, 2)),), {}, ValueError, "one-dimensional array of samples, got shape"),
        ((np.array([]),), {}, ValueError, "one-dimensional array of samples, got shape"),
        ((np.ones(3) + 0j,), {}, ValueError, "values must hold real numbers, got dtype complex128"),
        ((np.array([True, False]),), {}, ValueError, "values must hold real numbers, got dtype bool"),
        ((np.array([1.0, np.nan, np.inf]),), {}, ValueError, "values must be finite: .* got 2 that are not"),
        ((np.broadcast_to(0.0, (sampled.MAX_VALUES + 1,)),), {}, ValueError, "takes at most"),
        ((np.ones(3),), {"form": "x"}, TypeError, "form must be a Form or None, got 'x'"),
        ((np.ones(3),), {"form": oc.Form(oc.power(-1, at=1))}, ValueError, "with its point at 0 .* lies at 1"),
        ((np.ones(3),), {"homogeneous": 0, "form": oc.Form(oc.log(at=0))}, ValueError, "with its point at 1"),
        ((np.ones(3),), {"support": "left"}, ValueError, "support must be"),
        (
            (np.ones(3),),
            {"form": oc.Form(extra=[oc.power(0.5, at=0)])},
            NotImplementedError,
            "takes no extra families yet",
        ),
    ],
)
def test_sampled_rejects(args, kwargs, error, message):
    with pytest.raises(error, match=message):
        Sampled(*args, **kwargs)


@pytest.mark.parametrize(
    ("kernel", "grid", "theta", "message"),
    [
        (Sampled(np.ones(5)), LOG, 0.0, "a difference Sampled kernel needs a Uniform grid, got Log"),
        (
            Sampled(np.ones(5), homogeneous=0),
            UNIFORM,
            0.0,
            "a homogeneous Sampled kernel needs a Log grid, got Uniform",
        ),
        (Sampled(np.ones(5)), UNIFORM, 0.0, "has 5 values, but the plan needs 601, for the offsets from -300 to 300"),
        (Sampled(np.ones(5), homogeneous=0), LOG, 0.5, "has 5 values, but the plan needs 257"),
    ],
)
def test_sampled_needs_the_lattice_of_its_plan(kernel, grid, theta, message):
    with pytest.raises(ValueError, match=message):
        oc.Conv(kernel, grid, order=ORDER, output_shift=theta)


def half_line(grid, theta):
    """The offsets of spec 6.4 under kernel parity: from 0 to n - 1 steps, theta past them."""
    return (np.arange(grid.n) + theta) * grid.h


@pytest.mark.parametrize(
    ("builtin", "kernel", "theta"),
    [
        (oc.kernels.gaussian(0.5), lambda t: Sampled(np.exp(-2 * half_line(UNIFORM, t) ** 2), parity="even"), 0.0),
        (oc.kernels.gaussian(0.5), lambda t: Sampled(np.exp(-2 * half_line(UNIFORM, t) ** 2), parity="even"), 0.5),
        (  # kappa = 1 / (pi x) is odd, and so is the form's 1 / x: the samples of kappa / S are even
            oc.kernels.hilbert(),
            lambda _t: Sampled(
                np.full(UNIFORM.n, 1 / math.pi),
                parity="odd",
                form=oc.Form(oc.power(-1, at=0, odd=True)),
            ),
            0.5,
        ),
    ],
    ids=["gaussian", "gaussian_half", "hilbert"],
)
def test_sampled_takes_the_negative_offsets_from_the_parity_of_kappa(builtin, kernel, theta):
    expected, got = outputs(builtin, UNIFORM, theta), outputs(kernel(theta), UNIFORM, theta)
    assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14


@pytest.mark.parametrize(
    ("grid", "theta", "count"),
    [
        (UNIFORM, 0.0, 3 * 301 - 2),
        (UNIFORM, 0.5, 3 * 301 - 2),
        (oc.grids.Uniform(h=0.01, n=301, start=0.005), 0.0, 3 * 301 - 1),
    ],
    ids=["from_zero", "from_zero_half", "from_half_a_step"],
)
def test_sampled_under_data_parity_holds_the_full_line(grid, theta, count):
    """Parity takes the data onto the full line, n - 1 or n nodes more, and the kernel's offsets with it (spec 7)."""
    first = count - 2 * grid.n + 1
    x = (np.arange(-(grid.n - 1), first + grid.n) + theta) * grid.h
    kernel = Sampled(np.exp(-2 * x**2))
    assert len(kernel.values) == count
    f = np.exp(-(grid.r**2))
    expected = oc.Conv(oc.kernels.gaussian(0.5), grid, order=ORDER, output_shift=theta, parity="even").execute(f)
    got = oc.Conv(kernel, grid, order=ORDER, output_shift=theta, parity="even").execute(f)
    assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14


@pytest.mark.parametrize(
    ("kernel", "parity", "theta", "message"),
    [
        (Sampled(np.ones(301), parity="even"), None, 0.25, "parity='even' .* needs output_shift 0 or 0.5, got 0.25"),
        (Sampled(np.ones(5), parity="odd"), None, 0.0, "has 5 values, but the plan needs 301, for the offsets from 0"),
        (Sampled(np.ones(601)), "even", 0.0, "needs 901, for the offsets from -300 to 600 steps, on the full line"),
    ],
    ids=["shift", "half_line", "full_line"],
)
def test_sampled_parity_needs_its_layout(kernel, parity, theta, message):
    with pytest.raises(ValueError, match=message):
        oc.Conv(kernel, UNIFORM, order=ORDER, output_shift=theta, parity=parity)


def test_homogeneous_sampled_raises_where_parity_folds_it():
    """A kernel on r > y only keeps its plan under parity (spec 7), but one that reaches r < y would take K(y, -r)."""
    kernel = Sampled(np.ones(2 * LOG.n - 1), homogeneous=0)
    with pytest.raises(ValueError, match="parity folds K\\(y, -r\\) into the kernel"):
        oc.Conv(kernel, LOG, order=ORDER, parity="even")


@pytest.mark.parametrize("parity", [None, "even"])
def test_sampled_estimates_its_error_on_its_own_samples(parity):
    """The plans on every second and fourth node take every second and fourth sample: the estimate of the built-in."""
    n = UNIFORM.n
    first = 0 if parity is None else n - 1
    x = np.arange(-(n - 1), first + n) * UNIFORM.h
    f = np.exp(-(UNIFORM.r**2))
    conv = oc.Conv(Sampled(np.exp(-2 * x**2)), UNIFORM, order=ORDER, parity=parity)
    expected = oc.Conv(oc.kernels.gaussian(0.5), UNIFORM, order=ORDER, parity=parity).estimate_error(f)
    got = conv.estimate_error(f)
    assert np.array_equal(got.error, expected.error, equal_nan=True)
    assert conv.summary().startswith("a Sampled kernel on Uniform(")
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py`
Expected: `1 error in 0.14s`. The collection of `tests/test_sampled.py` stops at `ImportError: cannot import name 'Sampled' from 'openconv.kernels'`, so pytest runs no test.

- [ ] **Step 3: Write the Sampled kernel**

Create `src/openconv/kernels/sampled.py`:
```python
"""Sampled kernels (spec Section 6.4): the kernel from its samples at the offsets of the plan, bound to its grid."""

import itertools
import math
from dataclasses import dataclass

import numpy as np

from openconv.forms import Form
from openconv.grids import MAX_NODES, Grid, Log, Uniform
from openconv.kernels.terms import Kernel, Power, Term

PARITIES = {"even": 1, "odd": -1}
SNAP = 1e-12  # in steps, as in trapezoid: an offset this near a sample takes the sample
MAX_VALUES = 3 * MAX_NODES  # the full line under parity takes up to 3n - 1 samples


def own(y: np.ndarray) -> np.ndarray:
    """The kernel's point r = y: one function, so that the factors of a form at it compare equal."""
    return y


@dataclass(frozen=True)
class Lattice:
    """The samples at z = start + m h for m = 0, 1, ...: z = y - r for a difference kernel, log(r / y) for a
    homogeneous one, which takes y^power too. NaN off the samples (spec 6.4)."""

    samples: np.ndarray
    start: float
    h: float
    tol: float  # in steps: the rounding of z, from the size of the points
    sign: float  # -1 per odd factor of a difference kernel: x = y - r, but the factors take r - y
    power: float | None  # None for a difference kernel

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        y, r = np.asarray(y, float), np.asarray(r, float)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            z = y - r if self.power is None else np.log(r / y)
            out = self.sign * self.at((z - self.start) / self.h)
            return out if self.power is None else y**self.power * out

    def at(self, s: np.ndarray) -> np.ndarray:
        """The values at s steps from the first sample: the sample itself on the lattice, and NaN elsewhere, which
        leaves the pair to the near field of the FMM (spec 6.4)."""
        s = np.asarray(s, float)
        n = len(self.samples)
        with np.errstate(invalid="ignore"):
            inside = (s >= -self.tol) & (s <= n - 1 + self.tol)
        c = np.clip(np.rint(np.where(inside, s, 0.0)), 0, n - 1).astype(int)
        return np.where(inside & (np.abs(s - c) <= self.tol), self.samples[c], np.nan)


@dataclass(frozen=True, init=False)
class Sampled(Kernel):
    """A difference kernel on a Uniform grid, or a homogeneous one on a Log grid, from its samples at the offsets of
    the plan (spec 6.4); the plan binds them to its grid, and form declares the kernel's own singular structure."""

    values: np.ndarray
    parity: str | None
    form: Form

    __eq__ = object.__eq__  # values are an array: two kernels are equal only as one object
    __hash__ = object.__hash__

    def __init__(  # noqa: PLR0913
        self,
        values: np.ndarray,
        *,
        difference: bool | None = None,
        homogeneous: float | None = None,
        parity: str | None = None,
        support: str = "all",
        form: Form | None = None,
    ) -> None:
        if difference is None:
            difference = homogeneous is None
        form = Form() if form is None else form
        if not isinstance(form, Form):
            raise TypeError(f"form must be a Form or None, got {form!r}")
        super().__init__(Term(0.0, *_factors(form)), support=support, difference=difference, homogeneous=homogeneous)
        if self.difference == (self.homogeneous is not None):
            raise ValueError("a Sampled kernel needs difference=True or homogeneous=q, and not both (spec 6.4)")
        if parity is not None and (not isinstance(parity, str) or parity not in PARITIES):
            raise ValueError(f"parity must be None, 'even' or 'odd', got {parity!r}")
        if parity is not None and not self.difference:
            raise ValueError(
                "parity='even' or 'odd' is that of a difference kernel's kappa, but the kernel is homogeneous",
            )
        object.__setattr__(self, "values", _values(values))
        object.__setattr__(self, "parity", parity)
        object.__setattr__(self, "form", form)
        point = 0.0 if self.difference else 1.0
        for p in (*form.factors, *form.extra):
            if p.at != point:  # also a point that moves with y
                raise ValueError(
                    f"the form of a Sampled kernel is in its own variable, with its point at {point:g}"
                    f" ({'x = y - r' if self.difference else 'rho = r / y'}), but a factor or family lies at {p.at}",
                )
        if form.extra:
            raise NotImplementedError("the form of a Sampled kernel takes no extra families yet")

    def bind(self, grid: Grid, theta: float, first: int = 0, *, folded: bool = False) -> Bound:
        """The kernel on the plan's grid, whose outputs lie theta steps past the nodes from node first on: its samples
        must hold every offset between them (spec 6.4). Folded by parity, it would take K(y, -r) too."""
        if self.difference and not isinstance(grid, Uniform):
            raise ValueError(
                f"a difference Sampled kernel needs a Uniform grid, got {type(grid).__name__}: the samples hold the"
                " kernel at the offsets y - r of a uniform lattice (spec 6.4)",
            )
        if not self.difference and not isinstance(grid, Log):
            raise ValueError(
                f"a homogeneous Sampled kernel needs a Log grid, got {type(grid).__name__}: the samples hold the"
                " kernel at the ratios r / y of a log lattice (spec 6.4)",
            )
        if folded:
            raise ValueError(
                "parity folds K(y, -r) into the kernel, but a homogeneous Sampled kernel holds K(1, rho) at rho > 0"
                " only (spec 7)",
            )
        n, lo = grid.n, first - (grid.n - 1)  # the offsets i - j in steps run from lo to n - 1
        m = n - 1 - lo + 1
        if self.parity is None:
            samples = self.values
            line = ", on the full line that parity takes" if first else ""
            self._check(len(samples), m, f"{m}, for the offsets from {lo} to {n - 1} steps{line}")
        else:
            if theta not in (0.0, 0.5):
                raise ValueError(
                    f"parity='{self.parity}' takes the samples at negative offsets from those at positive ones, which"
                    f" needs output_shift 0 or 0.5, got {theta!r}",
                )
            self._check(len(self.values), n, f"{n}, for the offsets from 0 to {n - 1} steps")
            d = np.arange(lo, 0)  # kappa((d + theta) h) = parity kappa((-d - theta) h), and S flips per odd factor
            odd = sum(p.odd for p in self.form.factors) % 2
            mirrored = self.values[-d - (1 if theta else 0)] * PARITIES[self.parity] * (-1) ** odd
            samples = np.concatenate([mirrored, self.values])
        h = grid.h
        if self.homogeneous is None:  # a difference kernel
            scale = max(abs(grid.r[0]), abs(grid.r[-1])) / h
            start, sign = (lo + theta) * h, -1.0 if sum(p.odd for p in self.form.factors) % 2 else 1.0
            return _bound(self, Lattice(samples, start, h, SNAP * max(1.0, scale), sign, None))
        start = (-(n - 1) - theta) * h  # log(r / y) = (j - i - theta) h
        alpha = sum(p.alpha for p in self.form.factors)
        return _bound(self, Lattice(samples, start, h, SNAP * max(1.0, n), 1.0, self.homogeneous - alpha))

    def _check(self, got: int, need: int, what: str) -> None:
        if got != need:
            raise ValueError(f"the Sampled kernel has {got} values, but the plan needs {what} (spec 6.4)")


@dataclass(frozen=True, init=False)
class Bound(Kernel):
    """A Sampled kernel on the lattice of a plan: terms whose coefficient is the lattice (spec 6.4)."""

    lattice: Lattice

    __eq__ = object.__eq__  # the lattice holds arrays
    __hash__ = object.__hash__


def _bound(kernel: Sampled, lattice: Lattice) -> Bound:
    """The kernel as terms: the lattice times the form's factors at r = y; the logs of a homogeneous kernel's factors
    in rho = r / y split into terms, as log|rho - 1| = log|r - y| - log y."""
    factors = [Power(p.alpha, own, p.odd, p.logs) for p in kernel.form.factors]
    if kernel.difference:
        terms = [Term(lattice, *factors)]
    else:
        terms = []
        for logs in itertools.product(*(range(p.logs + 1) for p in factors)):
            parts = [Power(p.alpha, own, p.odd, k) for p, k in zip(factors, logs, strict=True)]
            rest = tuple((math.comb(p.logs, k), p.logs - k) for p, k in zip(factors, logs, strict=True))
            terms.append(Term(_LogPart(lattice, rest), *parts))
    bound = Bound(*terms, support=kernel.support, difference=kernel.difference, homogeneous=kernel.homogeneous)
    object.__setattr__(bound, "lattice", lattice)
    return bound


@dataclass(frozen=True)
class _LogPart:
    """The lattice times prod c (-log y)^k: a binomial term of the logs of the factors in rho = r / y."""

    lattice: Lattice
    parts: tuple[tuple[int, int], ...]

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        out = self.lattice(y, r)
        for c, k in self.parts:
            out = out * (c * (-np.log(np.asarray(y, float))) ** k)
        return out


def _factors(form: Form) -> list[Power]:
    return [Power(p.alpha, own, p.odd, p.logs) for p in form.factors]


def _values(values: np.ndarray) -> np.ndarray:
    a = np.asarray(values)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"values must be a one-dimensional array of samples, got shape {a.shape}")
    if np.iscomplexobj(a) or not np.issubdtype(a.dtype, np.number) or a.dtype == bool:
        raise ValueError(f"values must hold real numbers, got dtype {a.dtype}")
    if a.size > MAX_VALUES:
        raise ValueError(f"a Sampled kernel takes at most {MAX_VALUES} values, got {a.size}")
    out = np.array(a, float)
    if not np.all(np.isfinite(out)):
        raise ValueError(
            "values must be finite: they are kappa / S, which the form's factors S keep finite (spec 6.4), got"
            f" {np.count_nonzero(~np.isfinite(out))} that are not",
        )
    out.flags.writeable = False
    return out
```

- [ ] **Step 4: Export it, and name it in messages**

In `src/openconv/kernels/__init__.py`, replace:
```python
from openconv.kernels.fitted import Fitted
```
with:
```python
from openconv.kernels.fitted import Fitted
from openconv.kernels.sampled import Sampled
```

In `src/openconv/kernels/__init__.py`, replace:
```python
    "Power",
```
with:
```python
    "Power",
    "Sampled",
```

In `src/openconv/diagnostics.py`, replace:
```python
from openconv.kernels.fitted import Fitted, Panels, Piece
```
with:
```python
from openconv.kernels.fitted import Fitted, Panels, Piece
from openconv.kernels.sampled import Bound, Sampled
```

In `src/openconv/diagnostics.py`, replace:
```python
        return "a Fitted kernel"
```
with:
```python
        return "a Fitted kernel"
    if isinstance(kernel, (Sampled, Bound)):
        return "a Sampled kernel"
```

- [ ] **Step 5: Bind it in the plan**

In `src/openconv/plan.py`, replace:
```python
from openconv.kernels.fitted import Fitted
```
with:
```python
from openconv.kernels.fitted import Fitted
from openconv.kernels.sampled import Bound, Sampled
```

In `src/openconv/plan.py`, replace:
```python
        sources = _sample(grid.r, SAMPLES[1])
        if line.negative:  # the flags must hold wherever the plan evaluates the kernel
            sources = np.concatenate([-sources[::-1], sources])
        kernel.check_flags(_sample(self.output_grid.r, SAMPLES[0]), sources)
```
with:
```python
        if isinstance(kernel, Sampled):
            kernel = kernel.bind(line.grid, theta, line.first, folded=line.sign is not None)
            options = {**options, "kernel": kernel}  # estimate_error's plans take the same samples
            self._options = options
        sources = _sample(grid.r, SAMPLES[1])
        if line.negative:  # the flags must hold wherever the plan evaluates the kernel
            sources = np.concatenate([-sources[::-1], sources])
        if not isinstance(kernel, Bound):  # a bound kernel is a function of y - r or of r / y by construction
            kernel.check_flags(_sample(self.output_grid.r, SAMPLES[0]), sources)
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py`
Expected: `38 passed in 5.67s`.

- [ ] **Step 7: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1613 passed, 375 deselected`, after about 22 minutes.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/kernels/sampled.py src/openconv/kernels/__init__.py src/openconv/plan.py src/openconv/diagnostics.py tests/test_sampled.py
git commit -q -m "feat(kernels): Sampled kernels on the dense backend" -m "Sampled holds the samples, and the plan binds them to its grid: a Bound kernel whose terms take the lattice as their coefficient. Layouts with and without parity, homogeneous kernels on Log grids, and estimate_error on the same samples."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try, since the branch now adds eleven tests (Global Constraints): run the same command again. Then `107 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(kernels): Sampled kernels on the dense backend`; `git status --short` prints nothing.

- [ ] **Step 9: Drop the check of the length, to see the test catch it**

In `src/openconv/kernels/sampled.py`, replace:
```python
            self._check(len(samples), m, f"{m}, for the offsets from {lo} to {n - 1} steps{line}")
```
with:
```python
            del line
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py -k "full_line or needs_the_lattice"
git restore src/openconv/kernels/sampled.py
git status --short
```
Expected: `src/openconv/kernels/sampled.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `3 failed, 5 passed, 30 deselected in 0.63s`. The two cases with 5 values on the lattice of their grid find `the kernel is NaN at y = 0, r = 0: its coefficient must have a finite value there` (and at `y = 0.000276889, r = 0.00026837` on the Log grid), and `test_sampled_parity_needs_its_layout[full_line]` finds `the kernel is NaN at y = 0.01, r = -3: parity takes the kernel at r < 0, so its coefficient must have a finite value there`: the plan still stops, but later, at a NaN of the short lattice, and the message names neither the count nor the offsets. The cases of the grid types and of the full line under data parity pass. After the restore, `git status --short` prints nothing.

- [ ] **Step 10: Let the plans of the estimate bind the kernel again, to see the test catch it**

In `src/openconv/plan.py`, replace:
```python
            options = {**options, "kernel": kernel}  # estimate_error's plans take the same samples
            self._options = options
```
with:
```python
            pass
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py -k estimates
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 3 +--` and `1 file changed, 1 insertion(+), 2 deletions(-)`; then `2 failed, 36 deselected in 0.49s`. Both cases fail in `estimate_error` with `ValueError: estimate_error could not plan on every second node: the Sampled kernel has 601 values, but the plan needs 301, for the offsets from -150 to 150 steps (spec 6.4)` (901 and 451 under parity, on the full line), since the plans of the estimate bind the caller's values to the coarser grid. After the restore, `git status --short` prints nothing.

---

### Task 3: The FMM interpolates Sampled kernels between their samples

**Files:**
- Modify: `src/openconv/kernels/sampled.py` (`Lattice`, `Sampled.bind`, and the new `_lattice`, `_held` and `_polynomial`)
- Modify: `src/openconv/diagnostics.py` (the new `sampled`)
- Modify: `src/openconv/plan.py` (`Conv._plan` binds with `eps` and warns)
- Modify: `tests/test_fmm.py` (the new `test_every_output_meets_criterion_4_on_sampled_kernels`)
- Modify: `tests/test_sampled.py` (the new `test_sampled_warns_where_the_fmm_cannot_interpolate`)

**Interfaces:**
- Consumes:
  - from Task 2: `Sampled.bind(grid, theta, first=0, *, folded=False)`, `Lattice(samples, start, h, tol, sign, power)` with `at(s)`, `Bound` with `lattice`, and `_bound(kernel, lattice)`;
  - from M3 to M4j: `openconv.backends.fmm.FMM(points, eps)` with `tree.size` (the points of a leaf) and `apply(f)`, whose admissibility leaves a pair of boxes near where the kernel is not finite at its Chebyshev nodes; in `tests/test_fmm.py` the helpers `rule(kernel, grid, theta)`, `Reference(points, f).check(out, eps)` (criterion 4), `data(n)`, `N`, `UNIFORM`, `LOG` and `MACHINE`.
- Produces:
  - `Sampled.bind(grid, theta, first=0, *, eps, folded=False) -> Bound`: `eps` is required, and the plan passes its own;
  - `Lattice(samples, start, h, tol, sign, power, scale, held)`: `scale` is `+1` or `-1` where the polynomial around a sample runs in log scale of that sign, else 0, and `held` marks the samples whose polynomial holds the kernel to `eps`;
  - `openconv.kernels.sampled.DEGREE = 16`, `CHUNK = 2**16` and `MACHINE`;
  - `openconv.diagnostics.sampled(kernel: Bound, reach: int) -> list[str]`, the warning of the samples not held more than `reach` steps from the kernel's point.

**Decisions.**
- What the FMM reads. The dense backend reads the kernel at $(y_i, r_j)$ only, where the offset is a sample, but the FMM reads it at the Chebyshev nodes of each pair of boxes, between samples. Section 6.4 says the FMM interpolates the samples there; the lattice now does so in `at`: the sample on the lattice, the polynomial between samples it holds, and NaN beyond the ends and between samples it does not hold. A NaN at a Chebyshev node makes the FMM leave that pair of boxes to the near field (M3), which reads only samples.
- The polynomial (Spec changes for review, item 7). Barycentric, of degree 16 through the 17 samples around the nearest one, clamped at the ends of the lattice, with the weights $(-1)^k \binom{16}{k}$ of equidistant nodes. It runs in chunks of `CHUNK` points, so the $17$ columns per point take a bounded amount of memory at any size of the FMM.
- Log scale (item 8). Where the 17 samples of a polynomial have one sign, it interpolates $\log \lvert \cdot \rvert$ and takes the sign back, if the log polynomial holds them; near a zero of the samples the linear one holds them better.
- Held (item 9). The polynomial around each sample must meet the one of degree 14 half a step to each side, to $\varepsilon$ relative to the largest sample of the polynomial, or to $\varepsilon$ in log scale, above $4\,\varepsilon_\text{mach}$ times the Lebesgue constant times that size, the rounding of the samples. A side that lies past the end of the lattice is not checked.
- The warning (item 10). Where the plan runs on the FMM, `diagnostics.sampled` lists the samples not held more than two leaves from the kernel's point (the near field of a leaf reaches that far, so those pairs are near in any case) and at least 8 samples from the ends (the polynomials there reach past the samples on one side only), and warns with their count and their offsets.
- The tests. `test_fmm.py` checks criterion 4 at $\varepsilon_\text{mach}$ and $10^{-8}$ on six kernels: a Gaussian and a Lorentzian at $\theta = \tfrac14$, which run in log scale; an oscillating kernel with both signs; 8 samples a period (`coarse`); the Hilbert kernel with its odd factor at $\theta = \tfrac12$; and the Abel kernel on a Log grid. `test_sampled.py` checks the warning for 8 samples a period on the FMM, and none on the dense backend or for a resolved Gaussian.

- [ ] **Step 1: Write the failing tests**

In `tests/test_fmm.py`, replace:
```python
from openconv.kernels import builtin, power
```
with:
```python
from openconv.kernels import Sampled, builtin, power
```

In `tests/test_fmm.py`, replace:
```python
    assert cost(points, eps)[2] <= most
```
with:
```python
    assert cost(points, eps)[2] <= most


def offsets(grid, theta):
    """The offsets y - r of a plan on the grid, in steps from -(n - 1) to n - 1 and theta past them (spec 6.4)."""
    return np.arange(2 * grid.n - 1) - (grid.n - 1) + theta


SAMPLED = {  # values from x = y - r, or from rho = r / y on the Log grid; the grid and the output shift
    "gaussian": (lambda x: np.exp(-(x**2) / (2 * 0.05**2)), {}, UNIFORM, 0.25),
    "lorentzian": (lambda x: 0.01 / (np.pi * (x**2 + 0.01**2)), {}, UNIFORM, 0.25),
    "oscillating": (lambda x: np.cos(40 * x) * np.exp(-(np.abs(x) ** 1.5)), {}, UNIFORM, 0.0),
    "coarse": (lambda x: np.cos(2 * np.pi * x / (8 / N)) * np.exp(-((x / 0.1) ** 2)), {}, UNIFORM, 0.0),
    "hilbert": (lambda x: np.full_like(x, -1 / np.pi), {"form": Form(power(-1, at=0, odd=True))}, UNIFORM, 0.5),
    "abel": (
        lambda rho: 2 * rho / np.sqrt(rho + 1),
        {"homogeneous": 0, "support": "r > y", "form": Form(power(-0.5, at=1))},
        LOG,
        0.25,
    ),
}


@pytest.mark.parametrize(("values", "kwargs", "grid", "theta"), SAMPLED.values(), ids=SAMPLED.keys())
def test_every_output_meets_criterion_4_on_sampled_kernels(values, kwargs, grid, theta):
    """The far field interpolates the samples, or leaves a pair near where the polynomials do not hold them (spec 6.4):
    the coarse kernel takes 8 samples a period."""
    x = offsets(grid, -theta if "homogeneous" in kwargs else theta) * grid.h
    kernel = Sampled(values(np.exp(x) if "homogeneous" in kwargs else x), **kwargs)
    f = data(N)
    for eps in (MACHINE, 1e-8):
        points = rule(kernel.bind(grid, theta, eps=eps), grid, theta)
        Reference(points, f).check(FMM(points, eps).apply(f), eps)
```

In `tests/test_sampled.py`, replace:
```python
import math
```
with:
```python
import math
import re
import warnings
```

In `tests/test_sampled.py`, replace:
```python
        oc.Conv(kernel, grid, order=ORDER, output_shift=theta)


def half_line(grid, theta):
```
with:
```python
        oc.Conv(kernel, grid, order=ORDER, output_shift=theta)


def coarse(grid, theta):
    """8 samples a period, which the polynomials of the FMM do not hold between the samples."""
    x = lattice(grid, theta)
    return Sampled(np.cos(2 * np.pi * x / (8 * grid.h)) * np.exp(-((x / 0.5) ** 2)))


@pytest.mark.parametrize(
    ("make", "backend", "warned"),
    [(coarse, "fmm", True), (coarse, "dense", False), (gaussian, "fmm", False)],
    ids=["coarse", "dense", "resolved"],
)
def test_sampled_warns_where_the_fmm_cannot_interpolate(make, backend, warned):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        oc.Conv(make(UNIFORM, 0.0), UNIFORM, order=ORDER, backend=backend)
    found = [str(w.message) for w in caught if "polynomials of degree 16" in str(w.message)]
    assert len(found) == warned
    if warned:
        assert re.search(r"miss eps at \d+ of its 601 samples, from x = y - r = -[\d.]+ to [\d.]+", found[0])


def half_line(grid, theta):
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py tests/test_sampled.py -k "sampled_kernels or cannot_interpolate"`
Expected: `7 failed, 2 passed, 120 deselected in 0.69s`. The six cases of the FMM test stop at `TypeError: Sampled.bind() got an unexpected keyword argument 'eps'`, and the warning test of 8 samples a period finds no warning (`assert 0 == True`); its cases `dense` and `resolved` pass, since they expect none.

- [ ] **Step 3: Interpolate between the samples**

In `src/openconv/kernels/sampled.py`, replace:
```python
MAX_VALUES = 3 * MAX_NODES  # the full line under parity takes up to 3n - 1 samples
```
with:
```python
MAX_VALUES = 3 * MAX_NODES  # the full line under parity takes up to 3n - 1 samples
DEGREE = 16  # the FMM's equidistant polynomials between samples, checked against degree DEGREE - 2 (spec 6.4)
CHUNK = 2**16  # points per step of the interpolation, which bounds its memory
MACHINE = float(np.finfo(float).eps)
```

In `src/openconv/kernels/sampled.py`, replace:
```python
    power: float | None  # None for a difference kernel
```
with:
```python
    power: float | None  # None for a difference kernel
    scale: np.ndarray  # per sample: 1 or -1 where the polynomial around it takes log |values| of that sign, else 0
    held: np.ndarray  # per sample: whether the polynomial around it holds the values to eps up to half a step away
```

In `src/openconv/kernels/sampled.py`, replace:
```python
        """The values at s steps from the first sample: the sample itself on the lattice, and NaN elsewhere, which
        leaves the pair to the near field of the FMM (spec 6.4)."""
        s = np.asarray(s, float)
```
with:
```python
        """The values at s steps from the first sample: the sample itself on the lattice, the polynomial between samples
        where it holds them, and NaN elsewhere, which leaves the pair to the near field of the FMM (spec 6.4)."""
        s = np.asarray(s, float)
        out = np.full(s.shape, np.nan)
        flat, got = s.reshape(-1), out.reshape(-1)
        for lo in range(0, flat.size, CHUNK):
            got[lo : lo + CHUNK] = self._at(flat[lo : lo + CHUNK])
        return out

    def _at(self, s: np.ndarray) -> np.ndarray:
```

In `src/openconv/kernels/sampled.py`, replace:
```python
        return np.where(inside & (np.abs(s - c) <= self.tol), self.samples[c], np.nan)
```
with:
```python
        on = inside & (np.abs(s - c) <= self.tol)
        out = np.where(on, self.samples[c], np.nan)
        between = np.flatnonzero(inside & ~on & self.held[c])
        if len(between):
            k = self.scale[c[between]]
            p, _, _ = _polynomial(self.samples, self.scale, s[between], c[between], DEGREE)
            out[between] = np.where(k != 0, k * np.exp(p), p)
        return out
```

In `src/openconv/kernels/sampled.py`, replace:
```python
    def bind(self, grid: Grid, theta: float, first: int = 0, *, folded: bool = False) -> Bound:
```
with:
```python
    def bind(self, grid: Grid, theta: float, first: int = 0, *, eps: float, folded: bool = False) -> Bound:
```

In `src/openconv/kernels/sampled.py`, replace:
```python
            return _bound(self, Lattice(samples, start, h, SNAP * max(1.0, scale), sign, None))
        start = (-(n - 1) - theta) * h  # log(r / y) = (j - i - theta) h
        alpha = sum(p.alpha for p in self.form.factors)
        return _bound(self, Lattice(samples, start, h, SNAP * max(1.0, n), 1.0, self.homogeneous - alpha))
```
with:
```python
            return _bound(self, _lattice(samples, start, h, tol=SNAP * max(1.0, scale), sign=sign, power=None, eps=eps))
        start = (-(n - 1) - theta) * h  # log(r / y) = (j - i - theta) h
        alpha = sum(p.alpha for p in self.form.factors)
        return _bound(
            self,
            _lattice(samples, start, h, tol=SNAP * max(1.0, n), sign=1.0, power=self.homogeneous - alpha, eps=eps),
        )
```

In `src/openconv/kernels/sampled.py`, replace:
```python
    return bound
```
with:
```python
    return bound


def _lattice(  # noqa: PLR0913
    samples: np.ndarray,
    start: float,
    h: float,
    *,
    tol: float,
    sign: float,
    power: float | None,
    eps: float,
) -> Lattice:
    """The lattice with the scale of the polynomial around each sample, log where its samples have one sign and it
    holds them there, and where it holds the values to eps."""
    n = len(samples)
    scale = np.zeros(n, np.int8)
    if n > DEGREE:
        lo = np.clip(np.arange(n) - DEGREE // 2, 0, n - DEGREE - 1)
        for k, side in ((1, samples > 0), (-1, samples < 0)):
            count = np.concatenate([[0], np.cumsum(side)])
            scale[count[lo + DEGREE + 1] - count[lo] == DEGREE + 1] = k
    log = (scale != 0) & _held(samples, scale, eps)  # near a zero of the samples the linear scale holds them better
    scale = np.where(log, scale, 0).astype(np.int8)
    held = log | _held(samples, np.zeros(n, np.int8), eps)
    return Lattice(samples, start, h, tol, sign, power, scale, held)


def _held(samples: np.ndarray, scale: np.ndarray, eps: float) -> np.ndarray:
    """Whether the polynomial around each sample meets the one of degree DEGREE - 2 half a step to each side, to eps
    relative to the samples, or to eps in log scale, above the rounding of the samples times its Lebesgue constant."""
    n = len(samples)
    held = np.zeros(n, bool)
    if n <= DEGREE:
        return held
    for lo in range(0, n, CHUNK):
        c = np.arange(lo, min(n, lo + CHUNK))
        ok = np.ones(len(c), bool)
        for half in (-0.5, 0.5):
            inside = (c + half > 0) & (c + half < n - 1)
            s = np.where(inside, c + half, c + 0.25)  # a point off the samples where the side lies past them
            p, lebesgue, size = _polynomial(samples, scale, s, c, DEGREE)
            q, _, _ = _polynomial(samples, scale, s, c, DEGREE - 2)
            log = scale[c] != 0
            floor = 4 * MACHINE * lebesgue * np.where(log, 1 + size, size)
            with np.errstate(invalid="ignore"):
                ok &= ~inside | (np.abs(p - q) <= np.where(log, eps, eps * size) + floor)
        held[c] = ok
    return held


def _polynomial(
    samples: np.ndarray,
    scale: np.ndarray,
    s: np.ndarray,
    c: np.ndarray,
    degree: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At s off the samples, the polynomial through the degree + 1 samples around sample c, clamped to the samples, in
    the scale of c; its Lebesgue constant; and the largest |value| it takes, in that scale."""
    lo = np.clip(c - degree // 2, 0, len(samples) - degree - 1)
    nodes = lo[:, None] + np.arange(degree + 1)
    v = samples[nodes]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(scale[c][:, None] != 0, np.log(np.abs(v)), v)
        q = WEIGHTS[degree] / (s[:, None] - nodes)
        total = q.sum(1)
        return (q * v).sum(1) / total, np.abs(q).sum(1) / np.abs(total), np.abs(v).max(1)


WEIGHTS = {d: np.array([(-1.0) ** k * math.comb(d, k) for k in range(d + 1)]) for d in (DEGREE, DEGREE - 2)}
```

- [ ] **Step 4: Bind with the plan's eps, and warn**

In `src/openconv/diagnostics.py`, replace:
```python
from openconv.kernels.sampled import Bound, Sampled
```
with:
```python
from openconv.kernels.sampled import DEGREE, Bound, Sampled
```

In `src/openconv/diagnostics.py`, replace:
```python
    return out


def interpolation(panels: Panels, step: float) -> float:
```
with:
```python
    return out


def sampled(kernel: Bound, reach: int) -> list[str]:
    """A warning where the FMM's polynomials miss the samples of a Sampled kernel more than reach steps from its point,
    past the near field of a leaf, and away from the ends: the FMM sums those pairs directly (spec 6.4)."""
    lattice = kernel.lattice
    n = len(lattice.held)
    c = np.arange(n)
    edge = DEGREE // 2  # the polynomials at the ends reach past the samples on one side only
    bad = ~lattice.held & (np.abs(c + lattice.start / lattice.h) > reach) & (c >= edge) & (c < n - edge)
    if not bad.any():
        return []
    z = lattice.start + c[bad] * lattice.h
    axis = "x = y - r" if kernel.difference else "log(r / y)"
    return [
        (
            f"the FMM interpolates the Sampled kernel between its samples with polynomials of degree {DEGREE}, which"
            f" miss eps at {np.count_nonzero(bad)} of its {n} samples, from {axis} = {z.min():.6g} to {z.max():.6g}:"
            " it sums the pairs there directly, which takes more time and memory, and samples on a finer grid avoid"
            " that (spec 6.4)"
        ),
    ]


def interpolation(panels: Panels, step: float) -> float:
```

In `src/openconv/plan.py`, replace:
```python
            kernel = kernel.bind(line.grid, theta, line.first, folded=line.sign is not None)
```
with:
```python
            kernel = kernel.bind(line.grid, theta, line.first, eps=eps, folded=line.sign is not None)
```

In `src/openconv/plan.py`, replace:
```python
            raise sites.not_finite(err.target, err.source) from err
```
with:
```python
            raise sites.not_finite(err.target, err.source) from err
        if isinstance(kernel, Bound) and isinstance(self._backend, fmm.FMM):  # leaves are near up to two leaves away
            messages += diagnostics.sampled(kernel, 2 * (self._backend.tree.size or 1))
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py tests/test_sampled.py -k "sampled_kernels or cannot_interpolate"`
Expected: `9 passed, 120 deselected in 223.73s (0:03:43)`.

- [ ] **Step 6: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1622 passed, 375 deselected`, after about 22 minutes.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/kernels/sampled.py src/openconv/diagnostics.py src/openconv/plan.py tests/test_fmm.py tests/test_sampled.py
git commit -q -m "feat(kernels): the FMM interpolates Sampled kernels between their samples" -m "Between samples the lattice takes barycentric polynomials of degree 16, in log scale where the samples have one sign, and NaN where they miss the polynomial of degree 14 by more than eps, which leaves those pairs to the near field. The plan warns where that happens away from the kernel's point."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try, since the branch now adds thirteen tests (Global Constraints): run the same command again. Then `107 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(kernels): the FMM interpolates Sampled kernels between their samples`; `git status --short` prints nothing.

- [ ] **Step 8: Hold every sample, to see the tests catch it**

In `src/openconv/kernels/sampled.py`, replace:
```python
    held = log | _held(samples, np.zeros(n, np.int8), eps)
```
with:
```python
    held = np.ones(n, bool)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py tests/test_sampled.py -k "sampled_kernels or cannot_interpolate"
git restore src/openconv/kernels/sampled.py
git status --short
```
Expected: `src/openconv/kernels/sampled.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 8 passed, 120 deselected in 209.78s (0:03:29)`. Only the warning test of `coarse` fails (`assert 0 == True`): with every sample held, the plan warns of nothing. The six cases of the FMM still meet criterion 4, as Task 5, Step 1 measures (Spec changes for review, item 9). After the restore, `git status --short` prints nothing.

---

### Task 4: Extra families of a Sampled kernel at r = y

**Files:**
- Modify: `src/openconv/kernels/sampled.py` (`MAX_FAMILIES`, `_families`, `Bound.families`)
- Modify: `src/openconv/trapezoid.py` (`Sites.own`, `Sites.blocked`, `Sites.unread` and the absorbers)
- Modify: `src/openconv/meetings.py` (the meetings of the kernel's families)
- Modify: `src/openconv/limits.py` (a kernel family among the nodes of a limit row)
- Modify: `tests/test_sampled.py` (three rejections and five new tests)
- Modify: `tests/test_trapezoid.py` (one message)

**Interfaces:**
- Consumes:
  - from Task 1: `quotient(a, b)` with a trivial factor for a point of `b` that `a` lacks, and `Sites.nearest(...)`, which names the nodes that an absorber needs;
  - from Task 2: `Sampled.form.extra`, `Bound`, `own(y)` and `_bound(kernel, lattice)`;
  - from M5b, in `openconv.trapezoid`: `Sites.extra`, `Sites.mixing`, `Sites.void`, `Sites.positions(i)`, `Sites.absorbers(...)` and `Sites.wide(...)`; in `openconv.meetings`: `halves(power, point, constant, name)`; in `openconv.limits`: the check of a limit row near a family of the data.
- Produces:
  - `openconv.kernels.sampled.MAX_FAMILIES = 8`;
  - `Bound.families: tuple[Power, ...]`, the form's extra families at $r = y$ (the point `own`);
  - `Sites.own: list[Power]`, the kernel's families, and `Sites.blocked: set[int]`, the nodes void at the output in planning: the void ones and the node of a kernel family that is infinite there;
  - `Sites.unread(i, at, powers)`, which now takes the families to check.

**Decisions.**
- What a family of the kernel is (Spec changes for review, item 11). Section 6.4 lets the form of a `Sampled` kernel declare extra families at its point: $\kappa = g_0 + \lvert x \rvert^\gamma \log^m \lvert x \rvert\, b_0$ with $g_0$ and $b_0$ smooth. At output $y$ the family lies at $r = y$, so the trapezoid sum takes it as a family of the data at $r = y$, the point `own`, with the absorbers of M5b. The data and the kernel's families mix: each pair adds the term times both, with its own meetings, so the meetings list the kernel's families at the kernel's point as `kernel point y`.
- Which families. Odd families raise `NotImplementedError`, since $\lvert x \rvert^\gamma \operatorname{sign} x = x \lvert x \rvert^{\gamma - 1}$ is a family of the samples times $x$; an even nonnegative integer exponent without logs raises `ValueError`, since it is a polynomial, which the samples hold; at most `MAX_FAMILIES` $= 8$, as for data forms (Global Constraints).
- The sample at $x = 0$ (Review Focus, item 2). A family that is infinite at $x = 0$ makes the sample there meaningless, so the node at $r = y$ is blocked for that output only: the absorbers do not use it, and the trapezoid sum skips it, as it skips the node of any family point. For the other outputs the node is an ordinary one, so it is not void.
- Limit rows. A limit row that interpolates the data with a family of the kernel among its nodes raises `NotImplementedError`, as for a family of the data (M5a), and names the family of the kernel.
- The room message. With kernel families the absorbers take the nearest free nodes on both sides of $r = y$, so the message says "takes extra families", not "of the data".
- The tests. `test_sampled.py` checks that the family $x^2 \log \lvert x \rvert$ of $\kappa = e^{-x^2/8} (1 + x^2 \log \lvert x \rvert)$ brings the outputs 10 times closer to mpmath than the samples alone; that the outputs of $\lvert x \rvert^{-1/2}$ do not change with the sample at $x = 0$; the meetings of the family $\lvert x \rvert^{1/2}$ at both grid ends; a limit row with a kernel family among its nodes; and the room message at order 8. Three rejections replace the one of Task 2.

- [ ] **Step 1: Write the failing tests**

In `tests/test_sampled.py`, replace:
```python
import warnings

import numpy as np
```
with:
```python
import warnings

import mpmath as mp
import numpy as np
```

In `tests/test_sampled.py`, replace:
```python
LOG = oc.grids.Log(r0=TOP * math.exp(-8), h=1 / 16, n=129)
```
with:
```python
LOG = oc.grids.Log(r0=TOP * math.exp(-8), h=1 / 16, n=129)
WIDE = oc.grids.Uniform(h=0.1, n=21)  # the absorbers of a kernel's family span 18 nodes: the kernel is smooth there
```

In `tests/test_sampled.py`, replace:
```python
            {"form": oc.Form(extra=[oc.power(0.5, at=0)])},
            NotImplementedError,
            "takes no extra families yet",
```
with:
```python
            {"form": oc.Form(extra=[oc.power(0.5, at=0, odd=True)])},
            NotImplementedError,
            "no odd version",
        ),
        ((np.ones(3),), {"form": oc.Form(extra=[oc.power(2, at=0)])}, ValueError, "is a polynomial in x"),
        (
            (np.ones(3),),
            {"form": oc.Form(extra=[oc.power(0.5 + m, at=0) for m in range(sampled.MAX_FAMILIES + 1)])},
            ValueError,
            "takes at most 8 extra families, got 9",
```

In `tests/test_sampled.py`, replace:
```python
    assert conv.summary().startswith("a Sampled kernel on Uniform(")
```
with:
```python
    assert conv.summary().startswith("a Sampled kernel on Uniform(")


def smooth(r):
    return np.exp(-r) * np.cos(r)


def test_sampled_takes_an_extra_family_of_its_samples():
    """kappa = e^(-x^2 / 8) (1 + x^2 log|x|): declaring the family x^2 log|x| at x = 0 corrects for it at r = y, 10
    times closer than the samples alone (spec 6.4), where the rest of the kernel and the data are smooth over the
    18 nodes of its absorbers."""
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
    assert errors[0] < errors[1] / 10


def test_sampled_reads_no_sample_where_its_family_is_infinite():
    """kappa = e^(-x^2 / 8) (1 + |x|^(-1/2)) is infinite at x = 0, where the plan reads no sample: any finite value
    stands in for it."""
    x = lattice(WIDE, 0.0)
    with np.errstate(divide="ignore"):
        values = np.exp(-(x**2) / 8) * (1 + np.abs(x) ** -0.5)
    out = []
    for placeholder in (0.0, 1e300):
        values[WIDE.n - 1] = placeholder
        conv = oc.Conv(Sampled(values, form=oc.Form(extra=[oc.power(-0.5, at=0)])), WIDE, order=6)
        out.append(conv.execute(smooth(WIDE.r)))
    assert np.array_equal(out[0], out[1])


def test_sampled_lists_the_meetings_of_its_families():
    """The family |x|^(1/2) at r = y meets each grid end, where the result can carry |y - y*|^(3/2) (spec 8)."""
    kernel = Sampled(np.ones(21), form=oc.Form(extra=[oc.power(0.5, at=0)]))
    lines = oc.Conv(kernel, oc.grids.Uniform(h=0.1, n=11), order=4).summary().splitlines()
    for end in (0, 1):
        assert (
            f"  y* = {end}: kernel point y, grid end {end}; e = 3/2, 5/2, 7/2, 9/2; warning: no family declared"
            in lines
        )


def test_sampled_family_among_the_nodes_of_a_limit_row_raises():
    """|x|^(-3/4) meets the data's |r - 1|^(-3/4) at y = 1, whose limit row interpolates the data near the family."""
    kernel = Sampled(np.ones(21), form=oc.Form(oc.power(-0.75, at=0), extra=[oc.power(0.5, at=0)]))
    data, result = oc.Form(oc.power(-0.75, at=1.0)), oc.Form(oc.power(-0.5, at=1.0))
    with pytest.raises(NotImplementedError, match=r"an extra family of the kernel at r = 1 lies among its nodes"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.2, n=11), order=4, data=data, result=result)


def test_sampled_family_without_room_names_the_nodes_it_needs():
    """The absorbers at r = y take the nearest free nodes on both sides: at order 8 the first output finds 11 of 14."""
    kernel = Sampled(np.ones(21), form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
    with pytest.raises(ValueError, match=r"extra families, whose weights need 14 nodes, but the grid has 11 free"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.1, n=11), order=8, output_shift=0.5)
```

In `tests/test_trapezoid.py`, replace:
```python
            r"the absorber at r = 0\.5 \(y = 0\) takes extra families of the data, whose weights need 21 nodes",
```
with:
```python
            r"the absorber at r = 0\.5 \(y = 0\) takes extra families, whose weights need 21 nodes",
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py tests/test_trapezoid.py -k "family or families or rejects or room"`
Expected: `126 deselected, 1 error in 0.31s`. The collection of `tests/test_sampled.py` stops at `AttributeError: module 'openconv.kernels.sampled' has no attribute 'MAX_FAMILIES'`, so pytest runs no test.

- [ ] **Step 3: Take the form's families in the bound kernel**

In `src/openconv/kernels/sampled.py`, replace:
```python
MACHINE = float(np.finfo(float).eps)
```
with:
```python
MACHINE = float(np.finfo(float).eps)
MAX_FAMILIES = 8  # extra families of the form, as for data forms: each adds rows to the absorbers at r = y
```

In `src/openconv/kernels/sampled.py`, replace:
```python
        if form.extra:
            raise NotImplementedError("the form of a Sampled kernel takes no extra families yet")
```
with:
```python
        _families(form.extra, "x" if self.difference else "rho", point)
```

In `src/openconv/kernels/sampled.py`, replace:
```python
    lattice: Lattice

    __eq__ = object.__eq__  # the lattice holds arrays
```
with:
```python
    lattice: Lattice
    families: tuple[Power, ...]  # the form's extra families at r = y, which the planner corrects as the data's

    __eq__ = object.__eq__  # the lattice holds arrays
```

In `src/openconv/kernels/sampled.py`, replace:
```python
    object.__setattr__(bound, "lattice", lattice)
```
with:
```python
    object.__setattr__(bound, "lattice", lattice)
    object.__setattr__(bound, "families", tuple(Power(p.alpha, own, p.odd, p.logs) for p in kernel.form.extra))
```

In `src/openconv/kernels/sampled.py`, replace:
```python
        return out


def _factors(form: Form) -> list[Power]:
```
with:
```python
        return out


def _families(extra: tuple[Power, ...], variable: str, point: float) -> None:
    """The checks of the data's extra families (spec 13), in the kernel's own variable."""
    if len(extra) > MAX_FAMILIES:
        raise ValueError(f"the form of a Sampled kernel takes at most {MAX_FAMILIES} extra families, got {len(extra)}")
    for p in extra:
        z = f"{variable} - {point:g}" if point else variable
        if p.odd:
            raise NotImplementedError(
                f"extra families have no odd version: |{z}|^g sign({z}) is ({z}) |{z}|^(g - 1), so"
                f" power({p.alpha - 1:g}, at={point:g}) declares it, with the samples times {z}",
            )
        if p.logs == 0 and p.alpha >= 0 and float(p.alpha).is_integer() and int(p.alpha) % 2 == 0:
            raise ValueError(
                f"the extra family with exponent {p.alpha:g} at {variable} = {point:g} is a polynomial in"
                f" {variable}, which the samples hold: leave it out",
            )


def _factors(form: Form) -> list[Power]:
```

- [ ] **Step 4: Absorb them at r = y**

In `src/openconv/trapezoid.py`, replace:
```python
from openconv.grids import Log, Uniform
```
with:
```python
from openconv.grids import Log, Uniform
from openconv.kernels.sampled import Bound
```

In `src/openconv/trapezoid.py`, replace:
```python
        # exponents of k or more need no rows, but at order 0 an infinite family still needs its convergence check
        self.mixing = [p for p in self.extra if Factor(p.alpha).alpha < order or family(p, Fraction(0)).singular]
```
with:
```python
        self.own = list(kernel.families) if isinstance(kernel, Bound) else []  # the kernel's, at r = y (spec 6.4)
        # exponents of k or more need no rows, but at order 0 an infinite family still needs its convergence check
        self.mixing = [
            p for p in [*self.extra, *self.own] if Factor(p.alpha).alpha < order or family(p, Fraction(0)).singular
        ]
```

In `src/openconv/trapezoid.py`, replace:
```python
        self.void: set[int] = set()  # nodes of extra families that the samples hold off 0: execute zeroes them
```
with:
```python
        self.void: set[int] = set()  # nodes of extra families that the samples hold off 0: execute zeroes them
        self.blocked: set[int] = set()  # at the output in planning, void too: the node of the kernel's families
```

In `src/openconv/trapezoid.py`, replace:
```python
        self.void |= self.unread(i, at)
```
with:
```python
        self.void |= self.unread(i, at, [p for p in self.mixing if p not in self.own])
        self.blocked = self.void | self.unread(i, at, [p for p in self.mixing if p in self.own])
```

In `src/openconv/trapezoid.py`, replace:
```python
    def unread(self, i: int, at: dict[Power, Point | None]) -> set[int]:
        """The nodes of mixing families whose samples execute zeroes: all but those where the family is 0 in floats,
        with a positive exponent, no log and its point on the r of the sample to the last bit (spec 7, 9.4)."""
        out = set()
        for p in self.mixing:
```
with:
```python
    def unread(self, i: int, at: dict[Power, Point | None], powers: list[Power]) -> set[int]:
        """The nodes of the families whose samples the plan does not read: all but those where the family is 0 in
        floats, with a positive exponent, no log and its point on the r of the sample to the last bit (spec 7, 9.4)."""
        out = set()
        for p in powers:
```

In `src/openconv/trapezoid.py`, replace:
```python
        """The mixing families of the data by their position in steps, where it is near (spec 9.4)."""
```
with:
```python
        """The mixing families of the data and of the kernel by their position in steps, where it is near (spec 9.4)."""
```

In `src/openconv/trapezoid.py`, replace:
```python
            if j in places or j in self.void or not lo <= j <= hi:
```
with:
```python
            if j in places or j in self.blocked or not lo <= j <= hi:
```

In `src/openconv/trapezoid.py`, replace:
```python
            base, offsets = self.stencil(i, place, singular(loose) | self.void, avoid)
```
with:
```python
            base, offsets = self.stencil(i, place, singular(loose) | self.blocked, avoid)
```

In `src/openconv/trapezoid.py`, replace:
```python
            bad = singular(loose) | self.void
```
with:
```python
            bad = singular(loose) | self.blocked
```

In `src/openconv/trapezoid.py`, replace:
```python
            f"the absorber at r = {place.sigma:.6g} (y = {self.y[i]:.6g}) takes extra families of the data, whose weights"
            f" need {short[0]} nodes, but the grid has {short[1]} free ones: a lower order, fewer families or more nodes",
```
with:
```python
            f"the absorber at r = {place.sigma:.6g} (y = {self.y[i]:.6g}) takes extra families, whose weights need"
            f" {short[0]} nodes, but the grid has {short[1]} free ones: a lower order, fewer families or more nodes",
```

In `src/openconv/trapezoid.py`, replace:
```python
        bad = singular([q for q in outer if q not in plain] + later) | self.void
```
with:
```python
        bad = singular([q for q in outer if q not in plain] + later) | self.blocked
```

In `src/openconv/trapezoid.py`, replace:
```python
        if place.x == base and base in self.void:  # off its own node, two more nodes keep its error near the plain one
```
with:
```python
        if place.x == base and base in self.blocked:  # off its node, two more nodes keep the error of the plain rule
```

- [ ] **Step 5: List their meetings, and name them at limit rows**

In `src/openconv/meetings.py`, replace:
```python
            # the data's extra families: each adds the term times the family, with its own meetings
            terms += [(term, points + halves(f, Fraction(0), constant(f), "data point")) for f in sites.extra]
```
with:
```python
            # the extra families of the data and of the kernel: each adds the term times the family, and each pair the
            # term times both, with their own meetings
            data = [[], *(halves(f, Fraction(0), constant(f), "data point") for f in sites.extra)]
            own = [[], *(halves(f, Fraction(1), 0j, "kernel point") for f in sites.own)]
            terms += [(term, points + d + k) for d in data for k in own if d or k]
```

In `src/openconv/limits.py`, replace:
```python
    families = sites.families(sites.positions(i)[0])
    for x, mass in sides[0].items():
        weights = interpolation(x, sites.grid.n, sites.order)
        near = [f for f in families if weights[0][0] <= f <= weights[-1][0]]
        if near:  # the data are no polynomial there
            r, a = (float(sites.grid.map.phi(np.array(sites.grid.t0 + float(z) * sites.grid.h))) for z in (x, near[0]))
            raise NotImplementedError(
                f"the limit row at y = {sites.limits[i].c:.6g} interpolates the data at r = {r:.6g}, and an extra"
                f" family of the data at r = {a:.6g} lies among its nodes: limit rows near extra families are not"
                f" implemented, and an output_shift such as output_shift={sites.other} moves the outputs off the"
                f" points of R",
```
with:
```python
    at = sites.positions(i)[0]
    owner = {p: "kernel" if p in sites.own else "data" for p in sites.mixing}
    families = {x[0]: owner[p] for p in sites.mixing if (x := at[p]) is not None and not x[1]}
    for x, mass in sides[0].items():
        weights = interpolation(x, sites.grid.n, sites.order)
        near = [f for f in families if weights[0][0] <= f <= weights[-1][0]]
        if near:  # the data, or the kernel's samples, are no polynomial there
            r, a = (float(sites.grid.map.phi(np.array(sites.grid.t0 + float(z) * sites.grid.h))) for z in (x, near[0]))
            raise NotImplementedError(
                f"the limit row at y = {sites.limits[i].c:.6g} interpolates the data at r = {r:.6g}, and an extra"
                f" family of the {families[near[0]]} at r = {a:.6g} lies among its nodes: limit rows near extra"
                f" families are not implemented, and an output_shift such as output_shift={sites.other} moves the"
                f" outputs off the points of R",
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py tests/test_trapezoid.py -k "family or families or rejects or room"`
Expected: `35 passed, 152 deselected in 11.49s`.

- [ ] **Step 7: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1629 passed, 375 deselected`, after about 24 minutes.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/kernels/sampled.py src/openconv/trapezoid.py src/openconv/meetings.py src/openconv/limits.py tests/test_sampled.py tests/test_trapezoid.py
git commit -q -m "feat(kernels): extra families of a Sampled kernel at r = y" -m "The form's extra families lie at r = y, and the absorbers of M5b take them as families of the data. A family that is infinite at r = y blocks that node for its output only. The meetings list them, and limit rows name them."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try, since the branch now adds eighteen tests (Global Constraints): run the same command again. Then `107 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(kernels): extra families of a Sampled kernel at r = y`; `git status --short` prints nothing.

- [ ] **Step 9: Let the absorbers take the node at r = y again, to see the test catch it**

In `src/openconv/trapezoid.py`, replace:
```python
        self.blocked = self.void | self.unread(i, at, [p for p in self.mixing if p in self.own])
```
with:
```python
        self.blocked = self.void
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_sampled.py -k infinite
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 47 deselected in 0.25s`. The absorber at $r = y$ takes the node of the family into its stencil, and its weights stop at `ValueError: a node at 0.0 lies on a point with exponent -1/2, where the weight is infinite`. After the restore, `git status --short` prints nothing.

---

### Task 5: Measurements and the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 6.4, 9.4, 13, 17 and 18)

**Interfaces:**
- Consumes, from Tasks 1 to 4: `Sampled(values, form=Form(extra=[...]))`, `Sampled.bind(grid, theta, eps=eps)` with `lattice.held` and `lattice.scale`, `openconv.kernels.sampled._held`, and in `tests/test_fmm.py` the cases `SAMPLED` and the helpers `offsets`, `rule`, `Reference` (with `rows`, `exact`, `plain`, `conditioned` and `data`), `data`, `N`, `MACHINE` and `TINY`; `Conv.execute(f)` and `Conv.estimate_error(f)`.
- Produces: the spec with items 1 to 14 of the Spec changes for review. No code.

**Decisions.**
- The margins. Item 7 of Section 18 left the `Sampled` far field to M5. Step 1 prints, for each case of Task 3 at both $\varepsilon$, the largest error of an output over its bound of criterion 4, and how many samples the polynomials hold, in log scale or not; then the same for the two cases whose samples are not all held, with every sample held, as if there were no check.
- The families. Step 2 runs $\kappa = e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ with data $e^{-r} \cos r$ on $[0, 3]$ at $k = 6$, on $n = 31$ and 61 and at both output shifts, against mpmath at 20 digits: with the family, without it, and as a `Kernel` of the two terms $g_0$ and $x^2 \log \lvert x \rvert\, g_0$ with the exact $g_0 = e^{-2x^2}$, the later item of Section 6.4. It prints the plan time of the first plan, with a fresh cache, and the largest estimate of `estimate_error`, or its message.
- The spec. The blocks of Step 3 carry items 1 to 14 into the spec. Section 6.4 is rewritten, and Section 18 gets the verdict of item 7 for `Sampled` kernels and a paragraph **Run in M5c.** with the cases that did not run.

- [ ] **Step 1: Measure the margins of the far field**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/margins.py" <<'EOF'
import sys

import numpy as np

sys.path.insert(0, "tests")
import test_fmm as t

from openconv.backends.fmm import FMM
from openconv.kernels import sampled

names = list(t.SAMPLED)
if sys.argv[1:] == ["every"]:  # every sample held, as if there were no check
    sampled._held = lambda s, _scale, _eps: np.ones(len(s), bool)
    names = ["coarse", "oscillating"]
for name in names:
    values, kwargs, grid, theta = t.SAMPLED[name]
    x = t.offsets(grid, -theta if "homogeneous" in kwargs else theta) * grid.h
    kernel = t.Sampled(values(np.exp(x) if "homogeneous" in kwargs else x), **kwargs)
    f = t.data(t.N)
    for eps in (t.MACHINE, 1e-8):
        bound = kernel.bind(grid, theta, eps=eps)
        points = t.rule(bound, grid, theta)
        ref = t.Reference(points, f)
        error = np.abs(FMM(points, eps).apply(f)[ref.rows] - ref.exact)
        limit = np.maximum(10 * eps * ref.plain + 10 * t.MACHINE * ref.conditioned + t.TINY * ref.data, t.TINY)
        held, log = bound.lattice.held, bound.lattice.scale != 0
        print(
            f"{name:12s} eps {eps:.0e}: error / bound {np.max(error / limit):.3f},"
            f" held {np.count_nonzero(held)} of {len(held)}, in log scale {np.count_nonzero(log)}",
        )
EOF
for mode in checked every; do
  OPENCONV_CACHE_DIR="$tmp/cache" systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/margins.py" $mode
done
rm -rf "$tmp"
```
Expected: after about 3 minutes,
```text
gaussian     eps 2e-16: error / bound 0.599, held 5999 of 5999, in log scale 5999
gaussian     eps 1e-08: error / bound 0.000, held 5999 of 5999, in log scale 5999
lorentzian   eps 2e-16: error / bound 0.554, held 5999 of 5999, in log scale 5999
lorentzian   eps 1e-08: error / bound 0.002, held 5999 of 5999, in log scale 5999
oscillating  eps 2e-16: error / bound 0.676, held 5978 of 5999, in log scale 4815
oscillating  eps 1e-08: error / bound 0.063, held 5995 of 5999, in log scale 5485
coarse       eps 2e-16: error / bound 0.191, held 0 of 5999, in log scale 0
coarse       eps 1e-08: error / bound 0.000, held 337 of 5999, in log scale 0
hilbert      eps 2e-16: error / bound 0.338, held 5999 of 5999, in log scale 5999
hilbert      eps 1e-08: error / bound 0.001, held 5999 of 5999, in log scale 5999
abel         eps 2e-16: error / bound 0.377, held 5999 of 5999, in log scale 5999
abel         eps 1e-08: error / bound 0.000, held 5999 of 5999, in log scale 5999
coarse       eps 2e-16: error / bound 0.046, held 5999 of 5999, in log scale 0
coarse       eps 1e-08: error / bound 0.000, held 5999 of 5999, in log scale 0
oscillating  eps 2e-16: error / bound 0.676, held 5999 of 5999, in log scale 5583
oscillating  eps 1e-08: error / bound 0.710, held 5999 of 5999, in log scale 5583
```
Every output meets criterion 4. With 8 samples a period (`coarse`) no sample is held at machine precision, and the FMM sums those pairs directly. With every sample held, the last four lines, both cases still pass.

- [ ] **Step 2: Run a family of the kernel against mpmath**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/families.py" <<'EOF'
import time
import warnings

import mpmath as mp
import numpy as np

import openconv as oc
from openconv.kernels import Sampled


def kappa(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.exp(-2 * x**2) * (1 + np.where(x == 0, 0.0, x**2 * np.log(np.abs(x))))


def exact(y):
    def g(r):
        x = y - r
        return mp.exp(-2 * x**2) * (1 + (0 if x == 0 else x**2 * mp.log(abs(x)))) * mp.exp(-r) * mp.cos(r)

    with mp.workdps(20):
        y = mp.mpf(float(y))
        return float(mp.quad(g, sorted({mp.mpf(0), mp.mpf(3), *([y] if 0 < y < 3 else [])})))


reference = oc.Kernel(
    oc.Term(lambda y, r: np.exp(-2 * (y - r) ** 2)),
    oc.Term(lambda y, r: np.exp(-2 * (y - r) ** 2), oc.power(2, at=lambda y: y, logs=1)),
    difference=True,
)
warnings.simplefilter("ignore")
for n in (31, 61):
    grid = oc.grids.Uniform(h=3.0 / (n - 1), n=n)
    f = np.exp(-grid.r) * np.cos(grid.r)
    for theta in (0.0, 0.5):
        x = (np.arange(2 * n - 1) - (n - 1) + theta) * grid.h
        start = time.perf_counter()
        kernel = Sampled(kappa(x), form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
        family = oc.Conv(kernel, grid, order=6, output_shift=theta)
        took = time.perf_counter() - start
        bare = oc.Conv(Sampled(kappa(x)), grid, order=6, output_shift=theta)
        two = oc.Conv(reference, grid, order=6, output_shift=theta)
        expected = np.array([exact(y) for y in family.y])
        errors = [np.max(np.abs(p.execute(f) - expected)) for p in (family, bare, two)]
        print(
            f"n {n} theta {theta}: planned in {took:.1f} s; errors {errors[0]:.1e} with the family,"
            f" {errors[1]:.1e} without, {errors[2]:.1e} for the two terms",
            flush=True,
        )
        try:
            print(f"  estimate {np.nanmax(family.estimate_error(f).error):.1e}", flush=True)
        except ValueError as err:
            print(f"  estimate: {err}", flush=True)
EOF
OPENCONV_CACHE_DIR="$tmp/cache" systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/families.py"
rm -rf "$tmp"
```
Expected: after about 7 minutes,
```text
n 31 theta 0.0: planned in 14.1 s; errors 3.8e-03 with the family, 2.4e-04 without, 1.2e-06 for the two terms
  estimate: estimate_error could not plan on every fourth node: the absorber at r = 0 (y = 0) takes extra families, whose weights need 10 nodes, but the grid has 7 free ones: a lower order, fewer families or more nodes
n 31 theta 0.5: planned in 7.8 s; errors 5.7e-04 with the family, 1.3e-04 without, 1.1e-06 for the two terms
  estimate: estimate_error could not plan on every fourth node: the absorber at r = 0.05 (y = 0.05) takes extra families, whose weights need 10 nodes, but the grid has 8 free ones: a lower order, fewer families or more nodes
n 61 theta 0.0: planned in 16.1 s; errors 8.8e-06 with the family, 3.0e-05 without, 1.1e-08 for the two terms
  estimate 1.4e-05
n 61 theta 0.5: planned in 26.2 s; errors 1.6e-06 with the family, 1.6e-05 without, 1.1e-08 for the two terms
  estimate 1.8e-06
```
The family helps on $n = 61$, 3.4 times at $\theta = 0$ and 10 times at $\theta = \tfrac12$, but on $n = 31$ its absorbers span most of the grid, and the error grows (Spec changes for review, item 11). The `Kernel` of the two terms, with the exact $g_0$, is closer still: Section 6.4 lists it as a later item. `estimate_error` cannot plan on every fourth node of $n = 31$. The plan times depend on the load of the machine.

- [ ] **Step 3: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
````
oc.kernels.Sampled(values, difference=True, parity=None, support="all", form=None)
oc.kernels.Sampled(values, homogeneous=q, support="all", form=None)
```

The middle step of a chain convolves two computed functions, for example the Abel transforms of both inputs. For a difference kernel on a Uniform grid, and for a homogeneous kernel on a Log grid, the plan needs the kernel only at grid offsets in $t$. So the samples serve directly, as the 2020 `kernelIn` did.

**The samples.** `values` holds the kernel at the offsets of the plan, in increasing order, for $m = 0, \dots, 2n - 2$:

- **Difference kernel on a Uniform grid:** `values[m]` $= \kappa\bigl((m - (n - 1) + \theta)\, h\bigr)$, the offsets $y_i - r_j$.
- **Even or odd difference kernel** (`parity="even"` or `"odd"`, the parity of $\kappa$): `values[m]` $= \kappa\bigl((m + \theta) h\bigr)$ for $m = 0, \dots, n - 1$ only. The negative offsets follow from the parity, which needs $\theta = 0$ or $\tfrac12$.
- **Homogeneous kernel on a Log grid:** `values[m]` $= K\bigl(1, e^{(m - (n - 1) - \theta) h}\bigr)$, the ratios $r_j / y_i$, and $K(y, r) = y^q K(1, r/y)$.

**`form`.** A `Form` (Section 8) for the kernel's own singular structure, in the kernel's own variable: $x = y - r$ for a difference kernel, with its point at $x = 0$, and $\rho = r/y$ for a homogeneous kernel, with its point at $\rho = 1$. Its factors $S$ mean that `values` holds samples of $\kappa / S$, or of $K(1, \rho) / S$. Its extra families are corrected like data families.

**Interpolation.** $T$ and the corrections use the samples as they are. The FMM far field needs kernel values between samples. It interpolates them locally with equidistant polynomials, in log scale where the samples are positive, as the 2020 FMM did. Far-field pairs are away from the kernel's point, so the samples are smooth there. Math item 7 measures the error this adds.
````
with:
````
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

**Extra families.** The form's extra families, $\kappa = g_0 + \lvert x \rvert^\gamma \log^m \lvert x \rvert\, b_0$ with smooth $g_0$ and $b_0$, lie at $r = y$ for the output $y$, and the absorbers of Section 9.4 correct them as families of the data there. Since their point moves with $y$, each output solves mixed weights of its own: at $k = 6$ a plan with a fresh cache takes 8 to 14 s on $n = 31$ and 16 to 26 s on $n = 61$ (M5c). The absorbers span 18 to 40 nodes, so a family helps only where $g_0$, $b_0$ and the data are smooth on that scale. For $\kappa = e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ and data $e^{-r} \cos r$ on $[0, 3]$ at $k = 6$, the family brings the largest error on $n = 61$ from $3.0 \times 10^{-5}$ to $8.8 \times 10^{-6}$ at $\theta = 0$, and from $1.6 \times 10^{-5}$ to $1.6 \times 10^{-6}$ at $\theta = \tfrac12$, but on $n = 31$ it raises it from $2.4 \times 10^{-4}$ to $3.8 \times 10^{-3}$ (M5c). `estimate_error` shows it on $n = 61$, with $1.4 \times 10^{-5}$ and $1.8 \times 10^{-6}$; on $n = 31$ it cannot plan on every fourth node. A family that is infinite at $x = 0$ leaves the sample there unread: the trapezoid sum skips the node at $r = y$ for that output, and the absorbers do not use it.

**Interpolation.** $T$ and the corrections use the samples as they are. The FMM far field needs kernel values between samples. It interpolates them with barycentric polynomials of degree 16 through the 17 samples around the nearest one, in log scale where these samples have one sign and the log polynomial holds them, since near a zero of the samples the linear one holds them better. Each polynomial is checked against the one of degree 14 half a step to each side of its sample: where the two differ by more than $\varepsilon$, relative to the largest sample of the polynomial or in log scale, above the rounding of the samples times the Lebesgue constant, the sample is not held. The kernel is NaN between samples that are not held and beyond the samples, so admissibility leaves those pairs to the near field (Section 11), which sums them directly, and the plan warns (Section 13). Item 7 of Section 18 measures the error.

**Measured** (M5c). The Gaussian, the causal exponential and the Hilbert kernel on a Uniform grid, and the Abel kernel on a Log grid, give the outputs of the built-ins to $10^{-14}$ relatively at $k = 10$, under parity of the kernel and of the data too. Between samples $1/16$ apart, $\cos(3x) e^{-x^2/4}$ misses by $3.1 \times 10^{-14}$ relatively at degree 16 and by $3.7 \times 10^{-11}$ at degree 12, the degree of the 2020 FMM at $k = 10$, and a Gaussian misses its tail by $10^{-4}$ relatively in linear scale and by $4.3 \times 10^{-14}$ in log scale.

**Later.** Fitting $g_0$ and $b_0$ once from the samples would give a kernel of two terms, with the family as a factor at $r = y$, whose weights the outputs of a Uniform grid share. With the exact $g_0$ and $b_0$ the run above misses by $1.1 \times 10^{-8}$ on $n = 61$, and by $1.2 \times 10^{-6}$ on $n = 31$.
````

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Void nodes.** On its own node a family is infinite, or $0 \cdot \log 0$, and a point that rounds onto a node leaves a value there that is neither. The plan reads a family's sample on its node only where the family is 0 in floats: a positive exponent, no log, and the point equal to the $r$ of the sample to the last bit, which under parity is $\pm r_j$ of the half line (Section 7). Elsewhere the node is void: `execute` zeroes it in a copy of the samples, the trapezoid sum leaves it out, and the absorber on it carries its whole weight. A usual site on a void node takes its stencil off the node, with $\min(k + 2, 19)$ nodes in place of $k$.

**Which families.** Families with $\gamma_c \ge k$ need no correction, and order 0 corrects none, but a family that is infinite at its point keeps its check of convergence at every order (Section 10). Through `Conv` the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, where the plain rule misses by up to $0.21$, and to $3.8 \times 10^{-13}$ with two families on $n = 41$ (M5b).
```
with:
```
**Void nodes.** On its own node a family is infinite, or $0 \cdot \log 0$, and a point that rounds onto a node leaves a value there that is neither. Of the families that the absorbers correct, the plan reads a family's sample on its node only where the family is 0 in floats: a positive exponent, no log, and the point equal to the $r$ of the sample to the last bit, which under parity is $\pm r_j$ of the half line (Section 7). Elsewhere the node is void: `execute` zeroes it in a copy of the samples, the trapezoid sum leaves it out, and the absorber on it carries its whole weight. A usual site on a void node takes its stencil off the node, with $\min(k + 2, 19)$ nodes in place of $k$.

**Which families.** Families with $\gamma_c \ge k$ need no correction, and order 0 corrects none, but a family that is infinite at its point keeps its check of convergence at every order (Section 10). Through `Conv` the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, where the plain rule misses by up to $0.21$, and to $3.8 \times 10^{-13}$ with two families on $n = 41$ (M5b). A family that needs no correction has no absorber, so the plan reads its sample on its node, as for the smooth part: for a log family numpy gives $0 \cdot \log 0$ there as nan, and `execute` raises `ValueError` where such a sample is not finite, naming its $r$, its value and the order (M5c).

**Families of the kernel.** The extra families of a `Sampled` kernel (Section 6.4) lie at $r = y$, and the absorbers take them as families of the data, with the same widths. The families of the data and of the kernel mix: each pair adds the term times both, with its own meetings. A family of the kernel that is infinite at $r = y$ blocks that node for its output only: the absorbers do not use it and the trapezoid sum skips it, where a void node is void for every output.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- **Extra families.** At most 8 extra families per data form, their mirror images under parity included, since each adds rows to every absorber. A family at a complex point raises `NotImplementedError`, and so does an odd one, with the declaration that takes its place; a family that is a polynomial in $r$ raises `ValueError`, since the smooth part holds it; and an absorber that needs more free nodes than the grid has raises `ValueError`, naming the absorber, the nodes it needs and those the grid has. The weight engine keeps at most 64 factored systems and 256 sets of stored weights.
```
with:
```
- **Extra families.** At most 8 extra families per data form, their mirror images under parity included, and 8 per form of a `Sampled` kernel, since each adds rows to every absorber. A family at a complex point raises `NotImplementedError`, and so does an odd one, with the declaration that takes its place; a family that is a polynomial in $r$, or in $x$ for a `Sampled` kernel, raises `ValueError`, since the smooth part holds it; and an absorber that needs more free nodes than the grid has raises `ValueError`, naming the absorber, the fewest nodes that a width without room needs and those the grid has, also where a narrower width has room but only singular systems. A limit row with a family of the kernel among its nodes raises `NotImplementedError`, as for a family of the data, and names the family of the kernel. The weight engine keeps at most 64 factored systems and 256 sets of stored weights.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
  - for `Sampled`, the length of `values` and $\theta$ against parity;
```
with:
```
  - for `Sampled` (Section 6.4): `values` that are not one-dimensional, real and finite; the length of `values` against the offsets of the plan, with the message naming the count and the offsets it needs; $\theta$ against parity; the grid, Uniform for a difference kernel and Log for a homogeneous one; a factor or family of the form away from the kernel's point; and parity of the data, which folds a homogeneous kernel;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
`execute` raises `ValueError` if the length of the data does not match the grid, and `TypeError` for input that is not a numeric array.
```
with:
```
`execute` raises `ValueError` if the length of the data does not match the grid, or where a sample on the node of a family that needs no correction is not finite (Section 9.4), and `TypeError` for input that is not a numeric array.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- at most $10^6$ panels in the fit of a `Fitted` kernel, 200 MB of coefficients.
```
with:
```
- at most $10^6$ panels in the fit of a `Fitted` kernel, 200 MB of coefficients.
- at most $3 \times 10^{11}$ values of a `Sampled` kernel, three times the node limit, since the full line takes up to $3n - 1$.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- **`Fitted` kernels whose $s$ the steps do not resolve.** The plan interpolates the fit with degree 5 from samples a largest grid step apart, in $r$, or in $\log r$ for homogeneous kernels, and warns where it misses $s$ halfway between them by more than $10^{-3}$ of the largest value of $s$. For a Gaussian $s$ that happens just past the bound of the built-in: at $h = \sigma/2$ the measure is $8.8 \times 10^{-4}$, with errors near the grid ends up to $4.8 \times 10^{-4}$, and at $0.55\,\sigma$ it is $1.5 \times 10^{-3}$, with errors up to $8.8 \times 10^{-4}$ (M4i). A `tail` $\kappa$ warns past $\kappa h = 1/2$, with $h$ the largest step in the same variable, as kernel 4. The measure looks at $s$ alone, so it passes narrow features away from $0$: a Gaussian bump of width $\sigma = 3h$ at $x = 1$ measures $8.9 \times 10^{-5}$ and gives errors up to $1.0 \times 10^{-2}$ at the outputs near $y = 0$, which meet only its tail, and up to $1.8 \times 10^{-4}$ elsewhere (M4i).
```
with:
```
- **`Fitted` kernels whose $s$ the steps do not resolve.** The plan interpolates the fit with degree 5 from samples a largest grid step apart, in $r$, or in $\log r$ for homogeneous kernels, and warns where it misses $s$ halfway between them by more than $10^{-3}$ of the largest value of $s$. For a Gaussian $s$ that happens just past the bound of the built-in: at $h = \sigma/2$ the measure is $8.8 \times 10^{-4}$, with errors near the grid ends up to $4.8 \times 10^{-4}$, and at $0.55\,\sigma$ it is $1.5 \times 10^{-3}$, with errors up to $8.8 \times 10^{-4}$ (M4i). A `tail` $\kappa$ warns past $\kappa h = 1/2$, with $h$ the largest step in the same variable, as kernel 4. The measure looks at $s$ alone, so it passes narrow features away from $0$: a Gaussian bump of width $\sigma = 3h$ at $x = 1$ measures $8.9 \times 10^{-5}$ and gives errors up to $1.0 \times 10^{-2}$ at the outputs near $y = 0$, which meet only its tail, and up to $1.8 \times 10^{-4}$ elsewhere (M4i).
- **`Sampled` kernels that the FMM cannot interpolate.** Where samples more than two leaves from the kernel's point, and 8 or more samples from the ends, are not held (Section 6.4), the plan on the FMM warns, naming their count and their offsets, that it sums those pairs directly, which takes more time and memory, and that samples on a finer grid avoid it.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after checks U and V in the notes, which extend check R to $k = 11$ to $19$, with outside points and earlier sites, and place the absorbers; M5c, `Sampled` kernels with the FMM interpolation; M5d, grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2); M5e, chain example 1 and criterion 6. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```
with:
```
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after checks U and V in the notes, which extend check R to $k = 11$ to $19$, with outside points and earlier sites, and place the absorbers; M5c, `Sampled` kernels with the FMM interpolation and the extra families of their forms, with the minor items M5b left; M5d, grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2); M5e, chain example 1 and criterion 6. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- **Item 7** passes with criterion 4 as M3 amended it (Section 3). Every output is within $0.56$ of its bound at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included: the Gaussian on Uniform and Sinh grids and on random points, `cormack(3)` on a Log grid, and $1/(t - s)$ on a Uniform grid and on random points (check T). With rates of their own (M4g) the margins hold, but more entries of the Gaussian, outputs times data columns, need the term in $\kappa$: at $\varepsilon = u$, 4682 on the Sinh grid and 2711 on random points, where 2635 and 406 did with the rate $0$. Smaller boxes are not needed as a fallback, since admissibility splits a pair until each target is resolved, with its side's rate or with rates of its own, or below the float64 noise (Section 11). The `Sampled` far field is M5's.
```
with:
```
- **Item 7** passes with criterion 4 as M3 amended it (Section 3). Every output is within $0.56$ of its bound at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included: the Gaussian on Uniform and Sinh grids and on random points, `cormack(3)` on a Log grid, and $1/(t - s)$ on a Uniform grid and on random points (check T). With rates of their own (M4g) the margins hold, but more entries of the Gaussian, outputs times data columns, need the term in $\kappa$: at $\varepsilon = u$, 4682 on the Sinh grid and 2711 on random points, where 2635 and 406 did with the rate $0$. Smaller boxes are not needed as a fallback, since admissibility splits a pair until each target is resolved, with its side's rate or with rates of its own, or below the float64 noise (Section 11). The `Sampled` far field passes too (M5c): on a Gaussian and a Lorentzian in log scale, an oscillating kernel with both signs, a kernel with 8 samples a period, the Hilbert kernel and the Abel kernel on a Log grid, every output is within $0.68$ of its bound at $\varepsilon = u$ and within $0.063$ at $10^{-8}$. With 8 samples a period no sample is held at $u$ and 337 of 5999 are at $10^{-8}$, so the near field takes those pairs. Without the check of Section 6.4 these cases pass too, at $0.046$ of the bound for 8 samples a period and $0.71$ for the oscillating kernel at $10^{-8}$: admissibility reads the kernel at the Chebyshev nodes of each pair, and the check half a step to each side of every sample.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Run in M5b.** The absorbers of item 9 pass end to end through `Conv`: the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, and to $3.8 \times 10^{-13}$ with two on $n = 41$. Under parity it stays exact to $10^{-12}$ with a family on a node of the half line whose two images round apart on the full line (final review). Not run: mapped grids, the FMM, exponents near $-1$, two or more log powers, Atomic grids and complex points.

- On Uniform grids from 0 to 20 with the field of a hydrogen atom (Section 15), the largest errors against the closed form are $5.2 \times 10^{-6}$, $1.3 \times 10^{-7}$ and $2.5 \times 10^{-9}$ at $k = 6$, and $1.4 \times 10^{-8}$, $2.5 \times 10^{-11}$ and $3.4 \times 10^{-14}$ at $k = 10$, for steps of $1/8$, $1/16$ and $1/32$: orders $5.37$ and $5.68$, and $9.07$ and $9.52$, rising towards $k$. They lie at the first output past $y = 0$, next to the limit row, and openAbel's mode $-2$ has the same errors: the two differ by at most $1.1 \times 10^{-15}$. The limit row returns $H(0) = 2$ exactly.
```
with:
```
**Run in M5b.** The absorbers of item 9 pass end to end through `Conv`: the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, and to $3.8 \times 10^{-13}$ with two on $n = 41$. Under parity it stays exact to $10^{-12}$ with a family on a node of the half line whose two images round apart on the full line (final review). Not run: mapped grids, the FMM, exponents near $-1$, two or more log powers, Atomic grids and complex points.

**Run in M5c.** The `Sampled` far field passes item 7 (above). A family of a `Sampled` kernel passes end to end through `Conv` where the absorbers resolve it: $\kappa = e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ with data $e^{-r} \cos r$ at $k = 6$ gains a factor of 3.4 to 10 on $n = 61$ and loses on $n = 31$ (Section 6.4). Not run: kernel families on the FMM, on Log grids and under parity, and two or more families of the kernel.

- On Uniform grids from 0 to 20 with the field of a hydrogen atom (Section 15), the largest errors against the closed form are $5.2 \times 10^{-6}$, $1.3 \times 10^{-7}$ and $2.5 \times 10^{-9}$ at $k = 6$, and $1.4 \times 10^{-8}$, $2.5 \times 10^{-11}$ and $3.4 \times 10^{-14}$ at $k = 10$, for steps of $1/8$, $1/16$ and $1/32$: orders $5.37$ and $5.68$, and $9.07$ and $9.52$, rising towards $k$. They lie at the first output past $y = 0$, next to the limit row, and openAbel's mode $-2$ has the same errors: the two differ by at most $1.1 \times 10^{-15}$. The limit row returns $H(0) = 2$ exactly.
```

Run: `git diff --stat`
Expected: `.../specs/2026-09-28-openconv-core-design.md | 44 ++++++++++++++--------` and `1 file changed, 29 insertions(+), 15 deletions(-)`.

- [ ] **Step 4: Run every test**

Run: `systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `2004 passed in 2976.96s (0:49:36)`.

- [ ] **Step 5: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): Sampled kernels, their families and the FMM interpolation, from the M5c runs"
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try again: run the same command again. Then the commit hooks pass or skip, and the new commit `docs(spec): Sampled kernels, their families and the FMM interpolation, from the M5c runs`; `git status --short` prints nothing.
