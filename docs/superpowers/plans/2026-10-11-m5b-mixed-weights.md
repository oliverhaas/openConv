# M5b: Mixed Weights for Extra Families Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The extra families of the data form, `oc.Form(extra=[...])`, corrected on the samples with mixed weights at every order up to 19 (spec Sections 4.3, 8 and 9.4), with the widths and the 80-digit solve of check U and the absorbers of check V (notes Sections 12.13 and 12.14). This is the second part of milestone M5 (Section 17).

**Architecture:** Task 1 extends the weight engine. `weights/solve.py` solves mixed weights, minimum-norm through $A A^{\mathsf T}$ at 80 digits from moments of 40, and tells singular square systems from regular ones; `weights/problem.py` lets a problem carry families of its own and an earlier site carry its own problem with its families (`Earlier.of`); `weights/kinds.py` takes the weights of such stored earlier sites; and the new `weights/mixed.py` gives the rows of the conditions and the weights. Task 2 places the absorbers in `trapezoid.py`: one at each family point inside the summed range and one at each range end for the families beyond it, with the widths of check U, nearest-first stencils, the far-side rule, void nodes and void sites, and extra rows. It rejects the families that it cannot take, and `execute` zeroes the void nodes in a copy of the samples. Task 3 adds the guard, one `UserWarning` per plan where a mixed weight passes $10^9$, the weight class `mixed` in `summary`, the family points in the listing of the meeting points, and an error for limit rows near families. Task 4 mirrors the families under parity. Task 5 measures the exactness at orders 3, 4 and 6, two families and the plan times, and amends the spec.

**Tech Stack:** Python 3.14, NumPy, SciPy, mpmath (the moments at 40 digits and the solve at 80), pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 4.3, 7, 8, 9, 10, 13, 14, 17 and 18. The checks behind it are in `notes/end-corrections.md` (not tracked), Sections 12.13 (check U) and 12.14 (check V).

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of `0b6d0e5` with Python 3.14.8, NumPy 2.5.3, SciPy 1.18.1 and mpmath 1.4.1. That commit fixes the exponent sums of `check_convergent` (branch `fix-exponent-rounding`), and master takes it before this plan starts. The Expected lines come from that run. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed at the commits of Tasks 1 to 4 and after Task 5, the pre-commit hooks of M1 changed no file at any commit, and the checks of the commit guard (Global Constraints) passed on the whole branch. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`), and in a systemd scope with `MemoryMax=12G`, so that a run that grows past 12 GB is killed and leaves the rest of the machine alone. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty cache folder of its own (`tests/conftest.py`), while the shipped moments still come from the package, so the timings include only the moments that the package does not ship.

**Terms.**
- An extra family: a factor in `extra` of the data form, `oc.power(g, at=a, logs=l)`, which declares data $S (f_0 + R f_1)$ with $R = \lvert r - a \rvert^{g} \log^{l} \lvert r - a \rvert$ and $f_0$, $f_1$ smooth (spec Section 8). Its point $a$ is a real constant, between nodes, on a node, at a grid end or beyond one.
- Mixed weights: the weights $e_j$ of Section 4.3, which sum the smooth part and every family at once from the samples. Their rows, the conditions, are $\xi^m$ for $m < k$, and each family with each of its log powers times $\xi^m$ for $m < \lceil k - g \rceil$, less the rows of a family that the other rows imply, as a polynomial does (`solve.polynomial`).
- A width: the size of a stencil of mixed weights in multiples of the conditions. `mixed.END` holds the widths of one-sided sites by order, `mixed.LINE` those of two-sided sites, and `mixed.WIDTHS` the widths that a singular system steps up through.
- An absorber: a site with the factor 1 that the planner adds after a term's usual sites, at each family point inside the summed range, in the order of position, and at each range end for the families beyond it. It holds every point that the usual sites hold and takes them and the earlier absorbers as earlier sites, with their own problems (`Earlier.of`), so that its moments are what they leave over.
- Settled families: the families of the earlier absorbers, which an absorber keeps exact with zero right-hand sides. The on-node rule: an absorber on a node inside the summed range takes them as its own families instead, with the moments that the earlier sites leave over as right-hand sides.
- A void node: a family's own node whose sample the plan does not read, since the family is not 0 there in floats. `execute` zeroes it in a copy of the samples, the trapezoid sum leaves it out, and the absorber on it carries the node's whole weight. A void site: a usual site on a void node of its own, such as the end of the summed range at an output on an infinite family.
- Extra rows: the rows $\xi^k$ and $\xi^{k + 1}$ with zero right-hand sides, which an absorber takes where its own families all lie within one step of it and inside the hull of its stencil (`mixed.EXTRA`).
- The far-side rule: usual sites and absorbers keep their stencils off the far side of the family points outside the summed range that they do not hold.
- The guard: the warning where a mixed weight passes `mixed.GUARD`, $10^9$, the bound of check U.
- The plain error: the error of the plan without the family, on data without it.

## Global Constraints

- Extra families (Section 8): "- the extra families $R_e$: single factors, listed in `extra`." and "- The extra families are corrected on the samples with mixed weights (Section 9.4)." Tasks 2 to 4 correct them with absorbers (Spec changes for review, item 1).
- Mixed weights (Section 4.3): "The correction $h \sum_{j \in S} e_j \Phi_j$ corrects every family at once if" its moment conditions hold "for every $c$. That is $\lceil k - \gamma_c \rceil$ conditions for family $c$, which correct it to order $k + 1$ like the smooth part". Task 1 solves these rows (item 2).
- Local problem (Section 9.1): "- **Families:** for mixed weights only, the exponents and log powers of the extra families and their positions." and "The engine returns the weights: one set per power of $\log h$, or per tuple of powers where $w$ has logs at several points (Section 4.1), and for mixed weights the $e_j$ of Section 4.3." Task 1 puts the families into the problems of the absorbers.
- Widths (Section 9.4): "Orders above $10$ are not measured; M5 extends check R to them before it allows extra families there." Check U measured them to $k = 19$ (notes Section 12.13), and Task 2 takes its widths (item 2).
- Exponents of $k$ or more (Section 9.4): "Families with $\gamma_c \ge k$ need no correction." Task 2 gives them no absorber, and order 0 gives none to any family, while a family that is infinite at its point keeps its check of convergence at every order.
- Parity (Section 7): "- **Data forms.** On the full line the data form must be even or odd too: a factor at $\sigma \ne 0$ needs an equal factor at $-\sigma$, or the plan raises." Task 4 adds the mirror images of the extra families instead (item 10).
- Divergence (Section 10): "If a local problem diverges, for example when the exponents of points that coincide at an output add up to $-1$ or less, the planner raises (Section 13). It checks at every order, order 0 included." Task 1 counts the families in that check, and Task 2 pins it through `Conv` (the case `family-diverges`).
- Errors (Section 13): "**Errors.** `Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change." Each rejection of Tasks 2 and 3 names the family and what to change (items 7 and 8).
- Warnings (Section 13): "**Warnings.** `Conv` warns at plan time (`UserWarning`) where it plans but cannot vouch for the accuracy, with a message that says what to change." The guard of Task 3 names the absorber with the largest weight and suggests a lower order (item 6).
- Limits (Section 13): "Grids and kernels check their own parameters when they are made, and every count has an upper limit". Task 2 limits the families of a data form, and Task 1 the factored systems and stored weights that the engine keeps (item 7).
- Summary (Section 13): "- the sites in each weight class of Section 9.3, and for how many of their problems the process found the moments shipped or cached, or computed them, when it first needed them;" Task 3 counts the absorbers in a class of their own (item 9).
- Milestones (Section 17): "M5b, the extra families of data forms with mixed weights (Section 9.4), after a check in the notes that extends check R to $k = 11$ to $19$, with outside points and earlier sites". Checks U and V ran before this plan.
- Math to check (Section 18): "| 9 | Node count per order for extra families | Section 9.4 | square against minimum-norm weights under noise (check I) | sets the stencil width per family |". Task 5 runs item 9 end to end, through `Conv`.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error, and the slow workflow runs `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only. Every count and size has an upper limit with a clear `ValueError`; M5b adds `MAX_FAMILIES`, 8 extra families of a data form with their mirror images, and the caches `MAX_SOLVERS`, 64 factored systems, and `MAX_STORED`, 256 sets of stored weights.
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, the `git add` and the lint before the commit included, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, and in prose, outside inline code, words such as `should`, `may`, `ensure`, `once the`, `currently` and `appropriate`; the code and the prose of this plan pass it. Where the branch adds three or more tests, as from Task 1 on, it holds each new tree once with a note that lists them: commit the same tree again, which passes.
- Git: the branch `m5b-mixed-weights` from an up-to-date master, with one commit per task and no attribution lines in commit messages. No task pushes or starts a workflow: GitHub Actions bills this private repository's minutes, macOS at ten times the rate, and has refused to run since 2026-10-09 for billing. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **Samples on a family's node that are no zero.** On its own node a family is infinite, or $0 \cdot \log 0$, which floats give as nan, and a point that rounds onto a node, as $0.35$ does $5.5 \times 10^{-17}$ off node 7 of a grid with $h = 0.05$, leaves a value there that is neither 0 nor the family's limit. A reasonable person expects the plan to read no such sample and the sums to stay exact. Pinned in Task 2, Step 1, by the cases `nan-for-zero-times-a-log` and `point-snapped-onto-a-node` of `test_samples_on_a_family_that_is_off_zero_there_are_not_read`, and in Step 10, where only infinite families void their nodes and both cases fail.
2. **Two families, the later one on a node.** The trapezoid sum leaves the node of an absorber inside the summed range out, and with it the earlier families' samples there, so zero right-hand sides for them ask the weights to make up samples that the sum never read: weights of $10^{13}$ to $10^{16}$ and errors of $10^{-2}$ (check V). A reasonable person expects two families to sum as exactly as one. Pinned in Task 2, Step 1, by the cases `a-later-one-on-a-node` and `two-infinite-on-nodes` of `test_order_6_sums_data_with_families_exactly`, and in Step 13, where the on-node rule is gone and both fail.
3. **Families under parity.** On the full line a family at $a$ has its mirror image at $-a$, and the void node of an infinite family on the half line feeds two nodes of the full line. A reasonable person expects a family declared on the half line to sum as the full line sums it with both images. Pinned in Task 4, Step 1, by `test_parity_mirrors_the_extra_families_of_the_data`, and in Steps 8 and 9, where first the mirror images and then the mirrored void nodes are gone and the test fails.
4. **The caller's samples.** `execute` zeroes the void nodes, and doing that in the caller's array would change their data, an infinite sample into 0. A reasonable person expects `execute` to leave its input alone. Pinned in Task 2, Step 1, by `test_execute_leaves_the_callers_samples_alone`, and in Step 11, where the samples are no longer copied and the test fails.
5. **Mixed weights that lose digits, at many outputs.** At high orders or near grid ends the absorbers of every output can pass the guard, and a warning for each would bury the others. A reasonable person expects one warning that names the worst absorber and counts the rest. Pinned in Task 3, Step 1, by `test_mixed_weights_that_lose_digits_to_the_samples_warn_once`, and in Step 9, where each absorber warns and the test fails.

## Spec changes for review

Task 5 puts these changes into the spec, as blocks you can read there. The first ten need your decision.

1. **Absorbers** (Sections 9.1, 9.4 and 10). After a term's usual sites the planner adds an absorber at each family point inside the summed range, in the order of position, and one at each range end for the families beyond it. An absorber has the factor 1, holds every point that the usual sites hold, and takes the usual sites and the earlier absorbers as earlier sites, with their own problems, so that its moments are what they leave over. It keeps the families of the earlier absorbers exact with zero right-hand sides, except on a node inside the summed range, where it takes them as its own: the trapezoid sum leaves that node out, and with it their samples there. With zeros there two families at $k = 6$ missed by $1.2 \times 10^{-2}$ to $3.8 \times 10^{-2}$ with weights of $3.1 \times 10^{13}$ to $2.0 \times 10^{14}$, and with the rule by $1.1 \times 10^{-15}$ to $3.8 \times 10^{-13}$ (check V). **I recommend** accepting this. The alternative makes each family point a site like a data point, so that every later site within reach solves mixed weights at 80 digits.
2. **Widths and the solve** (Sections 4.3 and 9.4). The widths of check U, in multiples of the conditions: at one-sided sites 1 up to $k = 5$, 1.5 at 6, 2 at 7, 3 at 8, 4 at 9, 6 at 10 and 11, 8 at 12 to 14 and 12 from 15 on; at two-sided sites 1 up to $k = 7$, 1.5 at 8, 2 at 9 and 10, 3 at 11 to 14 and 6 from 15 on. The weights are the minimum-norm solution through $A A^{\mathsf T}$ with its rows scaled to their largest entry, at 80 digits from moments of 40, which stays within 1.06 times of a reference at 300 digits where a solve at 40 loses up to 48.5 times. A square system is singular where its determinant at 133 more bits moves by more than $10^{-3}$ relatively, which finds the 18 singular systems of check U's 360 and no other, and then the next width up serves. Families plan at every order up to 19. This replaces check R's table and its limit of $k \le 10$. **I recommend** accepting this. The alternative keeps check R's widths and allows families only up to $k = 10$.
3. **Void nodes and void sites** (Sections 9.4 and 10). The plan reads a family's sample on its own node only where the family is 0 in floats: a positive exponent, no log, and the point equal to the node to the last bit. Elsewhere the node is void: `execute` zeroes it in a copy of the samples, the trapezoid sum leaves it out, and the absorber on it carries the node's whole weight. A usual site on a void node of its own takes its stencil off that node, with $\min(k + 2, 19)$ nodes in place of $k$: at $n = 81$ the largest error on smooth data then falls from $2.4 \times 10^{-7}$ to $3.6 \times 10^{-8}$ at $k = 3$. **I recommend** accepting this. The alternatives void every family node, which loses digits where the plan could read the zero, $1.1 \times 10^{-5}$ against $1.5 \times 10^{-7}$ at $k = 4$ for a family at the grid start, or only those of infinite families, which reads the value that a point $5.5 \times 10^{-17}$ off a node leaves there, $1.0 \times 10^{-4}$ against $1.5 \times 10^{-7}$ (check V).
4. **Extra rows** (Section 9.4). An absorber whose own families all lie within one step of it, inside the hull of its stencil, takes the rows $\xi^k$ and $\xi^{k + 1}$ with zero right-hand sides, as a pair, since one alone is singular around a void node. For $\gamma = -\tfrac12$ on a node at $k = 2$ to 5 they bring the error from 3.8 to 2500 times the plain error down to 0.55 to 150 times. **I recommend** accepting this. The alternative goes without them.
5. **Stencils** (Section 9.1). Absorbers take the nearest free nodes on both sides, the right one on a tie, at range ends too. Usual sites and absorbers keep off the far side of the family points outside the summed range that they do not hold, unless the grid then has too few nodes. Where a stencil finds no room, the extra rows go first, then the far-side rule, then the width, down to narrower widths. **I recommend** accepting this. The alternative takes the summed side first, as check U did at ends: at $n = 41$, $k = 6$ and $\gamma = \tfrac12$ on the node $0.5$ the error is $5.1 \times 10^{-9}$ against $9.7 \times 10^{-11}$.
6. **One warning per plan** (Section 13). Where a mixed weight passes $10^9$, the plan warns once, naming the absorber with the largest weight, its $r$ and $y$, the digits lost, how many more absorbers pass, and that a lower order loses fewer. **I recommend** accepting this. The alternative warns for each absorber, at every output of a plan whose family lies at a grid end at high order.
7. **Limits and rejections** (Section 13). A data form takes at most 8 extra families, their mirror images under parity included, since each adds rows to every absorber. A family at a complex point raises `NotImplementedError`, and so does an odd family, with the declaration that takes its place; a family that is a polynomial in $r$ raises `ValueError`, since the smooth part holds it; a family whose exponent adds up to $-1$ or less with the points that meet it raises the error of a divergent output; and a family whose absorber needs more nodes than the grid has raises `ValueError`, naming the absorber and the nodes. The engine keeps at most 64 factored systems and 256 sets of stored earlier weights. **I recommend** accepting this. The alternative sets no limit on the families, against the rule that every count has one.
8. **Limit rows near families** (Section 8). Where a limit row interpolates the data on nodes around an extra family, the planner raises `NotImplementedError` with a hint to the other output shift. **I recommend** accepting this. The alternative builds mixed limit rows, which check V did not run.
9. **Reports** (Sections 9.3 and 13). `summary` counts the absorbers in a weight class of their own, `mixed`, and the listing of the meeting points takes each family point as a data point. **I recommend** accepting this. The alternative leaves the families out of the listing, which then misses the meetings that they bring.
10. **Parity mirrors the families** (Section 7). Under parity the plan adds the mirror image at $-a$ of each family at $a \ne 0$, and voids the half-line samples that feed the void nodes of the full line. **I recommend** accepting this. The alternative asks the user to declare the mirror images, as for the factors of a data form.
11. **Descriptive changes** carry the items above into the spec: Section 4.3 the weights and errors of check U up to $k = 19$; Section 8 the absorbers; Section 9.1 the families of a local problem and the stencils of absorbers; Section 9.3 the class `mixed` with its plan times; Section 9.4 rewritten from checks U and V; Section 10 the families in the check of convergence; Section 13 the rejections, the limit of 8 families, the guard and the class in `summary`; Section 14 the tests of the families; Section 17 the M5b sentence; Section 18 item 9, with a run in M5b.

---

### Task 1: Mixed weights in the weight engine

**Files:**
- Create: `src/openconv/weights/mixed.py`
- Modify: `src/openconv/weights/solve.py` (the solve of mixed weights after `solve`)
- Modify: `src/openconv/weights/problem.py` (`Problem.__init__` and `Earlier`, their checks, keys and kinds)
- Modify: `src/openconv/weights/kinds.py` (`compute`, `boundary`, `later`, `correction`, and the weights of stored earlier sites)
- Create: `tests/weights/test_mixed.py`
- Modify: `tests/weights/test_problem.py` (`test_problem_rejects`, `test_kinds`, and four new tests)
- Modify: `tests/weights/test_later.py` (one new test)
- Add to git: `docs/superpowers/plans/2026-10-11-m5b-mixed-weights.md`

**Interfaces:**
- Consumes, from M1 to M5a and the fix of the exponent sums:
  - `openconv.weights.Factor(alpha, at=0, logs=0, *, odd=False, unit=1, lift=0)`, with `trivial`, `singular`, `point`, `moved(shift)`, `merged(other)` and `canon()`; its `alpha` is tied, so sums that miss an integer by rounding take that integer;
  - `Problem(factor=None, theta=0, sides=(1, -1), earlier=(), outside=(), *, lifted=())`, with `kind`, `key`, `range`, `product`, `logged` and `reduced(logs)`; `Earlier(factor, sides, stencil, k=0, *, lifted=(), outside=())`, an earlier site of a later one;
  - `openconv.weights.moments(problem)`, the 40-digit moments $Z_m$ for $m < $ `COUNT`, cached; `kinds.compute(problem)`, the same uncached; `solve(moments, stencil, theta, k=None)`, the weights of a plain site; `tables.powers(problem)`, the tuples of log powers of its weight sets;
  - in `openconv.weights.routes`: `CTX`, `LOCK`, `DPS = 40`, `Mp`, `num(x)` and `value(factors, x)`, the product of the factors at a number.
- Produces:
  - in `openconv.weights.solve`: `type Row = tuple[Factor | None, int]`, the row $\xi^m$, times a family with one log power where not `None`; `rows(families, k, nodes, extra=0) -> tuple[Row, ...]`; `targets(found, conditions, k) -> list[Mp]`; `quiet(settled) -> set[Factor]`; `solver(conditions, nodes, prec) -> Solver | None`, cached for `MAX_SOLVERS = 64` systems; `mixed(rows_moments, conditions, nodes) -> list[Mp]`; and the constants `SINGULAR = 1e30`, `CHECK = 133` and `MOVED = 1e-3`;
  - `openconv.weights.mixed`: `singular(families, k, nodes, extra=0) -> bool`; `by_powers(problem, families, stencil, k, settled=(), *, extra=0) -> dict[tuple[int, ...], list[Mp]]`, the weights at the working precision; `weights(...)` with the same arguments, the weights rounded to double as `tables.weights` gives them; and `needed(problem, families, stencil, k, settled=()) -> list[Problem]`, the problems whose moments `weights` loads;
  - `Problem(..., family=None)`, the problem of a row of mixed weights, with `families`, `with_family(f)`, `whole` and `rest(idx)`;
  - `Earlier(..., families=(), settled=(), extra=0, problem=None)` and `Earlier.of(problem, at, stencil, k, *, families=(), settled=(), extra=0)`, an earlier site whose weights come from its own problem as the planner built it, mixed where it has families;
  - in `openconv.weights.kinds`: `stored_weights(e, prec)`, cached for `MAX_STORED = 256` sites, and `earlier_weights(derived, e)`.

**Decisions.**
- The rows (Spec changes for review, item 2). `rows` takes $\xi^m$ for $m < k + $ `extra`, then for each family with exponent $\alpha$, and each log power up to its own, the family times $\xi^m$ for $m < \lceil k - \alpha \rceil$, as Section 4.3 counts them. It leaves out a family that the other rows imply on the nodes: one that is a polynomial there, as $\lvert \xi - a \rvert^2$ is, or a polynomial times a lower family at its point with the same log power. Such a row repeats another, and the system would be singular.
- The right-hand sides. `targets` takes the moments $Z_m$ of the problem for the rows of $\xi^m$ with $m < k$, and those of `with_family(f)`, the problem times the family, for the rows of family $f$. The extra rows $\xi^m$ with $m \ge k$ take 0: there the weights add nothing to the error of the smooth part (item 4). The rows of a settled family take 0 too (`quiet`), since the earlier sites made the rule exact for it (item 1, in Task 2).
- The solve (item 2). `scaled_rows` divides each row by its largest entry. A square system takes its LU factors; a system with more nodes than rows takes the minimum-norm solution through the LU factors of $A A^{\mathsf T}$. `mixed` solves at the precision of the moments plus `DPS`, 80 digits from moments of 40, as check U did, and rounds back. `solver` keeps the factored system by its rows and nodes, since each tuple of log powers, and each row problem of a later site, solves the same system again.
- Singular systems. Symmetric nodes make some square systems singular, but rounding leaves their pivots tiny and nonzero, so LU does not fail. `solver` takes the absolute determinant at the working precision and at `CHECK = 133` more bits; where it moves by more than `MOVED = 1e-3` relatively, or LU fails, the system is singular and `solver` returns `None`. In check U singular systems moved by $10^{39}$ or more and regular ones by $10^{-59}$ at $k \le 7$ and $4 \times 10^{-16}$ at $k = 19$. `mixed` raises `ValueError` for a singular system and for weights above `SINGULAR = 1e30`, which check U's regular ones never neared (they reach $6 \times 10^4$). `mixed.singular` lets the planner of Task 2 widen a stencil before it solves.
- The problem of a row. `Problem(..., family=f)` is the site's problem times the family $f$, whose moments are the right-hand sides of $f$'s rows. A family at the site's own point merges into the site's factor, so the row shares the moments of a plain site. `check_families` takes only real points, no odd families, and a family with an exponent or a log. The check of convergence counts the earlier sites at the site's own point, which Task 2 puts there: an absorber on a kernel point takes the usual site there as an earlier one.
- Stored earlier sites (item 1). An absorber of Task 2 takes the usual sites and the earlier absorbers as earlier sites, and their weights come from their own problems as the planner built them: `Earlier.of` keeps the problem, and `stored_weights` computes the weights from it, mixed with the site's families, settled families and extra rows where it has them, and keeps them by precision, since every row problem of the absorber takes them again. `rest(idx)` gives the factors that the later problem holds and the earlier site's own problem does not, through `quotient` of the merged factors (`whole`), times the family of the row. A rebuilt earlier site, from the later problem's factors, would miss the families of the stored one and its own extra rows.
- Positions. Stored earlier sites can share a point with each other, and with the site, where they sum over the same sides: an absorber on a kernel point is such a case. A point then holds at most one factor. A family inside the summed range away from the sites raises `ValueError`, since the planner puts an absorber on every such point. The earlier sites at the site's own point do not cut the summed range (`summed`).
- Kinds. A problem with a stored earlier site is a `later` one, never a `boundary` one, whose route rebuilds the earlier sites from the product; a problem with a family and no earlier sites is an `outside` one. The keys hold the families, the settled families, the extra rows and the key of a stored problem, so that the cache tells the problems apart.
- The tests. `test_mixed.py` checks that `singular` tells two singular systems from a regular one, where two rows tie for the pivot, and that the weights meet each row: the smooth part below $k$, zero on the extra rows, and the family's moments or zero for a settled family. `test_problem.py` adds five rejections of problems and three of earlier sites, four kinds, a family at the site's point, and the keys of later sites and of rows. `test_later.py` checks that a stored earlier site gives the moments of the rebuilt one below its order.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-11-m5b-mixed-weights.md` only; then the last commit `0b6d0e5 fix(weights): take exponent sums that miss an integer by rounding as that integer` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m5b-mixed-weights`
Expected: `Switched to a new branch 'm5b-mixed-weights'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-11-m5b-mixed-weights.md
git commit -q -m "docs: add the M5b plan (mixed weights for extra families)"
git log --oneline -1
```
Expected: the commit hooks pass or skip, and the new commit `docs: add the M5b plan (mixed weights for extra families)`.

- [ ] **Step 3: Write the failing tests of the problems**

In `tests/weights/test_problem.py`, replace:
```python
GUARD = (Earlier(Factor(0, -3), (1,), [0], outside=(Factor(-HALF, -5),)),)  # a range end that holds the point beyond
```
with:
```python
GUARD = (Earlier(Factor(0, -3), (1,), [0], outside=(Factor(-HALF, -5),)),)  # a range end that holds the point beyond
STORED = Earlier.of(Problem(Factor(-HALF)), Fraction(-3), [0], 1)  # an earlier site with its own problem
```

In `tests/weights/test_problem.py`, replace:
```python
        ({"factor": Factor(HALF), "sides": (-1,), "earlier": GUARD}, "holds an outside point that the site does not"),
```
with:
```python
        ({"factor": Factor(HALF), "sides": (-1,), "earlier": GUARD}, "holds an outside point that the site does not"),
        ({"family": Factor(HALF, 2)}, "a family lies in the summed range away from the sites"),
        ({"sides": (1,), "family": Factor(HALF, -2, odd=True)}, "an extra family needs a real point, no odd version"),
        ({"sides": (1,), "family": Factor(0, -2)}, "an extra family needs a real point, no odd version"),
        ({"earlier": (STORED, STORED)}, "the earlier sites at -3 hold more than one factor there"),
        ({"theta": HALF, "earlier": (STORED,)}, "an earlier site's own problem has other nodes than the site's"),
```

In `tests/weights/test_problem.py`, replace:
```python
        Problem(**kwargs)
```
with:
```python
        Problem(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"extra": 2}, "takes extra rows of xi\\^m only with families of its own"),
        ({"problem": Problem(Factor(HALF))}, "an earlier site's own problem must have its factor and sides"),
        ({"families": (Factor(HALF, -4, lift=1),)}, "an extra family needs a real point"),
    ],
)
def test_earlier_site_rejects(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Earlier(Factor(-HALF, -3), (1, -1), [0], **kwargs)
```

In `tests/weights/test_problem.py`, replace:
```python
        (Problem(Factor(0), 0, (1,), outside=(Factor(-2, 3, lift=12), Factor(-HALF, -2))), "outside"),
```
with:
```python
        (Problem(Factor(0), 0, (1,), outside=(Factor(-2, 3, lift=12), Factor(-HALF, -2))), "outside"),
        (Problem(Factor(-HALF), 0, (1,), family=Factor(HALF, -2)), "outside"),
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, family=Factor(HALF, -3)), "boundary"),
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, family=Factor(HALF, 2)), "later"),
        (Problem(Factor(0), 0, (-1,), earlier=(STORED,)), "later"),
```

In `tests/weights/test_problem.py`, replace:
```python
    assert problem.kind == kind
```
with:
```python
    assert problem.kind == kind


def test_a_family_at_the_site_merges_into_its_factor():
    """The row of a family at the site's own point is the plain site times the family, with its moments."""
    assert Problem(Factor(-HALF), HALF, (1,), family=Factor(HALF)).key == Problem(Factor(0), HALF, (1,)).key
```

In `tests/weights/test_problem.py`, replace:
```python
    assert later() != later(Factor(-HALF, -5))
```
with:
```python
    assert later() != later(Factor(-HALF, -5))


def test_a_later_site_key_holds_the_mixed_weights_of_its_earlier_sites():
    def later(**mixed):
        e = Earlier(Factor(-HALF, -3), (1, -1), range(-3, 3), **mixed)
        return Problem(Factor(HALF), 0, (1, -1), earlier=(e,)).key

    family = Factor(HALF, -4)
    keys = {later(), later(families=(family,)), later(families=(family,), extra=2), later(settled=(family,))}
    assert len(keys) == 4


@pytest.mark.parametrize(
    ("sides", "earlier", "at"),
    [((1,), (), -3), ((-1,), EARLIER, -3), ((-1,), EARLIER, 3)],
    ids=["outside", "boundary", "later"],
)
def test_a_row_key_holds_its_family(sides, earlier, at):
    def row(family):
        return Problem(Factor(0), 0, sides, earlier, family=family).key

    assert len({row(None), row(Factor(HALF, at)), row(Factor(3 * HALF, at))}) == 3
```

- [ ] **Step 4: Write the failing tests of the mixed weights and of stored earlier sites**

Create `tests/weights/test_mixed.py`:
```python
"""Mixed weights of extra families of the data (spec Sections 4.3 and 9.4)."""

from fractions import Fraction

import pytest

from openconv.weights import Factor, Problem, mixed, moments
from openconv.weights.routes import CTX, num, value

HALF = Fraction(1, 2)
K = 4


@pytest.mark.parametrize(
    ("at", "k", "nodes", "extra", "expected"),
    [
        (Fraction(1), 2, range(-1, 3), 0, False),  # two rows tie for the pivot: rounding picks either
        (Fraction(1, 2), 3, range(-2, 4), 0, True),  # symmetric nodes: four even rows, three even dimensions
        (Fraction(1, 2), 5, range(-5, 7), 2, True),  # seven even rows, six even dimensions, and no pivot is zero
    ],
)
def test_singular_tells_singular_systems_from_regular_ones(at, k, nodes, extra, expected):
    family = Factor(Fraction(1, 2), at=at)
    assert mixed.singular([family], k, [Fraction(j) for j in nodes], extra) is expected


@pytest.mark.parametrize(("families", "settled", "extra"), [((Factor(HALF),), (), 2), ((), (Factor(HALF),), 0)])
def test_mixed_weights_meet_each_row(families, settled, extra):
    """A grid end at the family's point, between nodes: exact for the smooth part below k and for the family, zero on
    the extra rows of xi^m, and zero on the rows of a family that earlier sites settled."""
    site = Problem(Factor(0), HALF, (1,))
    stencil = range(10)
    d = mixed.by_powers(site, families, stencil, K, settled, extra=extra)[()]
    nodes = [num(j + HALF) for j in stencil]
    smooth, family = moments(site), moments(site.with_family(Factor(HALF)))
    for m in range(K + extra):
        target = -smooth[m] if m < K else 0
        assert abs(CTX.fsum(w * x**m for w, x in zip(d, nodes, strict=True)) - target) < 1e-30
    for m in range(K):
        target = -family[m] if families else 0
        got = CTX.fsum(w * value([Factor(HALF)], x) * x**m for w, x in zip(d, nodes, strict=True))
        assert abs(got - target) < 1e-30
```

In `tests/weights/test_later.py`, replace:
```python
    assert order(*change) >= K + 1 - 0.3
```
with:
```python
    assert order(*change) >= K + 1 - 0.3


def test_an_earlier_site_with_its_own_problem_gives_the_moments_of_the_rebuilt_one():
    """The far end of abel_far_end, its earlier site stored (spec 9.4): the later route agrees with the grid end's
    below the order of the earlier site, where its weights are exact."""
    n, big_n = 8, Fraction(24)
    lin = Problem(Factor(-HALF), 0, (1,), outside=(Factor(1, -n), Factor(-HALF, -2 * n)))
    rebuilt = Earlier(Factor(-HALF, -big_n), (1,), s_plus(K), outside=[f.moved(big_n) for f in lin.outside])
    stored = Earlier.of(lin, -big_n, s_plus(K), K)
    outside = [f.moved(big_n) for f in lin.outside]
    plain, kept = (Problem(Factor(0), 0, (-1,), earlier=(e,), outside=outside) for e in (rebuilt, stored))
    assert (plain.kind, kept.kind) == ("boundary", "later")
    a, b = compute(plain)[:K], compute(kept)[:K]
    assert max(abs(x - y) for x, y in zip(a, b, strict=True)) < 1e-30 * max(abs(x) for x in a)
```

- [ ] **Step 5: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_problem.py tests/weights/test_mixed.py tests/weights/test_later.py`
Expected: `2 deselected, 2 errors in 0.12s`. The collection of `tests/weights/test_problem.py` stops at `AttributeError: type object 'Earlier' has no attribute 'of'`, and that of `tests/weights/test_mixed.py` at `ImportError: cannot import name 'mixed' from 'openconv.weights'`.

- [ ] **Step 6: Solve mixed weights**

In `src/openconv/weights/solve.py`, replace:
```python
"""Linear solves (spec Section 4.1): the weights d_j with sum_j d_j (j + theta)^m = -Z_m for m < k."""

from typing import TYPE_CHECKING

from openconv.weights.problem import Number, exact
from openconv.weights.routes import CTX, LOCK, Mp, num

if TYPE_CHECKING:
    from collections.abc import Sequence
```
with:
```python
"""Linear solves (spec Sections 4.1 and 4.3): the weights d_j with sum_j d_j (j + theta)^m = -Z_m for m < k, and the
mixed weights, exact for extra families of the data too."""

import functools
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING

from openconv.weights.problem import Factor, Number, exact
from openconv.weights.routes import CTX, LOCK, Mp, num, value

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

MAX_SOLVERS = 64  # factored systems of mixed weights kept: a later site reuses an earlier site's for each of its rows
SINGULAR = 1e30  # mixed weights this large come from a singular system: check U's regular ones reach 6e4
CHECK = 133  # bits: a square system whose determinant moves at this much more precision is singular
MOVED = 1e-3  # relative: singular ones move by 1e39 or more in check U, regular ones by 1e-59 at k <= 7, 4e-16 at 19

type Row = tuple[Factor | None, int]  # xi^m, times a family with one log power where not None
```

In `src/openconv/weights/solve.py`, replace:
```python
        return list(a.T * CTX.lu_solve(a * a.T, b))
```
with:
```python
        return list(a.T * CTX.lu_solve(a * a.T, b))


def polynomial(d: Fraction, at: Fraction, nodes: Sequence[Fraction]) -> bool:
    """|xi - at|^d is a polynomial on the nodes: d an even whole number, or a whole one with every node on one side."""
    if d < 0 or d.denominator != 1:
        return False
    return d % 2 == 0 or all(x >= at for x in nodes) or all(x <= at for x in nodes)


def rows(families: Sequence[Factor], k: int, nodes: Sequence[Fraction], extra: int = 0) -> tuple[Row, ...]:
    """The conditions of mixed weights of order k (spec 4.3): xi^m for m < k + extra, and each family with every log
    power up to its own times xi^m for m < k - gamma, but none that other conditions imply on the nodes."""
    single = list(dict.fromkeys(replace(f, logs=i) for f in families for i in range(f.logs + 1)))
    out: list[Row] = [(None, m) for m in range(k + extra)]
    for g in single:  # none that is a polynomial times 1 or times a lower family at its point with its log power
        lower = [h.alpha for h in single if h.point == g.point and h.logs == g.logs and h.alpha < g.alpha]
        if not any(polynomial(g.alpha - a, g.at, nodes) for a in (lower if g.logs else [*lower, Fraction(0)])):
            out += [(g, m) for m in range(math.ceil(k - g.alpha))]
    return tuple(out)


def targets(found: Mapping[Factor | None, Sequence[Mp]], conditions: Sequence[Row], k: int) -> list[Mp]:
    """The moments of the conditions, but zero for xi^m from m = k on: there the weights add nothing to the error of
    the smooth part (spec 9.4)."""
    return [CTX.zero if f is None and m >= k else found[f][m] for f, m in conditions]


def quiet(settled: Sequence[Factor]) -> set[Factor]:
    """The rows of settled families, each log power: earlier sites made the rule exact for them, so their moments
    vanish."""
    return {replace(f, logs=i) for f in settled for i in range(f.logs + 1)}


@dataclass(frozen=True)
class Solver:
    """A system of mixed weights, factored: its rows scaled to their largest entry, and the LU factors of the square
    system or of its Gram matrix. Then each set of moments costs two triangular solves."""

    scaled: Mp  # a CTX matrix, rows by nodes
    scales: tuple[Mp, ...]
    lu: tuple[Mp, list[int]]

    def __call__(self, moments: Sequence[Mp]) -> list[Mp]:
        """The weights for Z of each row, at the precision the solver was built at, as lu_solve and solve()."""
        with CTX.extraprec(10):
            b = CTX.matrix([-z / s for z, s in zip(moments, self.scales, strict=True)])
            y = CTX.U_solve(self.lu[0], CTX.L_solve(self.lu[0], b, self.lu[1]))
        if self.scaled.rows == self.scaled.cols:
            return list(y)
        return list(self.scaled.T * y)


def scaled_rows(conditions: tuple[Row, ...], nodes: tuple[Fraction, ...]) -> tuple[Mp, list[Mp]]:
    """The matrix of the conditions on the nodes, each row divided by its largest entry, and those entries."""
    a = CTX.matrix(  # xi^m, times the family, which is 0 on its point for alpha > 0
        [[num(x) ** m * (CTX.one if f is None else value([f], num(x))) for x in nodes] for f, m in conditions],
    )
    scales = []
    for i in range(a.rows):
        s = max(abs(a[i, j]) for j in range(a.cols))
        scales.append(s)
        for j in range(a.cols):
            a[i, j] /= s
    return a, scales


def determinant(a: Mp) -> Mp | None:
    """The absolute determinant of a square matrix from its LU factors, None where LU fails. Unlike a single pivot,
    no tie that rounding breaks between rows changes it."""
    try:
        lu, _ = CTX.LU_decomp(a.copy())
    except ZeroDivisionError:
        return None
    return abs(CTX.fprod(lu[i, i] for i in range(lu.rows)))


@functools.lru_cache(maxsize=MAX_SOLVERS)
def solver(conditions: tuple[Row, ...], nodes: tuple[Fraction, ...], prec: int) -> Solver | None:
    """The factored system of the conditions on the nodes at prec bits, or None where it is singular: a square one
    whose determinant moves with the precision (spec 9.4)."""
    with LOCK, CTX.workprec(prec):
        a, scales = scaled_rows(conditions, nodes)
        g = a if a.rows == a.cols else a * a.T
        try:
            with CTX.extraprec(10):
                lu = CTX.LU_decomp(g.copy())
        except ZeroDivisionError:
            return None
        if a.rows == a.cols:
            with CTX.extraprec(CHECK):
                fine = determinant(scaled_rows(conditions, nodes)[0])
            coarse = determinant(a)
            if fine is None or coarse is None or abs(coarse - fine) > MOVED * fine:
                return None
        return Solver(a, tuple(scales), lu)


def mixed(rows_moments: Sequence[Mp], conditions: Sequence[Row], nodes: Sequence[Fraction]) -> list[Mp]:
    """Mixed weights on the nodes from Z of each row, at the context's precision; ValueError where singular."""
    found = solver(tuple(conditions), tuple(nodes), CTX.prec)
    if found is None:
        raise ValueError("the system of mixed weights is singular: a wider stencil takes it")
    out = found(rows_moments)
    if max(abs(d) for d in out) > SINGULAR:
        raise ValueError(f"the mixed weights reach {CTX.nstr(max(abs(d) for d in out), 3)}: the system is singular")
    return out
```

- [ ] **Step 7: Let problems carry families and stored earlier sites**

In `src/openconv/weights/problem.py`, replace:
```python
"""Local problems of the weight engine (spec Section 9.1), in grid units and exact arithmetic."""

import hashlib
```
with:
```python
"""Local problems of the weight engine (spec Section 9.1), in grid units and exact arithmetic."""

import functools
import hashlib
```

In `src/openconv/weights/problem.py`, replace:
```python
    factors of its complex points, lifted off the axis, and the outside points that its own problem holds."""
```
with:
```python
    factors of its complex points, lifted off the axis, the outside points its own problem holds, its extra families
    (spec 9.4), the settled ones whose moments vanish, and its own problem where the engine cannot rebuild it."""
```

In `src/openconv/weights/problem.py`, replace:
```python
    outside: tuple[Factor, ...]

    def __init__(  # noqa: PLR0913
```
with:
```python
    outside: tuple[Factor, ...]
    families: tuple[Factor, ...]
    settled: tuple[Factor, ...]
    extra: int  # its rows of xi^m past k, whose moments it takes as zero (spec 9.4)
    problem: Problem | None  # in its own frame: the engine takes its weights from it as they are

    def __init__(  # noqa: PLR0913
```

In `src/openconv/weights/problem.py`, replace:
```python
        outside: Sequence[Factor] = (),
    ) -> None:
```
with:
```python
        outside: Sequence[Factor] = (),
        families: Sequence[Factor] = (),
        settled: Sequence[Factor] = (),
        extra: int = 0,
        problem: Problem | None = None,
    ) -> None:
```

In `src/openconv/weights/problem.py`, replace:
```python
            raise ValueError(f"an earlier site needs 1 <= k <= {len(stencil)} distinct stencil nodes, got k = {k}")
```
with:
```python
            raise ValueError(f"an earlier site needs 1 <= k <= {len(stencil)} distinct stencil nodes, got k = {k}")
        if extra < 0 or (extra and not families):
            raise ValueError(f"an earlier site takes extra rows of xi^m only with families of its own, got {extra}")
```

In `src/openconv/weights/problem.py`, replace:
```python
        check_convergent(factor, self.sides)

    def moved(self, shift: Fraction) -> Earlier:
        lifted, outside = (tuple(f.moved(shift) for f in fs) for fs in (self.lifted, self.outside))
        return Earlier(self.factor.moved(shift), self.sides, self.stencil, self.k, lifted=lifted, outside=outside)
```
with:
```python
        object.__setattr__(self, "families", check_families(families))
        object.__setattr__(self, "settled", check_families(settled))
        object.__setattr__(self, "extra", int(extra))
        object.__setattr__(self, "problem", problem)
        check_convergent(factor, self.sides)
        if problem is not None and (problem.factor.alpha, problem.factor.logs, problem.sides) != (
            factor.alpha,
            factor.logs,
            self.sides,
        ):
            raise ValueError("an earlier site's own problem must have its factor and sides")

    @classmethod
    def of(  # noqa: PLR0913
        cls,
        problem: Problem,
        at: Fraction,
        stencil: Sequence[int],
        k: int,
        *,
        families: Sequence[Factor] = (),
        settled: Sequence[Factor] = (),
        extra: int = 0,
    ) -> Earlier:
        """The earlier site at `at` whose weights come from its own problem, as the planner built it (spec 9.4)."""
        lifted, outside = ([f.moved(-at) for f in fs] for fs in (problem.lifted, problem.outside))
        factor = problem.factor.moved(-at)
        return cls(
            factor,
            problem.sides,
            stencil,
            k,
            lifted=lifted,
            outside=outside,
            families=families,
            settled=settled,
            extra=extra,
            problem=problem,
        )

    def moved(self, shift: Fraction) -> Earlier:
        lifted, outside, families, settled = (
            tuple(f.moved(shift) for f in fs) for fs in (self.lifted, self.outside, self.families, self.settled)
        )
        return Earlier(
            self.factor.moved(shift),
            self.sides,
            self.stencil,
            self.k,
            lifted=lifted,
            outside=outside,
            families=families,
            settled=settled,
            extra=self.extra,
            problem=self.problem,
        )
```

In `src/openconv/weights/problem.py`, replace:
```python
        return (*out, ("outside", tuple(f.canon() for f in self.outside))) if self.outside else out
```
with:
```python
        out = (*out, ("outside", tuple(f.canon() for f in self.outside))) if self.outside else out
        out = (*out, ("families", tuple(f.canon() for f in self.families))) if self.families else out
        out = (*out, ("settled", tuple(f.canon() for f in self.settled))) if self.settled else out
        out = (*out, ("extra", self.extra)) if self.extra else out
        return (*out, ("problem", self.problem.key)) if self.problem is not None else out


def check_families(factors: Sequence[Factor]) -> tuple[Factor, ...]:
    """Extra families of the data: real points, each one family, in the order given."""
    if any(f.lift or f.trivial or f.odd for f in factors):
        raise ValueError("an extra family needs a real point, no odd version and an exponent or a log")
    return tuple(factors)
```

In `src/openconv/weights/problem.py`, replace:
```python
        if len(on) == 1:
```
with:
```python
        if len(on) == 1 and at != 0:  # one at the site itself shares its sides
```

In `src/openconv/weights/problem.py`, replace:
```python
    return tuple(at[p] for p in sorted(at) if not at[p].trivial)
```
with:
```python
    return tuple(at[p] for p in sorted(at) if not at[p].trivial)


def quotient(a: Sequence[Factor], b: Sequence[Factor]) -> list[Factor]:
    """The factors of a over those of b, point by point: b holds no point and no log that a lacks."""
    mine = {f.point: f for f in merge(a)}
    out = dict(mine)
    for f in merge(b):
        g = mine.get(f.point)
        if g is None or g.logs < f.logs or (f.logs and g.logs > f.logs and g.unit != f.unit):
            raise ValueError(f"an earlier site holds the factor {f} at {f.at}, which the site does not hold")
        out[f.point] = Factor(g.alpha - f.alpha, g.at, g.logs - f.logs, odd=g.odd != f.odd, unit=g.unit, lift=g.lift)
    return [f for f in out.values() if not f.trivial]
```

In `src/openconv/weights/problem.py`, replace:
```python
    lifted: tuple[Factor, ...]

    def __init__(  # noqa: PLR0913
```
with:
```python
    lifted: tuple[Factor, ...]
    family: Factor | None  # the extra family of a row of mixed weights, at a point other than the site's (spec 9.4)

    def __init__(  # noqa: PLR0913
```

In `src/openconv/weights/problem.py`, replace:
```python
        lifted: Sequence[Factor] = (),
    ) -> None:
```
with:
```python
        lifted: Sequence[Factor] = (),
        family: Factor | None = None,
    ) -> None:
```

In `src/openconv/weights/problem.py`, replace:
```python
            own = own.merged(f)
```
with:
```python
            own = own.merged(f)
        if family is not None and check_families([family]) and family.point == (0, 0):
            own, family = own.merged(family), None  # the problem of a plain site, whose moments it shares
        object.__setattr__(self, "family", family)
```

In `src/openconv/weights/problem.py`, replace:
```python
        check_convergent(own, self.sides)
        self.check_positions()
        if self.kind == "later":
            if any(f not in self.outside for e in self.earlier for f in e.outside):
                raise ValueError("an earlier site holds an outside point that the site does not hold")
```
with:
```python
        check_convergent(
            functools.reduce(Factor.merged, (e.factor for e in self.earlier if e.factor.at == 0), own),
            self.sides,
        )
        self.check_positions()
        if self.kind == "later":
            if any(f not in self.outside for e in self.earlier if e.problem is None for f in e.outside):
                raise ValueError("an earlier site holds an outside point that the site does not hold")
            if any(e.problem.theta != (self.theta - e.factor.at) % 1 for e in self.earlier if e.problem is not None):
                raise ValueError("an earlier site's own problem has other nodes than the site's")
```

In `src/openconv/weights/problem.py`, replace:
```python
            rest = (self.factor, *(x.factor for x in self.earlier[i + 1 :]))
            rest += tuple(f for f in self.outside if f not in e.outside)
```
with:
```python
            rest = self.rest(i)
```

In `src/openconv/weights/problem.py`, replace:
```python
        if 0 in points or len(set(points)) != len(points):
            raise ValueError("earlier sites must be distinct from each other and from the site")
        for e in self.earlier:
            if -sign(e.factor.at) not in e.sides:
```
with:
```python
        groups: dict[Fraction, list[Earlier]] = {}
        for e in self.earlier:
            groups.setdefault(e.factor.at, []).append(e)
        for at, group in groups.items():  # stored sites can share a point, and the site's own, on the same sides
            sides = {e.sides for e in group} | ({self.sides} if at == 0 else set())
            if (len(group) > 1 or at == 0) and (any(e.problem is None for e in group) or len(sides) > 1):
                raise ValueError("earlier sites must be distinct from each other and from the site")
            if sum(not e.factor.trivial for e in group) > 1:
                raise ValueError(f"the earlier sites at {at} hold more than one factor there")
        for e in self.earlier:
            if e.factor.at and -sign(e.factor.at) not in e.sides:
```

In `src/openconv/weights/problem.py`, replace:
```python
            raise ValueError("an outside point lies in the summed range: it is a site of its own")
```
with:
```python
            raise ValueError("an outside point lies in the summed range: it is a site of its own")
        if any(lo <= f.at <= hi and f.at not in points for f in self.families):
            raise ValueError("a family lies in the summed range away from the sites: its point is a site of its own")

    @property
    def families(self) -> tuple[Factor, ...]:
        """The family of a row of mixed weights, if any, as a tuple."""
        return () if self.family is None else (self.family,)

    def with_family(self, family: Factor) -> Problem:
        """The problem of a row of mixed weights: the same, times the family (spec 9.4)."""
        return Problem(
            self.factor,
            self.theta,
            self.sides,
            self.earlier,
            self.outside,
            lifted=self.lifted,
            family=family,
        )
```

In `src/openconv/weights/problem.py`, replace:
```python
        return summed(self.sides, [(e.factor.at, e.sides) for e in self.earlier])
```
with:
```python
        return summed(self.sides, [(e.factor.at, e.sides) for e in self.earlier])

    @cached_property
    def whole(self) -> tuple[Factor, ...]:
        """All the factors the problem holds: its own, its complex points' and the product, merged."""
        return merge([self.factor, *self.lifted, *self.product])

    def rest(self, idx: int) -> list[Factor]:
        """The factors that the problem holds and the earlier site idx does not, with the family of a row (spec 9.1)."""
        e = self.earlier[idx]
        if e.problem is not None:
            return [*quotient(self.whole, [f.moved(-e.factor.at) for f in e.problem.whole]), *self.families]
        rest = [self.factor, *self.lifted, *(f for x in self.earlier[idx + 1 :] for f in (x.factor, *x.lifted))]
        return rest + [f for f in self.outside if f not in e.outside] + list(self.families)
```

In `src/openconv/weights/problem.py`, replace:
```python
        power = {f.point: q for f, q in zip(self.logged, logs, strict=True)}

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
        outside, lifted = [put(f) for f in self.outside], [put(f) for f in self.lifted]
        return Problem(put(self.factor), self.theta, self.sides, earlier, outside, lifted=lifted)
```
with:
```python
        return put_logs(self, {f.point: q for f, q in zip(self.logged, logs, strict=True)})
```

In `src/openconv/weights/problem.py`, replace:
```python
        ahead = all(self.sides[0] * f.at >= 0 for f in self.outside)  # a complex point can lie straight above the end
        alone = bool(self.outside) and all(f.lift for f in self.outside)
        if self.factor.trivial and len(self.sides) == 1 and ahead and not self.lifted and (self.earlier or alone):
            return "boundary"
        if not self.earlier:
            return "outside" if self.outside or self.lifted else "universal"
```
with:
```python
        ahead = all(self.sides[0] * f.at >= 0 for f in (*self.outside, *self.families))  # or straight above the end
        alone = bool(self.outside) and all(f.lift for f in self.outside)
        stored = any(e.problem is not None for e in self.earlier)  # the earlier sites sum over the range alone
        end = self.factor.trivial and len(self.sides) == 1 and ahead and not self.lifted and not stored
        if end and (self.earlier or alone):
            return "boundary"
        if not self.earlier:
            return "outside" if self.outside or self.lifted or self.families else "universal"
```

In `src/openconv/weights/problem.py`, replace:
```python
        if self.kind == "boundary":
            return ("boundary", str(self.theta), self.sides, tuple(f.canon() for f in self.product))
        earlier = tuple(e.canon() for e in self.earlier)
        outside = tuple(f.canon() for f in self.outside)
        out = (self.kind, self.factor.canon(), str(self.theta), self.sides, earlier, outside)
        return (*out, tuple(f.canon() for f in self.lifted)) if self.lifted else out
```
with:
```python
        family = (("family", self.family.canon()),) if self.family else ()
        if self.kind == "boundary":
            return ("boundary", str(self.theta), self.sides, tuple(f.canon() for f in self.product), *family)
        earlier = tuple(e.canon() for e in self.earlier)
        outside = tuple(f.canon() for f in self.outside)
        out = (self.kind, self.factor.canon(), str(self.theta), self.sides, earlier, outside)
        out = (*out, tuple(f.canon() for f in self.lifted)) if self.lifted else out
        return (*out, *family)
```

In `src/openconv/weights/problem.py`, replace:
```python
        return hashlib.sha256(repr((RULE, FORMAT, *self.canon())).encode()).hexdigest()
```
with:
```python
        return hashlib.sha256(repr((RULE, FORMAT, *self.canon())).encode()).hexdigest()


def put_logs(problem: Problem, power: dict[tuple[Fraction, Fraction], int]) -> Problem:
    """The problem with each factor with logs at a point of power taking that log power, in stored problems too."""

    def put(f: Factor) -> Factor:  # a grid end keeps the logs of outside points that only earlier sites hold
        logs = power.get(f.point, f.logs)
        return Factor(f.alpha, f.at, logs, odd=f.odd, unit=f.unit, lift=f.lift) if f.logs else f

    def stored(e: Earlier) -> Problem | None:
        moved = {(a - e.factor.at, lift): q for (a, lift), q in power.items()}
        return None if e.problem is None else put_logs(e.problem, moved)

    earlier = [
        Earlier(
            put(e.factor),
            e.sides,
            e.stencil,
            e.k,
            lifted=list(map(put, e.lifted)),
            outside=list(map(put, e.outside)),
            families=e.families,
            settled=e.settled,
            extra=e.extra,
            problem=stored(e),
        )
        for e in problem.earlier
    ]
    outside, lifted = [put(f) for f in problem.outside], [put(f) for f in problem.lifted]
    return Problem(
        put(problem.factor),
        problem.theta,
        problem.sides,
        earlier,
        outside,
        lifted=lifted,
        family=problem.family,
    )
```

- [ ] **Step 8: Take the weights of stored earlier sites**

In `src/openconv/weights/kinds.py`, replace:
```python
"""The regularized moments of a local problem by its kind (spec Sections 4.1, 9.1 and 9.2)."""

import math
```
with:
```python
"""The regularized moments of a local problem by its kind (spec Sections 4.1, 9.1 and 9.2)."""

import functools
import math
```

In `src/openconv/weights/kinds.py`, replace:
```python
from openconv.weights.problem import Factor, Problem
from openconv.weights.routes import COUNT, CTX, LOCK, Mp, extra_digits, first_node, head, num, shifted, side, value
from openconv.weights.solve import solve
```
with:
```python
from openconv.weights.problem import Earlier, Factor, Problem, merge
from openconv.weights.routes import (
    COUNT,
    CTX,
    DPS,
    LOCK,
    Mp,
    extra_digits,
    first_node,
    head,
    num,
    shifted,
    side,
    value,
)
from openconv.weights.solve import mixed, quiet, rows, solve, targets

MAX_STORED = 256  # weights of stored earlier sites kept, by precision: the rows of one absorber reuse them
```

In `src/openconv/weights/kinds.py`, replace:
```python
        others = (*problem.outside, *problem.lifted)
```
with:
```python
        others = (*problem.outside, *problem.lifted, *problem.families)
```

In `src/openconv/weights/kinds.py`, replace:
```python
    product = problem.product
```
with:
```python
    product = merge([*problem.product, *problem.families])
```

In `src/openconv/weights/kinds.py`, replace:
```python
    sites = {Fraction(0): problem.factor} | {e.factor.at: e.factor for e in problem.earlier}
    lifted = [*problem.lifted, *(f for e in problem.earlier for f in e.lifted)]
    factors = [f for f in (*sites.values(), *problem.outside, *lifted) if not f.trivial]
```
with:
```python
    sites = {Fraction(0): problem.factor}
    for e in problem.earlier:  # one at the site itself merges into the site's factor
        sites[e.factor.at] = sites[e.factor.at].merged(e.factor) if e.factor.at in sites else e.factor
    family = [f for f in problem.families if f.at not in sites]  # a family on an earlier site merges into its factor
    for f in (f for f in problem.families if f.at in sites):
        sites[f.at] = sites[f.at].merged(f)
    lifted = [*problem.lifted, *(f for e in problem.earlier for f in e.lifted)]
    factors = [f for f in (*sites.values(), *problem.outside, *lifted, *family) if not f.trivial]
```

In `src/openconv/weights/kinds.py`, replace:
```python
    earlier = tuple(x.moved(p) for x in problem.earlier[:idx])
    outside, lifted = [f.moved(p) for f in e.outside], [f.moved(p) for f in e.lifted]
    derived = Problem(e.factor.moved(p), theta, e.sides, earlier, outside, lifted=lifted)
    rest = [problem.factor, *problem.lifted, *(f for x in problem.earlier[idx + 1 :] for f in (x.factor, *x.lifted))]
    rest += [f for f in problem.outside if f not in e.outside]
    total = [CTX.zero] * COUNT
    for d, j in zip(solve(compute(derived), e.stencil, theta, e.k), e.stencil, strict=True):
        x = num(p + j + theta)
        powers(total, d * value(rest, x), x)
    return total
```
with:
```python
    if e.problem is None:
        earlier = tuple(x.moved(p) for x in problem.earlier[:idx])
        outside, lifted = [f.moved(p) for f in e.outside], [f.moved(p) for f in e.lifted]
        found = earlier_weights(Problem(e.factor.moved(p), theta, e.sides, earlier, outside, lifted=lifted), e.moved(p))
    else:
        found = stored_weights(e.moved(p), CTX.prec)
    rest = problem.rest(idx)
    total = [CTX.zero] * COUNT
    for d, j in zip(found, e.stencil, strict=True):
        x = num(p + j + theta)
        powers(total, d * value(rest, x), x)
    return total


@functools.lru_cache(maxsize=MAX_STORED)
def stored_weights(e: Earlier, prec: int) -> list[Mp]:
    """The weights of an earlier site from its stored problem, at prec bits, which each row problem of a later site
    takes again."""
    if e.problem is None:
        raise ValueError("the earlier site has no stored problem")
    with CTX.workprec(prec):
        return earlier_weights(e.problem, e)


def earlier_weights(derived: Problem, e: Earlier) -> list[Mp]:
    """An earlier site's weights from its own problem, with e in that problem's frame: mixed where it takes extra
    families, solved with DPS more digits than the moments hold (spec 9.4)."""
    if not e.families and not e.settled:
        return solve(compute(derived), e.stencil, derived.theta, e.k)
    nodes = [j + derived.theta for j in e.stencil]
    conditions = rows([*e.families, *e.settled], e.k, nodes, e.extra)
    zero = quiet(e.settled)
    found: dict[Factor | None, list[Mp]] = {}
    for f, _ in conditions:
        if f not in found:
            found[f] = [CTX.zero] * COUNT if f in zero else compute(derived if f is None else derived.with_family(f))
    with CTX.extradps(DPS):
        out = mixed(targets(found, conditions, e.k), conditions, nodes)
    return [+d for d in out]
```

- [ ] **Step 9: Write the module of the mixed weights**

Create `src/openconv/weights/mixed.py`:
```python
"""Mixed weights of a site (spec Sections 4.3 and 9.4): exact for the smooth part of the data and for each extra family,
on a stencil wider than their conditions, from moments of 40 digits solved at 80."""

import math
from typing import TYPE_CHECKING

import numpy as np

from openconv.weights.cache import moments
from openconv.weights.routes import CTX, DPS, LOCK, Mp
from openconv.weights.solve import mixed, quiet, rows, solver, targets
from openconv.weights.tables import powers

if TYPE_CHECKING:
    from collections.abc import Sequence
    from fractions import Fraction

    from openconv.weights.problem import Factor, Problem


def singular(families: Sequence[Factor], k: int, nodes: Sequence[Fraction], extra: int = 0) -> bool:
    """Whether the system of mixed weights on the nodes is singular, at the precision of the solve."""
    with LOCK, CTX.extradps(DPS):
        return solver(rows(families, k, nodes, extra), tuple(nodes), CTX.prec) is None


def by_powers(  # noqa: PLR0913
    problem: Problem,
    families: Sequence[Factor],
    stencil: Sequence[int],
    k: int,
    settled: Sequence[Factor] = (),
    *,
    extra: int = 0,
) -> dict[tuple[int, ...], list[Mp]]:
    """The mixed weights of the reduced problems, keyed by their log powers: each set from the moments of the reduced
    problem and of it times each family's row, solved with DPS more digits than the moments hold (spec 9.4)."""
    nodes = [j + problem.theta for j in stencil]
    conditions = rows([*families, *settled], k, nodes, extra)
    zero, out = quiet(settled), {}
    for p in powers(problem):
        q = problem.reduced(p)
        kinds = dict.fromkeys(f for f, _ in conditions)
        found = {f: moments(q if f is None else q.with_family(f)) for f in kinds if f not in zero}
        found |= {f: [CTX.zero] * len(found[None]) for f in kinds if f in zero}
        with LOCK:
            with CTX.extradps(DPS):
                sets = mixed(targets(found, conditions, k), conditions, nodes)
            out[p] = [+d for d in sets]
    return out


def weights(  # noqa: PLR0913
    problem: Problem,
    families: Sequence[Factor],
    stencil: Sequence[int],
    k: int,
    settled: Sequence[Factor] = (),
    *,
    extra: int = 0,
) -> dict[tuple[int, ...], np.ndarray]:
    """The mixed weights rounded to double, one set per tuple p of powers of the logged factors, as tables.weights."""
    sets = by_powers(problem, families, stencil, k, settled, extra=extra)
    top = tuple(f.logs for f in problem.logged)
    out = {}
    for p in powers(problem):
        c = math.prod(map(math.comb, top, p, strict=True))
        out[p] = np.array([float(c * d) for d in sets[tuple(a - b for a, b in zip(top, p, strict=True))]])
    return out


def needed(
    problem: Problem,
    families: Sequence[Factor],
    stencil: Sequence[int],
    k: int,
    settled: Sequence[Factor] = (),
) -> list[Problem]:
    """The problems whose moments weights() loads."""
    nodes = [j + problem.theta for j in stencil]
    zero = quiet(settled)
    kinds = [f for f in dict.fromkeys(f for f, _ in rows([*families, *settled], k, nodes)) if f not in zero]
    return [q if f is None else q.with_family(f) for q in map(problem.reduced, powers(problem)) for f in kinds]
```

- [ ] **Step 10: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_problem.py tests/weights/test_mixed.py tests/weights/test_later.py`
Expected: `89 passed, 2 deselected in 42.92s`.

- [ ] **Step 11: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1531 passed, 370 deselected`, after about 14 minutes.

- [ ] **Step 12: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/weights/kinds.py src/openconv/weights/mixed.py src/openconv/weights/problem.py src/openconv/weights/solve.py tests/weights/test_later.py tests/weights/test_mixed.py tests/weights/test_problem.py
git commit -q -m "feat(weights): mixed weights for extra families of the data" \
  -m "Mixed weights are exact for the smooth part of the data to order k and for each extra family: the rows xi^m and the family times xi^m, minimum-norm through A A^T at 80 digits from moments of 40. Square systems whose determinant moves with the precision are singular. A problem carries the family of its row, and an earlier site its own problem with its families, whose weights a later site takes as stored."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try, since the branch now adds seven tests (Global Constraints): run the same command again. Then `104 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(weights): mixed weights for extra families of the data`; `git status --short` prints nothing.

- [ ] **Step 13: Drop the check of the determinant, to see the test catch it**

In `src/openconv/weights/solve.py`, replace:
```python
            if fine is None or coarse is None or abs(coarse - fine) > MOVED * fine:
```
with:
```python
            if fine is None or coarse is None:
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_mixed.py -k singular
git restore src/openconv/weights/solve.py
git status --short
```
Expected: `src/openconv/weights/solve.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 2 passed, 2 deselected in 0.06s`, where the third case of `test_singular_tells_singular_systems_from_regular_ones` fails with `assert False is True`: LU finds no zero pivot in that singular system, and only the determinant tells it. After the restore, `git status --short` prints nothing.

---

### Task 2: Absorbers in the planner

**Files:**
- Modify: `src/openconv/weights/mixed.py` (the widths of check U and `size`)
- Modify: `src/openconv/trapezoid.py` (`Rule`, `Site`, `Group`, `Sites`, and the module functions `extra_families`, `family`, `stations`, `preferred`, `far_sides` and `shape`)
- Modify: `src/openconv/plan.py` (`Conv.__init__` and `Conv.execute`, the void nodes)
- Create: `tests/test_families.py`
- Modify: `tests/test_trapezoid.py` (`test_needed_lists_every_moment_rule_loads` and the cases of extra families in `test_planner_rejects`)

**Interfaces:**
- Consumes, from M2 to M5a and Task 1:
  - `openconv.trapezoid.Sites(kernel, grid, *, order=6, theta=0.0, eps=EPS, data=None, result=None, first=0, start=Fraction(0), images=None)`, with `data`, the data form, whose `extra` lists the declared families as `Power`s; `located`, the positions of each declared point at every output; `output(i)`, which finds the sites of output `i` through `skips`, `correct`, `layout` and `stencil`; `found`, the sites; `groups`, the sites grouped by `shape`; `needed()`, the problems that `rule()` loads; and `rule()`, which returns a `Rule` with the points of $T$ and the sparse matrix $C$;
  - `openconv.meetings.constant(p)`, the point of a constant `Power` as a complex number, and `polynomial(p)` in `trapezoid.py`, whether a `Power` is a polynomial in $r$;
  - from Task 1: `mixed.singular`, `mixed.weights`, `mixed.needed`, `Earlier.of`, and `Problem` with stored earlier sites;
  - `openconv.plan.Conv`, whose `execute(f)` takes the samples as an array of the planned dtype.
- Produces:
  - `MAX_FAMILIES = 8` in `trapezoid.py`, and `extra_families(extra) -> list[Power]`, the families of a data form, checked;
  - `Sites.mixing`, the families that take absorbers; `Sites.void`, the void nodes; `Rule.void: tuple[int, ...]`, which `Conv` zeroes in its copy of the samples, as `Conv._void`;
  - `Site.families`, `Site.settled` and `Site.extra`, in steps from the site, which `Group` copies; an absorber is a site with families, and `Sites.found` holds it after the usual sites of its term;
  - in `openconv.weights.mixed`: `END`, `LINE`, `WIDTHS`, `EXTRA = 2` and `size(families, k, nodes, width, extra=0) -> int`.

**Decisions.**
- Which families take absorbers. `extra_families` takes at most `MAX_FAMILIES` families and rejects the ones that the planner cannot take (Spec changes for review, item 7). `mixing` keeps the families with an exponent below the order, which are the ones that need rows (spec Section 9.4), and at every order a family that is infinite at its point, which keeps its check of convergence: order 0 takes no corrections and so no absorbers, but `skips` raises where such a family makes the integral diverge (the case `family-diverges`).
- Absorbers (item 1). After a term's usual sites, `absorbers` adds one at each family point inside the summed range, by position, and one at each range end for the families beyond it (`stations`). An absorber has the factor 1, holds every point that the usual sites hold, and takes the usual sites and the earlier absorbers as earlier sites through `Earlier.of`, with their own problems, so that the whole rule is exact for its families. The families of the earlier absorbers are settled: their rows take zero right-hand sides, so the rule stays exact for them. An absorber on a node inside the range takes them as its own families instead (the on-node rule): its node holds samples of those families too, and settling them there let the weights blow up in check V (Review Focus 2).
- Void nodes (item 3). The plan reads a family's sample on its own node only where the family is 0 in floats: a positive exponent, no log, and the point equal to the node to the last bit. Elsewhere the node is void (`unread`): $T$ leaves it out, the absorber on it carries the node's whole weight, and `execute` zeroes the sample in its copy, so that an infinite sample, a `nan` for 0 times a log, or the value that a point snapped onto the node leaves there adds nothing (Review Focus 1). The caller's array stays as it was (Review Focus 4).
- Void sites. A usual site on a void node cannot read its own node, so `stencil` gives it $\min(k + 2, \texttt{COUNT} - 1)$ nodes around it: two more nodes keep its error on data without the family within twice that of the plan without the family. Plain weights take $k$ from the stencil's length for that reason.
- Stencils (item 5). Absorbers take the nearest free nodes on both sides, the right one on a tie, at the range ends too, as the data goes on past them (`preferred`). Usual sites and absorbers keep off the far side of each family point outside the summed range that they do not hold (`far_sides`), since a stencil that straddles such a point leaves residues that the absorbers take only with large weights; the rule gives way where the grid then has too few nodes.
- Widths (item 2). `nearest` takes the width of check U for the order and the sides, `END` at one-sided sites and `LINE` at two-sided ones, times the number of conditions on the nodes, and goes up through `WIDTHS` where a square system is singular. Where a stencil finds no room, `wide` gives up the extra rows first, then the far-side rule, then the width, down to narrower ones, widest first. A plan that still finds no room raises `ValueError` with the nodes needed and the free ones (the case `family-too-few-nodes`).
- Extra rows (item 4). An absorber whose own families all lie within one step of it, inside the hull of its stencil, takes the rows $\xi^k$ and $\xi^{k+1}$ with zero right-hand sides, as a pair, since one alone is singular around a void node.
- The weights. `Sites.weights` computes the mixed weights of an absorber once per problem, stencil, families, settled families and extra rows, and `shape` merges only sites that share them. `needed` lists the problems of the rows of each absorber, so that `prefetch` computes them in parallel.
- The tests. `test_families.py` sums data $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, at order 6 through `Conv` on the running integral, which order 6 sums exactly, for fourteen placements of one or two families: between nodes, on a node, infinite there, with a log, behind the start, past the end, at the ends, two points, a later one on a node, two infinite ones on nodes, and two exponents at one point. It reads a `nan` and a snapped point on a node, keeps the caller's samples, bounds the error of a void site, and, marked slow, sums with families where the Abel kernel's points meet and between nodes, where the kernel's sites take them as earlier ones. `test_trapezoid.py` adds six rejections and the problems that a plan with a family loads.

- [ ] **Step 1: Write the failing tests of the families**

Create `tests/test_families.py`:
```python
"""Extra families of the data (spec 9.4): data S (f_0 + R f_1) with R = |r - a|^g log|r - a|^l, summed with mixed
weights, through Conv."""

import mpmath as mp
import numpy as np
import pytest

import openconv as oc
from openconv.kernels import builtin, power

GRID = oc.grids.Uniform(h=0.05, n=21)
FINE = oc.grids.Uniform(h=0.025, n=41)
NODE = float(GRID.r[7])  # 0.35 lies 5.5e-17 off it
EARLY, LATE = float(FINE.r[14]), float(FINE.r[26])  # nodes of FINE at 0.35 and 0.65
P = (0.3, -1.2, 0.8, 2.0, -0.7, 0.4)  # f_0 of degree 5 and f_1 of degree 2: order 6 sums both exactly
Q = (0.5, 0.9, -0.6)
RUNNING = builtin.running_integral()
ABEL = builtin.abel()
RIEMANN = oc.Kernel(oc.Term(1.0, power(-0.5, at=lambda y: y)), support="r < y")


def poly(r, c):
    return sum(a * r**m for m, a in enumerate(c))


def family(r, g, a, logs=0):
    """R at an mpf r: infinite on its point for g <= 0, and 0 there for g > 0, whose power cancels the log."""
    d = abs(r - a)
    if d == 0:
        return mp.inf if g <= 0 else mp.mpf(0)
    return d**g * mp.log(d) ** logs


def data(*families):
    """f_0 + R f_1 for each family (g, a) or (g, a, logs), at an mpf r."""
    return lambda r: poly(r, P) + sum(family(r, *f) * poly(r, Q) for f in families)


def declared(g, a, logs=0):
    return power(g, at=a, logs=logs)


def samples(f, grid):
    """f on the nodes at 30 digits, rounded to floats: inf where f is infinite."""
    with mp.workdps(30):
        values = [f(mp.mpf(float(x))) for x in grid.r]
    return np.array([float(v) if mp.isfinite(v) else np.inf for v in values])


def quad(integrand, lo, hi, breaks):
    """The integral at 30 digits, split at the breaks: tanh-sinh nodes that round onto a singular end add nothing."""
    if lo >= hi:
        return 0.0

    def finite(r):
        v = integrand(r)
        return v if mp.isfinite(v) else mp.mpf(0)

    with mp.workdps(30):
        return float(mp.quad(finite, sorted({lo, hi, *(b for b in breaks if lo < b < hi)})))


def running(f, y, breaks):
    return quad(f, 0.0, min(y, 1.0), breaks)


def abel(f, y, breaks):
    return quad(lambda r: 2 * r * f(r) / mp.sqrt(r * r - y * y), y, 1.0, breaks)


def riemann(f, y, breaks):
    return quad(lambda r: f(r) / mp.sqrt(y - r), 0.0, min(y, 1.0), breaks)


def error(conv, x, f, exact, families):
    """The largest error of the plan on the samples x of f, against the exact transform at each output as an mpf: a
    float y * y would round, and r * r - y * y turn negative near r = y."""
    breaks = [fam[1] for fam in families]
    return max(abs(got - exact(f, mp.mpf(float(y)), breaks)) for got, y in zip(conv.execute(x), conv.y, strict=True))


@pytest.mark.parametrize(
    ("families", "grid"),
    [
        ([(0.5, 0.33)], GRID),
        ([(0.5, NODE)], GRID),
        ([(-0.5, NODE)], GRID),
        ([(-0.5, 0.33)], GRID),
        ([(0.5, 0.33, 1)], FINE),  # its log rows take more nodes than GRID has
        ([(0.5, -0.5)], GRID),
        ([(0.5, -0.02)], GRID),
        ([(0.5, 1.3)], GRID),
        ([(0.5, 0.0)], GRID),
        ([(0.5, 1.0)], GRID),
        ([(0.5, 0.33), (-0.5, 0.71)], GRID),
        ([(0.5, 0.33), (0.5, LATE)], FINE),
        ([(-0.5, EARLY), (-0.5, LATE)], FINE),
        ([(0.5, 0.33), (1.5, 0.33)], GRID),
    ],
    ids=[
        "between-nodes",
        "on-a-node",
        "infinite-on-a-node",
        "infinite-between-nodes",
        "with-a-log",
        "behind-the-start",
        "just-behind-the-start",
        "past-the-end",
        "at-the-start",
        "at-the-end",
        "two-points",
        "a-later-one-on-a-node",
        "two-infinite-on-nodes",
        "two-exponents-at-one-point",
    ],
)
def test_order_6_sums_data_with_families_exactly(families, grid):
    """Wherever the families lie, data f_0 + R f_1 with f_0 of degree 5 and f_1 of degree 2 are exact at order 6."""
    f = data(*families)
    conv = oc.Conv(RUNNING, grid, data=oc.Form(extra=[declared(*fam) for fam in families]))
    assert error(conv, samples(f, grid), f, running, families) < 1e-12  # the plain rule misses by 1e-4 or more


@pytest.mark.parametrize(
    ("grid", "fam", "node"),
    [(FINE, (0.5, float(FINE.r[14]), 1), 14), (GRID, (0.1, 0.35), None)],
    ids=["nan-for-zero-times-a-log", "point-snapped-onto-a-node"],
)
def test_samples_on_a_family_that_is_off_zero_there_are_not_read(grid, fam, node):
    """The plan reads a sample on a family only where the family is 0 in floats. It skips a nan for 0 times a log, and
    the 0.023 q that a point 5.5e-17 off the node leaves there, so the sums stay exact."""
    f = data(fam)
    x = samples(f, grid)
    if node is not None:
        x[node] = np.nan
    conv = oc.Conv(RUNNING, grid, data=oc.Form(extra=[declared(*fam)]))
    assert error(conv, x, f, running, [fam]) < 1e-12


def test_execute_leaves_the_callers_samples_alone():
    x = samples(data((-0.5, NODE)), GRID)
    oc.Conv(RUNNING, GRID, data=oc.Form(extra=[power(-0.5, at=NODE)])).execute(x)
    assert np.isinf(x[7])


def test_the_site_on_a_family_it_cannot_read_keeps_the_error_of_the_plain_rule():
    """The output on an infinite family has its site on a node whose sample the plan skips: two more nodes keep the
    error on data without the family within twice that of the plan without it."""
    x = (FINE.r - 0.5) ** 3
    exact = -(0.5**4) / 4  # int_0^0.5 (r - 0.5)^3 dr
    plans = (
        oc.Conv(RUNNING, FINE, order=3, data=oc.Form(extra=[power(-0.5, at=0.5)])),
        oc.Conv(RUNNING, FINE, order=3),
    )
    with_family, plain = (abs(c.execute(x)[20] - exact) for c in plans)
    assert with_family < 2 * plain


@pytest.mark.slow
@pytest.mark.parametrize(
    ("kernel", "exact", "fam", "options"),
    [
        (ABEL, abel, (0.5, 0.0), {}),
        (ABEL, abel, (0.5, 0.0), {"output_shift": 0.5}),
        (ABEL, abel, (0.5, 0.33), {}),
        (RIEMANN, riemann, (0.5, 0.4), {"output_shift": 0.5}),
    ],
    ids=["abel-at-zero", "abel-at-zero-shifted", "abel-between-nodes", "riemann-between-nodes"],
)
def test_singular_kernels_sum_data_with_families_exactly(kernel, exact, fam, options):
    """Families where the kernel's points meet, and between nodes, where its sites take them as earlier ones."""
    f = data(fam)
    conv = oc.Conv(kernel, GRID, data=oc.Form(extra=[declared(*fam)]), **options)
    assert error(conv, samples(f, GRID), f, exact, [fam]) < 1e-12
```

- [ ] **Step 2: Write the failing tests of the rejections and of the problems that a plan loads**

In `tests/test_trapezoid.py`, replace:
```python
from openconv.trapezoid import EPS, KINK_REACH, Sites, end_reach
```
with:
```python
from openconv.trapezoid import EPS, KINK_REACH, MAX_FAMILIES, Sites, end_reach
```

In `tests/test_trapezoid.py`, replace:
```python
def test_needed_lists_every_moment_rule_loads(monkeypatch, tmp_path):
    """With the memory, the files, the shipped moments and the rows emptied, rule() computes nothing after
    prefetch(needed())."""
    kernel = Kernel(Term(1 / math.gamma(0.5), power(-0.5, at=lambda y: y)), support="r < y")
    grid = grids.Uniform(h=0.025, n=41)  # the end 0 lies up to 39.5 steps from y: rows from 32 steps on
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "packaged", dict)
    sites = Sites(kernel, grid, theta=0.5)
    problems = sites.needed()
    assert {p.kind for p in problems} == {"universal", "boundary", "outside"}
```
with:
```python
@pytest.mark.parametrize(
    ("kernel", "options", "kinds"),
    [
        (
            Kernel(Term(1 / math.gamma(0.5), power(-0.5, at=lambda y: y)), support="r < y"),
            {"theta": 0.5},
            {"universal", "boundary", "outside"},
        ),
        (builtin.running_integral(), {"data": Form(extra=[power(-0.5, at=0.33)])}, {"universal", "later"}),
    ],
    ids=["riemann-liouville", "extra-family"],
)
def test_needed_lists_every_moment_rule_loads(monkeypatch, tmp_path, kernel, options, kinds):
    """With the memory, the files, the shipped moments and the rows emptied, rule() computes nothing after
    prefetch(needed()): an extra family adds the absorbers' later problems and those of their rows."""
    grid = grids.Uniform(h=0.025, n=41)  # the end 0 lies up to 39.5 steps from y: rows from 32 steps on
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "packaged", dict)
    sites = Sites(kernel, grid, **options)
    problems = sites.needed()
    assert {p.kind for p in problems} == kinds
```

In `tests/test_trapezoid.py`, replace:
```python
            {"data": Form(power(0.5, at=0.0), extra=[power(1.5, at=0.0)])},
            NotImplementedError,
            "extra families of the data arrive in M5",
```
with:
```python
            {"data": Form(extra=[power(0.5, at=0.5 + 0.1j)])},
            NotImplementedError,
            "extra families need real points",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"data": Form(extra=[power(-0.5, at=0.5, odd=True)])},
            NotImplementedError,
            r"extra families have no odd version: .* so power\(-1\.5, at=0\.5\) declares it",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"data": Form(extra=[power(2, at=0.5)])},
            ValueError,
            "the extra family with exponent 2 at r = 0.5 is a polynomial in r",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"data": Form(extra=[power(0.5, at=0.05 * m + 0.01) for m in range(MAX_FAMILIES + 1)])},
            ValueError,
            "a data form takes at most",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"data": Form(extra=[power(-1.5, at=0.33)])},
            ValueError,
            r"the exponents at r = 0\.33 add up to -1\.5 with an extra family of the data",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"order": 10, "data": Form(extra=[power(-0.5, at=0.5)])},
            ValueError,
            r"the absorber at r = 0\.5 \(y = 0\) takes extra families of the data, whose weights need 21 nodes",
```

In `tests/test_trapezoid.py`, replace:
```python
        "data-extra",
```
with:
```python
        "family-complex",
        "family-odd",
        "family-polynomial",
        "family-count",
        "family-diverges",
        "family-too-few-nodes",
```

- [ ] **Step 3: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_families.py tests/test_trapezoid.py`
Expected: `4 deselected, 1 error in 0.14s`. The collection of `tests/test_trapezoid.py` stops at `ImportError: cannot import name 'MAX_FAMILIES' from 'openconv.trapezoid'`, so pytest runs no test.

- [ ] **Step 4: Add the widths of check U**

In `src/openconv/weights/mixed.py`, replace:
```python
    from openconv.weights.problem import Factor, Problem
```
with:
```python
    from openconv.weights.problem import Factor, Problem

END = {**dict.fromkeys(range(1, 6), 1), 6: 1.5, 7: 2, 8: 3, 9: 4, 10: 6, 11: 6, 12: 8, 13: 8, 14: 8}
END |= dict.fromkeys(range(15, 20), 12)  # one-sided sites: stencil sizes in multiples of the conditions (check U)
LINE = {**dict.fromkeys(range(1, 8), 1), 8: 1.5, 9: 2, 10: 2, 11: 3, 12: 3, 13: 3, 14: 3}
LINE |= dict.fromkeys(range(15, 20), 6)  # two-sided sites
WIDTHS = (1, 1.5, 2, 3, 4, 6, 8, 12)  # where a width is singular, the next one up serves
EXTRA = 2  # rows of xi^m past k for an absorber at its families, in a pair: one alone is singular round a void node


def size(families: Sequence[Factor], k: int, nodes: Sequence[Fraction], width: float, extra: int = 0) -> int:
    """The stencil size for the conditions on these nodes at a width."""
    return math.ceil(width * len(rows(families, k, nodes, extra)))
```

- [ ] **Step 5: Place the absorbers**

In `src/openconv/trapezoid.py`, replace:
```python
"""The v1 rule (spec Section 10): the sites of each output, their weights in C, and the points of T."""

import math
```
with:
```python
"""The v1 rule (spec Section 10): the sites of each output, their weights in C, and the points of T."""

import contextlib
import heapq
import itertools
import math
```

In `src/openconv/trapezoid.py`, replace:
```python
from openconv.weights import tables
```
with:
```python
from openconv.meetings import constant
from openconv.weights import COUNT, mixed, tables
```

In `src/openconv/trapezoid.py`, replace:
```python
CHUNK = 1 << 14  # sites of a group that rule() computes at once: its arrays take a few MB each
```
with:
```python
CHUNK = 1 << 14  # sites of a group that rule() computes at once: its arrays take a few MB each
MAX_FAMILIES = 8  # extra families of a data form, mirror images included: each adds rows to the absorbers
```

In `src/openconv/trapezoid.py`, replace:
```python
    """T as points for a backend and C as a sparse matrix: the result is T f + C f (spec Section 10)."""

    points: Points
    corrections: sparse.csr_array
```
with:
```python
    """T as points for a backend and C as a sparse matrix: the result is T f + C f (spec Section 10). The samples on
    the void nodes, the nodes of extra families of the data not 0 there in floats, take no weight (spec 9.4)."""

    points: Points
    corrections: sparse.csr_array
    void: tuple[int, ...] = ()
```

In `src/openconv/trapezoid.py`, replace:
```python
    data: tuple[Power, ...]  # the data factors in u, which a site of every term takes
```
with:
```python
    data: tuple[Power, ...]  # the data factors in u, which a site of every term takes
    families: tuple[Factor, ...] = ()  # an absorber's extra families, in steps from the site (spec 9.4)
    settled: tuple[Factor, ...] = ()  # those of the earlier absorbers, which its weights keep exact
    extra: int = 0  # an absorber's rows of xi^m past the order, which keep it off the error of the smooth part
```

In `src/openconv/trapezoid.py`, replace:
```python
        self.term, self.offsets, self.problem, self.rows = site.term, site.offsets, site.problem, rows
```
with:
```python
        self.term, self.offsets, self.problem, self.rows = site.term, site.offsets, site.problem, rows
        self.families, self.settled, self.extra = site.families, site.settled, site.extra
```

In `src/openconv/trapezoid.py`, replace:
```python
        if self.data.extra:
            raise NotImplementedError("extra families of the data arrive in M5")
```
with:
```python
        self.extra = extra_families(self.data.extra)
        # exponents of k or more need no rows, but at order 0 an infinite family still needs its convergence check
        self.mixing = [p for p in self.extra if Factor(p.alpha).alpha < order or family(p, Fraction(0)).singular]
```

In `src/openconv/trapezoid.py`, replace:
```python
        self.located = {p: self.locate(p) for p in dict.fromkeys(p for d in self.declared for p, _ in d)}
```
with:
```python
        powers = [*(p for d in self.declared for p, _ in d), *self.mixing]
        self.located = {p: self.locate(p) for p in dict.fromkeys(powers)}
        self.void: set[int] = set()  # nodes of extra families that the samples hold off 0: execute zeroes them
```

In `src/openconv/trapezoid.py`, replace:
```python
        at, distant = self.positions(i)
```
with:
```python
        at, distant = self.positions(i)
        self.void |= self.unread(i, at)
```

In `src/openconv/trapezoid.py`, replace:
```python
        return left

    def span(self, term: Term, x_y: Fraction) -> tuple[Fraction, Fraction]:
```
with:
```python
        return left

    def unread(self, i: int, at: dict[Power, Point | None]) -> set[int]:
        """The nodes of mixing families whose samples execute zeroes: all but those where the family is 0 in floats,
        with a positive exponent, no log and its point on the node to the last bit (spec 9.4)."""
        out = set()
        for p in self.mixing:
            point = at[p]
            if point is None or point[1] or point[0].denominator != 1 or not 0 <= point[0] < self.grid.n:
                continue
            j = int(point[0])
            if p.alpha <= 0 or p.logs or complex(self.located[p][0][i]) != complex(self.grid.r[j]):
                out.add(j)  # infinite, nan for 0 times a log, or off by the snap: the sample is no smooth value
        return out

    def families(self, at: dict[Power, Point | None]) -> dict[Fraction, tuple[Factor, ...]]:
        """The mixing families of the data by their position in steps, where it is near (spec 9.4)."""
        out: dict[Fraction, tuple[Factor, ...]] = {}
        for p in self.mixing:
            point = at[p]
            if point is not None and not point[1]:
                out[point[0]] = (*out.get(point[0], ()), family(p, point[0]))
        return out

    def span(self, term: Term, x_y: Fraction) -> tuple[Fraction, Fraction]:
```

In `src/openconv/trapezoid.py`, replace:
```python
        if self.skips(i, index, real, places, (lo, hi)):
```
with:
```python
        families = self.families(at)
        meeting = {
            x: [*real.get(x, []), *((p, False) for p in self.mixing if at[p] == (x, False))] for x in {*real, *families}
        }
        if self.skips(i, index, meeting, places, (lo, hi), families=families):
```

In `src/openconv/trapezoid.py`, replace:
```python
            if j in places or not lo <= j <= hi:
                continue
            if self.order == 0:
                self.nodes.append((i, j, index, 0.5 if j in (lo, hi) else 1.0))
            elif lo < j < hi:
                self.nodes.append((i, j, index, 1.0))
        if self.order:
            self.correct(i, index, (lo, hi), places, lifted=tuple(outer), far=tuple(far), distant=remote)
```
with:
```python
            if j in places or j in self.void or not lo <= j <= hi:
                continue
            if self.order == 0:
                self.nodes.append((i, j, index, 0.5 if j in (lo, hi) else 1.0))
            elif lo < j < hi and j not in families:  # the absorber on a family's node takes its weight
                self.nodes.append((i, j, index, 1.0))
        if self.order:
            self.correct(
                i,
                index,
                (lo, hi),
                places,
                lifted=tuple(outer),
                far=tuple(far),
                distant=remote,
                families=families,
            )
```

In `src/openconv/trapezoid.py`, replace:
```python
        distant: tuple[Place, ...],
    ) -> None:
```
with:
```python
        distant: tuple[Place, ...],
        families: dict[Fraction, tuple[Factor, ...]],
    ) -> None:
```

In `src/openconv/trapezoid.py`, replace:
```python
        lo, hi = span
        inner = [p for x, p in places.items() if lo <= x <= hi]
```
with:
```python
        lo, hi = span
        avoid = far_sides([x for x in families if not lo < x < hi], span, self.grid.n)
        inner = [p for x, p in places.items() if lo <= x <= hi]
```

In `src/openconv/trapezoid.py`, replace:
```python
            found = self.layout(i, index, span, (inner, outer, every), guards=guards, far=far, distant=distant)
```
with:
```python
            found = self.layout(
                i,
                index,
                span,
                (inner, outer, every),
                guards=guards,
                far=far,
                distant=distant,
                avoid=avoid,
            )
```

In `src/openconv/trapezoid.py`, replace:
```python
            self.found += found
```
with:
```python
            self.found += found
            if families:  # the absorbers of the extra families come after the usual sites (spec 9.4)
                self.found += self.absorbers(i, index, span, (found, outer, every), families, far=far, distant=distant)
```

In `src/openconv/trapezoid.py`, replace:
```python
        distant: tuple[Place, ...],
    ) -> list[Site] | Fraction:
```
with:
```python
        distant: tuple[Place, ...],
        avoid: frozenset[int],
    ) -> list[Site] | Fraction:
```

In `src/openconv/trapezoid.py`, replace:
```python
                held = self.end_held(i, place, on, earlier, (outer, beyond, later, near))
```
with:
```python
                held = self.end_held(i, place, on, earlier, (outer, beyond, later, near), avoid=avoid)
```

In `src/openconv/trapezoid.py`, replace:
```python
            base, offsets = self.stencil(i, place, singular(loose))
```
with:
```python
            base, offsets = self.stencil(i, place, singular(loose) | self.void, avoid)
```

In `src/openconv/trapezoid.py`, replace:
```python
            sets = math.prod(f.logs + 1 for f in problem.logged)
            if sets > MAX_LOG_SETS:
                raise ValueError(
                    f"the site at r = {place.sigma:.6g} (y = {self.y[i]:.6g}) holds points with"
                    f" {tuple(f.logs for f in problem.logged)} log factors, whose weights take {sets} sets, but a site"
                    f" takes at most {MAX_LOG_SETS}",
                )
```
with:
```python
            self.check_sets(i, place, problem)
```

In `src/openconv/trapezoid.py`, replace:
```python
        return out

    def near(
```
with:
```python
        return out

    def check_sets(self, i: int, place: Place, problem: Problem) -> None:
        """A site's weights take one set per tuple of log powers of the factors it holds: at most MAX_LOG_SETS."""
        sets = math.prod(f.logs + 1 for f in problem.logged)
        if sets > MAX_LOG_SETS:
            raise ValueError(
                f"the site at r = {place.sigma:.6g} (y = {self.y[i]:.6g}) holds points with"
                f" {tuple(f.logs for f in problem.logged)} log factors, whose weights take {sets} sets, but a site"
                f" takes at most {MAX_LOG_SETS}",
            )

    def absorbers(  # noqa: PLR0913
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
        """The absorbers of one term after its usual sites, which hold every point the usual sites hold: each makes the
        whole rule exact for its families and keeps it exact for the earlier ones (spec 9.4)."""
        usual, outer, every = points
        lo, hi = span
        outside = [x for x in families if not lo < x < hi]
        held = [*outer, *(q for q in distant if any(q in s.held for s in usual))]
        loose = [q for q in distant if q not in held]
        sites = [p for s in usual for p in s.held[0].flat]
        data = [q.power(q.data) for q in every if q not in (*sites, *held) and not q.data.trivial]
        data += [p for p, kernel in far if not kernel]
        powers = (*(p.power() for q in loose for p in q.flat if not p.factor.trivial), *(p for p, _ in far))
        out: list[Site] = []
        done: list[tuple[Fraction, Problem, tuple[int, ...], tuple[Factor, ...], tuple[Factor, ...], int]] = []
        absorbed: tuple[Factor, ...] = ()
        for x, own in stations(families, span):
            mine, settled = own, absorbed
            if x.denominator == 1 and lo < x < hi:  # its node, left to it, holds samples of the earlier families too
                mine, settled = (*absorbed, *own), ()
            absorbed += own
            on = sides(x, *span)
            place = replace(self.place(i, x, []), rank=DATA)
            covered = {f.at for f in (*mine, *settled)}  # the far sides of the others spoil its rows
            avoid = far_sides([y for y in outside if y not in covered], span, self.grid.n)
            bad = singular(loose) | self.void
            more = mixed.EXTRA if all(abs(f.at - x) < 1 for f in own) else 0  # rows past k for families within a step
            base, offsets, extra = self.wide(i, place, on, (*mine, *settled), bad, avoid=avoid, extra=more)
            if extra and not all(base + offsets[0] <= f.at <= base + offsets[-1] for f in own):  # and on the stencil
                base, offsets, extra = self.wide(i, place, on, (*mine, *settled), bad, avoid=avoid)
            earlier = [Earlier.of(s.problem, s.held[0].x - x, s.offsets, len(s.offsets)) for s in usual]
            earlier += [
                Earlier.of(
                    p,
                    b - x,
                    o,
                    self.order,
                    families=[f.moved(x) for f in fs],
                    settled=[f.moved(x) for f in ss],
                    extra=e,
                )
                for b, p, o, fs, ss, e in done
            ]
            problem = Problem(Factor(0), (-x) % 1, on, earlier, moved(held, x))
            self.check_sets(i, place, problem)
            done.append((x, problem, offsets, mine, settled, extra))
            relative = tuple(f.moved(x) for f in mine), tuple(f.moved(x) for f in settled)
            out.append(
                Site(i, index, problem, base, offsets, (place, *sites, *held), powers, tuple(data), *relative, extra),
            )
        return out

    def wide(  # noqa: PLR0913
        self,
        i: int,
        place: Place,
        on: tuple[int, ...],
        families: tuple[Factor, ...],
        bad: set[int],
        *,
        avoid: frozenset[int] = frozenset(),
        extra: int = 0,
    ) -> tuple[int, tuple[int, ...], int]:
        """The stencil of an absorber and its rows of xi^m past the order (spec 9.4): with the extra rows, off the nodes
        in avoid and at the measured width where the grid leaves room, giving up the rows, avoid and width in turn."""
        first = (mixed.END if len(on) == 1 else mixed.LINE)[self.order]  # the width of check U, then the wider ones
        full = tuple(w for w in mixed.WIDTHS if w >= first)
        narrow = tuple(w for w in reversed(mixed.WIDTHS) if w < first)  # widest first: their weights grow
        tries = ((extra, avoid, full), (0, avoid, full), (0, frozenset(), full), (0, frozenset(), narrow))
        *tries, last = (t for t in dict.fromkeys(tries) if t[2])
        for more, off, widths in tries:
            with contextlib.suppress(ValueError):
                return (*self.nearest(i, place, families, bad | off, extra=more, widths=widths), more)
        more, off, widths = last
        return (*self.nearest(i, place, families, bad | off, extra=more, widths=widths), more)

    def nearest(  # noqa: PLR0913
        self,
        i: int,
        place: Place,
        families: tuple[Factor, ...],
        bad: set[int],
        *,
        extra: int,
        widths: tuple[float, ...],
    ) -> tuple[int, tuple[int, ...]]:
        """The nearest free nodes on both sides of an absorber, a width times as many as the conditions on them: the
        first of the widths with room on the grid whose system is regular (spec 9.4)."""
        k, n, base, theta = self.order, self.grid.n, math.ceil(place.x), (-place.x) % 1
        moved_families = [f.moved(place.x) for f in families]
        short = None  # the nodes that the last width without room needs, and the free ones
        for width in widths:
            size, offsets = k + extra, []
            while len(offsets) < size:
                free = (j for j in preferred(theta, base, n) if base + j not in bad)
                offsets = list(itertools.islice(free, size))
                if len(offsets) < size:
                    break
                size = mixed.size(moved_families, k, [j + theta for j in offsets], width, extra)
            if len(offsets) < size:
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

    def near(
```

In `src/openconv/trapezoid.py`, replace:
```python
    def end_held(
```
with:
```python
    def end_held(  # noqa: PLR0913
```

In `src/openconv/trapezoid.py`, replace:
```python
        points: tuple[list[Place], list[Place], list[Place], list[Place]],
```
with:
```python
        points: tuple[list[Place], list[Place], list[Place], list[Place]],
        *,
        avoid: frozenset[int],
```

In `src/openconv/trapezoid.py`, replace:
```python
        base, offsets = self.stencil(i, place, singular([q for q in outer if q not in plain] + later))
```
with:
```python
        bad = singular([q for q in outer if q not in plain] + later) | self.void
        base, offsets = self.stencil(i, place, bad, avoid)
```

In `src/openconv/trapezoid.py`, replace:
```python
        groups: dict[Fraction, list[int]] = {}
        for number, site in enumerate(sites):
            if site.held[0].rank in (DATA, END):
                groups.setdefault(site.held[0].x, []).append(number)
```
with:
```python
        groups: dict[tuple[object, ...], list[int]] = {}
        for number, site in enumerate(sites):  # absorbers merge with absorbers only
            if site.held[0].rank in (DATA, END):
                groups.setdefault((site.held[0].x, site.families, site.settled, site.extra), []).append(number)
```

In `src/openconv/trapezoid.py`, replace:
```python
            family = tables.family(site.problem)
            shared, points = split(site)
            key = (site.term, site.offsets, site.problem.key if family is None else family, shared)
```
with:
```python
            family = None if site.families else tables.family(site.problem)
            shared, points = split(site)
            key = (site.term, site.offsets, site.problem.key if family is None else family, shared)
            key += (site.families, site.settled, site.extra)
```

In `src/openconv/trapezoid.py`, replace:
```python
    def skips(
```
with:
```python
    def skips(  # noqa: PLR0913
```

In `src/openconv/trapezoid.py`, replace:
```python
    ) -> bool:
        """Whether a term that diverges at output i adds nothing there, its coefficient being zero (spec 10).
```
with:
```python
        *,
        families: dict[Fraction, tuple[Factor, ...]],
    ) -> bool:
        """Whether a term that diverges at output i adds nothing there, its coefficient being zero (spec 10). Each extra
        family of the data must converge with the factors at its point too (spec 9.4).
```

In `src/openconv/trapezoid.py`, replace:
```python
        for x, place in places.items():
            on = sides(x, lo, hi)
            if not lo <= x <= hi or converges(place.factor, on):
```
with:
```python
        for x, declared in groups.items():
            place, on = places[x] if x in places else self.place(i, x, []), sides(x, lo, hi)
            products = (place.factor, *(place.factor.merged(f) for f in families.get(x, ())))
            total = next((f for f in products if not converges(f, on)), None)
            if not lo <= x <= hi or total is None:
```

In `src/openconv/trapezoid.py`, replace:
```python
            alone = all(converges(Factor(p.alpha, odd=p.odd), on) for p, _ in groups[x])
            move = f": an output_shift such as output_shift={self.other} moves the outputs off the points"
            if all(kernel for _, kernel in groups[x]):
```
with:
```python
            alone = all(converges(Factor(p.alpha, odd=p.odd), on) for p, _ in declared)
            move = f": an output_shift such as output_shift={self.other} moves the outputs off the points"
            if all(kernel for _, kernel in declared):
```

In `src/openconv/trapezoid.py`, replace:
```python
            if x == self.at(i) and len(groups[x]) > 1 and alone:  # the points meet only at the output
```
with:
```python
            if x == self.at(i) and len(declared) > 1 and alone:  # the points meet only at the output
```

In `src/openconv/trapezoid.py`, replace:
```python
            elif x == self.at(i) and self.leaves(i, index, groups[x]):
                hint = move
            note = ""
            if self.images is not None and index >= self.images:
                note = f": parity mirrors the kernel's point at r = {-place.sigma + 0.0:.6g} there"
            elif self.first and place.sigma.real < 0:  # outputs from a later node: the full line of parity
                note = ": parity sums over the full line, r < 0 included"
            raise ValueError(
                f"the integral diverges at y = {self.y[i]:.6g}: the exponents at r = {place.sigma + 0.0:.6g}"
                f" add up to {float(place.factor.alpha):g}{note}{hint}",
```
with:
```python
            elif x == self.at(i) and self.leaves(i, index, declared):
                hint = move
            note = "" if total is place.factor else " with an extra family of the data"
            if self.images is not None and index >= self.images:
                note += f": parity mirrors the kernel's point at r = {-place.sigma + 0.0:.6g} there"
            elif self.first and place.sigma.real < 0:  # outputs from a later node: the full line of parity
                note += ": parity sums over the full line, r < 0 included"
            raise ValueError(
                f"the integral diverges at y = {self.y[i]:.6g}: the exponents at r = {place.sigma + 0.0:.6g}"
                f" add up to {float(total.alpha):g}{note}{hint}",
```

In `src/openconv/trapezoid.py`, replace:
```python
    def stencil(self, i: int, place: Place, bad: set[int]) -> tuple[int, tuple[int, ...]]:
        """The node at or right of the site, and k nodes around it inside the grid as offsets from it (spec 9.1).

        A node on a point in u whose factor is infinite gives way to the next free node past the other end.
        """
        k, n = self.order, self.grid.n
        base = math.ceil(place.x)
```
with:
```python
    def stencil(
        self,
        i: int,
        place: Place,
        bad: set[int],
        avoid: frozenset[int] = frozenset(),
    ) -> tuple[int, tuple[int, ...]]:
        """The node at or right of the site, and k nodes around it inside the grid as offsets from it (spec 9.1).

        A node on a point in u whose factor is infinite gives way to the next free node past the other end, and so
        does one in avoid, unless the grid then has too few nodes (spec 9.4).
        """
        if avoid:
            with contextlib.suppress(ValueError):
                return self.stencil(i, place, bad | avoid)
        base = math.ceil(place.x)
        if place.x == base and base in self.void:  # off its own node, two more nodes keep its error near the plain one
            with contextlib.suppress(ValueError):
                return self.around(i, place, bad, min(self.order + mixed.EXTRA, COUNT - 1))
        return self.around(i, place, bad, self.order)

    def around(self, i: int, place: Place, bad: set[int], k: int) -> tuple[int, tuple[int, ...]]:
        """The node at or right of the site, and k free nodes around it inside the grid as offsets from it."""
        n, base = self.grid.n, math.ceil(place.x)
```

In `src/openconv/trapezoid.py`, replace:
```python
        """The problems whose moments rule() loads, for prefetch (spec 9.5)."""
        return list({q.key: q for p in self.problems() for q in tables.needed(p)}.values())
```
with:
```python
        """The problems whose moments rule() loads, for prefetch (spec 9.5): absorbers take those of their rows."""
        out = {q.key: q for g in self.groups.values() if not g.families for q in tables.needed(g.problem)}
        for g in (g for g in self.groups.values() if g.families):
            out |= {q.key: q for q in mixed.needed(g.problem, g.families, g.offsets, self.order, g.settled)}
        return list(out.values())
```

In `src/openconv/trapezoid.py`, replace:
```python
        solved: dict[tuple[str, tuple[int, ...]], dict[tuple[int, ...], np.ndarray]] = {}
        for (group, chunk), u in zip(chunks, smooth, strict=True):
            key = (group.problem.key, group.offsets)
            if group.rows:
                sets = tables.batch(group.problem, chunk.gap, group.offsets, self.order)
            elif key in solved:
                sets = solved[key]
            else:
                sets = solved[key] = tables.weights(group.problem, group.offsets, self.order)
```
with:
```python
        solved: dict[tuple[object, ...], dict[tuple[int, ...], np.ndarray]] = {}
        for (group, chunk), u in zip(chunks, smooth, strict=True):
            sets = self.weights(group, chunk, solved)
```

In `src/openconv/trapezoid.py`, replace:
```python
        return Rule(points, corrections.tocsr())
```
with:
```python
        return Rule(points, corrections.tocsr(), tuple(sorted(self.void)))

    def weights(
        self,
        group: Group,
        chunk: Chunk,
        solved: dict[tuple[object, ...], dict[tuple[int, ...], np.ndarray]],
    ) -> dict[tuple[int, ...], np.ndarray]:
        """The weight sets of a chunk of sites: from rows for a family of problems, else once per problem and stencil,
        mixed for an absorber (spec 9.4)."""
        if group.rows:
            return tables.batch(group.problem, chunk.gap, group.offsets, len(group.offsets))
        key = (group.problem.key, group.offsets, group.families, group.settled, group.extra)
        if key in solved:
            return solved[key]
        if group.families:
            solved[key] = mixed.weights(
                group.problem,
                group.families,
                group.offsets,
                self.order,
                group.settled,
                extra=group.extra,
            )
        else:
            solved[key] = tables.weights(group.problem, group.offsets)
        return solved[key]
```

In `src/openconv/trapezoid.py`, replace:
```python
    return p.logs == 0 and p.alpha >= 0 and float(p.alpha).is_integer() and (int(p.alpha) % 2 == 1) == p.odd


def grouped(
```
with:
```python
    return p.logs == 0 and p.alpha >= 0 and float(p.alpha).is_integer() and (int(p.alpha) % 2 == 1) == p.odd


def extra_families(extra: Sequence[Power]) -> list[Power]:
    """The extra families of a data form (spec 8), each once: at real points, of no odd version, and none that is a
    polynomial in r, which the smooth part of the data holds."""
    if len(extra) > MAX_FAMILIES:
        raise ValueError(
            f"a data form takes at most {MAX_FAMILIES} extra families, with their mirror images under parity, got"
            f" {len(extra)}",
        )
    for p in extra:
        z = constant(p)
        if z.imag != 0:
            raise NotImplementedError(f"extra families need real points, got r = {z:.6g}")
        if p.odd:
            raise NotImplementedError(
                f"extra families have no odd version: |r - a|^g sign(r - a) is (r - a) |r - a|^(g - 1), so"
                f" power({p.alpha - 1:g}, at={z.real:.6g}) declares it, with the smooth part times r - a",
            )
        if polynomial(p):
            raise ValueError(
                f"the extra family with exponent {p.alpha:g} at r = {z.real:.6g} is a polynomial in r, which the"
                " smooth part of the data holds: leave it out",
            )
    return list(dict.fromkeys(extra))


def family(p: Power, x: Fraction) -> Factor:
    """An extra family as a factor at x steps."""
    return Factor(p.alpha, x, p.logs)


def stations(
    families: dict[Fraction, tuple[Factor, ...]],
    span: tuple[Fraction, Fraction],
) -> list[tuple[Fraction, tuple[Factor, ...]]]:
    """The absorbers of a term in order, each with its families: one at each family in the range by position, then one
    at each range end for those beyond it (spec 9.4)."""
    lo, hi = span
    ordered = sorted(families.items())
    behind = tuple(f for x, fs in ordered if x <= lo for f in fs)
    past = tuple(f for x, fs in ordered if x >= hi for f in fs)
    return [(x, fs) for x, fs in ordered if lo < x < hi] + [(end, fs) for end, fs in ((lo, behind), (hi, past)) if fs]


def preferred(theta: Fraction, base: int, n: int) -> Iterator[int]:
    """The offsets from base in the order absorbers take them, inside the grid: nearest first on both sides of the
    site, the right one on a tie. At a range end too, as the data goes on past it (spec 9.4)."""
    lo, hi = -base, n - 1 - base
    right = ((j + theta, 0, j) for j in range(hi + 1))
    left = ((-j - theta, 1, j) for j in range(-1, lo - 1, -1))
    yield from (j for *_, j in heapq.merge(right, left))


def far_sides(points: Sequence[Fraction], span: tuple[Fraction, Fraction], n: int) -> frozenset[int]:
    """The nodes on the far side of each point outside the range, its own node included, which stencils keep off: a
    stencil that straddles such a point leaves residues that the absorbers take only with large weights (spec 9.4)."""
    lo, hi = span
    out: set[int] = set()
    for x in points:
        if x >= hi:
            out.update(range(math.ceil(x) if x > hi else math.floor(x) + 1, n))
        else:
            out.update(range(math.floor(x) + 1 if x < lo else math.ceil(x)))
    return frozenset(out)


def grouped(
```

In `src/openconv/trapezoid.py`, replace:
```python
    """What the sites of the terms at one place share when they merge: problem, stencil and the points they hold."""
    return (site.problem.key, site.base, site.offsets, tuple((q.x, q.factor, q.data, q.rank) for q in site.held))
```
with:
```python
    """What the sites of the terms at one place share when they merge: problem, stencil, families and the points they
    hold."""
    held = tuple((q.x, q.factor, q.data, q.rank) for q in site.held)
    return (site.problem.key, site.base, site.offsets, site.families, site.settled, site.extra, held)
```

- [ ] **Step 6: Zero the void nodes in the copy of the samples**

In `src/openconv/plan.py`, replace:
```python
        self._mirror = line.mirror
```
with:
```python
        self._mirror = line.mirror
        self._void = np.array(rule.void, dtype=int)
```

In `src/openconv/plan.py`, replace:
```python
            raise ValueError(f"f must have shape (n,) or (n, m) with n = {self._n}, got shape {f.shape}")
        return self._backend.apply(f if self._mirror is None else self._mirror @ f) + self._corrections @ f
```
with:
```python
            raise ValueError(f"f must have shape (n,) or (n, m) with n = {self._n}, got shape {f.shape}")
        f[self._void] = 0  # a copy of the caller's samples: the plan reads none on the void nodes of extra families
        return self._backend.apply(f if self._mirror is None else self._mirror @ f) + self._corrections @ f
```

- [ ] **Step 7: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_families.py tests/test_trapezoid.py`
Expected: `155 passed, 6 deselected in 335.80s (0:05:35)`.

- [ ] **Step 8: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1555 passed, 374 deselected`, after about 15 minutes.

- [ ] **Step 9: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/plan.py src/openconv/trapezoid.py src/openconv/weights/mixed.py tests/test_families.py tests/test_trapezoid.py
git commit -q -m "feat(trapezoid): absorbers for the extra families of the data" \
  -m "After a term's usual sites the planner adds an absorber at each extra family of the data inside the summed range and at each range end for the families beyond it. Each absorber holds the points of the usual sites, takes them and the earlier absorbers as earlier sites, and solves mixed weights at the widths of check U. Samples on a family's own node are void unless the family is 0 there in floats: execute zeroes them in a copy, and a usual site on such a node takes two more nodes. The planner rejects complex, odd and polynomial families and more than eight of them."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try again, now with thirteen tests added, as it counts the test of the loaded problems, which takes parameters now: run the same command again. Then `105 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(trapezoid): absorbers for the extra families of the data`; `git status --short` prints nothing.

- [ ] **Step 10: Read every sample of a family with a positive exponent, to see the test catch it**

In `src/openconv/trapezoid.py`, replace:
```python
            if p.alpha <= 0 or p.logs or complex(self.located[p][0][i]) != complex(self.grid.r[j]):
```
with:
```python
            if p.alpha <= 0:
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_families.py -k off_zero
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `2 failed, 20 deselected in 12.15s`, where the case `nan-for-zero-times-a-log` of `test_samples_on_a_family_that_is_off_zero_there_are_not_read` fails with `assert np.float64(nan) < 1e-12` and the case `point-snapped-onto-a-node` with `assert np.float64(9.069646762238648e-05) < 1e-12`: the plan reads the `nan` and the value that the snapped point leaves on the node. After the restore, `git status --short` prints nothing.

- [ ] **Step 11: Let `execute` zero the caller's samples, to see the test catch it**

In `src/openconv/plan.py`, replace:
```python
    return a.astype(complex if a.dtype.kind == "c" else float)
```
with:
```python
    return a.astype(complex if a.dtype.kind == "c" else float, copy=False)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_families.py -k callers_samples
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 21 deselected in 0.95s`, where `test_execute_leaves_the_callers_samples_alone` fails with `AssertionError: assert np.False_` and `where np.False_ = <ufunc 'isinf'>(np.float64(0.0))`: `execute` zeroed the infinite sample in the caller's array. After the restore, `git status --short` prints nothing.

- [ ] **Step 12: Give a void site the nodes of the order alone, to see the test catch it**

In `src/openconv/trapezoid.py`, replace:
```python
                return self.around(i, place, bad, min(self.order + mixed.EXTRA, COUNT - 1))
```
with:
```python
                return self.around(i, place, bad, self.order)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_families.py -k plain_rule
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 21 deselected in 2.49s`, where `test_the_site_on_a_family_it_cannot_read_keeps_the_error_of_the_plain_rule` fails with `assert np.float64(8.789062499979516e-07) < (2 * np.float64(9.765624999630296e-08))`: off its own node, the site with three nodes misses by nine times the error of the plain rule. After the restore, `git status --short` prints nothing.

- [ ] **Step 13: Drop the on-node rule, to see the test catch it**

In `src/openconv/trapezoid.py`, replace:
```python
            if x.denominator == 1 and lo < x < hi:  # its node, left to it, holds samples of the earlier families too
                mine, settled = (*absorbed, *own), ()
            absorbed += own
```
with:
```python
            absorbed += own
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_families.py -k "a-later-one-on-a-node or two-infinite-on-nodes"
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 --` and `1 file changed, 2 deletions(-)`; then `2 failed, 20 deselected in 24.76s`, where the case `a-later-one-on-a-node` of `test_order_6_sums_data_with_families_exactly` fails with `assert np.float64(0.013465113023954367) < 1e-12` and the case `two-infinite-on-nodes` with `assert np.float64(0.03819478435806589) < 1e-12`: the later absorber settles the earlier family, whose samples its node holds. After the restore, `git status --short` prints nothing.

---

### Task 3: The guard, the reports and limit rows near families

**Files:**
- Modify: `src/openconv/weights/mixed.py` (`GUARD`)
- Modify: `src/openconv/trapezoid.py` (`Sites.__init__`, `Sites.rule`, `Sites.weights`, the new `Sites.guard`, and the module function `loudest`)
- Modify: `src/openconv/plan.py` (`Conv._plan` and `Conv.estimate_error`)
- Modify: `src/openconv/diagnostics.py` (`CLASSES` and `weight_class`)
- Modify: `src/openconv/meetings.py` (`Listing.lines`)
- Modify: `src/openconv/limits.py` (`row`)
- Modify: `tests/test_families.py` (one new test)
- Modify: `tests/test_diagnostics.py` (`test_summary_reports_a_dense_plan`, and one new test)
- Modify: `tests/test_limits.py` (one case of `test_limit_rows_reject`)
- Modify: `tests/test_meetings.py` (one case of `test_summary_lists_the_meeting_points`)

**Interfaces:**
- Consumes, from M4i, M5a and Task 2:
  - `Sites.rule()`, which computes the weights of each group in chunks through `Sites.weights(group, chunk, solved)`; a `Chunk` with `nodes`, the stencil nodes of its sites in steps, and `output`, their outputs; `Group.families`, nonempty for an absorber, and `Group.offsets`;
  - `Conv._plan(grid, theta, options)`, which returns the warnings of the plan, and `Conv.estimate_error(f)`, which plans again on every fourth node and passes the warnings of that plan on with a prefix;
  - `openconv.diagnostics.weight_class(group)` and `CLASSES`, the rows of `summary` under `sites by weight class (spec 9.3):`;
  - `openconv.meetings.Listing(sites)`, whose `lines()` gathers the points of each term as `halves(...)` and lists where they meet;
  - `openconv.limits.row(sites, i)`, which interpolates the data at the meeting points of a limit output on the `interpolation(x, n, k)` nodes; `Sites.families(at)` and `Sites.positions(i)` from Task 2 and M5a;
  - `Sites.extra`, the checked families of the data form, from Task 2.
- Produces:
  - `GUARD = 1e9` in `openconv.weights.mixed`; `Sites.messages`, the warnings of the planner, and `Sites.loud`, the largest weight, $r$ and $y$ of each absorber past `GUARD`; `loudest(loud) -> str`, the one warning;
  - the weight class `mixed` in `summary`, which Task 5 reads in its measurements.

**Decisions.**
- One warning per plan (Spec changes for review, item 6). Mixed weights of size $W$ take $W$ times the rounding of the samples, so the families of the data lose about $\log_{10} W$ digits where $W$ passes `GUARD` $= 10^9$. `Sites.guard` notes the largest weight of each absorber past it, and `rule` adds one warning, which names the absorber with the largest weight, its $r$ and $y$, the digits lost, how many more absorbers pass the guard, and that a lower order loses fewer. A plan with a family at a grid end at high order passes it at every output, and a warning for each absorber would bury the report (Review Focus 5).
- The warnings of `estimate_error`. The coarse plan passes its warnings on with the prefix `estimate_error plans on every fourth node, where`, since the warning can now be the guard's as well as one about the steps of the grid.
- The class `mixed` (item 9). `weight_class` puts each absorber into a class of its own, so that `summary` shows how many sites take mixed weights. The test helper `classes` reads the six rows of the weight classes.
- The listing of the meeting points (item 9). Each extra family of the data adds the term times the family to the listing, with the family's point as a data point, so that the listing shows where it meets the kernel's points.
- Limit rows near families (item 8). A limit row interpolates the data with Lagrange weights, which assume a polynomial; where a family of the data lies among its nodes, `row` raises `NotImplementedError` with the hint to the other output shift. Mixed limit rows were not part of check V.
- The tests. `test_mixed_weights_that_lose_digits_to_the_samples_warn_once` plans order 12 on 31 nodes with a family at the grid start, whose absorbers take weights near $10^{11}$ at each output, and counts one warning. `test_summary_counts_the_absorbers_of_extra_families_as_mixed` counts an absorber at each of the 20 outputs of the running integral with its range. `test_limit_rows_reject` adds a family near the limit row of mode $-2$, and `test_summary_lists_the_meeting_points` the family of the running integral at 0.33.

- [ ] **Step 1: Write the failing tests**

In `tests/test_families.py`, replace:
```python
    assert with_family < 2 * plain


@pytest.mark.slow
```
with:
```python
    assert with_family < 2 * plain


def test_mixed_weights_that_lose_digits_to_the_samples_warn_once():
    """At order 12 on 31 nodes the absorbers of a family at the grid start take weights near 1e11 at each output, and
    one warning names the largest."""
    grid = oc.grids.Uniform(h=1 / 30, n=31)
    with pytest.warns(UserWarning, match=r"the mixed weights of the absorber at r = 0 \(y = .*\) reach") as caught:
        oc.Conv(RUNNING, grid, order=12, data=oc.Form(extra=[power(0.5, at=0.0)]))
    assert len(caught) == 1


@pytest.mark.slow
```

In `tests/test_diagnostics.py`, replace:
```python
        oc.Conv(kernel, oc.grids.Uniform(h=0.26, n=41))


def test_summary_reports_a_dense_plan():
```
with:
```python
        oc.Conv(kernel, oc.grids.Uniform(h=0.26, n=41))


def classes(text: str) -> dict[str, str]:
    """The counts of sites by weight class in a summary."""
    lines = text.splitlines()
    start = lines.index("sites by weight class (spec 9.3):") + 1
    return {k.strip(): v for k, v in (line.rsplit(maxsplit=1) for line in lines[start : start + 6])}


def test_summary_reports_a_dense_plan():
```

In `tests/test_diagnostics.py`, replace:
```python
    lines = text.splitlines()
    start = lines.index("sites by weight class (spec 9.3):") + 1
    rows = dict(line.rsplit(maxsplit=1) for line in lines[start : start + 5])
    assert {k.strip(): v for k, v in rows.items()} == {
```
with:
```python
    assert classes(text) == {
```

In `tests/test_diagnostics.py`, replace:
```python
    }
    assert "plan time " in text
```
with:
```python
        "mixed": "0",
    }
    assert "plan time " in text


def test_summary_counts_the_absorbers_of_extra_families_as_mixed():
    """Each output of the running integral with a range takes one absorber of the family at 0.33 (spec 9.4)."""
    data = oc.Form(extra=[oc.power(0.5, at=0.33)])
    text = oc.Conv(oc.kernels.running_integral(), oc.grids.Uniform(h=0.05, n=21), data=data).summary()
    assert classes(text) == {
        "universal": "40",
        "table in n": "0",
        "per site": "0",
        "per site, Euler-Maclaurin": "0",
        "folded": "0",
        "mixed": "20",
    }
```

In `tests/test_limits.py`, replace:
```python
        ),
    ],
```
with:
```python
        ),
        (
            MODE_2,
            GRID,
            {"data": oc.Form(oc.power(-2, at=0), extra=[oc.power(0.5, at=0.12)]), "result": SQUARE},
            NotImplementedError,
            r"the limit row at y = 0 interpolates the data at r = 0, and an extra family of the data at r = 0\.12 lies",
        ),
    ],
```

In `tests/test_limits.py`, replace:
```python
        "principal-value-rounding",
```
with:
```python
        "principal-value-rounding",
        "extra-family",
```

In `tests/test_meetings.py`, replace:
```python
LINE = oc.grids.Uniform(h=0.25, n=17, start=-2.0)
```
with:
```python
LINE = oc.grids.Uniform(h=0.25, n=17, start=-2.0)
FINE = oc.grids.Uniform(h=0.05, n=41)  # the absorbers of an extra family take more nodes than GRID has
```

In `tests/test_meetings.py`, replace:
```python
    "not-affine": (CURVED, GRID, 0.5, None, None),
```
with:
```python
    "not-affine": (CURVED, GRID, 0.5, None, None),
    "data-family": (oc.kernels.running_integral(), FINE, 0.0, oc.Form(extra=[oc.power(-0.5, at=0.33)]), None),
```

In `tests/test_meetings.py`, replace:
```python
        ("not-affine", ["  a kernel point is not a y + b with real a, so its meetings are not predicted"]),
```
with:
```python
        ("not-affine", ["  a kernel point is not a y + b with real a, so its meetings are not predicted"]),
        ("data-family", [f"  y* = 0.33: data point 0.33, support r < y; {SQRT}"]),
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_families.py tests/test_diagnostics.py tests/test_limits.py tests/test_meetings.py`
Expected: `5 failed, 99 passed, 4 deselected in 143.44s (0:02:23)`. `test_mixed_weights_that_lose_digits_to_the_samples_warn_once` fails with `Failed: DID NOT WARN`; the two tests of the weight classes fail on a missing row `mixed`, as `classes` reads the line of the moments as a sixth class, and the new one also finds the absorbers as `table in n`; the case `extra-family` of `test_limit_rows_reject` fails with `Failed: DID NOT RAISE NotImplementedError`; and the case `data-family` of `test_summary_lists_the_meeting_points` finds `meeting points (spec 8): none`.

- [ ] **Step 3: Warn once where mixed weights pass the guard**

In `src/openconv/weights/mixed.py`, replace:
```python
WIDTHS = (1, 1.5, 2, 3, 4, 6, 8, 12)  # where a width is singular, the next one up serves
```
with:
```python
WIDTHS = (1, 1.5, 2, 3, 4, 6, 8, 12)  # where a width is singular, the next one up serves
GUARD = 1e9  # mixed weights above this lose more than 7 digits to the noise of the samples: a lower order beats them
```

In `src/openconv/trapezoid.py`, replace:
```python
        self.void: set[int] = set()  # nodes of extra families that the samples hold off 0: execute zeroes them
```
with:
```python
        self.void: set[int] = set()  # nodes of extra families that the samples hold off 0: execute zeroes them
        self.messages: list[str] = []  # warnings for the plan: mixed weights that lose digits to the samples' noise
        self.loud: list[tuple[float, float, float]] = []  # the largest mixed weight past GUARD, r and y, per absorber
```

In `src/openconv/trapezoid.py`, replace:
```python
            vals.append((h ** (1 + group.p) * self.logs(group, chunk, sets) * u).ravel())
```
with:
```python
            vals.append((h ** (1 + group.p) * self.logs(group, chunk, sets) * u).ravel())
        if self.loud:
            self.messages.append(loudest(self.loud))
```

In `src/openconv/trapezoid.py`, replace:
```python
        else:
            solved[key] = tables.weights(group.problem, group.offsets)
        return solved[key]
```
with:
```python
            self.guard(group, chunk, solved[key])
        else:
            solved[key] = tables.weights(group.problem, group.offsets)
        return solved[key]

    def guard(self, group: Group, chunk: Chunk, sets: dict[tuple[int, ...], np.ndarray]) -> None:
        """Notes where mixed weights pass GUARD: they take that many times the rounding of the samples (spec 9.4)."""
        top = max(float(np.abs(w).max()) for w in sets.values())
        if top > mixed.GUARD:
            x = chunk.nodes[0, 0] - group.offsets[0] - float(group.problem.theta)  # the absorber, in steps
            r, y = float(self.grid.map.phi(np.asarray(self.grid.t0 + x * self.grid.h))), self.y[chunk.output[0]]
            self.loud.append((top, r, float(y)))
```

In `src/openconv/trapezoid.py`, replace:
```python
    return list(dict.fromkeys(extra))
```
with:
```python
    return list(dict.fromkeys(extra))


def loudest(loud: list[tuple[float, float, float]]) -> str:
    """The warning where mixed weights pass GUARD: the largest, and how many more absorbers do (spec 9.4)."""
    top, r, y = max(loud)
    more = f", and those of {len(loud) - 1} more absorbers pass {mixed.GUARD:g}" if len(loud) > 1 else ""
    return (
        f"the mixed weights of the absorber at r = {r:.6g} (y = {y:.6g}) reach {top:.3g}, so the extra families lose up"
        f" to {math.log10(top):.0f} digits to the rounding of the samples{more}: a lower order loses fewer"
    )
```

In `src/openconv/plan.py`, replace:
```python
        """Builds T and C, and returns the warnings where the steps of the grid do not resolve the kernel (spec 13)."""
```
with:
```python
        """Builds T and C, and returns the warnings where the steps of the grid do not resolve the kernel, or where
        mixed weights lose digits (spec 13)."""
```

In `src/openconv/plan.py`, replace:
```python
        rule = sites.rule()
```
with:
```python
        rule = sites.rule()
        messages += sites.messages
```

In `src/openconv/plan.py`, replace:
```python
                f"estimate_error plans on every fourth node, so its estimate needs that grid to resolve the kernel"
                f" too: {message}",
```
with:
```python
                f"estimate_error plans on every fourth node, where {message}",
```

- [ ] **Step 4: Put the absorbers into the reports**

In `src/openconv/diagnostics.py`, replace:
```python
CLASSES = ("universal", "table in n", "per site", "per site, Euler-Maclaurin", "folded")  # spec 9.3
```
with:
```python
CLASSES = ("universal", "table in n", "per site", "per site, Euler-Maclaurin", "folded", "mixed")  # spec 9.3, 9.4
```

In `src/openconv/diagnostics.py`, replace:
```python
    problem = group.problem
```
with:
```python
    problem = group.problem
    if group.families:  # the absorbers of extra families of the data
        return "mixed"
```

In `src/openconv/diagnostics.py`, replace:
```python
    if all(f.at.denominator <= DENOMINATOR for f in factors):
        return "table in n"
    return "per site"
```
with:
```python
    return "table in n" if all(f.at.denominator <= DENOMINATOR for f in factors) else "per site"
```

In `src/openconv/meetings.py`, replace:
```python
            missed |= dict.fromkeys(skipped)
```
with:
```python
            missed |= dict.fromkeys(skipped)
            # the data's extra families: each adds the term times the family, with its own meetings
            terms += [(term, points + halves(f, Fraction(0), constant(f), "data point")) for f in sites.extra]
```

- [ ] **Step 5: Reject limit rows near families**

In `src/openconv/limits.py`, replace:
```python
    for x, mass in sides[0].items():
        for j, w in interpolation(x, sites.grid.n, sites.order):
```
with:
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
            )
        for j, w in weights:
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_families.py tests/test_diagnostics.py tests/test_limits.py tests/test_meetings.py`
Expected: `104 passed, 4 deselected in 142.88s (0:02:22)`.

- [ ] **Step 7: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1559 passed, 374 deselected`, after about 15 minutes.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/diagnostics.py src/openconv/limits.py src/openconv/meetings.py src/openconv/plan.py src/openconv/trapezoid.py src/openconv/weights/mixed.py tests/test_diagnostics.py tests/test_families.py tests/test_limits.py tests/test_meetings.py
git commit -q -m "feat(diagnostics): one warning where mixed weights lose digits, and the absorbers in the reports" \
  -m "Mixed weights of size W take W times the rounding of the samples, so the plan warns where a weight passes 1e9, in one warning that names the absorber with the largest weight, its r and y, the digits lost and how many more absorbers pass. estimate_error passes the warnings of its coarse plan on with a prefix. summary counts the absorbers in a weight class of their own, and the listing of the meeting points takes each family point as a data point. A limit row whose nodes hold an extra family raises NotImplementedError with a hint to the other output shift."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try again, now with fifteen tests added: run the same command again. Then `105 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(diagnostics): one warning where mixed weights lose digits, and the absorbers in the reports`; `git status --short` prints nothing.

- [ ] **Step 9: Warn for each absorber, to see the test catch it**

In `src/openconv/trapezoid.py`, replace:
```python
            self.messages.append(loudest(self.loud))
```
with:
```python
            self.messages.extend(loudest([x]) for x in self.loud)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_families.py -k warn_once
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 22 deselected in 0.68s`: the test finds a warning from the absorber of each output, `assert 30 == 1`. After the restore, `git status --short` prints nothing.

---

### Task 4: Parity mirrors the families

**Files:**
- Modify: `src/openconv/parity.py` (the new `full`)
- Modify: `src/openconv/plan.py` (`Conv._plan`)
- Modify: `tests/test_parity.py` (one new test)

**Interfaces:**
- Consumes, from M3, M4 and Task 2:
  - `openconv.parity.resolve(kernel, grid, parity, data) -> Parity`, whose `mirror`, where the plan sums over the full line, is the sparse matrix that takes the samples on the half line to the nodes of the full line, `mirror @ f`, with the sign of the parity; `_negative(at)`, the point of a `Power` mirrored about $r = 0$;
  - `Form(*factors, extra=())` and `Power(alpha, at, odd, logs)`;
  - `Rule.void` from Task 2, the void nodes, here of the full line, and `Conv._void`, the samples that `execute` zeroes.
- Produces: `openconv.parity.full(data) -> Form | None`, the data form on the full line, with the mirror image of each extra family; and `Conv._void` on the samples of the half line.

**Decisions.**
- The mirror images (Spec changes for review, item 10). Under parity the plan sums over the full line, so data with a family at $a$ on the half line carry it at $-a$ too, with the sign of the parity. `full` adds the image at $-a$ of each family at $a$, and `dict.fromkeys` keeps a family at $r = 0$ once, since it is its own image. The user declares each family once, on the half line; Section 7 asks the factors of a data form to come in pairs, but those are the user's declarations, and the families have no such check.
- The void samples. A void node of the full line, such as $-0.35$ for an infinite family at 0.35, takes its sample from the half line through `mirror`. `_void` maps the void nodes of the full line through `mirror` to the samples of the half line that they take, and `execute` zeroes those (Review Focus 3).
- The test. `test_parity_mirrors_the_extra_families_of_the_data` compares a plan on the half line with parity against the plan on the full line with both families declared, for even and odd data, with a family between nodes and an infinite one on a node, to $10^{-12}$.

- [ ] **Step 1: Write the failing test**

In `tests/test_parity.py`, replace:
```python
    assert relative(conv.execute(np.exp(-(g.r**2))), exact) < 1e-12


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
```
with:
```python
    assert relative(conv.execute(np.exp(-(g.r**2))), exact) < 1e-12


@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
@pytest.mark.parametrize(("alpha", "at"), [(0.5, 0.33), (-0.5, 0.35)], ids=["between-nodes", "infinite-on-a-node"])
def test_parity_mirrors_the_extra_families_of_the_data(sign, alpha, at):
    """Data with a family at a on the half line sum as on the full line with families at a and -a: the plan adds the
    mirror image, and reads no sample on node 7, which the full line takes at 0.35 and -0.35, for an infinite family
    at 0.35 (spec 7, 9.4)."""
    half, line = oc.grids.Uniform(h=0.05, n=21), oc.grids.Uniform(h=0.05, n=41, start=-1.0)

    def f(r):
        with np.errstate(divide="ignore"):  # the full line puts a node on -0.35 to the last bit
            return data(sign, r) + np.abs(r - at) ** alpha * (1 + r) + sign * np.abs(r + at) ** alpha * (1 - r)

    kernel = oc.Kernel(oc.Term(lambda y, r: np.exp(-((y - r) ** 2))))
    mirrored = oc.Conv(kernel, half, parity=NAMES[sign], data=oc.Form(extra=[oc.power(alpha, at=at)]))
    both = oc.Conv(kernel, line, data=oc.Form(extra=[oc.power(alpha, at=at), oc.power(alpha, at=-at)]))
    assert np.max(np.abs(mirrored.execute(f(half.r)) - both.execute(f(line.r))[20:])) < 1e-12


@pytest.mark.filterwarnings("ignore:the accuracy tests of")  # kernels on grids outside their accuracy tests
```

- [ ] **Step 2: Run it to see it fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_parity.py`
Expected: `4 failed, 124 passed, 46 deselected in 88.15s (0:01:28)`. The cases `between-nodes` miss by $1.5 \times 10^{-3}$, since the half line plans without the mirror image of the family. The cases `infinite-on-a-node` stop in `execute` with `IndexError: index 27 is out of bounds for axis 0 with size 21`, since it zeroes a void node of the full line in the samples of the half line.

- [ ] **Step 3: Mirror the families of a data form**

In `src/openconv/parity.py`, replace:
```python
from scipy import sparse

from openconv.grids import MAX_NODES, Grid, Log, Sinh, Uniform
```
with:
```python
from scipy import sparse

from openconv.forms import Form
from openconv.grids import MAX_NODES, Grid, Log, Sinh, Uniform
```

In `src/openconv/parity.py`, replace:
```python
if TYPE_CHECKING:
    from openconv.forms import Form
    from openconv.kernels.terms import Coefficient, Point
```
with:
```python
if TYPE_CHECKING:
    from openconv.kernels.terms import Coefficient, Point
```

In `src/openconv/parity.py`, replace:
```python
    return -parity if sum(p.odd for p in factors if p.at == 0) % 2 else parity


def _key(p: Power, side: int) -> tuple[float, bool, int, float, float]:
```
with:
```python
    return -parity if sum(p.odd for p in factors if p.at == 0) % 2 else parity


def full(data: Form | None) -> Form | None:
    """The data form on the full line: its extra families with their mirror images, at -a for a family at a."""
    if data is None:
        return None
    images = [Power(p.alpha, _negative(p.at), p.odd, p.logs) for p in data.extra]
    return Form(*data.factors, extra=list(dict.fromkeys([*data.extra, *images])))


def _key(p: Power, side: int) -> tuple[float, bool, int, float, float]:
```

- [ ] **Step 4: Plan with the mirror images, and zero the samples that the void nodes take**

In `src/openconv/plan.py`, replace:
```python
        line = mirrors.resolve(kernel, grid, options["parity"], data)
```
with:
```python
        line = mirrors.resolve(kernel, grid, options["parity"], data)
        if line.mirror is not None:
            data = mirrors.full(data)
```

In `src/openconv/plan.py`, replace:
```python
        self._void = np.array(rule.void, dtype=int)
```
with:
```python
        void = np.array(rule.void, dtype=int)  # the void nodes of extra families; under parity, the samples they take
        self._void = void if line.mirror is None else np.unique(line.mirror[void].indices)
```

- [ ] **Step 5: Run the test to see it pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_parity.py`
Expected: `128 passed, 46 deselected in 88.35s (0:01:28)`.

- [ ] **Step 6: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1563 passed, 374 deselected`, after about 15 minutes.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/parity.py src/openconv/plan.py tests/test_parity.py
git commit -q -m "feat(parity): mirror the extra families of the data" \
  -m "Under parity the plan sums over the full line, so data with a family at a carry it at -a too. full adds the mirror image of each family of the data form, and the plan zeroes the samples of the half line that the void nodes of the full line take through the mirror."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try again, now with sixteen tests added: run the same command again. Then `105 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(parity): mirror the extra families of the data`; `git status --short` prints nothing.

- [ ] **Step 8: Plan without the mirror images, to see the test catch it**

In `src/openconv/plan.py`, replace:
```python
        line = mirrors.resolve(kernel, grid, options["parity"], data)
        if line.mirror is not None:
            data = mirrors.full(data)
```
with:
```python
        line = mirrors.resolve(kernel, grid, options["parity"], data)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_parity.py -k extra_families
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 --` and `1 file changed, 2 deletions(-)`; then `4 failed, 170 deselected in 1.11s`: without the mirror images the half line misses by $1.5 \times 10^{-3}$ between nodes and by 0.85 and 0.76 with the infinite family on a node. After the restore, `git status --short` prints nothing.

- [ ] **Step 9: Zero the void nodes of the full line in the samples of the half line, to see the test catch it**

In `src/openconv/plan.py`, replace:
```python
        self._void = void if line.mirror is None else np.unique(line.mirror[void].indices)
```
with:
```python
        self._void = void
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_parity.py -k extra_families
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `2 failed, 2 passed, 170 deselected in 1.07s`: the cases `infinite-on-a-node` stop in `execute` with `IndexError: index 27 is out of bounds for axis 0 with size 21`, and the cases `between-nodes`, which have no void node, pass. After the restore, `git status --short` prints nothing.

---

### Task 5: Measurements and the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 4.3, 7, 8, 9.1, 9.3, 9.4, 10, 13, 14, 17 and 18)

**Interfaces:**
- Consumes, from Tasks 1 to 4: `Conv(kernel, grid, order=k, data=Form(extra=[power(g, at=a, logs=l)]))`, `Conv.execute(f)` and `Conv.summary()` with the class `mixed`; `builtin.running_integral()` and `builtin.abel()`.
- Produces: the spec with items 1 to 11 of the Spec changes for review. No code.

**Decisions.**
- The runs. Data $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, through the running integral against mpmath at 30 digits, at $k = 3$, 4 and 6, where 6 sums both exactly, and the plain rule at order 6 in the last column. These are the cases of check V that run in seconds; the cases of the Abel and Riemann-Liouville kernels run in the slow test of Task 2. Two families run on $n = 41$, the grid of check V. The plan time is the Abel kernel's at order 6 on $n = 21$, cold and then from the cache, each in a process of its own.
- The spec. The blocks of Step 3 carry items 1 to 11 into the spec. Section 9.4 is rewritten from checks U and V, and Section 18 gets a paragraph **Run in M5b.** with the cases that did not run.

- [ ] **Step 1: Run the families through `Conv` at three orders**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/exact.py" <<'EOF'
import warnings

import mpmath as mp
import numpy as np

import openconv as oc
from openconv.kernels import builtin

P, Q = (0.3, -1.2, 0.8, 2.0, -0.7, 0.4), (0.5, 0.9, -0.6)
GRID, FINE = oc.grids.Uniform(h=0.05, n=21), oc.grids.Uniform(h=0.025, n=41)
NODE, EARLY, LATE = float(GRID.r[7]), float(FINE.r[14]), float(FINE.r[26])
ONE = [
    ("between nodes", GRID, [(0.5, 0.33, 0)]),
    ("on a node", GRID, [(0.5, NODE, 0)]),
    ("infinite on a node", GRID, [(-0.5, NODE, 0)]),
    ("infinite between", GRID, [(-0.5, 0.33, 0)]),
    ("with a log", FINE, [(0.5, 0.33, 1)]),
    ("behind the start", GRID, [(0.5, -0.5, 0)]),
    ("at the start", GRID, [(0.5, 0.0, 0)]),
    ("at the end", GRID, [(0.5, 1.0, 0)]),
]
TWO = [
    ("on nodes, read", FINE, [(0.5, EARLY, 0), (0.5, LATE, 0)]),
    ("on nodes, void", FINE, [(-0.5, EARLY, 0), (-0.5, LATE, 0)]),
    ("between, then read", FINE, [(0.5, 0.33, 0), (0.5, LATE, 0)]),
    ("between, then void", FINE, [(0.5, 0.33, 0), (-0.5, LATE, 0)]),
]


def f(r, families):
    total = sum(c * r**m for m, c in enumerate(P))
    for g, a, logs in families:
        d = abs(r - a)
        part = (mp.inf if g <= 0 else mp.mpf(0)) if d == 0 else d**g * mp.log(d) ** logs
        total += part * sum(c * r**m for m, c in enumerate(Q))
    return total


def finite(r, families):
    v = f(r, families)
    return v if mp.isfinite(v) else mp.mpf(0)


def errors(grid, families, orders):
    with mp.workdps(30):
        x = np.array([float(v) if mp.isfinite(v) else np.inf for v in (f(mp.mpf(float(r)), families) for r in grid.r)])
        cuts = [a for _, a, _ in families]
        exact = []
        for y in grid.r:
            ends = sorted({0.0, min(float(y), 1.0), *(a for a in cuts if 0 < a < min(float(y), 1.0))})
            exact.append(float(mp.quad(lambda r: finite(r, families), ends)) if ends[-1] > 0 else 0.0)
    out = []
    for k in orders:
        data = oc.Form(extra=[oc.power(g, at=a, logs=logs) for g, a, logs in families])
        conv = oc.Conv(builtin.running_integral(), grid, order=k, data=data)
        out.append(np.max(np.abs(conv.execute(x) - exact)))
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore")
        plain = oc.Conv(builtin.running_integral(), grid, order=6).execute(x)
    out.append(np.max(np.abs(plain - exact)))
    return out


print(f"{'one family':22} {'k = 3':>9} {'k = 4':>9} {'k = 6':>9} {'plain, 6':>9}")
for name, grid, families in ONE:
    print(f"{name:22}", *(f"{e:9.2g}" for e in errors(grid, families, (3, 4, 6))))
print(f"{'two families, n = 41':22} {'k = 6':>9} {'plain, 6':>9}")
for name, grid, families in TWO:
    print(f"{name:22}", *(f"{e:9.2g}" for e in errors(grid, families, (6,))))
EOF
OPENCONV_CACHE_DIR="$tmp/cache" systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/exact.py"
rm -rf "$tmp"
```
Expected: after about 100 s, with no warning:
```text
one family                 k = 3     k = 4     k = 6  plain, 6
between nodes            4.2e-06   1.5e-07   1.1e-16    0.0012
on a node                3.7e-06   1.5e-07   1.1e-16    0.0036
infinite on a node       1.7e-05   1.5e-07   1.4e-14       nan
infinite between         3.1e-06   1.5e-07   1.8e-15      0.21
with a log               3.2e-07     5e-09   1.6e-15   0.00077
behind the start         1.8e-06   5.3e-08   2.2e-16   1.2e-09
at the start             2.8e-06   1.5e-07   2.3e-14   0.00043
at the end               7.4e-07   1.3e-07   1.3e-14   0.00065
two families, n = 41       k = 6  plain, 6
on nodes, read           1.9e-15    0.0027
on nodes, void           3.8e-13       nan
between, then read       1.1e-15    0.0014
between, then void       1.5e-13       nan
```
At $k = 6$ each case is exact to the rounding, where the plain rule misses by up to 0.21 or returns nan on a void node. At $k = 3$ and 4 the degree 5 of $f_0$ lies beyond the order, and the errors are those of the order.

- [ ] **Step 2: Plan the Abel transform with a family, cold and from the cache**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/cold.py" <<'EOF'
import openconv as oc
from openconv.kernels import builtin

grid = oc.grids.Uniform(h=0.05, n=21)
data = oc.Form(extra=[oc.power(0.5, at=0.3371)])
print(oc.Conv(builtin.abel(), grid, order=6, data=data).summary())
EOF
for run in 1 2; do
  OPENCONV_CACHE_DIR="$tmp/cache" systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/cold.py"
done
rm -rf "$tmp"
```
Expected: after about 100 s, the summary of the first plan:
```text
abel() on Uniform(h=0.05, n=21, start=0.0): order 6, output_shift 0, eps 2.22e-15, parity None, backend 'auto', data Form(factors=(), extra=(Power(alpha=0.5, at=0.3371, odd=False, logs=0),))
T: dense, a 21 x 21 matrix, 3.53 kB
C: 383 entries, 9.38 kB
sites by weight class (spec 9.3):
  universal                              2
  table in n                            38
  per site                               0
  per site, Euler-Maclaurin              0
  folded                                 0
  mixed                                 20
moments of 80 problems: 40 shipped, 0 cached, 40 computed
meeting points (spec 8), where the result can carry the terms |y - y*|^e:
  y* = 0: kernel points 0, y and -y, support r > y; e = 1 log, 2 log, 3 log, 4 log, 5 log, 6 log; warning: no family declared
  y* = 0.3371: kernel point y, data point 0.3371, support r > y; e = 1 log, 2 log, 3 log, 4 log, 5 log, 6 log; warning: no family declared
  y* = 1: kernel point y, grid end 1, support r > y; e = 1/2, 3/2, 5/2, 7/2, 9/2, 11/2; warning: no family declared
plan time 102 s: sites 0.0396 s, weights and C 102 s, T 0.000209 s
```
then the summary of the second, which reads the moments from the cache folder: the same lines, but for `moments of 80 problems: 40 shipped, 40 cached, 0 computed` and `plan time 0.244 s: sites 0.0398 s, weights and C 0.204 s, T 0.000159 s`.

- [ ] **Step 3: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
Checks I and R show that this works, at a cost:

- The weights grow, up to $4 \times 10^4$ with the stencil widths of Section 9.4. For smooth data at $k = 10$ they are $7$.
- The accuracy stays high. At $k = 10$, $N = 160$ and noise of $10^{-16}$, the error is $1.0 \times 10^{-14}$ for the family $x^{1/2}$ and $1.7 \times 10^{-15}$ for $x^2 \log x$.
```
with:
```
Checks I, R and U show that this works, at a cost:

- The weights grow, up to $4 \times 10^4$ at $k = 10$ with the stencil widths of Section 9.4. For smooth data at $k = 10$ they are $7$. Up to $k = 19$ they pass $10^9$ only for $x^{1/2} \log x$ at an end from $k = 9$, where a lower order is more accurate (check U).
- The accuracy stays high. At $k = 10$, $N = 160$ and noise of $10^{-16}$, the error is $1.0 \times 10^{-14}$ for the family $x^{1/2}$ and $1.7 \times 10^{-15}$ for $x^2 \log x$. From weights of $10^7$ on, the error is $0.37$ to $0.93$ times $h \varepsilon \max \lvert e_j \rvert$ (check U).
- The solve takes twice the digits of the moments. At 80 digits from moments of 40 the weights stay within $1.06$ times of a reference at 300 digits, where a solve at 40 loses up to $48.5$ times (check U).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- **Data forms.** On the full line the data form must be even or odd too: a factor at $\sigma \ne 0$ needs an equal factor at $-\sigma$, or the plan raises. An odd factor at $r = 0$, such as `power(1, at=0, odd=True)`, flips the parity of the samples (Section 8). Under the fold the form acts on the grid only.
```
with:
```
- **Data forms.** On the full line the data form must be even or odd too: a factor at $\sigma \ne 0$ needs an equal factor at $-\sigma$, or the plan raises. Extra families need no such pair: the plan adds the mirror image at $-a$ of each family at $a$, and voids the samples of the half line that feed a void node of the full line (Section 9.4). An odd factor at $r = 0$, such as `power(1, at=0, odd=True)`, flips the parity of the samples (Section 8). Under the fold the form acts on the grid only.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- The extra families are corrected on the samples with mixed weights (Section 9.4).
```
with:
```
- The extra families are corrected on the samples with mixed weights (Section 9.4), at sites of their own, the absorbers. A limit row whose interpolation nodes hold an extra family raises `NotImplementedError`, with a hint to the output shift that moves the outputs off the points of $R$.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- **Families:** for mixed weights only, the exponents and log powers of the extra families and their positions.
```
with:
```
- **Families:** for mixed weights only, the exponents and log powers of the extra families and their positions, and the families of earlier absorbers that the site keeps exact. The earlier sites of an absorber carry their own problems, since their weights are mixed too (Section 9.4).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
| folded | range ends whose points, complex points among them, all lie at least 12 steps away, in the range or straight above the end | 1 to 4 ms per output, without moments (M4b). For $k \le 3$ the end reach exceeds 4000 steps, so on mapped grids the range ends of every output hold its pairs, folded: $2.4$ to $2.5$ ms per output on a Log grid with $k = 2$, against $0.09$ to $0.6$ ms at $k = 6$ (M4d) |
```
with:
```
| folded | range ends whose points, complex points among them, all lie at least 12 steps away, in the range or straight above the end | 1 to 4 ms per output, without moments (M4b). For $k \le 3$ the end reach exceeds 4000 steps, so on mapped grids the range ends of every output hold its pairs, folded: $2.4$ to $2.5$ ms per output on a Log grid with $k = 2$, against $0.09$ to $0.6$ ms at $k = 6$ (M4d) |
| mixed | absorbers of extra families (Section 9.4) | 0.2 to 3.2 s per plan of the running integral, and 0.02 to 0.06 s from the cache; Abel at $k = 6$ 101, 233 and 320 s at $n = 21$, 101 and 201, and 0.10 to 1.76 s from the cache (check V) |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
The weights of Section 4.3 treat all families at once, on the samples. Their stencil has as many nodes as conditions (square) or more, with minimum-norm weights. Check R (math item 9) chose the width for each family and order: the narrowest of 1, 1.5, 2 and 3 times the number of conditions whose error under noise of $10^{-16}$ at $N = 160$ is within 10 times the best.

| family | $k = 2$ | $k = 6$ | $k = 10$ |
|---|---|---|---|
| $x^{1/2}$ | square | square | 3 times |
| $x^{3/2}$ | square | square | 3 times |
| $x^2 \log x$ | square | square | 2 times |

With these widths the weights stay at or below $4 \times 10^4$, and at $k = 10$ and $N = 160$ the error is $1.0 \times 10^{-14}$, $5.4 \times 10^{-16}$ and $1.7 \times 10^{-15}$ for the three families. Square weights at $k = 10$ reach $3 \times 10^9$ and stall under noise. Wider stencils need $u_c$ resolved over more nodes, so on coarse grids narrower ones win: at $N = 20$ and $k = 10$ the error for $x^{1/2}$ is $3.9 \times 10^{-10}$ with 1.5 times the width and $8.5 \times 10^{-8}$ with 3 times.

Between the measured orders M5 takes the width of the next one above: square up to $k = 6$, and the width of $k = 10$ from $k = 7$ on. Other families are square up to $k = 6$ and take 3 times the number of conditions from $k = 7$ on, the widest of the chosen widths. Orders above $10$ are not measured; M5 extends check R to them before it allows extra families there.

Families with $\gamma_c \ge k$ need no correction.
```
with:
```
The weights of Section 4.3 treat all families at once, on the samples, at sites of their own: the absorbers. After a term's usual sites the planner adds one at each family point inside the summed range, in order of position, and one at each range end for the families beyond it. An absorber has the factor $1$, holds every point the usual sites hold, and takes the usual sites and the earlier absorbers as earlier sites, with their own problems (Section 9.1), so that its moments are what they leave over. Its rows are $\xi^m$ for $m < k$ and each family, with each of its log powers, times $\xi^m$ for $m < \lceil k - \gamma_c \rceil$, less the rows that the others imply. It keeps the families of the earlier absorbers exact with zero right-hand sides, except on a node inside the summed range: the trapezoid sum leaves that node out, and with it their samples there, so the absorber takes those families as its own. With zero right-hand sides there, two families on nodes reach weights of $10^{13}$ and errors of $10^{-2}$ (check V).

**Widths.** Check U chose the stencil width for each order, in multiples of the number of conditions: the narrowest whose error under noise of $10^{-16}$ at $N = 160$ and $320$ stays within about 10 times the best, for the families $x^{1/2}$, $x^{3/2}$, $x^2 \log x$, $x^{1/2} \log x$ and $x^{-1/2}$.

| sites | $k \le 5$ | 6 | 7 | 8 | 9 | 10 | 11 | 12 to 14 | 15 to 19 |
|---|---|---|---|---|---|---|---|---|---|
| at an end | 1 | 1.5 | 2 | 3 | 4 | 6 | 6 | 8 | 12 |
| on the line | 1 | 1 | 1 | 1.5 | 2 | 2 | 3 | 3 | 6 |

Absorbers take the nearest free nodes on both sides, the right one on a tie, at range ends too. An absorber whose own families all lie within one step of it, inside the hull of its stencil, also takes the rows $\xi^k$ and $\xi^{k + 1}$ with zero right-hand sides, as a pair, since one alone is singular around a void node. For $\gamma = -\tfrac12$ on a node at $k = 2$ to 5 they bring the error from 3.8 to 2500 times the plain error down to 0.55 to 150 times (check V). Sites keep off the far side of family points outside the summed range that they do not hold, unless the grid then has too few nodes. Where a stencil finds no room, the extra rows go first, then the far-side rule, then the width, down to the narrower widths.

**The solve.** The weights are the minimum-norm solution through $A A^{\mathsf T}$, with its rows scaled to their largest entry, at 80 digits from moments of 40 (Section 4.3). A square system is singular where its determinant moves by more than $10^{-3}$ of itself when the solve takes 133 more bits, and then a wider stencil takes it. Weights above $10^9$ mark orders that a lower one beats (check U), and the plan warns (Section 13).

**Void nodes.** On its own node a family is infinite, or $0 \cdot \log 0$, and a point that rounds onto a node leaves a value there that is neither. The plan reads a family's sample on its node only where the family is 0 in floats: a positive exponent, no log, and the point equal to the node to the last bit. Elsewhere the node is void: `execute` zeroes it in a copy of the samples, the trapezoid sum leaves it out, and the absorber on it carries its whole weight. A usual site on a void node takes its stencil off the node, with $\min(k + 2, 19)$ nodes in place of $k$.

**Which families.** Families with $\gamma_c \ge k$ need no correction, and order 0 corrects none, but a family that is infinite at its point keeps its check of convergence at every order (Section 10). Through `Conv` the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, where the plain rule misses by up to $0.21$, and to $3.8 \times 10^{-13}$ with two families on $n = 41$ (M5b).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
If a local problem diverges, for example when the exponents of points that coincide at an output add up to $-1$ or less, the planner raises (Section 13). It checks at every order, order 0 included. A term whose coefficient is zero at an output, on the nodes and midpoints of its range, adds nothing there and is left out, even where its exponents diverge (kernel 14 at $y = 0$, Section 6.5).
```
with:
```
If a local problem diverges, for example when the exponents of points that coincide at an output add up to $-1$ or less, the planner raises (Section 13). It checks at every order, order 0 included, and counts the extra families of the data form. A term whose coefficient is zero at an output, on the nodes and midpoints of its range, adds nothing there and is left out, even where its exponents diverge (kernel 14 at $y = 0$, Section 6.5).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Errors.** `Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change. It checks:
```
with:
```
**Errors.** `Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change. It checks:
- **Extra families.** At most 8 extra families per data form, their mirror images under parity included, since each adds rows to every absorber. A family at a complex point raises `NotImplementedError`, and so does an odd one, with the declaration that takes its place; a family that is a polynomial in $r$ raises `ValueError`, since the smooth part holds it; and an absorber that needs more free nodes than the grid has raises `ValueError`, naming the absorber, the nodes it needs and those the grid has. The weight engine keeps at most 64 factored systems and 256 sets of stored weights.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Warnings.** `Conv` warns at plan time (`UserWarning`) where it plans but cannot vouch for the accuracy, with a message that says what to change. It warns for:
```
with:
```
**Warnings.** `Conv` warns at plan time (`UserWarning`) where it plans but cannot vouch for the accuracy, with a message that says what to change. It warns for:
- **Mixed weights that lose digits.** Where a mixed weight passes $10^9$, the families lose about $\log_{10}$ of it in digits to the rounding of the samples. The plan warns once, naming the absorber with the largest weight, its $r$ and $y$, the digits lost and how many more absorbers pass $10^9$, and that a lower order loses fewer.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- the sites in each weight class of Section 9.3, and for how many of their problems the process found the moments shipped or cached, or computed them, when it first needed them;
```
with:
```
- the sites in each weight class of Section 9.3, the absorbers of extra families as `mixed`, and for how many of their problems the process found the moments shipped or cached, or computed them, when it first needed them;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
  - mixed families;
```
with:
```
  - mixed families: their rows and right-hand sides, singular systems, and stored weights of earlier sites;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after a check in the notes that extends check R to $k = 11$ to $19$, with outside points and earlier sites; M5c, `Sampled` kernels with the FMM interpolation; M5d, grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2); M5e, chain example 1 and criterion 6. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```
with:
```
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after checks U and V in the notes, which extend check R to $k = 11$ to $19$, with outside points and earlier sites, and place the absorbers; M5c, `Sampled` kernels with the FMM interpolation; M5d, grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2); M5e, chain example 1 and criterion 6. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
| 9 | Node count per order for extra families | Section 9.4 | square against minimum-norm weights under noise (check I) | sets the stencil width per family |
```
with:
```
| 9 | Node count per order for extra families | Section 9.4 | square against minimum-norm weights under noise (checks I, R and U), and the absorbers end to end (check V) | sets the stencil width per family and order |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Run in M5a.** Mode $-2$ passes end to end with its limit row (item 8).

- On Uniform grids from 0 to 20 with the field of a hydrogen atom (Section 15), the largest errors against the closed form are $5.2 \times 10^{-6}$, $1.3 \times 10^{-7}$ and $2.5 \times 10^{-9}$ at $k = 6$, and $1.4 \times 10^{-8}$, $2.5 \times 10^{-11}$ and $3.4 \times 10^{-14}$ at $k = 10$, for steps of $1/8$, $1/16$ and $1/32$: orders $5.37$ and $5.68$, and $9.07$ and $9.52$, rising towards $k$. They lie at the first output past $y = 0$, next to the limit row, and openAbel's mode $-2$ has the same errors: the two differ by at most $1.1 \times 10^{-15}$. The limit row returns $H(0) = 2$ exactly.
```
with:
```
**Run in M5a.** Mode $-2$ passes end to end with its limit row (item 8).

**Run in M5b.** The absorbers of item 9 pass end to end through `Conv`: the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, and to $3.8 \times 10^{-13}$ with two on $n = 41$. Not run: mapped grids, the FMM, exponents near $-1$, two or more log powers, Atomic grids and complex points.

- On Uniform grids from 0 to 20 with the field of a hydrogen atom (Section 15), the largest errors against the closed form are $5.2 \times 10^{-6}$, $1.3 \times 10^{-7}$ and $2.5 \times 10^{-9}$ at $k = 6$, and $1.4 \times 10^{-8}$, $2.5 \times 10^{-11}$ and $3.4 \times 10^{-14}$ at $k = 10$, for steps of $1/8$, $1/16$ and $1/32$: orders $5.37$ and $5.68$, and $9.07$ and $9.52$, rising towards $k$. They lie at the first output past $y = 0$, next to the limit row, and openAbel's mode $-2$ has the same errors: the two differ by at most $1.1 \times 10^{-15}$. The limit row returns $H(0) = 2$ exactly.
```

Run: `git diff --stat`
Expected: `.../specs/2026-09-28-openconv-core-design.md       | 49 +++++++++++++---------` and `1 file changed, 29 insertions(+), 20 deletions(-)`.

- [ ] **Step 4: Run every test**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `1937 passed in 2622.79s (0:43:42)`.

- [ ] **Step 5: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): mixed weights for extra families, from checks U and V and the M5b runs"
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try again: run the same command again. Then the commit hooks pass or skip, and the new commit `docs(spec): mixed weights for extra families, from checks U and V and the M5b runs`; `git status --short` prints nothing.
