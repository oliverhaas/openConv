# M4g: Own Rates Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the far pairs of the FMM rates of their own where operators are not shared, so that kernels that decay faster than any exponential, such as the Gaussian, meet criterion 5 with per-pair operators (spec Sections 3 and 11). This is the seventh part of milestone M4 (Section 17). It also settles the minor items that M3 and M4f left: terms below the smallest normal float drop out, every backend zeroes the terms outside the support, the FMM gets a test on the full line of parity, and the spec names the values that the FMM's nodes miss.

**Architecture:** The changes are in `src/openconv/backends/fmm.py`, with one line in `src/openconv/backends/dense.py`. Task 1 decides the Toeplitz form once in the setup and drops a pair whose terms all lie below the smallest normal float, since subnormal values hold too few digits to interpolate. Task 2 lets a pair above the leaves that its side's rate leaves unresolved take a rate for each of its boxes, fitted to the logarithm of its kernel at the nodes. The moments of the side's rate do not serve such a pair, so the apply builds its expansions from the points of its boxes, in batches of bounded size. Task 3 makes the dense backend and the FMM's near field on a layout zero the terms outside the support. Task 4 tests the FMM on the full line of parity against the dense backend. Task 5 puts the measurements into the spec and reruns check T of the notes.

**Tech Stack:** Python 3.14, NumPy, SciPy, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 3 (criteria 4 and 5), 10, 11, 13, 14, 17 and 18. Check T (math item 7) lives in `notes/check_t.py` and `notes/end-corrections.md` Section 12.12. The notes are local and untracked.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of master `7cd10da` with Python 3.14.8. The repository's pre-commit hooks passed over every file the tasks change and left them as they were. The Expected lines come from that run. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed after every task. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`), and in a systemd scope with `MemoryMax=12G`, so that a run that grows past 12 GB is killed and leaves the rest of the machine alone. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty moment cache of its own (`tests/conftest.py`), so the timings include the moments.

**Terms.**
- A pair: a target box $a$ and a source box $b$ of one level of the FMM's tree, of width $w$. A far pair interpolates the kernel on $p \times p$ Chebyshev nodes, a near pair is a pair of leaves summed term by term, and a pair that drops out adds nothing. The codes of `admit` are `SPLIT`, `FAR`, `DROP` and, new in Task 2, `OWN`.
- The side's rate: the FMM shifts the kernel by $e^{\lambda (t - s)}$, with one rate $\lambda$ for the pairs with $b \ge a$ and one for $b < a$ (spec Section 11). The far pairs of a side share its moments and local expansions. The Gaussian gets the rate $0$ on both sides.
- Rates of their own: two rates of one pair, $\lambda_a$ for its target box and $\lambda_b$ for its source box, from the least-squares plane through $\log \lvert \tilde K \rvert$ at its nodes. Its operator is $\tilde K(s, t)\, e^{\lambda_b (t - t_b) - \lambda_a (s - s_a)}$ at the nodes, with $s_a$ and $t_b$ the centres of its boxes.
- Shared operators: on a layout with a Toeplitz form, the operator of a far pair depends only on the offset $b - a$ of its boxes, so the pairs of a level and rate at one offset share it. Everywhere else each far pair stores its own operator, a per-pair operator.
- $70\, N p$ bytes: the yardstick of criterion 5 for per-pair operators, with $N$ points and $p$ nodes per box. `cost(points)[2]` in `tests/test_fmm.py` is the bytes of the operators over it.
- The smallest normal float: `TINY` $= 2.2 \times 10^{-308}$. Below it float64 values are subnormal and hold fewer than 53 bits.
- The factors of the terms: the FMM sums $\ell_i\, k(s_i, t_j)\, \rho_j f_j$, with $\ell_i = 1/R(y_i)$ and $\rho_j = \omega_j$ off a Toeplitz form, and the form's own $\ell_i$ and $\rho_j$ on one (spec Sections 10 and 11). `FMM.left` and `FMM.right` hold them.
- The support: `"all"`, `"r > y"` or `"r < y"`, the part of the plane where the kernel's terms live (spec Section 6.1). Outside it the terms are zero, whatever the kernel's function gives there.
- The error measure of criterion 4: an FMM output is within $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert + 10\, u \sum_j \kappa_{ij} \lvert K_{ij} f_j \rvert$ of the exact sum of the terms it keeps; `Reference.check` in `tests/test_fmm.py` tests it.

## Global Constraints

- Criterion 4 (Section 3): "4. **Per-output FMM accuracy.** Every FMM output is within $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert + 10\, u \sum_j \kappa_{ij} \lvert K_{ij} f_j \rvert$ of the exact sum of the float64 terms that the backend keeps, including the tails of exponentially decaying kernels. This holds on non-uniform source and target points too (Section 19)." and "Where the bound underflows, the error is below the smallest normal float." Task 1 drops the pairs whose terms lie below the smallest normal float, which adds at most that float times $\sum_j \lvert f_j \rvert$ to an output (Spec changes for review, item 3). Task 2 holds the pairs with rates of their own to the same bound.
- Criterion 5 (Section 3): "Per-pair operators take at most twice $70\, N p$ bytes. Kernels that decay faster than any exponential, such as the Gaussian, meet this criterion only where they share operators (Section 11)." Task 2 makes the Gaussian on a Sinh grid meet the factor 2, and holds it to $3.5$ at its worst width (item 2).
- Planner (Section 10): "The backend sums $\omega_j \tilde K(s_i, t_j) f_j / R(y_i)$ over the remaining pairs, with the support applied." Task 3 applies the support on every backend (item 5).
- Rates (Section 11): "The Gaussian gets the rate $0$. A support that all the terms share takes the rate of its own side on both sides, since the kernel is zero on the other: such kernels have one far field." Task 2 keeps the side's rates and adds rates of their own where those leave a pair unresolved (item 1).
- Admissibility (Section 11): "the shift stays within float64: $\lvert \lambda \rvert w / 2 \le 20$, and the pair is not a box with itself where the two sides have different rates;" and "the shifted kernel at the $p \times p$ nodes is finite and resolved relative to each target: its last two Chebyshev coefficients in each variable are at most the floor times its smallest row, where a row of one sign counts its least entry." Task 2 holds the rates of their own to both, with the same floor.
- Dropping (Section 11): "All other pairs are split down to the leaves and become near field. A pair whose kernel is zero at the nodes and on a $3 \times 3$ grid over the pair, edges included, drops out. That is how kernel values that underflow drop out, as in 2020, before the limit on the shift splits them." Task 1 drops a pair where its kernel times the largest factors of the terms lies below the smallest normal float at those points (item 3).
- Cost (Section 11): "A kernel that decays faster than any exponential takes more. The Gaussian gets the rate $0$, so far out its values spread over many orders across a box, and its pairs split down to boxes of about $\sigma^2$ over their distance. With $\sigma = 0.05$ on a Sinh grid its operators take $2.3$ times $70\, N p$ bytes at $N = 2 \times 10^4$ and $23$ times at $10^5$ (criterion 5). Rates that grow with the distance would fix this; they are part of M4." Task 2 fixes it with rates of their own, which for the Gaussian grow with the distance (item 1), and Task 5 replaces the paragraph.
- Code (Section 11): "at $N = 10^6$ with $p = 20$ it takes $50$ to $220$ ns per point. The setup takes under $1$ s at $10^6$ with shared operators and up to $15$ s with an operator per pair." Task 5 adds the times of the Gaussian (item 9).
- Errors (Section 13): "a kernel that is not finite where the rule evaluates it, with the message naming the $(y, r)$ and the cause". The FMM evaluates the kernel of a far pair at its nodes only; Task 5 says so (item 6).
- Tests (Section 14): "- parity: the full line and the fold against references on each kind of grid, with even and odd data; the flags at $r < 0$, data forms on the full line, the node limit and the errors;" and "- backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against dense, per output; the FMM also on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources, and its growth from $N = 10^4$ to $10^6$ (criterion 5, slow);". Task 4 adds the FMM on the full line (item 8), and Tasks 2 and 3 add the Gaussian at its worst width and the support on every backend.
- M4 (Section 17): the M4 row's "FMM rates that grow with the distance for kernels that decay faster than any exponential", and the list of M4's plans, which ends with "M4e, `Fitted`; M4f, parity." Task 5 adds M4g and rewords the row.
- Item 7 (Section 18): "- **Item 7** passes with criterion 4 as M3 amended it (Section 3). Every output is within $0.56$ of its bound at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included" and "Smaller boxes are not needed as a fallback, since admissibility splits a pair until each target is resolved or below the float64 noise (Section 11)." Task 5 reruns check T with rates of their own (item 4).
- Scope: of the M4 row, M4g builds the FMM's rates and settles the minor items that M3 and M4f left for it. `summary`, `estimate_error`, the remaining errors and warnings, the rows in $1/n$, the examples, the slow matrix job and the shipped tables follow later in M4. M3's automatic choice of the backend keeps its behavioral test (item 7).
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check` and `ty check src tests`. pytest runs with `-m 'not slow' --strict-markers`, and the slow workflow with `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only. Every count and size has an upper limit with a clear `ValueError`; M4g adds no count that a user sets.
- Git: the branch `m4g-own-rates` from an up-to-date master, with one commit per task and no attribution lines in commit messages. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **Subnormal kernel values.** A Gaussian of width $0.004$ on the random points of `tests/test_fmm.py` passes through subnormal values on its way to zero, near distances of $0.15$. They hold too few digits to interpolate, so no rate resolves them, and M3 split their pairs down to the leaves, where the near field summed terms below $10^{-308}$. A reasonable person expects such pairs to cost nothing. Pinned in Task 1, Step 3, by `test_pairs_whose_terms_lie_below_the_smallest_normal_float_drop_out`: every near pair it keeps can hold a term above the smallest normal float, and every output meets criterion 4 with the term for the terms that drop.
2. **A kernel that changes sign within a box.** Rates of their own only tilt the kernel, so a Gaussian times a cosine stays unresolved at any rates, and its pairs must split down to the leaves instead of being taken as far on a poor fit. Pinned in Task 2, Step 1, by `test_a_kernel_that_changes_sign_splits_where_no_rates_flatten_it`, which meets criterion 4, and by Task 2, Step 9, where it fails when the resolution test of the rates of their own is skipped.
3. **Large problems, where the batches split.** The apply of the pairs with rates of their own goes in batches of at most `POINTS` points times columns, and a large $N$ or many data columns split a box's pairs over several rows and tables, which a test at $N = 3000$ with the default budget never does. A reasonable person expects the same sums at any $N$. Pinned in Task 2, Step 1, by `test_pairs_with_rates_of_their_own_sum_alike_in_any_batches`, which meets criterion 4 on a layout and on random points at a small and a large budget.
4. **A kernel that is finite past its support.** $\sqrt{t - s + 0.001}$ declared on $r > y$ has values a little past $r = y$. Through `Conv` the kernel arrives zeroed outside its support, but `Points(support=...)` is the backends' own contract, and a reasonable person expects zero terms outside the support from the dense backend and from every near field of the FMM. Pinned in Task 3, Step 1, by `test_terms_outside_the_support_are_zero_whatever_the_kernel_gives_there` in `tests/test_dense.py`, on both one-sided supports, and in `tests/test_fmm.py`, on random points, on a layout and on a Toeplitz form, there with the diagonal left out.
5. **The FMM on the full line of parity.** On the full line the outputs start at the node `first` of the mirrored grid (M4f), and `"auto"` takes the FMM there from $n > 1000$, but no test of the default run takes the FMM through `Conv` under parity. Pinned in Task 4, Step 1, by `test_the_fmm_sums_the_full_line_like_the_dense_backend`, which a slip in the targets' slice fails by $0.29$ to $0.56$ (Task 4, Step 3).

## Spec changes for review

Task 5 puts these changes into the spec, as blocks you can read there; item 7 keeps the code as it is. Each follows from a measurement in this plan's scratch run. The first eight need your decision.

1. **Rates of their own in place of rates that grow with the distance** (Sections 3 and 11). The spec leaves the Gaussian at the rate $0$ and says that rates growing with the distance would fix its cost. This plan fits two rates to each pair that its side's rate leaves unresolved: the least-squares plane through $\log \lvert \tilde K \rvert$ at its nodes gives a rate for its target box and one for its source box. For the Gaussian both come to about the distance between the boxes over $\sigma^2$, so they grow with the distance as the spec foresaw, and no kernel has to declare them. A pair takes them only above the leaves, only where operators are not shared, and only if they resolve it. With $\sigma = 0.05$ on a Sinh grid the operators then take $0.8$ times $70\, N p$ bytes at $N = 2 \times 10^4$ instead of $2.3$, and $0.64$ times at $10^5$ instead of $23$. At $10^5$ the FMM keeps $101$ MB instead of $4.5$ GB, its setup takes $0.9$ s instead of $35$ s and its apply $73$ ms instead of $371$ ms; at $10^6$ it keeps $127$ MB. The moments of a side's rate do not serve these pairs, so the apply builds their expansions from the points of their boxes: $(n_a + n_b + p)\, p$ multiply-adds per data column for $n_a$ targets and $n_b$ sources. Shared operators keep one rate per side, since splits cost them little. **I recommend** accepting this. One alternative also gives the leaves rates of their own: built and measured, it takes $3.9$ times $70\, N p$ bytes at the Gaussian's worst width of this plan (item 2) and up to $5.3$ times at other widths. Another gives each side a rate that grows with the distance of the pair, as the spec put it, which this plan neither builds nor measures.
2. **Criterion 5 for the Gaussian at $3.5$ times** (Section 3). With rates of their own the Gaussian meets the factor $2$ of criterion 5 on the Sinh grid above, but not at every width. Its operators take most where it is about $1.8$ leaves of $p$ points wide: $3.4$ times $70\, N p$ bytes at $N = 10240$ and a width of $36$ steps, the most in scans of the width from $30$ to $120$ steps at $N = 2560$ to $81920$ and from $10$ to $200$ steps at $N = 10^5$. Criterion 5 then reads: per-pair operators take at most twice $70\, N p$ bytes, and those of the Gaussian at most $3.5$ times at any width. `test_per_pair_operators_of_a_gaussian_take_at_most_3_5_times_70_n_p_bytes` holds it at the worst width, and the strict xfail of master on the Sinh grid becomes a test of the default run. **I recommend** accepting this. One alternative keeps the exception of the spec, under which the Gaussian meets the criterion only where it shares operators. Another holds the Gaussian to the factor $2$ too, which neither this plan nor the leaves' rates of item 1 meet.
3. **Terms below the smallest normal float drop out** (Sections 3 and 11). A Gaussian of width $0.004$ on the random points of `tests/test_fmm.py` passes through subnormal values at distances from $0.1506$ to $0.1543$. They hold too few digits to interpolate, so no rate resolves them, and master splits their pairs down to the leaves: $193$ of its $3272$ near pairs hold no term above the smallest normal float. This plan drops a pair where its kernel times the largest factors of the terms lies below that float at the nodes and on the $3 \times 3$ grid over the pair, where master drops it only where its kernel is zero there. Each term it drops is below the float, so an output moves by at most that float times $\sum_j \lvert f_j \rvert$, and criterion 4 takes this as a third term of its bound. **I recommend** accepting this. The alternative keeps the rule of master and sums the subnormal terms in the near field.
4. **More entries of the Gaussian lean on the second term of criterion 4** (Section 18, item 7). Check T, rerun with this plan, keeps the margins of math item 7: every output within $0.56$ of its bound at $\varepsilon = u$ and within $0.002$ at $10^{-8}$. But with rates of their own more entries of the Gaussian, outputs times data columns, need the term in $\kappa$ at $\varepsilon = u$: $4682$ on the Sinh grid and $2711$ on random points, where $2635$ and $406$ did with the rate $0$. Their worst errors in units of $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$ grow from $243.72$ and $114.59$ to $734.98$ and $579.08$, both in the tail, while their fractions of the bound stay at $0.315$ and $0.560$. On random points at $10^{-8}$ the worst error grows from $0.00$ to $0.03$ in those units, from the pairs that drop below the smallest normal float: $0.021$ of the bound without its third term. **I recommend** accepting this and recording it in item 7 of Section 18, as Task 5 does. The alternative leaves Section 18 as it is, since its margins hold.
5. **Every backend zeroes the terms outside the support** (Section 10). Through `Conv` the kernel arrives zeroed outside its support, so no output of a plan changes. But `Points(support=...)` is the backends' own contract, and on master the dense backend ignores it, and so does the FMM's near field on a layout, in the blocks of a layout and the diagonals of a Toeplitz form. Task 3 shows it with a kernel that has no value far outside its support: on master the dense backend and the FMM on a layout and as a Toeplitz form raise `NotFiniteError` for it, while the FMM on random points sums it as the support says. **I recommend** accepting this. The alternative documents that a kernel given to a backend must be zero outside its support.
6. **A kernel that is not finite only between the FMM's nodes** (Section 13). The FMM takes the kernel of a far pair at its $p \times p$ Chebyshev nodes only, so a NaN or an infinity that lies only between them goes unreported, and the far field interpolates over it, where the dense backend raises. Finding it would take every term, which the FMM exists to avoid. **I recommend** naming this limit in Section 13, as Task 5 does. The alternative samples each far pair more densely, which costs setup time and still misses a value between the samples.
7. **The test that `"auto"` takes the FMM stays as it is** (code only). M3's review suggested that `test_auto_takes_the_fmm_above_the_dense_limit` in `tests/test_plan.py` check the type of the backend. It checks the behavior instead: the result of `"auto"` equals that of the FMM to the bit and differs from the dense one, by less than $10^{-13}$ of its largest value. A type check would pin how the plan holds its backend. **I recommend** keeping the test as it is, so this item changes nothing. The alternative adds the type check.
8. **The FMM under parity on the full line only** (Section 14). M4f's review noted that no test takes the FMM through `Conv` under parity. On the full line the FMM meets code of M4f: the outputs start at the node `first` of the mirrored grid, and its targets follow them. Under the fold the kernel has more terms, but reaches the FMM on an ordinary grid like any other kernel. `test_the_fmm_sums_the_full_line_like_the_dense_backend` compares the FMM with the dense backend for the Hilbert kernel, with even and odd data, on the Uniform grid from $r = 0$ and the Sinh grid from half a step in the default run, and on the other two grids of the full line in the slow job. They agree to $1.1 \times 10^{-11}$, and a slip in the targets' slice misses by $0.29$ to $0.56$. **I recommend** accepting this. The alternative also tests the fold with the FMM, on Log and Atomic grids.
9. **Descriptive changes** carry the items above into the spec. Section 3 names the terms that drop in criterion 4 and the Gaussian in criterion 5 (items 2 and 3), and Section 10 the support on every backend (item 5). Section 11 changes the FMM's row in the table of backends, the exponential shift, admissibility with rates of their own, the rule that drops pairs, the Gaussian's cost and the times of its setup and apply. Section 13 names the FMM's nodes (item 6). Section 14 lists the tests of the FMM under parity, of the Gaussian at its worst width and of the support. Section 17 adds M4g to the list of M4's plans and rewords the M4 row, and Section 18 changes the head of the verdicts and item 7 (item 4).

---

### Task 1: Terms below the smallest normal float drop out

**Files:**
- Modify: `src/openconv/backends/fmm.py` (`TINY`, `FMM.__init__`, `FMM.batch`; new `_largest`)
- Test: `tests/test_fmm.py`
- Add to git: `docs/superpowers/plans/2026-10-06-m4g-own-rates.md`

**Interfaces:**
- Consumes, from M3 to M4f:
  - in `openconv.backends`, `Points(targets, sources, weights, kernel, left_out, scale=None, curves=(), layout=None, toeplitz=None, support="all")`, `Layout(t0, h, theta, first=0)` and `Toeplitz(core, left, right, offsets)`;
  - in `openconv.backends.fmm`, `FMM(points, eps)` with `tree`, `far`, `near`, `shared`, `left`, `right`, `rates` and `sides`; `Tree` with `depth`, `w(level)` and `centre(level, boxes)`; `General(points, tree)` and `Shared(toeplitz, tree)`, each with `at(level, pairs, x, y)`; `FMM.batch(level, pairs, lam, usable)`, which returns the codes of a batch of pairs and the operators of the far ones; the codes `SPLIT`, `FAR` and `DROP`;
  - in `tests/test_fmm.py`, `MACHINE`, `TINY`, `EPS`, `gauss(width)`, `random_points(kernel, n=3000, seed=0, left_out=NONE, **fields)`, `data(n, seed=0)`, `assert_close(points, fmm, f, eps=EPS)` and `Reference(points, f)` with `plain`, `conditioned` and `check(got, eps=EPS)`.
- Produces:
  - in `openconv.backends.fmm`, `TINY = float(np.finfo(float).tiny)`; `FMM.size`, the product of the largest finite sizes of `left` and `right`, which `FMM.__init__` now sets before `traverse`; `_largest(x) -> float`;
  - in `tests/test_fmm.py`, `Reference.data`, $\sum_j \lvert f_j \rvert$ for each data column, which the bound of `Reference.check` takes times `TINY`.

**Decisions.**
- `FMM.__init__` decides the Toeplitz form once: `form` is the points' Toeplitz form on a layout and `None` otherwise. It decides whether operators are shared, which kernel serves the setup, which near field the FMM builds and where the factors of the terms come from. M3 spelled the condition out three times, which its review noted.
- The factors `left` and `right` are set before `traverse`, since the drop rule needs their largest sizes: `self.size = _largest(self.left) * _largest(self.right)`. `_largest` skips factors that are not finite, which `_outer` still reports after the traverse, and gives $1$ where none is finite.
- A pair drops where `np.abs(k) * self.size < TINY` at its nodes and on the $3 \times 3$ grid over it, edges included, where master asked for `k == 0`. Each term it drops lies below `TINY` times $\lvert f_j \rvert$, so an output moves by at most `TINY` times $\sum_j \lvert f_j \rvert$ (Spec changes for review, item 3). `Reference.check` adds that term to the bound of criterion 4 and keeps `TINY` as the least bound, for bounds that underflow.
- `test_pairs_whose_terms_lie_below_the_smallest_normal_float_drop_out` takes a Gaussian of width $0.004$ on the random points, whose values are subnormal at distances from $0.1506$ to $0.1543$. It bounds the largest term of each near pair by the gap between its leaves: on master $193$ of the $3272$ near pairs hold no term above `TINY`, after this task none.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-06-m4g-own-rates.md` only; then the last commit `7cd10da fix(parity): a folded value that is not finite at -r names that r` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m4g-own-rates`
Expected: `Switched to a new branch 'm4g-own-rates'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-06-m4g-own-rates.md
git commit -q -m "docs: add the M4g plan (own rates)"
git log --oneline -1
```
Expected: the new commit `docs: add the M4g plan (own rates)`.

- [ ] **Step 3: Write the failing test**

In `tests/test_fmm.py`, replace:
```python
    assert evaluations(8000) < 2.5 * evaluations(4000)


def smooth_toeplitz(n=3000):
```
with:
```python
    assert evaluations(8000) < 2.5 * evaluations(4000)


def test_pairs_whose_terms_lie_below_the_smallest_normal_float_drop_out():
    """Subnormal kernel values hold too few digits to interpolate: their pairs drop out, not split to the leaves."""
    points = random_points(gauss(0.004))
    fmm = FMM(points, EPS)
    tree = fmm.tree
    a, b = fmm.near
    gap = np.maximum(np.abs(tree.centre(tree.depth, a) - tree.centre(tree.depth, b)) - tree.w(tree.depth), 0.0)
    assert np.all(gauss(0.004)(0.0, gap) * np.abs(points.weights).max() >= TINY)
    assert_close(points, fmm, data(3000))


def smooth_toeplitz(n=3000):
```

In `tests/test_fmm.py`, replace:
```python
        self.plain, self.conditioned = np.abs(k) @ np.abs(f), kappa @ np.abs(f)

    def check(self, got, eps=EPS):
        """Within 10 eps sum |K f| + 10 u sum kappa |K f| of the exact sum, or within the smallest normal float."""
        bound = 10 * eps * self.plain + 10 * MACHINE * self.conditioned
        assert np.all(np.abs(got[self.rows] - self.exact) <= np.maximum(bound, TINY))
```
with:
```python
        self.plain, self.conditioned = np.abs(k) @ np.abs(f), kappa @ np.abs(f)
        self.data = np.abs(f).sum(0)

    def check(self, got, eps=EPS):
        """Within 10 eps sum |K f| + 10 u sum kappa |K f| of the exact sum, plus the smallest normal float times sum |f|
        for the terms below it that drop out, or within that float."""
        bound = 10 * eps * self.plain + 10 * MACHINE * self.conditioned + TINY * self.data
        assert np.all(np.abs(got[self.rows] - self.exact) <= np.maximum(bound, TINY))
```

- [ ] **Step 4: Run it to see it fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k smallest_normal_float`
Expected: `1 failed, 68 deselected in 0.61s`: the test fails at `tests/test_fmm.py:132` with `AssertionError: assert np.False_`, where the bound on the largest term of each of the 3272 near pairs starts at `1.69177230e-315`.

- [ ] **Step 5: Decide the form once, and set the factors before the traverse**

In `src/openconv/backends/fmm.py`, replace:
```python
MACHINE = float(np.finfo(float).eps)
RHO = 3.7  # a curve keeps outside the Bernstein ellipse of this parameter around a far source box
```
with:
```python
MACHINE = float(np.finfo(float).eps)
TINY = float(np.finfo(float).tiny)  # terms below the smallest normal float drop out like zeros
RHO = 3.7  # a curve keeps outside the Bernstein ellipse of this parameter around a far source box
```

In `src/openconv/backends/fmm.py`, replace:
```python
        self.tree = tree(points, self.p)
        z, lay = points.toeplitz, points.layout
        self.shared = z is not None and lay is not None
        self.kernel = Shared(z, self.tree) if z is not None and lay is not None else General(points, self.tree)
        left, right = rates(self.kernel, self.tree)
```
with:
```python
        self.tree = tree(points, self.p)
        lay = points.layout
        form = None if lay is None else points.toeplitz  # a Toeplitz form shares operators on a layout only
        self.shared = form is not None
        self.kernel = General(points, self.tree) if form is None else Shared(form, self.tree)
        left, right = rates(self.kernel, self.tree)
```

In `src/openconv/backends/fmm.py`, replace:
```python
        self.sides = (self.rates.index(left), self.rates.index(right))
        self.far, self.near = self.traverse(points)
        del self.kernel  # it serves the setup only, and a method of the planner would keep the planner alive
        self.left = np.ones(len(points.targets)) if points.scale is None else np.asarray(points.scale, float)
        self.right = np.asarray(points.weights, float)
        self.close: Blocks | Sparse | Diagonals
```
with:
```python
        self.sides = (self.rates.index(left), self.rates.index(right))
        if form is None:
            self.left = np.ones(len(points.targets)) if points.scale is None else np.asarray(points.scale, float)
            self.right = np.asarray(points.weights, float)
        else:
            self.left, self.right = np.asarray(form.left, float), np.asarray(form.right, float)
        self.size = _largest(self.left) * _largest(self.right)  # the largest factors of the terms around the kernel
        self.far, self.near = self.traverse(points)
        del self.kernel  # it serves the setup only, and a method of the planner would keep the planner alive
        self.close: Blocks | Sparse | Diagonals
```

In `src/openconv/backends/fmm.py`, replace:
```python
            self.leaves = Scattered(points, self.tree, self.chebyshev, self.rates)
        elif z is None:
            self.close, bad = blocks(points, self.tree, self.near)
```
with:
```python
            self.leaves = Scattered(points, self.tree, self.chebyshev, self.rates)
        elif form is None:
            self.close, bad = blocks(points, self.tree, self.near)
```

In `src/openconv/backends/fmm.py`, replace:
```python
        else:
            self.left, self.right = np.asarray(z.left, float), np.asarray(z.right, float)
            self.close, bad = diagonals(points, self.tree, self.near)
```
with:
```python
        else:
            self.close, bad = diagonals(points, self.tree, self.near)
```

In `src/openconv/backends/fmm.py`, replace:
```python
        return code, m[far]


def _key(level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
```
with:
```python
        return code, m[far]


def _largest(x: np.ndarray) -> float:
    """The largest finite size of a factor, 1 where there is none."""
    a = np.abs(x)
    a = a[np.isfinite(a)]
    return float(a.max()) if len(a) else 1.0


def _key(level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
```

- [ ] **Step 6: Drop the pairs whose terms lie below the smallest normal float**

In `src/openconv/backends/fmm.py`, replace:
```python
        finite = np.isfinite(k).all(axis=(1, 2))
        zero = finite & (k == 0).all(axis=(1, 2))
        edges = self.tree.w(level) / 2 * np.array([-1.0, 0.0, 1.0])
        with np.errstate(all="ignore"):
            flat = (self.kernel.at(level, (a[zero], b[zero]), edges, edges) == 0).all(axis=(1, 2))
        code[clear[zero][flat]] = DROP
```
with:
```python
        finite = np.isfinite(k).all(axis=(1, 2))
        zero = finite & (np.abs(k) * self.size < TINY).all(axis=(1, 2))
        edges = self.tree.w(level) / 2 * np.array([-1.0, 0.0, 1.0])
        with np.errstate(all="ignore"):
            flat = (np.abs(self.kernel.at(level, (a[zero], b[zero]), edges, edges)) * self.size < TINY).all(axis=(1, 2))
        code[clear[zero][flat]] = DROP
```

- [ ] **Step 7: Run the test to see it pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k smallest_normal_float`
Expected: `1 passed, 68 deselected in 1.61s`.

- [ ] **Step 8: Run the slow tests of the module**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m slow tests/test_fmm.py`
Expected: `10 passed, 58 deselected, 1 xfailed in 271.69s (0:04:31)`; the xfail is the strict one of `test_per_pair_operators_of_a_gaussian_on_a_sinh_grid_meet_criterion_5`, which Task 2 turns into a test of the default run.

- [ ] **Step 9: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1315 passed, 365 deselected in 877.75s (0:14:37)`.

- [ ] **Step 10: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/backends/fmm.py tests/test_fmm.py
git commit -q -m "fix(fmm): pairs whose terms lie below the smallest normal float drop out" \
  -m "Subnormal kernel values hold too few digits to interpolate, so no rate resolves their pairs, and the FMM split them down to the leaves. A pair drops where its kernel times the largest factors of the terms lies below the smallest normal float at its samples, which moves an output by at most that float times sum |f|." \
  -m "The setup decides the Toeplitz form once, and sets the factors of the terms before the traverse."
git log --oneline -1
```
Expected: `46 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 2: Rates of their own for the far pairs of a kernel that decays faster than any exponential

**Files:**
- Modify: `src/openconv/backends/fmm.py` (`OWN`, `FMM.__init__`, `FMM.apply`, `FMM.traverse`, `FMM.admit`, `FMM.batches`, `FMM.batch`, `Slots`, `Scattered`; new `POINTS`, `APART`, `slopes`, `Own`, `_tilt`, `_batches`)
- Test: `tests/test_fmm.py`

**Interfaces:**
- Consumes, from Task 1: `TINY`, `FMM.size`, the drop rule of `FMM.batch` and the `form` of `FMM.__init__`. From M3 to M4f, in `openconv.backends.fmm`: `LIMIT = 20.0`, `CHUNK`, `Chebyshev(p)` with `nodes`, `basis(x)` and `coefficients`; `Tree` with `depth`, `start`, `width`, `target_boxes`, `source_boxes`, `w(level)` and `centre(level, boxes)`; `noise(k, condition)`, `resolved(chebyshev, m, floor)` and `Far(a, b, rate, op, ops)`; `FMM` with `rates`, `sides`, `shared`, `far`, `near`, `leaves` and `far_field(r, lam, g)`; `Slots(layout, tree, chebyshev, rates)` with `targets`, `size` and `leaves`; `Scattered(points, tree, chebyshev, rates)`; `_pad(g, leaves, size)`. In `tests/test_fmm.py`: `leaf_cover(fmm)`, `rule(kernel, grid, theta)`, `SINH`, `smooth_toeplitz()`, `cost(points)` and `SCALING`.
- Produces:
  - in `openconv.backends.fmm`: `OWN = 3`, `POINTS = 2**20`, `APART = 1.0`; `slopes(k, x) -> (lam_a, lam_b)`; `Own(a, b, lam_a, lam_b, ops)`; `FMM.own: list[Own]`, one per level; `FMM.traverse(points) -> (far, own, near)`; `FMM.admit(level, a, b, held) -> (code, Far, Own)`; `FMM.batches` and `FMM.batch`, which return `(code, ops, (lam_a, lam_b, tilted))`; `Slots.own(level, pairs, g)` and `Scattered.own(level, pairs, g)`; `Scattered(points, tree, chebyshev, rates, *, own=False)`; `_tilt(rate, first, h, size)` and `_batches(box, cost)`;
  - in `tests/test_fmm.py`: `gabor(s, t)`, `OWN`, the case `narrow` of `test_far_pairs_keep_clear_of_the_curves` and the case `gaussian-sinh` of `SCALING`.

**Decisions.**
- A pair takes rates of its own only where operators are not shared, since splits cost shared operators little, and only above the leaves, since a near pair of leaves costs less to apply. With the leaves too, the Gaussian's operators took $3.9$ times $70\, N p$ bytes at its worst width and up to $5.3$ times at other widths, against $3.4$ times without (Spec changes for review, items 1 and 2).
- `slopes` fits a plane to $\log \lvert k \rvert$ at the nodes by least squares. A pair tries those rates where its side's rate leaves it unresolved, if one lies more than `APART` half widths from that rate and both stay within `LIMIT`: nearer rates tilt the kernel no more than its side's rate did. A zero at a node gives slopes that are not finite, and the pair splits.
- The pair is far if `resolved` accepts the kernel tilted by its rates, with the floor of its side's rate. So a kernel that changes sign still splits: the test of a Gaussian times a cosine passes on master, and Step 9 shows that it fails where these pairs are taken unresolved.
- The moments of a side's rate do not serve these pairs, so the apply builds their expansions from the points of their boxes, $(n_a + n_b + p)\, p$ multiply-adds per data column. On a layout every box of a level holds the same points about its centre, so `Slots.own` takes one basis per level; off a layout `Scattered` sorts the points by leaf.
- `_batches` keeps the apply within `POINTS`. The budget test takes $2^{10}$, where the pairs of a box fill several rows, and $2^{19}$, where one row holds them.
- The strict xfail of criterion 5 on the Sinh grid becomes a test of the default run, and a new test holds the Gaussian at its worst width (item 2).

- [ ] **Step 1: Write the failing tests**

In `tests/test_fmm.py`, replace:
```python
def leaf_cover(fmm):
    """How many far and near pairs cover each pair of leaves."""
    depth = fmm.tree.depth
    cover = np.zeros((2**depth, 2**depth), int)
    for level, far in enumerate(fmm.far):
        m = 2 ** (depth - level)
        for a, b in zip(far.a, far.b, strict=True):
            cover[a * m : (a + 1) * m, b * m : (b + 1) * m] += 1
```
with:
```python
def leaf_cover(fmm):
    """How many far, own and near pairs cover each pair of leaves."""
    depth = fmm.tree.depth
    cover = np.zeros((2**depth, 2**depth), int)
    for level, pairs in [*enumerate(fmm.far), *enumerate(fmm.own)]:
        m = 2 ** (depth - level)
        for a, b in zip(pairs.a, pairs.b, strict=True):
            cover[a * m : (a + 1) * m, b * m : (b + 1) * m] += 1
```

In `tests/test_fmm.py`, replace:
```python
    assert order(eps) == p


def test_far_and_near_pairs_cover_every_pair_of_leaves_once():
    fmm = FMM(random_points(gauss(0.3)), EPS)
```
with:
```python
    assert order(eps) == p


def test_far_own_and_near_pairs_cover_every_pair_of_leaves_once():
    fmm = FMM(random_points(gauss(0.3)), EPS)
```

In `tests/test_fmm.py`, replace:
```python
    assert sum(len(far.a) for far in fmm.far) > 0


def test_pairs_that_hold_a_left_out_pair_stay_near():
```
with:
```python
    assert sum(len(far.a) for far in fmm.far) > 0
    assert sum(len(own.a) for own in fmm.own) > 0


def test_pairs_that_hold_a_left_out_pair_stay_near():
```

In `tests/test_fmm.py`, replace:
```python
    "points",
    [random_points(gauss(0.3), curves=(lambda s: s + 0.3 + 0j,)), smooth_toeplitz()],
    ids=["points", "toeplitz"],
)
def test_far_pairs_keep_clear_of_the_curves(points):
    """The declared curve t = s + 0.3 decides, even on a smooth kernel: widened by w / 2, far boxes miss it."""
    fmm = FMM(points, EPS)
    tree = fmm.tree
    for level, far in enumerate(fmm.far):
        w = tree.w(level)
        ca, cb = tree.centre(level, far.a), tree.centre(level, far.b)
        assert np.all((ca + w + 0.3 < cb - w / 2) | (ca - w + 0.3 > cb + w / 2))
```
with:
```python
    "points",
    [
        random_points(gauss(0.3), curves=(lambda s: s + 0.3 + 0j,)),
        smooth_toeplitz(),
        random_points(gauss(0.02), curves=(lambda s: s + 0.3 + 0j,)),
    ],
    ids=["points", "toeplitz", "narrow"],
)
def test_far_pairs_keep_clear_of_the_curves(points):
    """The declared curve t = s + 0.3 decides, even on a smooth kernel: widened by w / 2, far boxes miss it. Most far
    pairs of the narrow Gaussian take rates of their own."""
    fmm = FMM(points, EPS)
    tree = fmm.tree
    for level, pairs in [*enumerate(fmm.far), *enumerate(fmm.own)]:
        w = tree.w(level)
        ca, cb = tree.centre(level, pairs.a), tree.centre(level, pairs.b)
        assert np.all((ca + w + 0.3 < cb - w / 2) | (ca - w + 0.3 > cb + w / 2))
```

In `tests/test_fmm.py`, replace:
```python
    assert len(FMM(rule(kernel, grid, 0.25), EPS).rates) == 1


LARGE = 100_000
```
with:
```python
    assert len(FMM(rule(kernel, grid, 0.25), EPS).rates) == 1


def gabor(s, t):
    """A Gaussian times a cosine: its sign changes leave it unresolved whatever rates tilt it."""
    return np.exp(-((t - s) ** 2) / (2 * 0.01**2)) * np.cos((t - s) / 0.004)


def test_a_kernel_that_changes_sign_splits_where_no_rates_flatten_it():
    """Rates of their own only tilt the kernel, so pairs it leaves unresolved split down to the leaves."""
    points = random_points(gabor)
    assert_close(points, FMM(points, EPS), data(3000))


OWN = {
    "layout": lambda: rule(builtin.gaussian(0.05), SINH, 0.25),
    "points": lambda: random_points(gauss(0.02)),
}


@pytest.mark.parametrize("budget", [2**10, 2**19])
@pytest.mark.parametrize("kind", OWN)
def test_pairs_with_rates_of_their_own_sum_alike_in_any_batches(kind, budget, monkeypatch):
    """The pairs of a level that take their own rates go at most POINTS points times columns at a time."""
    monkeypatch.setattr("openconv.backends.fmm.POINTS", budget)
    points = OWN[kind]()
    fmm = FMM(points, EPS)
    assert sum(len(pairs.a) for pairs in fmm.own) > 0
    assert_close(points, fmm, data(len(points.sources)))


LARGE = 100_000
```

In `tests/test_fmm.py`, replace:
```python
        times.append(time.perf_counter() - start)
    ops = sum(far.ops.nbytes for far in fmm.far)
    return min(times), nbytes(fmm, set()), ops / (70 * len(points.sources) * fmm.p)
```
with:
```python
        times.append(time.perf_counter() - start)
    ops = sum(pairs.ops.nbytes for pairs in (*fmm.far, *fmm.own))
    return min(times), nbytes(fmm, set()), ops / (70 * len(points.sources) * fmm.p)
```

In `tests/test_fmm.py`, replace:
```python
    "gaussian": lambda n: rule(builtin.gaussian(0.05), grids.Uniform(h=1 / n, n=n), 0.25),
    "random-exponential": lambda n: random_points(exponential, n=n, curves=(lambda s: s + 0j,)),
```
with:
```python
    "gaussian": lambda n: rule(builtin.gaussian(0.05), grids.Uniform(h=1 / n, n=n), 0.25),
    "gaussian-sinh": lambda n: rule(builtin.gaussian(0.05), grids.Sinh(r0=0.01, h=8 / n, n=n), 0.25),
    "random-exponential": lambda n: random_points(exponential, n=n, curves=(lambda s: s + 0j,)),
```

In `tests/test_fmm.py`, replace:
```python
    assert np.isfinite(fmm.apply(data(N))).all()


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="spec change for review: a Gaussian has no rate, so far off a layout it splits")
def test_per_pair_operators_of_a_gaussian_on_a_sinh_grid_meet_criterion_5():
    """They take 2.3 times 70 N p bytes at n = 2 10^4, and 23 times at 10^5."""
    n = 20_000
    assert cost(rule(builtin.gaussian(0.05), grids.Sinh(r0=0.01, h=8 / n, n=n), 0.25))[2] <= 2
```
with:
```python
    assert np.isfinite(fmm.apply(data(N))).all()


def test_per_pair_operators_of_a_gaussian_on_a_sinh_grid_meet_criterion_5():
    """With rates of their own they take 0.8 times 70 N p bytes at n = 2 10^4, where the rate 0 alone took 2.3."""
    n = 20_000
    assert cost(rule(builtin.gaussian(0.05), grids.Sinh(r0=0.01, h=8 / n, n=n), 0.25))[2] <= 2


def test_per_pair_operators_of_a_gaussian_take_at_most_3_5_times_70_n_p_bytes():
    """At its worst width, 1.8 leaves of p points, they take 3.4 times. With rates of their own at the leaves too they
    took 3.9 times there, and up to 5.3 times at other widths."""
    n, h = 10_240, 1 / 10_240
    i = np.arange(n)
    points = Points(i * h, i * h, np.full(n, h), gauss(36 * h), NONE, layout=Layout(0.0, h, 0.0))
    assert cost(points)[2] <= 3.5
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k "cover or curves or changes_sign or rates_of_their_own or criterion_5 or 3_5_times"`
Expected: `10 failed, 1 passed, 66 deselected in 8.46s`: the tests of the cover, of the curves and of criterion 5 fail with `AttributeError: 'FMM' object has no attribute 'own'`, and those of the batches with `AttributeError: module 'openconv.backends.fmm' has no attribute 'POINTS'`. `test_a_kernel_that_changes_sign_splits_where_no_rates_flatten_it` passes, since master splits such pairs; Step 9 shows that it catches pairs taken unresolved.

- [ ] **Step 3: Fit rates of their own in the setup**

In `src/openconv/backends/fmm.py`, replace:
```python
CHUNK = 4096  # pairs of boxes per batch, to bound the memory of the samples
SPLIT, FAR, DROP = 0, 1, 2

type Pairs = tuple[np.ndarray, np.ndarray]  # target and source boxes, or rows and columns
```
with:
```python
CHUNK = 4096  # pairs of boxes per batch, to bound the memory of the samples
SPLIT, FAR, DROP, OWN = 0, 1, 2, 3
POINTS = 2**20  # points times columns times pairs per batch of pairs that take their own rates
APART = 1.0  # a pair takes rates of its own only if one lies further than this from its side's rate, in w / 2

type Pairs = tuple[np.ndarray, np.ndarray]  # target and source boxes, or rows and columns
```

In `src/openconv/backends/fmm.py`, replace:
```python
    return np.where(one, (condition * spread + 1) * MACHINE, 0.0)


def resolved(chebyshev: Chebyshev, m: np.ndarray, floor: np.ndarray) -> np.ndarray:
```
with:
```python
    return np.where(one, (condition * spread + 1) * MACHINE, 0.0)


def slopes(k: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rates of the target box and of the source box that flatten log |k| at the nodes x best, by least squares."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log = np.log(np.abs(k))
        return log.mean(2) @ x / (x @ x), -(log.mean(1) @ x) / (x @ x)


def resolved(chebyshev: Chebyshev, m: np.ndarray, floor: np.ndarray) -> np.ndarray:
```

In `src/openconv/backends/fmm.py`, replace:
```python
    ops: np.ndarray  # (k, p, p): the shifted kernel at the nodes of the target box (rows) and the source box


class FMM:
```
with:
```python
    ops: np.ndarray  # (k, p, p): the shifted kernel at the nodes of the target box (rows) and the source box


@dataclass(frozen=True)
class Own:
    """The far pairs of one level that take their own rates, sorted by target box a, then b."""

    a: np.ndarray
    b: np.ndarray
    lam_a: np.ndarray  # the rate of each pair's target box
    lam_b: np.ndarray  # and of its source box
    ops: np.ndarray  # (k, p, p): the kernel times exp(lam_b y - lam_a x) at the nodes x of box a and y of box b


class FMM:
```

In `src/openconv/backends/fmm.py`, replace:
```python
        self.size = _largest(self.left) * _largest(self.right)  # the largest factors of the terms around the kernel
        self.far, self.near = self.traverse(points)
        del self.kernel  # it serves the setup only, and a method of the planner would keep the planner alive
```
with:
```python
        self.size = _largest(self.left) * _largest(self.right)  # the largest factors of the terms around the kernel
        self.far, self.own, self.near = self.traverse(points)
        del self.kernel  # it serves the setup only, and a method of the planner would keep the planner alive
```

In `src/openconv/backends/fmm.py`, replace:
```python
        return self.leaves.values(r, loc)

    def traverse(self, points: Points) -> tuple[list[Far], Pairs]:
        """The far pairs of each level, and the near pairs of leaves; pairs that hold a left-out pair split.

        Pairs outside the support drop: those where sign t <= sign s at all their points, sign 1 for r > y and -1 for r < y.
```
with:
```python
        return self.leaves.values(r, loc)

    def traverse(self, points: Points) -> tuple[list[Far], list[Own], Pairs]:
        """The far pairs of each level, those with own rates, and the near pairs; pairs holding a left-out pair split.

        Pairs outside the support drop: those where sign t <= sign s at all their points, sign 1 for r > y and -1 for r < y.
```

In `src/openconv/backends/fmm.py`, replace:
```python
        a, b = np.zeros(1, int), np.zeros(1, int)
        far = []
        for level in range(tree.depth + 1):
```
with:
```python
        a, b = np.zeros(1, int), np.zeros(1, int)
        far, own = [], []
        for level in range(tree.depth + 1):
```

In `src/openconv/backends/fmm.py`, replace:
```python
            held = _key(level, tree.target_boxes[rows] >> shift, tree.source_boxes[cols] >> shift)
            code, level_far = self.admit(level, a, b, np.isin(_key(level, a, b), held))
            far.append(level_far)
            a, b = a[code == SPLIT], b[code == SPLIT]
```
with:
```python
            held = _key(level, tree.target_boxes[rows] >> shift, tree.source_boxes[cols] >> shift)
            code, level_far, level_own = self.admit(level, a, b, np.isin(_key(level, a, b), held))
            far.append(level_far)
            own.append(level_own)
            a, b = a[code == SPLIT], b[code == SPLIT]
```

In `src/openconv/backends/fmm.py`, replace:
```python
                b = (2 * b[:, None] + np.array([0, 1, 0, 1])).ravel()
        return far, (a, b)

    def admit(self, level: int, a: np.ndarray, b: np.ndarray, held: np.ndarray) -> tuple[np.ndarray, Far]:
        """SPLIT, FAR or DROP for each pair, and the far ones with their operators."""
        rate = np.where(b >= a, self.sides[1], self.sides[0])
```
with:
```python
                b = (2 * b[:, None] + np.array([0, 1, 0, 1])).ravel()
        return far, own, (a, b)

    def admit(self, level: int, a: np.ndarray, b: np.ndarray, held: np.ndarray) -> tuple[np.ndarray, Far, Own]:
        """SPLIT, FAR, OWN or DROP for each pair, and the operators of the pairs that are far or take own rates."""
        rate = np.where(b >= a, self.sides[1], self.sides[0])
```

In `src/openconv/backends/fmm.py`, replace:
```python
            j = todo[first]
            found, ops = self.batches(level, (a[j], b[j]), lam[j], usable[j])
            code[todo], op[todo] = found[inverse], (np.cumsum(found == FAR) - 1)[inverse]
        else:
            code[todo], ops = self.batches(level, (a[todo], b[todo]), lam[todo], usable[todo])
            op[code == FAR] = np.arange(len(ops))
        f = np.flatnonzero(code == FAR)
        f = f[np.lexsort((b[f], a[f], rate[f]))]
        if not self.shared:  # the operators in the order of the pairs
            ops, op[f] = ops[op[f]], np.arange(len(f))
        return code, Far(a[f], b[f], rate[f], op[f], ops)

    def batches(self, level: int, pairs: Pairs, lam: np.ndarray, usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Codes of the pairs, and the operators of the far ones in order, CHUNK pairs at a time."""
        code, ops = np.full(len(lam), SPLIT), [np.zeros((0, self.p, self.p))]
        for lo in range(0, len(lam), CHUNK):
            j = slice(lo, lo + CHUNK)
            code[j], m = self.batch(level, (pairs[0][j], pairs[1][j]), lam[j], usable[j])
            ops.append(m)
        return code, np.concatenate(ops)

    def batch(self, level: int, pairs: Pairs, lam: np.ndarray, usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Codes of a batch of pairs, and the operators of the far ones in order."""
        a, b = pairs
```
with:
```python
            j = todo[first]
            found, ops, (lam_a, lam_b, own) = self.batches(level, (a[j], b[j]), lam[j], usable[j])
            code[todo], op[todo] = found[inverse], (np.cumsum(found == FAR) - 1)[inverse]
        else:
            code[todo], ops, (lam_a, lam_b, own) = self.batches(level, (a[todo], b[todo]), lam[todo], usable[todo])
            op[code == FAR] = np.arange(len(ops))
            op[code == OWN] = np.arange(len(own))
        f = np.flatnonzero(code == FAR)
        f = f[np.lexsort((b[f], a[f], rate[f]))]
        g = np.flatnonzero(code == OWN)
        g = g[np.lexsort((b[g], a[g]))]
        if not self.shared:  # the operators in the order of the pairs
            ops, op[f] = ops[op[f]], np.arange(len(f))
        return code, Far(a[f], b[f], rate[f], op[f], ops), Own(a[g], b[g], lam_a[op[g]], lam_b[op[g]], own[op[g]])

    def batches(
        self,
        level: int,
        pairs: Pairs,
        lam: np.ndarray,
        usable: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Codes of the pairs, the operators of the far ones in order, and the rates and operators of those that take
        their own, CHUNK pairs at a time."""
        none = np.zeros((0, self.p, self.p))
        code, ops, own = np.full(len(lam), SPLIT), [none], [(np.zeros(0), np.zeros(0), none)]
        for lo in range(0, len(lam), CHUNK):
            j = slice(lo, lo + CHUNK)
            code[j], m, o = self.batch(level, (pairs[0][j], pairs[1][j]), lam[j], usable[j])
            ops.append(m)
            own.append(o)
        lam_a, lam_b, m = (np.concatenate(x) for x in zip(*own, strict=True))
        return code, np.concatenate(ops), (lam_a, lam_b, m)

    def batch(
        self,
        level: int,
        pairs: Pairs,
        lam: np.ndarray,
        usable: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Codes of a batch of pairs, the operators of the far ones in order, and the rates and operators of those that
        take their own: pairs their side's rate leaves unresolved try the rates that flatten their samples."""
        a, b = pairs
```

In `src/openconv/backends/fmm.py`, replace:
```python
        a, b, lam, usable = a[clear], b[clear], lam[clear], usable[clear]
        x = self.tree.w(level) / 2 * self.chebyshev.nodes
        with np.errstate(all="ignore"):
```
with:
```python
        a, b, lam, usable = a[clear], b[clear], lam[clear], usable[clear]
        half = self.tree.w(level) / 2
        x = half * self.chebyshev.nodes
        with np.errstate(all="ignore"):
```

In `src/openconv/backends/fmm.py`, replace:
```python
        zero = finite & (np.abs(k) * self.size < TINY).all(axis=(1, 2))
        edges = self.tree.w(level) / 2 * np.array([-1.0, 0.0, 1.0])
        with np.errstate(all="ignore"):
```
with:
```python
        zero = finite & (np.abs(k) * self.size < TINY).all(axis=(1, 2))
        edges = half * np.array([-1.0, 0.0, 1.0])
        with np.errstate(all="ignore"):
```

In `src/openconv/backends/fmm.py`, replace:
```python
        good = finite & ~zero & usable
        k = k[good]
        m = k * np.exp(lam[good, None, None] * (x[None, :] - x[:, None]))
        floor = np.maximum(max(self.eps, 4 * MACHINE), noise(k, self.kernel.condition(level, a[good], b[good])))
```
with:
```python
        good = finite & ~zero & usable
        k, lam = k[good], lam[good]
        m = k * np.exp(lam[:, None, None] * (x[None, :] - x[:, None]))
        floor = np.maximum(max(self.eps, 4 * MACHINE), noise(k, self.kernel.condition(level, a[good], b[good])))
```

In `src/openconv/backends/fmm.py`, replace:
```python
        code[clear[good][far]] = FAR
        return code, m[far]


def _largest(x: np.ndarray) -> float:
```
with:
```python
        code[clear[good][far]] = FAR
        # shared operators make splits cheap, and a near pair of leaves costs less to apply than rates of its own
        rest = np.flatnonzero(~far & (not self.shared) & (level < self.tree.depth))
        lam_a, lam_b = slopes(k[rest], x)
        apart = np.maximum(np.abs(lam_a - lam[rest]), np.abs(lam_b - lam[rest])) * half > APART
        fits = apart & (np.abs(lam_a) * half <= LIMIT) & (np.abs(lam_b) * half <= LIMIT)
        rest, lam_a, lam_b = rest[fits], lam_a[fits], lam_b[fits]
        tilted = k[rest] * np.exp(lam_b[:, None, None] * x - lam_a[:, None, None] * x[:, None])
        own = resolved(self.chebyshev, tilted, floor[rest])
        code[clear[good][rest[own]]] = OWN
        return code, m[far], (lam_a[own], lam_b[own], tilted[own])


def _largest(x: np.ndarray) -> float:
```

- [ ] **Step 4: Apply the pairs with rates of their own from the points of their boxes**

In `src/openconv/backends/fmm.py`, replace:
```python
            self.close, bad = scattered(points, self.tree, self.near)
            self.leaves = Scattered(points, self.tree, self.chebyshev, self.rates)
        elif form is None:
```
with:
```python
            self.close, bad = scattered(points, self.tree, self.near)
            self.leaves = Scattered(points, self.tree, self.chebyshev, self.rates, own=any(len(o.a) for o in self.own))
        elif form is None:
```

In `src/openconv/backends/fmm.py`, replace:
```python
                out += self.far_field(r, lam, g)
        out *= self.left[:, None]
```
with:
```python
                out += self.far_field(r, lam, g)
        for level, own in enumerate(self.own):
            if len(own.a):
                out += self.leaves.own(level, own, g)
        out *= self.left[:, None]
```

In `src/openconv/backends/fmm.py`, replace:
```python
        self.targets = slice(layout.first, layout.first + len(tree.target_boxes))
        self.size, self.leaves = size, 2**tree.depth

    def moments(self, r: int, g: np.ndarray) -> np.ndarray:
```
with:
```python
        self.targets = slice(layout.first, layout.first + len(tree.target_boxes))
        self.size, self.leaves, self.depth = size, 2**tree.depth, tree.depth
        self.h, self.theta, self.chebyshev = layout.h, layout.theta, chebyshev

    def own(self, level: int, pairs: Own, g: np.ndarray) -> np.ndarray:
        """The far field of the pairs of one level that take their own rates, from the points of their boxes."""
        size = self.size << (self.depth - level)  # the points of a box, the same pattern in every box
        t0 = (1 - self.theta) / 2 - size / 2
        s0 = t0 + self.theta
        k = np.arange(size)
        up, down = (self.chebyshev.basis((k + x) * 2 / size) for x in (t0, s0))
        boxes = _pad(g, self.leaves, self.size).reshape(2**level, size, -1)
        out = np.zeros_like(boxes)
        m, p = g.shape[1], self.chebyshev.p
        for table in _batches(pairs.a, np.full(len(pairs.a), (size + p) * m + p * p)):
            ok = table >= 0
            j = np.where(ok, table, table[:, :1])
            x = _tilt(-pairs.lam_b[j], t0, self.h, size)[:, :, None] * boxes[pairs.b[j]].transpose(0, 1, 3, 2)
            mu = (x.reshape(-1, size) @ up).reshape(*j.shape, m, -1)
            loc = np.where(ok[..., None, None], np.matmul(pairs.ops[j], mu.transpose(0, 1, 3, 2)), 0.0)
            v = (loc.transpose(0, 1, 3, 2).reshape(-1, loc.shape[2]) @ down.T).reshape(*j.shape, m, size)
            out[pairs.a[j[:, 0]]] += (_tilt(pairs.lam_a[j], s0, self.h, size)[:, :, None] * v).sum(1).transpose(0, 2, 1)
        return out.reshape(self.leaves * self.size, -1)[self.targets]

    def moments(self, r: int, g: np.ndarray) -> np.ndarray:
```

In `src/openconv/backends/fmm.py`, replace:
```python
    """The leaves off a layout: one sparse map each way between points and the nodes of their leaves, shifts apart."""

    def __init__(self, points: Points, tree: Tree, chebyshev: Chebyshev, rates: tuple[float, ...]) -> None:
        p, depth = chebyshev.p, tree.depth
        half = tree.w(depth) / 2
        dt = np.asarray(points.sources, float) - tree.centre(depth, tree.source_boxes)
        ds = np.asarray(points.targets, float) - tree.centre(depth, tree.target_boxes)
        self.up = _map(chebyshev.basis(dt / half), tree.source_boxes, p, depth).T
```
with:
```python
    """The leaves off a layout: one sparse map each way between points and the nodes of their leaves, shifts apart."""

    def __init__(
        self,
        points: Points,
        tree: Tree,
        chebyshev: Chebyshev,
        rates: tuple[float, ...],
        *,
        own: bool = False,
    ) -> None:
        p, depth = chebyshev.p, tree.depth
        half = tree.w(depth) / 2
        s, t = np.asarray(points.targets, float), np.asarray(points.sources, float)
        dt = t - tree.centre(depth, tree.source_boxes)
        ds = s - tree.centre(depth, tree.target_boxes)
        self.up = _map(chebyshev.basis(dt / half), tree.source_boxes, p, depth).T
```

In `src/openconv/backends/fmm.py`, replace:
```python
        self.p, self.leaves = p, 2**depth

    def moments(self, r: int, g: np.ndarray) -> np.ndarray:
```
with:
```python
        self.p, self.leaves = p, 2**depth
        if own:  # the pairs that take their own rates need the points, sorted by leaf
            self.chebyshev, self.depth, self.start, self.width = chebyshev, depth, tree.start, tree.width
            leaves = np.arange(2**depth + 1)
            self.by_s, self.by_t = (np.argsort(x, kind="stable") for x in (tree.target_boxes, tree.source_boxes))
            self.s, self.t = s[self.by_s], t[self.by_t]
            self.first_s = np.searchsorted(tree.target_boxes[self.by_s], leaves)
            self.first_t = np.searchsorted(tree.source_boxes[self.by_t], leaves)

    def own(self, level: int, pairs: Own, g: np.ndarray) -> np.ndarray:
        """The far field of the pairs of one level that take their own rates, from the points of their boxes: the
        moments by source box, then the values by target box, each box's basis once."""
        shift, m, p = self.depth - level, g.shape[1], self.p
        g = g[self.by_t]
        counts = (np.diff(self.first_t[:: 1 << shift]), np.diff(self.first_s[:: 1 << shift]))
        out = np.zeros((len(self.s), m))
        step = max(1, POINTS // (len(pairs.a) * p))  # columns at a time, for the moments of all pairs
        order = np.argsort(pairs.b, kind="stable")
        for c in range(0, m, step):
            mu = np.empty((len(pairs.a), min(step, m - c), p))
            for table in _batches(pairs.b[order], (counts[0][pairs.b[order]] + p) * mu.shape[1]):
                ok = table >= 0
                j = order[np.where(ok, table, table[:, :1])]
                y, k, present = self._points(self.first_t, self.t, level, pairs.b[j[:, 0]])
                up = self.chebyshev.basis(y)
                data = np.where(present[:, :, None], g[k, c : c + step], 0.0).transpose(0, 2, 1)
                x = np.exp(-pairs.lam_b[j][..., None] * y[:, None] * self._half(level))[:, :, None] * data[:, None]
                mu[j[ok]] = np.matmul(x.reshape(len(j), -1, x.shape[-1]), up).reshape(*j.shape, -1, p)[ok]
            loc = np.matmul(pairs.ops, mu.transpose(0, 2, 1))
            for table in _batches(pairs.a, (counts[1][pairs.a] + p) * mu.shape[1]):
                ok = table >= 0
                j = np.where(ok, table, table[:, :1])
                x, k, present = self._points(self.first_s, self.s, level, pairs.a[j[:, 0]])
                down = self.chebyshev.basis(x)
                part = np.where(ok[..., None, None], loc[j], 0.0)
                v = np.matmul(part.transpose(0, 1, 3, 2).reshape(len(j), -1, p), down.transpose(0, 2, 1))
                w = np.exp(pairs.lam_a[j][..., None] * x[:, None] * self._half(level))
                total = (w[:, :, None] * v.reshape(*j.shape, -1, x.shape[1])).sum(1).transpose(0, 2, 1)
                out[k[present], c : c + step] += total[present]
        result = np.empty_like(out)
        result[self.by_s] = out
        return result

    def _half(self, level: int) -> float:
        return self.width / 2 ** (level + 1)

    def _points(self, first: np.ndarray, x: np.ndarray, level: int, boxes: np.ndarray) -> tuple[np.ndarray, ...]:
        """The points of each box, padded to the most: their offsets from the centre in half widths, their places in
        the sorted points, and which are there."""
        shift = self.depth - level
        lo, hi = first[boxes << shift], first[(boxes + 1) << shift]
        k = lo[:, None] + np.arange((hi - lo).max())
        present = k < hi[:, None]
        k = np.where(present, k, lo[:, None])
        centre = self.start + (boxes + 0.5) * (2 * self._half(level))
        return np.where(present, (x[k] - centre[:, None]) / self._half(level), 0.0), k, present

    def moments(self, r: int, g: np.ndarray) -> np.ndarray:
```

In `src/openconv/backends/fmm.py`, replace:
```python
        return self.shift_down[r] * (self.down @ loc.reshape(self.leaves * self.p, -1))


def _map(basis: np.ndarray, boxes: np.ndarray, p: int, depth: int) -> sparse.csr_array:
```
with:
```python
        return self.shift_down[r] * (self.down @ loc.reshape(self.leaves * self.p, -1))


def _tilt(rate: np.ndarray, first: float, h: float, size: int) -> np.ndarray:
    """exp(rate (first + k) h) for k < size on a new last axis, as products of the exps at every step-th k and at the
    first steps: a few exps for each rate."""
    step = math.isqrt(size - 1) + 1
    coarse = np.exp(rate[..., None] * ((np.arange(-(-size // step)) * step + first) * h))
    fine = np.exp(rate[..., None] * (np.arange(step) * h))
    return (coarse[..., None] * fine[..., None, :]).reshape(*rate.shape, -1)[..., :size]


def _batches(box: np.ndarray, cost: np.ndarray) -> list[np.ndarray]:
    """Tables of the pairs, from the box of each, sorted, and the cost of each: a row holds pairs of one box, -1 past
    the last, at most POINTS in cost; a table holds rows whose pairs and costs lie within a factor 2, at most POINTS
    in cost when padded. A box whose pairs fill more than a row has a table for each of its rows."""
    start = np.flatnonzero(np.diff(box, prepend=-1))
    count = np.diff(start, append=len(box))
    cap = np.maximum(1, POINTS // cost[start])
    parts = -(-count // cap)
    place = np.arange(parts.sum()) - np.repeat(np.cumsum(parts) - parts, parts)
    first = np.repeat(start, parts) + place * np.repeat(cap, parts)
    n = np.minimum(np.repeat(start + count, parts) - first, np.repeat(cap, parts))
    _, bucket = np.unique(np.frexp(n)[1] * 64 + np.frexp(cost[first])[1], return_inverse=True)
    out = []
    for rows in np.split(np.argsort(bucket, kind="stable"), np.cumsum(np.bincount(bucket))[:-1]):
        step = max(1, POINTS // (n[rows].max() * cost[first[rows]].max()))
        for lo in range(0, len(rows), step):
            r = rows[lo : lo + step]
            q = n[r].max()
            out.append(np.where(np.arange(q) < n[r, None], first[r, None] + np.arange(q), -1))
    return out


def _map(basis: np.ndarray, boxes: np.ndarray, p: int, depth: int) -> sparse.csr_array:
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k "cover or curves or changes_sign or rates_of_their_own or criterion_5 or 3_5_times"`
Expected: `11 passed, 66 deselected in 9.55s`.

- [ ] **Step 6: Run the slow tests of the module**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m slow tests/test_fmm.py`
Expected: `11 passed, 66 deselected in 288.35s (0:04:48)`: the growth test takes the new case `gaussian-sinh`, and no test is xfailed.

- [ ] **Step 7: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1323 passed, 365 deselected in 894.02s (0:14:54)`.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/backends/fmm.py tests/test_fmm.py
git commit -q -m "feat(fmm): far pairs of kernels that decay faster than any exponential take rates of their own" \
  -m "A pair above the leaves that its side's rate leaves unresolved fits a rate to each of its boxes, the least-squares plane through log |K| at its nodes, and is far if the kernel tilted by them is resolved. For the Gaussian these rates grow with the distance, so on a Sinh grid its operators take 0.8 times 70 N p bytes at N = 2 10^4 instead of 2.3, and 0.64 times at 10^5 instead of 23." \
  -m "The apply builds the expansions of these pairs from the points of their boxes, at most POINTS points times columns at a time. Shared operators keep one rate per side, since splits cost them little."
git log --oneline -1
```
Expected: `46 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

- [ ] **Step 9: Take the pairs with rates of their own unresolved, to see the sign change catch it**

Run:
```bash
sed -i 's/own = resolved(self.chebyshev, tilted, floor\[rest\])/own = np.ones(len(rest), bool)/' src/openconv/backends/fmm.py
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k changes_sign
git restore src/openconv/backends/fmm.py
git status --short
```
Expected: `1 failed, 76 deselected in 2.25s`: `test_a_kernel_that_changes_sign_splits_where_no_rates_flatten_it` misses criterion 4 with `AssertionError: assert np.False_` at `tests/test_fmm.py:217`, where its first errors, near `1e-99`, lie a hundred times above their bounds; then `git status --short` prints nothing.

---

### Task 3: Every backend zeroes the terms outside the support

**Files:**
- Modify: `src/openconv/backends/dense.py` (`Dense.__init__`), `src/openconv/backends/fmm.py` (`blocks`, `diagonals`)
- Test: `tests/test_dense.py`, `tests/test_fmm.py`

**Interfaces:**
- Consumes: from M2b, `inside(support, y, r)` in `openconv.kernels.terms`, true where $r > y$ for `"r > y"`, where $r < y$ for `"r < y"` and everywhere otherwise. From M3 to M4f: `Points(..., support="all")`, `Toeplitz(core, left, right, offsets)` and `Layout(t0, h, theta, first=0)` in `openconv.backends`; `Dense(points).matrix`; in `openconv.backends.fmm`, `blocks(points, tree, near)` and `diagonals(points, tree, near)`, the near field on a layout and of a Toeplitz form. In `tests/test_dense.py`: `S`, `T`, `W` and `NONE`. In `tests/test_fmm.py`: `kept(points, rows)`, which the reference of criterion 4 takes its terms from, and `random_points`, `assert_close` and `data`.
- Produces: the dense backend and the FMM's near field take every term outside `points.support` as zero; so does `kept`. In `tests/test_fmm.py`, `shifted_root(s, t)` and `one_sided(kind)`.

**Decisions.**
- The mask is `inside` at the points, as the planner takes it for each term; on a Toeplitz form the offset $u = t - s$ stands for both points, `inside(support, 0, u)`. The near field of a Toeplitz form is a block per offset of leaves less a sparse matrix of the terms at left-out pairs, so both get the mask, or the sparse part would take away a term that the block no longer holds.
- The tests take a kernel that is finite a little past its support and has no value further out. The dense test compares the matrix with both supports. The FMM test meets criterion 4 on random points, on a layout and as a Toeplitz form; on the layout the targets sit half a step past the sources, so every pair $(i, i)$ lies a little outside the support, and it is left out, which takes the sparse part of the Toeplitz form along.
- Through `Conv` the kernel arrives zeroed outside its support, so no output of a plan changes (Spec changes for review, item 5).

- [ ] **Step 1: Write the failing tests**

In `tests/test_dense.py`, replace:
```python
    assert (err.value.target, err.value.source) == (1, 2)


def test_scale_multiplies_each_target_row():
```
with:
```python
    assert (err.value.target, err.value.source) == (1, 2)


@pytest.mark.parametrize("support", ["r > y", "r < y"])
def test_terms_outside_the_support_are_zero_whatever_the_kernel_gives_there(support):
    """The kernel is finite a little past its support and has no value further out."""
    sign = 1.0 if support == "r > y" else -1.0

    def shifted_root(s, t):
        with np.errstate(invalid="ignore"):
            return np.sqrt(sign * (t - s) + 0.2)

    dense = Dense(Points(S, T, W, shifted_root, NONE, support=support))
    y, r = S[:, None], T[None, :]
    assert np.array_equal(dense.matrix, np.where(sign * (r - y) > 0, shifted_root(y, r) * W, 0.0))


def test_scale_multiplies_each_target_row():
```

In `tests/test_fmm.py`, replace:
```python
from openconv.kernels import builtin, power
from openconv.trapezoid import Sites
```
with:
```python
from openconv.kernels import builtin, power
from openconv.kernels.terms import inside
from openconv.trapezoid import Sites
```

In `tests/test_fmm.py`, replace:
```python
    keep[np.searchsorted(rows, points.left_out[0][at]), points.left_out[1][at]] = False
    delta = 1e-6  # kappa by central differences in the log of each argument
```
with:
```python
    keep[np.searchsorted(rows, points.left_out[0][at]), points.left_out[1][at]] = False
    keep &= inside(points.support, np.asarray(points.targets, float)[rows][:, None], np.asarray(points.sources, float))
    delta = 1e-6  # kappa by central differences in the log of each argument
```

In `tests/test_fmm.py`, replace:
```python
    assert_close(points, fmm, data(N))


@pytest.mark.parametrize(
```
with:
```python
    assert_close(points, fmm, data(N))


def shifted_root(s, t):
    """Finite a little past its support r > y, at t - s > -0.001, and without value further out."""
    with np.errstate(invalid="ignore"):
        return np.sqrt(t - s + 0.001)


def one_sided(kind):
    """Points of the shifted root at random, and on a layout, alone or as a Toeplitz form, there with the diagonal left
    out: every pair (i, i) lies a little outside the support."""
    curve = (lambda s: s + 0j,)
    if kind == "random":
        return random_points(shifted_root, curves=curve, support="r > y")
    n, h = 3000, 1 / 3000
    i, weights = np.arange(n), np.full(n, h)
    form = Toeplitz(lambda u: shifted_root(0.0, u), np.ones(n), weights, (0j,)) if kind == "toeplitz" else None
    return Points((i + 0.5) * h, i * h, weights, shifted_root, (i, i), None, curve, Layout(0.0, h, 0.5), form, "r > y")


@pytest.mark.parametrize("kind", ["random", "layout", "toeplitz"])
def test_terms_outside_the_support_are_zero_whatever_the_kernel_gives_there(kind):
    points = one_sided(kind)
    assert_close(points, FMM(points, EPS), data(3000))


@pytest.mark.parametrize(
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py tests/test_fmm.py -k outside_the_support_are_zero`
Expected: `4 failed, 1 passed, 90 deselected in 1.07s`: both cases of `tests/test_dense.py` and the cases `layout` and `toeplitz` of `tests/test_fmm.py` fail with `openconv.backends.dense.NotFiniteError: the kernel is not finite at target 2 and source 1` (and at other indices), since master takes the kernel outside the support, where this one has no value; the case `random` passes, since the near field off a layout already zeroes those terms.

- [ ] **Step 3: Zero the terms outside the support in the dense backend**

In `src/openconv/backends/dense.py`, replace:
```python
import numpy as np

if TYPE_CHECKING:
```
with:
```python
import numpy as np

from openconv.kernels.terms import inside

if TYPE_CHECKING:
```

In `src/openconv/backends/dense.py`, replace:
```python
        keep[points.left_out] = False
        with np.errstate(all="ignore"):
```
with:
```python
        keep[points.left_out] = False
        keep &= inside(points.support, s[:, None], t[None, :])
        with np.errstate(all="ignore"):
```

- [ ] **Step 4: Zero them in the near field of the FMM on a layout**

In `src/openconv/backends/fmm.py`, replace:
```python
def blocks(points: Points, tree: Tree, near: Pairs) -> tuple[Blocks, Pair | None]:
    """Kernel values on the near pairs of a layout, zero at padding, at zero weights and at left-out pairs."""
    order = np.lexsort(near[::-1])
```
with:
```python
def blocks(points: Points, tree: Tree, near: Pairs) -> tuple[Blocks, Pair | None]:
    """Kernel values on a layout's near pairs, zero at padding, zero weights, left-out pairs and outside the support."""
    order = np.lexsort(near[::-1])
```

In `src/openconv/backends/fmm.py`, replace:
```python
        i, j = np.clip(i, 0, m - 1), np.minimum(j, n - 1)
        with np.errstate(all="ignore"):
```
with:
```python
        i, j = np.clip(i, 0, m - 1), np.minimum(j, n - 1)
        keep &= inside(points.support, s[i][:, :, None], t[j][:, None, :])
        with np.errstate(all="ignore"):
```

In `src/openconv/backends/fmm.py`, replace:
```python
def diagonals(points: Points, tree: Tree, near: Pairs) -> tuple[Diagonals, Pair | None]:
    """Blocks of the Toeplitz form; a term that is not finite is zero, which needs every pair that has it left out."""
    z, lay = points.toeplitz, points.layout
```
with:
```python
def diagonals(points: Points, tree: Tree, near: Pairs) -> tuple[Diagonals, Pair | None]:
    """Blocks of the Toeplitz form, zero outside the support; a term that is not finite is zero, which needs every pair
    that has it left out."""
    z, lay = points.toeplitz, points.layout
```

In `src/openconv/backends/fmm.py`, replace:
```python
        at = np.sort(a[d == e])
        with np.errstate(all="ignore"):
            v = np.array(
                np.broadcast_to(z.core((e * size + k[None, :] - k[:, None] - lay.theta) * lay.h), (size, size)),
                float,
            )
        for i0, j0 in np.argwhere(~np.isfinite(v)):
```
with:
```python
        at = np.sort(a[d == e])
        u = (e * size + k[None, :] - k[:, None] - lay.theta) * lay.h  # t - s, the same at every target leaf
        with np.errstate(all="ignore"):
            v = np.array(np.broadcast_to(z.core(u), (size, size)), float)
        v[~inside(points.support, np.zeros_like(u), u)] = 0.0
        for i0, j0 in np.argwhere(~np.isfinite(v)):
```

In `src/openconv/backends/fmm.py`, replace:
```python
        targets.append(at)
    keep = w[cols] != 0
    with np.errstate(all="ignore"):
        u = np.asarray(z.core((cols[keep] - rows[keep] - first - lay.theta) * lay.h), float)
    fin = np.isfinite(u)
```
with:
```python
        targets.append(at)
    u = (cols - rows - first - lay.theta) * lay.h
    keep = (w[cols] != 0) & inside(points.support, np.zeros_like(u), u)
    with np.errstate(all="ignore"):
        u = np.asarray(z.core(u[keep]), float)
    fin = np.isfinite(u)
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py tests/test_fmm.py -k outside_the_support_are_zero`
Expected: `5 passed, 90 deselected in 2.26s`.

- [ ] **Step 6: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1328 passed, 365 deselected in 890.41s (0:14:50)`.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/backends/dense.py src/openconv/backends/fmm.py tests/test_dense.py tests/test_fmm.py
git commit -q -m "fix(backends): every backend zeroes the terms outside the support" \
  -m "Points(support=...) makes the terms outside the support zero, but the dense backend and the FMM's near field on a layout summed what the kernel gave there. Through Conv the kernel arrives zeroed outside its support, so no output of a plan changes."
git log --oneline -1
```
Expected: `46 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 4: The FMM under parity

**Files:**
- Test: `tests/test_parity.py`

**Interfaces:**
- Consumes, from M4f: in `tests/test_parity.py`, `CASES`, whose entry `"hilbert"` starts with the kernel and its output shift, `GRIDS`, `STEPS`, `NAMES`, `data(sign, r)`, `relative(got, exact)` and the fixture `full_line`, the Uniform grid from $r = 0$ and the Sinh grid from half a step in the default run, and the other two grids of the full line in the slow job; `oc.Conv(kernel, grid, order=..., output_shift=..., parity=..., eps=..., backend=...)` with `execute(f)`; in `openconv.backends.fmm`, `Slots.targets`, the slice of the leaves that holds the far field's targets, from node `first` on.
- Produces: `test_the_fmm_sums_the_full_line_like_the_dense_backend(full_line, sign)`.

**Decisions.**
- Only the full line meets code of M4f in the FMM: its outputs start at the node `first` of the mirrored grid. Under the fold the kernel has more terms but reaches the FMM on an ordinary grid, like any other kernel (Spec changes for review, item 8).
- The test passes on master, since M4f built what it checks. Step 3 shows that it catches a slip in `Slots.targets`.

- [ ] **Step 1: Write the test**

In `tests/test_parity.py`, replace:
```python
    assert error(name, full_line, sign, k, STEPS[full_line] / 2) < TOLERANCES[k]


@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
```
with:
```python
    assert error(name, full_line, sign, k, STEPS[full_line] / 2) < TOLERANCES[k]


@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
def test_the_fmm_sums_the_full_line_like_the_dense_backend(full_line, sign):
    """The full line starts at the mirrored first node, which the FMM's targets follow. eps = 1e-8 takes a lower order,
    so that these few points fill several levels of far pairs."""
    kernel, theta, _, _ = CASES["hilbert"]
    g = GRIDS[full_line](STEPS[full_line] / 2)
    f = data(sign, g.r)
    fmm, dense = (
        oc.Conv(kernel, g, order=6, output_shift=theta, parity=NAMES[sign], eps=1e-8, backend=b).execute(f)
        for b in ("fmm", "dense")
    )
    assert relative(fmm, dense) < 1e-10


@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
```

- [ ] **Step 2: Run it to see it pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/test_parity.py -k fmm_sums`
Expected: `8 passed, 161 deselected in 28.86s`: the four grids of the full line, each with even and odd data. The test passes on master, since M4f built what it checks.

- [ ] **Step 3: Slip the slice of the far field's targets, to see the test catch it**

Run:
```bash
sed -i 's/slice(layout.first, layout.first + len(tree.target_boxes))/slice(0, len(tree.target_boxes))/' src/openconv/backends/fmm.py
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m "" tests/test_parity.py -k fmm_sums
git restore src/openconv/backends/fmm.py
git status --short
```
Expected: `8 failed, 161 deselected in 28.89s`: every case fails with `assert np.float64(...) < 1e-10`, at relative errors from 0.29 to 0.56; then `git status --short` prints ` M tests/test_parity.py` only.

- [ ] **Step 4: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1332 passed, 369 deselected in 890.20s (0:14:50)`.

- [ ] **Step 5: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add tests/test_parity.py
git commit -q -m "test(parity): the FMM sums the full line like the dense backend" \
  -m "On the full line the outputs start at the node first of the mirrored grid, and the FMM's targets follow them. With the Hilbert kernel and even and odd data the FMM agrees with the dense backend to 1.1e-11, and a slip in the slice of the far field's targets misses by 0.29 to 0.56."
git log --oneline -1
```
Expected: `46 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 5: Check T and the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 3, 10, 11, 13, 14, 17 and 18)
- Local, untracked: `notes/check_t.py`, `notes/out_t.txt`, `notes/end-corrections.md`

**Interfaces:**
- Consumes: the code and the measurements of Tasks 1 to 4; `Reference.data` and `FMM.own`, which check T reads.
- Produces: the spec as the user approved it with this plan (see Spec changes for review), and the verdict on math item 7 with rates of their own in the notes.

**Decisions.**
- The spec edits come last, so they record what Tasks 1 to 4 built and measured. The bytes and times of the Gaussian in Section 11 come from this plan's scratch run (Spec changes for review, items 1 and 2), the counts of Section 18 from check T.
- Check T reruns math item 7 with the code of this plan: its bound takes the third term of criterion 4, and its table counts the pairs with rates of their own. Only the spec is committed; the notes stay local, as in M0 to M3.

- [ ] **Step 1: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
   - $u$ is the machine epsilon, and $\kappa_{ij} \lvert K_{ij} \rvert = \lvert K_{ij} \rvert + \lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert$ at $(s_i, t_j)$: rounding the points changes each term by that much, so no backend beats the second term.
   - Where the bound underflows, the error is below the smallest normal float.
   - The dense result is no reference at $\varepsilon = u$, since its own error reaches $10.9\, u \sum_j \lvert K_{ij} f_j \rvert$ (check T).
5. **Scaling.** FMM execute time and memory grow linearly in $N$ from $10^4$ to $10^6$: at $10^6$ they are at most $300$ and $200$ times what they are at $10^4$, where the caches still hold the near field. Per-pair operators take at most twice $70\, N p$ bytes. Kernels that decay faster than any exponential, such as the Gaussian, meet this criterion only where they share operators (Section 11).
6. **Chains.** The chain examples (Section 15) reach the accuracy of their single plans when the forms are declared. When a declared family is removed, `estimate_error` shows the lower order.
```
with:
```markdown
   - $u$ is the machine epsilon, and $\kappa_{ij} \lvert K_{ij} \rvert = \lvert K_{ij} \rvert + \lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert$ at $(s_i, t_j)$: rounding the points changes each term by that much, so no backend beats the second term.
   - Pairs of boxes whose entries $K_{ij}$ lie below the smallest normal float drop out (Section 11), which adds at most that float times $\sum_j \lvert f_j \rvert$. Where the bound underflows, the error is below the smallest normal float.
   - The dense result is no reference at $\varepsilon = u$, since its own error reaches $10.9\, u \sum_j \lvert K_{ij} f_j \rvert$ (check T).
5. **Scaling.** FMM execute time and memory grow linearly in $N$ from $10^4$ to $10^6$: at $10^6$ they are at most $300$ and $200$ times what they are at $10^4$, where the caches still hold the near field. Per-pair operators take at most twice $70\, N p$ bytes, and those of the Gaussian, whose pairs take rates of their own, at most $3.5$ times at any width (Section 11).
6. **Chains.** The chain examples (Section 15) reach the accuracy of their single plans when the forms are declared. When a declared family is removed, `estimate_error` shows the lower order.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
   - the Toeplitz form, where the terms are a function of $t - s$ (Section 11), which decides whether operators can be shared and whether the FFT applies.

   The backend sums $\omega_j \tilde K(s_i, t_j) f_j / R(y_i)$ over the remaining pairs, with the support applied.

**Plan time.** Planning takes $0.2$ to $1$ ms per output in M3: $50$ s at $n = 10^5$ for Abel's kernel on a Log grid and $100$ s on a Sinh grid, against $13$ and $15$ ms per execute. For Abel's kernel most of it goes to the rows in $1/n$ (Section 9.3), which the engine interpolates at 40 digits once per output. M4 interpolates them for all sites at once. The planner also holds Python objects per output while it plans: for Abel's kernel on a Sinh grid at $n = 10^6$ planning takes $13$ min and peaks at $7.9$ GB, and the plan keeps $1.3$ GB after it, $1.3$ kB per output. Sites held in arrays would lower that peak; M4 takes it up with the rows in $1/n$. On mapped grids the complex points of kernels 2 and 3 add a problem per output within $R$ and per range end that holds them: at $k = 6$ and $h = 1/32$, 163 to 265 problems at $n = 141$ to $257$, which the prefetch computes in 1.6 to 2.5 s with 16 processes. A plan then takes 0.6 to 1.1 s, from memory or from the files alike (M4c).
```
with:
```markdown
   - the Toeplitz form, where the terms are a function of $t - s$ (Section 11), which decides whether operators can be shared and whether the FFT applies.

   The backend sums $\omega_j \tilde K(s_i, t_j) f_j / R(y_i)$ over the remaining pairs, with the support applied: every backend takes the terms outside it as zero, whatever the kernel gives there.

**Plan time.** Planning takes $0.2$ to $1$ ms per output in M3: $50$ s at $n = 10^5$ for Abel's kernel on a Log grid and $100$ s on a Sinh grid, against $13$ and $15$ ms per execute. For Abel's kernel most of it goes to the rows in $1/n$ (Section 9.3), which the engine interpolates at 40 digits once per output. M4 interpolates them for all sites at once. The planner also holds Python objects per output while it plans: for Abel's kernel on a Sinh grid at $n = 10^6$ planning takes $13$ min and peaks at $7.9$ GB, and the plan keeps $1.3$ GB after it, $1.3$ kB per output. Sites held in arrays would lower that peak; M4 takes it up with the rows in $1/n$. On mapped grids the complex points of kernels 2 and 3 add a problem per output within $R$ and per range end that holds them: at $k = 6$ and $h = 1/32$, 163 to 265 problems at $n = 141$ to $257$, which the prefetch computes in 1.6 to 2.5 s with 16 processes. A plan then takes 0.6 to 1.1 s, from memory or from the files alike (M4c).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| dense | `"auto"` up to $n = 2000$; the reference in tests | $N^2$ | $N^2$ |
| FMM | `"auto"` above $n = 2000$ | $N p$ | shared operators: small; per pair: $15$ to $30\, N p$ bytes, and $0.5$ to $2$ kB per point for the near field and the leaves |
| FFT | opt-in comparison for Toeplitz cases only | $N \log N$ | $N$ |
```
with:
```markdown
| dense | `"auto"` up to $n = 2000$; the reference in tests | $N^2$ | $N^2$ |
| FMM | `"auto"` above $n = 2000$ | $N p$ | shared operators: small; per pair: $15$ to $30\, N p$ bytes, and $0.5$ to $2$ kB per point for the near field and the leaves; a Gaussian up to $240\, N p$ bytes, and up to $15$ kB per point where it is narrower than two leaves (Section 11) |
| FFT | opt-in comparison for Toeplitz cases only | $N \log N$ | $N$ |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Expansions.** Chebyshev interpolation with $p$ nodes per box. The order $p$ comes from `eps`, as in openAbel: $p = \max(4, \lfloor 1 - 0.55 \ln(2 \varepsilon) \rfloor)$, $19$ at the default `eps`. Targets are the points the planner gives, in v1 the $\theta$-shifted grid points.
- **Exponential shift.** The far field interpolates $\tilde K(s, t)\, e^{\lambda (t - s)}$ with one rate $\lambda$ per side, where $\tilde K$ is the kernel at the points (Section 10, step 8). The separable factor $e^{-\lambda (t - s)}$ goes into the moments and local expansions. For every kernel the rates are estimated from kernel samples at plan time, as in 2020: a line fit of $\log \lvert \tilde K \rvert$ over the far half of each side, where the line fits within $1$, and $0$ elsewhere. They are clipped to $40$ over the leaf width. The Gaussian gets the rate $0$. A support that all the terms share takes the rate of its own side on both sides, since the kernel is zero on the other: such kernels have one far field.
- **Admissibility.** A pair of boxes $a$ (targets) and $b$ (sources) of width $w$ is far only if all of these hold. They are checked on samples at plan time:
```
with:
```markdown
- **Expansions.** Chebyshev interpolation with $p$ nodes per box. The order $p$ comes from `eps`, as in openAbel: $p = \max(4, \lfloor 1 - 0.55 \ln(2 \varepsilon) \rfloor)$, $19$ at the default `eps`. Targets are the points the planner gives, in v1 the $\theta$-shifted grid points.
- **Exponential shift.** The far field interpolates $\tilde K(s, t)\, e^{\lambda (t - s)}$ with one rate $\lambda$ per side, where $\tilde K$ is the kernel at the points (Section 10, step 8). The separable factor $e^{-\lambda (t - s)}$ goes into the moments and local expansions. For every kernel the rates are estimated from kernel samples at plan time, as in 2020: a line fit of $\log \lvert \tilde K \rvert$ over the far half of each side, where the line fits within $1$, and $0$ elsewhere. They are clipped to $40$ over the leaf width. The Gaussian gets the rate $0$, and where operators are not shared its pairs far out take rates of their own (admissibility, below). A support that all the terms share takes the rate of its own side on both sides, since the kernel is zero on the other: such kernels have one far field.
- **Admissibility.** A pair of boxes $a$ (targets) and $b$ (sources) of width $w$ is far only if all of these hold. They are checked on samples at plan time:
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  - the shift stays within float64: $\lvert \lambda \rvert w / 2 \le 20$, and the pair is not a box with itself where the two sides have different rates;
  - the shifted kernel at the $p \times p$ nodes is finite and resolved relative to each target: its last two Chebyshev coefficients in each variable are at most the floor times its smallest row, where a row of one sign counts its least entry.

  The floor is the largest of $\varepsilon$, $4u$ and the float64 noise of the samples. Samples of one sign whose logarithms spread over $S$ carry the noise $(c S + 1)\, u$, where $c$ is the size of the coordinates in box widths: $(\lvert b - a \rvert + 1)/2$ on a Toeplitz form, and the largest box centre plus $w$, over $w$, otherwise. Below that floor no split helps (check T).

  All other pairs are split down to the leaves and become near field. A pair whose kernel is zero at the nodes and on a $3 \times 3$ grid over the pair, edges included, drops out. That is how kernel values that underflow drop out, as in 2020, before the limit on the shift splits them. So does a pair whose points all lie outside a support that all the terms share, also when it holds left-out pairs, since their terms are zero there: the maps increase, so $r > y$ where $t > s$, and the least target and the largest source of the pair decide.
- **Far and near.** The far field and the near field apply separately, and each leaf lists its near zone as intervals in $t$. v1 uses their sum; v2 needs the far field first (Section 19). The near field is a block per offset of leaves on a Toeplitz form, less a sparse matrix of the terms at left-out pairs; a dense block per pair of leaves on a layout otherwise; and a sparse matrix off a layout.
```
with:
```markdown
  - the shift stays within float64: $\lvert \lambda \rvert w / 2 \le 20$, and the pair is not a box with itself where the two sides have different rates;
  - the kernel at the $p \times p$ nodes, shifted by its side's rate or by the pair's own two rates (below), is finite and resolved relative to each target: its last two Chebyshev coefficients in each variable are at most the floor times its smallest row, where a row of one sign counts its least entry.

  The floor is the largest of $\varepsilon$, $4u$ and the float64 noise of the samples. Samples of one sign whose logarithms spread over $S$ carry the noise $(c S + 1)\, u$, where $c$ is the size of the coordinates in box widths: $(\lvert b - a \rvert + 1)/2$ on a Toeplitz form, and the largest box centre plus $w$, over $w$, otherwise. Below that floor no split helps (check T).

  Where operators are not shared, a pair above the leaves that its side's rate leaves unresolved, but that meets the other conditions, tries a rate for each of its boxes: $\lambda_a$ and $\lambda_b$ from the least-squares plane $c + \lambda_a (s - s_a) - \lambda_b (t - t_b)$ through $\log \lvert \tilde K \rvert$ at its $p \times p$ nodes, with $s_a$ and $t_b$ the centres of its boxes. It takes them if one lies more than $2/w$ from its side's rate and both keep $\lvert \lambda \rvert w / 2 \le 20$, and it is far with them if $\tilde K\, e^{\lambda_b (t - t_b) - \lambda_a (s - s_a)}$ is resolved. Its far field cannot use the moments of its side, so the apply builds its expansions from the points of its boxes: $(n_a + n_b + p)\, p$ multiply-adds per column, for $n_a$ targets and $n_b$ sources. For a pair of leaves that costs more than its near block of $n_a n_b$ terms, so leaves take no rates of their own. For the Gaussian both rates come to about the distance between the boxes over $\sigma^2$.

  All other pairs are split down to the leaves and become near field. A pair drops out where its kernel times the largest factors of the terms, $\ell_i$ and $\rho_j$ on a Toeplitz form and $1/R(y_i)$ and $\omega_j$ otherwise, lies below the smallest normal float at the nodes and on a $3 \times 3$ grid over the pair, edges included. The terms it drops add at most that float times $\sum_j \lvert f_j \rvert$ to an output (criterion 4), and subnormal values hold too few digits to interpolate. This is how kernel values that underflow drop out, as in 2020, before the limit on the shift splits them. So does a pair whose points all lie outside a support that all the terms share, also when it holds left-out pairs, since their terms are zero there: the maps increase, so $r > y$ where $t > s$, and the least target and the largest source of the pair decide.
- **Far and near.** The far field and the near field apply separately, and each leaf lists its near zone as intervals in $t$. v1 uses their sum; v2 needs the far field first (Section 19). The near field is a block per offset of leaves on a Toeplitz form, less a sparse matrix of the terms at left-out pairs; a dense block per pair of leaves on a layout otherwise; and a sparse matrix off a layout.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  A form also needs every curve at the same offset $\tau(s) - s$ at every target, and $\ell_i$ finite and nonzero. Leaving out nodes on sites keeps these structures, because those nodes sit at fixed offsets (the kernel's own point, support boundaries) or at fixed nodes (grid ends, constant points). Under parity the forms hold where they held without it: the full line of a Uniform grid is a Uniform grid, and on a Log grid the fold of a homogeneous kernel is homogeneous of the same degree, with its mirrored points at fixed offsets in $t$, so the folded kernel shares operators as one kernel (M4f).

  All other kernels store an operator per far pair. At $N = 10^5$ with $p = 20$ they take $39$ to $61$ MB, $0.28$ to $0.43$ times $70\, N p$ bytes, and at $10^6$ $0.3$ to $0.5$ GB. A kernel that decays faster than any exponential takes more. The Gaussian gets the rate $0$, so far out its values spread over many orders across a box, and its pairs split down to boxes of about $\sigma^2$ over their distance. With $\sigma = 0.05$ on a Sinh grid its operators take $2.3$ times $70\, N p$ bytes at $N = 2 \times 10^4$ and $23$ times at $10^5$ (criterion 5). Rates that grow with the distance would fix this; they are part of M4.
- **Code.** Setup and apply are NumPy. The apply is batched matrix products over the pairs of each level: at $N = 10^6$ with $p = 20$ it takes $50$ to $220$ ns per point. The setup takes under $1$ s at $10^6$ with shared operators and up to $15$ s with an operator per pair. Cython can follow where a benchmark shows it matters, and so can a build for free-threaded Python (3.14t).

**FFT.** It applies only to Toeplitz cases: difference kernels on Uniform and homogeneous kernels on Log. It uses `scipy.fft` and is never chosen by `"auto"`. `summary()` states that its error scales with the largest output. The timing how-to uses it to plot the per-output error against the FMM.
```
with:
```markdown
  A form also needs every curve at the same offset $\tau(s) - s$ at every target, and $\ell_i$ finite and nonzero. Leaving out nodes on sites keeps these structures, because those nodes sit at fixed offsets (the kernel's own point, support boundaries) or at fixed nodes (grid ends, constant points). Under parity the forms hold where they held without it: the full line of a Uniform grid is a Uniform grid, and on a Log grid the fold of a homogeneous kernel is homogeneous of the same degree, with its mirrored points at fixed offsets in $t$, so the folded kernel shares operators as one kernel (M4f).

  All other kernels store an operator per far pair. At $N = 10^5$ with $p = 20$ they take $39$ to $61$ MB, $0.28$ to $0.43$ times $70\, N p$ bytes, and at $10^6$ $0.3$ to $0.5$ GB. With the rate $0$ alone the Gaussian's values spread over many orders across a box far out, and its pairs split down to boxes of about $\sigma^2$ over their distance: with $\sigma = 0.05$ on a Sinh grid its operators took $2.3$ times $70\, N p$ bytes at $N = 2 \times 10^4$ and $23$ times at $10^5$. With rates of their own they take $0.8$ and $0.64$ times, and at $10^5$ the FMM keeps $101$ MB instead of $4.5$ GB, its setup takes $0.9$ s instead of $35$ s and its apply $73$ ms instead of $371$ ms; at $10^6$ it keeps $127$ MB. The Gaussian's operators take most where it is about $1.8$ leaves of $p$ points wide: $3.4$ times $70\, N p$ bytes at $N = 10240$, the most of any width in scans from $30$ to $120$ steps at $N = 2560$ to $81920$ and from $10$ to $200$ steps at $10^5$ (criterion 5). Where it is narrower than about two leaves, the limit on the shift and the leaves, which take no rates of their own, keep many of its pairs near: the FMM then keeps up to $15$ kB per point.
- **Code.** Setup and apply are NumPy. The apply is batched matrix products over the pairs of each level: at $N = 10^6$ with $p = 20$ it takes $50$ to $220$ ns per point, and $525$ ns for the Gaussian on a Sinh grid, whose pairs with rates of their own start from the points of their boxes. The setup takes under $1$ s at $10^6$ with shared operators and up to $15$ s with an operator per pair, but a Gaussian narrower than two leaves on random points takes about $18$ s at $10^5$. Cython can follow where a benchmark shows it matters, and so can a build for free-threaded Python (3.14t).

**FFT.** It applies only to Toeplitz cases: difference kernels on Uniform and homogeneous kernels on Log. It uses `scipy.fft` and is never chosen by `"auto"`. `summary()` states that its error scales with the largest output. The timing how-to uses it to plot the per-output error against the FMM.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  - a `value` that returns complex numbers;
  - a kernel that is not finite where the rule evaluates it, with the message naming the $(y, r)$ and the cause: an undeclared point, an overflow of the coefficient or of a declared factor, a NaN, at $r < 0$ with the note that parity takes the kernel there, or a coefficient past its support where stencils reach (rule 4 of Section 6.2), or an output where the kernel has no value but has one a quarter step away, with the message suggesting the other output shift (kernels 18 and 19 at $y = 0$ under parity). Under parity the $r$ is the one where the plan takes the kernel, $r < 0$ included;
  - odd factors at complex points;
```
with:
```markdown
  - a `value` that returns complex numbers;
  - a kernel that is not finite where the rule evaluates it, with the message naming the $(y, r)$ and the cause: an undeclared point, an overflow of the coefficient or of a declared factor, a NaN, at $r < 0$ with the note that parity takes the kernel there, or a coefficient past its support where stencils reach (rule 4 of Section 6.2), or an output where the kernel has no value but has one a quarter step away, with the message suggesting the other output shift (kernels 18 and 19 at $y = 0$ under parity). Under parity the $r$ is the one where the plan takes the kernel, $r < 0$ included. The FMM takes the kernel of a far pair at its Chebyshev nodes only, so it misses a kernel that is not finite only between them;
  - odd factors at complex points;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- forms;
- parity: the full line and the fold against references on each kind of grid, with even and odd data; the flags at $r < 0$, data forms on the full line, the node limit and the errors;
- weight engine:
```
with:
```markdown
- forms;
- parity: the full line and the fold against references on each kind of grid, with even and odd data; the FMM on the full line against the dense backend; the flags at $r < 0$, data forms on the full line, the node limit and the errors;
- weight engine:
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- planner: small cases against mpmath quadrature, including a complex site $10^{-4}$ steps from the axis, whose float64 rounding stays near machine precision (check L);
- backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against dense, per output; the FMM also on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources, and its growth from $N = 10^4$ to $10^6$ (criterion 5, slow);
- execute: shapes, dtypes, complex data.
```
with:
```markdown
- planner: small cases against mpmath quadrature, including a complex site $10^{-4}$ steps from the axis, whose float64 rounding stays near machine precision (check L);
- backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against dense, per output; the FMM also on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources, and its growth from $N = 10^4$ to $10^6$ (criterion 5, slow), with the Gaussian's per-pair operators at the width where they take most; on every backend, zero terms outside the support even where the kernel is not zero;
- execute: shapes, dtypes, complex data.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
## 17. Milestones

Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.

| | milestone | contents | done when |
```
with:
```markdown
## 17. Milestones

Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.

| | milestone | contents | done when |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| M3 | FMM | the merged FMM in NumPy: the tree on coordinates, far and near fields apart, exponential shift, admissibility, shared and per-pair operators; math item 7 | criteria 4 and 5 |
| M4 | Catalogue | the other built-ins, `Fitted`, parity, the remaining errors and warnings, `summary`, `estimate_error`, moments at complex points by Euler-Maclaurin (Section 9.2), the shipped tables, FMM rates that grow with the distance for kernels that decay faster than any exponential, the rows in $1/n$ for all sites at once, outside points on summed sides and within the stencils of range ends, and kinks within stencils (Section 9.1), grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), one example per kernel, the slow matrix job | criteria 2 and 3 for every built-in on every grid it supports |
| M5 | Chains | extra families, `Sampled` kernels (with the FMM interpolation), limit rows, meeting-point prediction, result-form warnings, the chain examples | criterion 6 |
```
with:
```markdown
| M3 | FMM | the merged FMM in NumPy: the tree on coordinates, far and near fields apart, exponential shift, admissibility, shared and per-pair operators; math item 7 | criteria 4 and 5 |
| M4 | Catalogue | the other built-ins, `Fitted`, parity, the remaining errors and warnings, `summary`, `estimate_error`, moments at complex points by Euler-Maclaurin (Section 9.2), the shipped tables, FMM rates of their own for the pairs of kernels that decay faster than any exponential, the rows in $1/n$ for all sites at once, outside points on summed sides and within the stencils of range ends, and kinks within stencils (Section 9.1), grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), one example per kernel, the slow matrix job | criteria 2 and 3 for every built-in on every grid it supports |
| M5 | Chains | extra families, `Sampled` kernels (with the FMM interpolation), limit rows, meeting-point prediction, result-form warnings, the chain examples | criterion 6 |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| 10 | Meeting-exponent rule | `summary`, chain examples | predicted exponents and logs against the closed forms of notes Section 10 | `summary` shows the leading exponent only |

**Verdicts.** M0 checked every item except 7, and M3 checked item 7 (notes Section 12, checks K to T):

- **Item 1** passes for the order: every kernel reaches its predicted order for $k$ up to 10 at $y = 0.3$ and $1.7$, with the declarations of Section 6.5 (check K). Its uniform accuracy near grid ends passes for kernels 4, 7, 9, 10 and 11 (M4a, below) and for kernels 17 to 20 (M4d, below).
```
with:
```markdown
| 10 | Meeting-exponent rule | `summary`, chain examples | predicted exponents and logs against the closed forms of notes Section 10 | `summary` shows the leading exponent only |

**Verdicts.** M0 checked every item except 7, and M3 checked item 7, which M4g checked again (notes Section 12, checks K to T):

- **Item 1** passes for the order: every kernel reaches its predicted order for $k$ up to 10 at $y = 0.3$ and $1.7$, with the declarations of Section 6.5 (check K). Its uniform accuracy near grid ends passes for kernels 4, 7, 9, 10 and 11 (M4a, below) and for kernels 17 to 20 (M4d, below).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Item 6** passes, but v1 needs no table: per-site moments serve complex points on mapped grids, with nothing to build or ship (Sections 9.2 and 9.3; check P). Check P took closed forms at 10 to 170 ms per site. The Euler-Maclaurin route takes 30 to 150 ms per site on Uniform grids, and 64 to 75 ms per output on average on mapped grids, up to 134 ms (M4c).
- **Item 7** passes with criterion 4 as M3 amended it (Section 3). Every output is within $0.56$ of its bound at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included: the Gaussian on Uniform and Sinh grids and on random points, `cormack(3)` on a Log grid, and $1/(t - s)$ on a Uniform grid and on random points (check T). Smaller boxes are not needed as a fallback, since admissibility splits a pair until each target is resolved or below the float64 noise (Section 11). The `Sampled` far field is M5's.
- **Item 8** passes: the limit row returns $H(0) = 2 h(0)$ exactly, and M5 builds limit rows (Section 8; check Q).
```
with:
```markdown
- **Item 6** passes, but v1 needs no table: per-site moments serve complex points on mapped grids, with nothing to build or ship (Sections 9.2 and 9.3; check P). Check P took closed forms at 10 to 170 ms per site. The Euler-Maclaurin route takes 30 to 150 ms per site on Uniform grids, and 64 to 75 ms per output on average on mapped grids, up to 134 ms (M4c).
- **Item 7** passes with criterion 4 as M3 amended it (Section 3). Every output is within $0.56$ of its bound at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included: the Gaussian on Uniform and Sinh grids and on random points, `cormack(3)` on a Log grid, and $1/(t - s)$ on a Uniform grid and on random points (check T). With rates of their own (M4g) the margins hold, but more entries of the Gaussian, outputs times data columns, need the term in $\kappa$: at $\varepsilon = u$, 4682 on the Sinh grid and 2711 on random points, where 2635 and 406 did with the rate $0$. Smaller boxes are not needed as a fallback, since admissibility splits a pair until each target is resolved, with its side's rate or with rates of its own, or below the float64 noise (Section 11). The `Sampled` far field is M5's.
- **Item 8** passes: the limit row returns $H(0) = 2 h(0)$ exactly, and M5 builds limit rows (Section 8; check Q).
```

- [ ] **Step 2: Rerun check T**

In `notes/check_t.py`, replace:
```python
    print('   tests; worst error over outputs and columns in units of eps sum |K f|, and of the bound')
    print('   10 eps sum |K f| + 10 u sum kappa |K f|; tail: outputs whose sum |K f| is below %.0e of the column top'
          % TAIL)
    f = data(N)
    print('   %-38s %-6s %9s %9s %7s %9s %6s %8s %6s' % ('case', 'eps', '/eps sum', '/bound', 'kappa', 'tail', 'count',
                                                       'far', 'near'))
    for name, make in CASES.items():
```
with:
```python
    print('   tests; worst error over outputs and columns in units of eps sum |K f|, and of the bound')
    print('   10 eps sum |K f| + 10 u sum kappa |K f| + tiny sum |f|; tail: outputs whose sum |K f| is below %.0e of'
          ' the column top' % TAIL)
    f = data(N)
    print('   %-38s %-6s %9s %9s %7s %9s %6s %8s %8s %6s' % ('case', 'eps', '/eps sum', '/bound', 'kappa', 'tail',
                                                            'count', 'far', 'own', 'near'))
    for name, make in CASES.items():
```

In `notes/check_t.py`, replace:
```python
            unit = err / np.maximum(eps * plain, np.finfo(float).tiny)
            bound = 10 * eps * plain + 10 * MACHINE * reference.conditioned
            ratio = err / np.maximum(bound, np.finfo(float).tiny)
            needs = int(np.count_nonzero(err > np.maximum(10 * eps * plain, TINY)))  # where kappa is needed
            far = sum(len(x.a) for x in fmm.far)
            near = len(fmm.near[0]) / 4**fmm.tree.depth
            print('   %-38s %-6s %9.2f %9.3f %7d %9s %6d %8d %5.1f%%  (%.1f s)'
                  % (name, 'u' if eps == MACHINE else '1e-8', unit.max(), ratio.max(), needs,
                     '%.2f' % unit[tail].max() if tail.any() else '-', int(tail.sum()), far, 100 * near,
                     time.perf_counter() - t))
```
with:
```python
            unit = err / np.maximum(eps * plain, np.finfo(float).tiny)
            bound = 10 * eps * plain + 10 * MACHINE * reference.conditioned + TINY * reference.data
            ratio = err / np.maximum(bound, np.finfo(float).tiny)
            needs = int(np.count_nonzero(err > np.maximum(10 * eps * plain + TINY * reference.data, TINY)))  # kappa needed
            far = sum(len(x.a) for x in fmm.far)
            own = sum(len(x.a) for x in fmm.own)
            near = len(fmm.near[0]) / 4**fmm.tree.depth
            print('   %-38s %-6s %9.2f %9.3f %7d %9s %6d %8d %8d %5.1f%%  (%.1f s)'
                  % (name, 'u' if eps == MACHINE else '1e-8', unit.max(), ratio.max(), needs,
                     '%.2f' % unit[tail].max() if tail.any() else '-', int(tail.sum()), far, own, 100 * near,
                     time.perf_counter() - t))
```

In `notes/end-corrections.md`, replace:
```markdown
| 6, Chebyshev in a parameter | P (12.7) | passes, but per-site closed forms serve without a table |
| 7, per-output error of the shifted FMM | T (12.12) | passes with criterion 4 as M3 amended it; the `Sampled` far field is M5's |
| 8, limit rows | Q (12.8) | passes |
```
with:
```markdown
| 6, Chebyshev in a parameter | P (12.7) | passes, but per-site closed forms serve without a table |
| 7, per-output error of the shifted FMM | T (12.12) | passes with criterion 4 as M3 amended it, also with the rates of their own of M4g; the `Sampled` far field is M5's |
| 8, limit rows | Q (12.8) | passes |
```

In `notes/end-corrections.md`, replace:
```markdown
**Question.** Is every output of the FMM of spec Section 11 within criterion 4 of the exact sum, also where the output is tiny? The cases of math item 7 are the Gaussian at long range and kernels that change sign (Cormack, Hilbert). The third case, the far field of `Sampled` kernels, arrives with them in M5, which checks it.

**Setup.** `check_t.py` runs the FMM of M3 at $n = 3000$ on the nine data columns of `tests/test_fmm.py`: data of one sign and of both, blocks at both ends and in the middle, two spikes, a cosine and a narrow bump. It imports the package and the tests, so it runs as `uv run python checks.py T`. The six cases are:

- the Gaussian with $\sigma = 0.05$ on a Uniform grid, with shared operators, and on a Sinh grid ($r_0 = 0.01$), with an operator per pair;
```
with:
```markdown
**Question.** Is every output of the FMM of spec Section 11 within criterion 4 of the exact sum, also where the output is tiny? The cases of math item 7 are the Gaussian at long range and kernels that change sign (Cormack, Hilbert). The third case, the far field of `Sampled` kernels, arrives with them in M5, which checks it.

**Setup.** `check_t.py` runs the FMM at $n = 3000$ on the nine data columns of `tests/test_fmm.py`: data of one sign and of both, blocks at both ends and in the middle, two spikes, a cosine and a narrow bump. It imports the package and the tests, so it runs as `uv run python checks.py T`. The six cases are:

- the Gaussian with $\sigma = 0.05$ on a Uniform grid, with shared operators, and on a Sinh grid ($r_0 = 0.01$), with an operator per pair;
```

In `notes/end-corrections.md`, replace:
```markdown
- The dense sum is off by up to $10.9\, u \sum_j \lvert K_{ij} f_j \rvert$ itself (BLAS, all six cases from $8.3$ up), so at $\varepsilon = u$ it cannot serve as the reference.

The bound is then $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert + 10\, u \sum_j \kappa_{ij} \lvert K_{ij} f_j \rvert$ against the exact sum, with $\kappa_{ij} \lvert K_{ij} \rvert = \lvert K_{ij} \rvert + \lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert$ from central differences with the relative step $10^{-6}$. Where the bound underflows, the error must be below the smallest normal float. The first term is the FMM's; the second is the kernel's own condition, which no backend beats.

**Admissibility.** The tails pass because of how a pair of boxes becomes far (spec Section 11):
```
with:
```markdown
- The dense sum is off by up to $10.9\, u \sum_j \lvert K_{ij} f_j \rvert$ itself (BLAS, all six cases from $8.3$ up), so at $\varepsilon = u$ it cannot serve as the reference.

The bound is then $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert + 10\, u \sum_j \kappa_{ij} \lvert K_{ij} f_j \rvert$ against the exact sum, with $\kappa_{ij} \lvert K_{ij} \rvert = \lvert K_{ij} \rvert + \lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert$ from central differences with the relative step $10^{-6}$. Where the bound underflows, the error must be below the smallest normal float. The first term is the FMM's; the second is the kernel's own condition, which no backend beats. M4g adds the smallest normal float times $\sum_j \lvert f_j \rvert$, for the pairs that drop out because their terms lie below that float (spec Section 11).

**Admissibility.** The tails pass because of how a pair of boxes becomes far (spec Section 11):
```

In `notes/end-corrections.md`, replace:
```markdown
- The shifted kernel is resolved on the pair when its last two Chebyshev coefficients fall below the floor times its smallest row of samples, where a row of one sign counts its least entry. So each target is resolved relative to its own kernel values, not the pair's largest.
- The floor is the larger of $\varepsilon$, $4u$ and the noise of the samples. Float64 samples of one sign whose logs spread over $S$ carry the noise $(c S + 1)\, u$, where $c$ is the size of the coordinates in box widths: $(\lvert b - a \rvert + 1)/2$ on a Toeplitz form, and the largest box centre over the box width otherwise. Below that floor no split helps.

**Results.** The worst error over all outputs and columns, in units of $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$ and of the bound. "Above $10 \varepsilon$" counts the entries (outputs times columns) whose error exceeds the first term alone; "tail" counts the entries in the tail and gives their worst error:

| case | $\varepsilon$ | error / $\varepsilon \sum$ | error / bound | above $10 \varepsilon$ | tail | worst in the tail |
```
with:
```markdown
- The shifted kernel is resolved on the pair when its last two Chebyshev coefficients fall below the floor times its smallest row of samples, where a row of one sign counts its least entry. So each target is resolved relative to its own kernel values, not the pair's largest.
- A pair that its side's rate leaves unresolved can take a rate for each of its boxes, fitted to its samples (M4g, spec Section 11). It is then resolved in the same way.
- The floor is the larger of $\varepsilon$, $4u$ and the noise of the samples. Float64 samples of one sign whose logs spread over $S$ carry the noise $(c S + 1)\, u$, where $c$ is the size of the coordinates in box widths: $(\lvert b - a \rvert + 1)/2$ on a Toeplitz form, and the largest box centre over the box width otherwise. Below that floor no split helps.

**Results.** The worst error over all outputs and columns, in units of $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$ and of the bound. "Above $10 \varepsilon$" counts the entries (outputs times columns) whose error exceeds the first and third terms; "tail" counts the entries in the tail and gives their worst error:

| case | $\varepsilon$ | error / $\varepsilon \sum$ | error / bound | above $10 \varepsilon$ | tail | worst in the tail |
```

In `notes/end-corrections.md`, replace:
```markdown
| | $10^{-8}$ | $0.00$ | $0.000$ | $0$ | | $0.00$ |
| Gaussian on Sinh, per pair | $u$ | $243.72$ | $0.315$ | $2635$ | $8161$ | $2.84$ |
| | $10^{-8}$ | $0.01$ | $0.001$ | $0$ | | $0.00$ |
| Gaussian $\sigma = 0.01$, random points | $u$ | $114.59$ | $0.560$ | $406$ | $14096$ | $14.94$ |
| | $10^{-8}$ | $0.00$ | $0.000$ | $0$ | | $0.00$ |
| `cormack(3)` on Log, shared | $u$ | $9.66$ | $0.483$ | $0$ | $7020$ | $3.43$ |
```
with:
```markdown
| | $10^{-8}$ | $0.00$ | $0.000$ | $0$ | | $0.00$ |
| Gaussian on Sinh, per pair | $u$ | $734.98$ | $0.315$ | $4682$ | $8161$ | $734.98$ |
| | $10^{-8}$ | $0.01$ | $0.001$ | $0$ | | $0.00$ |
| Gaussian $\sigma = 0.01$, random points | $u$ | $579.08$ | $0.560$ | $2711$ | $14096$ | $579.08$ |
| | $10^{-8}$ | $0.03$ | $0.000$ | $0$ | | $0.03$ |
| `cormack(3)` on Log, shared | $u$ | $9.66$ | $0.483$ | $0$ | $7020$ | $3.43$ |
```

In `notes/end-corrections.md`, replace:
```markdown
| | $10^{-8}$ | $0.02$ | $0.002$ | $0$ | | |

At $10^{-8}$ the first term alone holds everywhere. At $u$ the Gaussians need the second term, and the sign-changing kernels hardly: `cormack(3)` on Log not at all, since M3 computes the Toeplitz core of homogeneous kernels with `expm1` (spec Section 11). Before that, $e^u - 1$ cancelled near the diagonal, and on Log grids the FMM kept more pairs near as $n$ grew: 23 offsets of leaves at $n = 10^6$ instead of 4. The tests hold the same bound at $n = 3000$ for the built-ins 1, 5, 6, 8 and 12 to 15 on their natural grids and 1 and 12 on a Sinh grid, and at $n = 10^5$ on 50 outputs (slow).

**Verdict.** Math item 7 passes with criterion 4 read as the bound above: every output is within $0.56$ of it at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included. The fallback of spec Section 18, smaller boxes and failing that dense, is not needed, since admissibility already splits a pair until its tail is resolved or below the float64 noise. Spec Sections 3 and 11 take the bound, the reference and the admissibility. The `Sampled` far field is M5's.

## References
```
with:
```markdown
| | $10^{-8}$ | $0.02$ | $0.002$ | $0$ | | |

At $10^{-8}$ the first term alone holds everywhere. At $u$ the Gaussians need the second term, and the sign-changing kernels hardly: `cormack(3)` on Log not at all, since M3 computes the Toeplitz core of homogeneous kernels with `expm1` (spec Section 11). Before that, $e^u - 1$ cancelled near the diagonal, and on Log grids the FMM kept more pairs near as $n$ grew: 23 offsets of leaves at $n = 10^6$ instead of 4. With rates of their own (M4g) the two Gaussians with an operator per pair keep fewer pairs near: on the Sinh grid 440 pairs take rates of their own at $u$ and 750 at $10^{-8}$, on the random points 452 at $u$. Their worst errors keep the same fraction of the bound, but more entries need its second term, 4682 and 2711 at $u$ where M3 had 2635 and 406, and the worst error in units of $\varepsilon \sum$ lies in the tail: 734.98 and 579.08, where M3 had 243.72 and 114.59. At $10^{-8}$ the random points take no rates of their own, and the $0.03$ there comes from the pairs that drop out below the smallest normal float: the drop rule alone gives it, $0.021$ of the bound without its third term. The tests hold the same bound at $n = 3000$ for the built-ins 1, 5, 6, 8 and 12 to 15 on their natural grids and 1 and 12 on a Sinh grid, and at $n = 10^5$ on 50 outputs (slow).

**Verdict.** Math item 7 passes with criterion 4 read as the bound above: every output is within $0.56$ of it at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included, with the rate $0$ (M3) and with rates of their own (M4g). The fallback of spec Section 18, smaller boxes and failing that dense, is not needed, since admissibility already splits a pair until its tail is resolved, with its side's rate or rates of its own, or below the float64 noise. Spec Sections 3 and 11 take the bound, the reference and the admissibility. The `Sampled` far field is M5's.

## References
```

Run:
```bash
cd notes
uv run python checks.py T > out_t.txt; cat out_t.txt
python3 numbers_in_outputs.py
cd ..
```
Expected: check T throttles itself and prints, in about 12 s (the times in brackets vary):
```text
T. Item 7: the per-output error of the shifted FMM (criterion 4), n = 3000, the 9 data columns of the
   tests; worst error over outputs and columns in units of eps sum |K f|, and of the bound
   10 eps sum |K f| + 10 u sum kappa |K f| + tiny sum |f|; tail: outputs whose sum |K f| is below 1e-30 of the column top
   case                                   eps     /eps sum    /bound   kappa      tail  count      far      own   near
   gaussian(0.05) on Uniform, shared      u         138.71     0.282    5173    136.45   2206     5896        0  19.7%  (0.0 s)
   gaussian(0.05) on Uniform, shared      1e-8        0.00     0.000       0      0.00   2206    23906        0   6.2%  (0.0 s)
                                          dense (BLAS) against the exact sum: 10.9 u sum |K f| at worst
   gaussian(0.05) on Sinh, per pair       u         734.98     0.315    4682    734.98   8161      187      440  22.2%  (0.2 s)
   gaussian(0.05) on Sinh, per pair       1e-8        0.01     0.001       0      0.00   8161     1579      750  26.2%  (0.2 s)
                                          dense (BLAS) against the exact sum: 10.4 u sum |K f| at worst
   gauss(0.01) on random points           u         579.08     0.560    2711    579.08  14096      419      452  28.8%  (0.6 s)
   gauss(0.01) on random points           1e-8        0.03     0.000       0      0.03  14096     2574        0  37.8%  (0.6 s)
                                          dense (BLAS) against the exact sum: 10.7 u sum |K f| at worst
   cormack(3) on Log, shared              u           9.66     0.483       0      3.43   7020      377        0   3.0%  (0.0 s)
   cormack(3) on Log, shared              1e-8        0.00     0.000       0      0.00   7020      688        0   1.9%  (0.0 s)
                                          dense (BLAS) against the exact sum: 8.7 u sum |K f| at worst
   1/(t - s) on Uniform, diagonal out     u          10.90     0.363       2      0.00      1     1130        0   3.8%  (0.0 s)
   1/(t - s) on Uniform, diagonal out     1e-8        0.01     0.001       0      0.00      1     3204        0   2.7%  (0.0 s)
                                          dense (BLAS) against the exact sum: 9.4 u sum |K f| at worst
   1/(t - s) on random points             u          35.84     0.336     130         -      0      990        0   2.8%  (0.0 s)
   1/(t - s) on random points             1e-8        0.02     0.002       0         -      0     2658        0   2.1%  (0.0 s)
                                          dense (BLAS) against the exact sum: 8.3 u sum |K f| at worst
```
Then `542 numbers in Section 12; not in any output: none`.

- [ ] **Step 3: Run every test**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `1701 passed in 2438.89s (0:40:38)`, with no xfail left: the strict xfail of master is a test of the default run now.

- [ ] **Step 4: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): M4g results, rates of their own for the FMM pairs of the Gaussian" \
  -m "Section 11 describes the rates of their own, the rule that drops pairs below the smallest normal float and the Gaussian's cost, and Section 3 the third term of criterion 4 and the Gaussian's factor 3.5 in criterion 5. Section 10 has every backend zero the terms outside the support, Section 13 names the FMM's nodes, and Section 18 records check T with rates of their own."
git log --oneline -1
git status --short
```
Expected: the commit hooks pass or skip, and the new commit; `git status --short` prints nothing. This ends M4g.
