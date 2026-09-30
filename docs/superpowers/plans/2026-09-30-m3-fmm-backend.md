# M3: FMM Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the FMM backend of spec Section 11, milestone M3 (spec Section 17). `backend="fmm"` takes the FMM on any number of points, and `"auto"` takes it above $n = 2000$. Every output meets criterion 4, time and memory grow linearly in $N$ (criterion 5), and check T gives the verdict on math item 7.

**Architecture:** A backend takes points, never a grid (spec Section 19, item 4). M3 gives the points what the FMM needs: the bare kernel, the weights and the scale that carry $h$, $\varphi'$ and the forms, the curves where the kernel is not smooth, the layout of the grid, and a Toeplitz form where the terms are a function of $t - s$. The FMM builds a tree of equal boxes in $t$ and sorts the pairs of boxes into far, near and dropped, on kernel samples. It applies the far field with Chebyshev interpolation and an exponential shift per side, and the near field as blocks or a sparse matrix. The modules are:

- `grids.py`: the nodes, computed once (Task 1);
- `backends/__init__.py`: the points, the layout, the Toeplitz form and the choice of backend (Tasks 2 and 6);
- `backends/dense.py`: the terms of the sum, as the dense backend and the tests compute them (Tasks 2 and 7);
- `backends/fmm.py`: the FMM (Tasks 3 to 5);
- `trapezoid.py`: the points of $T$ from the planner (Tasks 2 and 8);
- `plan.py`: gives `eps` to the backend (Task 6);
- `kernels/terms.py`: a factor at a given distance, for the Toeplitz core (Task 8).

**Tech Stack:** Python 3.14, NumPy, SciPy (`scipy.sparse`), mpmath for the references in the tests, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 1 to 3 (criteria 4 and 5), 5, 10 (step 8), 11 to 14 and 16 to 19. Check T (math item 7) goes into `notes/end-corrections.md` Section 12.12 and `notes/check_t.py` in Task 9. The notes are local and untracked.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of master `8e465db` with Python 3.14.2 and the repository's pre-commit hooks installed. The Expected lines come from that run, and `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed after every task. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`). The timings in the Expected lines are throttled and were taken with other work on the machine, so they can differ by a factor of 2.

**Terms.**
- The planner gives the backend targets $s_i$ and sources $t_j$ in $t$, the coordinate of the grid's map $r = \varphi(t)$.
- A box is an interval in $t$. The tree halves its root box from level 0 down to the leaves at level `depth`, so a box at level $\ell$ has the width $w$ of the root over $2^\ell$.
- A pair $(a, b)$ is a target box $a$ and a source box $b$ of one level. A far pair applies through interpolation. A near pair is a pair of leaves that applies term by term. A dropped pair is one where the kernel is zero.
- The rate $\lambda$ of a side is the exponential rate at which the kernel changes in $t - s$ on that side (left: $t < s$). The far field interpolates $\tilde K(s, t)\, e^{\lambda (t - s)}$.
- An operator is the $p \times p$ matrix of the shifted kernel at the Chebyshev nodes of a far pair. Operators are shared where one serves every far pair of a level at the same offset $b - a$, and per pair otherwise.
- A layout: targets at $t_0 + (i + \theta) h$ and sources at $t_0 + j h$.
- A Toeplitz form: the terms are $\ell_i\, c(t_j - s_i)\, \rho_j$, with the core $c$.
- $u$ is the machine epsilon $2^{-52}$. $\kappa_{ij}$ is the condition number of a term under the rounding of its points: $\kappa_{ij} \lvert K_{ij} \rvert = \lvert K_{ij} \rvert + \lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert$.

## Global Constraints

- Accuracy (Section 1): "**Accuracy is per output.** The error of each output is about $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$, relative to what contributes to that output and not to the largest output. An output many decades below the peak keeps its relative accuracy unless its integrand cancels. This is why no default path uses the FFT, whose error scales with the largest output (Section 11)."
- Criterion 4 (Section 3): "**Per-output FMM accuracy.** Every FMM output is within $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert$ of the dense result, including the tails of exponentially decaying kernels. This holds on non-uniform source and target points too (Section 19)." Task 7 tests it against the exact sum of the terms, with the rounding of the points added, and Task 9 amends the text (see Spec changes for review).
- Criterion 5 (Section 3): "**Scaling.** FMM execute time and memory grow linearly in $N$ from $10^4$ to $10^6$. Per-pair operators take at most twice $70\, N p$ bytes." Task 8 tests it (slow). A Gaussian on a Sinh grid does not meet it (a strict xfail), and Task 9 puts that to review.
- Layers (Sections 5.1 and 19): "The weight engine knows nothing of grids, kernels or data. The backends know nothing of grids or correction weights: they take points and quadrature weights. Both can be tested alone." "**Backends take points.** A backend gets targets, sources with quadrature weights, the kernel in $t$, the declared curves and the layout, never a grid (Sections 10 and 11)."
- The plan (Section 5.3): "| `eps` | $10 \times$ machine epsilon | FMM accuracy per output, as in openAbel |" and "| `backend` | `"auto"` | `"auto"` (dense up to $n = 2000$, FMM above), `"dense"`, `"fmm"`, `"fft"` (comparison only) |".
- The FMM (Section 11): "**Tree.** It is built on coordinates in $t$: the root interval is split into boxes of equal width, and points join boxes by coordinate. Source and target sets are separate, and a box may hold any number of points, including none. On a grid the leaf width is a whole number of steps, so the boxes share their pattern of points and can share operators. v1 builds trees of uniform depth." "**Expansions.** Chebyshev interpolation with $p$ nodes per box. The order $p$ comes from `eps`, as in openAbel." "**Far and near.** The far field and the near field apply separately, and each leaf lists its near zone as intervals in $t$. v1 uses their sum; v2 needs the far field first (Section 19)."
- The FFT (Section 11): "It uses `scipy.fft` and is never chosen by `"auto"`." The FFT is M6's, and M3 never uses it as a fast path.
- Execution (Section 12): "**Cost.** `execute` calls no kernel. It applies $T$ on the backend and $C$ with `scipy.sparse`." "**Threads.** A plan holds no state that `execute` changes, so one plan can run in several threads."
- Errors (Section 13): "`Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change." It checks "a kernel that is not finite where the rule evaluates it, with the message naming the $(y, r)$ and the cause". An FMM plan names the same $(y, r)$ as a dense plan.
- Tests (Section 14): "tolerances are 5 times the measured error, rounded up to a power of ten. Errors are measured per output, relative to the output, or to $\sum_j \lvert K_{ij} f_j \rvert$ where the integrand changes sign. So the tails are tested too." "backends: FMM and FFT against dense, per output; the FMM also against dense on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources;"
- M3 (Section 17): "| M3 | FMM | the merged `fmm.pyx`: the tree on coordinates, far and near fields apart, exponential shift, admissibility, shared and per-pair operators; math item 7 | criteria 4 and 5 |". The FMM is NumPy in this plan, not Cython (see Spec changes for review).
- Item 7 (Section 18): "| 7 | Per-output error of the shifted FMM | Gaussian at long range; sign-changing kernels (Cormack, Hilbert); the `Sampled` far field | criterion 4 | smaller boxes; failing that, dense only for that kernel |". The `Sampled` far field arrives with `Sampled` in M5.
- Scope: what lies beyond M3 still raises `NotImplementedError` naming its milestone, as in M2b. Among them are kernels with `value`, parity and complex points within reach (M4), extra families of the data and limit rows (M5), and the FFT backend (M6).
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check` and `ty check src tests`. pytest runs with `-m 'not slow' --strict-markers`, and the slow workflow with `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only.
- Git: the branch `m3-fmm-backend` from an up-to-date master, with one commit per task and no attribution lines in commit messages. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **Tails and targets outside the sources.** An output many decades below the peak, such as the far tail of a Gaussian, and a target beyond the range of the sources must keep the accuracy relative to what contributes to it (criterion 4), not only relative to the largest output. Pinned in Task 4, Step 1 (`test_fmm_matches_dense_per_output_on_random_points`) and Task 7, Step 1 (`test_every_output_meets_criterion_4_on_the_built_ins`).
2. **Complex data and several columns.** The operators are real, so complex `f` of shape `(n,)` or `(n, m)` must give the dense result, in the same shape and as complex numbers. Pinned in Task 4, Step 1 (`test_complex_data_and_columns_give_the_dense_result`) and Task 6, Step 1 (`test_an_fmm_plan_takes_complex_data_and_columns`).
3. **A term that is not finite at a pair the sum keeps.** An FMM plan must raise the same `ValueError` as a dense plan and name the same $(y, r)$ (Section 13), whether the bad value is in the kernel, a weight or the scale. It must not return infinities or NaNs. Pinned in Task 4, Step 1 (`test_terms_that_are_not_finite_raise_at_the_same_pair_as_dense`) and Task 6, Step 1 (`test_an_fmm_plan_names_the_same_bad_value_as_dense`).
4. **One FMM plan in several threads.** `apply` must change no state (Section 12), so threads give the same results as serial calls. Pinned in Task 6, Step 1 (`test_one_plan_runs_in_several_threads[fmm_conv]`).
5. **Infinite terms that the sum leaves out.** A term at a left-out pair or at a zero weight can be infinite, such as the kernel at $r = y$. The FMM must never let it into the sum: not in a block of a Toeplitz form that holds it, and not when a pair is listed twice. Pinned in Task 4, Step 1 (`test_left_out_pairs_and_zero_weights_can_hold_infinite_terms`) and Task 5, Step 1 (`test_a_toeplitz_form_leaves_out_pairs_like_dense`).

## Spec changes for review

Task 9 puts these changes into the spec, as blocks you can read there. Each follows from a measurement in this plan's scratch run. The first two need your decision.

1. **Criterion 4 changes its reference and gains a term.** The dense result is no reference at $\varepsilon = u$: BLAS sums it with an error of up to $10.9\, u \sum_j \lvert K_{ij} f_j \rvert$ (check T). And a kernel value carries the rounding of its points. For a Gaussian far out, rounding $s$ and $t$ by $u$ changes a term by $u\, v^2/\sigma^2$ times itself, with $v^2/\sigma^2$ up to $10^4$ in the tests. The FMM takes the kernel at its Chebyshev nodes and the dense sum at the points, so the two differ by that much. Criterion 4 becomes: within $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert + 10\, u \sum_j \kappa_{ij} \lvert K_{ij} f_j \rvert$ of the exact sum of the float64 terms that the backend keeps. The first term is the FMM's, and the second is the kernel's own condition, which no backend beats. Every output meets it within $0.56$ at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included (check T). At $10^{-8}$ the first term alone holds everywhere.
2. **Criterion 5 gets numbers and an exception.** "Linearly" becomes: at $10^6$, time and memory are at most $300$ and $200$ times what they are at $10^4$. The slack of 3 on time is for the caches, which hold the near field at $10^4$ and not at $10^6$. The exception: a kernel that decays faster than any exponential, such as the Gaussian, meets criterion 5 only where it shares operators. The line fit gives the Gaussian the rate $0$, so off a Toeplitz form its values spread over many orders across a box far out, and its pairs split down to boxes of about $\sigma^2$ over their distance. With $\sigma = 0.05$ on a Sinh grid, its operators take $0.8$ times $70\, N p$ bytes at $N = 10^4$, $2.3$ times at $2 \times 10^4$ and $23$ times at $10^5$. On a Uniform grid it shares operators and takes 1 MB at $10^6$. **I recommend** accepting the exception for M3 and adding rates that grow with the distance to M4, where they fix it. The test `test_per_pair_operators_of_a_gaussian_on_a_sinh_grid_meet_criterion_5` is a strict xfail, so it fails when M4 fixes the case. The alternative is a task before the merge that adds those rates now.
3. **The FMM is NumPy, not Cython** (Sections 5.1, 5.2, 11, 16 and the M3 row). The apply is batched matrix products over the pairs of each level: at $N = 10^6$ with $p = 20$ it takes $50$ to $220$ ns per point. The setup takes under $1$ s at $10^6$ with shared operators and up to $14$ s with an operator per pair. So Cython follows only where a benchmark shows it matters, and M6 settles the build requirements, since v1 has no compiled module so far.
4. **The rates are estimated for every kernel.** The spec lists exact rates for built-ins and the asymptotic powers of homogeneous kernels on Log grids. The line fit of $\log \lvert \tilde K \rvert$ finds those exponential rates too, so one estimate serves every kernel.
5. **Section 11 gets the details of the tree, the admissibility, the near field and the sharing** that this plan implements, with their constants: the depth $\lfloor \log_2 (N/p) \rfloor$; $p = \max(4, \lfloor 1 - 0.55 \ln(2 \varepsilon) \rfloor)$; the Bernstein ellipse of parameter $3.7$; the limit $\lvert \lambda \rvert w / 2 \le 20$; resolution relative to each target, above a floor of $\max(\varepsilon, 4u, \text{noise})$; and the two Toeplitz forms. The memory of per-pair operators is $15$ to $30\, N p$ bytes (measured: $0.22$ to $0.43$ times $70\, N p$), plus $1$ to $3$ kB per point for the near field and the leaves.
6. **Section 10, step 8 lists the points as M3 builds them**: the weights $h\, \varphi'(t_j)\, S(r_j)$, the scale $1/R(y_i)$, the bare kernel $K(\varphi(s), \varphi(t))$, the curves, the layout and the Toeplitz form.
7. **A paragraph on plan time, with a follow-up for M4.** Planning takes $0.2$ to $1$ ms per output: $50$ s at $n = 10^5$ for Abel's kernel on a Log grid and $100$ s on a Sinh grid, against $13$ and $18$ ms per execute. Most of it goes to the rows in $1/n$ (Section 9.3), which the engine interpolates at 40 digits once per output. M4 interpolates them for all sites at once. The M4 row gains that item and the FMM rates that grow with the distance.
8. **The verdict on item 7, and the lines of Sections 14 and 19** that name criterion 4.

---

### Task 1: Nodes computed once

**Files:**
- Modify: `src/openconv/grids.py`
- Test: `tests/test_grids.py`, `tests/test_trapezoid.py`
- Add to git: `docs/superpowers/plans/2026-09-30-m3-fmm-backend.md`

**Interfaces:**
- Consumes: nothing new.
- Produces, in `openconv.grids`: `Grid.t` and `Grid.r` are `functools.cached_property`: computed on first use, then the same read-only array (`flags.writeable` is `False`) on every access.

**Decisions.**
- The planner reads `grid.t` and `grid.r` for every output, and each read mapped every node again: a `Mapped` grid of 400 nodes called its map 320398 times. At $n = 10^5$, where `"auto"` now takes the FMM, that was most of the plan time. Now each grid maps its nodes once. `cached_property` writes to the instance's `__dict__` directly, so it works on the frozen dataclasses.
- The arrays are read-only, because every caller now shares them: a caller that changed one would change the grid for all.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'`, `Your branch is up to date with 'origin/master'.` and `Already up to date.` (or a fast-forward over Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-09-30-m3-fmm-backend.md` only; then the last commit `8e465db fix(plan): name a declared factor that overflows` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m3-fmm-backend`
Expected: `Switched to a new branch 'm3-fmm-backend'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-09-30-m3-fmm-backend.md
git commit -q -m "docs: add the M3 plan (FMM backend)"
git log --oneline -1
```
Expected: the new commit `docs: add the M3 plan (FMM backend)`.

- [ ] **Step 3: Write the failing tests**

In `tests/test_grids.py`, replace:
```python
    assert grids.Uniform(n=10**11).n == grids.MAX_NODES == 10**11
```
with:
```python
    assert grids.Uniform(n=10**11).n == grids.MAX_NODES == 10**11


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_nodes_are_computed_once_and_read_only(grid):
    assert grid.t is grid.t
    assert grid.r is grid.r
    with pytest.raises(ValueError, match="read-only"):
        grid.t[0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        grid.r[0] = 1.0
```

In `tests/test_trapezoid.py`, replace:
```python
        Sites(kernel, grid, **kwargs)
```
with:
```python
        Sites(kernel, grid, **kwargs)


def test_planning_maps_each_node_a_few_times_only():
    """The grid keeps its nodes, so the rule costs O(n) evaluations of the map, not O(n) per site."""
    mapped = [0]

    def phi(t):
        mapped[0] += np.size(t)
        return np.sinh(t)

    grid = grids.Mapped(phi, np.cosh, np.arcsinh, h=0.01, n=400)
    mapped[0] = 0
    Sites(Kernel(Term(1.0), support="r < y"), grid).rule()
    assert mapped[0] < 20 * grid.n
```

- [ ] **Step 4: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_grids.py tests/test_trapezoid.py`
Expected: `6 failed, 86 passed, 1 deselected`: the five cases of `test_nodes_are_computed_once_and_read_only` fail on `assert array(...) is array(...)`, and `test_planning_maps_each_node_a_few_times_only` with `assert 320398 < (20 * 400)`.

- [ ] **Step 5: Cache the nodes**

In `src/openconv/grids.py`, replace:
```python
from dataclasses import Field, dataclass, field, replace
from typing import Any, ClassVar, Self
```
with:
```python
from dataclasses import Field, dataclass, field, replace
from functools import cached_property
from typing import Any, ClassVar, Self
```

In `src/openconv/grids.py`, replace:
```python
        return np.where(meet, self.dphi(tau), q)


def _real(x: np.ndarray) -> np.ndarray:
```
with:
```python
        return np.where(meet, self.dphi(tau), q)


def _frozen(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x)
    a.flags.writeable = False
    return a


def _real(x: np.ndarray) -> np.ndarray:
```

In `src/openconv/grids.py`, replace:
```python
    @property
    def t(self) -> np.ndarray:
        return self.t0 + self.h * np.arange(self.n)

    @property
    def r(self) -> np.ndarray:
        return self.map.phi(self.t)
```
with:
```python
    @cached_property
    def t(self) -> np.ndarray:
        """The nodes, computed once and read-only, so that planning maps each node a few times only."""
        return _frozen(self.t0 + self.h * np.arange(self.n))

    @cached_property
    def r(self) -> np.ndarray:
        return _frozen(self.map.phi(self.t))
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_grids.py tests/test_trapezoid.py`
Expected: `92 passed, 1 deselected`, in about 30 s.

- [ ] **Step 7: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `704 passed, 31 deselected`, in about 131 s.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/grids.py tests/test_grids.py tests/test_trapezoid.py
git commit -q -m "perf(grids): compute the nodes once, read-only"
git log --oneline -1
```
Expected: `39 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 2: The points that the FMM needs

**Files:**
- Modify: `src/openconv/backends/__init__.py`, `src/openconv/backends/dense.py`, `src/openconv/trapezoid.py`
- Test: `tests/test_dense.py`, `tests/test_trapezoid.py`

**Interfaces:**
- Consumes, from M2b: `Sites.y` (the outputs in $r$) and `Sites.scale` ($1/R(y)$); `Kernel.difference`, `Kernel.homogeneous` (the degree $q$, or `None`), `Kernel.support_of(term)` and `Kernel.terms`; `Term.factors` and `Term.coefficient_at(y, r)`; `Power.point(y)`, `Power.alpha`, `Power.logs` and `Power.odd`; `inside(support, y, r)`; `Map.phi`, `Map.dphi` and `Map.inverse`.
- Produces, in `openconv.backends`:
  - `type Curve = Callable[[np.ndarray], np.ndarray]`: $\tau(s)$, complex, at the targets $s$.
  - `Layout(t0: float, h: float, theta: float)`, frozen: targets at `t0 + (i + theta) h` and sources at `t0 + j h`.
  - `Toeplitz(core: Curve, left: np.ndarray, right: np.ndarray, offsets: tuple[complex, ...])`, frozen: the terms are `left[i] * core((j - i - theta) h) * right[j]`, and `right` is zero where the weights are zero. `offsets` holds $\tau(s) - s$ of each curve, the same at every target.
  - `Points(targets, sources, weights, kernel, left_out, scale=None, curves=(), layout=None, toeplitz=None)`, frozen: the sum of `scale[i] * kernel(targets[i], sources[j]) * weights[j] * f[j]` over all pairs but the left-out ones. `scale=None` means 1.
- Produces, in `openconv.backends.dense`: `terms(points: Points) -> np.ndarray`, every term of the sum as an array of targets by sources, from the Toeplitz form where there is one. `Dense` takes its matrix from it.
- Produces, in `openconv.trapezoid`:
  - `MAX_EXP = math.log(np.finfo(float).max)` and `Sites.theta`.
  - `Sites.kernel_in_t(s, t)`: now the bare $K(\varphi(s), \varphi(t))$.
  - `Sites.curves() -> tuple[Curve, ...]`, `Sites.toeplitz(weights, curves) -> Toeplitz | None` and `Sites.offsets(curves) -> tuple[complex, ...] | None`.
  - `polynomial(p: Power) -> bool`, `curve(m: Map, p: Power, s) -> np.ndarray`, `diagonal(s)`, `difference_core(kernel, u)` and `homogeneous_core(kernel, u)`.
  - `Sites.rule().points` carries the weights $h\, \varphi'(t_j)\, S(r_j)$, the scale, the curves, the layout and the Toeplitz form.

**Decisions.**
- The points carry the bare kernel $K(\varphi(s), \varphi(t))$. The weights take $h\, \varphi'(t)\, S(r)$, with $0$ at the nodes that every output leaves out, and the scale takes $1/R(y)$. So the FMM interpolates the kernel alone, whose rates and resolution do not depend on how fast the map grows, and it applies the factors of each point exactly.
- The curves are where the kernel in $t$ is not smooth: $\tau(s) = \varphi^{-1}(\sigma(\varphi(s)))$ for the point $\sigma$ of each factor that is not a polynomial, complex where the point lies outside the map's range (such as $-y$ on a Log grid, at $t = s + \mathrm{i} \pi$), and $\tau(s) = s$ where a support ends. A factor that is a polynomial in $r$ (no logs, a whole power, odd exactly where the power is odd) is smooth everywhere and adds no curve. The FMM keeps far pairs clear of the curves (Task 3).
- The planner always gives the layout, since its targets and sources are the grid's nodes.
- A Toeplitz form exists where the terms are a function of $t - s$:
  - a difference kernel on a Uniform grid: $c(u) = K(0, u)$, $\ell_i = 1/R(y_i)$;
  - a homogeneous kernel of degree $q$ on a Log grid: $c(u) = e^u K(1, e^u)$, $\ell_i = y_i^{\,q + 1}/R(y_i)$, where $(n + 1) h$ is below `MAX_EXP`, so that $e^u$ is finite.

  In both, $\rho_j = h\, S(r_j)$, and $0$ where the weight is $0$. A form also needs every curve at the same offset $\tau(s) - s$ at every target (curves at infinity drop out), and $\ell_i$ finite and nonzero. Otherwise `toeplitz` is `None`.
- `dense.terms` computes the terms from the Toeplitz form where there is one, as the FMM does. So the dense backend and the FMM sum the same float64 terms.

- [ ] **Step 1: Write the failing tests**

In `tests/test_dense.py`, replace:
```python
from openconv.backends import DENSE_LIMIT, Points, choose
```
with:
```python
from openconv.backends import DENSE_LIMIT, Layout, Points, Toeplitz, choose
```

In `tests/test_dense.py`, replace:
```python
    assert (err.value.target, err.value.source) == (1, 2)


def test_apply_takes_real_complex_and_column_data():
```
with:
```python
    assert (err.value.target, err.value.source) == (1, 2)


def test_scale_multiplies_each_target_row():
    scale = np.array([1.0, -2.0, 0.5])
    expected = scale[:, None] * kernel(S[:, None], T[None, :]) * W
    assert np.array_equal(Dense(Points(S, T, W, kernel, NONE, scale=scale)).matrix, expected)


def test_toeplitz_form_gives_the_values_by_index_difference():
    """With a Toeplitz form the terms are left[i] core((j - i - theta) h) right[j], as the FMM computes them."""

    def unused(_s, _t):
        raise AssertionError("the dense backend evaluates the Toeplitz form")

    n, h, theta = 6, 0.1, 0.25
    i = np.arange(n)
    left, right = np.linspace(1.0, 2.0, n), np.linspace(0.5, 1.5, n)
    toeplitz = Toeplitz(np.cos, left, right, ())
    pts = Points((i + theta) * h, i * h, right, unused, NONE, layout=Layout(0.0, h, theta), toeplitz=toeplitz)
    expected = left[:, None] * np.cos((i[None, :] - i[:, None] - theta) * h) * right
    assert np.array_equal(Dense(pts).matrix, expected)


def test_apply_takes_real_complex_and_column_data():
```

In `tests/test_trapezoid.py`, replace:
```python
import math

import mpmath as mp
```
with:
```python
import math
from dataclasses import replace

import mpmath as mp
```

In `tests/test_trapezoid.py`, replace:
```python
from openconv.backends.dense import Dense
from openconv.forms import Form
from openconv.kernels import Kernel, Term, log, power
```
with:
```python
from openconv.backends import Layout
from openconv.backends.dense import Dense
from openconv.forms import Form
from openconv.kernels import Kernel, Term, builtin, log, power
```

In `tests/test_trapezoid.py`, replace:
```python
    assert mapped[0] < 20 * grid.n
```
with:
```python
    assert mapped[0] < 20 * grid.n


UNIFORM = grids.Uniform(h=0.05, n=40, start=-1.0)
LOG = grids.Log(r0=1e-3, h=0.1, n=40)
DATA, RESULT = Form(power(0.5, at=-3.0)), Form(power(1.0, at=-4.0))
# The points of T do not depend on the order; order 0 plans without solving for weights.


def test_points_split_the_forms_and_phi_prime_off_the_kernel():
    """T holds scale[i] K(y, r) weights[j]: 1/R(y) in scale, h phi'(t) S(r) in the weights, as one sum as before."""
    kernel, grid = builtin.gaussian(0.3), grids.Sinh(r0=0.5, h=0.05, n=30, t0=-0.7)
    pts = Sites(kernel, grid, order=0, theta=0.25, data=DATA, result=RESULT).rule().points
    y, r = grid.map.phi(pts.targets), grid.r
    whole = kernel(y[:, None], r[None, :]) * DATA(r) * grid.map.dphi(grid.t) * grid.h / RESULT(y)[:, None]
    whole[:, pts.weights == 0] = 0.0
    assert pts.scale is not None
    assert np.allclose(pts.scale[:, None] * pts.kernel(pts.targets[:, None], grid.t[None, :]) * pts.weights, whole)
    assert pts.layout == Layout(grid.t0, grid.h, 0.25)


@pytest.mark.parametrize(
    ("kernel", "grid", "data"),
    [
        (builtin.gaussian(0.2), UNIFORM, DATA),
        (builtin.causal_exponential(0.1), UNIFORM, DATA),
        (builtin.riemann_liouville(0.5), UNIFORM, None),  # a data point left of a one-sided power arrives in M4
        (builtin.abel(), LOG, DATA),
        (builtin.erdelyi_kober(0.7), LOG, DATA),
    ],
    ids=["gaussian", "causal", "riemann-liouville", "abel", "erdelyi-kober"],
)
def test_toeplitz_form_holds_the_same_sum(kernel, grid, data):
    pts = Sites(kernel, grid, order=0, theta=0.25, data=data, result=RESULT).rule().points
    assert pts.toeplitz is not None
    general = Dense(replace(pts, toeplitz=None)).matrix
    assert np.allclose(Dense(pts).matrix, general, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    ("kernel", "grid"),
    [
        (builtin.abel(), grids.Sinh(r0=0.5, h=0.05, n=30)),
        (builtin.gaussian(0.2), LOG),
        (builtin.abel(), grids.Uniform(h=0.05, n=40)),
        (Kernel(Term(lambda _, r: r**300.0), homogeneous=300), grids.Log(r0=1e-6, h=0.02, n=50)),
        (Kernel(Term(1.0, power(-0.5, at=0.5)), difference=True), UNIFORM),
    ],
    ids=["sinh-grid", "not-homogeneous", "not-difference", "left-underflows", "point-not-moving-with-y"],
)
def test_no_toeplitz_form_where_the_terms_are_no_function_of_t_minus_s(kernel, grid):
    assert Sites(kernel, grid, order=0).rule().points.toeplitz is None


@pytest.mark.parametrize(
    ("kernel", "grid", "offsets"),
    [
        (builtin.gaussian(0.2), UNIFORM, ()),
        (builtin.causal_exponential(0.1), UNIFORM, (0,)),
        (builtin.riemann_liouville(0.5), UNIFORM, (0, 0)),
        (builtin.abel(), LOG, (0, 1j * math.pi, 0)),
    ],
    ids=["gaussian", "causal", "riemann-liouville", "abel"],
)
def test_toeplitz_offsets_are_where_the_kernel_is_not_smooth(kernel, grid, offsets):
    """The point at 0 of the Abel kernel lies at t = -inf on a log grid, so it is no curve."""
    toeplitz = Sites(kernel, grid, order=0).rule().points.toeplitz
    assert toeplitz is not None
    assert len(toeplitz.offsets) == len(offsets)
    assert np.allclose(toeplitz.offsets, offsets, rtol=0, atol=1e-12)


def test_curves_are_the_points_in_t_of_the_factors_that_are_not_polynomials():
    kernel = Kernel(
        Term(2.0, power(1, at=0), power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)),
        Term(1.0, power(2, at=lambda y: y), power(3, at=0.5, odd=True)),
        support="r > y",
    )
    grid = grids.Sinh(r0=0.5, h=0.05, n=30)
    pts = Sites(kernel, grid, order=0).rule().points
    s = pts.targets
    assert np.allclose(np.array([c(s) for c in pts.curves]), np.array([0 * s, s, -s, s]), rtol=0, atol=1e-12)
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py tests/test_trapezoid.py`
Expected: `2 errors`: collecting each file fails with `ImportError: cannot import name 'Layout' from 'openconv.backends'`.

- [ ] **Step 3: Write the points, the terms and the Toeplitz forms**

In `src/openconv/backends/__init__.py`, replace:
```python
@dataclass(frozen=True)
class Points:
    """The sum of weights[j] kernel(targets[i], sources[j]) f[j] over all pairs but the left-out ones (spec 10)."""
```
with:
```python
type Curve = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Layout:
    """Targets at t0 + (i + theta) h and sources at t0 + j h, for i and j below n: the boxes share one basis."""

    t0: float
    h: float
    theta: float


@dataclass(frozen=True)
class Toeplitz:
    """The same sum as left[i] core((j - i - theta) h) right[j]: shared operators, needs a layout (spec 11)."""

    core: Curve
    left: np.ndarray
    right: np.ndarray  # zero where the weights are zero
    offsets: tuple[complex, ...]  # tau(s) - s of each curve, the same at every target


@dataclass(frozen=True)
class Points:
    """The sum of scale[i] kernel(targets[i], sources[j]) weights[j] f[j] over all pairs but the left-out ones."""
```

In `src/openconv/backends/__init__.py`, replace:
```python
    left_out: tuple[np.ndarray, np.ndarray]  # rows and columns of the pairs left out on sites


def check(name: str, n: int) -> None:
```
with:
```python
    left_out: tuple[np.ndarray, np.ndarray]  # rows and columns of the pairs left out on sites
    scale: np.ndarray | None = None  # None for 1
    curves: tuple[Curve, ...] = ()  # tau(s): where the kernel is not smooth in t, at the targets s
    layout: Layout | None = None
    toeplitz: Toeplitz | None = None


def check(name: str, n: int) -> None:
```

In `src/openconv/backends/dense.py`, replace:
```python
            k = np.asarray(points.kernel(s[:, None], t[None, :]), float) * w
```
with:
```python
            k = terms(points)
```

In `src/openconv/backends/dense.py`, replace:
```python
        return self.matrix @ f
```
with:
```python
        return self.matrix @ f


def terms(points: Points) -> np.ndarray:
    """Every term of the sum, by index difference on a Toeplitz form as the FMM computes them."""
    z, lay = points.toeplitz, points.layout
    if z is not None and lay is not None:
        i = np.arange(len(z.left))
        return z.left[:, None] * np.asarray(z.core((i[None, :] - i[:, None] - lay.theta) * lay.h), float) * z.right
    s, t = np.asarray(points.targets, float), np.asarray(points.sources, float)
    scale = np.ones(s.size) if points.scale is None else np.asarray(points.scale, float)
    return scale[:, None] * np.asarray(points.kernel(s[:, None], t[None, :]), float) * np.asarray(points.weights, float)
```

In `src/openconv/trapezoid.py`, replace:
```python
from fractions import Fraction
from typing import TYPE_CHECKING
```
with:
```python
from fractions import Fraction
from functools import partial
from typing import TYPE_CHECKING
```

In `src/openconv/trapezoid.py`, replace:
```python
from openconv.backends import Points
from openconv.forms import Form
```
with:
```python
from openconv.backends import Curve, Layout, Points, Toeplitz
from openconv.forms import Form
from openconv.grids import Log, Uniform
```

In `src/openconv/trapezoid.py`, replace:
```python
    from openconv.grids import Grid

EPS = 10 * np.finfo(float).eps
```
with:
```python
    from openconv.grids import Grid, Map

EPS = 10 * np.finfo(float).eps
MAX_EXP = math.log(np.finfo(float).max)  # e^u is finite below this
```

In `src/openconv/trapezoid.py`, replace:
```python
        self.kernel, self.grid, self.order = kernel, grid, order
        self.shift, self.lattice = exact_shift(theta)
```
with:
```python
        self.kernel, self.grid, self.order = kernel, grid, order
        self.theta = theta
        self.shift, self.lattice = exact_shift(theta)
```

In `src/openconv/trapezoid.py`, replace:
```python
        """The kernel in t, with the data form, phi' and 1/R (spec 10, step 8)."""
        phi = self.grid.map.phi
        y, r = phi(s), phi(t)
        return self.kernel(y, r) * self.data(r) * self.grid.map.dphi(t) / self.result(y)
```
with:
```python
        """The kernel at the points of s and t (spec 10, step 8); h, phi' and the forms are in the weights and scale."""
        phi = self.grid.map.phi
        return self.kernel(phi(s), phi(t))

    def curves(self) -> tuple[Curve, ...]:
        """tau(s) of each factor of the kernel that is no polynomial, and s itself where a support ends at y."""
        m = self.grid.map
        powers = dict.fromkeys(p for term in self.kernel.terms for p in term.factors if not polynomial(p))
        out: list[Curve] = [partial(curve, m, p) for p in powers]
        if any(self.kernel.support_of(term) != "all" for term in self.kernel.terms):
            out.append(diagonal)
        return tuple(out)

    def toeplitz(self, weights: np.ndarray, curves: tuple[Curve, ...]) -> Toeplitz | None:
        """The terms as a function of t - s: difference kernels on a uniform grid, homogeneous ones on a log grid."""
        grid, kernel, q = self.grid, self.kernel, self.kernel.homogeneous
        if isinstance(grid, Uniform) and kernel.difference:
            left, core = self.scale, partial(difference_core, kernel)
        elif isinstance(grid, Log) and q is not None and (grid.n + 1) * grid.h < MAX_EXP:
            with np.errstate(all="ignore"):
                left = self.y ** (q + 1) * self.scale
            core = partial(homogeneous_core, kernel)
        else:
            return None
        offsets = self.offsets(curves)
        if offsets is None or not np.all(np.isfinite(left) & (left != 0)):
            return None
        right = np.where(weights == 0, 0.0, grid.h * self.data(grid.r))
        return Toeplitz(core, left, right, offsets)

    def offsets(self, curves: tuple[Curve, ...]) -> tuple[complex, ...] | None:
        """tau(s) - s of each curve if it is one number at every output, else None; curves at infinity drop out."""
        s = self.targets
        tolerance = 1e-9 * max(self.grid.h, float(np.abs(s).max()))
        out = []
        for tau in curves:
            u = tau(s) - s
            finite = np.isfinite(u)
            if not finite.any():
                continue
            if not finite.all() or np.abs(u - u[0]).max() > tolerance:
                return None
            out.append(complex(u[0]))
        return tuple(out)
```

In `src/openconv/trapezoid.py`, replace:
```python
        weights = np.full(n, h)
        weights[sorted(everywhere)] = 0.0
        pairs = np.array([(i, j) for i, left in enumerate(self.left) for j in sorted(left - everywhere)], int)
        pairs = pairs.reshape(-1, 2)
        points = Points(self.targets, grid.t, weights, self.kernel_in_t, (pairs[:, 0], pairs[:, 1]))
        return Rule(points, corrections.tocsr())
```
with:
```python
        with np.errstate(all="ignore"):
            weights = h * grid.map.dphi(grid.t) * self.data(grid.r)
        weights[sorted(everywhere)] = 0.0
        pairs = np.array([(i, j) for i, left in enumerate(self.left) for j in sorted(left - everywhere)], int)
        pairs = pairs.reshape(-1, 2)
        curves = self.curves()
        points = Points(
            self.targets,
            grid.t,
            weights,
            self.kernel_in_t,
            (pairs[:, 0], pairs[:, 1]),
            scale=self.scale,
            curves=curves,
            layout=Layout(grid.t0, h, self.theta),
            toeplitz=self.toeplitz(weights, curves),
        )
        return Rule(points, corrections.tocsr())


def polynomial(p: Power) -> bool:
    """Whether a factor is a polynomial in r, smooth everywhere: no logs, an integer power, odd with odd powers."""
    return p.logs == 0 and p.alpha >= 0 and float(p.alpha).is_integer() and (int(p.alpha) % 2 == 1) == p.odd


def curve(m: Map, p: Power, s: np.ndarray) -> np.ndarray:
    """tau(s): the point of the factor p in t, at the targets s."""
    with np.errstate(all="ignore"):
        return np.asarray(m.inverse(p.point(m.phi(np.real(s)))), complex)


def diagonal(s: np.ndarray) -> np.ndarray:
    """tau(s) = s, where a support ends."""
    return np.asarray(s, complex)


def difference_core(kernel: Kernel, u: np.ndarray) -> np.ndarray:
    """K(0, u): a difference kernel at t - s = u on a uniform grid."""
    return kernel(np.zeros(np.shape(u)), np.asarray(u, float))


def homogeneous_core(kernel: Kernel, u: np.ndarray) -> np.ndarray:
    """e^u K(1, e^u): a homogeneous kernel times phi'(t) / y^(q + 1) at t - s = u on a log grid."""
    e = np.exp(np.asarray(u, float))
    return e * kernel(np.ones(np.shape(u)), e)
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py tests/test_trapezoid.py`
Expected: `60 passed, 1 deselected`, in about 30 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `722 passed, 31 deselected`, in about 135 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/backends/__init__.py src/openconv/backends/dense.py src/openconv/trapezoid.py tests/test_dense.py tests/test_trapezoid.py
git commit -q -m "feat(backends): split the points into kernel, scale and weights, with curves and a Toeplitz form"
git log --oneline -1
```
Expected: `39 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 3: The tree and the pairs of boxes

**Files:**
- Create: `src/openconv/backends/fmm.py`
- Test: `tests/test_fmm.py`

**Interfaces:**
- Consumes: `Points`, `Layout` and `Curve` (Task 2).
- Produces, in `openconv.backends.fmm`:
  - The constants `MACHINE` ($u$), `RHO = 3.7`, `LIMIT = 20.0`, `SAMPLES = 33`, `CHUNK = 4096`, and the codes `SPLIT, FAR, DROP = 0, 1, 2`; `type Pairs = tuple[np.ndarray, np.ndarray]`.
  - `order(eps: float) -> int`.
  - `Chebyshev(p)`, with `nodes`, `bary`, `coefficients` (values at the nodes to Chebyshev coefficients), `children` (the parent's polynomials at the nodes of the left and right child) and `basis(x)` (the $p$ Lagrange polynomials at `x`, on a new last axis).
  - `Tree(depth, start, width, target_boxes, source_boxes, size)`, frozen, with `w(level)` and `centre(level, boxes)`; `size` is the steps per leaf on a layout, else `None`. `tree(points, p) -> Tree`.
  - `General(points, tree)`: the kernel on pairs of boxes, with `at(level, pairs, x, y)`, `line(side, u)`, `clear(level, a, b)` and `condition(level, a, b)`.
  - `bernstein(z)`, `rates(kernel, tree) -> tuple[float, float]` (left, then right), `noise(k, condition)` and `resolved(chebyshev, m, floor)`.
  - `Far(a, b, rate, op, ops)`, frozen: the far pairs of one level with the index of their rate and operator, and the operators.
  - `FMM(points, eps)`, with `p`, `eps`, `chebyshev`, `tree`, `kernel`, `rates` (the distinct rates, sorted), `sides` (the index of the left and right rate in `rates`), `far` (a `Far` per level) and `near` (the near pairs of leaves); and the methods `traverse(left_out)`, `admit(level, a, b, held)` and `batch(level, pairs, lam, usable)`.

**Decisions.**
- `order(eps)` is $\max(4, \lfloor 1 - 0.55 \ln(2 \varepsilon) \rfloor)$, as in openAbel: $19$ at the default $10u$, $20$ at $u$, $10$ at $10^{-8}$.
- The tree has the depth $\lfloor \log_2 (N/p) \rfloor$. On a layout every leaf holds $\lceil N / 2^{\text{depth}} \rceil$ steps, and the root starts $(1 - \theta)/2$ steps before $t_0$. So every point sits at the same place in its leaf in every leaf, and the last leaves are padded beyond the grid. Off a layout the root spans the targets and sources, widened by $10^{-9}$ of the span.
- The rates: one per side, from $\log \lvert K \rvert$ along $t = s + u$, with $s$ the outermost target on the other side. A line is fitted at 16 points over the far half of the range where the kernel is finite and nonzero, up to the root width. The rate is minus its slope where the line is within $1$ of every sample, and $0$ elsewhere, clipped to $\pm 2 \cdot$ `LIMIT` over the leaf width. The spec lists exact rates for built-ins and asymptotic powers for homogeneous kernels; the fit finds those exponential rates too, so one path serves every kernel (see Spec changes for review).
- A pair of boxes is sorted in this order:
  1. It holds a left-out pair: `SPLIT`.
  2. A curve, for $s$ over box $a$ widened by $w/2$, comes inside the Bernstein ellipse of parameter `RHO` around box $b$: `SPLIT`.
  3. The kernel at the $p \times p$ nodes is not finite: `SPLIT`.
  4. The kernel is zero at the nodes and on a $3 \times 3$ grid over the pair, edges included: `DROP`. So pairs where the kernel underflows drop out before the shift limit splits them.
  5. The shift is not usable, $\lvert \lambda \rvert w / 2 >$ `LIMIT`, or the pair is a box with itself and the two sides have different rates: `SPLIT`.
  6. The shifted kernel is resolved: `FAR`. Otherwise `SPLIT`, and at the leaves a split pair is near.
- Resolved means that the last two Chebyshev coefficients in each variable are at most the floor times the smallest row of samples, where a row of one sign counts its least entry. So each target is resolved relative to its own kernel values, not to the pair's largest. This is what holds the tails to criterion 4.
- The floor is the largest of $\varepsilon$, $4u$ and the float64 noise of the samples. Samples of one sign whose logarithms spread over $S$ carry the noise $(c S + 1)\, u$, where $c$ is the size of the coordinates in box widths (`condition`). Below that floor no split helps (check T).
- `admit` sorts the far pairs by rate, target box and source box, and works on `CHUNK` pairs at a time, which bounds the samples to `CHUNK` times $p^2$ values.

- [ ] **Step 1: Write the failing tests**

`tests/test_fmm.py`:
```python
"""The FMM backend (spec Section 11): far and near pairs of boxes, and the sum against the dense backend."""

import numpy as np
import pytest

from openconv.backends import Layout, Points
from openconv.backends.fmm import FMM, order

MACHINE = float(np.finfo(float).eps)
EPS = 10 * MACHINE
NONE = (np.array([], int), np.array([], int))


def gauss(width):
    def kernel(s, t):
        return np.exp(-((t - s) ** 2) / (2 * width**2))

    return kernel


def random_points(kernel, n=3000, seed=0, left_out=NONE, **fields):
    """Non-uniform sources on [0, 1], targets on [-0.2, 1.1] (some outside the sources), random weights."""
    rng = np.random.default_rng(seed)
    sources = np.sort(rng.random(n) ** 2)
    targets = np.sort(rng.uniform(-0.2, 1.1, n + 7))
    return Points(targets, sources, rng.uniform(0.5, 1.5, n) / n, kernel, left_out, **fields)


def leaf_cover(fmm):
    """How many far and near pairs cover each pair of leaves."""
    depth = fmm.tree.depth
    cover = np.zeros((2**depth, 2**depth), int)
    for level, far in enumerate(fmm.far):
        m = 2 ** (depth - level)
        for a, b in zip(far.a, far.b, strict=True):
            cover[a * m : (a + 1) * m, b * m : (b + 1) * m] += 1
    a, b = fmm.near
    np.add.at(cover, (a, b), 1)
    return cover


@pytest.mark.parametrize(("eps", "p"), [(EPS, 19), (MACHINE, 20), (1e-8, 10), (1e-2, 4)])
def test_order_follows_eps(eps, p):
    assert order(eps) == p


def test_far_and_near_pairs_cover_every_pair_of_leaves_once():
    fmm = FMM(random_points(gauss(0.3)), EPS)
    tree = fmm.tree
    targets = np.bincount(tree.target_boxes, minlength=2**tree.depth) > 0
    sources = np.bincount(tree.source_boxes, minlength=2**tree.depth) > 0
    cover = leaf_cover(fmm)
    assert np.all(cover[np.ix_(targets, sources)] == 1)
    assert sum(len(far.a) for far in fmm.far) > 0


def test_pairs_that_hold_a_left_out_pair_stay_near():
    rng = np.random.default_rng(1)
    rows, cols = rng.integers(0, 3007, 50), rng.integers(0, 3000, 50)
    fmm = FMM(random_points(gauss(0.3), left_out=(rows, cols)), EPS)
    tree = fmm.tree
    leaves = set(zip(*fmm.near, strict=True))
    for i, j in zip(rows, cols, strict=True):
        assert (tree.target_boxes[i], tree.source_boxes[j]) in leaves


def test_pairs_where_the_kernel_is_zero_drop_out():
    """A causal kernel is zero for t > s: no far pair lies above the diagonal, and near pairs touch it."""
    n, h = 4000, 1 / 4000

    def causal(s, t):
        with np.errstate(over="ignore"):
            return np.where(t < s, np.exp((t - s) / 0.01), 0.0)

    i = np.arange(n)
    pts = Points(i * h, i * h, np.full(n, h), causal, NONE, curves=(lambda s: s + 0j,), layout=Layout(0.0, h, 0.0))
    fmm = FMM(pts, EPS)
    assert all(np.all(far.b < far.a) for far in fmm.far)
    a, b = fmm.near
    assert np.all(b <= a + 1)
    assert len(a) <= 3 * 2**fmm.tree.depth


def test_pairs_where_the_kernel_underflows_drop_out_before_the_shift_limit():
    """A rate of 1e4 is too steep to shift above the leaves, but pairs far apart underflow and need no split."""
    n, h = 4000, 1 / 4000
    calls = []

    def steep(s, t):
        calls.append(np.broadcast(s, t).size)
        with np.errstate(over="ignore"):
            return np.where(t < s, np.exp((t - s) / 1e-4), 0.0)

    i = np.arange(n)
    FMM(Points(i * h, i * h, np.full(n, h), steep, NONE, curves=(lambda s: s + 0j,), layout=Layout(0.0, h, 0.0)), EPS)
    assert sum(calls) < 20 * n * order(EPS)


def test_far_pairs_keep_clear_of_the_curves():
    """The declared curve t = s + 0.3 decides, even on a smooth kernel: widened by w / 2, far boxes miss it."""
    fmm = FMM(random_points(gauss(0.3), curves=(lambda s: s + 0.3 + 0j,)), EPS)
    tree = fmm.tree
    for level, far in enumerate(fmm.far):
        w = tree.w(level)
        ca, cb = tree.centre(level, far.a), tree.centre(level, far.b)
        assert np.all((ca + w + 0.3 < cb - w / 2) | (ca - w + 0.3 > cb + w / 2))
    assert sum(len(far.a) for far in fmm.far) > 0
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py`
Expected: `1 error`: collecting `tests/test_fmm.py` fails with `ModuleNotFoundError: No module named 'openconv.backends.fmm'`.

- [ ] **Step 3: Write the tree, the rates and the admissibility**

`src/openconv/backends/fmm.py`:
```python
"""The FMM backend (spec Section 11): Chebyshev interpolation with an exponential shift, on a tree in t."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from openconv.backends import Curve, Points

MACHINE = float(np.finfo(float).eps)
RHO = 3.7  # a curve keeps outside the Bernstein ellipse of this parameter around a far source box
LIMIT = 20.0  # |rate| w / 2 at most on a far pair, so that the shifts stay well inside float64
SAMPLES = 33  # samples of s over the target box widened by w / 2, for the curves
CHUNK = 4096  # pairs of boxes per batch, to bound the memory of the samples
SPLIT, FAR, DROP = 0, 1, 2

type Pairs = tuple[np.ndarray, np.ndarray]  # target and source boxes, or rows and columns


def order(eps: float) -> int:
    """Chebyshev nodes per box for a relative error eps, as in openAbel."""
    return max(4, int(-0.55 * math.log(2 * eps) + 1))


class Chebyshev:
    """Interpolation at the p Chebyshev nodes of the first kind on [-1, 1]."""

    def __init__(self, p: int) -> None:
        k = np.arange(p)
        angles = (2 * k + 1) * np.pi / (2 * p)
        self.p = p
        self.nodes = np.cos(angles)
        self.bary = (-1.0) ** k * np.sin(angles)
        c = 2 / p * np.cos(np.outer(k, angles))
        c[0] /= 2
        self.coefficients = c  # values at the nodes to the coefficients of T_0 to T_(p-1)
        # children[c][l, k]: polynomial l of the parent at node k of child c, the left child first
        self.children = (self.basis((self.nodes - 1) / 2).T, self.basis((self.nodes + 1) / 2).T)

    def basis(self, x: np.ndarray) -> np.ndarray:
        """The p Lagrange polynomials at x, on a new last axis."""
        d = np.asarray(x, float)[..., None] - self.nodes
        exact = d == 0
        with np.errstate(divide="ignore", invalid="ignore"):
            q = self.bary / d
            out = q / q.sum(-1, keepdims=True)
        hit = exact.any(-1)
        out[hit] = exact[hit]
        return out


@dataclass(frozen=True)
class Tree:
    """Boxes of equal width in t, halved from the root at level 0 down to the leaves at depth."""

    depth: int
    start: float
    width: float
    target_boxes: np.ndarray  # the leaf of each target
    source_boxes: np.ndarray
    size: int | None  # on a layout, the leaf of point k is k // size

    def w(self, level: int) -> float:
        return self.width / 2**level

    def centre(self, level: int, boxes: np.ndarray) -> np.ndarray:
        return self.start + (np.asarray(boxes) + 0.5) * self.w(level)


def tree(points: Points, p: int) -> Tree:
    """About p points per leaf; on a layout the leaves hold whole steps, so that they share their pattern of points."""
    s, t = np.asarray(points.targets, float), np.asarray(points.sources, float)
    n = max(s.size, t.size)
    depth = int(math.log2(n / p)) if n > p else 0
    lay = points.layout
    if lay is not None:
        size = -(-n // 2**depth)
        k = np.arange(n) // size
        return Tree(depth, lay.t0 - (1 - lay.theta) / 2 * lay.h, 2**depth * size * lay.h, k, k, size)
    lo, hi = min(s.min(), t.min()), max(s.max(), t.max())
    span = hi - lo if hi > lo else 1.0
    start, width = lo - 1e-9 * span, span * (1 + 2e-9)
    leaf = width / 2**depth
    return Tree(depth, start, width, _boxes(s, start, leaf, depth), _boxes(t, start, leaf, depth), None)


def _boxes(x: np.ndarray, start: float, leaf: float, depth: int) -> np.ndarray:
    return np.clip(((x - start) // leaf).astype(int), 0, 2**depth - 1)


class General:
    """The kernel on pairs of boxes, from its values at points."""

    def __init__(self, points: Points, tree: Tree) -> None:
        self.kernel = points.kernel
        self.curves: tuple[Curve, ...] = points.curves
        self.targets = np.asarray(points.targets, float)
        self.tree = tree

    def at(self, level: int, pairs: Pairs, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The kernel at s = centre(a) + x and t = centre(b) + y, over the pairs (a, b) on the first axis."""
        a, b = pairs
        s = self.tree.centre(level, a)[:, None, None] + x[:, None]
        t = self.tree.centre(level, b)[:, None, None] + y
        return np.broadcast_to(np.asarray(self.kernel(s, t), float), (len(a), len(x), len(y)))

    def line(self, side: int, u: np.ndarray) -> np.ndarray:
        """The kernel at t = s + u, from the outermost target on the other side."""
        s = self.targets.max() if side < 0 else self.targets.min()
        return np.broadcast_to(np.asarray(self.kernel(np.full_like(u, s), s + u), float), u.shape)

    def clear(self, level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Whether every curve keeps outside the ellipse RHO around box b, for s over box a widened by w / 2."""
        w = self.tree.w(level)
        s = self.tree.centre(level, a)[:, None] + np.linspace(-1, 1, SAMPLES) * w
        cb = self.tree.centre(level, b)[:, None]
        ok = np.ones(len(a), bool)
        for tau in self.curves:
            with np.errstate(all="ignore"):
                z = (np.asarray(tau(s), complex) - cb) / (w / 2)
            finite = np.isfinite(z)
            ok &= np.where(finite, bernstein(np.where(finite, z, 0)), np.inf).min(1) >= RHO
        return ok

    def condition(self, level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The size of the coordinates, in box widths: the kernel's condition number is this times its log spread."""
        w = self.tree.w(level)
        return (np.maximum(np.abs(self.tree.centre(level, a)), np.abs(self.tree.centre(level, b))) + w) / w


def bernstein(z: np.ndarray) -> np.ndarray:
    """The parameter of the Bernstein ellipse around [-1, 1] through z."""
    return np.abs(z + np.sqrt(z - 1) * np.sqrt(z + 1))


def rates(kernel: General, tree: Tree) -> tuple[float, float]:
    """The rate of decay in t on each side, left (t < s) first, from a line fit of log |K| far out."""
    out = []
    bound = 2 * LIMIT / tree.w(tree.depth)
    for side in (-1, 1):
        u = side * tree.width * np.linspace(1 / 256, 1, 256)
        with np.errstate(all="ignore"):
            v = kernel.line(side, u)
        ok = np.flatnonzero(np.isfinite(v) & (v != 0))
        rate = 0.0
        if len(ok):
            x = abs(u[ok[-1]]) * side * np.linspace(0.5, 1, 16)
            with np.errstate(all="ignore"):
                y = np.log(np.abs(kernel.line(side, x)))
            if np.all(np.isfinite(y)):
                fit = np.polynomial.polynomial.polyfit(x, y, 1)
                if np.max(np.abs(np.polynomial.polynomial.polyval(x, fit) - y)) <= 1:
                    rate = -fit[1]
        out.append(float(np.clip(rate, -bound, bound)))
    return out[0], out[1]


def noise(k: np.ndarray, condition: np.ndarray) -> np.ndarray:
    """The float64 noise of samples of one sign, relative to their size; samples with zeros or both signs get none."""
    one = np.all(k > 0, axis=(1, 2)) | np.all(k < 0, axis=(1, 2))
    with np.errstate(divide="ignore"):
        log = np.log(np.abs(k))
    spread = np.where(one, log.max(axis=(1, 2)) - log.min(axis=(1, 2)), 0.0)
    return np.where(one, (condition * spread + 1) * MACHINE, 0.0)


def resolved(chebyshev: Chebyshev, m: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """Whether the last Chebyshev coefficients of m fall below floor times its smallest row, rows of one sign by their least entry."""
    c = chebyshev.coefficients @ m @ chebyshev.coefficients.T
    tail = np.maximum(np.abs(c[:, -2:]).max(axis=(1, 2)), np.abs(c[:, :, -2:]).max(axis=(1, 2)))
    a = np.abs(m)
    one = np.all(m > 0, axis=2) | np.all(m < 0, axis=2)
    size = np.where(one, a.min(2), a.max(2)).min(1)
    return (tail <= floor * size) & (size > 0)


@dataclass(frozen=True)
class Far:
    """The far pairs of one level: target box a, source box b, and the index of the rate and operator of each."""

    a: np.ndarray
    b: np.ndarray
    rate: np.ndarray
    op: np.ndarray
    ops: np.ndarray  # (k, p, p): the shifted kernel at the nodes of the target box (rows) and the source box


class FMM:
    """T by the FMM, set up once; apply changes no state, so that one plan can run in several threads."""

    def __init__(self, points: Points, eps: float) -> None:
        self.p = order(eps)
        self.eps = eps
        self.chebyshev = Chebyshev(self.p)
        self.tree = tree(points, self.p)
        self.kernel = General(points, self.tree)
        left, right = rates(self.kernel, self.tree)
        self.rates = tuple(sorted({left, right}))
        self.sides = (self.rates.index(left), self.rates.index(right))
        self.far, self.near = self.traverse(points.left_out)

    def traverse(self, left_out: Pairs) -> tuple[list[Far], Pairs]:
        """The far pairs of each level, and the near pairs of leaves; pairs that hold a left-out pair split."""
        tree = self.tree
        rows, cols = (np.asarray(x, int) for x in left_out)
        a, b = np.zeros(1, int), np.zeros(1, int)
        far = []
        for level in range(tree.depth + 1):
            shift = tree.depth - level
            targets = np.bincount(tree.target_boxes >> shift, minlength=2**level) > 0
            sources = np.bincount(tree.source_boxes >> shift, minlength=2**level) > 0
            keep = targets[a] & sources[b]
            a, b = a[keep], b[keep]
            held = _key(level, tree.target_boxes[rows] >> shift, tree.source_boxes[cols] >> shift)
            code, level_far = self.admit(level, a, b, np.isin(_key(level, a, b), held))
            far.append(level_far)
            a, b = a[code == SPLIT], b[code == SPLIT]
            if level < tree.depth:
                a = (2 * a[:, None] + np.array([0, 0, 1, 1])).ravel()
                b = (2 * b[:, None] + np.array([0, 1, 0, 1])).ravel()
        return far, (a, b)

    def admit(self, level: int, a: np.ndarray, b: np.ndarray, held: np.ndarray) -> tuple[np.ndarray, Far]:
        """SPLIT, FAR or DROP for each pair, and the far ones with their operators."""
        rate = np.where(b >= a, self.sides[1], self.sides[0])
        lam = np.asarray(self.rates)[rate]
        usable = ~((a == b) & (self.sides[0] != self.sides[1])) & (np.abs(lam) * self.tree.w(level) / 2 <= LIMIT)
        code = np.full(len(a), SPLIT)
        ops = [np.zeros((0, self.p, self.p))]
        todo = np.flatnonzero(~held)
        for lo in range(0, len(todo), CHUNK):
            j = todo[lo : lo + CHUNK]
            code[j], m = self.batch(level, (a[j], b[j]), lam[j], usable[j])
            ops.append(m)
        f = code == FAR
        return code, Far(a[f], b[f], rate[f], np.arange(f.sum()), np.concatenate(ops))

    def batch(self, level: int, pairs: Pairs, lam: np.ndarray, usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Codes of a batch of pairs, and the operators of the far ones in order."""
        a, b = pairs
        code = np.full(len(a), SPLIT)
        clear = np.flatnonzero(self.kernel.clear(level, a, b))
        a, b, lam, usable = a[clear], b[clear], lam[clear], usable[clear]
        x = self.tree.w(level) / 2 * self.chebyshev.nodes
        with np.errstate(all="ignore"):
            k = self.kernel.at(level, (a, b), x, x)
        finite = np.isfinite(k).all(axis=(1, 2))
        zero = finite & (k == 0).all(axis=(1, 2))
        edges = self.tree.w(level) / 2 * np.array([-1.0, 0.0, 1.0])
        with np.errstate(all="ignore"):
            flat = (self.kernel.at(level, (a[zero], b[zero]), edges, edges) == 0).all(axis=(1, 2))
        code[clear[zero][flat]] = DROP
        good = finite & ~zero & usable
        k = k[good]
        m = k * np.exp(lam[good, None, None] * (x[None, :] - x[:, None]))
        floor = np.maximum(max(self.eps, 4 * MACHINE), noise(k, self.kernel.condition(level, a[good], b[good])))
        far = resolved(self.chebyshev, m, floor)
        code[clear[good][far]] = FAR
        return code, m[far]


def _key(level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.astype(np.int64) * 2**level + b
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py`
Expected: `9 passed`, in under 1 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `731 passed, 31 deselected`, in about 130 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/backends/fmm.py tests/test_fmm.py
git commit -q -m "feat(fmm): sort the pairs of boxes into far, near and dropped"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 4: The far and near fields

**Files:**
- Modify: `src/openconv/backends/fmm.py`
- Test: `tests/test_fmm.py`

**Interfaces:**
- Consumes: `FMM`, `Tree`, `Chebyshev` and `Far` (Task 3); `NotFiniteError(target, source)` from `openconv.backends.dense` (M2b) and `terms(points)` (Task 2), which the tests use as the reference.
- Produces, in `openconv.backends.fmm`:
  - `FMM.apply(f: np.ndarray) -> np.ndarray` for `f` of shape `(n,)` or `(n, m)`, real or complex, and `FMM.far_field(r, lam, g)`.
  - The attributes `FMM.left` (the scale), `FMM.right` (the weights), `FMM.close` (the near field), `FMM.leaves`, `FMM.groups` (per level and rate) and `FMM.top` (per rate, the coarsest level with far pairs).
  - `FMM(points, eps)` raises `NotFiniteError` at the first pair, by row and then column, where a term that the sum keeps is not finite: the pair that `Dense` names.
  - `type Pair = tuple[int, int]`; `Group(boxes, starts, b, ops)` with `add(loc, mu)`; `_group(far, r) -> list[Group]`.
  - `Slots(layout, tree, chebyshev, rates)` and `Scattered(points, tree, chebyshev, rates)`, both with `moments(r, g)` and `values(r, loc)`; `_pad(g, leaves, size)`.
  - `Blocks(boxes, starts, b, values, leaves)` and `blocks(points, tree, near) -> tuple[Blocks, Pair | None]`; `Sparse(matrix)` and `scattered(points, tree, near) -> tuple[Sparse, Pair | None]`; both near fields have `apply(g)`. `_first(rows, cols)` and `_outer(left, right, points)` give the first bad pair or `None`.

**Decisions.**
- `apply` computes $g = \rho f$, adds the near field and the far field of each rate, and multiplies by $\ell$. Complex `f` goes in as real and imaginary columns, since the operators are real, and the result takes the shape of `f`.
- The far field of one rate: moments at the leaves (points to nodes, times $e^{-\lambda (t - \text{centre})}$), up the tree through the children's polynomials times $e^{\pm \lambda w/4}$, across the far pairs, down the tree, and to the targets times $e^{\lambda (s - \text{centre})}$. It starts at the coarsest level that has far pairs of that rate. `Group` adds the operators of all far pairs of one level and rate with one batched product and a sum per target box.
- On a layout the leaves share their pattern of points, so one matrix per rate maps every leaf (`Slots`). Off a layout a sparse matrix per rate maps the points to the nodes of their leaves (`Scattered`).
- The near field is a dense block per near pair of leaves on a layout (`Blocks`), with zeros at the padding, at zero weights and at left-out pairs. Off a layout it is a sparse matrix (`Sparse`), built `CHUNK` pairs of leaves at a time.
- A term that is not finite: the near field reports the first one that the sum keeps, and `_outer` the first kept pair whose scale or weight is not finite. `FMM` raises at the least of these. A kernel that is not finite at a point inside a pair is not resolved there, so the pair splits down to a near pair of leaves, where the near field finds it. A single bad value that the samples do not see is not found; there the FMM relies on the kernel's smoothness away from its declared points, as the rule does.
- `test_pairs_where_the_kernel_underflows_drop_out_before_the_shift_limit` now compares 8000 steps with 4000. The traversal alone grows faster there (3.6 times), since the deeper tree has more levels where pairs split before they underflow. From $n = 64000$ on it takes about 314 kernel values per point, so it is linear. The near field, linear too, brings the ratio below 2.5.

- [ ] **Step 1: Write the failing tests**

In `tests/test_fmm.py`, replace:
```python
from openconv.backends import Layout, Points
from openconv.backends.fmm import FMM, order
```
with:
```python
from openconv.backends import Layout, Points
from openconv.backends.dense import Dense, NotFiniteError, terms
from openconv.backends.fmm import FMM, order
```

In `tests/test_fmm.py`, replace:
```python
def test_pairs_where_the_kernel_underflows_drop_out_before_the_shift_limit():
    """A rate of 1e4 is too steep to shift above the leaves, but pairs far apart underflow and need no split."""
    n, h = 4000, 1 / 4000
    calls = []
```
with:
```python
def evaluations(n):
    """Kernel values the FMM takes for a rate of 1e4 on n steps: too steep to shift above the leaves."""
    h, calls = 1 / n, []
```

In `tests/test_fmm.py`, replace:
```python
    assert sum(calls) < 20 * n * order(EPS)
```
with:
```python
    return sum(calls)


def test_pairs_where_the_kernel_underflows_drop_out_before_the_shift_limit():
    """Pairs far apart underflow and need no split, so the work grows like n, not n^2."""
    assert evaluations(8000) < 2.5 * evaluations(4000)
```

In `tests/test_fmm.py`, replace:
```python
        assert np.all((ca + w + 0.3 < cb - w / 2) | (ca - w + 0.3 > cb + w / 2))
    assert sum(len(far.a) for far in fmm.far) > 0
```
with:
```python
        assert np.all((ca + w + 0.3 < cb - w / 2) | (ca - w + 0.3 > cb + w / 2))
    assert sum(len(far.a) for far in fmm.far) > 0


def allowed(points, f, eps):
    """Criterion 4 per output: 10 eps sum |K f| + 10 u sum kappa |K f|, kappa = 1 + |x d log K / dx| by differences."""
    keep = np.ones((len(points.targets), len(points.sources)), bool)
    keep[:, np.asarray(points.weights) == 0] = False
    keep[points.left_out] = False
    delta = 1e-6
    with np.errstate(all="ignore"):
        k = np.abs(terms(points))
        z, lay = points.toeplitz, points.layout
        if z is not None and lay is not None:
            i = np.arange(len(z.left))
            u = (i[None, :] - i[:, None] - lay.theta) * lay.h
            d = np.abs(z.core(u * (1 + delta)) - z.core(u * (1 - delta)))
            outer = np.abs(z.left)[:, None] * np.abs(z.right)
        else:
            s, t = points.targets[:, None], points.sources[None, :]
            d = np.abs(points.kernel(s * (1 + delta), t) - points.kernel(s * (1 - delta), t))
            d += np.abs(points.kernel(s, t * (1 + delta)) - points.kernel(s, t * (1 - delta)))
            scale = np.ones(len(points.targets)) if points.scale is None else np.abs(points.scale)
            outer = scale[:, None] * np.abs(points.weights)
        kappa = k + outer * d / (2 * delta)
    k, kappa = np.where(keep, k, 0.0), np.where(keep & np.isfinite(kappa), kappa, 0.0)
    return 10 * eps * (k @ np.abs(f)) + 10 * MACHINE * (kappa @ np.abs(f))


def assert_close(points, fmm, f, eps=EPS):
    error = np.abs(fmm.apply(f) - Dense(points).apply(f))
    assert np.all(error <= allowed(points, f, eps))


def data(n, seed=0):
    """Random data of both signs, a block and a spike, as columns."""
    rng = np.random.default_rng(seed)
    j = np.arange(n)
    return np.stack([rng.standard_normal(n), (j > n // 2).astype(float), (j == n // 3).astype(float)], axis=1)


def power(s, t):
    with np.errstate(divide="ignore"):
        return np.abs(t - s - 0.3) ** -0.5


def exponential(s, t):
    return np.exp(-np.abs(t - s) / 0.02)


@pytest.mark.parametrize(
    ("kernel", "curves"),
    [
        (gauss(0.3), ()),
        (gauss(0.01), ()),
        (power, (lambda s: s + 0.3 + 0j,)),
        (exponential, (lambda s: s + 0j,)),
    ],
    ids=["wide", "narrow", "singular", "exponential"],
)
def test_fmm_matches_dense_per_output_on_random_points(kernel, curves):
    rng = np.random.default_rng(2)
    left_out = (rng.integers(0, 3007, 50), rng.integers(0, 3000, 50))
    points = random_points(kernel, left_out=left_out, curves=curves)
    assert_close(points, FMM(points, EPS), data(3000))


def test_fmm_matches_dense_per_output_on_a_layout():
    n, h = 3000, 1 / 3000
    i = np.arange(n)
    rng = np.random.default_rng(3)
    weights = np.where(rng.random(n) < 0.1, 0.0, h)
    scale = rng.uniform(1, 2, n)
    points = Points((i + 0.25) * h, i * h, weights, exponential, NONE, scale, (lambda s: s + 0j,), Layout(0.0, h, 0.25))
    assert_close(points, FMM(points, EPS), data(n))


def test_left_out_pairs_and_zero_weights_can_hold_infinite_terms():
    """1 / (t - s) is infinite on the diagonal: left out there, but at node 5, whose weight is zero."""
    n, h = 3000, 1 / 3000
    i = np.arange(n)

    def pole(s, t):
        with np.errstate(divide="ignore"):
            return 1 / (t - s)

    weights = np.full(n, h)
    weights[5] = 0.0
    diagonal = np.delete(i, 5)
    points = Points(
        i * h,
        i * h,
        weights,
        pole,
        (diagonal, diagonal),
        curves=(lambda s: s + 0j,),
        layout=Layout(0.0, h, 0.0),
    )
    assert_close(points, FMM(points, EPS), data(n))


def test_complex_data_and_columns_give_the_dense_result():
    points = random_points(gauss(0.3))
    fmm = FMM(points, EPS)
    f = data(3000) + 1j * data(3000, seed=1)
    got = fmm.apply(f)
    assert got.shape == (3007, 3)
    assert fmm.apply(f[:, 0]).shape == (3007,)
    for part, value in ((f.real, got.real), (f.imag, got.imag)):
        assert np.all(np.abs(value - Dense(points).apply(part)) <= allowed(points, part, EPS))


def shifted_pole(s, t):
    with np.errstate(divide="ignore"):
        return 1 / (t - s - 0.5)


def bad(case):
    """Points where the terms are not finite at a pair the sum keeps, on steps of 2^-12 so that t - s - 0.5 is exact."""
    n, h = 3000, 2.0**-12
    i = np.arange(n)
    weights, scale, left_out = np.full(n, h), np.ones(n), NONE
    if case == "weight":
        weights[7] = np.inf
        left_out = (np.array([0]), np.array([7]))
    if case == "scale":
        weights[0], scale[2] = 0.0, np.inf
        left_out = (np.array([2]), np.array([1]))
    kernel = shifted_pole if case == "kernel" else gauss(0.3)
    return Points(i * h, i * h, weights, kernel, left_out, scale, layout=Layout(0.0, h, 0.0))


@pytest.mark.parametrize("case", ["kernel", "weight", "scale"])
def test_terms_that_are_not_finite_raise_at_the_same_pair_as_dense(case):
    with pytest.raises(NotFiniteError) as dense:
        Dense(bad(case))
    with pytest.raises(NotFiniteError) as fmm:
        FMM(bad(case), EPS)
    assert (fmm.value.target, fmm.value.source) == (dense.value.target, dense.value.source)
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py`
Expected: `11 failed, 8 passed`: seven tests fail with `AttributeError: 'FMM' object has no attribute 'apply'`, three with `Failed: DID NOT RAISE NotFiniteError`, and `test_pairs_where_the_kernel_underflows_drop_out_before_the_shift_limit` with `assert 2526711 < (2.5 * 705150)`.

- [ ] **Step 3: Write the far field, the leaves and the near field**

In `src/openconv/backends/fmm.py`, replace:
```python

if TYPE_CHECKING:
    from openconv.backends import Curve, Points
```
with:
```python
from scipy import sparse

from openconv.backends.dense import NotFiniteError

if TYPE_CHECKING:
    from openconv.backends import Curve, Layout, Points
```

In `src/openconv/backends/fmm.py`, replace:
```python
type Pairs = tuple[np.ndarray, np.ndarray]  # target and source boxes, or rows and columns


def order(eps: float) -> int:
```
with:
```python
type Pairs = tuple[np.ndarray, np.ndarray]  # target and source boxes, or rows and columns
type Pair = tuple[int, int]


def order(eps: float) -> int:
```

In `src/openconv/backends/fmm.py`, replace:
```python
    """The far pairs of one level: target box a, source box b, and the index of the rate and operator of each."""
```
with:
```python
    """The far pairs of one level, sorted by rate, target box a and source box b, with the operator index of each."""
```

In `src/openconv/backends/fmm.py`, replace:
```python
        self.far, self.near = self.traverse(points.left_out)

    def traverse(self, left_out: Pairs) -> tuple[list[Far], Pairs]:
```
with:
```python
        self.far, self.near = self.traverse(points.left_out)
        self.left = np.ones(len(points.targets)) if points.scale is None else np.asarray(points.scale, float)
        self.right = np.asarray(points.weights, float)
        self.close: Blocks | Sparse
        self.leaves: Slots | Scattered
        if points.layout is None:
            self.close, bad = scattered(points, self.tree, self.near)
            self.leaves = Scattered(points, self.tree, self.chebyshev, self.rates)
        else:
            self.close, bad = blocks(points, self.tree, self.near)
            self.leaves = Slots(points.layout, self.tree, self.chebyshev, self.rates)
        found = [x for x in (bad, _outer(self.left, self.right, points)) if x is not None]
        if found:
            raise NotFiniteError(*min(found))
        self.groups = [[_group(far, r) for r in range(len(self.rates))] for far in self.far]
        used = [[level for level, far in enumerate(self.far) if np.any(far.rate == r)] for r in range(len(self.rates))]
        self.top = [min(levels, default=self.tree.depth + 1) for levels in used]  # the coarsest level with far pairs

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        f = np.asarray(f)
        x = f.reshape(len(f), -1)
        if np.iscomplexobj(x):
            x = np.concatenate([x.real, x.imag], axis=1)
        g = self.right[:, None] * x
        out = self.close.apply(g)
        for r, lam in enumerate(self.rates):
            if self.top[r] <= self.tree.depth:
                out += self.far_field(r, lam, g)
        out *= self.left[:, None]
        if np.iscomplexobj(f):
            out = out[:, : x.shape[1] // 2] + 1j * out[:, x.shape[1] // 2 :]
        return out.reshape((len(out), *f.shape[1:]))

    def far_field(self, r: int, lam: float, g: np.ndarray) -> np.ndarray:
        """The far field of one rate: moments up the tree, far pairs across, local expansions down to the targets."""
        depth, top, p = self.tree.depth, self.top[r], self.p
        left, right = self.chebyshev.children
        mu = {depth: self.leaves.moments(r, g)}
        for level in range(depth - 1, top - 1, -1):
            e = math.exp(lam * self.tree.w(level) / 4)  # the children's centres lie w / 4 left and right
            child = mu[level + 1].reshape(2**level, 2, p, -1)
            mu[level] = (
                e * np.einsum("lk,akm->alm", left, child[:, 0]) + np.einsum("lk,akm->alm", right, child[:, 1]) / e
            )
        loc = np.zeros((2**top, p, g.shape[1]))
        for level in range(top, depth + 1):
            if level > top:
                e = math.exp(lam * self.tree.w(level - 1) / 4)
                loc = np.stack(
                    [np.einsum("lk,alm->akm", left, loc) / e, e * np.einsum("lk,alm->akm", right, loc)],
                    axis=1,
                )
                loc = loc.reshape(2**level, p, -1)
            for group in self.groups[level][r]:
                group.add(loc, mu[level])
        return self.leaves.values(r, loc)

    def traverse(self, left_out: Pairs) -> tuple[list[Far], Pairs]:
```

In `src/openconv/backends/fmm.py`, replace:
```python
        f = code == FAR
        return code, Far(a[f], b[f], rate[f], np.arange(f.sum()), np.concatenate(ops))
```
with:
```python
        f = np.flatnonzero(code == FAR)
        order = np.lexsort((b[f], a[f], rate[f]))
        f = f[order]
        return code, Far(a[f], b[f], rate[f], np.arange(len(f)), np.concatenate(ops)[order])
```

In `src/openconv/backends/fmm.py`, replace:
```python
    return a.astype(np.int64) * 2**level + b
```
with:
```python
    return a.astype(np.int64) * 2**level + b


@dataclass(frozen=True)
class Group:
    """Far pairs of one level and rate, sorted by target box: each adds ops times the moments of its source box."""

    boxes: np.ndarray  # the target boxes, each once
    starts: np.ndarray  # where the pairs of each target box start
    b: np.ndarray
    ops: np.ndarray

    def add(self, loc: np.ndarray, mu: np.ndarray) -> None:
        loc[self.boxes] += np.add.reduceat(np.matmul(self.ops, mu[self.b]), self.starts, axis=0)


def _group(far: Far, r: int) -> list[Group]:
    lo, hi = np.searchsorted(far.rate, [r, r + 1])
    if lo == hi:
        return []
    boxes, starts = np.unique(far.a[lo:hi], return_index=True)
    return [Group(boxes, starts, far.b[lo:hi], far.ops[far.op[lo:hi]])]


class Slots:
    """The leaves on a layout: point k sits at place k % size of leaf k // size, at the same offset in every leaf."""

    def __init__(self, layout: Layout, tree: Tree, chebyshev: Chebyshev, rates: tuple[float, ...]) -> None:
        size = tree.size or 1
        k = np.arange(size)
        dt = (k + (1 - layout.theta) / 2 - size / 2) * layout.h  # from the leaf's centre, exact to one rounding
        ds = (k + (1 + layout.theta) / 2 - size / 2) * layout.h
        half = tree.w(tree.depth) / 2
        up, down = chebyshev.basis(dt / half), chebyshev.basis(ds / half)
        self.up = [up * np.exp(-lam * dt)[:, None] for lam in rates]
        self.down = [down * np.exp(lam * ds)[:, None] for lam in rates]
        self.n, self.size, self.leaves = len(tree.source_boxes), size, 2**tree.depth

    def moments(self, r: int, g: np.ndarray) -> np.ndarray:
        return np.einsum("kl,bkm->blm", self.up[r], _pad(g, self.leaves, self.size))

    def values(self, r: int, loc: np.ndarray) -> np.ndarray:
        return np.einsum("kl,blm->bkm", self.down[r], loc).reshape(self.leaves * self.size, -1)[: self.n]


class Scattered:
    """The leaves off a layout: a sparse map per rate between the points and the nodes of their leaves."""

    def __init__(self, points: Points, tree: Tree, chebyshev: Chebyshev, rates: tuple[float, ...]) -> None:
        p, depth = chebyshev.p, tree.depth
        half = tree.w(depth) / 2
        dt = np.asarray(points.sources, float) - tree.centre(depth, tree.source_boxes)
        ds = np.asarray(points.targets, float) - tree.centre(depth, tree.target_boxes)
        up, down = chebyshev.basis(dt / half), chebyshev.basis(ds / half)
        nodes = (tree.source_boxes[:, None] * p + np.arange(p)).ravel(), np.repeat(np.arange(len(dt)), p)
        shape = (2**depth * p, len(dt))
        self.up = [sparse.csr_array(((up * np.exp(-lam * dt)[:, None]).ravel(), nodes), shape=shape) for lam in rates]
        nodes = np.repeat(np.arange(len(ds)), p), (tree.target_boxes[:, None] * p + np.arange(p)).ravel()
        shape = (len(ds), 2**depth * p)
        self.down = [
            sparse.csr_array(((down * np.exp(lam * ds)[:, None]).ravel(), nodes), shape=shape) for lam in rates
        ]
        self.p, self.leaves = p, 2**depth

    def moments(self, r: int, g: np.ndarray) -> np.ndarray:
        return (self.up[r] @ g).reshape(self.leaves, self.p, -1)

    def values(self, r: int, loc: np.ndarray) -> np.ndarray:
        return self.down[r] @ loc.reshape(self.leaves * self.p, -1)


def _pad(g: np.ndarray, leaves: int, size: int) -> np.ndarray:
    out = np.zeros((leaves * size, g.shape[1]))
    out[: len(g)] = g
    return out.reshape(leaves, size, -1)


@dataclass(frozen=True)
class Blocks:
    """The near field on a layout: a dense block per near pair of leaves, sorted by target leaf."""

    boxes: np.ndarray  # the target leaves, each once
    starts: np.ndarray
    b: np.ndarray
    values: np.ndarray  # (pairs, size, size)
    leaves: int

    def apply(self, g: np.ndarray) -> np.ndarray:
        size = self.values.shape[1]
        out = np.zeros((self.leaves, size, g.shape[1]))
        if len(self.b):
            y = np.matmul(self.values, _pad(g, self.leaves, size)[self.b])
            out[self.boxes] = np.add.reduceat(y, self.starts, axis=0)
        return out.reshape(self.leaves * size, -1)[: len(g)]


def blocks(points: Points, tree: Tree, near: Pairs) -> tuple[Blocks, Pair | None]:
    """Kernel values on the near pairs of a layout, zero at padding, at zero weights and at left-out pairs."""
    order = np.lexsort(near[::-1])
    a, b = near[0][order], near[1][order]
    size, n = tree.size or 1, len(points.sources)
    s, t, w = (np.asarray(x, float) for x in (points.targets, points.sources, points.weights))
    k = np.arange(size)
    values = np.empty((len(a), size, size))
    for lo in range(0, len(a), CHUNK):
        i, j = a[lo : lo + CHUNK, None] * size + k, b[lo : lo + CHUNK, None] * size + k
        keep = (i < n)[:, :, None] & ((j < n) & (w[np.minimum(j, n - 1)] != 0))[:, None, :]
        i, j = np.minimum(i, n - 1), np.minimum(j, n - 1)
        with np.errstate(all="ignore"):
            v = points.kernel(s[i][:, :, None], t[j][:, None, :])
        values[lo : lo + CHUNK] = np.where(keep, v, 0.0)
    rows, cols = (np.asarray(x, int) for x in points.left_out)
    at = np.searchsorted(_key(tree.depth, a, b), _key(tree.depth, rows // size, cols // size))
    values[at, rows % size, cols % size] = 0.0
    pair, ii, jj = np.nonzero(~np.isfinite(values))
    boxes, starts = np.unique(a, return_index=True)
    return Blocks(boxes, starts, b, values, 2**tree.depth), _first(a[pair] * size + ii, b[pair] * size + jj)


@dataclass(frozen=True)
class Sparse:
    """The near field off a layout, as a sparse matrix."""

    matrix: sparse.csr_array

    def apply(self, g: np.ndarray) -> np.ndarray:
        return self.matrix @ g


def scattered(points: Points, tree: Tree, near: Pairs) -> tuple[Sparse, Pair | None]:
    """Kernel values on the near pairs off a layout, leaving out zero weights and left-out pairs."""
    s, t, w = (np.asarray(x, float) for x in (points.targets, points.sources, points.weights))
    by_target, by_source = np.argsort(tree.target_boxes, kind="stable"), np.argsort(tree.source_boxes, kind="stable")
    leaves = np.arange(2**tree.depth + 1)
    first_target = np.searchsorted(tree.target_boxes[by_target], leaves)
    first_source = np.searchsorted(tree.source_boxes[by_source], leaves)
    rows, cols = (np.asarray(x, int) for x in points.left_out)
    left_out = rows.astype(np.int64) * len(t) + cols
    found: list[np.ndarray] = [np.zeros(0, int), np.zeros(0, int), np.zeros(0)]
    for lo in range(0, len(near[0]), CHUNK):
        a, b = near[0][lo : lo + CHUNK], near[1][lo : lo + CHUNK]
        nt, ns = first_target[a + 1] - first_target[a], first_source[b + 1] - first_source[b]
        pair = np.repeat(np.arange(len(a)), nt * ns)
        e = np.arange(len(pair)) - np.repeat(np.cumsum(nt * ns) - nt * ns, nt * ns)
        i = by_target[first_target[a[pair]] + e // ns[pair]]
        j = by_source[first_source[b[pair]] + e % ns[pair]]
        keep = (w[j] != 0) & ~np.isin(i.astype(np.int64) * len(t) + j, left_out)
        i, j = i[keep], j[keep]
        with np.errstate(all="ignore"):
            v = np.broadcast_to(np.asarray(points.kernel(s[i], t[j]), float), i.shape)
        found = [np.concatenate(x) for x in zip(found, (i, j, v), strict=True)]
    i, j, v = found
    bad = ~np.isfinite(v)
    return Sparse(sparse.csr_array((v, (i, j)), shape=(len(s), len(t)))), _first(i[bad], j[bad])


def _first(rows: np.ndarray, cols: np.ndarray) -> Pair | None:
    """The first pair in the order of rows, then columns."""
    if not len(rows):
        return None
    k = np.lexsort((cols, rows))[0]
    return int(rows[k]), int(cols[k])


def _outer(left: np.ndarray, right: np.ndarray, points: Points) -> Pair | None:
    """The first pair the sum keeps where the factor of its target or of its source is not finite."""
    rows, cols = (np.asarray(x, int) for x in points.left_out)
    kept = np.flatnonzero(np.asarray(points.weights) != 0)
    found = []
    for i in np.flatnonzero(~np.isfinite(left)):
        free = np.setdiff1d(kept[: np.count_nonzero(rows == i) + 1], cols[rows == i])
        if len(free):
            found.append((int(i), int(free[0])))
            break
    for j in np.flatnonzero(~np.isfinite(right) & (np.asarray(points.weights) != 0)):
        taken = rows[cols == j]
        free = np.setdiff1d(np.arange(min(len(left), len(taken) + 1)), taken)
        if len(free):
            found.append((int(free[0]), int(j)))
            if free[0] == 0:
                break
    return min(found, default=None)
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py`
Expected: `19 passed`, in about 9 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `741 passed, 31 deselected`, in about 138 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/backends/fmm.py tests/test_fmm.py
git commit -q -m "feat(fmm): apply the far and near fields on points and layouts"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 5: Shared operators on a Toeplitz form

**Files:**
- Modify: `src/openconv/backends/fmm.py`
- Test: `tests/test_fmm.py`

**Interfaces:**
- Consumes: `Toeplitz` and `Layout` (Task 2); `FMM`, `General`, `rates`, `Far`, `Group`, `_group`, `Slots` and `_pad` (Tasks 3 and 4); `Sites(...).rule().points` from `openconv.trapezoid` (Task 2) in the tests.
- Produces, in `openconv.backends.fmm`:
  - `Shared(toeplitz, tree)`: the kernel on pairs of boxes from the core, with the same `at`, `line`, `clear` and `condition` as `General`. `rates` takes `General | Shared`.
  - `FMM.shared: bool`, true where the points have a Toeplitz form and a layout. Then `FMM.left` and `FMM.right` are the form's $\ell$ and $\rho$.
  - `FMM.batches(level, pairs, lam, usable)`: the codes and operators of many pairs, `CHUNK` at a time.
  - `Diagonal(d, a, op)` with `add(loc, mu)`; `_group(far, r, *, shared) -> list[Group] | list[Diagonal]`.
  - `Diagonals(d, a, values, left_out, leaves, size)` with `apply(g)`, and `diagonals(points, tree, near) -> tuple[Diagonals, Pair | None]`.

**Decisions.**
- On a Toeplitz form the kernel on a pair depends only on the level and $b - a$. So `admit` samples one pair per offset and rate, and every pair at that offset shares its code and its operator. `Diagonal` applies one operator to all far pairs of a level at one offset with one batched product.
- `Shared.clear` tests each curve by its offset $\tau(s) - s$, and `Shared.condition` is $(\lvert b - a \rvert + 1)/2$, the size of $t - s$ in box widths.
- The near field of a Toeplitz form is one $\text{size} \times \text{size}$ block per offset of leaves, from the core. The blocks hold the terms at left-out pairs, so a sparse matrix subtracts them. A pair listed twice in `left_out` is subtracted once.
- A block entry that is not finite, such as the core of $1/(t - s)$ at $t - s = 0$, becomes $0$. That is right only where every pair that has it is left out or has the weight $0$; else `diagonals` reports the first kept one and `FMM` raises.

- [ ] **Step 1: Write the failing tests**

In `tests/test_fmm.py`, replace:
```python
from openconv.backends import Layout, Points
from openconv.backends.dense import Dense, NotFiniteError, terms
from openconv.backends.fmm import FMM, order
```
with:
```python
from openconv import grids
from openconv.backends import Layout, Points, Toeplitz
from openconv.backends.dense import Dense, NotFiniteError, terms
from openconv.backends.fmm import FMM, order
from openconv.forms import Form
from openconv.kernels import builtin, power
from openconv.trapezoid import Sites
```

In `tests/test_fmm.py`, replace:
```python
def test_far_pairs_keep_clear_of_the_curves():
    """The declared curve t = s + 0.3 decides, even on a smooth kernel: widened by w / 2, far boxes miss it."""
    fmm = FMM(random_points(gauss(0.3), curves=(lambda s: s + 0.3 + 0j,)), EPS)
```
with:
```python
def smooth_toeplitz(n=3000):
    """gauss(0.3) as a Toeplitz form on a layout, with the curve t = s + 0.3 declared."""
    h, i = 1 / n, np.arange(n)
    z = Toeplitz(lambda u: np.exp(-(u**2) / 0.18), np.ones(n), np.full(n, h), (0.3 + 0j,))
    curves = (lambda s: s + 0.3 + 0j,)
    return Points(i * h, i * h, np.full(n, h), gauss(0.3), NONE, curves=curves, layout=Layout(0.0, h, 0.0), toeplitz=z)


@pytest.mark.parametrize(
    "points",
    [random_points(gauss(0.3), curves=(lambda s: s + 0.3 + 0j,)), smooth_toeplitz()],
    ids=["points", "toeplitz"],
)
def test_far_pairs_keep_clear_of_the_curves(points):
    """The declared curve t = s + 0.3 decides, even on a smooth kernel: widened by w / 2, far boxes miss it."""
    fmm = FMM(points, EPS)
```

In `tests/test_fmm.py`, replace:
```python
def power(s, t):
```
with:
```python
def singular(s, t):
```

In `tests/test_fmm.py`, replace:
```python
        (power, (lambda s: s + 0.3 + 0j,)),
```
with:
```python
        (singular, (lambda s: s + 0.3 + 0j,)),
```

In `tests/test_fmm.py`, replace:
```python
def test_left_out_pairs_and_zero_weights_can_hold_infinite_terms():
    """1 / (t - s) is infinite on the diagonal: left out there, but at node 5, whose weight is zero."""
    n, h = 3000, 1 / 3000
    i = np.arange(n)

    def pole(s, t):
        with np.errstate(divide="ignore"):
            return 1 / (t - s)

    weights = np.full(n, h)
```
with:
```python
def pole(s, t):
    with np.errstate(divide="ignore"):
        return 1 / (t - s)


def test_left_out_pairs_and_zero_weights_can_hold_infinite_terms():
    """1 / (t - s) is infinite on the diagonal: left out there, but at node 5, whose weight is zero."""
    n, h = 3000, 1 / 3000
    i = np.arange(n)
    weights = np.full(n, h)
```

In `tests/test_fmm.py`, replace:
```python
    )
    assert_close(points, FMM(points, EPS), data(n))
```
with:
```python
    )
    assert_close(points, FMM(points, EPS), data(n))


def reciprocal(u):
    with np.errstate(divide="ignore"):
        return 1 / u


def test_a_toeplitz_form_leaves_out_pairs_like_dense():
    """1 / u is infinite on the diagonal, left out there but at node 5 of weight zero; finite at 25 pairs listed twice."""
    n, h = 3000, 1 / 3000
    i = np.arange(n)
    weights = np.full(n, h)
    weights[5] = 0.0
    diagonal = np.delete(i, 5)
    rows, cols = np.random.default_rng(4).integers(0, n, (2, 25))
    left_out = (np.concatenate([diagonal, rows, rows]), np.concatenate([diagonal, cols, cols]))
    z = Toeplitz(reciprocal, np.ones(n), weights, (0j,))
    points = Points(i * h, i * h, weights, pole, left_out, layout=Layout(0.0, h, 0.0), toeplitz=z)
    assert_close(points, FMM(points, EPS), data(n))
```

In `tests/test_fmm.py`, replace:
```python
    kernel = shifted_pole if case == "kernel" else gauss(0.3)
    return Points(i * h, i * h, weights, kernel, left_out, scale, layout=Layout(0.0, h, 0.0))


@pytest.mark.parametrize("case", ["kernel", "weight", "scale"])
```
with:
```python
    if case == "toeplitz":  # 1/(t - s) on the diagonal, left out at node 0 only
        left_out = (np.array([0]), np.array([0]))
        z = Toeplitz(reciprocal, scale, weights, ())
        return Points(i * h, i * h, weights, pole, left_out, layout=Layout(0.0, h, 0.0), toeplitz=z)
    kernel = shifted_pole if case == "kernel" else gauss(0.3)
    return Points(i * h, i * h, weights, kernel, left_out, scale, layout=Layout(0.0, h, 0.0))


@pytest.mark.parametrize("case", ["kernel", "weight", "scale", "toeplitz"])
```

In `tests/test_fmm.py`, replace:
```python
    assert (fmm.value.target, fmm.value.source) == (dense.value.target, dense.value.source)
```
with:
```python
    assert (fmm.value.target, fmm.value.source) == (dense.value.target, dense.value.source)


N = 3000
UNIFORM = grids.Uniform(h=1 / N, n=N)
RESULT = Form(power(1.0, at=-4.0))  # a result form, so that the targets carry a factor


def rule(kernel, grid, theta):
    """The points of the planner at order 0, with theta = 0 leaving out the diagonal."""
    return Sites(kernel, grid, order=0, theta=theta, result=RESULT).rule().points


SHARED = [
    (builtin.gaussian(0.05), UNIFORM, 0.25),
    (builtin.causal_exponential(0.01), UNIFORM, 0.0),
    (builtin.riemann_liouville(0.5), UNIFORM, 0.0),
    (builtin.abel(), grids.Log(r0=1e-4, h=12 / N, n=N), 0.25),
]
IDS = ["gaussian", "causal", "riemann-liouville", "abel"]


@pytest.mark.parametrize(("kernel", "grid", "theta"), SHARED, ids=IDS)
def test_shared_operators_give_the_dense_sum(kernel, grid, theta):
    """Data columns include a spike, on the diagonal node left out for one target when theta is 0."""
    points = rule(kernel, grid, theta)
    fmm = FMM(points, EPS)
    assert fmm.shared
    assert_close(points, fmm, data(N))


@pytest.mark.parametrize(("kernel", "grid", "theta"), SHARED, ids=IDS)
def test_far_pairs_at_the_same_offset_share_one_operator(kernel, grid, theta):
    """At each level, operators and pairs of (b - a, rate) match one to one, however many pairs there are."""
    for far in FMM(rule(kernel, grid, theta), EPS).far:
        keys = set(zip((far.b - far.a).tolist(), far.rate.tolist(), far.op.tolist(), strict=True))
        assert len(far.ops) == len(keys) == len({key[:2] for key in keys}) == len({key[2] for key in keys})
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py`
Expected: `9 failed, 21 passed`: the four cases of `test_shared_operators_give_the_dense_sum` fail with `AttributeError: 'FMM' object has no attribute 'shared'`; the four cases of `test_far_pairs_at_the_same_offset_share_one_operator` on the count of operators (`assert 11 == 3` twice, `assert 6 == 1` and `assert 3 == 2`); and `test_a_toeplitz_form_leaves_out_pairs_like_dense` on its bound, with `assert np.False_`.

- [ ] **Step 3: Write the shared kernel, the diagonals and the batches**

In `src/openconv/backends/fmm.py`, replace:
```python
    from openconv.backends import Curve, Layout, Points
```
with:
```python
    from openconv.backends import Curve, Layout, Points, Toeplitz
```

In `src/openconv/backends/fmm.py`, replace:
```python
        return (np.maximum(np.abs(self.tree.centre(level, a)), np.abs(self.tree.centre(level, b))) + w) / w


def bernstein(z: np.ndarray) -> np.ndarray:
```
with:
```python
        return (np.maximum(np.abs(self.tree.centre(level, a)), np.abs(self.tree.centre(level, b))) + w) / w


class Shared:
    """The kernel on pairs of boxes from its Toeplitz form, a function of t - s: the same on pairs at the same b - a."""

    def __init__(self, toeplitz: Toeplitz, tree: Tree) -> None:
        self.core = toeplitz.core
        self.offsets = toeplitz.offsets
        self.tree = tree

    def at(self, level: int, pairs: Pairs, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The kernel at t - s = (b - a) w + y - x, over the pairs (a, b) on the first axis."""
        a, b = pairs
        u = (b - a)[:, None, None] * self.tree.w(level) + (y - x[:, None])
        return np.broadcast_to(np.asarray(self.core(u), float), u.shape)

    def line(self, _side: int, u: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.asarray(self.core(u), float), u.shape)

    def clear(self, level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Whether every curve t = s + u keeps outside the ellipse RHO around box b, for s over box a widened by w / 2."""
        w = self.tree.w(level)
        s = np.linspace(-1, 1, SAMPLES) * w - ((b - a) * w)[:, None]  # s - centre(a) - (centre(b) - centre(a))
        ok = np.ones(len(a), bool)
        for u in self.offsets:
            ok &= bernstein((s + u) / (w / 2)).min(1) >= RHO
        return ok

    def condition(self, _level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The size of t - s, in box widths: the kernel's condition number is this times its log spread."""
        return (np.abs(b - a) + 1) / 2


def bernstein(z: np.ndarray) -> np.ndarray:
```

In `src/openconv/backends/fmm.py`, replace:
```python
def rates(kernel: General, tree: Tree) -> tuple[float, float]:
```
with:
```python
def rates(kernel: General | Shared, tree: Tree) -> tuple[float, float]:
```

In `src/openconv/backends/fmm.py`, replace:
```python
        self.kernel = General(points, self.tree)
```
with:
```python
        z, lay = points.toeplitz, points.layout
        self.shared = z is not None and lay is not None
        self.kernel = Shared(z, self.tree) if z is not None and lay is not None else General(points, self.tree)
```

In `src/openconv/backends/fmm.py`, replace:
```python
        self.close: Blocks | Sparse
        self.leaves: Slots | Scattered
        if points.layout is None:
            self.close, bad = scattered(points, self.tree, self.near)
            self.leaves = Scattered(points, self.tree, self.chebyshev, self.rates)
        else:
            self.close, bad = blocks(points, self.tree, self.near)
            self.leaves = Slots(points.layout, self.tree, self.chebyshev, self.rates)
        found = [x for x in (bad, _outer(self.left, self.right, points)) if x is not None]
        if found:
            raise NotFiniteError(*min(found))
        self.groups = [[_group(far, r) for r in range(len(self.rates))] for far in self.far]
```
with:
```python
        self.close: Blocks | Sparse | Diagonals
        self.leaves: Slots | Scattered
        if lay is None:
            self.close, bad = scattered(points, self.tree, self.near)
            self.leaves = Scattered(points, self.tree, self.chebyshev, self.rates)
        elif z is None:
            self.close, bad = blocks(points, self.tree, self.near)
            self.leaves = Slots(lay, self.tree, self.chebyshev, self.rates)
        else:
            self.left, self.right = np.asarray(z.left, float), np.asarray(z.right, float)
            self.close, bad = diagonals(points, self.tree, self.near)
            self.leaves = Slots(lay, self.tree, self.chebyshev, self.rates)
        found = [x for x in (bad, _outer(self.left, self.right, points)) if x is not None]
        if found:
            raise NotFiniteError(*min(found))
        self.groups = [[_group(far, r, shared=self.shared) for r in range(len(self.rates))] for far in self.far]
```

In `src/openconv/backends/fmm.py`, replace:
```python
        code = np.full(len(a), SPLIT)
        ops = [np.zeros((0, self.p, self.p))]
        todo = np.flatnonzero(~held)
        for lo in range(0, len(todo), CHUNK):
            j = todo[lo : lo + CHUNK]
            code[j], m = self.batch(level, (a[j], b[j]), lam[j], usable[j])
            ops.append(m)
        f = np.flatnonzero(code == FAR)
        order = np.lexsort((b[f], a[f], rate[f]))
        f = f[order]
        return code, Far(a[f], b[f], rate[f], np.arange(len(f)), np.concatenate(ops)[order])
```
with:
```python
        code, op = np.full(len(a), SPLIT), np.zeros(len(a), int)
        todo = np.flatnonzero(~held)
        if self.shared:  # one operator per b - a and rate
            _, first, inverse = np.unique((b - a)[todo] * 2 + rate[todo], return_index=True, return_inverse=True)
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
```

In `src/openconv/backends/fmm.py`, replace:
```python
def _group(far: Far, r: int) -> list[Group]:
    lo, hi = np.searchsorted(far.rate, [r, r + 1])
    if lo == hi:
        return []
    boxes, starts = np.unique(far.a[lo:hi], return_index=True)
    return [Group(boxes, starts, far.b[lo:hi], far.ops[far.op[lo:hi]])]
```
with:
```python
@dataclass(frozen=True)
class Diagonal:
    """Far pairs of one level and rate at the same b - a: one operator adds the moments of box a + d to box a."""

    d: int
    a: np.ndarray  # each target box once
    op: np.ndarray

    def add(self, loc: np.ndarray, mu: np.ndarray) -> None:
        loc[self.a] += np.matmul(self.op, mu[self.a + self.d])


def _group(far: Far, r: int, *, shared: bool) -> list[Group] | list[Diagonal]:
    lo, hi = np.searchsorted(far.rate, [r, r + 1])
    if lo == hi:
        return []
    if shared:
        order = lo + np.argsort(far.op[lo:hi], kind="stable")
        ops, starts = np.unique(far.op[order], return_index=True)
        split = np.split(order, starts[1:])
        return [Diagonal(int(far.b[j[0]] - far.a[j[0]]), far.a[j], far.ops[k]) for k, j in zip(ops, split, strict=True)]
    boxes, starts = np.unique(far.a[lo:hi], return_index=True)
    return [Group(boxes, starts, far.b[lo:hi], far.ops[lo:hi])]
```

In `src/openconv/backends/fmm.py`, replace:
```python
@dataclass(frozen=True)
class Sparse:
```
with:
```python
@dataclass(frozen=True)
class Diagonals:
    """The near field of a Toeplitz form: a block per b - a of the near pairs of leaves, less the left-out pairs."""

    d: tuple[int, ...]
    a: tuple[np.ndarray, ...]  # the target leaves at each d, each once
    values: tuple[np.ndarray, ...]  # (size, size) at each d
    left_out: sparse.csr_array  # minus the terms at the left-out pairs
    leaves: int
    size: int

    def apply(self, g: np.ndarray) -> np.ndarray:
        padded = _pad(g, self.leaves, self.size)
        out = np.zeros_like(padded)
        for d, a, v in zip(self.d, self.a, self.values, strict=True):
            out[a] += np.matmul(v, padded[a + d])
        return out.reshape(self.leaves * self.size, -1)[: len(g)] + self.left_out @ g


def diagonals(points: Points, tree: Tree, near: Pairs) -> tuple[Diagonals, Pair | None]:
    """Blocks of the Toeplitz form; a term that is not finite is zero, which needs every pair that has it left out."""
    z, lay = points.toeplitz, points.layout
    if z is None or lay is None:
        raise ValueError("diagonals needs a Toeplitz form and a layout")
    size, n = tree.size or 1, len(points.sources)
    w = np.asarray(points.weights, float)
    left_out = np.unique(np.asarray(points.left_out[0], np.int64) * n + points.left_out[1])  # a pair listed twice once
    rows, cols = left_out // n, left_out % n
    k = np.arange(size)
    a, d = near[0], near[1] - near[0]
    found, values, targets = [], [], []
    for e in np.unique(d):
        at = np.sort(a[d == e])
        with np.errstate(all="ignore"):
            v = np.array(
                np.broadcast_to(z.core((e * size + k[None, :] - k[:, None] - lay.theta) * lay.h), (size, size)),
                float,
            )
        for i0, j0 in np.argwhere(~np.isfinite(v)):
            i, j = at * size + i0, (at + e) * size + j0
            i, j = i[(i < n) & (j < n)], j[(i < n) & (j < n)]
            kept = (w[j] != 0) & ~np.isin(i.astype(np.int64) * n + j, left_out)
            found += [(int(i[kept][0]), int(j[kept][0]))] if kept.any() else []
            v[i0, j0] = 0.0
        values.append(v)
        targets.append(at)
    keep = w[cols] != 0
    with np.errstate(all="ignore"):
        u = np.asarray(z.core((cols[keep] - rows[keep] - lay.theta) * lay.h), float)
    fin = np.isfinite(u)
    minus = sparse.csr_array((-u[fin], (rows[keep][fin], cols[keep][fin])), shape=(n, n))
    field = Diagonals(tuple(int(e) for e in np.unique(d)), tuple(targets), tuple(values), minus, 2**tree.depth, size)
    return field, min(found, default=None)


@dataclass(frozen=True)
class Sparse:
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py`
Expected: `30 passed`, in about 17 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `752 passed, 31 deselected`, in about 142 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/backends/fmm.py tests/test_fmm.py
git commit -q -m "feat(fmm): share operators and near blocks on a Toeplitz form"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 6: `"fmm"`, and `"auto"` above 2000 nodes

**Files:**
- Modify: `src/openconv/backends/__init__.py`, `src/openconv/plan.py`
- Test: `tests/test_dense.py`, `tests/test_plan.py`

**Interfaces:**
- Consumes: `FMM(points, eps)` (Tasks 3 to 5); `Sites.not_finite(i, j)` from `openconv.trapezoid` (M2b).
- Produces, in `openconv.backends`:
  - `check(name: str) -> None`: `ValueError` for a name not in `NAMES`, and `NotImplementedError` naming M6 for `"fft"`. It no longer takes `n`.
  - `choose(name: str, points: Points, eps: float) -> Dense | FMM`: the FMM for `"fmm"`, and for `"auto"` above `DENSE_LIMIT` sources; else `Dense`.
- Produces, in `openconv.plan`: `Conv` calls `check(backend)` before planning and `choose(backend, rule.points, eps)` after.

**Decisions.**
- `"fmm"` takes the FMM on any number of points, so it can be compared with dense on small grids.
- A `NotFiniteError` from the FMM goes through `sites.not_finite`, as one from `Dense` does, so an FMM plan gives the same message (Review Focus 3).
- The tests of M2b that expected `NotImplementedError` for `"fmm"` and for `"auto"` above 2000 nodes go. `tests/test_plan.py` gains a Riemann-Liouville plan on 3001 nodes (`BIG`, the fixture `fmm_conv`), which `"auto"` sends to the FMM.

- [ ] **Step 1: Write the failing tests**

In `tests/test_dense.py`, replace:
```python
from openconv.backends.dense import Dense, NotFiniteError

S = np.array([0.05, 0.35, 0.65])
```
with:
```python
from openconv.backends.dense import Dense, NotFiniteError
from openconv.backends.fmm import FMM

S = np.array([0.05, 0.35, 0.65])
```

In `tests/test_dense.py`, replace:
```python
NONE = (np.array([], int), np.array([], int))


def kernel(s, t):
```
with:
```python
NONE = (np.array([], int), np.array([], int))
EPS = 10 * np.finfo(float).eps


def kernel(s, t):
```

In `tests/test_dense.py`, replace:
```python
    assert isinstance(choose("auto", points()), Dense)
    assert isinstance(choose("dense", points()), Dense)
```
with:
```python
    assert isinstance(choose("auto", points(), EPS), Dense)
    assert isinstance(choose("dense", points(), EPS), Dense)


def test_auto_takes_the_fmm_above_the_limit():
    n = DENSE_LIMIT + 1
    big = points(sources=(np.arange(n) + 0.5) / n, weights=np.full(n, 1 / n))
    assert isinstance(choose("auto", big, EPS), FMM)
    assert isinstance(choose("dense", big, EPS), Dense)


def test_fmm_on_a_few_points_gives_the_dense_sum():
    f = np.array([1.0, -2.0, 0.5, 3.0, 1.0])
    fmm = choose("fmm", points(), EPS)
    assert isinstance(fmm, FMM)
    assert np.allclose(fmm.apply(f), Dense(points()).apply(f), rtol=1e-14, atol=0)
```

In `tests/test_dense.py`, delete these lines:
```python
        ("auto", DENSE_LIMIT + 1, NotImplementedError, 'backend="dense"'),
        ("fmm", 5, NotImplementedError, "the FMM backend arrives in M3"),
```

In `tests/test_dense.py`, replace:
```python
        choose(name, big)
```
with:
```python
        choose(name, big, EPS)
```

In `tests/test_plan.py`, replace:
```python
POLY = (0.3, -1.2, 0.8, 2.0, -0.7, 0.4)  # degree 5, below the default order 6
RL = oc.Kernel(oc.Term(1 / math.gamma(0.5), oc.power(-0.5, at=lambda y: y)), support="r < y")
```
with:
```python
POLY = (0.3, -1.2, 0.8, 2.0, -0.7, 0.4)  # degree 5, below the default order 6
BIG = oc.grids.Uniform(h=1 / 4000, n=3001)
RL = oc.Kernel(oc.Term(1 / math.gamma(0.5), oc.power(-0.5, at=lambda y: y)), support="r < y")
```

In `tests/test_plan.py`, replace:
```python
        [p for grid, theta in ((GRID, 0.0), (GRID, 0.5), (LOG, 0.0)) for p in Sites(RL, grid, theta=theta).needed()],
```
with:
```python
        [
            p
            for grid, theta in ((GRID, 0.0), (GRID, 0.5), (LOG, 0.0), (BIG, 0.0))
            for p in Sites(RL, grid, theta=theta).needed()
        ],
```

In `tests/test_plan.py`, replace:
```python
    return oc.Conv(RL, GRID)


def poly(r):
```
with:
```python
    return oc.Conv(RL, GRID)


@pytest.fixture(scope="module")
def fmm_conv():
    """A plan above the dense limit of 2000 nodes, where "auto" takes the FMM."""
    return oc.Conv(RL, BIG)


def poly(r):
```

In `tests/test_plan.py`, replace:
```python
def test_one_plan_runs_in_several_threads(conv):
    real = [np.exp(c * GRID.r) for c in np.linspace(-2, 2, 16)]
```
with:
```python
def test_auto_takes_the_fmm_above_the_dense_limit(fmm_conv):
    """The FMM result, which matches dense to rounding: criterion 4 itself is tested on T in test_fmm."""
    f = np.exp(-BIG.r) * np.cos(40 * BIG.r)
    got = fmm_conv.execute(f)
    assert np.array_equal(got, oc.Conv(RL, BIG, backend="fmm").execute(f))
    dense = oc.Conv(RL, BIG, backend="dense").execute(f)
    assert not np.array_equal(got, dense)
    assert np.max(np.abs(got - dense)) < 1e-13 * np.max(np.abs(dense))


def test_an_fmm_plan_takes_complex_data_and_columns(fmm_conv):
    a, b = np.exp(BIG.r), np.cos(30 * BIG.r)
    z = fmm_conv.execute(a + 1j * b)
    assert z.dtype == np.complex128
    assert z.shape == (BIG.n,)
    tolerance = 1e-14 * np.max(np.abs(z))
    assert np.max(np.abs(z - (fmm_conv.execute(a) + 1j * fmm_conv.execute(b)))) < tolerance
    columns = fmm_conv.execute(np.stack([a, b, a - b], axis=1))
    assert columns.shape == (BIG.n, 3)
    assert np.max(np.abs(columns[:, 2] - fmm_conv.execute(a - b))) < tolerance


@pytest.mark.parametrize("plan", ["conv", "fmm_conv"])
def test_one_plan_runs_in_several_threads(plan, request):
    conv = request.getfixturevalue(plan)
    x = np.linspace(0, 1, len(conv.y))
    real = [np.exp(c * x) for c in np.linspace(-2, 2, 16)]
```

In `tests/test_plan.py`, delete these lines:
```python
        ((RL, GRID), {"backend": "fmm"}, NotImplementedError, "the FMM backend arrives in M3"),
        ((RL, oc.grids.Uniform(h=1e-3, n=2001)), {}, NotImplementedError, 'pass backend="dense"'),
```

In `tests/test_plan.py`, delete these lines:
```python
        "fmm",
        "auto-large",
```

In `tests/test_plan.py`, replace:
```python
        oc.Conv(*args, **kwargs)
```
with:
```python
        oc.Conv(*args, **kwargs)


@pytest.mark.parametrize(
    ("coefficient", "message"),
    [
        (infinite_at_half, r"not finite at y = 0, r = 0\.5, away from its declared points"),
        (nan_below_half, r"the kernel is NaN at y = 0, r = 0: "),
    ],
    ids=["infinite", "nan"],
)
@pytest.mark.parametrize("backend", ["auto", "dense"])
def test_an_fmm_plan_names_the_same_bad_value_as_dense(coefficient, message, backend):
    with pytest.raises(ValueError, match=message):
        oc.Conv(oc.Kernel(oc.Term(coefficient)), BIG, backend=backend)
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py tests/test_plan.py`
Expected: `8 failed, 56 passed, 2 errors`: five tests fail with `TypeError: choose() takes 2 positional arguments but 3 were given`. The others fail with `NotImplementedError: "auto" takes the FMM above n = 2000, which arrives in M3; pass backend="dense" meanwhile`; the two errors are this error in the fixture `fmm_conv`.

- [ ] **Step 3: Choose the FMM**

In `src/openconv/backends/__init__.py`, replace:
```python
from openconv.backends.dense import Dense

if TYPE_CHECKING:
```
with:
```python
from openconv.backends.dense import Dense
from openconv.backends.fmm import FMM

if TYPE_CHECKING:
```

In `src/openconv/backends/__init__.py`, replace:
```python
DENSE_LIMIT = 2000  # "auto" takes the dense backend up to n = 2000
```
with:
```python
DENSE_LIMIT = 2000  # "auto" takes the dense backend up to n = 2000, and the FMM above
```

In `src/openconv/backends/__init__.py`, replace:
```python
def check(name: str, n: int) -> None:
    """Raises unless this version has a backend of that name for n sources, before any planning."""
    if name not in NAMES:
        raise ValueError(f"backend must be one of {', '.join(map(repr, NAMES))}, got {name!r}")
    if name == "fmm":
        raise NotImplementedError("the FMM backend arrives in M3")
    if name == "fft":
        raise NotImplementedError("the FFT backend arrives in M6")
    if name == "auto" and n > DENSE_LIMIT:
        raise NotImplementedError(
            f'"auto" takes the FMM above n = {DENSE_LIMIT}, which arrives in M3; pass backend="dense" meanwhile',
        )


def choose(name: str, points: Points) -> Dense:
    """The backend of that name on the points; "auto" takes the dense one up to DENSE_LIMIT sources."""
    check(name, len(points.sources))
```
with:
```python
def check(name: str) -> None:
    """Raises unless this version has a backend of that name, before any planning."""
    if name not in NAMES:
        raise ValueError(f"backend must be one of {', '.join(map(repr, NAMES))}, got {name!r}")
    if name == "fft":
        raise NotImplementedError("the FFT backend arrives in M6")


def choose(name: str, points: Points, eps: float) -> Dense | FMM:
    """The backend of that name on the points; "auto" takes the dense one up to DENSE_LIMIT sources, else the FMM."""
    check(name)
    if name == "fmm" or (name == "auto" and len(points.sources) > DENSE_LIMIT):
        return FMM(points, eps)
```

In `src/openconv/plan.py`, replace:
```python
        check(backend, grid.n)
```
with:
```python
        check(backend)
```

In `src/openconv/plan.py`, replace:
```python
            self._backend = choose(backend, rule.points)
```
with:
```python
            self._backend = choose(backend, rule.points, eps)
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py tests/test_plan.py`
Expected: `66 passed`, in about 16 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `757 passed, 31 deselected`, in about 150 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/backends/__init__.py src/openconv/plan.py tests/test_dense.py tests/test_plan.py
git commit -q -m 'feat(backends): take the FMM for backend="fmm" and for "auto" above 2000 nodes'
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 7: Criterion 4 on every output

**Files:**
- Modify: `src/openconv/backends/dense.py`
- Test: `tests/test_dense.py`, `tests/test_fmm.py`

**Interfaces:**
- Consumes: `FMM` (Tasks 3 to 5); the built-ins of M2b (`openconv.kernels.builtin`) and `Sites(...).rule().points` (Task 2).
- Produces, in `openconv.backends.dense`: `terms(points: Points, rows: np.ndarray | None = None) -> np.ndarray`, the terms of the given rows, or of all rows. The tests take their reference from it.

**Decisions.**
- The reference of criterion 4 is the exact sum of the float64 terms that the backend keeps, from a compensated sum (TwoSum), not the dense result. BLAS sums the dense result with an error of up to $10.9\, u \sum_j \lvert K_{ij} f_j \rvert$ (check T), which $10 \varepsilon$ does not allow at $\varepsilon = u$.
- The bound is $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert + 10\, u \sum_j \kappa_{ij} \lvert K_{ij} f_j \rvert$, with $\kappa$ from central differences with the relative step $10^{-6}$, and the smallest normal float where the bound underflows. The second term is the rounding of the points in the kernel. The FMM takes the kernel at its nodes and the dense sum at the points, so they differ by it. Task 9 puts the bound into the spec (see Spec changes for review).
- `terms` takes rows, so that the reference at $n = 10^5$ costs 50 rows, not $n^2$ terms.
- The cases: the built-ins 1, 5, 6, 8 and 12 to 15 on their natural grids, and 1 and 12 on a Sinh grid, where they take an operator per pair, at $n = 3000$ with nine data columns. At $n = 10^5$, on 50 outputs (slow): Abel's kernel on Log and Sinh grids, kernels 5 and 6 on Uniform grids, and an exponential on random points.

- [ ] **Step 1: Write the failing tests**

In `tests/test_dense.py`, replace:
```python
from openconv.backends.dense import Dense, NotFiniteError
```
with:
```python
from openconv.backends.dense import Dense, NotFiniteError, terms
```

In `tests/test_dense.py`, replace:
```python
    assert np.array_equal(Dense(pts).matrix, expected)


def test_apply_takes_real_complex_and_column_data():
```
with:
```python
    assert np.array_equal(Dense(pts).matrix, expected)


def test_terms_of_some_rows_are_those_rows_of_the_terms():
    """On points with a scale and on a Toeplitz form, in the order the rows come."""
    n, h, theta = 6, 0.1, 0.25
    i = np.arange(n)
    left, right = np.linspace(1.0, 2.0, n), np.linspace(0.5, 1.5, n)
    form = Points(
        (i + theta) * h,
        i * h,
        right,
        kernel,
        NONE,
        layout=Layout(0.0, h, theta),
        toeplitz=Toeplitz(np.cos, left, right, ()),
    )
    scaled = Points(S, T, W, kernel, NONE, scale=np.array([1.0, -2.0, 0.5]))
    rows = np.array([2, 0])
    with np.errstate(divide="ignore"):
        for pts in (scaled, form):
            assert np.array_equal(terms(pts, rows), terms(pts)[rows])


def test_apply_takes_real_complex_and_column_data():
```

In `tests/test_fmm.py`, replace:
```python
MACHINE = float(np.finfo(float).eps)
EPS = 10 * MACHINE
```
with:
```python
MACHINE = float(np.finfo(float).eps)
TINY = float(np.finfo(float).tiny)
EPS = 10 * MACHINE
```

In `tests/test_fmm.py`, replace:
```python
def allowed(points, f, eps):
    """Criterion 4 per output: 10 eps sum |K f| + 10 u sum kappa |K f|, kappa = 1 + |x d log K / dx| by differences."""
    keep = np.ones((len(points.targets), len(points.sources)), bool)
    keep[:, np.asarray(points.weights) == 0] = False
    keep[points.left_out] = False
    delta = 1e-6
    with np.errstate(all="ignore"):
        k = np.abs(terms(points))
        z, lay = points.toeplitz, points.layout
        if z is not None and lay is not None:
            i = np.arange(len(z.left))
            u = (i[None, :] - i[:, None] - lay.theta) * lay.h
            d = np.abs(z.core(u * (1 + delta)) - z.core(u * (1 - delta)))
            outer = np.abs(z.left)[:, None] * np.abs(z.right)
        else:
            s, t = points.targets[:, None], points.sources[None, :]
            d = np.abs(points.kernel(s * (1 + delta), t) - points.kernel(s * (1 - delta), t))
            d += np.abs(points.kernel(s, t * (1 + delta)) - points.kernel(s, t * (1 - delta)))
            scale = np.ones(len(points.targets)) if points.scale is None else np.abs(points.scale)
            outer = scale[:, None] * np.abs(points.weights)
        kappa = k + outer * d / (2 * delta)
    k, kappa = np.where(keep, k, 0.0), np.where(keep & np.isfinite(kappa), kappa, 0.0)
    return 10 * eps * (k @ np.abs(f)) + 10 * MACHINE * (kappa @ np.abs(f))


def assert_close(points, fmm, f, eps=EPS):
    error = np.abs(fmm.apply(f) - Dense(points).apply(f))
    assert np.all(error <= allowed(points, f, eps))


def data(n, seed=0):
    """Random data of both signs, a block and a spike, as columns."""
    rng = np.random.default_rng(seed)
    j = np.arange(n)
    return np.stack([rng.standard_normal(n), (j > n // 2).astype(float), (j == n // 3).astype(float)], axis=1)
```
with:
```python
def kept(points, rows):
    """The terms the sum keeps at the sorted rows, zero elsewhere, and kappa |K| with kappa = 1 + |x d log K / dx|."""
    keep = np.ones((len(rows), len(points.sources)), bool)
    keep[:, np.asarray(points.weights) == 0] = False
    at = np.isin(points.left_out[0], rows)
    keep[np.searchsorted(rows, points.left_out[0][at]), points.left_out[1][at]] = False
    delta = 1e-6  # kappa by central differences in the log of each argument
    with np.errstate(all="ignore"):
        k = terms(points, rows)
        z, lay = points.toeplitz, points.layout
        if z is not None and lay is not None:
            u = (np.arange(len(z.right))[None, :] - rows[:, None] - lay.theta) * lay.h
            d = np.abs(z.core(u * (1 + delta)) - z.core(u * (1 - delta)))
            outer = np.abs(z.left[rows])[:, None] * np.abs(z.right)
        else:
            s, t = points.targets[rows][:, None], points.sources[None, :]
            d = np.abs(points.kernel(s * (1 + delta), t) - points.kernel(s * (1 - delta), t))
            d += np.abs(points.kernel(s, t * (1 + delta)) - points.kernel(s, t * (1 - delta)))
            scale = np.ones(len(points.targets)) if points.scale is None else np.abs(points.scale)
            outer = scale[rows][:, None] * np.abs(points.weights)
        kappa = np.abs(k) + outer * d / (2 * delta)
    return np.where(keep, k, 0.0), np.where(keep & np.isfinite(kappa), kappa, 0.0)


def compensated(k, f):
    """The sum over j of k[:, j] f[j] for f in columns, with a carry for each rounding (TwoSum): the exact sum of the products."""
    total = np.zeros((len(k), f.shape[1]))
    carry = np.zeros_like(total)
    for column, fj in zip(np.ascontiguousarray(k.T), f, strict=True):
        x = np.multiply.outer(column, fj)
        t = total + x
        b = t - total
        carry += (total - (t - b)) + (x - b)
        total = t
    return total + carry


class Reference:
    """The exact sums of the points at the sorted rows, and their criterion 4 bounds, for results at several eps."""

    def __init__(self, points, f, rows=None):
        self.rows = np.arange(len(points.targets)) if rows is None else rows
        k, kappa = kept(points, self.rows)
        self.exact = compensated(k, f)
        self.plain, self.conditioned = np.abs(k) @ np.abs(f), kappa @ np.abs(f)

    def check(self, got, eps=EPS):
        """Within 10 eps sum |K f| + 10 u sum kappa |K f| of the exact sum, or within the smallest normal float."""
        bound = 10 * eps * self.plain + 10 * MACHINE * self.conditioned
        assert np.all(np.abs(got[self.rows] - self.exact) <= np.maximum(bound, TINY))


def assert_close(points, fmm, f, eps=EPS):
    Reference(points, f).check(fmm.apply(f), eps)


def data(n, seed=0):
    """Data of one sign and of both, blocks at both ends and in the middle, spikes, a cosine and a narrow bump."""
    rng = np.random.default_rng(seed)
    j = np.arange(n)
    x = j / (n - 1)
    return np.stack(
        [
            rng.random(n),
            rng.standard_normal(n),
            (j < n // 10) * 1.0,
            (j >= n - n // 10) * 1.0,
            (np.abs(j - n // 2) < n // 20) * 1.0,
            (j == n // 3) * 1.0,
            (j == 7) * 1.0 - (j == n - 8),
            np.cos(3 * np.pi * x),
            np.exp(-(((x - 0.6) / 0.01) ** 2)),
        ],
        axis=1,
    )
```

In `tests/test_fmm.py`, replace:
```python
    assert_close(points, FMM(points, EPS), data(3000))
```
with:
```python
    f = data(3000)
    reference = Reference(points, f)
    for eps in (MACHINE, 1e-8):
        reference.check(FMM(points, eps).apply(f), eps)
```

In `tests/test_fmm.py`, replace:
```python
    assert got.shape == (3007, 3)
    assert fmm.apply(f[:, 0]).shape == (3007,)
    for part, value in ((f.real, got.real), (f.imag, got.imag)):
        assert np.all(np.abs(value - Dense(points).apply(part)) <= allowed(points, part, EPS))
```
with:
```python
    assert got.shape == (3007, 9)
    assert fmm.apply(f[:, 0]).shape == (3007,)
    for part, value in ((f.real, got.real), (f.imag, got.imag)):
        Reference(points, part).check(value)
```

In `tests/test_fmm.py`, replace:
```python
        assert len(far.ops) == len(keys) == len({key[:2] for key in keys}) == len({key[2] for key in keys})
```
with:
```python
        assert len(far.ops) == len(keys) == len({key[:2] for key in keys}) == len({key[2] for key in keys})


LOG = grids.Log(r0=1e-4, h=12 / N, n=N)
SINH = grids.Sinh(r0=0.01, h=8 / N, n=N)
BUILT_INS = {
    "gaussian": (builtin.gaussian(0.05), UNIFORM, 0.25),
    "causal-exponential": (builtin.causal_exponential(0.01), UNIFORM, 0.0),
    "running-integral": (builtin.running_integral(), UNIFORM, 0.5),
    "riemann-liouville": (builtin.riemann_liouville(0.25), UNIFORM, 0.0),
    "abel": (builtin.abel(), LOG, 0.25),
    "abel-inverse": (builtin.abel_inverse_kernel(), LOG, 0.5),
    "cormack": (builtin.cormack(3), LOG, 0.25),
    "erdelyi-kober": (builtin.erdelyi_kober(0.25), LOG, 0.0),
    "abel-sinh": (builtin.abel(), SINH, 0.25),  # no Toeplitz form: an operator per pair
    "gaussian-sinh": (builtin.gaussian(0.05), SINH, 0.25),
}


@pytest.mark.parametrize(("kernel", "grid", "theta"), BUILT_INS.values(), ids=BUILT_INS.keys())
def test_every_output_meets_criterion_4_on_the_built_ins(kernel, grid, theta):
    """At eps = u and 1e-8, also on outputs whose sum is tiny: the tails of causal kernels and data far away."""
    points = rule(kernel, grid, theta)
    f = data(N)
    reference = Reference(points, f)
    for eps in (MACHINE, 1e-8):
        reference.check(FMM(points, eps).apply(f), eps)


LARGE = 100_000
AT_LARGE = {
    "abel-log": lambda: rule(builtin.abel(), grids.Log(r0=1e-4, h=12 / LARGE, n=LARGE), 0.25),
    "abel-sinh": lambda: rule(builtin.abel(), grids.Sinh(r0=0.01, h=8 / LARGE, n=LARGE), 0.25),
    "causal-exponential": lambda: rule(builtin.causal_exponential(0.01), grids.Uniform(h=1 / LARGE, n=LARGE), 0.0),
    "running-integral": lambda: rule(builtin.running_integral(), grids.Uniform(h=1 / LARGE, n=LARGE), 0.5),
    "random-exponential": lambda: random_points(exponential, n=LARGE, curves=(lambda s: s + 0j,)),
}


@pytest.mark.slow
@pytest.mark.parametrize("make", AT_LARGE.values(), ids=AT_LARGE.keys())
def test_every_output_meets_criterion_4_at_large_n(make):
    """At n = 10^5, on 50 rows spread over the outputs, with trees of depth 12 and 13."""
    points = make()
    f = data(LARGE)
    reference = Reference(points, f, np.unique(np.linspace(0, LARGE - 1, 50).astype(int)))
    for eps in (MACHINE, 1e-8):
        reference.check(FMM(points, eps).apply(f), eps)
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py tests/test_fmm.py`
Expected: `23 failed, 29 passed, 5 deselected`, each with `TypeError: terms() takes 1 positional argument but 2 were given`.

- [ ] **Step 3: Give `terms` rows**

In `src/openconv/backends/dense.py`, replace:
```python
def terms(points: Points) -> np.ndarray:
    """Every term of the sum, by index difference on a Toeplitz form as the FMM computes them."""
    z, lay = points.toeplitz, points.layout
    if z is not None and lay is not None:
        i = np.arange(len(z.left))
        return z.left[:, None] * np.asarray(z.core((i[None, :] - i[:, None] - lay.theta) * lay.h), float) * z.right
    s, t = np.asarray(points.targets, float), np.asarray(points.sources, float)
    scale = np.ones(s.size) if points.scale is None else np.asarray(points.scale, float)
```
with:
```python
def terms(points: Points, rows: np.ndarray | None = None) -> np.ndarray:
    """Every term of the sum, or those of some rows, by index difference on a Toeplitz form as the FMM computes them."""
    i = np.arange(len(points.targets)) if rows is None else np.asarray(rows, int)
    z, lay = points.toeplitz, points.layout
    if z is not None and lay is not None:
        j = np.arange(len(z.right))
        return z.left[i, None] * np.asarray(z.core((j[None, :] - i[:, None] - lay.theta) * lay.h), float) * z.right
    s, t = np.asarray(points.targets, float)[i], np.asarray(points.sources, float)
    scale = np.ones(s.size) if points.scale is None else np.asarray(points.scale, float)[i]
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py tests/test_fmm.py`
Expected: `52 passed, 5 deselected`, in about 29 s.

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m slow tests/test_fmm.py`
Expected: `5 passed, 40 deselected`, in about 18 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `768 passed, 36 deselected`, in about 166 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/backends/dense.py tests/test_dense.py tests/test_fmm.py
git commit -q -m "test(fmm): hold every output to criterion 4 on the built-ins and random points"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 8: The Toeplitz core near $t = s$, and criterion 5

**Files:**
- Modify: `src/openconv/kernels/terms.py`, `src/openconv/trapezoid.py`
- Test: `tests/test_fmm.py`, `tests/test_trapezoid.py`

**Interfaces:**
- Consumes: `homogeneous_core` (Task 2); `FMM` (Tasks 3 to 5).
- Produces:
  - in `openconv.kernels.terms`: `Power.of(d: np.ndarray) -> np.ndarray`, the factor at $r - \sigma(y) = d$. `Power.__call__` calls it.
  - in `openconv.trapezoid`: `distance(sigma, u, e) -> np.ndarray`, $e^u - \sigma$ as $\sigma\, \mathrm{expm1}(u - \log \sigma)$ where $\sigma$ is real and positive. `homogeneous_core` takes each factor at that distance.

**Decisions.**
- `homogeneous_core` took each factor at $e^u - \sigma$, and $e^u - 1$ lost its digits where $t - s$ is small: at $u = 10^{-9}$ the Abel core was wrong in the eighth digit. The samples of a pair near the diagonal then did not resolve, so on a Log grid the FMM kept more pairs near as $n$ grew: 23 offsets of leaves at $n = 10^6$ instead of 4. With `expm1` the core keeps its digits, and time grows linearly.
- Criterion 5 is tested from $n = 10^4$ to $10^6$ (slow): the time of `apply` at $10^6$ below $300$ times that at $10^4$, the bytes of the FMM below $200$ times, and per-pair operators at most twice $70\, N p$ bytes. The slack of 3 on time is for the caches, which hold the near field at $10^4$. The cases are Abel's kernel on Sinh (per pair) and Log (shared), kernels 5 and 1 on Uniform (shared) and an exponential on random points (per pair). At $10^6$ the apply takes $49$ to $220$ ns per point and the setup $0.05$ to $14$ s.
- A Gaussian on a Sinh grid does not meet criterion 5: it takes $2.3$ times $70\, N p$ bytes at $n = 2 \times 10^4$ and $23$ times at $10^5$. Its test is a strict xfail. Task 9 amends the criterion, which is a spec change for review.

- [ ] **Step 1: Write the failing tests**

In `tests/test_fmm.py`, replace:
```python

import numpy as np
import pytest
```
with:
```python

import time

import numpy as np
import pytest
from scipy import sparse
```

In `tests/test_fmm.py`, replace:
```python
    reference = Reference(points, f, np.unique(np.linspace(0, LARGE - 1, 50).astype(int)))
    for eps in (MACHINE, 1e-8):
        reference.check(FMM(points, eps).apply(f), eps)
```
with:
```python
    reference = Reference(points, f, np.unique(np.linspace(0, LARGE - 1, 50).astype(int)))
    for eps in (MACHINE, 1e-8):
        reference.check(FMM(points, eps).apply(f), eps)


def nbytes(x, seen):
    """The bytes of the arrays x holds, each buffer once, however many views share it."""
    while isinstance(x, np.ndarray) and isinstance(x.base, np.ndarray):
        x = x.base
    if id(x) in seen:
        return 0
    seen.add(id(x))
    if isinstance(x, np.ndarray):
        return x.nbytes
    if isinstance(x, sparse.sparray):
        return x.data.nbytes + x.indices.nbytes + x.indptr.nbytes
    if isinstance(x, list | tuple):
        return sum(nbytes(y, seen) for y in x)
    if hasattr(x, "__dict__"):
        return sum(nbytes(y, seen) for y in vars(x).values())
    return 0


def cost(points):
    """The best of 5 apply times on one column, the bytes of the FMM, and its per-pair operators over 70 N p bytes."""
    fmm = FMM(points, MACHINE)
    f = data(len(points.sources))[:, 0]
    times = []
    for _ in range(5):
        start = time.perf_counter()
        fmm.apply(f)
        times.append(time.perf_counter() - start)
    ops = sum(far.ops.nbytes for far in fmm.far)
    return min(times), nbytes(fmm, set()), ops / (70 * len(points.sources) * fmm.p)


SCALING = {
    "abel-sinh": lambda n: rule(builtin.abel(), grids.Sinh(r0=0.01, h=8 / n, n=n), 0.25),
    "abel-log": lambda n: rule(builtin.abel(), grids.Log(r0=1e-4, h=12 / n, n=n), 0.25),
    "causal-exponential": lambda n: rule(builtin.causal_exponential(0.01), grids.Uniform(h=1 / n, n=n), 0.0),
    "gaussian": lambda n: rule(builtin.gaussian(0.05), grids.Uniform(h=1 / n, n=n), 0.25),
    "random-exponential": lambda n: random_points(exponential, n=n, curves=(lambda s: s + 0j,)),
}


@pytest.mark.slow
@pytest.mark.parametrize("make", SCALING.values(), ids=SCALING.keys())
def test_time_and_memory_grow_linearly(make):
    """Criterion 5 from n = 10^4 to 10^6; the slack of 3 on time is for the caches, which hold the near field at 10^4."""
    small, large = cost(make(10**4)), cost(make(10**6))
    assert large[0] < 3 * 100 * small[0]
    assert large[1] < 2 * 100 * small[1]
    assert max(small[2], large[2]) <= 2


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="spec change for review: a Gaussian has no rate, so far off a layout it splits")
def test_per_pair_operators_of_a_gaussian_on_a_sinh_grid_meet_criterion_5():
    """They take 2.3 times 70 N p bytes at n = 2 10^4, and 23 times at 10^5."""
    n = 20_000
    assert cost(rule(builtin.gaussian(0.05), grids.Sinh(r0=0.01, h=8 / n, n=n), 0.25))[2] <= 2
```

In `tests/test_trapezoid.py`, replace:
```python
    assert np.allclose(Dense(pts).matrix, general, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
```
with:
```python
    assert np.allclose(Dense(pts).matrix, general, rtol=1e-12, atol=0)


def test_homogeneous_core_keeps_its_digits_where_t_minus_s_is_small():
    """The Abel core e^u K(1, e^u) = 2 e^(2u) / sqrt(e^(2u) - 1), where e^u - 1 would cancel."""
    toeplitz = Sites(builtin.abel(), LOG, order=0).rule().points.toeplitz
    assert toeplitz is not None
    u = np.geomspace(1e-9, 1.0, 50)
    assert np.allclose(toeplitz.core(u), 2 * np.exp(2 * u) / np.sqrt(np.expm1(2 * u)), rtol=1e-14, atol=0)


@pytest.mark.parametrize(
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py tests/test_trapezoid.py`
Expected: `1 failed, 89 passed, 12 deselected`: `test_homogeneous_core_keeps_its_digits_where_t_minus_s_is_small` fails with `AssertionError: assert False`, where the core gives `4.47213578e+04` against `4.47213596e+04` at $u = 10^{-9}$.

- [ ] **Step 3: Take the factors at their distance from `expm1`**

In `src/openconv/kernels/terms.py`, replace:
```python
        d = np.asarray(r, float) - self.point(y)
```
with:
```python
        return self.of(np.asarray(r, float) - self.point(y))

    def of(self, d: np.ndarray) -> np.ndarray:
        """The factor at r - sigma(y) = d."""
```

In `src/openconv/trapezoid.py`, replace:
```python
    """e^u K(1, e^u): a homogeneous kernel times phi'(t) / y^(q + 1) at t - s = u on a log grid."""
    e = np.exp(np.asarray(u, float))
    return e * kernel(np.ones(np.shape(u)), e)
```
with:
```python
    """e^u K(1, e^u): a homogeneous kernel times phi'(t) / y^(q + 1) at t - s = u on a log grid.

    Each factor takes e^u - sigma(1) from expm1, so that the kernel keeps its digits where t - s is small.
    """
    u = np.asarray(u, float)
    e, one = np.exp(u), np.ones(u.shape)
    out = np.zeros(u.shape)
    for term in kernel.terms:
        value = term.coefficient_at(one, e)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for factor in term.factors:
                value = value * factor.of(distance(factor.point(one), u, e))
        out += np.where(inside(kernel.support_of(term), np.zeros(u.shape), u), value, 0.0)
    return e * out


def distance(sigma: np.ndarray, u: np.ndarray, e: np.ndarray) -> np.ndarray:
    """e^u - sigma, as sigma (e^(u - log sigma) - 1) where sigma is real and positive."""
    if np.iscomplexobj(sigma) and np.any(sigma.imag != 0):
        return e - sigma
    sigma = sigma.real
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sigma > 0, sigma * np.expm1(u - np.log(sigma)), e - sigma)
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py tests/test_trapezoid.py`
Expected: `90 passed, 12 deselected`, in about 63 s.

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m slow tests/test_fmm.py`
Expected: `10 passed, 40 deselected, 1 xfailed`, in about 2 min. The five cases of `test_time_and_memory_grow_linearly` build FMMs at $n = 10^6$, and the largest takes about 3.5 GB.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `769 passed, 42 deselected`, in about 171 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/kernels/terms.py src/openconv/trapezoid.py tests/test_fmm.py tests/test_trapezoid.py
git commit -q -m "fix(trapezoid): keep the digits of the homogeneous core where t - s is small" \
  -m "e^u - 1 cancelled, so on a Log grid the FMM kept more pairs near as n grew. Criterion 5 now holds from 10^4 to 10^6 (slow tests); a Gaussian on a Sinh grid does not, which is a spec change for review (xfail)."
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 9: Check T and the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md`
- Local, untracked: `notes/end-corrections.md`, `notes/checks.py`; create `notes/check_t.py` and `notes/out_t.txt`

**Interfaces:**
- Consumes: the whole backend (Tasks 1 to 8); `MACHINE`, `TINY`, `Reference`, `data`, `gauss`, `random_points` and `rule` of `tests/test_fmm.py`, which check T imports.
- Produces: the spec as the user approved it with this plan (see Spec changes for review), and the verdict on math item 7 in the notes.

**Decisions.**
- Check T measures what the tests assert, on six cases of math item 7 at $\varepsilon = u$ and $10^{-8}$: the Gaussian ($\sigma = 0.05$) on Uniform, shared, and on Sinh, per pair; a Gaussian ($\sigma = 0.01$) on random points; `cormack(3)` on Log, shared; $1/(t - s)$ on Uniform with the diagonal left out, and on random points. It prints the worst error in units of $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$ and of the bound, the entries above $10 \varepsilon$ alone, the tails and the error of the dense sum itself.
- Hilbert's kernel is $1/(t - s)$ here, the sign-changing case that item 7 names. The `Sampled` far field arrives with `Sampled` in M5, which checks it.
- The spec edits come last, so they record what Tasks 1 to 8 measured. Only the spec is committed; the notes stay local, as in M0 to M2b.

- [ ] **Step 1: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
4. **Per-output FMM accuracy.** Every FMM output is within $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert$ of the dense result, including the tails of exponentially decaying kernels. This holds on non-uniform source and target points too (Section 19).
```
with:
```markdown
4. **Per-output FMM accuracy.** Every FMM output is within $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert + 10\, u \sum_j \kappa_{ij} \lvert K_{ij} f_j \rvert$ of the exact sum of the float64 terms that the backend keeps, including the tails of exponentially decaying kernels. This holds on non-uniform source and target points too (Section 19).
   - $u$ is the machine epsilon, and $\kappa_{ij} \lvert K_{ij} \rvert = \lvert K_{ij} \rvert + \lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert$ at $(s_i, t_j)$: rounding the points changes each term by that much, so no backend beats the second term.
   - Where the bound underflows, the error is below the smallest normal float.
   - The dense result is no reference at $\varepsilon = u$, since its own error reaches $10.9\, u \sum_j \lvert K_{ij} f_j \rvert$ (check T).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
5. **Scaling.** FMM execute time and memory grow linearly in $N$ from $10^4$ to $10^6$. Per-pair operators take at most twice $70\, N p$ bytes.
```
with:
```markdown
5. **Scaling.** FMM execute time and memory grow linearly in $N$ from $10^4$ to $10^6$: at $10^6$ they are at most $300$ and $200$ times what they are at $10^4$, where the caches still hold the near field. Per-pair operators take at most twice $70\, N p$ bytes. Kernels that decay faster than any exponential, such as the Gaussian, meet this criterion only where they share operators (Section 11).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| `backends` | apply $T$ from kernel values in $t$ at given points with quadrature weights: dense, FMM (Cython), FFT (comparison) | NumPy, SciPy, Cython |
```
with:
```markdown
| `backends` | apply $T$ from kernel values in $t$ at given points with quadrature weights: dense, FMM, FFT (comparison) | NumPy, SciPy |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  backends/        dense.py, fmm.pyx, fft.py (comparison only)
```
with:
```markdown
  backends/        dense.py, fmm.py, fft.py (comparison only)
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
so a NumPy kernel stays within a small factor of a Cython one. The FMM is Cython. Built-in kernels move to Cython only where a plan-time benchmark shows it matters, most likely in the FMM setup.
```
with:
```markdown
so a NumPy kernel stays within a small factor of a Cython one. The FMM is NumPy too (Section 11). Built-in kernels and the FMM move to Cython only where a benchmark shows it matters, most likely in the FMM setup.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
   - the quadrature weights $\omega_j$: $h$, and $0$ at nodes that every output leaves out (grid ends, nodes on constant points);
   - the kernel in $t$ (Section 11), from `value` or from the terms;
   - the declared curves and support boundaries, which set admissibility and the pairs left out on sites;
   - the layout, uniform in $t$ or not, which decides whether operators can be shared and whether the FFT applies.

   The backend sums $\omega_j \tilde K(s_i, t_j) f_j$ over the remaining pairs, with the support applied.
```
with:
```markdown
   - the quadrature weights $\omega_j = h\, \varphi'(t_j)\, S(r_j)$, and $0$ at nodes that every output leaves out (grid ends, nodes on constant points);
   - the scale $1/R(y_i)$ of each target;
   - the kernel at the points, $\tilde K(s, t) = K(\varphi(s), \varphi(t))$, from `value` or from the terms;
   - the pairs left out on sites;
   - the declared curves $t = \tau(s)$ where the kernel is not smooth, which set admissibility: the point of each factor that is no polynomial, and $t = s$ where a support ends;
   - the layout: targets at $t_0 + (i + \theta) h$ and sources at $t_0 + j h$;
   - the Toeplitz form, where the terms are a function of $t - s$ (Section 11), which decides whether operators can be shared and whether the FFT applies.

   The backend sums $\omega_j \tilde K(s_i, t_j) f_j / R(y_i)$ over the remaining pairs, with the support applied.

**Plan time.** Planning takes $0.2$ to $1$ ms per output in M3: $50$ s at $n = 10^5$ for Abel's kernel on a Log grid and $100$ s on a Sinh grid, against $13$ and $18$ ms per execute. For Abel's kernel most of it goes to the rows in $1/n$ (Section 9.3), which the engine interpolates at 40 digits once per output. M4 interpolates them for all sites at once.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Accuracy goal.** The error of each output is about $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$.
```
with:
```markdown
**Accuracy goal.** The error of each output is about $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$, plus the rounding of the points in the kernel (criterion 4).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| FMM | `"auto"` above $n = 2000$ | $N p$ | shared operators: small; per pair: about $70\, N p$ bytes |
```
with:
```markdown
| FMM | `"auto"` above $n = 2000$ | $N p$ | shared operators: small; per pair: $15$ to $30\, N p$ bytes, and $1$ to $3$ kB per point for the near field and the leaves |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Tree.** It is built on coordinates in $t$: the root interval is split into boxes of equal width, and points join boxes by coordinate. Source and target sets are separate, and a box may hold any number of points, including none. On a grid the leaf width is a whole number of steps, so the boxes share their pattern of points and can share operators. v1 builds trees of uniform depth.
- **Expansions.** Chebyshev interpolation with $p$ nodes per box. The order $p$ comes from `eps`, as in openAbel. Targets are the points the planner gives, in v1 the $\theta$-shifted grid points.
- **Exponential shift.** The far field interpolates $\tilde K(s, t)\, e^{\lambda (t - s)}$ with one rate $\lambda$ per side, where $\tilde K(s, t) = K(\varphi(s), \varphi(t))\, \varphi'(t)$ is the kernel in $t$. The separable factor $e^{-\lambda (t - s)}$ goes into the moments and local expansions. The rates are:
  - exact for built-in kernels where they are known;
  - for homogeneous kernels on a Log grid, taken from the kernel's asymptotic powers, which become exponentials in $t$;
  - otherwise, estimated from kernel samples at plan time, as in 2020.
- **Admissibility.** A box pair is far only if both of these hold:
  - no declared curve $t = \tau(s)$, real or complex, and no support boundary comes within about a box size of it;
  - the shifted kernel is resolved on the pair relative to its own size. This is checked on samples at plan time.

  All other pairs are split down to the leaves and become near field. Kernel values that underflow are dropped, as in 2020.
- **Far and near.** The far field and the near field apply separately, and each leaf lists its near zone as intervals in $t$. v1 uses their sum; v2 needs the far field first (Section 19).
- **Sharing.** Some kernels share operators between boxes:
  - difference kernels on Uniform grids;
  - homogeneous kernels on Log grids, where $K(\varphi(s), \varphi(t))\, \varphi'(t)$ is a Toeplitz part in $t - s$ times the diagonal factor $r_0^{\,q + 1} e^{(q + 1) s}$;
  - the mirrored part of a folded kernel, as a second kernel, after reflecting the source boxes.

  Leaving out nodes on sites keeps these structures, because those nodes sit at fixed offsets (the kernel's own point, support boundaries) or at fixed nodes (grid ends, constant points). All other kernels store per-pair operators, about $140$ MB at $N = 10^5$ and $1.4$ GB at $N = 10^6$ with $p = 20$.
- **Code.** Setup and apply are in Cython. A build for free-threaded Python (3.14t) can follow later.
```
with:
```markdown
- **Tree.** It is built on coordinates in $t$: the root interval is split into boxes of equal width, and points join boxes by coordinate. Source and target sets are separate, and a box may hold any number of points, including none. v1 builds trees of uniform depth $\lfloor \log_2 (N/p) \rfloor$.
  - On a layout (Section 10, step 8) every leaf holds the same whole number of steps, and the last leaves are padded beyond the grid. So the leaves share their pattern of points, and one interpolation matrix per rate serves them all.
  - Off a layout the root spans the targets and the sources, in leaves of equal width.
- **Expansions.** Chebyshev interpolation with $p$ nodes per box. The order $p$ comes from `eps`, as in openAbel: $p = \max(4, \lfloor 1 - 0.55 \ln(2 \varepsilon) \rfloor)$, $19$ at the default `eps`. Targets are the points the planner gives, in v1 the $\theta$-shifted grid points.
- **Exponential shift.** The far field interpolates $\tilde K(s, t)\, e^{\lambda (t - s)}$ with one rate $\lambda$ per side, where $\tilde K$ is the kernel at the points (Section 10, step 8). The separable factor $e^{-\lambda (t - s)}$ goes into the moments and local expansions. For every kernel the rates are estimated from kernel samples at plan time, as in 2020: a line fit of $\log \lvert \tilde K \rvert$ over the far half of each side, where the line fits within $1$, and $0$ elsewhere. They are clipped to $40$ over the leaf width. The Gaussian gets the rate $0$.
- **Admissibility.** A pair of boxes $a$ (targets) and $b$ (sources) of width $w$ is far only if all of these hold. They are checked on samples at plan time:
  - every declared curve $t = \tau(s)$, real or complex, for $s$ over box $a$ widened by $w/2$, keeps outside the Bernstein ellipse of parameter $3.7$ around box $b$;
  - the pair holds no pair of points left out on a site;
  - the shift stays within float64: $\lvert \lambda \rvert w / 2 \le 20$, and the pair is not a box with itself where the two sides have different rates;
  - the shifted kernel at the $p \times p$ nodes is finite and resolved relative to each target: its last two Chebyshev coefficients in each variable are at most the floor times its smallest row, where a row of one sign counts its least entry.

  The floor is the largest of $\varepsilon$, $4u$ and the float64 noise of the samples. Samples of one sign whose logarithms spread over $S$ carry the noise $(c S + 1)\, u$, where $c$ is the size of the coordinates in box widths: $(\lvert b - a \rvert + 1)/2$ on a Toeplitz form, and the largest box centre plus $w$, over $w$, otherwise. Below that floor no split helps (check T).

  All other pairs are split down to the leaves and become near field. A pair whose kernel is zero at the nodes and on a $3 \times 3$ grid over the pair, edges included, drops out. That is how kernel values that underflow drop out, as in 2020, before the limit on the shift splits them.
- **Far and near.** The far field and the near field apply separately, and each leaf lists its near zone as intervals in $t$. v1 uses their sum; v2 needs the far field first (Section 19). The near field is a block per offset of leaves on a Toeplitz form, less a sparse matrix of the terms at left-out pairs; a dense block per pair of leaves on a layout otherwise; and a sparse matrix off a layout.
- **Sharing.** Operators are shared on a Toeplitz form: the terms are $\ell_i\, c(t_j - s_i)\, \rho_j$ with $\rho_j = h\, S(r_j)$, and $0$ where the weight is $0$. Then one operator serves every far pair of a level with the same rate and offset $b - a$. There are two such forms:
  - difference kernels on Uniform grids, with $c(v) = K(0, v)$ and $\ell_i = 1/R(y_i)$;
  - homogeneous kernels of degree $q$ on Log grids, where $K(\varphi(s), \varphi(t))\, \varphi'(t)$ is $c(t - s) = e^{t - s} K(1, e^{t - s})$ times $y^{\,q + 1}$, so $\ell_i = y_i^{\,q + 1}/R(y_i)$. Each factor $e^v - \sigma$ comes from `expm1` so that $c$ keeps its digits where $t - s$ is small. Without it $e^v - 1$ cancelled, and on Log grids the FMM kept more pairs near as $N$ grew: 23 offsets of leaves at $N = 10^6$ instead of 4.

  A form also needs every curve at the same offset $\tau(s) - s$ at every target, and $\ell_i$ finite and nonzero. Leaving out nodes on sites keeps these structures, because those nodes sit at fixed offsets (the kernel's own point, support boundaries) or at fixed nodes (grid ends, constant points). The mirrored part of a folded kernel shares operators as a second kernel, after reflecting the source boxes; it arrives with parity in M4.

  All other kernels store an operator per far pair. At $N = 10^5$ with $p = 20$ they take $39$ to $61$ MB, $0.28$ to $0.43$ times $70\, N p$ bytes, and at $10^6$ $0.3$ to $0.5$ GB. A kernel that decays faster than any exponential takes more. The Gaussian gets the rate $0$, so far out its values spread over many orders across a box, and its pairs split down to boxes of about $\sigma^2$ over their distance. With $\sigma = 0.05$ on a Sinh grid its operators take $2.3$ times $70\, N p$ bytes at $N = 2 \times 10^4$ and $23$ times at $10^5$ (criterion 5). Rates that grow with the distance would fix this; they are part of M4.
- **Code.** Setup and apply are NumPy. The apply is batched matrix products over the pairs of each level: at $N = 10^6$ with $p = 20$ it takes $50$ to $220$ ns per point. The setup takes under $1$ s at $10^6$ with shared operators and up to $14$ s with an operator per pair. Cython can follow where a benchmark shows it matters, and so can a build for free-threaded Python (3.14t).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- backends: FMM and FFT against dense, per output; the FMM also against dense on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources;
```
with:
```markdown
- backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against dense, per output; the FMM also on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources, and its growth from $N = 10^4$ to $10^6$ (criterion 5, slow);
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- build: setuptools ($\ge 77$), Cython ($\ge 3.1$) and SciPy ($\ge 1.13$), whose Cython BLAS the FMM uses, as openAbel's does;
```
with:
```markdown
- build: setuptools ($\ge 77$) and Cython ($\ge 3.1$), for modules that a benchmark moves to Cython (Section 5.2). v1 has none so far, so M6 settles the build requirements and whether the wheels need cibuildwheel;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| M3 | FMM | the merged `fmm.pyx`: the tree on coordinates,
```
with:
```markdown
| M3 | FMM | the merged FMM in NumPy: the tree on coordinates,
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
per-site moments at complex points (the shifted digamma forms for kernel 2, the Legendre series for kernel 3), the shipped tables,
```
with:
```markdown
per-site moments at complex points (the shifted digamma forms for kernel 2, the Legendre series for kernel 3), the shipped tables, FMM rates that grow with the distance for kernels that decay faster than any exponential, the rows in $1/n$ for all sites at once,
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Verdicts.** M0 checked every item except 7, which belongs to M3 (notes Section 12, checks K to S):
```
with:
```markdown
**Verdicts.** M0 checked every item except 7, and M3 checked item 7 (notes Section 12, checks K to T):
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Item 8** passes: the limit row
```
with:
```markdown
- **Item 7** passes with criterion 4 as M3 amended it (Section 3). Every output is within $0.56$ of its bound at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included: the Gaussian on Uniform and Sinh grids and on random points, `cormack(3)` on a Log grid, and $1/(t - s)$ on a Uniform grid and on random points (check T). Smaller boxes are not needed as a fallback, since admissibility splits a pair until each target is resolved or below the float64 noise (Section 11). The `Sampled` far field is M5's.
- **Item 8** passes: the limit row
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
and the FMM matches dense on non-uniform points (criterion 4, Section 14).
```
with:
```markdown
and the FMM meets criterion 4 on non-uniform points (Section 14).
```

- [ ] **Step 2: Add check T to the notes**

In `notes/end-corrections.md`, replace:
```markdown
Math checked before implementing (Section 12, verdicts in Section 12.11): two-sided points inside the interval (kernels 4, 7, 9, 10, 17 to 20), complex points near the axis (2, 3; Wu 2024), points that meet a fixed end (8, 11, 16 and data points), the non-integer gap on the atomic grid (Section 7), and the spec's items 5, 6 and 8 to 10.
```
with:
```markdown
Math checked before implementing (Section 12, verdicts in Section 12.11): two-sided points inside the interval (kernels 4, 7, 9, 10, 17 to 20), complex points near the axis (2, 3; Wu 2024), points that meet a fixed end (8, 11, 16 and data points), the non-integer gap on the atomic grid (Section 7), and the spec's items 5 to 10, item 7 in M3.
```

In `notes/end-corrections.md`, replace:
```markdown
## 12. Checks of the spec's math items (M0)
```
with:
```markdown
## 12. Checks of the spec's math items (M0 and M3)
```

In `notes/end-corrections.md`, replace:
```markdown
give a verdict on the math items of spec Section 18, all except item 7. Each check is a module, `check_j.py` to `check_s.py`, with shared helpers in `mlib.py`. `python3 checks.py J` runs one. The outputs are saved in `out_j.txt` to `out_s.txt`, and the numbers below are copied from there.
```
with:
```markdown
give a verdict on the math items of spec Section 18, all except item 7, which check T gives in M3. Each check is a module, `check_j.py` to `check_t.py`, with shared helpers in `mlib.py`. `python3 checks.py J` runs one; check T imports the package and its tests, so it runs as `uv run python checks.py T`. The outputs are saved in `out_j.txt` to `out_t.txt`, and the numbers below are copied from there.
```

In `notes/end-corrections.md`, replace:
```markdown
| 6, Chebyshev in a parameter | P (12.7) | passes, but per-site closed forms serve without a table |
```
with:
```markdown
| 6, Chebyshev in a parameter | P (12.7) | passes, but per-site closed forms serve without a table |
| 7, per-output error of the shifted FMM | T (12.12) | passes with criterion 4 as M3 amended it; the `Sampled` far field is M5's |
```

In `notes/end-corrections.md`, replace:
```markdown
Item 7, the per-output error of the shifted FMM, belongs to M3. M2 ran
```
with:
```markdown
M3 ran item 7 (Section 12.12). M2 ran
```

In `notes/end-corrections.md`, replace:
```markdown
## References
```
with:
```markdown
### 12.12 The per-output error of the shifted FMM (check T, math item 7)

**Question.** Is every output of the FMM of spec Section 11 within criterion 4 of the exact sum, also where the output is tiny? The cases of math item 7 are the Gaussian at long range and kernels that change sign (Cormack, Hilbert). The third case, the far field of `Sampled` kernels, arrives with them in M5, which checks it.

**Setup.** `check_t.py` runs the FMM of M3 at $n = 3000$ on the nine data columns of `tests/test_fmm.py`: data of one sign and of both, blocks at both ends and in the middle, two spikes, a cosine and a narrow bump. It imports the package and the tests, so it runs as `uv run python checks.py T`. The six cases are:

- the Gaussian with $\sigma = 0.05$ on a Uniform grid, with shared operators, and on a Sinh grid ($r_0 = 0.01$), with an operator per pair;
- a Gaussian with $\sigma = 0.01$ on random points: sources $x^2$ for $x$ uniform on $[0, 1]$, 3007 targets uniform on $[-0.2, 1.1]$, random weights;
- `cormack(3)` on a Log grid ($r_0 = 10^{-4}$), with shared operators;
- $1/(t - s)$ on a Uniform grid with the diagonal left out, with shared operators, and on the random points.

The Gaussian and `cormack(3)` on grids take the planner's points at order 0 with $\theta = \tfrac14$ and the result form $\lvert y + 4 \rvert$, so that the targets carry a factor. $1/(t - s)$ on the Uniform grid is a Toeplitz form made by hand, with $\theta = 0$. The reference is the exact sum of the float64 terms that the backend keeps, from a compensated sum (TwoSum), with the terms of a Toeplitz form taken as the backend takes them. An output is in the tail where its $\sum_j \lvert K_{ij} f_j \rvert$ is below $10^{-30}$ of the largest in its column.

**The bound.** At $\varepsilon = u$, the machine epsilon, the FMM misses $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert$ by a factor of up to 24, for two reasons:

- A kernel value carries the rounding of its arguments. Rounding $s$ and $t$ by $u$ changes a term by up to $u \bigl( \lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert \bigr)$, or $u \lvert v\, \partial_v K \rvert$ at $v = t - s$ on a Toeplitz form. For the Gaussian far out this is $u\, v^2 / \sigma^2$ times $\lvert K \rvert$, and $v^2/\sigma^2$ reaches $10^{2}$ to $10^{4}$ here. The FMM takes the kernel at the Chebyshev nodes of its boxes and the dense sum at the points, so the two differ by that much.
- The dense sum is off by up to $10.9\, u \sum_j \lvert K_{ij} f_j \rvert$ itself (BLAS, all six cases from $8.3$ up), so at $\varepsilon = u$ it cannot serve as the reference.

The bound is then $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert + 10\, u \sum_j \kappa_{ij} \lvert K_{ij} f_j \rvert$ against the exact sum, with $\kappa_{ij} \lvert K_{ij} \rvert = \lvert K_{ij} \rvert + \lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert$ from central differences with the relative step $10^{-6}$. Where the bound underflows, the error must be below the smallest normal float. The first term is the FMM's; the second is the kernel's own condition, which no backend beats.

**Admissibility.** The tails pass because of how a pair of boxes becomes far (spec Section 11):

- The shifted kernel is resolved on the pair when its last two Chebyshev coefficients fall below the floor times its smallest row of samples, where a row of one sign counts its least entry. So each target is resolved relative to its own kernel values, not the pair's largest.
- The floor is the larger of $\varepsilon$, $4u$ and the noise of the samples. Float64 samples of one sign whose logs spread over $S$ carry the noise $(c S + 1)\, u$, where $c$ is the size of the coordinates in box widths: $(\lvert b - a \rvert + 1)/2$ on a Toeplitz form, and the largest box centre over the box width otherwise. Below that floor no split helps.

**Results.** The worst error over all outputs and columns, in units of $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$ and of the bound. "Above $10 \varepsilon$" counts the entries (outputs times columns) whose error exceeds the first term alone; "tail" counts the entries in the tail and gives their worst error:

| case | $\varepsilon$ | error / $\varepsilon \sum$ | error / bound | above $10 \varepsilon$ | tail | worst in the tail |
|---|---|---|---|---|---|---|
| Gaussian on Uniform, shared | $u$ | $138.71$ | $0.282$ | $5173$ | $2206$ | $136.45$ |
| | $10^{-8}$ | $0.00$ | $0.000$ | $0$ | | $0.00$ |
| Gaussian on Sinh, per pair | $u$ | $243.72$ | $0.315$ | $2635$ | $8161$ | $2.84$ |
| | $10^{-8}$ | $0.01$ | $0.001$ | $0$ | | $0.00$ |
| Gaussian $\sigma = 0.01$, random points | $u$ | $114.59$ | $0.560$ | $406$ | $14096$ | $14.94$ |
| | $10^{-8}$ | $0.00$ | $0.000$ | $0$ | | $0.00$ |
| `cormack(3)` on Log, shared | $u$ | $9.66$ | $0.483$ | $0$ | $7020$ | $3.43$ |
| | $10^{-8}$ | $0.00$ | $0.000$ | $0$ | | $0.00$ |
| $1/(t - s)$ on Uniform, shared | $u$ | $10.90$ | $0.363$ | $2$ | $1$ | $0.00$ |
| | $10^{-8}$ | $0.01$ | $0.001$ | $0$ | | $0.00$ |
| $1/(t - s)$, random points | $u$ | $35.84$ | $0.323$ | $123$ | $0$ | |
| | $10^{-8}$ | $0.02$ | $0.002$ | $0$ | | |

At $10^{-8}$ the first term alone holds everywhere. At $u$ the Gaussians need the second term, and the sign-changing kernels hardly: `cormack(3)` on Log not at all, since M3 computes the Toeplitz core of homogeneous kernels with `expm1` (spec Section 11). Before that, $e^u - 1$ cancelled near the diagonal, and on Log grids the FMM kept more pairs near as $n$ grew: 23 offsets of leaves at $n = 10^6$ instead of 4. The tests hold the same bound at $n = 3000$ for the built-ins 1, 5, 6, 8 and 12 to 15 on their natural grids and 1 and 12 on a Sinh grid, and at $n = 10^5$ on 50 outputs (slow).

**Verdict.** Math item 7 passes with criterion 4 read as the bound above: every output is within $0.56$ of it at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included. The fallback of spec Section 18, smaller boxes and failing that dense, is not needed, since admissibility already splits a pair until its tail is resolved or below the float64 noise. Spec Sections 3 and 11 take the bound, the reference and the admissibility. The `Sampled` far field is M5's.

## References
```

In `notes/checks.py`, replace:
```python
J to S: check_j.py to check_s.py.
```
with:
```python
J to T: check_j.py to check_t.py; T needs the package, so: uv run python checks.py T.
```

`notes/check_t.py`:
```python
"""Check T (math item 7): the per-output error of the shifted FMM on the kernels the item names, criterion 4."""
import os
import sys
import time
import numpy as np
from mlib import HERE

sys.path.insert(0, os.path.join(HERE, '..', 'tests'))
from test_fmm import MACHINE, TINY, Reference, data, gauss, random_points, rule  # noqa: E402
from openconv import grids  # noqa: E402
from openconv.backends import Layout, Points, Toeplitz  # noqa: E402
from openconv.backends.dense import Dense  # noqa: E402
from openconv.backends.fmm import FMM  # noqa: E402
from openconv.kernels import builtin  # noqa: E402

N = 3000
TAIL = 1e-30   # an output is in the tail where its sum of |K f| is below this times the largest in its column


def hilbert_toeplitz(n=N):
    """1/(t - s) on a Uniform grid with theta = 0, the diagonal left out: the Hilbert kernel without its PV."""
    h, i = 1 / n, np.arange(n)

    def core(u):
        with np.errstate(divide='ignore'):
            return 1 / u

    z = Toeplitz(core, np.ones(n), np.full(n, h), (0j,))
    return Points(i * h, i * h, np.full(n, h), lambda s, t: core(t - s), (i, i), curves=(lambda s: s + 0j,),
                  layout=Layout(0.0, h, 0.0), toeplitz=z)


def hilbert(s, t):
    return 1 / (t - s)


CASES = {
    'gaussian(0.05) on Uniform, shared': lambda: rule(builtin.gaussian(0.05), grids.Uniform(h=1 / N, n=N), 0.25),
    'gaussian(0.05) on Sinh, per pair': lambda: rule(builtin.gaussian(0.05), grids.Sinh(r0=0.01, h=8 / N, n=N), 0.25),
    'gauss(0.01) on random points': lambda: random_points(gauss(0.01)),
    'cormack(3) on Log, shared': lambda: rule(builtin.cormack(3), grids.Log(r0=1e-4, h=12 / N, n=N), 0.25),
    '1/(t - s) on Uniform, diagonal out': hilbert_toeplitz,
    '1/(t - s) on random points': lambda: random_points(hilbert, curves=(lambda s: s + 0j,)),
}


def run():
    print('T. Item 7: the per-output error of the shifted FMM (criterion 4), n = %d, the 9 data columns of the' % N)
    print('   tests; worst error over outputs and columns in units of eps sum |K f|, and of the bound')
    print('   10 eps sum |K f| + 10 u sum kappa |K f|; tail: outputs whose sum |K f| is below %.0e of the column top'
          % TAIL)
    f = data(N)
    print('   %-38s %-6s %9s %9s %7s %9s %6s %8s %6s' % ('case', 'eps', '/eps sum', '/bound', 'kappa', 'tail', 'count',
                                                       'far', 'near'))
    for name, make in CASES.items():
        points = make()
        reference = Reference(points, f)
        plain = reference.plain
        tail = plain < TAIL * plain.max(axis=0)
        dense = Dense(points).apply(f)
        blas = np.abs(dense - reference.exact) / np.maximum(plain, np.finfo(float).tiny)
        for eps in (MACHINE, 1e-8):
            t = time.perf_counter()
            fmm = FMM(points, eps)
            got = fmm.apply(f)
            err = np.abs(got - reference.exact)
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
        print('   %-38s dense (BLAS) against the exact sum: %.1f u sum |K f| at worst' % ('', blas.max() / MACHINE))


if __name__ == '__main__':
    run()
```

- [ ] **Step 3: Run check T and the checks of the notes**

Run:
```bash
cd notes
uv run python checks.py T > out_t.txt; cat out_t.txt
python3 numbers_in_outputs.py
python3 spec_review_checks.py
cd ..
```
Expected: check T throttles itself and prints, in about 15 s (the times in brackets vary):
```text
T. Item 7: the per-output error of the shifted FMM (criterion 4), n = 3000, the 9 data columns of the
   tests; worst error over outputs and columns in units of eps sum |K f|, and of the bound
   10 eps sum |K f| + 10 u sum kappa |K f|; tail: outputs whose sum |K f| is below 1e-30 of the column top
   case                                   eps     /eps sum    /bound   kappa      tail  count      far   near
   gaussian(0.05) on Uniform, shared      u         138.71     0.282    5173    136.45   2206     5896  19.7%  (0.0 s)
   gaussian(0.05) on Uniform, shared      1e-8        0.00     0.000       0      0.00   2206    23906   6.2%  (0.0 s)
                                          dense (BLAS) against the exact sum: 10.9 u sum |K f| at worst
   gaussian(0.05) on Sinh, per pair       u         243.72     0.315    2635      2.84   8161     1016  28.5%  (0.2 s)
   gaussian(0.05) on Sinh, per pair       1e-8        0.01     0.001       0      0.00   8161     3249  28.8%  (0.2 s)
                                          dense (BLAS) against the exact sum: 10.4 u sum |K f| at worst
   gauss(0.01) on random points           u         114.59     0.560     406     14.94  14096      419  41.5%  (0.4 s)
   gauss(0.01) on random points           1e-8        0.00     0.000       0      0.00  14096     2574  39.2%  (0.4 s)
                                          dense (BLAS) against the exact sum: 10.7 u sum |K f| at worst
   cormack(3) on Log, shared              u           9.66     0.483       0      3.43   7020      377   3.8%  (0.0 s)
   cormack(3) on Log, shared              1e-8        0.00     0.000       0      0.00   7020      688   2.3%  (0.0 s)
                                          dense (BLAS) against the exact sum: 8.7 u sum |K f| at worst
   1/(t - s) on Uniform, diagonal out     u          10.90     0.363       2      0.00      1     1130   3.8%  (0.0 s)
   1/(t - s) on Uniform, diagonal out     1e-8        0.01     0.001       0      0.00      1     3204   2.7%  (0.0 s)
                                          dense (BLAS) against the exact sum: 9.4 u sum |K f| at worst
   1/(t - s) on random points             u          35.84     0.323     123         -      0      990   2.8%  (0.0 s)
   1/(t - s) on random points             1e-8        0.02     0.002       0         -      0     2658   2.1%  (0.0 s)
                                          dense (BLAS) against the exact sum: 8.3 u sum |K f| at worst
```
Then `541 numbers in Section 12; not in any output: none`, and `PASS test_not_run_complete`, `PASS test_order_thresholds`, `2/2 passed`.

- [ ] **Step 4: Run every test**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `810 passed, 1 xfailed`, in about 9 min. It runs the slow tests too, among them the five FMMs at $n = 10^6$.

- [ ] **Step 5: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): amend criteria 4 and 5 and describe the FMM of M3" \
  -m "Math item 7 passes (check T). The FMM is NumPy; M4 takes rates that grow with the distance and the rows in 1/n for all sites."
git log --oneline -1
git status --short
```
Expected: the commit hooks pass or skip, and the new commit; `git status --short` prints nothing. This ends M3.
