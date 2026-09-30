# M2b: Core on the Dense Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the core of openConv on the dense backend, the second half of milestone M2 (spec Section 17). A user declares a kernel by its terms, plans it on a grid with `oc.Conv`, and applies the plan with `execute`. The built-ins 1, 5, 6, 8 and 12 to 15 meet criteria 2 and 3 on their natural grids, and the Abel kernels agree with openAbel (criterion 7).

**Architecture:** M2b builds on the weight engine of M2a (`openconv.weights`) and reaches it through `tables.weights` and `prefetch`. A plan computes $g = T f + C f$ (spec Section 10). The planner finds the sites of every output, takes their weights from the engine and puts them into the sparse matrix $C$. $T$ is the plain trapezoidal sum, which a backend evaluates on points. The seven modules are:

- `grids.py`: the grids and their maps (Section 7);
- `kernels/terms.py`: power and log factors, terms, kernels and their flags (Section 6.1);
- `forms.py`: data and result forms (Section 8);
- `backends/`: the points a backend takes, the choice of backend, and the dense backend (Sections 5.3 and 11);
- `trapezoid.py`: the sites, stencils and weights of every output, and the points of $T$ (Section 10);
- `plan.py`: `Conv` and `execute`, with the input checks (Sections 5.3, 12 and 13);
- `kernels/builtin.py`: the built-ins 1, 5, 6, 8 and 12 to 15 (Section 6.5).

**Tech Stack:** Python 3.12 to 3.14, NumPy, SciPy (`scipy.sparse`, `scipy.special`), mpmath for the references in the tests, openAbel 0.7.0 for the cross-check, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 1 to 3 (criteria 2, 3 and 7), 5 to 8, 10 to 14, 17 and 19. The checks that the tests cite (F, G, M and S) are in `notes/end-corrections.md`, which is local and untracked.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of master `2900973` with Python 3.14.2 and the repository's pre-commit hooks installed. The Expected lines come from that run, and `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed after every task. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`). The timings in the Expected lines are throttled. They include computing the moments: every test session starts with an empty moment cache of its own (`tests/conftest.py`), and the module fixtures fill it with `prefetch` on the 16 cores that `taskset` leaves. On 4 cores (`taskset -c 8-11`) the default suite of Task 8 takes about 164 s instead of 117 s.

**Terms.** A grid has the nodes $t_j = t_0 + j h$, $j = 0, \dots, n - 1$, and the points $r_j = \varphi(t_j)$ under its map $\varphi$. A plan's outputs sit at $y_i = \varphi(t_0 + (i + \theta) h)$, where $\theta$ is `output_shift`. A kernel $K(y, r)$ is a sum of terms, and each term is a coefficient times factors $\lvert r - \sigma(y) \rvert^\alpha$ at declared points $\sigma(y)$. A data form $S(r)$ and a result form $R(y)$ are products of such factors at fixed points: `execute` takes samples of $f/S$ and returns samples of $g/R$. A site is a place where the integrand in $t$ is not smooth. It is a declared point of a term (a kernel point), a point of the data form (a data point), or a range end (a grid end, or the boundary $r = y$ of a support). Each site gets a stencil of about $k$ nodes, where $k$ is `order`, and weights from the engine. A meeting point is where sites meet as $y$ moves, such as $y$ and the grid start at $y = 0$ for kernel 8. The observed order between the steps $h$ and $h/2$ is $\log_2(E_h / E_{h/2})$ for the errors $E$. In the tests, "near" means within a fixed distance of a meeting point or grid end, where criterion 3 applies; "far" means the other outputs, where criterion 2 applies.

## Global Constraints

- Accuracy (Section 1): "**Accuracy is per output.** The error of each output is about $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$, relative to what contributes to that output and not to the largest output."
- Data (Section 2): "Data of shape `(n,)` or `(n, m)`, real or complex. Kernels are real."
- Criterion 2 (Section 3): "**Order.** For every built-in kernel on every grid it supports, with smooth reference data, the observed order between $h$ and $h/2$, at the outputs a fixed distance from every meeting point (Section 8), is at most $0.3$ below the order the rule predicts for the least regular site ($k + 1 + \alpha$, with the error divided by $\lvert \log h \rvert^{p}$ at sites with $p$ log factors), until the data resolution or rounding limits it." M2b checks it on the natural grids; the other grids are M4's.
- Criterion 3 (Section 3): "**Uniform accuracy.** Near merging points, grid ends and declared points the accuracy is uniform in the number of steps $n$ to the meeting: the largest error over the outputs within a fixed distance of it has an observed order of at least $k - 0.3$ between $h$ and $h/2$ (check M)." Task 7 gives it the rounding clause of criterion 2, since at order 10 on Log rounding comes first, and holds that case to tolerances.
- Criterion 7 (Section 3): "**Cross-check.** The Abel built-ins agree with openAbel within the tolerances of both."
- Layers (Sections 5.1 and 19): "The weight engine knows nothing of grids, kernels or data. The backends know nothing of grids or correction weights: they take points and quadrature weights. Both can be tested alone." "**Backends take points.** A backend gets targets, sources with quadrature weights, the kernel in $t$, the declared curves and the layout, never a grid (Sections 10 and 11)."
- Planning (Section 5.2): "Planning is Python. Kernels are vectorized callables evaluated on whole arrays, and only at plan time, so a NumPy kernel stays within a small factor of a Cython one."
- The plan (Section 5.3): `conv = oc.Conv(kernel, grid, order=6, output_shift=0.0, eps=1e1 * machine_epsilon, parity=None, backend="auto", data=None, result=None)`, where `order` is "$k$, from 0 to 19. Order 0 gives the plain sum without corrections, for comparisons", `output_shift` is "$\theta$: outputs sit at $\varphi(t_0 + (i + \theta) h)$, with $0 \le \theta < 1$", and `"auto"` means "dense up to $n = 2000$, FMM above". "`conv.y`: the output points in $r$." "`conv.output_grid`: the grid of the outputs, to use as the next plan's grid in a chain."
- Kernels (Section 6): "Kernel objects hold no grid, and planning does not change them: a plan keeps its own fits, samples and flag checks. So one kernel serves plans on several grids, and later on panels (Section 19)." Rule 4 (Section 6.2): "A term's coefficient must be smooth over the stencil at every site where the term is corrected. This includes a few nodes past its support boundary, because stencils use nodes on both sides of a site where data exists there."
- Built-ins (Section 6.5): "Kernels 12 and 15 declare the zero of $2r$ at $r = 0$, as the hand-made Abel kernel of Section 5.3 does, and kernel 14 declares its pole there for $n \ge 2$." "**References.** Every closed-form reference agrees with mpmath quadrature at $y = 0.3$ and $1.7$." "Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15)".
- Forms (Section 8): "Each term's coefficient gains the factor $1/R(y)$". "`extra` lists the families that $g/R$ still carries. In this plan it does not change the numbers: it is there for the next plan in a chain".
- The rule (Section 10): "$C$ is a `scipy.sparse` CSR matrix with about $k$ entries per site and a few sites per output." "A site is skipped only when its entries underflow. The per-output accuracy goal rules out dropping entries that are small but nonzero." "If a local problem diverges, for example when the exponents of points that coincide at an output add up to $-1$ or less, the planner raises (Section 13)." "The backend sums $\omega_j \tilde K(s_i, t_j) f_j$ over the remaining pairs, with the support applied."
- Execute (Section 12): "`g = conv.execute(f)` computes $T f + C f$." "`f` has shape `(n,)` or `(n, m)` and is real or complex. Other dtypes are converted to `float64` or `complex128`. Input that NumPy cannot read as a numeric array, such as a callable, raises `TypeError`, so that v2 can give it a meaning (Section 19)." "The result has the shape of `f`." "With a data form, `f` holds samples of $f/S$. With a result form, the result holds samples of $g/R$." "`execute` calls no kernel. It applies $T$ on the backend and $C$ with `scipy.sparse`." "A plan holds no state that `execute` changes, so one plan can run in several threads."
- Errors (Section 13): "`Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change." "**Divergent outputs.** An example is the inverse Abel kernel at $y = 0$ with $\theta = 0$, where the message suggests `output_shift=0.5`." "**Unmappable points:** a declared point that the map cannot send to $t$." "`execute` raises `ValueError` if the length of the data does not match the grid, and `TypeError` for input that is not a numeric array."
- Tests (Section 14): "tolerances are 5 times the measured error, rounded up to a power of ten. Errors are measured per output, relative to the output, or to $\sum_j \lvert K_{ij} f_j \rvert$ where the integrand changes sign. So the tails are tested too." "**Accuracy matrix.** Every built-in runs on every grid it supports, for $k \in \{2, 6, 10\}$ and $\theta \in \{0, \tfrac12\}$, against its reference. The default run covers each kernel on its natural grid. The full matrix is marked slow. Uniform accuracy (criterion 3) is tested as the largest error over the outputs within a fixed distance of each meeting point, at two step sizes." "**openAbel cross-check.** When openAbel is installed, an optional test dependency, the Abel kernels are compared with its transforms, including mode $-2$."
- Scope: what lies beyond M2b raises `NotImplementedError` naming its milestone: the FMM backend and `"auto"` above $n = 2000$ (M3); parity, kernels with `value`, complex points within reach, log factors at sites, and points outside the range of the integral that a declared point's correction would sum over (M4); extra families of the data and limit rows (M5); the FFT backend (M6). The grid lists of the built-ins, the full accuracy matrix, the other built-ins, `summary` and `estimate_error` are M4's (Section 17).
- Package: `openconv.__all__` becomes `["Conv", "Form", "Kernel", "Term", "grids", "kernels", "log", "power"]` in Task 5, and `tests/test_package.py::test_public_api_is_empty_until_m2` becomes `test_public_api_holds_the_core`. The dependency group `crosscheck` (`openabel==0.7.0`) arrives in Task 8 as a default group.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check` and `ty check src tests`. pytest runs with `-m 'not slow' --strict-markers`, and the slow workflow with `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it.
- Git: the branch `m2b-core-on-dense` from an up-to-date master, with one commit per task and no attribution lines in commit messages. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **Data that is not a float array.** Lists, integers, booleans, float32, complex64 and object arrays of numbers such as fractions must come back as float64 or complex128 results. A callable, strings or a ragged list must raise `TypeError` (Section 12), not a NumPy error from inside the backend or silent garbage. Pinned in Task 5, Step 1 (`test_execute_reads_numeric_input_as_float64`, `test_execute_rejects`).
2. **The last output past the grid end.** With `output_shift=0.5` the last output lies half a step beyond the last node. Its integral stops at the grid end, and the site at that end must hold the output's point, so the result is the integral up to the end and not a wild value. Pinned in Task 4, Step 1 (`test_output_past_the_grid_end_holds_its_point_at_the_end`).
3. **One kernel in plans on two grids.** Planning must not change the kernel (Section 6), so a plan on a Log grid leaves an earlier plan's results on a Uniform grid as they were. Pinned in Task 5, Step 1 (`test_one_kernel_serves_plans_on_two_grids_unchanged`).
4. **A kernel that is infinite where it declares no point**, such as a coefficient $1/(r - 0.5)$. `Conv` must raise a `ValueError` naming the $(y, r)$ where it happened (Section 13), not return infinities or NaNs. Pinned in Task 3, Step 1 (`test_non_finite_value_at_a_kept_pair_names_it`) and Task 5, Step 1 (`test_conv_rejects[not-finite]`).
5. **One plan in several threads.** `execute` must change no state (Section 12), so threads give the same results as serial calls. Pinned in Task 5, Step 1 (`test_one_plan_runs_in_several_threads`).

---

### Task 1: Grids and their maps

**Files:**
- Create: `src/openconv/grids.py`
- Test: `tests/test_grids.py`
- Add to git: `docs/superpowers/plans/2026-09-29-m2b-core-on-dense.md`

**Interfaces:**
- Consumes: nothing.
- Produces, in `openconv.grids`:
  - `type Function = Callable[..., np.ndarray]` and `MIN_NODES = 2`.
  - `Map(phi: Function, dphi: Function, inverse: Function, quotient: Function | None = None)`, frozen. The three callables are vectorized and take complex arguments. `ratio(t, tau) -> np.ndarray` is the difference quotient $(\varphi(t) - \varphi(\tau)) / (t - \tau)$ for real arguments, and $\varphi'(\tau)$ where $\lvert t - \tau \rvert \le 10^{-12} \max(1, \lvert \tau \rvert)$.
  - The maps `linear()`, `exponential(r0)`, `hyperbolic(r0)` and `shifted_exponential(r0)`, each with a closed-form quotient.
  - `Grid`, the base of the grids, with the fields `h: float`, `n: int`, `t0: float` and `map: Map`, the properties `t` ($t_0 + h \cdot$ `arange(n)`) and `r` ($\varphi(t)$), and `shifted(theta: float) -> Self`, the grid of the outputs $\theta$ steps on in $t$.
  - The frozen dataclasses `Uniform(h=0.01, n=1000, start=0.0)`, `Log(r0=1e-6, h=0.02, n=1500)`, `Sinh(r0=0.01, h=0.02, n=800, t0=0.0)`, `Atomic(r0=0.01, h=0.02, n=800, t0=0.0)` and `Mapped(phi, dphi, inverse, h=0.01, n=1000, t0=0.0)`, as in spec Section 7. They raise `ValueError` for a step or scale that is not a positive finite number, for an `n` that is not an integer of at least 2, and for a `Mapped` map that is not increasing and finite on the grid. They raise `TypeError` for a `Mapped` map whose parts are not callables.

**Decisions.**
- The grids are frozen dataclasses, and `shifted` returns a grid of the same kind: `Uniform` moves its `start`, and `Log` multiplies its `r0` by $e^{\theta h}$. So `conv.output_grid` can be the next plan's grid (Section 5.3). The map takes no part in comparisons, so two grids with equal parameters are equal.
- The inverses take complex values, so a point below the range of a map goes to complex $t$. For example, $-y$ on a Log grid lies at $t = s + \mathrm{i} \pi$ (check G). The planner uses this in Task 4 to tell how far such a point is from the real axis.
- `ratio` uses closed forms where the map has them (`exprel`, and a sinhc built from it), so the difference quotient keeps full precision for points that are close. Task 4 writes a factor $\lvert \varphi(t) - \varphi(\tau) \rvert^\alpha$ as $\lvert t - \tau \rvert^\alpha$ times the smooth $\lvert$`ratio`$\rvert^\alpha$.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'`, `Your branch is up to date with 'origin/master'.` and `Already up to date.` (or a fast-forward over Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-09-29-m2b-core-on-dense.md` only; then the last commit `2900973 fix(weights): hold a lock wherever the shared precision is set` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m2b-core-on-dense`
Expected: `Switched to a new branch 'm2b-core-on-dense'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-09-29-m2b-core-on-dense.md
git commit -q -m "docs: add the M2b plan (core on the dense backend)"
git log --oneline -1
```
Expected: the new commit `docs: add the M2b plan (core on the dense backend)`.

- [ ] **Step 3: Write the failing tests**

`tests/test_grids.py`:
```python
"""Grids and maps (spec Section 7): nodes, maps, complex inverses, difference quotients and output grids."""

import numpy as np
import pytest

from openconv import grids

GRIDS = [
    grids.Uniform(h=0.1, n=12, start=-0.4),
    grids.Log(r0=1e-3, h=0.2, n=12),
    grids.Sinh(r0=0.05, h=0.2, n=12, t0=0.3),
    grids.Atomic(r0=0.05, h=0.2, n=12, t0=0.1),
    grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=0.2, n=12, t0=-1.0),
]
IDS = ["uniform", "log", "sinh", "atomic", "mapped"]


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_nodes_are_uniform_in_t_and_mapped_to_r(grid):
    assert np.allclose(grid.t, grid.t0 + grid.h * np.arange(grid.n), rtol=0, atol=1e-15)
    assert np.array_equal(grid.r, grid.map.phi(grid.t))
    assert np.all(np.diff(grid.r) > 0)


def test_each_grid_has_its_map():
    t = np.array([0.0, 0.5])
    assert np.array_equal(grids.Uniform(start=2.0).r[:2], [2.0, 2.01])
    assert np.allclose(grids.Log(r0=2.0).map.phi(t), 2.0 * np.exp(t))
    assert np.allclose(grids.Sinh(r0=2.0).map.phi(t), 2.0 * np.sinh(t))
    assert np.allclose(grids.Atomic(r0=2.0).map.phi(t), 2.0 * np.expm1(t))


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_derivative_matches_a_central_difference(grid):
    t, d = grid.t, 1e-6
    fd = (grid.map.phi(t + d) - grid.map.phi(t - d)) / (2 * d)
    assert np.allclose(grid.map.dphi(t), fd, rtol=1e-8, atol=0)


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_inverse_undoes_the_map_on_real_and_complex_points(grid):
    assert np.allclose(grid.map.inverse(grid.r), grid.t, rtol=0, atol=1e-13)
    z = np.array([0.3 + 0.2j, -1.7 + 0.1j, 2.5 - 0.4j])
    assert np.allclose(grid.map.phi(grid.map.inverse(z)), z, rtol=1e-13, atol=0)


def test_points_below_the_range_of_the_map_go_to_complex_t():
    assert np.allclose(grids.Log(r0=1.0).map.inverse(np.array([-2.0])), np.log(2.0) + 1j * np.pi)
    assert np.allclose(grids.Atomic(r0=1.0).map.inverse(np.array([-3.0])), np.log(2.0) + 1j * np.pi)
    assert grids.Log(r0=1.0).map.inverse(np.array([0.0]))[0] == -np.inf
    assert grids.Atomic(r0=1.0).map.inverse(np.array([-1.0]))[0] == -np.inf


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_ratio_is_the_difference_quotient_and_the_derivative_where_points_meet(grid):
    t, tau = grid.t[:, None], grid.t[None, 3:5] + 0.07
    naive = (grid.map.phi(t) - grid.map.phi(tau)) / (t - tau)
    assert np.allclose(grid.map.ratio(t, tau), naive, rtol=1e-12, atol=0)
    assert np.allclose(grid.map.ratio(grid.t, grid.t), grid.map.dphi(grid.t), rtol=1e-15, atol=0)


@pytest.mark.parametrize("grid", GRIDS[:4], ids=IDS[:4])
def test_ratio_keeps_full_precision_for_close_points(grid):
    tau = grid.t[5]
    t = tau + 1e-9
    exact = grid.map.dphi(tau + 0.5e-9)  # the quotient of an analytic map, to O(d^2)
    assert abs(grid.map.ratio(np.array([t]), np.array([tau]))[0] / exact - 1) < 1e-15


@pytest.mark.parametrize("grid", GRIDS, ids=IDS)
def test_output_grid_sits_theta_steps_on(grid):
    out = grid.shifted(0.5)
    assert type(out) is type(grid)
    assert (out.h, out.n) == (grid.h, grid.n)
    assert np.allclose(out.r, grid.map.phi(grid.t + 0.5 * grid.h), rtol=1e-14, atol=0)


def test_log_output_grid_is_a_fixed_ratio():
    out = grids.Log(r0=1e-3, h=0.2, n=12).shifted(0.5)
    assert out.r0 == pytest.approx(1e-3 * np.exp(0.1), rel=1e-15)
    assert out.t0 == 0.0


@pytest.mark.parametrize(
    ("make", "kwargs", "error", "message"),
    [
        (grids.Uniform, {"h": 0.0}, ValueError, "h must be a positive finite number"),
        (grids.Uniform, {"h": np.inf}, ValueError, "h must be a positive finite number"),
        (grids.Uniform, {"n": 1}, ValueError, "n must be an integer >= 2"),
        (grids.Uniform, {"n": 2.5}, ValueError, "n must be an integer >= 2"),
        (grids.Uniform, {"start": np.nan}, ValueError, "start must be a finite number"),
        (grids.Log, {"r0": 0.0}, ValueError, "r0 must be a positive finite number"),
        (grids.Sinh, {"r0": -1.0}, ValueError, "r0 must be a positive finite number"),
        (grids.Atomic, {"t0": np.inf}, ValueError, "t0 must be a finite number"),
        (grids.Mapped, {"phi": np.sinh, "dphi": 1.0, "inverse": np.arcsinh}, TypeError, "must be callables"),
        (grids.Mapped, {"phi": np.negative, "dphi": np.negative, "inverse": np.negative}, ValueError, "increasing"),
    ],
)
def test_grid_rejects(make, kwargs, error, message):
    with pytest.raises(error, match=message):
        make(**kwargs)
```

- [ ] **Step 4: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_grids.py`
Expected: `1 error`: collecting `tests/test_grids.py` fails with `ImportError: cannot import name 'grids' from 'openconv'`.

- [ ] **Step 5: Write the grids**

`src/openconv/grids.py`:
```python
"""Grids (spec Section 7): nodes t_j = t0 + j h, uniform in t, and points r_j = phi(t_j) under a map."""

import math
import operator
from collections.abc import Callable
from dataclasses import Field, dataclass, field, replace
from typing import Any, ClassVar, Self

import numpy as np
from scipy.special import exprel

type Function = Callable[..., np.ndarray]

MIN_NODES = 2


@dataclass(frozen=True)
class Map:
    """r = phi(t) with phi', its inverse and the difference quotient, vectorized and complex-capable (spec 7)."""

    phi: Function
    dphi: Function
    inverse: Function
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


def _real(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, float)


def _sinhc(x: np.ndarray) -> np.ndarray:
    return (exprel(x) + exprel(-x)) / 2


def _log(z: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.emath.log(z)


def _log1p(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z)
    with np.errstate(divide="ignore"):
        return np.log1p(z.astype(complex)) if np.iscomplexobj(z) or np.any(z < -1) else np.log1p(z)


def linear() -> Map:
    """phi(t) = t."""
    return Map(
        phi=np.asarray,
        dphi=lambda t: np.ones(np.shape(t)),
        inverse=np.asarray,
        quotient=lambda t, tau: np.ones(np.broadcast_shapes(np.shape(t), np.shape(tau))),
    )


def exponential(r0: float) -> Map:
    """phi(t) = r0 e^t."""
    return Map(
        phi=lambda t: r0 * np.exp(t),
        dphi=lambda t: r0 * np.exp(t),
        inverse=lambda r: _log(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.exp(_real(tau)) * exprel(_real(t) - _real(tau)),
    )


def hyperbolic(r0: float) -> Map:
    """phi(t) = r0 sinh t."""
    return Map(
        phi=lambda t: r0 * np.sinh(t),
        dphi=lambda t: r0 * np.cosh(t),
        inverse=lambda r: np.arcsinh(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.cosh((_real(t) + _real(tau)) / 2) * _sinhc((_real(t) - _real(tau)) / 2),
    )


def shifted_exponential(r0: float) -> Map:
    """phi(t) = r0 (e^t - 1)."""
    return Map(
        phi=lambda t: r0 * np.expm1(t),
        dphi=lambda t: r0 * np.exp(t),
        inverse=lambda r: _log1p(np.asarray(r) / r0),
        quotient=lambda t, tau: r0 * np.exp(_real(tau)) * exprel(_real(t) - _real(tau)),
    )


def _positive(name: str, x: float) -> float:
    if not (math.isfinite(x) and x > 0):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}")
    return float(x)


def _finite(name: str, x: float) -> float:
    if not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    return float(x)


def _count(n: int) -> int:
    try:
        count = operator.index(n)
    except TypeError:
        count = 0
    if isinstance(n, bool) or count < MIN_NODES:
        raise ValueError(f"n must be an integer >= {MIN_NODES}, got {n!r}")
    return count


class Grid:
    """n nodes t_j = t0 + j h and their points r_j = phi(t_j) (spec Section 7)."""

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]
    h: float
    n: int
    t0: float
    map: Map

    @property
    def t(self) -> np.ndarray:
        return self.t0 + self.h * np.arange(self.n)

    @property
    def r(self) -> np.ndarray:
        return self.map.phi(self.t)

    def shifted(self, theta: float) -> Self:
        """The grid of the outputs, theta steps on in t."""
        return replace(self, t0=self.t0 + theta * self.h)

    def _check(self) -> None:
        object.__setattr__(self, "h", _positive("h", self.h))
        object.__setattr__(self, "n", _count(self.n))


@dataclass(frozen=True)
class Uniform(Grid):
    """r_j = start + j h."""

    h: float = 0.01
    n: int = 1000
    start: float = 0.0
    t0: float = field(init=False, repr=False)
    map: Map = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._check()
        object.__setattr__(self, "start", _finite("start", self.start))
        object.__setattr__(self, "t0", self.start)
        object.__setattr__(self, "map", linear())

    def shifted(self, theta: float) -> Self:
        return replace(self, start=self.start + theta * self.h)


@dataclass(frozen=True)
class Log(Grid):
    """r_j = r0 e^(j h); the output shift is a fixed ratio."""

    r0: float = 1e-6
    h: float = 0.02
    n: int = 1500
    t0: float = field(init=False, repr=False)
    map: Map = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._check()
        object.__setattr__(self, "r0", _positive("r0", self.r0))
        object.__setattr__(self, "t0", 0.0)
        object.__setattr__(self, "map", exponential(self.r0))

    def shifted(self, theta: float) -> Self:
        return replace(self, r0=self.r0 * math.exp(theta * self.h))


@dataclass(frozen=True)
class Sinh(Grid):
    """r_j = r0 sinh(t0 + j h)."""

    r0: float = 0.01
    h: float = 0.02
    n: int = 800
    t0: float = 0.0
    map: Map = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._check()
        object.__setattr__(self, "r0", _positive("r0", self.r0))
        object.__setattr__(self, "t0", _finite("t0", self.t0))
        object.__setattr__(self, "map", hyperbolic(self.r0))


@dataclass(frozen=True)
class Atomic(Grid):
    """r_j = r0 (e^(t0 + j h) - 1)."""

    r0: float = 0.01
    h: float = 0.02
    n: int = 800
    t0: float = 0.0
    map: Map = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._check()
        object.__setattr__(self, "r0", _positive("r0", self.r0))
        object.__setattr__(self, "t0", _finite("t0", self.t0))
        object.__setattr__(self, "map", shifted_exponential(self.r0))


@dataclass(frozen=True)
class Mapped(Grid):
    """r_j = phi(t0 + j h) for a user map: vectorized, analytic, complex-capable and increasing on the real axis."""

    phi: Function
    dphi: Function
    inverse: Function
    h: float = 0.01
    n: int = 1000
    t0: float = 0.0
    map: Map = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not all(callable(f) for f in (self.phi, self.dphi, self.inverse)):
            raise TypeError("phi, dphi and inverse must be callables")
        self._check()
        object.__setattr__(self, "t0", _finite("t0", self.t0))
        object.__setattr__(self, "map", Map(self.phi, self.dphi, self.inverse))
        r = self.r
        if not (np.all(np.isfinite(r)) and np.all(np.diff(r) > 0)):
            raise ValueError("phi must be increasing and finite on the grid")
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_grids.py`
Expected: `42 passed`.

- [ ] **Step 7: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `427 passed, 30 deselected`, in about 52 s.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/grids.py tests/test_grids.py
git commit -q -m "feat(grids): add the grids and their maps"
git log --oneline -1
```
Expected: `22 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 2: Kernels by terms, and forms

**Files:**
- Create: `src/openconv/kernels/__init__.py`, `src/openconv/kernels/terms.py`, `src/openconv/forms.py`
- Test: `tests/test_kernels.py`, `tests/test_forms.py`

**Interfaces:**
- Consumes: nothing.
- Produces, in `openconv.kernels.terms`, re-exported by `openconv.kernels` (`__all__ = ["Kernel", "Power", "Term", "log", "power"]`):
  - `type Point = float | complex | Callable[[np.ndarray], np.ndarray]` and `type Coefficient = float | Callable[[np.ndarray, np.ndarray], np.ndarray | float]`; `SUPPORTS = ("all", "r > y", "r < y")`, `TOLERANCE = 1e-6` and `SCALE = 1.25`.
  - `Power(alpha: float, at: Point, odd: bool = False, logs: int = 0)`, frozen: the factor $\lvert r - \sigma(y) \rvert^\alpha$, times $\operatorname{sign}(r - \sigma)$ if `odd` and times $(\log \lvert r - \sigma \rvert)^{\text{logs}}$. `point(y) -> np.ndarray` gives $\sigma(y)$ on the shape of `y`, and `__call__(y, r) -> np.ndarray` the factor. A complex point stands for itself and its conjugate.
  - `power(alpha, at, *, odd=False, logs=0) -> Power`, which checks its inputs, and `log(at) -> Power`, the same as `power(0, at, logs=1)`.
  - `inside(support: str, y, r) -> np.ndarray`: where the pairs $(y, r)$ lie in the support.
  - `Term(coefficient: Coefficient, *factors: Power, support: str | None = None)`, frozen, with the fields `coefficient`, `factors: tuple[Power, ...]` and `support`; `coefficient_at(y, r) -> np.ndarray`, the real coefficient on the broadcast pairs; and `__call__(y, r)`, the coefficient times the factors.
  - `Kernel(*terms: Term, value=None, support="all", difference=False, homogeneous=None)`, frozen, with the fields `terms`, `value`, `support`, `difference` and `homogeneous: float | None`; `support_of(term) -> str`, the term's support or else the kernel's; `__call__(y, r)`, the sum of the terms, each zero outside its support; and `check_flags(y, r) -> None`, which raises `ValueError` at the first sample pair where a declared flag fails.
- Produces, in `openconv.forms`: `Form(*factors: Power, extra: Iterable[Power] = ())`, frozen, with the fields `factors` and `extra` (tuples of `Power` at constant points) and `__call__(x) -> np.ndarray`, the product of the factors at `x`. An empty form is 1.

**Decisions.**
- `odd` and `logs` are keyword-only, so a point is never read as a flag. Each check names the argument and the value it got. A wrong kind of object raises `TypeError`: a factor or term made some other way, a point that is neither a number nor a callable, a `value` that is not callable, a `difference` that is not a bool. A wrong value raises `ValueError`: an exponent that is not a finite real number, a point that is not finite, `logs` that is not an integer of at least 0, an unknown support, a `homogeneous` that is not finite, and an odd factor at a complex point (Section 6.1).
- A coefficient that returns complex values raises `ValueError` when it is evaluated, since kernels are real (Section 2).
- A term's own support overrides the kernel's (Section 6.1). `Kernel.__call__` sets each term to zero outside its support, so a pole on the boundary of a support gives no infinity inside it.
- The flag checks compare the kernel with itself moved by $c = \tfrac14\,\text{span} + 0.1$ (`difference`) or scaled by 1.25 (`homogeneous`), at the relative tolerance $10^{-6}$, and skip pairs where either value is not finite. They run at plan time on sample points (Task 5), because a kernel holds no grid (Section 6).
- `value` is accepted and kept, so declarations follow Section 6.1, but plans with it raise until M4 (Task 5).
- Forms take only factors at constant points; a callable point raises `TypeError`. `extra` is kept as declared: the planner raises for a data form with `extra` (M5, Task 4), and a result form's `extra` changes no numbers (Section 8).

- [ ] **Step 1: Write the failing tests**

`tests/test_kernels.py`:
```python
"""Kernel declarations (spec Section 6.1): factors, terms, supports and the flags checked on samples."""

import numpy as np
import pytest

from openconv.kernels import Kernel, Power, Term, log, power

Y = np.array([[0.3], [1.1], [2.0]])
R = np.array([[0.1, 0.7, 1.1, 1.6, 2.4]])


def test_power_is_a_factor_at_a_point():
    f = power(-0.5, at=1.0)
    assert f == Power(-0.5, 1.0, odd=False, logs=0)
    assert np.allclose(f(Y, R), np.abs(R - 1.0) ** -0.5, rtol=1e-15, atol=0)


def test_log_is_power_zero_with_one_log():
    assert log(at=0.5) == power(0, at=0.5, logs=1)
    assert np.allclose(log(at=0.5)(Y, R), np.log(np.abs(R - 0.5)), rtol=1e-15, atol=0)


def test_odd_factor_carries_the_sign():
    f = power(0.5, at=1.1, odd=True)
    assert np.allclose(f(Y, R), np.sign(R - 1.1) * np.abs(R - 1.1) ** 0.5, rtol=1e-15, atol=0)


def test_factor_at_a_moving_point():
    f = power(-0.5, at=lambda y: -y, logs=2)
    expected = np.abs(R + Y) ** -0.5 * np.log(np.abs(R + Y)) ** 2
    assert np.allclose(f(Y, R), expected, rtol=1e-14, atol=0)
    assert np.array_equal(f.point(Y), -Y)
    assert np.array_equal(power(1, at=2.0).point(Y), np.full(Y.shape, 2.0))


def test_complex_point_stands_for_the_conjugate_pair():
    s = 0.4 + 0.3j
    pair = ((R - s) * (R - np.conj(s))).real
    assert np.allclose(power(-2, at=s)(Y, R), pair**-1, rtol=1e-14, atol=0)
    assert np.allclose(log(at=s)(Y, R), 0.5 * np.log(pair), rtol=1e-14, atol=0)


def test_term_is_the_coefficient_times_its_factors():
    term = Term(lambda _y, _r: 2.0, power(1, at=0), power(-0.5, at=lambda y: y))
    with np.errstate(divide="ignore"):
        expected = 2 * np.abs(R) * np.abs(R - Y) ** -0.5
    assert term(Y, R).shape == (3, 5)
    assert np.allclose(term(Y, R), expected, rtol=1e-15, atol=0)
    assert np.allclose(Term(3.0)(Y, R), 3.0, rtol=0, atol=0)
    assert np.allclose(Term(lambda y, r: y * r)(Y, R), Y * R, rtol=0, atol=0)


def test_kernel_sums_its_terms_within_their_supports():
    kernel = Kernel(
        Term(1.0, power(-0.5, at=lambda y: y)),
        Term(lambda _, r: r, support="all"),
        support="r > y",
    )
    with np.errstate(divide="ignore"):
        expected = np.where(R > Y, np.abs(R - Y) ** -0.5, 0.0) + R
    assert np.allclose(kernel(Y, R), expected, rtol=1e-15, atol=0)
    assert np.all(np.isfinite(kernel(Y, R)))  # the pole at r = y lies outside the support "r > y"
    below = Kernel(Term(1.0), support="r < y")
    assert np.array_equal(below(Y, R), np.where(R < Y, 1.0, 0.0))


def test_true_flags_pass_on_samples():
    y, r = np.linspace(0.05, 2.0, 9), np.linspace(0.02, 2.5, 11)
    Kernel(Term(lambda y, r: np.exp(-((y - r) ** 2))), difference=True).check_flags(y, r)
    abel = Kernel(
        Term(2.0, power(1, at=0), power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)),
        support="r > y",
        homogeneous=0,
    )
    abel.check_flags(y, r)


@pytest.mark.parametrize(
    ("kernel", "message"),
    [
        (Kernel(Term(lambda y, r: np.exp(-(y**2) - r**2)), difference=True), "difference=True does not hold"),
        (Kernel(Term(1.0, power(-0.5, at=lambda y: y)), homogeneous=0), "homogeneous=0 does not hold"),
    ],
)
def test_false_flags_are_named(kernel, message):
    with pytest.raises(ValueError, match=message):
        kernel.check_flags(np.linspace(0.05, 2.0, 9), np.linspace(0.02, 2.5, 11))


@pytest.mark.parametrize(
    ("make", "args", "kwargs", "error", "message"),
    [
        (power, (np.nan,), {"at": 0}, ValueError, "alpha must be a finite real number"),
        (power, (1j,), {"at": 0}, ValueError, "alpha must be a finite real number"),
        (power, (1,), {"at": "y"}, TypeError, "at must be a number or a callable"),
        (power, (1,), {"at": np.inf}, ValueError, "at must be finite"),
        (power, (-1,), {"at": 1j, "odd": True}, ValueError, "the odd version needs a real point"),
        (power, (1,), {"at": 0, "logs": -1}, ValueError, "logs must be an integer >= 0"),
        (power, (1,), {"at": 0, "logs": 1.5}, ValueError, "logs must be an integer >= 0"),
        (Term, (1.0, "r"), {}, TypeError, "factors of a term must come from power"),
        (Term, (1j,), {}, ValueError, "coefficient must be a real number or a callable"),
        (Term, (1.0,), {"support": "r >= y"}, ValueError, "support must be"),
        (Kernel, (), {}, ValueError, "a kernel needs at least one term"),
        (Kernel, (lambda _y, _r: 1.0,), {}, TypeError, "the terms of a kernel must come from Term"),
        (Kernel, (Term(1.0),), {"value": 1.0}, TypeError, "value must be a callable"),
        (Kernel, (Term(1.0),), {"support": "left"}, ValueError, "support must be"),
        (Kernel, (Term(1.0),), {"difference": 1}, TypeError, "difference must be True or False"),
        (Kernel, (Term(1.0),), {"homogeneous": np.inf}, ValueError, "homogeneous must be None or a finite real"),
    ],
)
def test_declarations_reject(make, args, kwargs, error, message):
    with pytest.raises(error, match=message):
        make(*args, **kwargs)


def test_coefficient_must_return_real_values():
    with pytest.raises(ValueError, match="kernels are real"):
        Term(lambda y, _r: 1j * y)(Y, R)
```

`tests/test_forms.py`:
```python
"""Data and result forms (spec Section 8): products of factors at constant points, and their extra families."""

import numpy as np
import pytest

from openconv.forms import Form
from openconv.kernels import log, power

X = np.array([0.2, 0.7, 1.5, 3.0])


def test_form_is_the_product_of_its_factors():
    assert np.allclose(Form(power(-2, at=0))(X), X**-2.0, rtol=1e-15, atol=0)
    s = 0.5 + 1j
    expected = np.abs(X - s) * np.log(np.abs(X - 0.4))
    assert np.allclose(Form(power(1, at=s), log(at=0.4))(X), expected, rtol=1e-14, atol=0)


def test_empty_form_is_one():
    assert np.array_equal(Form()(X), np.ones(4))


def test_extra_families_are_kept_as_declared():
    form = Form(power(-2, at=0), extra=[power(4, at=0, logs=1)])
    assert form.factors == (power(-2, at=0),)
    assert form.extra == (power(4, at=0, logs=1),)


@pytest.mark.parametrize(
    ("factors", "extra", "error", "message"),
    [
        (("r",), (), TypeError, "the factors of a form must come from power or log"),
        ((power(1, at=lambda y: y),), (), TypeError, "forms need constant points"),
        ((), (2.0,), TypeError, "the factors of a form must come from power or log"),
        ((), (power(1, at=lambda y: y),), TypeError, "forms need constant points"),
    ],
)
def test_form_rejects(factors, extra, error, message):
    with pytest.raises(error, match=message):
        Form(*factors, extra=extra)
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_forms.py tests/test_kernels.py`
Expected: `2 errors`: collecting `tests/test_forms.py` fails with `ModuleNotFoundError: No module named 'openconv.forms'`, and collecting `tests/test_kernels.py` with `ModuleNotFoundError: No module named 'openconv.kernels'`.

- [ ] **Step 3: Write the terms, the package and the forms**

`src/openconv/kernels/terms.py`:
```python
"""Kernel declarations (spec Section 6.1): power and log factors at points, terms, supports and flags."""

import cmath
import math
import numbers
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

type Point = float | complex | Callable[[np.ndarray], np.ndarray]
type Coefficient = float | Callable[[np.ndarray, np.ndarray], np.ndarray | float]

SUPPORTS = ("all", "r > y", "r < y")
TOLERANCE = 1e-6  # relative, for the flag checks on sample points
SCALE = 1.25  # the factor lambda of the homogeneity check


@dataclass(frozen=True)
class Power:
    """|r - sigma(y)|^alpha, times sign(r - sigma) if odd and log|r - sigma| to the power logs."""

    alpha: float
    at: Point
    odd: bool = False
    logs: int = 0

    def point(self, y: np.ndarray) -> np.ndarray:
        """sigma(y) on the shape of y; a complex point stands for itself and its conjugate."""
        y = np.asarray(y, float)
        return np.broadcast_to(np.asarray(self.at(y) if callable(self.at) else self.at), y.shape)

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        d = np.asarray(r, float) - self.point(y)
        with np.errstate(divide="ignore", invalid="ignore"):
            size = np.abs(d)
            out = size**self.alpha
            if self.odd:
                out = out * np.sign(d)
            if self.logs:
                out = out * np.log(size) ** self.logs
        return out


def power(alpha: float, at: Point, *, odd: bool = False, logs: int = 0) -> Power:
    """The factor |r - at|^alpha; at is a number or a callable of y, and a complex point stands for a pair."""
    if not (isinstance(alpha, numbers.Real) and math.isfinite(alpha)):
        raise ValueError(f"alpha must be a finite real number, got {alpha!r}")
    if not (callable(at) or isinstance(at, numbers.Number)):
        raise TypeError(f"at must be a number or a callable of y, got {at!r}")
    if isinstance(logs, bool) or not isinstance(logs, numbers.Integral) or logs < 0:
        raise ValueError(f"logs must be an integer >= 0, got {logs!r}")
    point = at
    if not callable(at):
        z = complex(at)
        if not cmath.isfinite(z):
            raise ValueError(f"at must be finite, got {at!r}")
        if odd and z.imag != 0:
            raise ValueError(f"the odd version needs a real point, got {at!r}")
        point = z.real if z.imag == 0 else z
    return Power(float(alpha), point, bool(odd), int(logs))


def log(at: Point) -> Power:
    """The factor log|r - at|."""
    return power(0, at, logs=1)


def _support(support: str) -> str:
    if not (isinstance(support, str) and support in SUPPORTS):
        raise ValueError(f"support must be one of {', '.join(map(repr, SUPPORTS))}, got {support!r}")
    return support


def inside(support: str, y: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Where the pairs (y, r) lie in the support."""
    if support == "r > y":
        return np.asarray(r > y)
    if support == "r < y":
        return np.asarray(r < y)
    return np.ones(np.broadcast_shapes(np.shape(y), np.shape(r)), bool)


@dataclass(frozen=True, init=False)
class Term:
    """A coefficient times power and log factors; its support, if given, overrides the kernel's (spec 6.1)."""

    coefficient: Coefficient
    factors: tuple[Power, ...]
    support: str | None

    def __init__(self, coefficient: Coefficient, *factors: Power, support: str | None = None) -> None:
        if not (callable(coefficient) or (isinstance(coefficient, numbers.Real) and math.isfinite(coefficient))):
            raise ValueError(f"the coefficient must be a real number or a callable of (y, r), got {coefficient!r}")
        for factor in factors:
            if not isinstance(factor, Power):
                raise TypeError(f"the factors of a term must come from power or log, got {factor!r}")
        object.__setattr__(self, "coefficient", coefficient if callable(coefficient) else float(coefficient))
        object.__setattr__(self, "factors", factors)
        object.__setattr__(self, "support", None if support is None else _support(support))

    def coefficient_at(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        """The coefficient on the pairs (y, r), which must be real."""
        c = np.asarray(self.coefficient(y, r) if callable(self.coefficient) else self.coefficient)
        if np.iscomplexobj(c):
            raise ValueError("the coefficient returned complex values, but kernels are real")
        return np.array(np.broadcast_to(c.astype(float), np.broadcast_shapes(np.shape(y), np.shape(r))))

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        y, r = np.asarray(y, float), np.asarray(r, float)
        out = self.coefficient_at(y, r)
        with np.errstate(divide="ignore", invalid="ignore"):
            for factor in self.factors:
                out = out * factor(y, r)
        return out


@dataclass(frozen=True, init=False)
class Kernel:
    """K(y, r) as a sum of terms, each within its support (spec 6.1); planning never changes it."""

    terms: tuple[Term, ...]
    value: Callable[[np.ndarray, np.ndarray], np.ndarray] | None
    support: str
    difference: bool
    homogeneous: float | None

    def __init__(
        self,
        *terms: Term,
        value: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        support: str = "all",
        difference: bool = False,
        homogeneous: float | None = None,
    ) -> None:
        if not terms:
            raise ValueError("a kernel needs at least one term")
        for term in terms:
            if not isinstance(term, Term):
                raise TypeError(f"the terms of a kernel must come from Term, got {term!r}")
        if value is not None and not callable(value):
            raise TypeError(f"value must be a callable of (y, r) or None, got {value!r}")
        if not isinstance(difference, bool):
            raise TypeError(f"difference must be True or False, got {difference!r}")
        if homogeneous is not None and (
            isinstance(homogeneous, bool) or not isinstance(homogeneous, numbers.Real) or not math.isfinite(homogeneous)
        ):
            raise ValueError(f"homogeneous must be None or a finite real number, got {homogeneous!r}")
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "support", _support(support))
        object.__setattr__(self, "difference", difference)
        object.__setattr__(self, "homogeneous", None if homogeneous is None else float(homogeneous))

    def support_of(self, term: Term) -> str:
        """The term's own support, or the kernel's."""
        return term.support or self.support

    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        """The sum of the terms, each zero outside its support."""
        y, r = np.asarray(y, float), np.asarray(r, float)
        out = np.zeros(np.broadcast_shapes(y.shape, r.shape))
        for term in self.terms:
            out += np.where(inside(self.support_of(term), y, r), term(y, r), 0.0)
        return out

    def check_flags(self, y: np.ndarray, r: np.ndarray) -> None:
        """Check the difference and homogeneous flags on the sample points y and r (spec 6.1 and 13)."""
        y, r = np.asarray(y, float)[:, None], np.asarray(r, float)[None, :]
        k = self(y, r)
        if self.difference:
            c = 0.25 * (max(y.max(), r.max()) - min(y.min(), r.min())) + 0.1
            moved = self(y + c, r + c)
            if (at := _mismatch(k, moved)) is not None:
                yi, rj = y[at[0], 0], r[0, at[1]]
                raise ValueError(
                    f"difference=True does not hold: K({yi:.6g}, {rj:.6g}) = {k[at]:.6g} "
                    f"but K({yi + c:.6g}, {rj + c:.6g}) = {moved[at]:.6g}",
                )
        if self.homogeneous is not None:
            q = self.homogeneous
            scaled = self(SCALE * y, SCALE * r) / SCALE**q
            if (at := _mismatch(k, scaled)) is not None:
                yi, rj = y[at[0], 0], r[0, at[1]]
                raise ValueError(
                    f"homogeneous={q:g} does not hold: K({yi:.6g}, {rj:.6g}) = {k[at]:.6g} "
                    f"but K({SCALE * yi:.6g}, {SCALE * rj:.6g}) / {SCALE}^{q:g} = {scaled[at]:.6g}",
                )


def _mismatch(a: np.ndarray, b: np.ndarray) -> tuple[int, int] | None:
    """The first index where a and b are both finite and differ by more than the tolerance."""
    with np.errstate(invalid="ignore"):
        bad = np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) > TOLERANCE * np.maximum(np.abs(a), np.abs(b)))
    where = np.argwhere(bad)
    return (int(where[0][0]), int(where[0][1])) if len(where) else None
```

`src/openconv/kernels/__init__.py`:
```python
"""Kernels (spec Section 6): declarations by terms, and the built-ins."""

from openconv.kernels.terms import Kernel, Power, Term, log, power

__all__ = ["Kernel", "Power", "Term", "log", "power"]
```

`src/openconv/forms.py`:
```python
"""Data and result forms (spec Section 8): power and log factors at constant points, and extra families."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from openconv.kernels.terms import Power


def _constant(factors: Iterable[Power]) -> tuple[Power, ...]:
    factors = tuple(factors)
    for f in factors:
        if not isinstance(f, Power):
            raise TypeError(f"the factors of a form must come from power or log, got {f!r}")
        if callable(f.at):
            raise TypeError(f"forms need constant points, got a callable in {f!r}")
    return factors


@dataclass(frozen=True, init=False)
class Form:
    """S(r) or R(y) as a product of factors; extra lists the families the function still carries (spec 8)."""

    factors: tuple[Power, ...]
    extra: tuple[Power, ...]

    def __init__(self, *factors: Power, extra: Iterable[Power] = ()) -> None:
        object.__setattr__(self, "factors", _constant(factors))
        object.__setattr__(self, "extra", _constant(extra))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """The product of the factors at x."""
        x = np.asarray(x, float)
        out = np.ones(x.shape)
        for f in self.factors:
            out = out * f(np.zeros(x.shape), x)
        return out
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_forms.py tests/test_kernels.py`
Expected: `34 passed`.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `461 passed, 30 deselected`, in about 51 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/kernels src/openconv/forms.py tests/test_kernels.py tests/test_forms.py
git commit -q -m "feat: declare kernels by terms, factors and flags, and forms"
git log --oneline -1
```
Expected: `27 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 3: The dense backend on points

**Files:**
- Create: `src/openconv/backends/__init__.py`, `src/openconv/backends/dense.py`
- Test: `tests/test_dense.py`

**Interfaces:**
- Consumes: nothing.
- Produces, in `openconv.backends`:
  - `NAMES = ("auto", "dense", "fmm", "fft")` and `DENSE_LIMIT = 2000`.
  - `Points(targets: np.ndarray, sources: np.ndarray, weights: np.ndarray, kernel: Callable[[np.ndarray, np.ndarray], np.ndarray], left_out: tuple[np.ndarray, np.ndarray])`, frozen: the sum of `weights[j] * kernel(targets[i], sources[j]) * f[j]` over all pairs except the left-out ones, given as arrays of rows and columns.
  - `choose(name: str, points: Points) -> Dense`.
- Produces, in `openconv.backends.dense`:
  - `NotFiniteError(target: int, source: int)`, a `ValueError` with the attributes `target` and `source`.
  - `Dense(points: Points)`, with the attribute `matrix` and `apply(f: np.ndarray) -> np.ndarray` for `f` of shape `(n,)` or `(n, m)`, real or complex.

**Decisions.**
- `Points` is what a backend gets: the targets and sources in $t$, the quadrature weights, the kernel in $t$ and the pairs left out on sites, never a grid (Sections 10 and 19). The declared curves and the layout, which only the FMM uses (Section 11), join it in M3.
- The dense backend evaluates the kernel on all pairs once and keeps the pairs that have a nonzero weight and are not left out. It sets the others to zero with a mask instead of subtracting them, so an infinite value on a site, such as at $r = y$, never enters the sum.
- A value that is not finite at a kept pair raises `NotFiniteError` with the target and source indices. `Conv` turns it into a message that names $y$ and $r$ (Task 5).
- `choose` checks the name first. `"fmm"` and `"fft"` raise `NotImplementedError` naming M3 and M6. `"auto"` takes the dense backend up to $n = 2000$ sources, and above that it raises and names `backend="dense"` as the way to go on meanwhile (Section 5.3).

- [ ] **Step 1: Write the failing tests**

`tests/test_dense.py`:
```python
"""The dense backend (spec Sections 10, step 8, and 11): points in, the sum of w_j K(s_i, t_j) f_j out."""

import numpy as np
import pytest

from openconv.backends import DENSE_LIMIT, Points, choose
from openconv.backends.dense import Dense, NotFiniteError

S = np.array([0.05, 0.35, 0.65])
T = np.linspace(0.0, 1.0, 5)
W = np.array([0.0, 0.25, 0.25, 0.25, 0.0])
NONE = (np.array([], int), np.array([], int))


def kernel(s, t):
    with np.errstate(divide="ignore"):
        return np.abs(s - t) ** -0.5


def points(targets=S, sources=T, weights=W, left_out=NONE):
    return Points(targets, sources, weights, kernel, left_out)


def test_matrix_holds_weighted_kernel_values():
    expected = kernel(S[:, None], T[None, :]) * W
    assert np.array_equal(Dense(points()).matrix, expected)


def test_left_out_pairs_and_weightless_columns_hold_zero_even_where_the_kernel_is_infinite():
    s = np.array([0.0, 0.5])  # on the sources 0 and 2
    dense = Dense(points(targets=s, left_out=(np.array([1]), np.array([2]))))
    assert np.all(np.isfinite(dense.matrix))
    assert dense.matrix[1, 2] == 0.0
    assert np.all(dense.matrix[:, [0, 4]] == 0.0)


def test_non_finite_value_at_a_kept_pair_names_it():
    with pytest.raises(NotFiniteError, match=r"target 1 and source 2") as err:
        Dense(points(targets=np.array([0.0, 0.5])))
    assert (err.value.target, err.value.source) == (1, 2)


def test_apply_takes_real_complex_and_column_data():
    dense = Dense(points())
    f = np.array([1.0, 2.0, -1.0, 0.5, 3.0])
    assert np.allclose(dense.apply(f), dense.matrix @ f, rtol=1e-15, atol=0)
    assert np.allclose(dense.apply(1j * f + f), (1 + 1j) * dense.apply(f), rtol=1e-15, atol=0)
    columns = np.stack([f, 2 * f], axis=1)
    assert np.allclose(dense.apply(columns), np.stack([dense.apply(f), 2 * dense.apply(f)], axis=1), rtol=1e-15, atol=0)


def test_auto_takes_dense_up_to_the_limit():
    assert isinstance(choose("auto", points()), Dense)
    assert isinstance(choose("dense", points()), Dense)


@pytest.mark.parametrize(
    ("name", "n", "error", "message"),
    [
        ("auto", DENSE_LIMIT + 1, NotImplementedError, 'backend="dense"'),
        ("fmm", 5, NotImplementedError, "the FMM backend arrives in M3"),
        ("fft", 5, NotImplementedError, "the FFT backend arrives in M6"),
        ("direct", 5, ValueError, "backend must be one of 'auto', 'dense', 'fmm', 'fft'"),
    ],
)
def test_choose_rejects(name, n, error, message):
    big = points(sources=np.linspace(0, 1, n), weights=np.ones(n))
    with pytest.raises(error, match=message):
        choose(name, big)
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py`
Expected: `1 error`: collecting `tests/test_dense.py` fails with `ModuleNotFoundError: No module named 'openconv.backends'`.

- [ ] **Step 3: Write the backends package and the dense backend**

`src/openconv/backends/__init__.py`:
```python
"""Backends (spec Section 11): they take targets, sources with quadrature weights and the kernel in t, never a grid."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from openconv.backends.dense import Dense

NAMES = ("auto", "dense", "fmm", "fft")
DENSE_LIMIT = 2000  # "auto" takes the dense backend up to n = 2000


@dataclass(frozen=True)
class Points:
    """The sum of weights[j] kernel(targets[i], sources[j]) f[j] over all pairs but the left-out ones (spec 10)."""

    targets: np.ndarray
    sources: np.ndarray
    weights: np.ndarray
    kernel: Callable[[np.ndarray, np.ndarray], np.ndarray]
    left_out: tuple[np.ndarray, np.ndarray]  # rows and columns of the pairs left out on sites


def choose(name: str, points: Points) -> Dense:
    """The backend of that name on the points; "auto" takes the dense one up to DENSE_LIMIT sources."""
    if name not in NAMES:
        raise ValueError(f"backend must be one of {', '.join(map(repr, NAMES))}, got {name!r}")
    if name == "fmm":
        raise NotImplementedError("the FMM backend arrives in M3")
    if name == "fft":
        raise NotImplementedError("the FFT backend arrives in M6")
    if name == "auto" and len(points.sources) > DENSE_LIMIT:
        raise NotImplementedError(
            f'"auto" takes the FMM above n = {DENSE_LIMIT}, which arrives in M3; pass backend="dense" meanwhile',
        )
    return Dense(points)
```

`src/openconv/backends/dense.py`:
```python
"""The dense backend (spec Section 11): the matrix of w_j K(s_i, t_j), for "auto" up to n = 2000 and as reference."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from openconv.backends import Points


class NotFiniteError(ValueError):
    """A kernel value that is not finite at a pair the sum keeps."""

    def __init__(self, target: int, source: int) -> None:
        super().__init__(f"the kernel is not finite at target {target} and source {source}")
        self.target = target
        self.source = source


class Dense:
    """T as a dense matrix, built once; apply changes no state."""

    def __init__(self, points: "Points") -> None:
        s, t = np.asarray(points.targets, float), np.asarray(points.sources, float)
        w = np.asarray(points.weights, float)
        keep = np.ones((s.size, t.size), bool)
        keep[:, w == 0] = False
        keep[points.left_out] = False
        with np.errstate(all="ignore"):
            k = np.asarray(points.kernel(s[:, None], t[None, :]), float) * w
        bad = np.argwhere(keep & ~np.isfinite(k))
        if len(bad):
            raise NotFiniteError(int(bad[0][0]), int(bad[0][1]))
        self.matrix = np.where(keep, k, 0.0)

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        return self.matrix @ f
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py`
Expected: `9 passed`.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `470 passed, 30 deselected`, in about 52 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/backends tests/test_dense.py
git commit -q -m "feat(backends): add the dense backend on points"
git log --oneline -1
```
Expected: `30 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 4: The corrected trapezoidal rule

**Files:**
- Create: `src/openconv/trapezoid.py`
- Modify: `src/openconv/weights/tables.py` (add `needed` before `weights`)
- Test: `tests/test_trapezoid.py`; modify `tests/weights/test_rows.py`

**Interfaces:**
- Consumes:
  - Task 1: `Grid`, with `h`, `n`, `t0`, `t`, `r` and `map` (`phi`, `dphi`, `inverse`, `ratio`).
  - Task 2: `Kernel` (`terms`, `support_of`, `__call__`), `Term` (`coefficient_at`, `__call__`), `Power` and `Form`.
  - Task 3: `Points`.
  - M2a: `Factor` (`trivial`, `singular`, `moved`), `Earlier`, `Problem` (`range`, `kind`, `key`) and `check_convergent(factor, sides)` from `openconv.weights.problem`; `weights(problem, stencil, k) -> list[np.ndarray]`, `far_points`, `row`, `REFERENCE`, `ROWS` and `FIRST_ROW_GAP` from `openconv.weights.tables`; `prefetch(problems)` from `openconv.weights`.
- Produces:
  - In `openconv.weights.tables`: `needed(problem: Problem) -> list[Problem]`, the problems whose moments `weights(problem, ...)` loads: the 35 rows in $1/n$ when every far point is at least 32 steps away, else one problem per power of $\log h$.
  - In `openconv.trapezoid`: `EPS = 10 * np.finfo(float).eps`, `SNAP = 1e-12`, `DENOMINATOR = 1000`, and the ranks of sites `KERNEL, DATA, END = 0, 1, 2`.
  - `Rule(points: Points, corrections: sparse.csr_array)`, frozen: the result is $T f + C f$, with $T$ from a backend on `points` and $C$ = `corrections`.
  - `Place` and `Site`, frozen records: where declared points or a range end sit at an output, and a site's problem, stencil and split of the factors.
  - `Sites(kernel: Kernel, grid: Grid, *, order: int = 6, theta: float = 0.0, eps: float = EPS, data: Form | None = None, result: Form | None = None)`. It finds the sites of every output and term when it is made, and raises there for what it cannot plan. Attributes: `y` and `targets`, the outputs in $r$ and in $t$; `scale`, $1/R(y)$; `reach`, $R h$ in $t$ with $R = \ln(2/\varepsilon)/(2\pi)$ steps (Section 9.1). Methods: `needed() -> list[Problem]`, the problems whose moments `rule()` loads, for `prefetch`; and `rule() -> Rule`.
  - `exact_shift(theta: float) -> tuple[Fraction, int]`: $\theta$ as a fraction, and the $q$ such that points on multiples of $1/q$ snap there.

**Decisions.**
- `Sites` does steps 3 to 7 of Section 10 when it is made: it maps every declared point to $t$, lists the sites of each output and term, and sets up their problems and stencils. `rule()` then takes the weights from the engine and builds $C$ and the points of $T$ (steps 6 and 8). The planner is the only layer that sees grids, kernels and weights together: the engine sees problems, and the backend sees points (Section 5.1).
- The planner never prefetches. `rule()` loads missing moments through `tables.weights`, which computes them serially. `prefetch` runs worker processes, which need a main guard in the calling script (M2a), so starting them is the caller's choice: `Sites.needed()` lists every problem that `rule()` loads, and the tests prefetch it. Section 9.3 accepts "A first use of a few minutes", and the shipped tables of M4 remove it for the built-ins.
- On each term the sites run as in Section 9.1: kernel points, then data points, then range ends, each group by position. Points that coincide are one site, with their exponents added, and a site whose factors cancel ranks with the ends. A declared point holds the earlier sites and every point outside the summed range. A range end after earlier sites holds only their factors and leaves outside points in $u$, as at the far end of Abel's kernel (Section 9.1). A declared point whose correction would sum over a point outside the range of the integral, such as a two-sided site at $y$ with the point $-y$ below the grid, raises `NotImplementedError` (M4).
- Stencils are $S_+$ of Section 9.1, shifted only to stay inside the grid. A node on a later point where that point's factor is infinite gives way to the next free node past the other end (`test_earlier_stencil_gives_way_to_a_later_point`).
- A point within $10^{-12}$ steps of a node or of another point sits there, and a $\theta$ within $10^{-12}$ of a fraction with denominator up to 1000 is that fraction (step 7). So positions stay exact, and problems keep their keys and cached moments from output to output.
- Each site adds $h^{1 + p}$ times its weights times $\tilde u$ at its stencil nodes, where $\tilde u$ is the coefficient times $\varphi'$, $1/R(y)$, the held factors' distortion $\lvert \text{ratio} \rvert^\alpha$ and the loose factors (step 6). At a node that an output leaves out and no site of the term covers, $C$ adds the plain rule back, $h$ times the term's value. A value that is not finite there, or in $\tilde u$, raises `ValueError` naming $y$ and $r$ and asking to declare the point.
- Order 0 gives the plain trapezoidal sum on each term's range (Section 5.3): $C$ then holds only the plain rule at the left-out nodes, with half weights at range ends, and nodes on declared points stay left out.
- At $\theta = \tfrac12$ the last output lies half a step past the last node. Its range stops at the grid end, and the site there holds the output's point, so the output is the integral up to the end (Review Focus 2). The grid start takes the point, 20.5 steps away, as smooth, which costs $3.7 \times 10^{-9}$ in the test, so its tolerance is $10^{-7}$.
- A result form scales each row by $1/R(y)$ (Section 8). Where it is zero or infinite at an output, the row needs a limit (M5), and the planner raises with the hint `output_shift=0.5`.
- The other plan-time errors of Section 13 are pinned in `test_planner_rejects`: unmappable points, points that are not finite, complex points within reach (M4), log factors at sites (M4), and extra families of the data (M5). Divergent outputs raise `ValueError` with the hint `output_shift=0.5` when the point sits on the output (`test_divergent_output_suggests_an_output_shift`).
- The points of $T$ (step 8): the targets in the grid's $t$, the nodes, the weights $h$ with 0 at nodes that every output leaves out, the kernel in $t$ with the data form, $\varphi'$ and $1/R$, and the pairs left out on sites.
- The slow test of two points five steps apart uses data $e^r$: its reference comes from mpmath with breaks at both points.

- [ ] **Step 1: Write the failing tests**

`tests/test_trapezoid.py`:
```python
"""The corrected trapezoidal rule (spec Section 10): sites, stencils and C, applied with the dense backend."""

import math

import mpmath as mp
import numpy as np
import pytest

from openconv import grids
from openconv.backends.dense import Dense
from openconv.forms import Form
from openconv.kernels import Kernel, Term, log, power
from openconv.trapezoid import Sites
from openconv.weights import cache, prefetch, tables

K = 6
GRID = grids.Uniform(h=0.05, n=21)
POLY = (0.3, -1.2, 0.8, 2.0, -0.7, 0.4)  # degree 5, below K
ABEL = Kernel(
    Term(2.0, power(1, at=0), power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)),
    support="r > y",
)


def planned(kernel, grid, **options):
    options.setdefault("order", K)
    sites = Sites(kernel, grid, **options)
    prefetch(sites.needed())
    return sites.rule()


def apply(plan, f):
    return Dense(plan.points).apply(f) + plan.corrections @ f


def poly(r, c=POLY):
    return sum(a * r**m for m, a in enumerate(c))


def quad(integrand, *breaks):
    with mp.workdps(30):
        return float(mp.quad(integrand, breaks))


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_running_integral_is_exact_for_polynomials(theta):
    kernel = Kernel(Term(1.0), support="r < y")
    top = np.minimum(GRID.shifted(theta).r, GRID.r[-1])  # the grid ends the integral
    exact = [sum(a * v ** (m + 1) / (m + 1) for m, a in enumerate(POLY)) for v in top]
    assert np.max(np.abs(apply(planned(kernel, GRID, theta=theta), poly(GRID.r)) - exact)) < 1e-14


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_riemann_liouville_is_exact_for_polynomials(theta):
    kernel = Kernel(Term(1 / math.gamma(0.5), power(-0.5, at=lambda y: y)), support="r < y")
    y = GRID.shifted(theta).r
    got = apply(planned(kernel, GRID, theta=theta), poly(GRID.r))
    gammas = [math.gamma(m + 1) / math.gamma(m + 1.5) for m in range(len(POLY))]
    exact = [sum(a * v ** (m + 0.5) * g for m, (a, g) in enumerate(zip(POLY, gammas, strict=True))) for v in y]
    inside = y <= GRID.r[-1]
    assert np.max(np.abs(got - exact)[inside]) < 1e-14


def test_output_past_the_grid_end_holds_its_point_at_the_end():
    """At theta = 1/2 the last output lies half a step past the grid, and the end n - 1 holds its point."""
    kernel = Kernel(Term(1 / math.gamma(0.5), power(-0.5, at=lambda y: y)), support="r < y")
    y = GRID.shifted(0.5).r[-1]
    got = apply(planned(kernel, GRID, theta=0.5), poly(GRID.r))[-1]
    exact = quad(lambda r: (y - r) ** -0.5 * poly(r), 0, 1) / math.gamma(0.5)
    assert abs(got - exact) < 1e-7  # end 0 takes the point 20.5 steps away as smooth: 3.7e-9


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_two_sided_point_is_exact_for_polynomials(theta):
    kernel = Kernel(Term(1.0, power(-0.5, at=lambda y: y)))
    y = GRID.shifted(theta).r
    got = apply(planned(kernel, GRID, theta=theta), poly(GRID.r))
    for i in np.flatnonzero(y <= GRID.r[-1]):
        exact = quad(lambda r, v=y[i]: abs(r - v) ** -0.5 * poly(r), 0, y[i], 1)
        assert abs(got[i] - exact) < 1e-14


def test_data_point_is_a_site_of_every_output():
    kernel = Kernel(Term(lambda y, r: 1 + (y - r) ** 2))
    got = apply(planned(kernel, GRID, data=Form(power(0.5, at=0.4))), poly(GRID.r, POLY[:3]))
    for i, v in enumerate(GRID.r):
        exact = quad(lambda r, v=v: (1 + (v - r) ** 2) * abs(r - 0.4) ** 0.5 * poly(r, POLY[:3]), 0, 0.4, 1)
        assert abs(got[i] - exact) < 1e-16


@pytest.mark.parametrize("start", [0.0, 0.05])
def test_abel_points_beyond_the_range_join_the_site_at_y(start):
    """0 and -y lie left of the summed range: the site at y holds them, and the far end leaves them in u (spec 9.1)."""
    grid = grids.Uniform(h=0.1, n=13, start=start)
    got = apply(planned(ABEL, grid), np.exp(-(grid.r**2)))
    top = grid.r[-1]
    exact = [math.sqrt(math.pi) * math.exp(-(v**2)) * math.erf(math.sqrt(top**2 - v**2)) for v in grid.r]
    assert np.max(np.abs(got - exact)) < 1e-5


def test_result_form_scales_the_rows():
    kernel = Kernel(Term(1.0), support="r < y")
    grid = grids.Uniform(h=0.05, n=21, start=0.025)
    plain = apply(planned(kernel, grid), poly(grid.r))
    scaled = apply(planned(kernel, grid, result=Form(power(-2, at=0))), poly(grid.r))
    assert np.allclose(scaled, grid.r**2 * plain, rtol=1e-14, atol=0)


def test_order_0_is_the_plain_trapezoidal_sum():
    smooth = Kernel(Term(lambda y, r: np.exp(-((y - r) ** 2))))
    f = poly(GRID.r)
    expected = [np.trapezoid(np.exp(-((v - GRID.r) ** 2)) * f, GRID.r) for v in GRID.r]
    assert np.allclose(apply(Sites(smooth, GRID, order=0).rule(), f), expected, rtol=1e-14, atol=0)
    below = Kernel(Term(1.0), support="r < y")
    expected = [np.trapezoid(f[: i + 1], GRID.r[: i + 1]) for i in range(GRID.n)]
    assert np.max(np.abs(apply(Sites(below, GRID, order=0).rule(), f) - expected)) < 1e-15


def test_needed_lists_every_moment_rule_loads(monkeypatch, tmp_path):
    """With the memory, the files and the rows emptied, rule() computes nothing after prefetch(needed())."""
    kernel = Kernel(Term(1 / math.gamma(0.5), power(-0.5, at=lambda y: y)), support="r < y")
    grid = grids.Uniform(h=0.025, n=41)  # the end 0 lies up to 39.5 steps from y: rows from 32 steps on
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(tables, "_ROWS", {})
    sites = Sites(kernel, grid, theta=0.5)
    problems = sites.needed()
    assert {p.kind for p in problems} == {"universal", "boundary", "outside"}
    prefetch(problems)

    def fail(problem):
        raise AssertionError(f"not prefetched: {problem}")

    monkeypatch.setattr(cache, "work", fail)
    sites.rule()


def test_divergent_output_suggests_an_output_shift():
    """Kernel 13 at y = 0: the points y and -y meet on the grid end, with exponents adding up to -1 (spec 13)."""
    kernel = Kernel(Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)), support="r > y")
    with pytest.raises(ValueError, match=r"diverges at y = 0.*output_shift=0\.5"):
        Sites(kernel, grids.Uniform(h=0.1, n=12))


def test_earlier_stencil_gives_way_to_a_later_point():
    """Nodes of the site at 0.3 on the later site at 0.35 give way to the node past its other end (spec 9.1)."""
    kernel = Kernel(Term(1.0, power(-0.5, at=0.3), power(-0.5, at=0.35)))
    (later,) = [p for p in Sites(kernel, grids.Uniform(h=0.01, n=61), order=10).needed() if p.kind == "later"]
    assert later.earlier[0].factor.at == -5
    assert later.earlier[0].stencil == tuple(range(-5, 5))


@pytest.mark.slow
def test_two_points_five_steps_apart_are_corrected_in_order():
    """The site at 0.35 is a later site: its problem holds the factor and stencil of the site at 0.3 (spec 9.1)."""
    kernel = Kernel(Term(1.0, power(-0.5, at=0.3), power(-0.5, at=0.35)))
    grid = grids.Uniform(h=0.01, n=61)
    got = apply(planned(kernel, grid, order=10), np.exp(grid.r))
    exact = quad(lambda r: abs(r - 0.3) ** -0.5 * abs(r - 0.35) ** -0.5 * mp.exp(r), 0, 0.3, 0.35, 0.6)
    assert np.max(np.abs(got - exact)) < 1e-14


def unmappable():
    return grids.Mapped(np.sinh, np.cosh, lambda r: np.where(np.abs(r) > 5, np.nan, np.arcsinh(r)), h=0.1, n=12)


def infinite_beyond(y):
    return np.where(y > 0.5, np.inf, y)


@pytest.mark.parametrize(
    ("kernel", "grid", "kwargs", "error", "message"),
    [
        (Kernel(Term(1.0, log(at=lambda y: y))), GRID, {}, NotImplementedError, "log factors at sites arrive in M4"),
        (Kernel(Term(1.0, power(-0.5, at=10.0))), unmappable(), {}, ValueError, "cannot send the point r = 10"),
        (Kernel(Term(1.0, power(-0.5, at=infinite_beyond))), GRID, {}, ValueError, "not finite at y = 0.55"),
        (
            Kernel(Term(1.0, power(-1, at=lambda y: y + 0.01j))),
            GRID,
            {},
            NotImplementedError,
            "complex points within reach arrive in M4",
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
            GRID,
            {"data": Form(power(0.5, at=0.0), extra=[power(1.5, at=0.0)])},
            NotImplementedError,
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
            Kernel(Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y))),
            GRID,
            {"theta": 0.5},
            NotImplementedError,
            "outside the range of the integral but on a side that the site at r = 0.025 sums over.*arrive in M4",
        ),
    ],
    ids=["log", "unmappable", "not-finite", "complex", "odd-complex", "data-extra", "limit-row", "two-sided-outside"],
)
def test_planner_rejects(kernel, grid, kwargs, error, message):
    with pytest.raises(error, match=message):
        Sites(kernel, grid, **kwargs)
```

In `tests/weights/test_rows.py`, replace:
```python
from openconv.weights import Earlier, Factor, Problem, moments, prefetch, solve
from openconv.weights.routes import CTX, value
from openconv.weights.tables import REFERENCE, ROWS, far_points, interpolated, row
```
with:
```python
from openconv.weights import Earlier, Factor, Problem, cache, moments, prefetch, solve, tables, weights
from openconv.weights.routes import CTX, value
from openconv.weights.tables import REFERENCE, ROWS, far_points, interpolated, needed, row
```

At the end of `tests/weights/test_rows.py`, append:
```python
@pytest.mark.parametrize(
    "problem",
    [FAMILIES["lin"][0](40, HALF), Problem(Factor(-HALF, logs=1), HALF), FAMILIES["end"][0](3, 0)],
    ids=["rows", "logs", "solved"],
)
def test_needed_lists_the_moments_weights_loads(problem, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(tables, "_ROWS", {})
    prefetch(needed(problem))

    def fail(p):
        raise AssertionError(f"not prefetched: {p}")

    monkeypatch.setattr(cache, "work", fail)
    weights(problem, s_plus(6))
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py tests/weights/test_rows.py`
Expected: `2 errors`: collecting `tests/test_trapezoid.py` fails with `ModuleNotFoundError: No module named 'openconv.trapezoid'`, and collecting `tests/weights/test_rows.py` with `ImportError: cannot import name 'needed' from 'openconv.weights.tables'`.

- [ ] **Step 3: Write `needed` and the planner**

In `src/openconv/weights/tables.py`, replace:
```python
def weights(problem: Problem, stencil: Sequence[int], k: int | None = None) -> list[np.ndarray]:
    """The weights rounded to double, one set per power of log h: sum_p (log h)^p set[p] (spec Section 9.1)."""
```
with:
```python
def needed(problem: Problem) -> list[Problem]:
    """The problems whose moments weights() loads: the rows beyond 31 steps, else one per power of log h."""
    far = far_points(problem)
    if min((abs(f.at) for f in far), default=Fraction(0)) >= FIRST_ROW_GAP:
        return [row(problem, Fraction(i, REFERENCE)) for i in range(ROWS)]
    return [replace(problem, factor=replace(problem.factor, logs=j)) for j in range(problem.factor.logs + 1)]


def weights(problem: Problem, stencil: Sequence[int], k: int | None = None) -> list[np.ndarray]:
    """The weights rounded to double, one set per power of log h: sum_p (log h)^p set[p] (spec Section 9.1)."""
```

`src/openconv/trapezoid.py`:
```python
"""The v1 rule (spec Section 10): the sites of each output, their weights in C, and the points of T."""

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy import sparse

from openconv.backends import Points
from openconv.forms import Form
from openconv.grids import Grid
from openconv.kernels.terms import Kernel, Power, Term
from openconv.weights import tables
from openconv.weights.problem import Earlier, Factor, Problem, check_convergent

EPS = 10 * np.finfo(float).eps
SNAP = 1e-12  # in steps: points and nodes closer than this coincide (spec 10, step 7)
DENOMINATOR = 1000  # an output shift within SNAP of a fraction with this denominator or less is that fraction
KERNEL, DATA, END = 0, 1, 2  # the ranks of sites: kernel points, data points, then range ends (spec 9.1)

type Declared = tuple[Power, bool]  # a factor, and whether the kernel declares it (else the data form)


@dataclass(frozen=True)
class Rule:
    """T as points for a backend and C as a sparse matrix: the result is T f + C f (spec Section 10)."""

    points: Points
    corrections: sparse.csr_array


@dataclass(frozen=True)
class Place:
    """Declared points of a term that coincide at an output, or a range end: x in steps, tau in t, sigma in r."""

    x: Fraction
    tau: float
    sigma: float
    factor: Factor  # the product of the factors there, at x
    rank: int

    def power(self) -> Power:
        """The product of the factors as one power, to evaluate in u."""
        f = self.factor
        return Power(float(f.alpha), self.sigma, f.odd, f.logs)


@dataclass(frozen=True)
class Site:
    """A site of one output and term: its problem, its stencil and how it splits the factors (spec 10, step 6)."""

    output: int
    term: int
    problem: Problem
    base: int  # the node at or right of the site, from which the offsets count
    offsets: tuple[int, ...]
    held: tuple[Place, ...]  # in W: the site, the earlier sites and the outside points it holds
    loose: tuple[Power, ...]  # in u: the later sites, the other outside points and the far points


class Sites:
    """The sites of every output and term, with their problems and stencils (spec Section 10, steps 1 to 7)."""

    def __init__(  # noqa: PLR0913
        self,
        kernel: Kernel,
        grid: Grid,
        *,
        order: int = 6,
        theta: float = 0.0,
        eps: float = EPS,
        data: Form | None = None,
        result: Form | None = None,
    ) -> None:
        self.data = Form() if data is None else data
        self.result = Form() if result is None else result
        if self.data.extra:
            raise NotImplementedError("extra families of the data arrive in M5")
        self.kernel, self.grid, self.order = kernel, grid, order
        self.shift, self.lattice = exact_shift(theta)
        self.targets = grid.t0 + (np.arange(grid.n) + theta) * grid.h
        self.y = grid.map.phi(self.targets)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.scale = 1 / self.result(self.y)
        limit = ~np.isfinite(self.scale) | (self.scale == 0)
        if limit.any():
            raise NotImplementedError(
                f"the result form is zero or infinite at y = {self.y[limit][0]:.6g}: limit rows arrive in M5,"
                " and an output_shift such as output_shift=0.5 moves the outputs off its points",
            )
        self.reach = math.log(2 / eps) / (2 * math.pi) * grid.h  # in t: complex points nearer than this need M4
        data_factors = [(p, False) for p in self.data.factors]
        self.declared = [[(p, True) for p in term.factors] + data_factors for term in kernel.terms]
        self.located = {p: self.locate(p) for p in dict.fromkeys(p for d in self.declared for p, _ in d)}
        self.sites: list[Site] = []
        self.nodes: list[tuple[int, int, int, float]] = []  # output, node, term and share where C adds the plain rule
        self.left = [self.output(i) for i in range(grid.n)]

    def locate(self, power: Power) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The point in r and in t at every output, and where it is far: off the real axis or at infinite t."""
        y = self.y
        sigma = power.point(y)
        bad = ~np.isfinite(sigma)
        if bad.any():
            raise ValueError(
                f"the point of a factor with exponent {power.alpha:g} is not finite at y = {y[bad][0]:.6g}",
            )
        pair = np.imag(sigma) != 0
        if power.odd and pair.any():
            raise ValueError(f"the odd version needs a real point, got {sigma[pair][0]:.6g} at y = {y[pair][0]:.6g}")
        with np.errstate(all="ignore"):
            tau = np.asarray(self.grid.map.inverse(sigma))
        lost = np.isnan(tau)
        if lost.any():
            raise ValueError(
                f"the grid's map cannot send the point r = {sigma[lost][0]:.6g} to t, at y = {y[lost][0]:.6g}",
            )
        lifted = np.imag(tau) != 0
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
        for power, (_, tau, far) in self.located.items():
            if far[i]:
                out[power] = None
                continue
            t = float(np.real(tau[i]))
            x = (t - t0) / h
            tol = SNAP * max(1.0, (abs(t) + abs(t0)) / h)
            on = Fraction(round(x * self.lattice), self.lattice)
            at = on if abs(x - on) <= tol else next((p for p in known if abs(x - p) <= tol), Fraction(x))
            if at not in known:
                known.append(at)
            out[power] = at
        return out

    def output(self, i: int) -> set[int]:
        """Finds the sites of output i, and returns the nodes that T leaves out for it (spec 10, steps 5 and 7)."""
        n, x_y = self.grid.n, i + self.shift
        at = self.positions(i)
        left = {0, n - 1} | {int(x) for x in at.values() if x is not None and x.denominator == 1 and 0 <= x < n}
        if x_y.denominator == 1 and x_y < n and any(self.kernel.support_of(t) != "all" for t in self.kernel.terms):
            left.add(int(x_y))
        for index, declared in enumerate(self.declared):
            self.term(i, index, declared, at, left)
        return left

    def span(self, term: Term, x_y: Fraction) -> tuple[Fraction, Fraction]:
        """The summed range of a term in steps: the grid, cut at the output by the term's support."""
        end = Fraction(self.grid.n - 1)
        support = self.kernel.support_of(term)
        if support == "r > y":
            return max(Fraction(0), x_y), end
        if support == "r < y":
            return Fraction(0), min(end, x_y)
        return Fraction(0), end

    def place(self, i: int, x: Fraction, group: list[Declared]) -> Place:
        """The place of the factors in group at x, or a range end if group is empty."""
        if group:
            sigma, tau, _ = self.located[group[0][0]]
            where, r = float(np.real(tau[i])), float(np.real(sigma[i]))
        else:
            where = self.grid.t0 + float(x) * self.grid.h
            r = float(self.grid.map.phi(np.array(where)))
        alpha = sum((Fraction(p.alpha) for p, _ in group), Fraction(0))
        odd = sum(p.odd for p, _ in group) % 2 == 1
        factor = Factor(alpha, x, sum(p.logs for p, _ in group), odd=odd)
        rank = END if factor.trivial else KERNEL if any(kernel for _, kernel in group) else DATA
        return Place(x, where, r, factor, rank)

    def term(
        self,
        i: int,
        index: int,
        declared: list[Declared],
        at: dict[Power, Fraction | None],
        left: set[int],
    ) -> None:
        """The sites of one term at output i, and the left-out nodes where C adds the plain rule (spec 10, step 7)."""
        lo, hi = self.span(self.kernel.terms[index], i + self.shift)
        if lo >= hi:
            return
        groups: dict[Fraction, list[Declared]] = {}
        far: list[Power] = []
        for d in declared:
            x = at[d[0]]
            if x is None:
                far.append(d[0])
            else:
                groups.setdefault(x, []).append(d)
        places = {x: self.place(i, x, group) for x, group in groups.items()}
        for j in sorted(left):
            if j in places or not lo <= j <= hi:
                continue
            if self.order == 0:
                self.nodes.append((i, j, index, 0.5 if j in (lo, hi) else 1.0))
            elif lo < j < hi:
                self.nodes.append((i, j, index, 1.0))
        if self.order:
            self.correct(i, index, (lo, hi), places, tuple(far))

    def correct(
        self,
        i: int,
        index: int,
        span: tuple[Fraction, Fraction],
        places: dict[Fraction, Place],
        far: tuple[Power, ...],
    ) -> None:
        """The sites of one term in the order of spec 9.1, each with its problem, stencil and split of the factors."""
        lo, hi = span
        inner = [p for x, p in places.items() if lo <= x <= hi]
        inner += [self.place(i, x, []) for x in span if x not in places]
        outer = [p for x, p in places.items() if not lo <= x <= hi]
        ordered = sorted(inner, key=lambda p: (p.rank, p.x))
        done: list[tuple[Place, tuple[int, ...], tuple[int, ...]]] = []  # place, sides and stencil offsets
        for number, place in enumerate(ordered):
            sides = (1,) if place.x == lo else (-1,) if place.x == hi else (1, -1)
            own = place.factor.moved(place.x)
            self.converges(i, place, own, sides)
            earlier = [d for d in done if not d[0].factor.trivial]
            before = [Earlier(q.factor.moved(place.x), s, o) for q, s, o in earlier]
            theta = (-place.x) % 1
            held = self.held(i, Problem(own, theta, sides, before), place, outer, after=bool(earlier))
            if any(q.factor.logs for q in (place, *held)):
                raise NotImplementedError("log factors at sites arrive in M4")
            problem = Problem(own, theta, sides, before, [q.factor.moved(place.x) for q in held])
            loose = [q for q in outer if q not in held] + [q for q in ordered[number + 1 :] if not q.factor.trivial]
            bad = {int(q.x) for q in loose if q.x.denominator == 1 and q.factor.singular}
            base, offsets = self.stencil(i, place, bad)
            done.append((place, sides, offsets))
            mine = (place, *(q for q, _, _ in earlier), *held)
            self.sites.append(Site(i, index, problem, base, offsets, mine, (*(q.power() for q in loose), *far)))

    def converges(self, i: int, place: Place, own: Factor, sides: tuple[int, ...]) -> None:
        try:
            check_convergent(own, sides)
        except ValueError as err:
            hint = ""
            if place.x == i + self.shift:
                hint = ": an output_shift such as output_shift=0.5 moves the outputs off the points"
            raise ValueError(
                f"the integral diverges at y = {self.y[i]:.6g}: the exponents at r = {place.sigma:.6g}"
                f" add up to {float(own.alpha):g}{hint}",
            ) from err

    def held(self, i: int, problem: Problem, place: Place, outer: list[Place], *, after: bool) -> list[Place]:
        """The outside points a site holds (spec 9.1): all of them at a declared point, none at an end after sites."""
        lo, hi = problem.range
        beyond = [q for q in outer if not lo <= q.x - place.x <= hi]
        if place.rank == END:
            return [] if after else beyond
        if len(beyond) < len(outer):
            q = next(q for q in outer if q not in beyond)
            raise NotImplementedError(
                f"the point r = {q.sigma:.6g} lies outside the range of the integral but on a side that the site"
                f" at r = {place.sigma:.6g} sums over (y = {self.y[i]:.6g}): such points arrive in M4",
            )
        return outer

    def stencil(self, i: int, place: Place, bad: set[int]) -> tuple[int, tuple[int, ...]]:
        """The node at or right of the site, and k nodes around it inside the grid as offsets from it (spec 9.1).

        A node on a point in u whose factor is infinite gives way to the next free node past the other end.
        """
        k, n = self.order, self.grid.n
        base = math.ceil(place.x)
        first = min(max(base - (k - 1) // 2, 0), n - k)
        nodes = list(range(first, first + k))
        for j in [j for j in nodes if j in bad]:
            nodes.remove(j)
            below = range(min(nodes, default=j) - 1, -1, -1)
            above = range(max(nodes, default=j) + 1, n)
            spare = next((c for c in ((*below, *above) if j > place.x else (*above, *below)) if c not in bad), None)
            if spare is None:
                raise ValueError(
                    f"the stencil of the site at r = {place.sigma:.6g} (y = {self.y[i]:.6g}) finds no node"
                    " off the points where a factor is infinite: lower the order",
                )
            nodes.append(spare)
        return base, tuple(sorted(j - base for j in nodes))

    def needed(self) -> list[Problem]:
        """The problems whose moments rule() loads, for prefetch (spec 9.5)."""
        problems = {s.problem.key: s.problem for s in self.sites}
        return list({q.key: q for p in problems.values() for q in tables.needed(p)}.values())

    def smooth(self, site: Site, nodes: np.ndarray) -> np.ndarray:
        """u without the data at the stencil nodes: coefficient, distortion, loose factors, phi' and 1/R (spec 10)."""
        grid, i = self.grid, site.output
        t, r, y = grid.t[nodes], grid.r[nodes], self.y[i]
        u = self.kernel.terms[site.term].coefficient_at(y, r) * grid.map.dphi(t) * self.scale[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            for q in site.held:
                if q.factor.alpha:
                    u = u * grid.map.ratio(t, np.array(q.tau)) ** float(q.factor.alpha)
            for power in site.loose:
                u = u * power(y, r)
        bad = ~np.isfinite(u)
        if bad.any():
            raise ValueError(
                f"the kernel is not finite at y = {y:.6g}, r = {r[bad][0]:.6g}, away from its declared points:"
                " declare the point with power or log",
            )
        return u

    def kernel_in_t(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The kernel in t, with the data form, phi' and 1/R (spec 10, step 8)."""
        phi = self.grid.map.phi
        y, r = phi(s), phi(t)
        return self.kernel(y, r) * self.data(r) * self.grid.map.dphi(t) / self.result(y)

    def rule(self) -> Rule:
        """C from the weights of every site and the plain rule at left-out nodes, and T as points (spec 10)."""
        grid, h, n = self.grid, self.grid.h, self.grid.n
        rows, cols, vals = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0)]
        solved: dict[tuple[str, tuple[int, ...]], np.ndarray] = {}
        for site in self.sites:
            key = (site.problem.key, site.offsets)
            if key not in solved:
                (solved[key],) = tables.weights(site.problem, site.offsets, self.order)
            nodes = site.base + np.array(site.offsets)
            p = sum(float(q.factor.alpha) for q in site.held)
            rows.append(np.full(len(nodes), site.output))
            cols.append(nodes)
            vals.append(h ** (1 + p) * solved[key] * self.smooth(site, nodes))
        for index, term in enumerate(self.kernel.terms):
            mine = [(i, j, share) for i, j, k, share in self.nodes if k == index]
            if not mine:
                continue
            i, j, share = (np.array(v) for v in zip(*mine, strict=True))
            y, r = self.y[i], grid.r[j]
            with np.errstate(divide="ignore", invalid="ignore"):
                v = term(y, r) * self.data(r) * grid.map.dphi(grid.t[j]) * self.scale[i]
            bad = ~np.isfinite(v)
            if bad.any():
                raise ValueError(
                    f"the kernel is not finite at y = {y[bad][0]:.6g}, r = {r[bad][0]:.6g}, away from its declared"
                    " points: declare the point with power or log",
                )
            rows.append(i)
            cols.append(j)
            vals.append(h * share * v)
        corrections = sparse.coo_array(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, n),
        )
        everywhere = set(range(n)).intersection(*self.left)
        weights = np.full(n, h)
        weights[sorted(everywhere)] = 0.0
        pairs = np.array([(i, j) for i, left in enumerate(self.left) for j in sorted(left - everywhere)], int)
        pairs = pairs.reshape(-1, 2)
        points = Points(self.targets, grid.t, weights, self.kernel_in_t, (pairs[:, 0], pairs[:, 1]))
        return Rule(points, corrections.tocsr())


def exact_shift(theta: float) -> tuple[Fraction, int]:
    """theta as an exact fraction, and q such that points on multiples of 1/q snap there (spec 10, step 5)."""
    exact = Fraction(theta).limit_denominator(DENOMINATOR)
    if abs(exact - theta) > SNAP:
        return Fraction(theta), 2
    return exact, math.lcm(2, exact.denominator)
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py tests/weights/test_rows.py`
Expected: `28 passed, 9 deselected`, in about 29 s.

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m slow tests/test_trapezoid.py tests/weights/test_rows.py`
Expected: `9 passed, 28 deselected`, in about 43 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `496 passed, 31 deselected`, in about 75 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/trapezoid.py src/openconv/weights/tables.py tests/test_trapezoid.py tests/weights/test_rows.py
git commit -q -m "feat(trapezoid): find the sites, stencils and C of each output, and the points of T"
git log --oneline -1
```
Expected: `32 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 5: `Conv` and `execute`

**Files:**
- Create: `src/openconv/plan.py`
- Modify: `src/openconv/backends/__init__.py` (split `check` out of `choose`), `src/openconv/__init__.py`
- Test: `tests/test_plan.py`; modify `tests/test_package.py`

**Interfaces:**
- Consumes:
  - Task 1: `Grid` (`n`, `r`, `shifted`).
  - Task 2: `Kernel` (`value`, `check_flags`) and `Form`.
  - Task 3: `choose` and `NotFiniteError`.
  - Task 4: `Sites` (`y`, `rule()`) and `EPS`; the tests also use `Sites(...).needed()`.
  - M2a: `prefetch`, in the tests.
- Produces:
  - In `openconv.backends`: `check(name: str, n: int) -> None`, which raises unless this version has a backend of that name for `n` sources. `choose` calls it.
  - In `openconv.plan`: `MAX_ORDER = 19`, `MACHINE` (machine epsilon), `MAX_EPS = 1e-2`, `PARITIES = ("even", "odd")` and `SAMPLES = (9, 11)`.
  - `Conv(kernel: Kernel, grid: Grid, *, order: int = 6, output_shift: float = 0.0, eps: float = EPS, parity: str | None = None, backend: str = "auto", data: Form | None = None, result: Form | None = None)`, with the attributes `y`, the outputs in $r$, and `output_grid`, the grid of the outputs; and `execute(f: ArrayLike) -> np.ndarray`.
  - In `openconv`: `__all__ = ["Conv", "Form", "Kernel", "Term", "grids", "kernels", "log", "power"]`.

**Decisions.**
- The options after `grid` are keyword-only, so a number is never taken for the wrong option. `Conv` checks them in a fixed order before it plans anything. First come the kinds of kernel, grid and forms (`TypeError`). Then come `order` from 0 to 19 with $n \ge k + 2$, $0 \le \theta < 1$ and `eps` from machine epsilon to $10^{-2}$ (Section 13), then `parity` (M4), the backend and `value` (M4). The backend is checked before planning, so a plan that cannot run fails before any moments are computed. Then `Conv` checks the flags on 9 outputs and 11 grid points spread over the grid, finds the sites, builds the rule and hands its points to the backend.
- `NotFiniteError` from the backend becomes a `ValueError` that names $y$ and $r$ and asks to declare the point (Section 13, Review Focus 4).
- `conv.y` holds the outputs in $r$, and `conv.output_grid` is `grid.shifted(output_shift)`, a grid of the same kind (Section 5.3).
- `execute` reads its input with NumPy. Booleans, integers, float32 and object arrays of real numbers become float64, and complex64 and object arrays of complex numbers become complex128. Callables, strings, ragged lists and object arrays of anything else raise `TypeError` (Section 12, Review Focus 1). A shape other than `(n,)` or `(n, m)` raises `ValueError`.
- The plan keeps its backend, $C$ and $n$ in private attributes that `execute` only reads, so threads can share a plan (Section 12, Review Focus 5). The kernel keeps nothing of a plan (Section 6, Review Focus 3).
- The module fixture of `tests/test_plan.py` prefetches the moments of its plans in parallel, since `Conv` would compute them one by one (Task 4).
- The plan on a Log grid differs from the integral from $r_0$ to $y$ by $8.9 \times 10^{-8}$ at the last output, so its tolerance is $10^{-6}$ (Section 14).

- [ ] **Step 1: Write the failing tests**

`tests/test_plan.py`:
```python
"""The plan (spec Sections 5.3, 12 and 13): Conv checks its inputs and builds T and C, and execute applies them."""

import math
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

GRID = oc.grids.Uniform(h=0.05, n=21)
LOG = oc.grids.Log(r0=0.05, h=0.1, n=21)
POLY = (0.3, -1.2, 0.8, 2.0, -0.7, 0.4)  # degree 5, below the default order 6
RL = oc.Kernel(oc.Term(1 / math.gamma(0.5), oc.power(-0.5, at=lambda y: y)), support="r < y")


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of RL's sites, computed in parallel: Conv computes what is missing one by one."""
    prefetch(
        [p for grid, theta in ((GRID, 0.0), (GRID, 0.5), (LOG, 0.0)) for p in Sites(RL, grid, theta=theta).needed()],
    )


@pytest.fixture(scope="module")
def conv():
    return oc.Conv(RL, GRID)


def poly(r):
    return sum(a * r**m for m, a in enumerate(POLY))


@pytest.mark.parametrize("shift", [0.0, 0.5])
def test_execute_is_exact_for_polynomials(shift):
    conv = oc.Conv(RL, GRID, output_shift=shift)
    gammas = [math.gamma(m + 1) / math.gamma(m + 1.5) for m in range(len(POLY))]
    exact = [sum(a * v ** (m + 0.5) * g for m, (a, g) in enumerate(zip(POLY, gammas, strict=True))) for v in conv.y]
    inside = conv.y <= GRID.r[-1]  # past the grid end, the integral stops at the end
    assert np.max(np.abs(conv.execute(poly(GRID.r)) - exact)[inside]) < 1e-14
    assert conv.output_grid == GRID.shifted(shift)
    assert np.allclose(conv.y, conv.output_grid.r, rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    "f",
    [
        list(np.linspace(-1, 1, 21)),
        np.arange(21),
        np.arange(21, dtype=np.float32) / 7,
        np.arange(21) % 3 == 0,
        np.array([Fraction(j, 7) for j in range(21)], dtype=object),
    ],
    ids=["list", "int", "float32", "bool", "fractions"],
)
def test_execute_reads_numeric_input_as_float64(conv, f):
    got = conv.execute(f)
    assert got.dtype == np.float64
    assert got.shape == (21,)
    assert np.array_equal(got, conv.execute(np.asarray(f, float)))


def test_execute_takes_complex_data_and_columns(conv):
    a, b = np.exp(GRID.r), np.cos(3 * GRID.r)
    z = conv.execute(a + 1j * b)
    assert z.dtype == np.complex128
    assert np.allclose(z, conv.execute(a) + 1j * conv.execute(b), rtol=1e-15, atol=0)
    columns = conv.execute(np.stack([a, b, a - b], axis=1))
    assert columns.shape == (21, 3)
    assert np.allclose(columns[:, 2], conv.execute(a - b), rtol=1e-14, atol=0)
    assert conv.execute(np.stack([a, b], axis=1).astype(np.complex64)).dtype == np.complex128


@pytest.mark.parametrize(
    ("f", "error", "message"),
    [
        (lambda r: np.exp(-(r**2)), TypeError, "f must be a numeric array, got function"),
        (["a"] * 21, TypeError, "f must be a numeric array, got list of dtype <U1"),
        ([[1.0], [1.0, 2.0]], TypeError, "f must be a numeric array, got list"),
        ([np.exp] * 21, TypeError, "f must be a numeric array, got list"),
        (np.ones(20), ValueError, r"f must have shape \(n,\) or \(n, m\) with n = 21, got shape \(20,\)"),
        (np.ones((21, 2, 2)), ValueError, r"got shape \(21, 2, 2\)"),
        (1.0, ValueError, r"got shape \(\)"),
    ],
    ids=["callable", "strings", "ragged", "callables", "length", "three-d", "scalar"],
)
def test_execute_rejects(conv, f, error, message):
    with pytest.raises(error, match=message):
        conv.execute(f)


def test_one_plan_runs_in_several_threads(conv):
    inputs = [np.exp(c * GRID.r) for c in np.linspace(-2, 2, 16)]
    serial = [conv.execute(f) for f in inputs]
    with ThreadPoolExecutor(4) as pool:
        threaded = list(pool.map(conv.execute, inputs))
    assert all(np.array_equal(a, b) for a, b in zip(serial, threaded, strict=True))


def test_one_kernel_serves_plans_on_two_grids_unchanged():
    """Planning keeps its own state: the kernel is unchanged, and a plan on another grid changes no other plan."""
    before = dict(vars(RL))
    first = oc.Conv(RL, GRID).execute(np.exp(GRID.r))
    other = oc.Conv(RL, LOG).execute(np.exp(LOG.r))
    assert np.array_equal(oc.Conv(RL, GRID).execute(np.exp(GRID.r)), first)
    assert vars(RL) == before
    exact = [math.exp(y) * math.erf(math.sqrt(y - LOG.r0)) for y in LOG.r]  # the integral from r0 to y
    assert np.max(np.abs(other - exact)) < 1e-6  # 8.9e-8 at the last output


def infinite_at_half(_y, r):
    with np.errstate(divide="ignore"):
        return 1 / (r - 0.5)


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "message"),
    [
        ((lambda _y, _r: 1.0, GRID), {}, TypeError, "kernel must be a Kernel"),
        ((RL, np.linspace(0, 1, 21)), {}, TypeError, "grid must be a grid from openconv.grids"),
        ((RL, GRID), {"order": 20}, ValueError, "order must be an integer from 0 to 19, got 20"),
        ((RL, GRID), {"order": 2.0}, ValueError, "order must be an integer from 0 to 19, got 2.0"),
        ((RL, GRID), {"order": True}, ValueError, "order must be an integer from 0 to 19, got True"),
        ((RL, oc.grids.Uniform(h=0.1, n=11)), {"order": 10}, ValueError, "order 10 needs n >= 12 nodes"),
        ((RL, GRID), {"eps": 1e-17}, ValueError, "eps must be between machine epsilon"),
        ((RL, GRID), {"eps": 0.1}, ValueError, "eps must be between machine epsilon"),
        ((RL, GRID), {"output_shift": 1.0}, ValueError, "output_shift must be a number from 0 to below 1"),
        ((RL, GRID), {"output_shift": -0.25}, ValueError, "output_shift must be a number from 0 to below 1"),
        ((RL, GRID), {"parity": "even"}, NotImplementedError, "parity arrives in M4"),
        ((RL, GRID), {"parity": "both"}, ValueError, "parity must be None, 'even' or 'odd'"),
        ((RL, GRID), {"backend": "direct"}, ValueError, "backend must be one of"),
        ((RL, GRID), {"backend": "fmm"}, NotImplementedError, "the FMM backend arrives in M3"),
        ((RL, oc.grids.Uniform(h=1e-3, n=2001)), {}, NotImplementedError, 'pass backend="dense"'),
        ((RL, GRID), {"data": oc.power(0.5, at=0)}, TypeError, "data must be a Form or None"),
        ((RL, GRID), {"result": 2.0}, TypeError, "result must be a Form or None"),
        (
            (oc.Kernel(oc.Term(1.0), value=lambda y, r: y + r), GRID),
            {},
            NotImplementedError,
            "kernels with value arrive in M4",
        ),
        (
            (oc.Kernel(oc.Term(lambda y, r: np.exp(-(y**2) - r**2)), difference=True), GRID),
            {},
            ValueError,
            "difference=True does not hold",
        ),
        (
            (oc.Kernel(oc.Term(infinite_at_half)), GRID),
            {},
            ValueError,
            r"not finite at y = 0, r = 0\.5, away from its declared points",
        ),
    ],
    ids=[
        "kernel",
        "grid",
        "order-high",
        "order-float",
        "order-bool",
        "order-nodes",
        "eps-small",
        "eps-large",
        "shift-one",
        "shift-negative",
        "parity",
        "parity-name",
        "backend",
        "fmm",
        "auto-large",
        "data",
        "result",
        "value",
        "flags",
        "not-finite",
    ],
)
def test_conv_rejects(args, kwargs, error, message):
    with pytest.raises(error, match=message):
        oc.Conv(*args, **kwargs)
```

In `tests/test_package.py`, replace:
```python
def test_public_api_is_empty_until_m2():
    assert openconv.__all__ == []
```
with:
```python
def test_public_api_holds_the_core():
    assert openconv.__all__ == ["Conv", "Form", "Kernel", "Term", "grids", "kernels", "log", "power"]
    assert all(hasattr(openconv, name) for name in openconv.__all__)
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_plan.py tests/test_package.py`
Expected: `1 error`: collecting `tests/test_plan.py` fails with `AttributeError: module 'openconv' has no attribute 'Kernel'. Did you mean: 'kernels'?`. The collection error stops the run before `tests/test_package.py`.

- [ ] **Step 3: Write the plan, the backend check and the exports**

`src/openconv/plan.py`:
```python
"""The plan (spec Sections 5.3, 12 and 13): Conv checks its inputs and builds T and C once, and execute applies them."""

import numbers
import operator

import numpy as np
from numpy.typing import ArrayLike

from openconv.backends import check, choose
from openconv.backends.dense import NotFiniteError
from openconv.forms import Form
from openconv.grids import Grid
from openconv.kernels.terms import Kernel
from openconv.trapezoid import EPS, Sites

MAX_ORDER = 19
MACHINE = float(np.finfo(float).eps)
MAX_EPS = 1e-2
PARITIES = ("even", "odd")
SAMPLES = (9, 11)  # the outputs and grid points on which the flags are checked (spec Section 13)


class Conv:
    """The plan of one transform on one grid: g = conv.execute(f) computes T f + C f (spec Section 5.3)."""

    def __init__(  # noqa: PLR0913
        self,
        kernel: Kernel,
        grid: Grid,
        *,
        order: int = 6,
        output_shift: float = 0.0,
        eps: float = EPS,
        parity: str | None = None,
        backend: str = "auto",
        data: Form | None = None,
        result: Form | None = None,
    ) -> None:
        if not isinstance(kernel, Kernel):
            raise TypeError(f"kernel must be a Kernel, got {kernel!r}")
        if not isinstance(grid, Grid):
            raise TypeError(f"grid must be a grid from openconv.grids, got {grid!r}")
        for name, form in (("data", data), ("result", result)):
            if form is not None and not isinstance(form, Form):
                raise TypeError(f"{name} must be a Form or None, got {form!r}")
        order, theta, eps = _order(order, grid.n), _shift(output_shift), _eps(eps)
        _parity(parity)
        check(backend, grid.n)
        if kernel.value is not None:
            raise NotImplementedError("kernels with value arrive in M4: declare the kernel by its terms meanwhile")
        self.output_grid = grid.shifted(theta)
        kernel.check_flags(_sample(self.output_grid.r, SAMPLES[0]), _sample(grid.r, SAMPLES[1]))
        sites = Sites(kernel, grid, order=order, theta=theta, eps=eps, data=data, result=result)
        rule = sites.rule()
        try:
            self._backend = choose(backend, rule.points)
        except NotFiniteError as err:
            raise ValueError(
                f"the kernel is not finite at y = {sites.y[err.target]:.6g}, r = {grid.r[err.source]:.6g},"
                " away from its declared points: declare the point with power or log",
            ) from err
        self._corrections = rule.corrections
        self._n = grid.n
        self.y = sites.y

    def execute(self, f: ArrayLike) -> np.ndarray:
        """T f + C f for samples f of shape (n,) or (n, m), real or complex (spec Section 12)."""
        f = _samples(f)
        if f.ndim not in (1, 2) or f.shape[0] != self._n:
            raise ValueError(f"f must have shape (n,) or (n, m) with n = {self._n}, got shape {f.shape}")
        return self._backend.apply(f) + self._corrections @ f


def _order(order: int, n: int) -> int:
    try:
        k = operator.index(order)
    except TypeError:
        k = -1
    if isinstance(order, bool) or not 0 <= k <= MAX_ORDER:
        raise ValueError(f"order must be an integer from 0 to {MAX_ORDER}, got {order!r}")
    if n < k + 2:
        raise ValueError(f"order {k} needs n >= {k + 2} nodes, but the grid has n = {n}: lower the order or add nodes")
    return k


def _shift(theta: float) -> float:
    if isinstance(theta, bool) or not isinstance(theta, numbers.Real) or not 0 <= theta < 1:
        raise ValueError(f"output_shift must be a number from 0 to below 1, got {theta!r}")
    return float(theta)


def _eps(eps: float) -> float:
    if isinstance(eps, bool) or not isinstance(eps, numbers.Real) or not MACHINE <= eps <= MAX_EPS:
        raise ValueError(f"eps must be between machine epsilon ({MACHINE:.3g}) and {MAX_EPS:g}, got {eps!r}")
    return float(eps)


def _parity(parity: str | None) -> None:
    if parity is None:
        return
    if parity not in PARITIES:
        raise ValueError(f"parity must be None, 'even' or 'odd', got {parity!r}")
    raise NotImplementedError("parity arrives in M4")


def _sample(x: np.ndarray, m: int) -> np.ndarray:
    """m points of x, evenly spread from the first to the last."""
    return x[np.linspace(0, len(x) - 1, m).round().astype(int)]


def _samples(f: object) -> np.ndarray:
    """f as float64 or complex128; what NumPy cannot read as numbers raises TypeError (spec Section 12)."""
    try:
        a = np.asarray(f)
        if a.dtype.kind == "O":
            a = _numbers(a)
    except (TypeError, ValueError) as err:
        raise TypeError(f"f must be a numeric array, got {type(f).__name__}") from err
    if a.dtype.kind not in "biufc":
        raise TypeError(f"f must be a numeric array, got {type(f).__name__} of dtype {a.dtype}")
    return a.astype(complex if a.dtype.kind == "c" else float)


def _numbers(a: np.ndarray) -> np.ndarray:
    """An object array of numbers as a real array, or a complex one if they are complex."""
    try:
        return a.astype(float)
    except TypeError:
        return a.astype(complex)
```

In `src/openconv/backends/__init__.py`, replace:
```python
def choose(name: str, points: Points) -> Dense:
    """The backend of that name on the points; "auto" takes the dense one up to DENSE_LIMIT sources."""
    if name not in NAMES:
        raise ValueError(f"backend must be one of {', '.join(map(repr, NAMES))}, got {name!r}")
    if name == "fmm":
        raise NotImplementedError("the FMM backend arrives in M3")
    if name == "fft":
        raise NotImplementedError("the FFT backend arrives in M6")
    if name == "auto" and len(points.sources) > DENSE_LIMIT:
        raise NotImplementedError(
            f'"auto" takes the FMM above n = {DENSE_LIMIT}, which arrives in M3; pass backend="dense" meanwhile',
        )
    return Dense(points)
```
with:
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
    return Dense(points)
```

`src/openconv/__init__.py`:
```python
"""openConv: one-dimensional integral transforms with singular kernels."""

from importlib.metadata import version

from openconv import grids, kernels
from openconv.forms import Form
from openconv.kernels import Kernel, Term, log, power
from openconv.plan import Conv

__all__ = ["Conv", "Form", "Kernel", "Term", "grids", "kernels", "log", "power"]
__version__ = version("openconv")
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_plan.py tests/test_package.py`
Expected: `39 passed`, in about 6 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `533 passed, 31 deselected`, in about 82 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/plan.py src/openconv/backends/__init__.py src/openconv/__init__.py tests/test_plan.py tests/test_package.py
git commit -q -m "feat: plan with Conv and apply with execute, and export the core"
git log --oneline -1
```
Expected: `34 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 6: The built-ins 1, 5, 6 and 8 on Uniform

**Files:**
- Create: `src/openconv/kernels/builtin.py`
- Modify: `src/openconv/kernels/__init__.py`
- Test: `tests/test_builtins.py`

**Interfaces:**
- Consumes:
  - Task 2: `Kernel`, `Term` and `power` from `openconv.kernels.terms`. The tests use `Kernel.__call__`, `difference` and `check_flags`.
  - Task 1 and Task 5: `oc.grids.Uniform`, and `oc.Conv` with `y` and `execute`.
  - Task 4 and M2a, in the tests: `Sites(...).needed()` and `prefetch`.
- Produces, in `openconv.kernels.builtin`, re-exported by `openconv.kernels`:
  - `gaussian(sigma: float) -> Kernel` (kernel 1), `causal_exponential(tau: float) -> Kernel` (kernel 5), `running_integral() -> Kernel` (kernel 6) and `riemann_liouville(nu: float) -> Kernel` (kernel 8).
  - `_positive(name: str, x: float) -> float`, which Task 7 uses too.

**Decisions.**
- The built-ins are declared by terms and factors, as a user would declare them (Section 6.5), each with `difference=True`. Kernels 5, 6 and 8 have the support `"r < y"`, so each integral ends at $y$, where kernels 5 and 6 jump and kernel 8 has its power. Kernel 8 adds `power(nu - 1, at=y)` and takes $1/\Gamma(\nu)$ from `scipy.special.rgamma`.
- A parameter must be a positive finite real number, or `ValueError` names it and the value it got. Python counts `True` as 1, so booleans are rejected explicitly.
- Kernel 5's coefficient $e^{(r - y)/\tau}$ overflows far past $y$, outside its support, so it runs with overflow warnings off. `Kernel.__call__` sets it to zero there (Task 2).
- `test_builtins_are_their_formulas` compares each kernel with its formula in Section 6.5 at 15 pairs, to $10^{-15}$, and checks its flags. Kernel 8 is also checked at $\nu = 2.5$, where its power is positive.
- `test_reference_agrees_with_quadrature` checks each closed-form reference against mpmath quadrature at 60 digits, at $y = 0.3$ and $1.7$ (Section 6.5). The tolerance is $10^{-31}$; the largest difference is $9.1 \times 10^{-33}$, for kernel 8 at $y = 1.7$.
- `test_orders_on_the_natural_grid` runs each kernel on Uniform from 0 to 3, for $k \in \{2, 6, 10\}$ and $\theta \in \{0, \tfrac12\}$ (Section 14). The data are $e^{-r^2}$, or $e^r$ for kernel 8, whose reference is then the incomplete gamma function. The error is relative to the output, since every output is positive (Section 14). Outputs within $D = 0.5$ of a grid end are near it. There the order between $h$ and $h/2$ must reach $k - 0.3$ (criterion 3), and elsewhere $k + 1 + \alpha - 0.3$ (criterion 2). Here $\alpha = 0$ for kernels 1, 5 and 6, and $\alpha = \nu - 1 = -\tfrac12$ for kernel 8.
- Each order has its own coarse step, at which the errors at $h$ and $h/2$ are past the data resolution and above rounding. The step is $1/32$ for $k = 2$ and $6$. For $k = 10$ it is $1/8$ for kernels 1 and 6, $1/16$ for kernel 5 and $1/4$ for kernel 8.
- The module fixture prefetches the moments of all 48 plans in parallel (Task 4).

The measured orders, near and far, are the lower of $\theta = 0$ and $\tfrac12$. For kernel 8 the far bounds are $0.5$ lower.

| Kernel | $k = 2$ | $k = 6$ | $k = 10$ |
|---|---|---|---|
| bounds | 1.7 / 2.7 | 5.7 / 6.7 | 9.7 / 10.7 |
| 1 `gaussian` | 2.97 / 3.00 | 6.90 / 6.97 | 10.52 / 10.88 |
| 5 `causal_exponential` | 1.95 / 3.01 | 6.06 / 7.05 | 10.60 / 11.53 |
| 6 `running_integral` | 2.00 / 2.95 | 5.96 / 6.94 | 10.56 / 11.37 |
| 8 `riemann_liouville` | 2.03 / 2.47 | 6.04 / 6.39 | 10.65 / 11.63 |

- [ ] **Step 1: Write the failing tests**

`tests/test_builtins.py`:
```python
"""The built-in kernels 1, 5, 6 and 8 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import mpmath as mp
import numpy as np
import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

Y = np.array([[0.3], [1.1], [2.0]])
R = np.array([[0.1, 0.7, 1.1, 1.6, 2.4]])
SIGMA = TAU = NU = 0.5
L, D = 3.0, 0.5  # the grid runs from 0 to L, and outputs within D of an end are near it
THETAS = (0.0, 0.5)


@dataclass(frozen=True)
class Case:
    """A built-in with smooth data, K f and its integral over the grid in mpmath, and the steps its orders need."""

    kernel: oc.Kernel
    data: Callable[[np.ndarray], np.ndarray]
    integrand: Callable  # K(y, r) f(r)
    reference: Callable
    alpha: float  # the exponent of the least regular site: criterion 2 predicts the order k + 1 + alpha
    steps: dict[int, float]  # the coarse step for each order, past the data resolution and above rounding


def gaussian_reference(y):
    """The integral of exp(-(y - r)^2 / (2 sigma^2) - r^2) over r from 0 to L."""
    c, m = 1 + 1 / (2 * SIGMA**2), y / (1 + 2 * SIGMA**2)  # the exponent is -c (r - m)^2 - c m (y - m)
    return mp.exp(-c * m * (y - m)) * mp.sqrt(mp.pi / c) / 2 * (mp.erf(mp.sqrt(c) * (L - m)) + mp.erf(mp.sqrt(c) * m))


def causal_reference(y):
    """The integral of exp(-(y - r) / tau - r^2) over r from 0 to y."""
    s = 1 / (2 * TAU)  # the exponent is -(r - s)^2 + s^2 - y / tau
    return mp.exp(s**2 - y / TAU) * mp.sqrt(mp.pi) / 2 * (mp.erf(y - s) + mp.erf(s))


CASES = {
    "gaussian": Case(
        oc.kernels.gaussian(SIGMA),
        lambda r: np.exp(-(r**2)),
        lambda y, r: mp.exp(-((y - r) ** 2) / (2 * SIGMA**2) - r**2),
        gaussian_reference,
        0.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 8},
    ),
    "causal_exponential": Case(
        oc.kernels.causal_exponential(TAU),
        lambda r: np.exp(-(r**2)),
        lambda y, r: mp.exp(-(y - r) / TAU - r**2),
        causal_reference,
        0.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 16},
    ),
    "running_integral": Case(
        oc.kernels.running_integral(),
        lambda r: np.exp(-(r**2)),
        lambda _y, r: mp.exp(-(r**2)),
        lambda y: mp.sqrt(mp.pi) / 2 * mp.erf(y),
        0.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 8},
    ),
    "riemann_liouville": Case(
        oc.kernels.riemann_liouville(NU),
        np.exp,
        lambda y, r: (y - r) ** (NU - 1) / mp.gamma(NU) * mp.exp(r),
        lambda y: mp.exp(y) * mp.gammainc(NU, 0, y, regularized=True),
        NU - 1,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 4},
    ),
}


def uniform(h):
    return oc.grids.Uniform(h=h, n=round(L / h) + 1)


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of every plan below, computed in parallel: Conv computes what is missing one by one."""
    prefetch(
        [
            p
            for case in CASES.values()
            for k, h in case.steps.items()
            for step in (h, h / 2)
            for theta in THETAS
            for p in Sites(case.kernel, uniform(step), order=k, theta=theta).needed()
        ],
    )


def order(coarse, fine):
    return math.log2(coarse / fine)


@pytest.mark.parametrize(
    ("kernel", "formula"),
    [
        (oc.kernels.gaussian(0.5), lambda y, r: np.exp(-2 * (y - r) ** 2)),
        (oc.kernels.causal_exponential(0.5), lambda y, r: np.where(r < y, np.exp(2 * (r - y)), 0.0)),
        (oc.kernels.running_integral(), lambda y, r: np.where(r < y, 1.0, 0.0)),
        (
            oc.kernels.riemann_liouville(0.5),
            lambda y, r: np.where(r < y, np.abs(y - r) ** -0.5 / math.sqrt(math.pi), 0),
        ),
        (
            oc.kernels.riemann_liouville(2.5),
            lambda y, r: np.where(r < y, (y - r) ** 1.5 / (0.75 * math.sqrt(math.pi)), 0),
        ),
    ],
    ids=["gaussian", "causal_exponential", "running_integral", "riemann_liouville", "riemann_liouville-2.5"],
)
def test_builtins_are_their_formulas(kernel, formula):
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = formula(Y, R)
    assert np.allclose(kernel(Y, R), expected, rtol=1e-15, atol=0)
    assert kernel.difference
    kernel.check_flags(np.linspace(0.05, 2.0, 9), np.linspace(0.02, 2.5, 11))


@pytest.mark.parametrize(
    ("make", "value", "message"),
    [
        (oc.kernels.gaussian, 0.0, "sigma must be a positive finite number, got 0.0"),
        (oc.kernels.gaussian, np.inf, "sigma must be a positive finite number, got inf"),
        (oc.kernels.gaussian, "1", "sigma must be a positive finite number, got '1'"),
        (oc.kernels.causal_exponential, -1.0, "tau must be a positive finite number, got -1.0"),
        (oc.kernels.riemann_liouville, np.nan, "nu must be a positive finite number, got nan"),
        (oc.kernels.riemann_liouville, True, "nu must be a positive finite number, got True"),
    ],
)
def test_builtins_reject(make, value, message):
    with pytest.raises(ValueError, match=message):
        make(value)


@pytest.mark.parametrize("y", [0.3, 1.7])
@pytest.mark.parametrize("name", CASES)
def test_reference_agrees_with_quadrature(name, y):
    case = CASES[name]
    with mp.workdps(60):  # the endpoint singularity of kernel 8 costs quadrature half the digits
        v = mp.mpf(y)
        quad = mp.quad(lambda r: case.integrand(v, r), [0, v, L] if name == "gaussian" else [0, v])
        assert abs(case.reference(v) / quad - 1) < 1e-31  # 9.1e-33 for kernel 8 at y = 1.7


def errors(case, h, k, theta):
    """The largest errors relative to the outputs, near the grid ends and away from them."""
    grid = uniform(h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta)
    inside = (conv.y > 0) & (conv.y <= L)
    y = conv.y[inside]
    with mp.workdps(30):
        exact = np.array([float(case.reference(mp.mpf(v))) for v in y])
    error = np.abs(conv.execute(case.data(grid.r))[inside] / exact - 1)
    near = (y <= D) | (y >= L - D)
    return error[near].max(), error[~near].max()


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6, 10])
@pytest.mark.parametrize("name", CASES)
def test_orders_on_the_natural_grid(name, k, theta):
    """Criterion 3 within D of the grid ends and criterion 2 away from them, between the steps h and h/2."""
    case = CASES[name]
    (near, far), (near_fine, far_fine) = (errors(case, h, k, theta) for h in (case.steps[k], case.steps[k] / 2))
    assert order(near, near_fine) >= k - 0.3
    assert order(far, far_fine) >= k + 1 + case.alpha - 0.3
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_builtins.py`
Expected: `1 error`: collecting `tests/test_builtins.py` fails with `AttributeError: module 'openconv.kernels' has no attribute 'gaussian'`.

- [ ] **Step 3: Write the built-ins and export them**

`src/openconv/kernels/builtin.py`:
```python
"""The built-in kernels (spec Section 6.5), declared by terms and factors as a user would declare them."""

import math
import numbers

import numpy as np
from scipy.special import rgamma

from openconv.kernels.terms import Kernel, Term, power


def _positive(name: str, x: float) -> float:
    if isinstance(x, bool) or not isinstance(x, numbers.Real) or not (math.isfinite(x) and x > 0):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}")
    return float(x)


def gaussian(sigma: float) -> Kernel:
    """Kernel 1: exp(-(y - r)^2 / (2 sigma^2)), with no singular points."""
    s = _positive("sigma", sigma)
    return Kernel(Term(lambda y, r: np.exp(-((y - r) ** 2) / (2 * s**2))), difference=True)


def causal_exponential(tau: float) -> Kernel:
    """Kernel 5: exp(-(y - r) / tau) for r < y, a jump at y."""
    t = _positive("tau", tau)

    def coefficient(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):  # far past y, outside the support
            return np.exp((r - y) / t)

    return Kernel(Term(coefficient), support="r < y", difference=True)


def running_integral() -> Kernel:
    """Kernel 6: 1 for r < y, a jump at y."""
    return Kernel(Term(1.0), support="r < y", difference=True)


def riemann_liouville(nu: float) -> Kernel:
    """Kernel 8: (y - r)^(nu - 1) / Gamma(nu) for r < y, a one-sided power at y that meets the grid start."""
    v = _positive("nu", nu)
    return Kernel(Term(float(rgamma(v)), power(v - 1, at=lambda y: y)), support="r < y", difference=True)
```

`src/openconv/kernels/__init__.py`:
```python
"""Kernels (spec Section 6): declarations by terms, and the built-ins."""

from openconv.kernels.builtin import causal_exponential, gaussian, riemann_liouville, running_integral
from openconv.kernels.terms import Kernel, Power, Term, log, power

__all__ = [
    "Kernel",
    "Power",
    "Term",
    "causal_exponential",
    "gaussian",
    "log",
    "power",
    "riemann_liouville",
    "running_integral",
]
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_builtins.py`
Expected: `43 passed`, in about 11 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `576 passed, 31 deselected`, in about 86 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/kernels tests/test_builtins.py
git commit -q -m "feat(kernels): add the built-ins 1, 5, 6 and 8"
git log --oneline -1
```
Expected: `36 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 7: The built-ins 12 to 15 on Log

**Files:**
- Modify: `src/openconv/kernels/builtin.py` (add `_count` after `_positive`, and the kernels 12 to 15 at the end), `src/openconv/kernels/__init__.py`, `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (criterion 3 and Section 14)
- Test: `tests/test_builtins_log.py`

**Interfaces:**
- Consumes:
  - Task 6: `_positive`.
  - Task 2: `Kernel`, `Term` and `power`. The tests use `Kernel.terms`, `Term.factors`, `Power.at`, `homogeneous`, `check_flags` and `oc.power`.
  - Task 1 and Task 5: `oc.grids.Log` (`r0`, `h`, `n`, `r`), and `oc.Conv` with `y` and `execute`.
  - Task 4 and M2a, in the tests: `Sites(...).needed()` and `prefetch`.
- Produces, in `openconv.kernels.builtin`, re-exported by `openconv.kernels`:
  - `abel() -> Kernel` (kernel 12), `abel_inverse_kernel() -> Kernel` (kernel 13), `cormack(n: int) -> Kernel` (kernel 14) and `erdelyi_kober(nu: float) -> Kernel` (kernel 15). Task 8 uses the first two.
  - `_count(name: str, n: int) -> int`.

**Decisions.**
- The kernels follow Section 6.5. Each has the support `"r > y"` and is homogeneous, with $q = 0$, $-1$, $0$ and $2\nu - 1$. Each declares its powers at $y$ and $-y$, with the exponent $-\tfrac12$ for kernels 12 to 14 and $\nu - 1$ for kernel 15. Kernels 12 and 15 declare the zero of $2r$ at 0 with `power(1, at=0)`.
- Kernel 14 is the polynomial $P_n = r^n T_n(y/r)$ times $r^{1 - n}$. Its coefficient is $2 P_n$, from the recurrence $P_j = 2y P_{j-1} - r^2 P_{j-2}$. The factor $r^{1 - n}$ is declared at 0: the zero of $2r$ for $n = 0$, nothing for $n = 1$, and the pole of order $n - 1$ for $n \ge 2$ (`test_cormack_declares_its_zero_or_pole_at_0`).
- `n` must be an integer of at least 0 (`_count`), and `nu` a positive finite number. Booleans are rejected.
- `test_builtins_are_their_formulas` compares each kernel with its formula at 15 pairs, to $10^{-14}$. It covers kernel 14 at $n = 0$, 1 and 3 and kernel 15 at $\nu = \tfrac14$ and $2.5$, and checks the degree $q$.
- `test_reference_agrees_with_quadrature` substitutes $r = y + u^p$ with $p = 1/(1 + \alpha)$, which cancels the power at $y$. Tanh-sinh quadrature in $r$ misses the mass next to $y$ and stalls near $10^{-16}$ for kernel 15.
- The natural grid is Log (Section 6.5). The tests use a Log grid whose top end is at $r = 0.8$ and which spans 8 in $t$, so it starts at $0.8\, e^{-8} \approx 2.7 \times 10^{-4}$. In $t$ the data $e^{-r^2}$ vary on the scale $1/(2r^2)$, so a low top keeps them resolved. Outputs within 1 in $t$ of an end are near it.
- The references are closed forms of the integral from $y$ to the top end $R$. Kernel 12 with the data $e^{-r^2}$ gives $\sqrt\pi\, e^{-y^2} \operatorname{erf} \sqrt{R^2 - y^2}$. The $K_0$ of Section 6.5 needs the range to infinity, so kernel 13 takes the data $r e^{-r^2}$, whose integral is half of kernel 12's. Kernel 14 with $n = 3$ and the data $r^3 e^{-r^2}$ gives a sum of incomplete gamma functions (the Hermite form). Kernel 15 with $\nu = \tfrac14$ and the data $e^{-r^2}$ gives $e^{-y^2} P(\nu, R^2 - y^2)$.
- The error is relative to the output, or to $\sum_j \lvert K(y, r_j) f_j \rvert\, h\, r_j$ where that is larger, since kernel 14's integrand changes sign (Section 14). Outputs at or past the top end are left out, since their integrals are empty.
- `test_orders_on_the_natural_grid` checks criteria 2 and 3 as in Task 6, for $k \in \{2, 6\}$ and $\theta \in \{0, \tfrac12\}$. The coarse steps for $k = 2$ and $6$ are $1/64$ and $1/32$ for kernels 12 and 13, $1/32$ and $1/64$ for kernel 14, and $1/32$ for kernel 15. The far bound uses $\alpha = -\tfrac12$, or $\nu - 1 = -\tfrac34$ for kernel 15.
- **Order 10 on Log is held to tolerances, not to an observed order.** At $k = 10$ the near-end errors on Log settle to $c\, h^{10}$ only below $h = 1/32$, and at $h = 1/64$ they already reach rounding. So no pair of steps shows the order that criterion 3 asks for.
  - Between $h = 1/16$ and $1/32$, kernels 12 and 13 reach 9.43 near the ends, below 9.7. The other kernels pass there, kernel 15 by 0.2.
  - With the data $r^2$, which a Log grid resolves well, kernel 12's error one step from the grid end, divided by $h^{10}$, is 192, 370 and 515 at $h = 1/8$, $1/16$ and $1/32$.
  - The planner is not the cause. On Uniform the rule at a far end equals the mirrored rule at the start to about $10^{-16}$. Without the point $-y$, the error divided by $h^{10}$ at the same steps still changes: $-214$, $-514$, $-257$.
  - The same slow approach shows at $k = 6$, where the steps can go low enough. For kernel 15 on a Log grid ending at $r = 1$, the error one step from the end divided by $h^6$ goes $0.83$, $-0.93$, $-2.18$, $-2.90$, $-2.85$ from $h = 1/16$ to $1/256$.
  - So `test_order_10_is_held_to_tolerances` holds the largest near and far errors at $h = 1/32$ to 5 times their measured values, rounded up to a power of ten (Section 14).
  - Criterion 2 stops at rounding ("until the data resolution or rounding limits it"), but criterion 3 named no such limit. With the user's approval (2026-09-30), Step 6 gives criterion 3 the same clause and says that order 10 on Log is held to tolerances, and adds the same to the accuracy matrix of Section 14.
- The module fixture prefetches the moments of the coarse steps and of $h = 1/32$ at $k = 10$, 199 problems in all. The plans at $h/2$ need the same problems, since positions count in steps.

The measured orders, near and far, are the lower of $\theta = 0$ and $\tfrac12$, and the order-10 errors are the larger:

| Kernel | $k = 2$ | $k = 6$ | $k = 10$ at $h = 1/32$, near / far (tolerances) |
|---|---|---|---|
| bounds, $\alpha = -\tfrac12$ | 1.7 / 2.2 | 5.7 / 6.2 | |
| 12 `abel`, 13 `abel_inverse_kernel` | 1.99 / 2.35 | 5.96 / 6.93 | $3.8 \times 10^{-12}$ / $4.3 \times 10^{-14}$ ($10^{-10}$ / $10^{-12}$) |
| 14 `cormack(3)` | 2.07 / 2.43 | 7.76 / 6.54 | $1.0 \times 10^{-11}$ / $2.5 \times 10^{-13}$ ($10^{-10}$ / $10^{-11}$) |
| 15 `erdelyi_kober(0.25)`, far bounds 1.95 and 5.95 | 1.97 / 2.18 | 6.07 / 6.63 | $2.1 \times 10^{-12}$ / $7.7 \times 10^{-15}$ ($10^{-10}$ / $10^{-13}$) |

- [ ] **Step 1: Write the failing tests**

`tests/test_builtins_log.py`:
```python
"""The built-in kernels 12 to 15 (spec Sections 3, 6.5 and 14): formulas, references and orders on Log."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import mpmath as mp
import numpy as np
import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

Y = np.array([[0.3], [1.1], [2.0]])
R = np.array([[0.1, 0.7, 1.1, 1.6, 2.4]])
NU, N = 0.25, 3
TOP, SPAN, D = 0.8, 8.0, 1.0  # the grid ends at r = TOP and spans SPAN in t, and near means within D in t of an end
THETAS = (0.0, 0.5)
STEP_10 = 1 / 32  # at order 10 the errors reach rounding before they settle to their order: they are held to tolerances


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
    """The integral of 2 r exp(-r^2) / sqrt(r^2 - y^2) over r from y to top."""
    return mp.sqrt(mp.pi) * mp.exp(-(y**2)) * mp.erf(mp.sqrt(top**2 - y**2))


def hermite(y, top):
    """The integral of 2 r T_N(y / r) r^N exp(-r^2) / sqrt(r^2 - y^2), where r^N T_N(y / r) = Re (y + i u)^N and u^2 = r^2 - y^2."""
    u2 = top**2 - y**2
    terms = (
        mp.binomial(N, 2 * j) * (-1) ** j * y ** (N - 2 * j) * mp.gammainc(j + 0.5, 0, u2) for j in range(N // 2 + 1)
    )
    return mp.exp(-(y**2)) * mp.fsum(terms)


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
        ],
    )


def order(coarse, fine):
    return math.log2(coarse / fine)


@pytest.mark.parametrize(
    ("kernel", "formula", "q"),
    [
        (oc.kernels.abel(), lambda y, r: 2 * r / np.sqrt(r**2 - y**2), 0),
        (oc.kernels.abel_inverse_kernel(), lambda y, r: 1 / np.sqrt(r**2 - y**2), -1),
        (oc.kernels.cormack(0), lambda y, r: 2 * r / np.sqrt(r**2 - y**2), 0),
        (oc.kernels.cormack(1), lambda y, r: 2 * y / np.sqrt(r**2 - y**2), 0),
        (oc.kernels.cormack(3), lambda y, r: 2 * r * np.cos(3 * np.arccos(y / r)) / np.sqrt(r**2 - y**2), 0),
        (oc.kernels.erdelyi_kober(0.25), lambda y, r: 2 * r * (r**2 - y**2) ** -0.75 / math.gamma(0.25), -0.5),
        (oc.kernels.erdelyi_kober(2.5), lambda y, r: 2 * r * (r**2 - y**2) ** 1.5 / (0.75 * math.sqrt(math.pi)), 4),
    ],
    ids=["abel", "abel_inverse_kernel", "cormack-0", "cormack-1", "cormack-3", "erdelyi_kober", "erdelyi_kober-2.5"],
)
def test_builtins_are_their_formulas(kernel, formula, q):
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.where(R > Y, formula(Y, R), 0.0)
    assert np.allclose(kernel(Y, R), expected, rtol=1e-14, atol=0)
    assert kernel.homogeneous == q
    kernel.check_flags(np.linspace(0.05, 2.0, 9), np.linspace(0.02, 2.5, 11))


@pytest.mark.parametrize(
    ("n", "declared"),
    [(0, [oc.power(1, at=0)]), (1, []), (2, [oc.power(-1, at=0)]), (3, [oc.power(-2, at=0)])],
)
def test_cormack_declares_its_zero_or_pole_at_0(n, declared):
    """The zero of 2r for n = 0, as in abel, nothing for n = 1, and the pole of order n - 1 for n >= 2 (spec 6.5)."""
    assert [f for f in oc.kernels.cormack(n).terms[0].factors if f.at == 0] == declared


@pytest.mark.parametrize(
    ("make", "value", "message"),
    [
        (oc.kernels.cormack, -1, "n must be an integer >= 0, got -1"),
        (oc.kernels.cormack, 1.5, "n must be an integer >= 0, got 1.5"),
        (oc.kernels.cormack, True, "n must be an integer >= 0, got True"),
        (oc.kernels.erdelyi_kober, 0.0, "nu must be a positive finite number, got 0.0"),
        (oc.kernels.erdelyi_kober, np.inf, "nu must be a positive finite number, got inf"),
    ],
)
def test_builtins_reject(make, value, message):
    with pytest.raises(ValueError, match=message):
        make(value)


@pytest.mark.parametrize("y", [0.3, 1.7])
@pytest.mark.parametrize("name", CASES)
def test_reference_agrees_with_quadrature(name, y):
    """With r = y + u^p and p = 1 / (1 + alpha) the power at y cancels: tanh-sinh in r misses the mass next to y."""
    case = CASES[name]
    p = 1 / (1 + case.alpha)
    with mp.workdps(60):
        v, top = mp.mpf(y), mp.mpf(2.5)
        quad = p * mp.quad(lambda u: case.smooth(v, v + u**p), [0, (top - v) ** (1 / p)])
        assert abs(case.reference(v, top) / quad - 1) < 1e-31


def errors(case, h, k, theta):
    """The largest errors near the grid ends and away from them, relative to the output or to the sum of |K f| (spec 14)."""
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
    near = (t <= D) | (t >= SPAN - D)
    return error[near].max(), error[~near].max()


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6])
@pytest.mark.parametrize("name", CASES)
def test_orders_on_the_natural_grid(name, k, theta):
    """Criterion 3 within D of the grid ends and criterion 2 away from them, between the steps h and h/2."""
    case = CASES[name]
    (near, far), (near_fine, far_fine) = (errors(case, h, k, theta) for h in (case.steps[k], case.steps[k] / 2))
    assert order(near, near_fine) >= k - 0.3
    assert order(far, far_fine) >= k + 1 + case.alpha - 0.3


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("name", CASES)
def test_order_10_is_held_to_tolerances(name, theta):
    """At order 10 on Log the errors approach their order so slowly that rounding sets in first (criterion 3)."""
    near, far = errors(CASES[name], STEP_10, 10, theta)
    assert near < CASES[name].tolerances[0]
    assert far < CASES[name].tolerances[1]
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_builtins_log.py`
Expected: `1 error`: collecting `tests/test_builtins_log.py` fails with `AttributeError: module 'openconv.kernels' has no attribute 'abel'`.

- [ ] **Step 3: Write the built-ins and export them**

In `src/openconv/kernels/builtin.py`, replace:
```python
def _positive(name: str, x: float) -> float:
    if isinstance(x, bool) or not isinstance(x, numbers.Real) or not (math.isfinite(x) and x > 0):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}")
    return float(x)
```
with:
```python
def _positive(name: str, x: float) -> float:
    if isinstance(x, bool) or not isinstance(x, numbers.Real) or not (math.isfinite(x) and x > 0):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}")
    return float(x)


def _count(name: str, n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {n!r}")
    return int(n)
```

At the end of `src/openconv/kernels/builtin.py`, append:
```python
def abel() -> Kernel:
    """Kernel 12: 2r / sqrt(r^2 - y^2) for r > y, powers at y and -y, with the zero of 2r at 0 declared."""
    return Kernel(
        Term(2.0, power(1, at=0), power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)),
        support="r > y",
        homogeneous=0,
    )


def abel_inverse_kernel() -> Kernel:
    """Kernel 13: 1 / sqrt(r^2 - y^2) for r > y, powers at y and -y."""
    return Kernel(Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)), support="r > y", homogeneous=-1)


def cormack(n: int) -> Kernel:
    """Kernel 14: 2r T_n(y / r) / sqrt(r^2 - y^2) for r > y, as the polynomial r^n T_n(y / r) times r^(1 - n).

    The factor r^(1 - n) is declared at 0: the zero of 2r for n = 0, and a pole of order n - 1 for n >= 2.
    """
    m = _count("n", n)

    def coefficient(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        before, now = np.ones_like(y), y  # P_0 and P_1, with P_j = r^j T_j(y / r) = 2y P_(j-1) - r^2 P_(j-2)
        for _ in range(m - 1):
            before, now = now, 2 * y * now - r**2 * before
        return 2 * (now if m else before)

    at_zero = [] if m == 1 else [power(1 - m, at=0)]
    return Kernel(
        Term(coefficient, *at_zero, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)),
        support="r > y",
        homogeneous=0,
    )


def erdelyi_kober(nu: float) -> Kernel:
    """Kernel 15: 2r (r^2 - y^2)^(nu - 1) / Gamma(nu) for r > y, powers at y and -y, with the zero of 2r at 0 declared."""
    v = _positive("nu", nu)
    return Kernel(
        Term(2 * float(rgamma(v)), power(1, at=0), power(v - 1, at=lambda y: y), power(v - 1, at=lambda y: -y)),
        support="r > y",
        homogeneous=2 * v - 1,
    )
```

`src/openconv/kernels/__init__.py`:
```python
"""Kernels (spec Section 6): declarations by terms, and the built-ins."""

from openconv.kernels.builtin import (
    abel,
    abel_inverse_kernel,
    causal_exponential,
    cormack,
    erdelyi_kober,
    gaussian,
    riemann_liouville,
    running_integral,
)
from openconv.kernels.terms import Kernel, Power, Term, log, power

__all__ = [
    "Kernel",
    "Power",
    "Term",
    "abel",
    "abel_inverse_kernel",
    "causal_exponential",
    "cormack",
    "erdelyi_kober",
    "gaussian",
    "log",
    "power",
    "riemann_liouville",
    "running_integral",
]
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_builtins_log.py`
Expected: `48 passed`, in about 33 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `624 passed, 31 deselected`, in about 110 s.

- [ ] **Step 6: Record the ruling in the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
(check M). It can exceed
```
with:
```markdown
(check M), until the data resolution or rounding limits it. It can exceed
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
so its observed order is $k - 1$ (checks L and P).
```
with:
```markdown
so its observed order is $k - 1$ (checks L and P). At $k = 10$ on Log grids the errors near the ends approach their order so slowly that rounding sets in first, so there they are held to tolerances (Section 14).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
within a fixed distance of each meeting point, at two step sizes.
```
with:
```markdown
within a fixed distance of each meeting point, at two step sizes. At $k = 10$ on Log grids, where rounding comes first, the largest errors near and far are held to tolerances at one step size instead.
```

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/kernels tests/test_builtins_log.py docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "feat(kernels): add the built-ins 12 to 15" \
  -m "Criterion 3 gains the rounding clause of criterion 2, since at order 10 on Log rounding comes first."
git log --oneline -1
```
Expected: `37 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 8: The openAbel cross-check

**Files:**
- Modify: `pyproject.toml` (the dependency group `crosscheck`, as a default group), `uv.lock` (from `uv lock`)
- Test: `tests/test_openabel.py`

**Interfaces:**
- Consumes:
  - Task 7: `oc.kernels.abel()` and `oc.kernels.abel_inverse_kernel()`.
  - Task 2: `oc.Kernel`, `oc.Term`, `oc.power` and `oc.Form` with `extra`.
  - Task 1 and Task 5: `oc.grids.Uniform(h=..., n=..., start=...)`, and `oc.Conv(..., data=..., result=...)` with `execute`.
  - Task 4 and M2a, in the tests: `Sites(..., data=..., result=...).needed()` and `prefetch`.
  - openAbel 0.7.0: `openabel.Abel(n_data, forward_backward, shift, step_size, method=3, order=2, eps=...)` on the grid $r_i = (i + \text{shift})\, h$, with `execute(data)`.
- Produces: the dependency group `crosscheck = ["openabel==0.7.0"]`, among the default groups.

**Decisions.**
- `crosscheck` is a default group, so `uv sync --locked` in CI installs it. openAbel 0.7.0 has wheels for CPython 3.12 to 3.14t on macOS arm64 and on manylinux and musllinux x86_64, which cover the CI matrix (Section 14). Where it is missing, `importorskip` skips the module (Section 14: "When openAbel is installed, an optional test dependency"). So the failing step of this task is the skip before the group exists.
- The test compares three of openAbel's modes:
  - $-1$, the forward transform, is kernel 12.
  - $2$, the backward transform of a supplied derivative, is $-1/\pi$ times kernel 13.
  - $-2$, the modified forward transform, is the declaration of Section 8. The kernel is $2/\sqrt{r^2 - y^2}$, the data form $r^{-2}$ and the result form $y^{-2}$, which also carries the family $y^4 \log y$ as `extra`.
- openAbel's grid ends at $r = L = 3$ with $N = 101$ points, so $h = L/(N - 1 + \text{shift})$. Its shift moves the grid, not the outputs: the plans run on `Uniform(h=h, n=N, start=shift * h)` with $\theta = 0$. Modes $\pm 2$ run at shift $\tfrac12$ only. Kernel 13 diverges at $y = 0$, and mode $-2$ at $y = 0$ needs a limit row (M5).
- openAbel runs with its defaults, method 3 (FMM with end corrections) and its `eps`. The difference is taken per output, relative to openAbel's output, except at $y = L$, where both are 0.
- For $k = 2$ the two rules agree, except at $y = 0$. For $k = 6$ and $10$ the end corrections at the far end differ, and the outputs differ by about the error of each. The tolerances are 5 times the measured differences, rounded up to a power of ten (Section 14).
- The module fixture prefetches the moments of the 12 plans, since `Conv` would compute them one by one (Task 4).

- [ ] **Step 1: Write the test**

`tests/test_openabel.py`:
```python
"""The openAbel cross-check (spec Sections 3 and 14): the Abel plans against openAbel's transforms, mode -2 included."""

import numpy as np
import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

openabel = pytest.importorskip("openabel")

N, L = 101, 3.0  # openAbel's grid r_i = (i + shift) h, ending at r = L
DATA = {
    -1: lambda r: np.exp(-(r**2)),
    2: lambda r: -2 * np.sqrt(np.pi) * r * np.exp(-(r**2)),  # the derivative of sqrt(pi) exp(-r^2)
    -2: lambda r: np.exp(-(r**2)),
}
CASES = [  # openAbel's mode (forward_backward), its shift, the order, and 5 times the measured difference, rounded up
    (-1, 0.0, 2, 1e-8),
    (-1, 0.0, 6, 1e-6),
    (-1, 0.0, 10, 1e-10),
    (-1, 0.5, 2, 1e-13),
    (-1, 0.5, 6, 1e-6),
    (-1, 0.5, 10, 1e-10),
    (2, 0.5, 2, 1e-13),
    (2, 0.5, 6, 1e-7),
    (2, 0.5, 10, 1e-11),
    (-2, 0.5, 2, 1e-13),
    (-2, 0.5, 6, 1e-6),
    (-2, 0.5, 10, 1e-9),
]


def uniform(shift):
    h = L / (N - 1 + shift)
    return oc.grids.Uniform(h=h, n=N, start=shift * h)


def transform(mode):
    """The kernel, data form and result form for openAbel's mode, and the factor that turns the result into its."""
    if mode == -1:  # the forward transform
        return oc.kernels.abel(), None, None, 1.0
    if mode == 2:  # the backward transform of the derivative supplied: -1/pi times kernel 13
        return oc.kernels.abel_inverse_kernel(), None, None, -1 / np.pi
    kernel = oc.Kernel(  # the modified forward transform, as in spec Section 8
        oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
        support="r > y",
    )
    return kernel, oc.Form(oc.power(-2, at=0)), oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)]), 1.0


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of the plans below, computed in parallel: Conv computes what is missing one by one."""
    prefetch(
        [
            p
            for mode, shift, k, _ in CASES
            for kernel, data, result, _ in [transform(mode)]
            for p in Sites(kernel, uniform(shift), order=k, data=data, result=result).needed()
        ],
    )


@pytest.mark.parametrize(("mode", "shift", "k", "tolerance"), CASES)
def test_agrees_with_openabel(mode, shift, k, tolerance):
    """Per output, relative to openAbel's, but at y = L, where both are 0. The rules agree for k = 2 (but at y = 0),
    and above it the far ends differ by about the error of each."""
    grid = uniform(shift)
    kernel, data, result, factor = transform(mode)
    f = DATA[mode](grid.r)
    ours = factor * oc.Conv(kernel, grid, order=k, data=data, result=result).execute(f)
    theirs = openabel.Abel(N, mode, shift, grid.h, order=k).execute(f)
    assert np.max(np.abs(ours - theirs)[:-1] / np.abs(theirs[:-1])) < tolerance
```

- [ ] **Step 2: Run it to see it skip**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -rs tests/test_openabel.py`
Expected: `SKIPPED [1] tests/test_openabel.py:10: could not import 'openabel': No module named 'openabel'`, then `1 skipped`.

- [ ] **Step 3: Add openAbel as a default dependency group**

In `pyproject.toml`, replace:
```toml
[dependency-groups]
dev = [
```
with:
```toml
[dependency-groups]
# The openAbel cross-check, which skips without it (tests/test_openabel.py).
crosscheck = ["openabel==0.7.0"]
dev = [
```

In `pyproject.toml`, replace:
```toml
default-groups = ["dev", "docs"]
```
with:
```toml
default-groups = ["crosscheck", "dev", "docs"]
```

Run: `uv lock && uv sync`
Expected: `Resolved 58 packages` and `Added openabel v0.7.0`, then `Installed 2 packages` with ` + openabel==0.7.0` and ` ~ openconv==0.1.0.dev0`. If Dependabot moved master after `2900973`, the count of packages can differ; `uv.lock` must gain only openAbel and the group.

- [ ] **Step 4: Run the test to see it pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_openabel.py`
Expected: `12 passed`, in about 23 s.

- [ ] **Step 5: Run the whole suite, the slow tests, and the ends of the CI matrix**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `636 passed, 31 deselected`, in about 117 s.

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `667 passed`, in about 6.5 min.

Run: `UV_PYTHON=3.12 nice --adjustment=19 taskset -c 8-15,24-31 uv run --isolated pytest -q`
Expected: `636 passed, 31 deselected`, after uv installs the packages for 3.12.

Run: `UV_PYTHON=3.14t nice --adjustment=19 taskset -c 8-15,24-31 uv run --isolated pytest -q`
Expected: `636 passed, 31 deselected`. `uv run --isolated` uses a temporary environment, so `.venv` stays on 3.14.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add pyproject.toml uv.lock tests/test_openabel.py
git commit -q -m "test: cross-check the Abel plans against openAbel"
git log --oneline -1
```
Expected: `38 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit. This ends M2b.
