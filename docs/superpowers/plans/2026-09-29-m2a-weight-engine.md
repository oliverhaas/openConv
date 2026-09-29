# M2a: Weight Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the weight engine of spec Section 9 as the subpackage `openconv.weights`. It takes a local problem in grid units and returns its regularized moments and weights, caches the moments, and regenerates every stored table (criterion 1).

**Architecture:** Milestone M2 is split in two plans. This one, M2a, builds the weight engine, which is large and self-contained. M2b comes next and builds on the engine's tested API: grids and maps, `Kernel`, `Term` and the factors, the planner and the trapezoidal rule, the dense backend, `execute`, the input checks and the built-ins 1, 5, 6, 8 and 12 to 15, with criteria 2 and 3 and the openAbel cross-check. The engine has six modules:

- `problem.py`: the local problem in exact arithmetic, and its cache key;
- `routes.py`: the routes to the moments in a private mpmath context of 40 digits (Hurwitz zeta and Stieltjes constants, the large-gap series, Abel-Plana);
- `kinds.py`: the routes combined for the four kinds of problem (universal, outside points, grid end, later site);
- `solve.py`: weights from moments;
- `cache.py`: moments in memory and in `.npy` files, filled in parallel;
- `tables.py`: the weights rounded to double, interpolated from rows in $1/n$ beyond 31 steps.

`openconv.__all__` stays empty until M2b. The engine is reached as `openconv.weights`.

**Tech Stack:** Python 3.12 to 3.14, mpmath (a private `MPContext`), NumPy, platformdirs, `concurrent.futures`, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 3 (criterion 1), 4.1, 9.1 to 9.3, 9.5, 9.6 and 14, and the two M2 cases of Section 18. The math and the checks the tests cite (A to J, M to O) are in `notes/end-corrections.md`, which is local and untracked.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of master `d82bef3` with Python 3.14.2 and the repository's pre-commit hooks installed. The Expected lines come from that run, and `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed after every task. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`). The timings in the Expected lines are throttled.

**Terms.** A site's nodes lie at $\xi_j = j + \theta$ steps from it. The weights $d_j$ on a stencil solve $\sum_j d_j (j + \theta)^m = -Z_m$ for $m < k$. Here $Z_m = \operatorname{reg}[\sum_{\xi_j \ne 0} W(\xi_j)\, \xi_j^m - \int W \xi^m\, d\xi]$ are the regularized moments of the site's weight function $W$ (spec Section 4.1). A `Factor` is one term $\lvert \xi - a \rvert^\alpha (\log \lvert \xi - a \rvert)^p \operatorname{sign}(\xi - a)^{odd}$ of $W$ at the point $a$. With $p$ log factors, the weights come as one set per power of $\log h$, and the physical weights are $\sum_p (\log h)^p\, \mathrm{set}_p$.

## Global Constraints

- Criterion 1 (Section 3): "The weight engine regenerates every stored table for $k = 1$ to $19$ (checks A, E and J), apart from two parts that the notebook built otherwise and the tests rebuild as they are (Section 9.6). The rounded weights equal the stored doubles, with three exceptions": `coeffs_smooth` and its copy "within $2 \times 10^{-17}$ (absolute)"; "the minimum-norm rows of openAbel's `coeffs_inv_sqrt_diff_sq_sing_small`, within $3 \times 10^{-16}$ of the row's largest entry"; "entries that are zero in exact arithmetic, which the tables store as $0$ or below $10^{-150}$ and the weights give below $10^{-40}$."
- Precision (Section 9.2): "All routes run in mpmath at 40 digits". "Moments that hold a factor $n$ steps away are the exception: their finite sums and shifts cancel about $m \log_{10} n$ digits of $Z_m$, so they run at $20 \log_{10}(n + 1) + 20$ more digits, enough for every $m < 20$ (checks J and M). The weights are rounded to double at the end."
- Rows (Section 9.3): "Tables in $n$ run up to $n = 31$. Beyond, 35 rows of moments at $x = 1/n = i/1024$, $i = 0, \dots, 34$, come from the large-$n$ series and are interpolated in $x$ with degree 5. They are scaled as in openAbel's large tables, so that the row $x = 0$ holds the moments of the universal weights."
- Cache (Section 9.5): "The engine caches moments $Z_m$ for $m < 20$. One set serves every $k \le 19$ and every stencil. At a data point the set holds the earlier sites' weights, so their stencils are part of the local problem and of the key (Section 9.1)." "Moments go into `.npy` files in `$OPENCONV_CACHE_DIR` if it is set, and otherwise in `platformdirs.user_cache_dir("openconv")`." "Each file is keyed by a hash of the local problem in canonical form, including its rule and a format version". "Files are written atomically (a temporary file, then a rename), so parallel processes can share the cache."
- Stencils (Section 9.1): "$S_+ = \{-\lfloor (k - 1)/2 \rfloor, \dots, \lfloor k/2 \rfloor\}$". "A node of an earlier site's stencil that lies on a later site where the later factor is infinite gives way to the next node past the other end of the stencil." The planner (M2b) moves such a node; the engine refuses it.
- Tests (Section 14): "tolerances are 5 times the measured error, rounded up to a power of ten." For the engine: "checks A to E and J as regression tests, with a sample in the default run and the full set in the slow job"; "checks H, O and P as cross-checks of the routes"; "samples recomputed at 80 digits". Check P, the closed forms at complex points, belongs to M4.
- Section 18: "The milestone named with each case checks it before it builds the case." The two M2 cases are run in Tasks 5 and 6, and their verdicts go into the spec in Task 7.
- Scope: complex points, principal values or log factors next to other points, and later sites with principal values or logs raise `NotImplementedError` naming M4. Mixed families (Section 9.4) are M5's.
- Package: `tests/test_package.py::test_public_api_is_empty_until_m2` stays as it is, since `openconv.__all__ == []` until M2b.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check` and `ty check src tests`. pytest runs with `-m 'not slow' --strict-markers`, and the slow workflow with `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it.
- Git: the branch `m2a-weight-engine` from an up-to-date master, with one commit per task and no attribution lines in commit messages. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **A script that calls `prefetch` without a main guard.** Under the spawn and forkserver start methods, the worker processes import the main module, which calls `prefetch` again. The user must get a quick `RuntimeError` that names `if __name__ == "__main__":`, not a hang or a bare `BrokenProcessPool`. Pinned in Task 3, Step 1 (`test_prefetch_from_a_script_without_a_main_guard_names_the_fix`).
2. **Two processes that fill the same key at once.** Both write the same file. The rename must leave one complete file that loads. Pinned in Task 3, Step 1 (`test_processes_that_fill_the_same_key_at_once_leave_one_good_file`).
3. **An unwritable cache location**, such as a read-only home or a path under a regular file. The moments stay in memory with a warning, and the computation goes on. Pinned in Task 3, Step 1 (`test_an_unwritable_cache_keeps_the_moments_in_memory`).
4. **Floats, NumPy scalars and fractions for the same problem.** `np.float64(0.25)`, `0.25` and `Fraction(1, 4)` must give the same problem and the same cache key, and `0.1` must stay its exact binary value, not become the decimal $1/10$. Pinned in Task 1, Step 3 (`test_floats_and_numpy_scalars_name_the_same_problem`, `test_a_decimal_float_is_its_binary_value`).
5. **An earlier site's stencil node on a later site's infinite factor.** The weight there would be infinite. The engine must raise a `ValueError` naming the node, and before it runs the slow routes. Pinned in Task 6, Step 1 (`test_an_earlier_node_on_an_infinite_factor_is_refused`).

---

### Task 1: Local problems

**Files:**
- Create: `src/openconv/weights/__init__.py`, `src/openconv/weights/problem.py`
- Test: `tests/weights/test_problem.py`
- Add to git: `docs/superpowers/plans/2026-09-29-m2a-weight-engine.md`

**Interfaces:**
- Consumes: nothing.
- Produces, in `openconv.weights.problem`:
  - `type Number = float | Fraction | np.integer | np.floating`, and `exact(x: object) -> Fraction`, which converts floats exactly, raises `TypeError` for `bool` and non-numbers and `NotImplementedError` for complex numbers.
  - `Factor(alpha: Number, at: Number = 0, logs: int = 0, *, odd: bool = False)`, frozen, with fields `alpha: Fraction`, `at: Fraction`, `logs: int`, `odd: bool`; the property `trivial`; the methods `moved(shift: Fraction) -> Factor`, `merged(other: Factor) -> Factor` and `canon() -> tuple[str, str, int, bool]`.
  - `Earlier(factor: Factor, sides: Sequence[int], stencil: Sequence[int], k: int = 0)`, frozen, with fields `factor`, `sides: tuple[int, ...]`, `stencil: tuple[int, ...]` and `k: int` (`k = 0` means the stencil size); the method `moved(shift) -> Earlier`.
  - `merge(factors: Sequence[Factor]) -> tuple[Factor, ...]`: factors at the same point multiplied, trivial ones dropped, sorted by position.
  - `Problem(factor: Factor | None = None, theta: Number = 0, sides: Sequence[int] = (1, -1), earlier: Sequence[Earlier] = (), outside: Sequence[Factor] = ())`, frozen, with fields `factor: Factor`, `theta: Fraction`, `sides: tuple[int, ...]`, `earlier: tuple[Earlier, ...]` and `outside: tuple[Factor, ...]`. Properties: `range`, the summed range as a pair; `kind`, one of `"universal"`, `"outside"`, `"boundary"` and `"later"`; `key`, the SHA-256 hex digest of the canonical form with `RULE = "trapezoid"` and `FORMAT = 1`.
  - `openconv.weights` re-exports `Earlier`, `Factor` and `Problem`.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'`, `Your branch is up to date with 'origin/master'.` and `Already up to date.` (or a fast-forward over Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-09-29-m2a-weight-engine.md` only; then the last commit `d82bef3 Bump the dev-dependencies group with 2 updates (#1)` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m2a-weight-engine`
Expected: `Switched to a new branch 'm2a-weight-engine'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-09-29-m2a-weight-engine.md
git commit -q -m "docs: add the M2a plan (weight engine)"
git log --oneline -1
```
Expected: the new commit `docs: add the M2a plan (weight engine)`.

- [ ] **Step 3: Write the failing tests**

`tests/weights/test_problem.py`:
```python
"""Local problems (spec Section 9.1): exact inputs, validation, kinds and cache keys."""

from fractions import Fraction

import numpy as np
import pytest

from openconv.weights import Earlier, Factor, Problem

HALF = Fraction(1, 2)
EARLIER = (Earlier(Factor(-HALF, -3), (1, -1), [0]),)


def test_floats_and_numpy_scalars_name_the_same_problem():
    assert Factor(np.float64(0.25), np.int64(-3)) == Factor(Fraction(1, 4), -3)
    assert Problem(Factor(-0.5), 0.5).key == Problem(Factor(-HALF), HALF).key


def test_a_decimal_float_is_its_binary_value():
    assert Factor(0.1).alpha == Fraction(0.1) != Fraction(1, 10)


@pytest.mark.parametrize(("alpha", "error"), [(True, TypeError), ("1/2", TypeError), (1j, NotImplementedError)])
def test_factor_takes_real_exponents_only(alpha, error):
    with pytest.raises(error):
        Factor(alpha)


def test_factor_takes_whole_log_powers_only():
    with pytest.raises(ValueError, match="logs"):
        Factor(0, logs=-1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"factor": Factor(-HALF, 1)}, "own factor must be at 0"),
        ({"theta": 1}, "theta must lie in"),
        ({"sides": (1, 1)}, "sides must be"),
        ({"factor": Factor(-1)}, "diverges"),
        ({"factor": Factor(-1, odd=True), "sides": (1,)}, "diverges"),
        ({"outside": (Factor(-HALF, 3),)}, "outside point lies in the summed range"),
        ({"earlier": (*EARLIER, Earlier(Factor(0, -3), (1, -1), [0]))}, "distinct"),
        ({"sides": (1,), "earlier": EARLIER}, "outside the summed range"),
        ({"earlier": (Earlier(Factor(-HALF, -3), (-1,), [0]),)}, "outside the support"),
    ],
)
def test_problem_rejects(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Problem(**kwargs)


@pytest.mark.parametrize(("stencil", "k"), [([0, 0, 1], 0), ([0, 1], 3), ([0, 1], -1)])
def test_earlier_site_needs_distinct_nodes_and_k_within_them(stencil, k):
    with pytest.raises(ValueError, match="distinct stencil nodes"):
        Earlier(Factor(-HALF, -3), (1, -1), stencil, k)


def test_outside_factors_at_the_site_merge_into_its_own():
    p = Problem(Factor(-HALF), 0, (1,), outside=(Factor(1), Factor(-HALF), Factor(-HALF, -4)))
    assert p.factor == Factor(0)
    assert p.outside == (Factor(-HALF, -4),)


@pytest.mark.parametrize(
    ("problem", "kind"),
    [
        (Problem(Factor(-HALF)), "universal"),
        (Problem(Factor(-HALF), 0, (1,), outside=(Factor(-HALF, -2),)), "outside"),
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER), "boundary"),
        (Problem(Factor(HALF), 0, (-1,), earlier=EARLIER), "later"),
        (Problem(Factor(0), 0, (1, -1), earlier=EARLIER), "later"),
        (Problem(Factor(0), 0, (-1,), earlier=EARLIER, outside=(Factor(-HALF, 2),)), "later"),
    ],
)
def test_kinds(problem, kind):
    assert problem.kind == kind


def test_a_grid_end_key_depends_on_the_product_of_the_earlier_factors_only():
    def end(*earlier):
        return Problem(Factor(0), 0, (-1,), earlier=earlier).key

    a, b = Earlier(Factor(-HALF, -3), (1, -1), [0, 1]), Earlier(Factor(HALF, -5), (1,), [-1, 0, 1])
    assert end(a, b) == end(b, a) == end(Earlier(a.factor, a.sides, [2]), b)
    assert end(a, b) != end(a)


def test_a_later_site_key_holds_the_earlier_stencils():
    def later(stencil):
        return Problem(Factor(HALF), 0, (1, -1), earlier=(Earlier(Factor(-HALF, -3), (1, -1), stencil),)).key

    assert later([0, 1]) != later([-1, 0])
    assert later([0, 1]) == later((0, 1))
```

- [ ] **Step 4: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_problem.py`
Expected: `1 error`: collecting `tests/weights/test_problem.py` fails with `ModuleNotFoundError: No module named 'openconv.weights'`.

- [ ] **Step 5: Write the problem module and the package**

`src/openconv/weights/problem.py`:
```python
"""Local problems of the weight engine (spec Section 9.1), in grid units and exact arithmetic."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Complex, Rational, Real

import numpy as np

RULE = "trapezoid"
FORMAT = 1
SIDES = ((1,), (-1,), (1, -1))
type Number = float | Fraction | np.integer | np.floating  # exact() takes each of them exactly


def exact(x: object) -> Fraction:
    """A real number as an exact fraction; floats convert exactly."""
    if isinstance(x, bool):
        raise TypeError("expected a real number, got bool")
    if isinstance(x, Rational):
        return Fraction(int(x.numerator), int(x.denominator))
    if isinstance(x, Real):
        return Fraction(float(x))
    if isinstance(x, Complex):
        raise NotImplementedError("complex points arrive in M4")
    raise TypeError(f"expected a real number, got {type(x).__name__}")


def sign(x: Fraction) -> int:
    return (x > 0) - (x < 0)


def canonical_sides(sides: Sequence[int]) -> tuple[int, ...]:
    """Sides as one of (1,), (-1,) and (1, -1)."""
    found = tuple(sorted(set(sides), reverse=True))
    if found not in SIDES or len(found) != len(sides):
        raise ValueError(f"sides must be (1,), (-1,) or (1, -1), got {tuple(sides)!r}")
    return found


@dataclass(frozen=True, init=False)
class Factor:
    """|xi - at|^alpha (log |xi - at|)^logs sign(xi - at)^odd, with xi in steps from the site."""

    alpha: Fraction
    at: Fraction
    logs: int
    odd: bool

    def __init__(self, alpha: Number, at: Number = 0, logs: int = 0, *, odd: bool = False) -> None:
        if not isinstance(logs, int) or isinstance(logs, bool) or logs < 0:
            raise ValueError(f"logs must be an integer >= 0, got {logs!r}")
        object.__setattr__(self, "alpha", exact(alpha))
        object.__setattr__(self, "at", exact(at))
        object.__setattr__(self, "logs", logs)
        object.__setattr__(self, "odd", bool(odd))

    @property
    def trivial(self) -> bool:
        return self.alpha == 0 and self.logs == 0 and not self.odd

    def moved(self, shift: Fraction) -> "Factor":
        """The same factor with xi measured from shift."""
        return Factor(self.alpha, self.at - shift, self.logs, odd=self.odd)

    def merged(self, other: "Factor") -> "Factor":
        """The product with a factor at the same point."""
        return Factor(self.alpha + other.alpha, self.at, self.logs + other.logs, odd=self.odd != other.odd)

    def canon(self) -> tuple[str, str, int, bool]:
        return (str(self.alpha), str(self.at), self.logs, self.odd)


def check_convergent(factor: Factor, sides: tuple[int, ...]) -> None:
    """The integral near the factor's point must exist, as a principal value for odd factors on both sides."""
    if factor.alpha > -1 or (factor.alpha == -1 and factor.odd and len(sides) == 2):  # noqa: PLR2004
        return
    raise ValueError(f"the local problem diverges: exponent {factor.alpha} at {factor.at} on sides {sides}")


@dataclass(frozen=True, init=False)
class Earlier:
    """An earlier site within reach: its factor (at its position), sides, stencil and order (0: the stencil size)."""

    factor: Factor
    sides: tuple[int, ...]
    stencil: tuple[int, ...]
    k: int

    def __init__(self, factor: Factor, sides: Sequence[int], stencil: Sequence[int], k: int = 0) -> None:
        stencil = tuple(int(j) for j in stencil)
        k = k or len(stencil)
        if not 1 <= k <= len(stencil) or len(set(stencil)) != len(stencil):
            raise ValueError(f"an earlier site needs 1 <= k <= {len(stencil)} distinct stencil nodes, got k = {k}")
        object.__setattr__(self, "factor", factor)
        object.__setattr__(self, "sides", canonical_sides(sides))
        object.__setattr__(self, "stencil", stencil)
        object.__setattr__(self, "k", k)
        check_convergent(factor, self.sides)

    def moved(self, shift: Fraction) -> "Earlier":
        return Earlier(self.factor.moved(shift), self.sides, self.stencil, self.k)


def merge(factors: Sequence[Factor]) -> tuple[Factor, ...]:
    """Factors at the same point multiplied, trivial ones dropped, sorted by position."""
    at: dict[Fraction, Factor] = {}
    for f in factors:
        at[f.at] = at[f.at].merged(f) if f.at in at else f
    return tuple(at[p] for p in sorted(at) if not at[p].trivial)


@dataclass(frozen=True, init=False)
class Problem:
    """One site's problem (spec Section 9.1): its factor, node offset theta, sides, earlier sites and outside points.

    Positions are in steps from the site, and the earlier sites are listed in the order they are corrected.
    """

    factor: Factor
    theta: Fraction
    sides: tuple[int, ...]
    earlier: tuple[Earlier, ...]
    outside: tuple[Factor, ...]

    def __init__(
        self,
        factor: Factor | None = None,
        theta: Number = 0,
        sides: Sequence[int] = (1, -1),
        earlier: Sequence[Earlier] = (),
        outside: Sequence[Factor] = (),
    ) -> None:
        own = Factor(0) if factor is None else factor
        if own.at != 0:
            raise ValueError("the site's own factor must be at 0")
        theta = exact(theta)
        if not 0 <= theta < 1:
            raise ValueError(f"theta must lie in [0, 1), got {theta}")
        merged = merge(outside)
        for f in (f for f in merged if f.at == 0):
            own = own.merged(f)
        object.__setattr__(self, "factor", own)
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "sides", canonical_sides(sides))
        object.__setattr__(self, "earlier", tuple(earlier))
        object.__setattr__(self, "outside", tuple(f for f in merged if f.at != 0))
        check_convergent(own, self.sides)
        self.check_positions()

    def check_positions(self) -> None:
        points = [e.factor.at for e in self.earlier]
        if 0 in points or len(set(points)) != len(points):
            raise ValueError("earlier sites must be distinct from each other and from the site")
        for e in self.earlier:
            if -sign(e.factor.at) not in e.sides:
                raise ValueError(f"the site lies outside the support of the earlier site at {e.factor.at}")
        lo, hi = self.range
        if any(not lo <= p <= hi for p in points):
            raise ValueError("an earlier site lies outside the summed range")
        if any(lo <= f.at <= hi for f in self.outside):
            raise ValueError("an outside point lies in the summed range: it is a site of its own")

    @property
    def range(self) -> tuple[float | Fraction, float | Fraction]:
        """The summed range: the site's sides, cut at the one-sided earlier sites."""
        lo: float | Fraction = -float("inf") if -1 in self.sides else Fraction(0)
        hi: float | Fraction = float("inf") if 1 in self.sides else Fraction(0)
        for e in self.earlier:
            if len(e.sides) == 1:
                lo, hi = (max(lo, e.factor.at), hi) if e.factor.at < 0 else (lo, min(hi, e.factor.at))
        return lo, hi

    @property
    def kind(self) -> str:
        """universal, outside (outside points only), boundary (a grid end after earlier sites) or later."""
        if not self.earlier:
            return "outside" if self.outside else "universal"
        if self.factor.trivial and len(self.sides) == 1 and not self.outside:
            return "boundary"
        return "later"

    def canon(self) -> tuple[object, ...]:
        """The parts the moments depend on. A grid end depends only on the product of the earlier factors."""
        if self.kind == "boundary":
            product = merge([e.factor for e in self.earlier])
            return ("boundary", str(self.theta), self.sides, tuple(f.canon() for f in product))
        earlier = tuple((e.factor.canon(), e.sides, e.stencil, e.k) for e in self.earlier)
        outside = tuple(f.canon() for f in self.outside)
        return (self.kind, self.factor.canon(), str(self.theta), self.sides, earlier, outside)

    @property
    def key(self) -> str:
        return hashlib.sha256(repr((RULE, FORMAT, *self.canon())).encode()).hexdigest()
```

`src/openconv/weights/__init__.py`:
```python
"""The weight engine (spec Section 9): local problems in grid units in, weights out."""

from openconv.weights.problem import Earlier, Factor, Problem

__all__ = ["Earlier", "Factor", "Problem"]
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_problem.py`
Expected: `27 passed`.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights tests/weights
git commit -q -m "feat(weights): local problems with exact positions and cache keys"
git log --oneline -1
```
Expected: `8 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 2: Moments of universal, outside and grid-end problems

**Files:**
- Create: `src/openconv/weights/routes.py`, `src/openconv/weights/kinds.py`
- Modify: `src/openconv/weights/__init__.py`
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: `Factor`, `Problem`, `merge` (Task 1).
- Produces, in `openconv.weights.routes`:
  - `CTX`, the private mpmath context at `DPS = 40` digits; `type Mp = Any`, a number of `CTX`; `COUNT = 20` moments; `SERIES_GAP = 30`, the smallest distance in steps at which the large-gap series serves.
  - `num(x: Fraction | int) -> Mp`; `extra_digits(gap) -> int`, the guard digits $20 \log_{10}(\mathrm{gap} + 1) + 20$; `first_node(theta: Fraction, side: int) -> Fraction`.
  - `hurwitz(s, a, logs) -> Mp`; `value(factors, x) -> Mp`, which raises `ValueError("a node at ... lies on a point with exponent ..., where the weight is infinite")`; `shifted(t, origin)`; `cut_sum(terms)`; `series(own, far, a, sgn)`; `abel_plana(f, a: Fraction, alpha: Fraction) -> Mp`.
  - `side(origin: Fraction, s: int, a: Fraction, own: Factor, others: Sequence[Factor]) -> list[Mp]`: the moments of one side, by Hurwitz and Stieltjes, the series, or Abel-Plana.
- Produces, in `openconv.weights.kinds`: `compute(problem: Problem) -> list[Mp]`, the moments $Z_m$ for $m < 20$, uncached; `boundary(problem)`. Until Task 6, later sites raise `NotImplementedError`.
- `openconv.weights` re-exports `COUNT` and `compute`. The tests reach the module as `openconv.weights.routes` and monkeypatch `routes.SERIES_GAP`.

- [ ] **Step 1: Write the failing tests**

`tests/weights/test_routes.py`:
```python
"""The routes against each other (spec Sections 9.2 and 14): Hurwitz, Abel-Plana, the series, and 80 digits."""

import math
from fractions import Fraction

import pytest

from openconv.weights import Earlier, Factor, Problem, compute, routes
from openconv.weights.routes import COUNT, CTX, abel_plana, first_node, hurwitz, num

HALF, THIRD = Fraction(1, 2), Fraction(1, 3)


def s_plus(k):
    return list(range(-((k - 1) // 2), k // 2 + 1))


def worst(got, reference):
    """The largest relative difference; moments that vanish exactly count against 1e-30."""
    return max(abs(a - b) / max(abs(b), CTX.mpf(10) ** -30) for a, b in zip(got, reference, strict=True))


FAMILIES = {
    "lin": lambda g, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(1, -g), Factor(-HALF, -2 * g))),
    "plain": lambda g, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(-HALF, -g),)),
    "y2": lambda g, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(-2, -g), Factor(-HALF, -2 * g))),
    "end": lambda g, t: Problem(Factor(0), t, (-1,), earlier=(Earlier(Factor(-HALF, -g), (1,), s_plus(6)),)),
}


def both(*cases):
    """The first cases run by default, all of them in the slow job."""
    return [pytest.param(*c, marks=() if i < 2 else pytest.mark.slow) for i, c in enumerate(cases)]


@pytest.mark.parametrize(("alpha", "theta"), both((-HALF, HALF), (-THIRD, THIRD), (-HALF, 0), (HALF, 0), (HALF, HALF)))
def test_abel_plana_matches_hurwitz(alpha, theta):
    a, al = first_node(theta, 1), num(alpha)
    plana = [abel_plana(lambda x, m=m: x ** (al + m), a, alpha) for m in range(COUNT)]
    assert worst(plana, [hurwitz(-al - m, num(a), 0) for m in range(COUNT)]) < 1e-38


@pytest.mark.parametrize(
    ("family", "theta"),
    both(("lin", HALF), ("end", 0), ("lin", 0), ("plain", 0), ("plain", HALF), ("y2", 0), ("y2", HALF), ("end", HALF)),
)
def test_series_matches_abel_plana_where_it_takes_over(family, theta, monkeypatch):
    """At 30 steps, the smallest gap of the large-gap series (check O)."""
    problem = FAMILIES[family](routes.SERIES_GAP, theta)
    series = compute(problem)
    monkeypatch.setattr(routes, "SERIES_GAP", math.inf)
    assert worst(series, compute(problem)) < 1e-36


SAMPLES = {
    "universal with a log": Problem(Factor(-THIRD, logs=1), THIRD, (1, -1)),
    "principal value with a log": Problem(Factor(-1, logs=1, odd=True), THIRD, (1, -1)),
    "series": FAMILIES["lin"](40, HALF),
    "grid end, series": FAMILIES["end"](40, HALF),
    "Abel-Plana": FAMILIES["lin"](5, HALF),
    "grid end, Abel-Plana": FAMILIES["end"](5, 0),
}


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.slow) if "Abel" in n else n for n in SAMPLES],
)
def test_moments_hold_at_80_digits(name):
    z = compute(SAMPLES[name])
    with CTX.workdps(80):
        assert worst(z, compute(SAMPLES[name])) < 1e-37
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_routes.py`
Expected: `1 error`: collecting `tests/weights/test_routes.py` fails with `ImportError: cannot import name 'compute' from 'openconv.weights'`.

- [ ] **Step 3: Write the routes, the kinds and the package**

`src/openconv/weights/routes.py`:
```python
"""Routes to the regularized moments (spec Sections 4.1 and 9.2) in a private mpmath context of 40 digits."""

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from mpmath.ctx_mp import MPContext

from openconv.weights.problem import Factor

type Mp = Any  # a number of CTX: mpmath has no type information

DPS = 40
CTX: Any = MPContext()
CTX.dps = DPS
COUNT = 20  # moments m < 20 serve every k <= 19
SERIES_GAP = 30  # the large-gap series serves when every other point is at least this many steps away
SERIES_TERMS = 200
MIN_TERMS = 4


def num(x: Fraction | int) -> Mp:
    """An exact number in the context's precision."""
    x = Fraction(x)
    return CTX.mpf(x.numerator) / x.denominator


def extra_digits(gap: Fraction | int) -> int:
    """Guard digits for moments that hold a point gap steps away: their sums and shifts cancel about m log10(gap)."""
    return int(20 * math.log10(float(gap) + 1)) + 20


def first_node(theta: Fraction, side: int) -> Fraction:
    """Distance in steps from the site to its first node on a side (1 right, -1 left), the site's own node left out."""
    if side > 0:
        return theta if theta > 0 else Fraction(1)
    return 1 - theta


def hurwitz(s: Mp, a: Mp, logs: int) -> Mp:
    """reg sum_{i >= 0} (a + i)^(-s) log(a + i)^logs: (-1)^logs zeta^(logs)(s, a), at the pole the Stieltjes gamma."""
    if s == 1:
        return CTX.stieltjes(logs, a)
    return (-1) ** logs * CTX.zeta(s, a, logs)


def value(factors: Sequence[Factor], x: Mp) -> Mp:
    """The product of the factors at x, without their logs."""
    v = CTX.one
    for f in factors:
        d = x - num(f.at)
        if d == 0 and (f.alpha < 0 or (f.alpha == 0 and f.odd)):
            raise ValueError(f"a node at {x} lies on a point with exponent {f.alpha}, where the weight is infinite")
        v *= abs(d) ** num(f.alpha) * (CTX.sign(d) if f.odd else 1)
    return v


def shifted(t: Sequence[Mp], origin: Fraction) -> list[Mp]:
    """Moments about origin moved to 0: sum_l binom(m, l) origin^(m - l) t_l."""
    if origin == 0:
        return list(t)
    o = num(origin)
    return [CTX.fsum(math.comb(m, i) * o ** (m - i) * t[i] for i in range(m + 1)) for m in range(len(t))]


def cut_sum(terms: Callable[[int], Mp]) -> Mp:
    """Sum of an asymptotic series, stopped when the envelope of term pairs grows or falls below eps of the sum."""
    total, last, envelope = CTX.zero, CTX.zero, CTX.inf
    for r in range(SERIES_TERMS):
        t = terms(r)
        e = max(abs(t), abs(last))
        if r >= MIN_TERMS and (e > envelope or e <= CTX.eps * abs(total)):
            if e <= envelope:
                total += t
            break
        total, last, envelope = total + t, t, min(envelope, e) if r else CTX.inf
    return total


def series(own: Factor, far: Sequence[tuple[Fraction, Factor]], a: Fraction, sgn: int) -> list[Mp]:
    """T_l, l < COUNT, of sgn x^alpha prod (x + d)^alpha_d x^l from the Taylor series of the far factors at x = 0."""
    c = [CTX.one] + [CTX.zero] * (SERIES_TERMS - 1)
    scale = CTX.one
    for d, f in far:
        dd, al = num(d), num(f.alpha)
        b = [CTX.binomial(al, r) / dd**r for r in range(SERIES_TERMS)]
        c = [CTX.fsum(c[i] * b[r - i] for i in range(r + 1)) for r in range(SERIES_TERMS)]
        scale *= dd**al
    aa, al = num(a), num(own.alpha)
    zeta: dict[int, Mp] = {}

    def term(i: int, r: int) -> Mp:
        if i + r not in zeta:
            zeta[i + r] = CTX.zeta(-al - i - r, aa)
        return c[r] * zeta[i + r]

    return [sgn * scale * cut_sum(lambda r, i=i: term(i, r)) for i in range(COUNT)]


def abel_plana(f: Callable[[Mp], Mp], a: Fraction, alpha: Fraction) -> Mp:
    """reg[sum_{i >= 0} f(a + i) - int_0^inf f] for f analytic for Re x >= a and f ~ x^alpha at 0.

    The head integral substitutes x = v^q, q = 1/(1 + alpha), since tanh-sinh keeps few digits on x^alpha.
    """
    aa, q = num(a), 1 / (1 + num(alpha))
    head = CTX.quad(lambda v: f(v**q) * q * v ** (q - 1), [0, aa ** (1 / q)])
    tail = CTX.quad(lambda t: CTX.im(f(aa + 1j * t)) / CTX.expm1(2 * CTX.pi * t), [0, CTX.inf])
    return f(aa) / 2 - 2 * tail - head


def side(origin: Fraction, s: int, a: Fraction, own: Factor, others: Sequence[Factor]) -> list[Mp]:
    """Z_m, m < COUNT, of one side: reg[sum - integral] of W(xi) xi^m over xi = origin + s x, x >= 0, nodes x = a + i.

    own is the factor at origin, and the others lie behind it: s (origin - at) > 0.
    """
    far = [(s * (origin - f.at), f) for f in others]
    if any(d <= 0 for d, _ in far):
        raise ValueError("a point lies in the summed range: it is a site of its own")
    if any(f.logs for _, f in far) or (far and own.logs):
        raise NotImplementedError("log factors next to other points arrive in M4")
    sgn = s ** (own.odd + sum(f.odd for _, f in far))
    if not far:
        t = [sgn * s**i * hurwitz(-num(own.alpha) - i, num(a), own.logs) for i in range(COUNT)]
        return shifted(t, origin)
    if min(d for d, _ in far) >= SERIES_GAP:
        t = series(own, far, a, sgn)
        return shifted([s**i * x for i, x in enumerate(t)], origin)
    if own.alpha <= -1:
        raise NotImplementedError("principal values next to other points arrive in M4")
    o, al = num(origin), num(own.alpha)
    powers = [(num(d), num(f.alpha)) for d, f in far]

    def w(x: Mp) -> Mp:
        v = sgn * x**al
        for d, e in powers:
            v *= (x + d) ** e
        return v

    return [abel_plana(lambda x, m=m: w(x) * (o + s * x) ** m, a, own.alpha) for m in range(COUNT)]
```

`src/openconv/weights/kinds.py`:
```python
"""The regularized moments of a local problem by its kind (spec Sections 4.1, 9.1 and 9.2)."""

from fractions import Fraction

from openconv.weights.problem import Factor, Problem, merge
from openconv.weights.routes import COUNT, CTX, Mp, first_node, side, value


def compute(problem: Problem) -> list[Mp]:
    """Z_m, m < COUNT, uncached, at the context's precision."""
    if problem.kind == "boundary":
        return boundary(problem)
    if problem.kind == "later":
        raise NotImplementedError("later sites")
    parts = [side(Fraction(0), s, first_node(problem.theta, s), problem.factor, problem.outside) for s in problem.sides]
    return [CTX.fsum(p[m] for p in parts) for m in range(COUNT)]


def boundary(problem: Problem) -> list[Mp]:
    """A grid end after earlier sites: minus the moments of the complement, less the end's node (spec 9.1)."""
    product = merge(tuple(e.factor for e in problem.earlier))
    s = -problem.sides[0]
    z = [-t for t in side(Fraction(0), s, first_node(problem.theta, s), Factor(0), product)]
    if problem.theta == 0:
        z[0] -= value(product, CTX.zero)
    return z
```

`src/openconv/weights/__init__.py`:
```python
"""The weight engine (spec Section 9): local problems in grid units in, weights out."""

from openconv.weights.kinds import compute
from openconv.weights.problem import Earlier, Factor, Problem
from openconv.weights.routes import COUNT

__all__ = ["COUNT", "Earlier", "Factor", "Problem", "compute"]
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_routes.py`
Expected: `8 passed, 11 deselected`, in about 6 s.

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m slow tests/weights/test_routes.py`
Expected: `11 passed, 8 deselected`, in about 17 s.

- [ ] **Step 5: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights tests/weights
git commit -q -m "feat(weights): moments by Hurwitz zeta, the large-gap series and Abel-Plana"
git log --oneline -1
```
Expected: `11 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 3: Moment cache

**Files:**
- Create: `src/openconv/weights/cache.py`, `tests/conftest.py`
- Modify: `src/openconv/weights/__init__.py`
- Test: `tests/weights/test_cache.py`

**Interfaces:**
- Consumes: `compute` (Task 2); `Problem.key` (Task 1); `CTX`, `COUNT`, `Mp` (Task 2).
- Produces, in `openconv.weights.cache`:
  - `cache_dir() -> Path`: `$OPENCONV_CACHE_DIR`, or else `platformdirs.user_cache_dir("openconv")`, read at each call.
  - `moments(problem: Problem) -> list[Mp]`: from memory, then from `<cache_dir>/<key>.npy`, else computed and stored.
  - `prefetch(problems: Iterable[Problem], workers: int | None = None) -> None`: computes the missing moments in worker processes and stores them in the calling process. A broken pool becomes `RuntimeError(GUARD)`.
  - `store(key, strings)`, `work(problem) -> list[str]`, `remember(key, strings)`; `DIGITS = 50`; `_MEMO`, the memory, which tests replace.
- `tests/conftest.py`: a session fixture, used automatically, that points `OPENCONV_CACHE_DIR` at a fresh temporary directory, so no test writes to the user's cache.
- `openconv.weights` re-exports `moments` and `prefetch`, and `openconv.weights.cache` is reachable as a submodule.

- [ ] **Step 1: Write the failing tests**

`tests/conftest.py`:
```python
import pytest


@pytest.fixture(autouse=True, scope="session")
def _cache_dir(tmp_path_factory):
    """Every test session starts with an empty moment cache of its own."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OPENCONV_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
        yield
```

`tests/weights/test_cache.py`:
```python
"""The moment cache (spec Section 9.5): files named by the problem's key, memory, atomic writes, parallel prefetch."""

import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import platformdirs
import pytest

from openconv.weights import Factor, Problem, cache, compute, moments, prefetch

PROBLEM = Problem(Factor(Fraction(-1, 2)), Fraction(1, 2))


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """An empty cache directory and an empty memory."""
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    return tmp_path


def filled(folder, problem):
    """Moments filled in a worker process, whose environment is the one it started with."""
    os.environ["OPENCONV_CACHE_DIR"] = folder
    return [str(z) for z in moments(problem)]


def test_moments_go_to_a_file_named_by_the_key(fresh):
    assert moments(PROBLEM) == compute(PROBLEM)
    assert [p.name for p in fresh.iterdir()] == [f"{PROBLEM.key}.npy"]


@pytest.mark.usefixtures("fresh")
def test_moments_reload_from_the_file_bit_for_bit(monkeypatch):
    first = moments(PROBLEM)
    monkeypatch.setattr(cache, "_MEMO", {})
    assert moments(PROBLEM) == first


def test_memory_answers_before_the_files(fresh):
    first = moments(PROBLEM)
    (fresh / f"{PROBLEM.key}.npy").unlink()
    assert moments(PROBLEM) is first


def test_prefetch_fills_the_cache(fresh):
    problems = [Problem(Factor(Fraction(-1, 2)), Fraction(i, 4)) for i in range(4)]
    prefetch(problems, workers=2)
    assert {p.name for p in fresh.iterdir()} == {f"{p.key}.npy" for p in problems}
    assert all(moments(p) == compute(p) for p in problems)


def test_processes_that_fill_the_same_key_at_once_leave_one_good_file(fresh):
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(filled, [str(fresh)] * 8, [PROBLEM] * 8))
    assert all(r == results[0] for r in results)
    assert [p.name for p in fresh.iterdir()] == [f"{PROBLEM.key}.npy"]


def test_an_unwritable_cache_keeps_the_moments_in_memory(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path / "file" / "cache"))
    monkeypatch.setattr(cache, "_MEMO", {})
    with pytest.warns(UserWarning, match="in memory only"):
        assert moments(PROBLEM) == compute(PROBLEM)


def test_the_cache_defaults_to_the_user_cache_directory(monkeypatch):
    monkeypatch.delenv("OPENCONV_CACHE_DIR")
    assert cache.cache_dir() == Path(platformdirs.user_cache_dir("openconv"))


def test_prefetch_from_a_script_without_a_main_guard_names_the_fix(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        "import multiprocessing\n"
        "from openconv.weights import Factor, Problem, prefetch\n"
        'multiprocessing.set_start_method("spawn", force=True)\n'
        "prefetch([Problem(Factor(-0.5), 0.25)], workers=1)\n",
    )
    env = {**os.environ, "OPENCONV_CACHE_DIR": str(tmp_path / "cache")}
    run = subprocess.run(  # noqa: S603
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )
    assert run.returncode != 0
    assert 'if __name__ == "__main__":' in run.stderr.splitlines()[-1]
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_cache.py`
Expected: `1 error`: collecting `tests/weights/test_cache.py` fails with `ImportError: cannot import name 'cache' from 'openconv.weights'`.

- [ ] **Step 3: Write the cache and the package**

`src/openconv/weights/cache.py`:
```python
"""Moments cached in memory and in .npy files (spec Section 9.5)."""

import os
import tempfile
import warnings
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import platformdirs

from openconv.weights.kinds import compute
from openconv.weights.problem import Problem
from openconv.weights.routes import CTX, DPS, Mp

DIGITS = 50  # round-trips the 136 bits of 40 digits
_MEMO: dict[str, list[Mp]] = {}
GUARD = (
    "prefetch could not run its worker processes. They import the main module, so a script that calls prefetch"
    ' at top level needs if __name__ == "__main__":'
)


def cache_dir() -> Path:
    """$OPENCONV_CACHE_DIR if set, else the user cache directory."""
    return Path(os.environ.get("OPENCONV_CACHE_DIR") or platformdirs.user_cache_dir("openconv"))


def moments(problem: Problem) -> list[Mp]:
    """Z_m, m < 20, at 40 digits: from memory, from the cache files, or computed and stored."""
    key = problem.key
    if key not in _MEMO:
        path = cache_dir() / f"{key}.npy"
        if path.exists():
            remember(key, [str(s) for s in np.load(path)])
        else:
            store(key, work(problem))
    return _MEMO[key]


def work(problem: Problem) -> list[str]:
    """The moments as decimal strings, computed at 40 digits."""
    with CTX.workdps(DPS):
        return [CTX.nstr(z, DIGITS) for z in compute(problem)]


def remember(key: str, strings: list[str]) -> None:
    with CTX.workdps(DPS):
        _MEMO[key] = [CTX.mpf(s) for s in strings]


def store(key: str, strings: list[str]) -> None:
    """Keeps the moments in memory and writes them atomically, a temporary file and then a rename (spec 9.5)."""
    remember(key, strings)
    folder = cache_dir()
    temporary = None
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as f:
            temporary = Path(f.name)
            np.save(f, np.array(strings))
        temporary.replace(folder / f"{key}.npy")
    except OSError as err:
        if temporary:
            temporary.unlink(missing_ok=True)
        warnings.warn(f"openconv keeps its moments in memory only, since {folder} is not writable: {err}", stacklevel=2)


def prefetch(problems: Iterable[Problem], workers: int | None = None) -> None:
    """Computes the moments that are neither in memory nor in the cache files, in parallel processes.

    The processes import the main module, so a script that calls this at top level needs if __name__ == "__main__".
    """
    missing = {p.key: p for p in problems if p.key not in _MEMO and not (cache_dir() / f"{p.key}.npy").exists()}
    if not missing:
        return
    try:
        with ProcessPoolExecutor(workers) as pool:
            found = list(pool.map(work, missing.values()))
    except (BrokenProcessPool, ConnectionError) as err:
        raise RuntimeError(GUARD) from err
    for key, strings in zip(missing, found, strict=True):
        store(key, strings)
```

`src/openconv/weights/__init__.py`:
```python
"""The weight engine (spec Section 9): local problems in grid units in, weights out."""

from openconv.weights.cache import moments, prefetch
from openconv.weights.kinds import compute
from openconv.weights.problem import Earlier, Factor, Problem
from openconv.weights.routes import COUNT

__all__ = ["COUNT", "Earlier", "Factor", "Problem", "compute", "moments", "prefetch"]
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_cache.py`
Expected: `8 passed`.

- [ ] **Step 5: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights tests/conftest.py tests/weights
git commit -q -m "feat(weights): moment cache in .npy files, filled in parallel"
git log --oneline -1
```
Expected: `14 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 4: Weights and the stored tables (criterion 1)

**Files:**
- Create: `src/openconv/weights/solve.py`
- Modify: `src/openconv/weights/__init__.py`
- Delete: `tests/test_markers.py`, the placeholder slow test kept "until M2 adds the table regression tests"
- Test: `tests/weights/test_solve.py`, `tests/weights/test_stored_tables.py`

**Interfaces:**
- Consumes: `moments`, `prefetch` (Task 3); `exact`, `Number`, `Problem`, `Earlier`, `Factor` (Task 1); `CTX`, `num`, `Mp` (Task 2).
- Produces: `openconv.weights.solve.solve(moments: Sequence[Mp], stencil: Sequence[int], theta: Number, k: int | None = None) -> list[Mp]`. It returns the weights at the context's precision, with minimum norm when `k` is below the stencil size. It raises `ValueError` for repeated nodes ("distinct") and for `k` outside `1..min(len(stencil), len(moments))` ("k must"). `openconv.weights` re-exports `solve`.

- [ ] **Step 1: Write the failing tests**

`tests/weights/test_solve.py`:
```python
"""Weights from moments (spec Section 4.1): exact on polynomials, minimum-norm on wide stencils."""

from fractions import Fraction

import numpy as np
import pytest

from openconv.weights import Factor, Problem, moments, solve
from openconv.weights.routes import CTX, num

THIRD = Fraction(1, 3)


@pytest.fixture(scope="module")
def z():
    """The moments of a one-sided site with theta = 1/3, from the session's cache (tests/conftest.py)."""
    return moments(Problem(Factor(-THIRD), THIRD, (1,)))


def conditions(d, stencil, k):
    return [CTX.fsum(x * num(j + THIRD) ** m for x, j in zip(d, stencil, strict=True)) for m in range(k)]


def test_weights_are_exact_on_polynomials_below_k(z):
    stencil = range(-2, 4)
    got = conditions(solve(z, stencil, THIRD), stencil, 6)
    assert max(abs(c + m) / abs(m) for c, m in zip(got, z[:6], strict=True)) < 1e-35


def test_a_wide_stencil_gives_the_minimum_norm_weights(z):
    stencil = range(-4, 4)
    d = solve(z, stencil, THIRD, 4)
    assert max(abs(c + m) / abs(m) for c, m in zip(conditions(d, stencil, 4), z[:4], strict=True)) < 1e-35
    a = np.array([[float(j + THIRD) ** m for j in stencil] for m in range(4)])
    least = np.linalg.lstsq(a, [-float(m) for m in z[:4]], rcond=None)[0]
    assert np.allclose([float(x) for x in d], least, rtol=1e-10, atol=0)


@pytest.mark.parametrize(
    ("stencil", "k", "message"),
    [([0, 0, 1], None, "distinct"), ([0, 1], 0, "k must"), ([0, 1], 3, "k must")],
)
def test_solve_rejects(z, stencil, k, message):
    with pytest.raises(ValueError, match=message):
        solve(z, stencil, THIRD, k)
```

`tests/weights/test_stored_tables.py` (the tables are in `tests/data/`, from M1):
```python
"""Criterion 1: the engine regenerates every stored table for k = 1 to 19 (spec Sections 3 and 9.6)."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from openconv.weights import Earlier, Factor, Problem, moments, prefetch, solve
from openconv.weights.routes import CTX

DATA = Path(__file__).parent.parent / "data"
ORDERS = range(1, 20)
SAMPLE_ORDERS = (2, 19)
HALF = Fraction(1, 2)
FAMILIES = {
    "lin": ("openabel/coeffs_inv_sqrt_diff_sq_lin_sing", lambda nu: (Factor(1, -nu), Factor(-HALF, -2 * nu))),
    "plain": ("openabel/coeffs_inv_sqrt_diff_sq_sing", lambda nu: (Factor(-HALF, -2 * nu),)),
    "y2": ("openabel/coeffs_inv_sqrt_diff_sq_y2_over_r2_sing", lambda nu: (Factor(-2, -nu), Factor(-HALF, -2 * nu))),
}


def s_plus(k):
    return list(range(-((k - 1) // 2), k // 2 + 1))


def s_minus(k):
    return list(range(-(k // 2), (k - 1) // 2 + 1))


def load(name, k):
    return np.load(DATA / f"{name}_{k:02d}.npy")


def weights(problem, stencil):
    return solve(moments(problem), stencil, problem.theta)


def assert_row(got, row):
    """The weights rounded to double equal the stored row; entries stored as 0 or below 1e-150 are below 1e-40."""
    assert len(got) == len(row)
    for d, x in zip(got, row, strict=True):
        if abs(x) < 1e-150:
            assert abs(d) < 1e-40
        else:
            assert float(d) == x


def abel(family, nu):
    """An Abel family at the gap nu = y/h: x^(-1/2) at the site and the outside points of the family."""
    return Problem(Factor(-HALF), 0, (1,), outside=FAMILIES[family][1](nu))


def abel_row(family, nu, k):
    """A row of an Abel table at the gap nu: the rule, except the notebook's constructions at small gaps."""
    if family == "y2" and nu == 0:
        return [CTX.one if j == 0 else CTX.zero for j in s_plus(k)]
    d = weights(abel(family, nu), s_plus(k))
    return [nu**2 * x for x in d] if family == "y2" else d


def min_norm_row(n, k):
    """The notebook's plain rows for n <= k // 2: minimum norm in the basis (n + xi)^i, i = 1, ..., k - 1."""
    if k == 1:
        return [CTX.zero]
    if n == 0:
        z = [CTX.zeta(1 - i) for i in range(1, k)]
    else:
        zq = moments(abel("plain", n))
        z = [CTX.fsum(CTX.binomial(i, q) * CTX.mpf(n) ** (i - q) * zq[q] for q in range(i + 1)) for i in range(1, k)]
    a = CTX.matrix([[CTX.mpf(n + j) ** i for j in s_plus(k)] for i in range(1, k)])
    return list(a.T * CTX.lu_solve(a * a.T, CTX.matrix([-x for x in z])))


def small_problems(family, gaps):
    return [abel(family, nu) for nu in gaps if not (nu == 0 and family != "lin")]


def check_small(family, rows, k, *, half_shift=False):
    suffix = "_small_half_shift" if half_shift else "_small"
    table = load(FAMILIES[family][0] + suffix, k)
    for n in rows:
        nu = n + HALF if half_shift else Fraction(n)
        if family == "plain" and not half_shift and n <= k // 2:
            got, row = min_norm_row(n, k), table[n]
            assert np.max(np.abs(np.array([float(x) for x in got]) - row)) <= 3e-16 * np.max(np.abs(row))
        else:
            assert_row(abel_row(family, nu, k), table[n])


def large_scale(family, n):
    root = CTX.sqrt(2 * CTX.mpf(n))
    return {"lin": 2 / root, "plain": root, "y2": CTX.mpf(n) ** 2 * root}[family]


def check_large(family, rows, k):
    table = load(FAMILIES[family][0] + "_large", k)
    for i in rows:
        if i == 0:
            assert_row(weights(Problem(Factor(-HALF), 0, (1,)), s_plus(k)), table[0])
            continue
        n = Fraction(32768, i)
        d = weights(abel(family, n), s_plus(k))
        scale = large_scale(family, n.numerator / CTX.mpf(n.denominator))
        assert_row([scale * x for x in d], table[i])


def nonsing(big_n, k):
    """A grid end N steps from the point of x^(-1/2), after the point's own correction; row 0 the regular end."""
    if big_n == 0:
        return Problem(Factor(0), 0, (-1,))
    return Problem(Factor(0), 0, (-1,), earlier=(Earlier(Factor(-HALF, -big_n), (1,), s_plus(k)),))


def nonsing_row(big_n, k):
    """sqrt(N) d - delta_j0 / 2 on S-, the stored form of the nonsing tables."""
    d = weights(nonsing(big_n, k), s_minus(k))
    root = CTX.sqrt(big_n.numerator / CTX.mpf(big_n.denominator)) if big_n else CTX.one
    return [root * x - (CTX.one / 2 if j == 0 else 0) for x, j in zip(d, s_minus(k), strict=True)]


def check_nonsing(rows, k, *, large=False):
    table = load("openabel/coeffs_inv_sqrt_nonsing_" + ("large" if large else "small"), k)
    for i in rows:
        big_n = (Fraction(32512, i) if i else Fraction(0)) if large else Fraction(i + 1)
        assert_row(nonsing_row(big_n, k), table[i])


def check_universal(k):
    d = weights(Problem(Factor(-HALF), 0, (1,)), s_minus(k))
    assert_row(d, load("openabel/coeffs_inv_sqrt_sing", k))
    d = weights(Problem(Factor(0), 0, (1,)), s_plus(k))[::-1]
    smooth = np.array([float(x - (CTX.one / 2 if j == 0 else 0)) for x, j in zip(d, s_minus(k), strict=True)])
    for name in ("coeffs_smooth_", "coeffs_smooth_halfShift"):
        stored = np.load(DATA / "openconv_2020" / f"{name}{k:02d}.npy")
        assert np.max(np.abs(smooth - stored)) <= 2e-17


SMALL_SAMPLE = (0, 1, 2, 9, 10, 29, 30, 128)
LARGE_SAMPLE = (0, 1, 7, 256)
NONSING_SAMPLE = (0, 1, 22, 29, 126)


@pytest.mark.parametrize("k", SAMPLE_ORDERS)
def test_universal_tables(k):
    check_universal(k)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", SAMPLE_ORDERS)
def test_small_tables_sample(family, k):
    prefetch(small_problems(family, [Fraction(n) for n in SMALL_SAMPLE]))
    prefetch(small_problems(family, [n + HALF for n in SMALL_SAMPLE]))
    check_small(family, SMALL_SAMPLE, k)
    check_small(family, SMALL_SAMPLE, k, half_shift=True)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("k", SAMPLE_ORDERS)
def test_large_tables_sample(family, k):
    check_large(family, LARGE_SAMPLE, k)


@pytest.mark.parametrize("k", SAMPLE_ORDERS)
def test_nonsing_tables_sample(k):
    prefetch([nonsing(Fraction(i + 1), k) for i in NONSING_SAMPLE])
    check_nonsing(NONSING_SAMPLE, k)
    check_nonsing(LARGE_SAMPLE, k, large=True)


@pytest.mark.slow
def test_universal_tables_all_orders():
    for k in ORDERS:
        check_universal(k)


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_small_tables_all(family):
    prefetch(small_problems(family, [Fraction(n) for n in range(129)] + [n + HALF for n in range(129)]))
    for k in ORDERS:
        check_small(family, range(129), k)
        check_small(family, range(129), k, half_shift=True)


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_large_tables_all(family):
    prefetch(abel(family, Fraction(32768, i)) for i in range(1, 257))
    for k in ORDERS:
        check_large(family, range(257), k)


@pytest.mark.slow
def test_nonsing_tables_all():
    prefetch([nonsing(Fraction(n), 1) for n in range(1, 128)] + [nonsing(Fraction(32512, i), 1) for i in range(1, 257)])
    for k in ORDERS:
        check_nonsing(range(127), k)
        check_nonsing(range(257), k, large=True)
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_solve.py tests/weights/test_stored_tables.py`
Expected: `2 errors`: collecting `tests/weights/test_solve.py` and `tests/weights/test_stored_tables.py` fails with `ImportError: cannot import name 'solve' from 'openconv.weights'`.

- [ ] **Step 3: Write the solve and the package**

`src/openconv/weights/solve.py`:
```python
"""Linear solves (spec Section 4.1): the weights d_j with sum_j d_j (j + theta)^m = -Z_m for m < k."""

from collections.abc import Sequence

from openconv.weights.problem import Number, exact
from openconv.weights.routes import CTX, Mp, num


def solve(moments: Sequence[Mp], stencil: Sequence[int], theta: Number, k: int | None = None) -> list[Mp]:
    """The weights on the stencil, in the context's precision; minimum-norm when k is below the stencil size."""
    k = len(stencil) if k is None else k
    if len(set(stencil)) != len(stencil):
        raise ValueError(f"the stencil nodes must be distinct, got {tuple(stencil)}")
    if not 1 <= k <= min(len(stencil), len(moments)):
        raise ValueError(f"k must lie in 1..{min(len(stencil), len(moments))} for this stencil, got {k}")
    theta = exact(theta)
    a = CTX.matrix([[num(j + theta) ** m for j in stencil] for m in range(k)])
    b = CTX.matrix([-z for z in moments[:k]])
    if k == len(stencil):
        return list(CTX.lu_solve(a, b))
    return list(a.T * CTX.lu_solve(a * a.T, b))
```

`src/openconv/weights/__init__.py`:
```python
"""The weight engine (spec Section 9): local problems in grid units in, weights out."""

from openconv.weights.cache import moments, prefetch
from openconv.weights.kinds import compute
from openconv.weights.problem import Earlier, Factor, Problem
from openconv.weights.routes import COUNT
from openconv.weights.solve import solve

__all__ = ["COUNT", "Earlier", "Factor", "Problem", "compute", "moments", "prefetch", "solve"]
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_solve.py tests/weights/test_stored_tables.py`
Expected: `21 passed, 8 deselected`, in about 11 s.

- [ ] **Step 5: Regenerate every table (criterion 1)**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m slow tests/weights/test_stored_tables.py`
Expected: `8 passed, 16 deselected`, in about 3 min. The engine regenerates every stored table: criterion 1.

- [ ] **Step 6: Remove the placeholder slow test**

Run: `git rm -q tests/test_markers.py && nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --co -m slow | tail -1`
Expected: `19/372 tests collected (353 deselected)`: the slow job has 19 tests of its own now.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights tests/weights
git commit -q -m "feat(weights): weights from moments; the engine regenerates the stored tables (criterion 1)"
git log --oneline -1
```
Expected: `16 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 5: Weights in double, and rows in 1/n

**Files:**
- Create: `src/openconv/weights/tables.py`
- Modify: `src/openconv/weights/__init__.py`
- Test: `tests/weights/test_orders.py`, `tests/weights/test_rows.py`

**Interfaces:**
- Consumes: `moments`, `prefetch` (Task 3); `solve` (Task 4); `CTX`, `num`, `value`, `Mp` (Task 2); `Earlier`, `Factor`, `Problem` (Task 1).
- Produces, in `openconv.weights.tables`:
  - `ROWS = 35`, `REFERENCE = 1024`, `DEGREE = 5`, `FIRST_ROW_GAP = 32`.
  - `far_points(problem) -> tuple[Factor, ...]`: the outside points, or the one earlier site of a grid end, which set the gap of a problem with rows; otherwise `()`.
  - `row(problem, x: Fraction) -> Problem`: the problem with its far points moved to the gap $1/x$, and the universal one at $x = 0$.
  - `row_weights(problem, stencil: tuple[int, ...], k: int) -> list[list[Mp]]`, kept in memory; `interpolated(problem, stencil: tuple[int, ...], k: int, gap: Fraction) -> list[Mp]`.
  - `weights(problem, stencil: Sequence[int], k: int | None = None) -> list[np.ndarray]`: one set of double weights per power of $\log h$, from the rows when the gap is 32 steps or more. The planner (M2b) calls this function.
- `openconv.weights` re-exports `weights`.

- [ ] **Step 1: Write the failing tests**

`tests/weights/test_orders.py`:
```python
"""Order and accuracy of the corrected rule with the engine's weights (checks B, C, D and F of the notes)."""

import math
from fractions import Fraction

import pytest

from openconv.weights import Factor, Problem, prefetch, weights
from openconv.weights.routes import CTX, num

HALF = Fraction(1, 2)
K = 6


def s_plus(k):
    return list(range(-((k - 1) // 2), k // 2 + 1))


def order(coarse, fine):
    return math.log2(coarse / fine)


def tolerance(measured):
    """5 times the measured error, rounded up to a power of ten (spec Section 14)."""
    return 10.0 ** math.ceil(math.log10(5 * measured))


def corrections(sets, h, u, stencil):
    """sum_j (sum_p (log h)^p set[p][j]) u(j): the weights in double, as the engine returns them."""
    return CTX.fsum(
        sum(CTX.log(h) ** p * CTX.mpf(s[i]) for p, s in enumerate(sets)) * u(j) for i, j in enumerate(stencil)
    )


def end_error(alpha, theta, logs, steps):
    """int_0^inf x^alpha (log x)^logs e^(-x) cos(x/2) dx with the site at the end x = 0 (check B)."""
    h, al, t = CTX.mpf(1) / steps, num(alpha), num(theta)

    def u(j):
        x = (j + t) * h
        return CTX.exp(-x) * CTX.cos(x / 2)

    total = CTX.fsum(num(j + theta) ** al * CTX.log((j + t) * h) ** logs * u(j) for j in range(theta == 0, 100 * steps))
    sets = weights(Problem(Factor(alpha, logs=logs), theta, (1,)), s_plus(K))
    rule = h ** (1 + al) * (total + corrections(sets, h, u, s_plus(K)))
    exact = CTX.re(CTX.diff(lambda a: CTX.gamma(a + 1) * CTX.mpc(1, -0.5) ** (-a - 1), al, logs))
    return abs(rule / exact - 1)


@pytest.mark.parametrize(
    ("alpha", "theta", "logs"),
    [(-HALF, 0, 0), (-HALF, HALF, 0), (Fraction(-1, 3), 0, 0), (HALF, Fraction(1, 3), 0), (0, 0, 1), (-HALF, 0, 1)],
)
def test_order_at_an_end_with_logs(alpha, theta, logs):
    """Criterion 2 at a site with p log factors: the order of the error over |log h|^p."""
    errors = [end_error(alpha, theta, logs, steps) / math.log(steps) ** logs for steps in (16, 32)]
    assert order(*errors) >= K + 1 + alpha - 0.3


def mapped_error(k, steps):
    """int_y^inf e^(-r) (r - y)^(-1/2) dr = sqrt(pi) e^(-y) on the grid r = (e^t - 1)/10, y at t = 2.4 (check C)."""
    h, s = CTX.mpf(1) / steps, CTX.mpf(12) / 5

    def phi(t):
        return CTX.expm1(t) / 10

    def u(j):  # e^(-r) r'(t) [(r - y)/(t - s)]^(-1/2) at t = s + j h
        t = s + j * h
        slope = CTX.exp(s) / 10 if j == 0 else (phi(t) - phi(s)) / (t - s)
        return CTX.exp(-phi(t)) * CTX.exp(t) / 10 / CTX.sqrt(slope)

    total = CTX.fsum(u(j) / CTX.sqrt(j) for j in range(1, 8 * steps))
    (d,) = weights(Problem(Factor(-HALF), 0, (1,)), s_plus(k))
    rule = CTX.sqrt(h) * (total + CTX.fsum(CTX.mpf(x) * u(j) for x, j in zip(d, s_plus(k), strict=True)))
    return abs(rule / (CTX.sqrt(CTX.pi) * CTX.exp(-phi(s))) - 1)


@pytest.mark.parametrize("k", [4, 8])
def test_a_mapped_grid_keeps_the_order(k):
    assert order(mapped_error(k, 20), mapped_error(k, 40)) >= k + HALF - 0.3


def abel_error(n, family):
    """int_y^inf e^(-r^2) K (r^2 - y^2)^(-1/2) dr, y = n/64, K = 1 with universal weights or K = r with the lin family."""
    h = CTX.mpf(1) / 64

    def u(j):
        r = (n + j) * h
        return CTX.exp(-(r**2)) * (1 if family == "lin" else 1 / CTX.sqrt(r + n * h))

    if family == "lin":
        w, problem = (lambda j: (n + j) / CTX.sqrt(j * (j + 2 * n))), lin(n)
        exact = CTX.sqrt(CTX.pi) / 2 * CTX.exp(-((n * h) ** 2))
    else:
        w, problem = (lambda j: 1 / CTX.sqrt(j * h)), Problem(Factor(-HALF), 0, (1,))
        exact = CTX.exp(-((n * h) ** 2) / 2) * CTX.besselk(0, (n * h) ** 2 / 2) / 2
    (d,) = weights(problem, s_plus(K))
    scale = 1 if family == "lin" else 1 / CTX.sqrt(h)
    rule = h * CTX.fsum(w(j) * u(j) for j in range(1, 640)) + h * scale * CTX.fsum(
        CTX.mpf(x) * u(j) for x, j in zip(d, s_plus(K), strict=True)
    )
    return abs(rule / exact - 1)


def lin(n):
    return Problem(Factor(-HALF), 0, (1,), outside=(Factor(1, -n), Factor(-HALF, -2 * n)))


UNIVERSAL = {2: 1.4e-5, 4: 1.9e-7, 8: 2.9e-9, 16: 4.5e-11, 32: 1.1e-12, 64: 7.0e-13}
TABLES = {0: 4.9e-14, 1: 8.6e-14, 2: 1.1e-13, 3: 1.3e-13, 4: 1.5e-13, 8: 1.9e-13, 16: 1.9e-13, 64: 9.1e-13}


@pytest.mark.parametrize("n", UNIVERSAL)
def test_universal_weights_fail_near_the_second_singularity(n):
    """Check D: with -y in u the error grows as y = n h shrinks; the numbers of the notes within a factor 2."""
    assert UNIVERSAL[n] / 2 < abel_error(n, "universal") < 2 * UNIVERSAL[n]


def test_tables_in_n_keep_the_accuracy_uniform():
    """Check F and criterion 3: the Abel kernel with the lin family's weights, k = 6 and h = 1/64, at every n."""
    prefetch([lin(n) for n in TABLES if n < 32])
    assert all(abel_error(n, "lin") < tolerance(TABLES[n]) for n in TABLES)
```

`tests/weights/test_rows.py`:
```python
"""Weights interpolated in 1/n from the rows against weights solved at n (spec Section 9.3)."""

from fractions import Fraction

import pytest

from openconv.weights import Earlier, Factor, Problem, moments, prefetch, solve
from openconv.weights.routes import CTX, value
from openconv.weights.tables import REFERENCE, ROWS, far_points, interpolated, row

HALF = Fraction(1, 2)


def s_plus(k):
    return list(range(-((k - 1) // 2), k // 2 + 1))


FAMILIES = {  # the problem at n steps and theta, the stencil of k nodes, and the tolerance
    "lin": (
        lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(1, -n), Factor(-HALF, -2 * n))),
        s_plus,
        1e-20,
    ),
    "plain": (lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(-HALF, -2 * n),)), s_plus, 1e-18),
    "y2": (
        lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(-2, -n), Factor(-HALF, -2 * n))),
        s_plus,
        1e-17,
    ),
    "end": (
        lambda n, t: Problem(Factor(0), t, (-1,), earlier=(Earlier(Factor(-HALF, -n), (1,), s_plus(6)),)),
        lambda k: list(range(1 - k, 1)),
        1e-17,
    ),
}
SAMPLE = ((1, 10, 19), (32, Fraction(65, 2), 1000, 5000))
FULL = (
    range(1, 20),
    (32, Fraction(65, 2), 33, 37, Fraction(181, 4), 50, 77, 100, 128, 129, 200, 333, 1000, 5000, 100000),
)


def interpolation_error(family, theta, ks, ns):
    """The largest difference over k and n, in units of the largest weight or the far factors at the site."""
    make, stencil, _ = FAMILIES[family]
    problems = [make(n, theta) for n in ns]
    prefetch([row(problems[0], Fraction(i, REFERENCE)) for i in range(ROWS)] + problems)
    worst = 0
    for p in problems:
        far = far_points(p)
        gap = min(abs(f.at) for f in far)
        for k in ks:
            direct = solve(moments(p), stencil(k), theta, k)
            unit = max(value(far, CTX.zero), *(abs(d) for d in direct))
            got = interpolated(p, tuple(stencil(k)), k, gap)
            worst = max(worst, max(abs(a - b) for a, b in zip(got, direct, strict=True)) / unit)
    return worst


@pytest.mark.parametrize(("family", "theta"), [("lin", HALF), ("end", 0)])
def test_rows_match_the_solved_weights(family, theta):
    assert interpolation_error(family, theta, *SAMPLE) < FAMILIES[family][2]


@pytest.mark.slow
@pytest.mark.parametrize("theta", [0, HALF])
@pytest.mark.parametrize("family", FAMILIES)
def test_rows_match_the_solved_weights_everywhere(family, theta):
    assert interpolation_error(family, theta, *FULL) < FAMILIES[family][2]
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_orders.py tests/weights/test_rows.py`
Expected: `2 errors`: collecting `tests/weights/test_orders.py` fails with `ImportError: cannot import name 'weights' from 'openconv.weights'`, and collecting `tests/weights/test_rows.py` with `ModuleNotFoundError: No module named 'openconv.weights.tables'`.

- [ ] **Step 3: Write the tables and the package**

`src/openconv/weights/tables.py`:
```python
"""Weights of a local problem (spec Section 9.3): solved from its moments, or from rows in 1/n beyond 31 steps."""

import math
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction

import numpy as np

from openconv.weights.cache import moments
from openconv.weights.problem import Earlier, Factor, Problem
from openconv.weights.routes import CTX, Mp, num, value
from openconv.weights.solve import solve

ROWS = 35  # rows at x = 1/n = i/1024, i = 0, ..., 34
REFERENCE = 1024
DEGREE = 5
FIRST_ROW_GAP = 32  # tables in n run up to n = 31
_ROWS: dict[tuple[str, tuple[int, ...], int], list[list[Mp]]] = {}


def far_points(problem: Problem) -> tuple[Factor, ...]:
    """The points that set the gap of a problem with rows: outside points, or the one earlier site of a grid end."""
    if problem.kind == "outside":
        return problem.outside
    if problem.kind == "boundary" and len(problem.earlier) == 1:
        return (problem.earlier[0].factor,)
    return ()


def row(problem: Problem, x: Fraction) -> Problem:
    """The problem with its far points moved to the gap 1/x; at x = 0 the universal one (spec 9.3)."""
    far = far_points(problem)
    shape = min(abs(f.at) for f in far)
    moved = tuple(replace(f, at=f.at / shape / x) for f in far) if x else ()
    if problem.kind == "outside":
        return Problem(problem.factor, problem.theta, problem.sides, outside=moved)
    e = problem.earlier[0]
    earlier = tuple(Earlier(f, e.sides, e.stencil, e.k) for f in moved)
    return Problem(Factor(0), problem.theta, problem.sides, earlier)


def row_weights(problem: Problem, stencil: tuple[int, ...], k: int) -> list[list[Mp]]:
    """The weights of the rows, scaled by the far factors at the site so that row 0 holds the universal ones."""
    key = (row(problem, Fraction(1, REFERENCE)).key, stencil, k)
    if key not in _ROWS:
        rows = [row(problem, Fraction(i, REFERENCE)) for i in range(ROWS)]
        scales = [value(far_points(p), CTX.zero) for p in rows]
        _ROWS[key] = [
            solve([z / s for z in moments(p)], stencil, problem.theta, k) for p, s in zip(rows, scales, strict=True)
        ]
    return _ROWS[key]


def interpolated(problem: Problem, stencil: tuple[int, ...], k: int, gap: Fraction) -> list[Mp]:
    """Lagrange interpolation of degree 5 in x = 1/gap on the six rows around x, times the far factors at the site."""
    x = 1 / gap
    start = min(max(math.floor(REFERENCE * x) - 2, 0), ROWS - 1 - DEGREE)
    nodes = [Fraction(start + i, REFERENCE) for i in range(DEGREE + 1)]
    basis = [num(math.prod((x - b) / (a - b) for b in nodes if b != a)) for a in nodes]
    rows = row_weights(problem, stencil, k)[start : start + DEGREE + 1]
    scale = value(far_points(problem), CTX.zero)
    return [scale * CTX.fsum(c * r[j] for c, r in zip(basis, rows, strict=True)) for j in range(len(stencil))]


def weights(problem: Problem, stencil: Sequence[int], k: int | None = None) -> list[np.ndarray]:
    """The weights rounded to double, one set per power of log h: sum_p (log h)^p set[p] (spec Section 9.1)."""
    stencil = tuple(int(j) for j in stencil)
    k = len(stencil) if k is None else k
    far = far_points(problem)
    gap = min((abs(f.at) for f in far), default=Fraction(0))
    if gap >= FIRST_ROW_GAP:
        return [np.array([float(d) for d in interpolated(problem, stencil, k, gap)])]
    q = problem.factor.logs
    sets = [
        solve(moments(replace(problem, factor=replace(problem.factor, logs=j))), stencil, problem.theta, k)
        for j in range(q + 1)
    ]
    return [np.array([float(math.comb(q, p) * d) for d in sets[q - p]]) for p in range(q + 1)]
```

`src/openconv/weights/__init__.py`:
```python
"""The weight engine (spec Section 9): local problems in grid units in, weights out."""

from openconv.weights.cache import moments, prefetch
from openconv.weights.kinds import compute
from openconv.weights.problem import Earlier, Factor, Problem
from openconv.weights.routes import COUNT
from openconv.weights.solve import solve
from openconv.weights.tables import weights

__all__ = ["COUNT", "Earlier", "Factor", "Problem", "compute", "moments", "prefetch", "solve", "weights"]
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_orders.py tests/weights/test_rows.py`
Expected: `17 passed, 8 deselected`, in about 7 s.

- [ ] **Step 5: Check the rows everywhere (Section 18, first M2 case, at $\theta = \tfrac12$)**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m slow tests/weights/test_rows.py`
Expected: `8 passed, 2 deselected`, in about 40 s: the rows hold for the four families at $\theta = 0$ and $\tfrac12$.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights tests/weights
git commit -q -m "feat(weights): weights in double, from rows in 1/n beyond 31 steps"
git log --oneline -1
```
Expected: `19 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 6: Later sites

**Files:**
- Modify: `src/openconv/weights/kinds.py` (replaced as a whole), `tests/weights/test_routes.py`
- Test: `tests/weights/test_later.py`

**Interfaces:**
- Consumes: `solve` (Task 4); `moments`, `prefetch` (Task 3); `side`, `first_node`, `value`, `num`, `extra_digits` (Task 2); `Problem.range`, `Earlier.moved`, `Factor.moved` (Task 1).
- Produces: `compute` for later sites, at `extra_digits` of the farthest earlier site more digits. The new functions in `openconv.weights.kinds` are `later(problem)`, `segment(factors, b0, b1, theta)`, `integral(factors, b0, b1)`, `half(factors, end, s, length)`, `correction(problem, idx)` and `powers(total, w, x)`. The earlier sites' corrections come first, so that a node on an infinite factor fails before the slow routes.

- [ ] **Step 1: Write the failing tests**

`tests/weights/test_later.py`:
```python
"""Later sites (spec Section 9.1): a data point after a kernel point, and a grid end after a kernel point."""

import math
from fractions import Fraction

import pytest

from openconv.weights import Earlier, Factor, Problem, compute, moments, prefetch, routes, solve
from openconv.weights.routes import CTX

HALF = Fraction(1, 2)
K = 6


def s_plus(k):
    return list(range(-((k - 1) // 2), k // 2 + 1))


def order(coarse, fine):
    return math.log2(coarse / fine)


def y_stencil(gap, beta):
    """S+ around y; for beta < 0 a node on the data point gives way to the next node out."""
    st = s_plus(K)
    return sorted({*st} - {gap} | {st[0] - 1}) if beta < 0 and gap in st else st


def data_point(beta, gap):
    """The data point |xi|^beta, gap steps right of the kernel point |xi|^(-1/2), both on nodes."""
    return Problem(Factor(beta), 0, (1, -1), earlier=(Earlier(Factor(-HALF, -gap), (1, -1), y_stencil(gap, beta)),))


def riesz_data_error(beta, gap, h):
    """int |y - r|^(-1/2) |r - c|^beta e^(-r^2) dr with c = 1/2 and y = c - gap h: relative error of the rule."""
    c = CTX.mpf(1) / 2
    y = c - gap * h
    power = CTX.mpf(beta) + HALF  # the rule sums in xi = (r - c) / h

    def u(x):
        return CTX.exp(-((c + x * h) ** 2))

    span = int(12 / h)
    t = CTX.fsum(
        abs(x) ** CTX.mpf(beta) * u(x) / CTX.sqrt(abs(x + gap)) for x in range(-span, span) if x not in (0, -gap)
    )
    sty = y_stencil(gap, beta)
    dy = solve(moments(Problem(Factor(-HALF))), sty, 0)
    dc = solve(moments(data_point(beta, gap)), s_plus(K), 0)
    corrections = CTX.fsum(d * abs(j - gap) ** CTX.mpf(beta) * u(j - gap) for d, j in zip(dy, sty, strict=True))
    corrections += CTX.fsum(d * u(j) for d, j in zip(dc, s_plus(K), strict=True))
    rule = h**power * (t + corrections)
    exact = CTX.quad(
        lambda r: abs(y - r) ** -HALF * abs(r - c) ** CTX.mpf(beta) * CTX.exp(-(r**2)),
        [-CTX.inf, y, c, CTX.inf],
    )
    return abs(rule / exact - 1)


@pytest.mark.parametrize("beta", [HALF, -HALF])
def test_data_point_reaches_the_order_of_the_kernel_point(beta):
    prefetch([data_point(beta, 6), data_point(beta, 12)])
    errors = [riesz_data_error(beta, gap, CTX.mpf(1) / steps) for gap, steps in ((6, 64), (12, 128))]
    assert order(*errors) >= K + HALF - 0.3


def abel_far_end(n, steps, *, outside_in_u):
    """The rule and the exact value of int_y^1 r (r^2 - y^2)^(-1/2) e^(-r) dr on the nodes r = i h, y = n h.

    The end's problem holds y's factor and either leaves the outside points in u (spec 9.1) or holds them too.
    """
    h, big_n = CTX.mpf(1) / steps, steps - n

    def w(x):  # the kernel in y's frame, xi = (r - y) / h > 0, over h
        return (x + n) / CTX.sqrt(x * (x + 2 * n))

    def f(x):
        return CTX.exp(-(n + x) * h)

    lin = Problem(Factor(-HALF), 0, (1,), outside=(Factor(1, -n), Factor(-HALF, -2 * n)))
    end_stencil = list(range(1 - K, 1))
    earlier = (Earlier(Factor(-HALF, -big_n), (1,), s_plus(K)),)
    t = CTX.fsum(w(x) * f(x) for x in range(1, big_n))
    t += CTX.fsum(d * f(j) for d, j in zip(solve(moments(lin), s_plus(K), 0), s_plus(K), strict=True))
    if outside_in_u:
        end = Problem(Factor(0), 0, (-1,), earlier=earlier)
        de = solve(moments(end), end_stencil, 0)
        t += CTX.fsum(
            d * w(big_n + j) * CTX.sqrt(big_n + j) * f(big_n + j) for d, j in zip(de, end_stencil, strict=True)
        )
    else:
        end = Problem(
            Factor(0),
            0,
            (-1,),
            earlier=earlier,
            outside=(Factor(1, -big_n - n), Factor(-HALF, -big_n - 2 * n)),
        )
        de = solve(moments(end), end_stencil, 0)
        t += CTX.fsum(d * f(big_n + j) for d, j in zip(de, end_stencil, strict=True))
    y = n * h
    exact = CTX.quad(lambda s: 2 * (y + s**2) * (2 * y + s**2) ** -HALF * CTX.exp(-y - s**2), [0, CTX.sqrt(1 - y)])
    return h * t, exact


def test_abel_far_end_leaves_the_outside_point_in_u():
    """The far end of Abel's kernel on a Uniform grid, N steps from y and N + 2n from -y (spec 9.1, M2)."""
    runs = {u: [abel_far_end(n, steps, outside_in_u=u) for n, steps in ((8, 32), (16, 64))] for u in (True, False)}
    errors = [abs(rule / exact - 1) for rule, exact in runs[True]]
    assert order(*errors) >= K + HALF - 0.3
    change = [abs(a[0] - b[0]) / b[1] for a, b in zip(runs[True], runs[False], strict=True)]
    assert order(*change) >= K + 1 - 0.3


@pytest.mark.slow
@pytest.mark.parametrize("gap", [32, 64])
def test_data_point_series_matches_abel_plana(gap, monkeypatch):
    """Beyond 31 steps the unbounded sides of a data point take the large-gap series (spec 9.3, M2)."""
    problem = data_point(HALF, gap)
    series = compute(problem)
    monkeypatch.setattr(routes, "SERIES_GAP", math.inf)
    plana = compute(problem)
    assert max(abs(a - b) / abs(b) for a, b in zip(series, plana, strict=True)) < 1e-38


def test_later_site_with_a_principal_value_is_not_implemented():
    earlier = (Earlier(Factor(-HALF, -3), (1, -1), s_plus(K)),)
    with pytest.raises(NotImplementedError):
        compute(Problem(Factor(-1, odd=True), 0, (1, -1), earlier=earlier))


def test_an_earlier_node_on_an_infinite_factor_is_refused():
    """The kernel point's stencil reaches the data point |xi|^(-1/2) at 0: a weight there would be infinite."""
    problem = Problem(Factor(-HALF), earlier=(Earlier(Factor(-HALF, -3), (1, -1), s_plus(6)),))
    with pytest.raises(ValueError, match=r"node at 0\.0 lies on a point with exponent -1/2"):
        compute(problem)
```

In `tests/weights/test_routes.py`, replace:
```python
    "grid end, Abel-Plana": FAMILIES["end"](5, 0),
}


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.slow) if "Abel" in n else n for n in SAMPLES],
)
```
with:
```python
    "grid end, Abel-Plana": FAMILIES["end"](5, 0),
    "later site": Problem(Factor(HALF), 0, (1, -1), earlier=(Earlier(Factor(-HALF, -6), (1, -1), s_plus(6)),)),
}


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.slow) if "Abel" in n or "later" in n else n for n in SAMPLES],
)
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_later.py`
Expected: `4 failed, 1 passed, 2 deselected`. The four fail with `NotImplementedError: later sites` from the stub of Task 2. `test_later_site_with_a_principal_value_is_not_implemented` passes already, since the stub raises the same error type.

- [ ] **Step 3: Write the later sites**

`src/openconv/weights/kinds.py`:
```python
"""The regularized moments of a local problem by its kind (spec Sections 4.1, 9.1 and 9.2)."""

import math
from fractions import Fraction
from itertools import pairwise

from openconv.weights.problem import Factor, Problem, merge
from openconv.weights.routes import COUNT, CTX, Mp, extra_digits, first_node, num, side, value
from openconv.weights.solve import solve


def compute(problem: Problem) -> list[Mp]:
    """Z_m, m < COUNT, uncached, at the context's precision."""
    if problem.kind == "boundary":
        return boundary(problem)
    if problem.kind == "later":
        with CTX.extradps(extra_digits(max(abs(e.factor.at) for e in problem.earlier))):
            z = later(problem)
        return [+x for x in z]
    parts = [side(Fraction(0), s, first_node(problem.theta, s), problem.factor, problem.outside) for s in problem.sides]
    return [CTX.fsum(p[m] for p in parts) for m in range(COUNT)]


def boundary(problem: Problem) -> list[Mp]:
    """A grid end after earlier sites: minus the moments of the complement, less the end's node (spec 9.1)."""
    product = merge(tuple(e.factor for e in problem.earlier))
    s = -problem.sides[0]
    z = [-t for t in side(Fraction(0), s, first_node(problem.theta, s), Factor(0), product)]
    if problem.theta == 0:
        z[0] -= value(product, CTX.zero)
    return z


def later(problem: Problem) -> list[Mp]:
    """A later site: sums between the sites less the integrals, the sides beyond, and the earlier sites' weights."""
    sites = {Fraction(0): problem.factor} | {e.factor.at: e.factor for e in problem.earlier}
    factors = [f for f in (*sites.values(), *problem.outside) if not f.trivial]
    if any(f.alpha <= -1 for f in sites.values()) or any(f.logs for f in factors):
        raise NotImplementedError("principal values and log factors at later sites arrive in M4")
    points = sorted(sites)
    parts = [correction(problem, idx) for idx in range(len(problem.earlier))]  # first, as they refuse bad nodes
    parts += [segment(factors, b0, b1, problem.theta) for b0, b1 in pairwise(points)]
    for o, s, bound in zip((points[0], points[-1]), (-1, 1), problem.range, strict=True):
        if math.isinf(bound):
            others = [f for f in factors if f.at != o]
            parts.append(side(o, s, first_node((problem.theta - o) % 1, s), sites[o], others))
    return [CTX.fsum(p[m] for p in parts) for m in range(COUNT)]


def powers(total: list[Mp], w: Mp, x: Mp) -> None:
    """Adds w x^m to total[m]."""
    for m in range(COUNT):
        total[m] += w
        w *= x


def segment(factors: list[Factor], b0: Fraction, b1: Fraction, theta: Fraction) -> list[Mp]:
    """Sum over the nodes strictly between two sites of W xi^m, less the integral between them."""
    total = [CTX.zero] * COUNT
    for j in range(math.floor(b0 - theta) + 1, math.ceil(b1 - theta)):
        x = num(j + theta)
        powers(total, value(factors, x), x)
    return [t - i for t, i in zip(total, integral(factors, b0, b1), strict=True)]


def integral(factors: list[Factor], b0: Fraction, b1: Fraction) -> list[Mp]:
    """int_b0^b1 W xi^m: Beta functions if only the ends hold factors, else tanh-sinh from each end to the middle."""
    ends = [next((f for f in factors if f.at == b), Factor(0, b)) for b in (b0, b1)]
    if all(f.at in (b0, b1) for f in factors):
        a0, a1 = num(ends[0].alpha), num(ends[1].alpha)
        ln, o = num(b1 - b0), num(b0)
        c = (-1 if ends[1].odd else 1) * ln ** (a0 + a1 + 1)
        beta = [CTX.beta(a0 + i + 1, a1 + 1) * ln**i for i in range(COUNT)]
        return [c * CTX.fsum(math.comb(m, i) * o ** (m - i) * beta[i] for i in range(m + 1)) for m in range(COUNT)]
    halves = [half(factors, end, s, (b1 - b0) / 2) for end, s in zip(ends, (1, -1), strict=True)]
    return [a + b for a, b in zip(*halves, strict=True)]


def half(factors: list[Factor], end: Factor, s: int, length: Fraction) -> list[Mp]:
    """int W xi^m over length steps from the end's point in direction s, with xi = at + s v^q so the end is smooth."""
    q = 1 / (1 + min(num(end.alpha), 0))
    others = [f for f in factors if f.at != end.at]
    sgn, e, a = -1 if end.odd and s < 0 else 1, num(end.at), num(end.alpha)

    def f(v: Mp, m: int) -> Mp:
        x = e + s * v**q
        return q * v ** (q * (1 + a) - 1) * value(others, x) * x**m

    return [sgn * CTX.quad(lambda v, m=m: f(v, m), [0, num(length) ** (1 / q)]) for m in range(COUNT)]


def correction(problem: Problem, idx: int) -> list[Mp]:
    """An earlier site's weights applied to the factors its problem does not hold, times xi^m (spec 9.1)."""
    e = problem.earlier[idx]
    p = e.factor.at
    theta = (problem.theta - p) % 1
    earlier = tuple(x.moved(p) for x in problem.earlier[:idx])
    derived = Problem(e.factor.moved(p), theta, e.sides, earlier, tuple(f.moved(p) for f in problem.outside))
    rest = [problem.factor, *(x.factor for x in problem.earlier[idx + 1 :])]
    total = [CTX.zero] * COUNT
    for d, j in zip(solve(compute(derived), e.stencil, theta, e.k), e.stencil, strict=True):
        x = num(p + j + theta)
        powers(total, d * value(rest, x), x)
    return total
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_later.py tests/weights/test_routes.py`
Expected: `13 passed, 14 deselected`, in about 30 s. `test_abel_far_end_leaves_the_outside_point_in_u` is the second M2 case of Section 18.

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m slow tests/weights/test_later.py tests/weights/test_routes.py`
Expected: `14 passed, 13 deselected`, in about 50 s. `test_data_point_series_matches_abel_plana` at gaps 32 and 64 is the first M2 case of Section 18.

- [ ] **Step 5: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights tests/weights
git commit -q -m "feat(weights): moments of later sites, from finite sums and the earlier sites' weights"
git log --oneline -1
```
Expected: `20 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 7: Verdicts of the M2 cases, and the whole suite

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 9.1, 9.2, 9.3 and 18)
- Modify (local, untracked): `notes/spec_review_checks.py`

**Interfaces:**
- Consumes: the numbers of `test_abel_far_end_leaves_the_outside_point_in_u` and `test_data_point_series_matches_abel_plana` (Task 6), `test_rows_match_the_solved_weights_everywhere` (Task 5) and `test_series_matches_abel_plana_where_it_takes_over` (Task 2).
- Produces: the spec's record of the two cases, and its description of where the large-gap series serves.

- [ ] **Step 1: Update the spec check for the new structure of Section 18**

In `notes/spec_review_checks.py`, replace:
```python
def test_not_run_complete():
    """Every case M0 did not run is listed with the milestone that checks it, in the spec and in the notes."""
    nr = SPEC[SPEC.index('**Not run.**'):SPEC.index('## 19.')]
    cases = ('beyond 31 steps', 'earlier site and an outside point', 'Uniform accuracy near grid ends',
             '17 and 20 on Uniform and Sinh', '`t0 = h/2`', '`cormack(n)`', 'mirror under parity', 'end to end')
    for case in cases:
        assert case in nr, 'not run, spec: ' + case
    bullets = [l for l in nr.split('\n') if l.startswith('- ')]
    assert len(bullets) == len(cases), 'one bullet per case'
    assert all(re.search(r'\bM[2-6]\)', b) for b in bullets), 'a case without a milestone'
    assert 'Abel-Plana' in bullets[0], 'no fallback for data points beyond 31 steps'
    item1 = line(r'^- \*\*Item 1\*\*.*$')
    assert '$y = 0.3$ and $1.7$' in item1 and 'not run' in item1, 'the verdict of item 1 claims uniform accuracy'
    nn = NOTES[NOTES.index('### 12.11'):NOTES.index('## References')]
    for case in ('`t0 = h/2`', '`cormack(n)`', 'uniform accuracy', '17 and 20 on Uniform and Sinh'):
        assert case in nn, 'not run, notes 12.11: ' + case
```
with:
```python
def test_not_run_complete():
    """Every case M0 did not run has its verdict from M2 or the milestone that checks it, in the spec and notes."""
    assert '**Run in M2.**' in SPEC, 'the verdicts of M2 are missing'
    m2 = SPEC[SPEC.index('**Run in M2.**'):SPEC.index('**Not run.**')]
    for case in ('beyond 31 steps', 'earlier site and an outside point', 'Abel-Plana', r'$\theta = \tfrac12$'):
        assert case in m2, 'run in M2, spec: ' + case
    nr = SPEC[SPEC.index('**Not run.**'):SPEC.index('## 19.')]
    cases = ('Uniform accuracy near grid ends', '17 and 20 on Uniform and Sinh', '`t0 = h/2`', '`cormack(n)`',
             'mirror under parity', 'end to end')
    for case in cases:
        assert case in nr, 'not run, spec: ' + case
    bullets = [l for l in nr.split('\n') if l.startswith('- ')]
    assert len(bullets) == len(cases), 'one bullet per case'
    assert all(re.search(r'\bM[2-6]\)', b) for b in bullets), 'a case without a milestone'
    item1 = line(r'^- \*\*Item 1\*\*.*$')
    assert '$y = 0.3$ and $1.7$' in item1 and 'not run' in item1, 'the verdict of item 1 claims uniform accuracy'
    nn = NOTES[NOTES.index('### 12.11'):NOTES.index('## References')]
    assert 'M2 ran data points at gaps beyond 31 steps' in nn, 'notes 12.11 lists the cases of M2 as not run'
    for case in ('`t0 = h/2`', '`cormack(n)`', 'uniform accuracy', '17 and 20 on Uniform and Sinh'):
        assert case in nn, 'not run, notes 12.11: ' + case
```

Run: `python3 notes/spec_review_checks.py`
Expected: `FAIL test_not_run_complete the verdicts of M2 are missing`, `PASS test_order_thresholds`, then `1/2 passed`.

- [ ] **Step 2: Record the grid end with an outside point (Section 9.1)**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
By check O, a factor left in $u$ at a grid end changes the error at order $k + 1$, the order of a regular end; this case itself was not run.
```
with:
```markdown
By check O, a factor left in $u$ at a grid end changes the error at order $k + 1$, the order of a regular end. M2 ran the case for Abel's kernel with $k = 6$ at $y = 0.25$, from $h = 1/32$ to $1/64$: the error falls at order $7.26$, and the change from leaving $-y$ in $u$, which makes up most of the error, at order $7.24$.
```

- [ ] **Step 3: Record where the series serves (Section 9.2)**

In the same file, replace:
```markdown
a later site's moments then take Abel-Plana beyond the outermost site on each side and finite sums between the sites (check M).
```
with:
```markdown
a later site's moments then take Abel-Plana beyond the outermost site on each side, or the large-$n$ series where every other point is at least 30 steps away, and finite sums between the sites (check M).
```

Then replace:
```markdown
It takes under $0.1$ s per site, against about 2 s by Abel-Plana (check N).
```
with:
```markdown
It takes under $0.1$ s per site, against about 2 s by Abel-Plana (check N). The engine takes it wherever every other point is at least 30 steps away, where it agrees with Abel-Plana to $10^{-37}$ or better in the four cases of check O.
```

- [ ] **Step 4: Record the rows and the data points (Section 9.3)**

In the same file, replace:
```markdown
The weights solved from them agree with the direct ones to $2 \times 10^{-18}$ of the largest weight or better in the four cases of check O.
```
with:
```markdown
The weights solved from them agree with the direct ones to $2 \times 10^{-18}$ or better in the four cases of check O, for $\theta = 0$ and $\tfrac12$, relative to the largest weight or to the far factors at the site, whichever is larger. The second measure serves where the weights vanish, as at a grid end with $\theta = \tfrac12$ and $k = 1$.
```

Then replace:
```markdown
Data points have no rows in $1/n$ yet. Until a large-gap route for them is checked, each gap beyond 31 steps costs 6 to 12 s as well, one gap per output on a Uniform grid. The series of check O could serve on their unbounded sides, with finite sums between the sites; that route was not run.
```
with:
```markdown
Data points have no rows in $1/n$ yet. Beyond 31 steps the series of check O serves on their unbounded sides, with finite sums between the sites: at gaps 32 and 64 it agrees with Abel-Plana to 40 digits and takes under 0.5 s per gap, against 7 to 8 s. That is one gap per output on a Uniform grid.
```

- [ ] **Step 5: Move the two cases to their verdicts (Section 18)**

In the same file, replace:
```markdown
**Not run.** The milestone named with each case checks it before it builds the case. A case that fails leaves v1 for the kernels and grids it concerns, as in the last column of the table, unless another fallback is named with it.

- Data points at gaps beyond 31 steps, and the rows in $1/n$ at $\theta = \tfrac12$ (Section 9.3; M2). If the rows fail for data points, those gaps take Abel-Plana, at 6 to 12 s per gap and in parallel (check M).
- A grid end with an earlier site and an outside point (Section 9.1; M2).
```
with:
```markdown
**Run in M2.** Both cases that M0 left to M2 pass.

- Data points at gaps beyond 31 steps take the large-$n$ series on their unbounded sides, with finite sums between the sites. At gaps 32 and 64 it agrees with Abel-Plana to 40 digits (Section 9.3). The rows in $1/n$ agree with the direct weights at $\theta = \tfrac12$ as at $\theta = 0$.
- A grid end with an earlier site and an outside point, the far end of Abel's kernel with $k = 6$, keeps the order of a regular end with the outside point in $u$ (Section 9.1).

**Not run.** The milestone named with each case checks it before it builds the case. A case that fails leaves v1 for the kernels and grids it concerns, as in the last column of the table.
```

In `notes/end-corrections.md`, replace:
```markdown
Not run: data points at gaps beyond 31 steps, a grid end with an earlier site and an outside point, and the rows in $1/n$ at $\theta = \tfrac12$ (Section 12.6); a complex site
```
with:
```markdown
M2 ran data points at gaps beyond 31 steps, a grid end with an earlier site and an outside point, and the rows in $1/n$ at $\theta = \tfrac12$ (Section 12.6), and all three pass (spec Section 18). Not run: a complex site
```

Run: `python3 notes/spec_review_checks.py`
Expected: `PASS test_not_run_complete`, `PASS test_order_thresholds`, then `2/2 passed`.

- [ ] **Step 6: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `375 passed, 30 deselected`, in about 50 s.

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `405 passed`, in about 5.5 min.

Run: `UV_PYTHON=3.12 nice --adjustment=19 taskset -c 8-15,24-31 uv run --isolated pytest -q`
Expected: `375 passed, 30 deselected`, after uv installs the packages for 3.12.

Run: `UV_PYTHON=3.14t nice --adjustment=19 taskset -c 8-15,24-31 uv run --isolated pytest -q`
Expected: `375 passed, 30 deselected`. `uv run --isolated` uses a temporary environment, so `.venv` stays on 3.14.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): verdicts of the two M2 cases; where the large-gap series serves"
git log --oneline -1
```
Expected: `20 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit. This ends M2a; M2b gets its own plan.
