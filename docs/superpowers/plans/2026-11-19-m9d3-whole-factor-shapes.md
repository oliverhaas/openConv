# M9d3: Whole-Factor Shapes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** W holds the whole factor $\lvert\varphi(t) - \sigma\rvert^{\alpha}$ of a real point $\sigma$ that the map sends off the axis, every preimage at once, instead of the pair $\lvert t - \tau\rvert^{\alpha}$ of one preimage.

**Architecture:** A `Factor` gets an optional `shape`. With $E = \varphi(t)/\lvert\sigma\rvert = e^{g}$ the held weight is $(1 + e^{-g})^{\alpha/2}$ (Factor.alpha is twice the power, as for every sent factor), and $u$ keeps $\varphi^{\alpha/2}$ on Log and DoubleExp grids and $(\varphi + r_0)^{\alpha/2}$ on Atomic grids. The weights package evaluates and expands shapes in Python and in the C moments; the planner and the core give sent places a shape and a matching rule column.

**Tech Stack:** Python 3.14, Cython 3, FLINT/Arb, mpmath, numpy.

**Spec:** `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (Section 8, M9d bullet; Sections 9 and 10), with `docs/superpowers/specs/2026-11-01-compiled-core-design.md` Sections 8.38 and 8.39.

## Global Constraints

- The version stays 0.1.0.dev0: no tag, no release, no PyPI.
- Docstrings at most 3 lines, lines at most 120 characters, comment sentences at most 25 words, no comments in test files.
- `ruff check --no-fix` and `ruff format` clean; `.venv/bin/ty check src tests` clean before the merge.
- Docs and comments use the "(M9d3, Section …)" style and no history narration.
- Every count gets a `MAX_` limit with a clear `ValueError` (sane upper limits rule).
- `OPENCONV_PURE=1` (problem.py) and the compiled `_problem.pyx` give the same factors, hashes, canon keys and moments.
- Plans from the core and from Python agree as `same_sites` and `same_matrix` require.
- Builds need `source $SP/flint.env`; rebuild with `uv sync -q --reinstall-package openconv` after `.pyx` or `.pxd` edits.

## Decisions (prototype of 2026-11-18/19)

- Shape kinds: `("exp", h)` on Log and Atomic grids, $g = h\,d$; `("de", h, t_at, c)` on DoubleExp grids, $g = t - e^{-t} - c$ with $t = t_{at} + h\,d$ and $c = \log(\lvert\sigma\rvert / r_0)$. $d$ is the distance in steps from the factor's point; all four entries are exact Fractions.
- Only sent places with Factor.alpha < 0, no logs and not odd take a shape, on Log, Atomic and DoubleExp grids. Sinh and Mapped grids, alpha > 0 and logs keep the M8e pair and its second-preimage warning.
- `reflected()` flips the sign of h. A side with h < 0 after reflection decays; it sums its nodes directly where the shape is "de" or $\lvert \alpha h / 2\rvert \ge 1$ (Euler-Maclaurin's Bernoulli series needs a decay rate below $2\pi$), else Euler-Maclaurin.
- A "de" shape takes no large-gap series and no folded range end: other Lambert W branches lie closer to the axis than its lift at very negative $t$, so its Taylor radius is not $\lvert d + i\,\mathrm{lift}\rvert$. "exp" shapes keep both: their singularities are $d = i\,\mathrm{lift}\,(2k+1)$, so that radius is exact.
- Measured on the prototype (pure Python, `kramers_kronig()` on DoubleExp($r_0 = 1/2$), order 6): the first-third errors fall 25 to 4000 times; middle and last thirds differ from master only at the six nodes of the right range end, as a fifth-difference stencil that converges about like $h^7$ (6.6e-11 to 3.0e-13 of the largest output from $h = 1/16$ to $1/32$).

## Review Focus

1. A shaped factor next to a lifted pair and a PV point at one site (kernel `kramers_kronig()` near the DoubleExp start): the weights must match a brute-force sum, not just run.
2. Outputs at the very first nodes of a DoubleExp grid, where $c \ll 0$ and the Lambert branches lie within 2 to 5 steps of the axis: no route uses the lift as the Taylor radius there.
3. A sent data point (data form with a factor at a negative point) on Atomic grids with $y < r_0$, which the map does not send: no shape, no change.
4. Cache keys: a plan cached before M9d3 must not serve a shaped problem (canon includes the shape).
5. Large $\lvert\alpha\rvert$ with a coarse Log step ($\alpha = -6$, $h = 1$): the decaying side must sum directly, not run Euler-Maclaurin past its convergence.

---

### Task 1: Shapes in the weights package (Python)

**Files:**
- Modify: `src/openconv/weights/problem.py` (Factor: field, `__init__`, `of`, `hashed`, `moved`, `reflected`, `merged`, `canon`; `quotient`, `put_logs` keep the shape)
- Modify: `src/openconv/weights/_problem.pyx`, `src/openconv/weights/_problem.pxd` (the same in the compiled Factor: `fill`, `of_parts`, `product_of`, `rebuild_factor`, `__init__`, `of`, `__hash__`, `__eq__`, `__repr__`, `__reduce__`, `__replace__`, `moved`, `merged`, `canon`, `merge`)
- Modify: `src/openconv/weights/routes.py`, `src/openconv/weights/kinds.py` (`integral` reflects for s < 0), `src/openconv/weights/tables.py` (`fold` reflects; `folds` False with a "de" shape)
- Test: `tests/weights/test_problem.py`, `tests/weights/test_routes.py`

**Interfaces:**
- Produces: `type Shape = tuple[str, Fraction] | tuple[str, Fraction, Fraction, Fraction]` in `problem.py`; `Factor(alpha, at, logs, *, odd, unit, lift, shape: Shape | None = None)`; `Factor.of(..., shape=None)`; `Factor.reflected() -> Factor`.
- Produces in `routes.py`: `shape_exponent(f: Factor, d: Mp) -> Mp`, `shape_size(f: Factor, d: Mp) -> Mp`, `shape_expansion(f: Factor, d: Mp, count: int) -> list[Mp]` (coefficients of $W(d + x)/W(d)$), `sums_directly(f: Factor) -> bool`, `decaying_sums(own: Factor, rest: list[Factor], a: Fraction, sgn: int) -> list[Mp]`, `c_shape(f: Factor) -> tuple[int, Fraction, Fraction, Fraction] | None` (1 exp, 2 de; t_at = c = 0 for exp), used by Task 2.
- `size()`, `value()` and `expansion()` dispatch to the shape functions; `side()` reflects the far factors for s < 0; `serves()` is False for a "de" shape.

- [ ] **Step 1: Write the failing Factor tests** in `tests/weights/test_problem.py`:
  - `test_a_shape_survives_moved_and_merged`: `f = Factor(-2, at=F(1, 3), lift=F(5), shape=("exp", F(1, 16)))`; `f.moved(F(1)).shape == f.shape`; `f.merged(Factor(0, F(1, 3), lift=F(5), shape=f.shape)).shape == f.shape`; merging with another shape raises `ValueError` matching "two shapes".
  - `test_reflected_flips_the_step_of_a_shape`: `f.reflected().shape == ("exp", F(-1, 16))`; a factor without a shape is returned unchanged.
  - `test_the_shape_enters_hash_eq_and_canon`: the shaped and unshaped factors differ in `==`, `hash` and `canon()`; `canon()` of an unshaped factor is unchanged from master (pin the tuple of `Factor(-2, at=F(1, 3), lift=F(5))`).
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/weights/test_problem.py -k shape -q`, then the same with `OPENCONV_PURE=1`. Expected: FAIL (unexpected keyword `shape`).
- [ ] **Step 3: Implement** the Factor field in `problem.py` and `_problem.pyx`/`.pxd` (the shape is a Python object field, `None` by default; `canon` appends `("shape", *map(str, shape))`; `merged` keeps the shape of either and raises "factors of two shapes at one point do not merge"). Rebuild.
- [ ] **Step 4: Run** Step 2's commands. Expected: PASS in both modes.
- [ ] **Step 5: Write the failing route tests** in `tests/weights/test_routes.py`, with `routes.COMPILED` patched off, at 40 digits:
  - `test_the_value_of_a_shape_is_the_whole_factor`: for `("exp", F(1, 16))` and the "de" factor below, `routes.value([f], x)` equals $(1 + e^{-g})^{\alpha/2}$ computed directly with mpmath at x in {-200, -3, 0.5, 7, 400} to 1e-35 relative.
  - `test_the_expansion_of_a_shape_matches_its_taylor_series`: `shape_expansion(f, d, 12)` against `mp.taylor` of `shape_size(f, d + x) / shape_size(f, d)` at d in {-40, -2.5, 3, 60}, to 1e-30.
  - `test_a_side_of_a_shape_matches_brute_force_sums` parametrized over kind {exp, de} and s {+1, -1}, own factor trivial, `a = F(1, 2)`: on the decaying side the reference is $\sum_{j<N} W x_j^m - \int_0^{N} W x^m$ with N where $W x^{19} < 10^{-45}$; on the side where W tends to 1 it is $\sum_{j<N}(W - 1)x_j^m - \int_0^{N}(W-1)x^m$ plus `side(origin, s, a, own, [])`, N where $\lvert W-1\rvert x^{19} < 10^{-45}$. Tolerance 1e-30 times the largest reference moment, m < 8. The "de" factor: `Factor(-2, at=F(-25254294731059, 140737488355328), lift=F(83081805019989, 17592186044416), shape=("de", F(1, 8), F(-1714104154994995, 1125899906842624), F(-6001132885800315, 1125899906842624)))`; the "exp" factor: `Factor(-2, at=F(-7, 3), lift=exact(16 * math.pi), shape=("exp", F(1, 16)))`.
  - `test_a_fast_decaying_side_sums_directly`: `Factor(-12, at=F(-7, 3), lift=exact(math.pi), shape=("exp", F(1)))` on s = -1 matches the brute-force reference (Euler-Maclaurin's series diverges at rate 6).
- [ ] **Step 6: Run** `.venv/bin/python -m pytest tests/weights/test_routes.py -k shape -q`. Expected: FAIL (no `shape_exponent`).
- [ ] **Step 7: Implement** the route functions. `shape_size` takes $\log(1 + e^{-g})$ as $-g + \mathrm{log1p}(e^{g})$ for $g < 0$. `shape_expansion` takes the series of g (exp: `[h d, h]`; de: $t - e^{-t} - c$ and $-e^{-t}(-h)^n/n!$ plus h at n = 1), then that of $E = e^{g}$ by $n e_n = \sum_k k g_k e_{n-k}$, then $(1 + E)^{a}$ with $a = \alpha/2$ by J. C. P. Miller's recurrence, then divides out $E^{a}$ (series of $e^{-a g}$), since $W = (1+E)^{a} E^{-a}$:

```python
q[0] = 1; q[n] = sum(((a + 1) * k - n) * e[k] * q[n - k] for k in 1..n) / (n * (1 + e[0]))
```

  `decaying_sums` finds in floats the node count N past which $\log W(x) + 19 \log x$ lies 2 bits per digit below the largest term, raises `ValueError` past `moments.MAX_NODES`, and returns `node_sums(local, a, 0, N)` times sgn less `head(own, rest, num(a + N), sgn)`. `euler_maclaurin` calls it where any local factor `sums_directly`. Gate the C calls of `node_sums`, `weighted_sums`, `taylor`, `series`, `head`, `euler_maclaurin` with `not any(f.shape ...)` for now (Task 2 lifts them); `head`'s `lifted_integral` shortcut requires `shape is None`.
- [ ] **Step 8: Run** Step 6's command, then `.venv/bin/python -m pytest tests/weights -q -x -n 8`. Expected: PASS.
- [ ] **Step 9: Commit** `feat: shapes of whole factors in the weights package (M9d3)`.

### Task 2: Shapes in the C moments

**Files:**
- Modify: `src/openconv/_core/moments.pyx`, `src/openconv/_core/moments.pyi`
- Modify: `src/openconv/weights/routes.py` (pass `c_shape(f)` as the trailing element; lift Task 1's gates)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: `routes.c_shape(f)` (Task 1).
- Produces: rest tuples of `head`, `node_sums`, `weighted_sums`, `system` take an optional 7th element `(kind, h, t_at, c)`; far parts of `taylor`, `series`, `em_tail` take an optional 6th. `checked_rest`, `checked_parts` and `checked_em` accept them and raise `ValueError` for a kind outside {1, 2}, for h = 0, for alpha >= 0 or for logs.

- [ ] **Step 1: Write the failing test** `test_the_c_moments_of_a_shape_match_python`, parametrized over {exp, de} and over the routes `node_sums`, `weighted_sums`, `head`, `taylor`, `series` (exp only), `em_tail` (via `euler_maclaurin` on the growing side): call each route with `routes.COMPILED` True and False at 40 digits, with the Task 1 factors plus one plain lifted factor, and compare to 1e-35 relative to the largest moment. Assert the compiled call reached C by patching the moments function to count calls.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/weights/test_routes.py -k c_moments -q`. Expected: FAIL (the call count is 0 under the Task 1 gates).
- [ ] **Step 3: Implement** in `moments.pyx`: a `SHAPED` kind flag and per-factor arrays `shape` (int), `sh`, `st`, `sc` (arb) in `Sum`, allocated in `open_rest` and filled in `fill_rest`. In `gap_weight`, a shaped factor sets $z = 1 + e^{-g(d)}$ and then follows the lifted branch (root mode `raise_into` with `pw`, else `L += e log z`); the exponent stored is alpha/2 as for lifted factors. A `shaped_expansion(b, n, d, e, kind, h, t_at, c, p)` gives the coefficients of $W(d+x)/W(d)$ as in Task 1 and the scale $W(d)$; `taylor`, `series` and `em_tail` call it in their loops over far parts. `head_series` keeps declining lifted factors, shaped ones included. Lift the gates in `routes.py`.
- [ ] **Step 4: Rebuild and run** Step 2's command, then `.venv/bin/python -m pytest tests/weights tests/test_core.py -q -x -n 8 -k "moments or routes"`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: shapes in the C moments (M9d3)`.

### Task 3: The planner holds shapes

**Files:**
- Modify: `src/openconv/trapezoid.py` (`SHAPED = 3`, `shape_of`, `Place.kind`, the place of a sent kernel point and of a sent data point, `rule()`'s column via `sent_column`, the second-preimage warning only for places without a shape)
- Test: `tests/test_builtins_log.py`, `tests/test_trapezoid.py`

**Interfaces:**
- Consumes: `Factor(shape=...)` (Task 1).
- Produces: `shape_of(grid: Grid, tau: complex, sigma: float, factor: Factor) -> Shape | None` (None off Log, Atomic and DoubleExp grids, for alpha >= 0, logs or odd); `t_at = exact(float(tau.real))`, `c = exact(math.log(abs(sigma) / grid.r0))`. `sent_column(alpha: float, ratio: np.ndarray, t: np.ndarray, z: np.ndarray, g: np.ndarray, h: float) -> np.ndarray` returning $[\sqrt{\lvert\mathrm{ratio}\rvert\,\lvert t - z\rvert / (1 + e^{-g})}/h]^{\alpha}$ in logs (`np.logaddexp(0, -g)`); Task 4's C column computes the same expression.

- [ ] **Step 1: Write the failing tests:**
  - Replace `test_stieltjes_warns_where_a_second_preimage_of_minus_y_comes_within_reach` with `test_stieltjes_on_a_coarse_doubleexp_grid_holds_every_preimage`: `DoubleExp(r0=0.5, h=1/8, n=40)` plans with no `UserWarning` (`warnings.simplefilter("error")` for "second preimage"), and the first 12 outputs of $e^{-r^2}$ err by less than 1e-7 against `mp.quad` (master: 7.8e-5).
  - `test_a_kernel_with_a_positive_power_at_minus_y_still_warns`: the kernel `oc.Kernel(oc.Term(1.0, oc.power(0.5, at=lambda y: -y)))` on that grid warns with "second preimage".
  - `test_kramers_kronig_near_the_doubleexp_start` in `tests/test_trapezoid.py`: DoubleExp(r0=0.5, h=1/16, n=90), order 6, `output_shift=0.5`, data $(1 + r^2)^{-2}$: the first third of outputs errs by less than 1e-6 relative (master 1.2e-5, prototype 5.0e-7).
  - `test_stieltjes_near_the_doubleexp_start_converges` in `tests/test_trapezoid.py`: $e^{-r^2}$, h = 1/16, first 12 outputs below 1e-10 (master 3.1e-6, prototype 9.5e-12).
- [ ] **Step 2: Run** `OPENCONV_PURE=1 .venv/bin/python -m pytest tests/test_builtins_log.py tests/test_trapezoid.py -k "preimage or doubleexp_start or positive_power" -q`. Expected: the shape tests FAIL on the error bounds or the warning; the positive-power test passes.
- [ ] **Step 3: Implement:** the sent place takes `replace(factor, shape=shape)` (and its data factor, where not trivial); `Place.kind` returns `SHAPED` for a sent factor with a shape; `Group.held` carries the kind; `rule()` takes `sent_column` for `SHAPED`, with `g` from the column's `z` (exp: $t - \mathrm{Re}\,z$; de: $t - e^{-t} - \mathrm{Re}(z - e^{-z})$). The warning loop skips places with a shape.
- [ ] **Step 4: Run** Step 2's command, then `OPENCONV_PURE=1 .venv/bin/python -m pytest tests/test_builtins_log.py tests/test_trapezoid.py tests/test_chains.py -q -n 8`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: sent points hold their whole factor on Log, Atomic and DoubleExp grids (M9d3)`.

### Task 4: The core holds shapes

**Files:**
- Modify: `src/openconv/_core/sites.pyx`, `src/openconv/_core/sites.pxd` (`fac_t` gets `int shape; double t_at, c`; the sent place sets them as `shape_of` does; `tau_lift` and `ident` tell shaped places apart; `write_factor` emits the shape with `buf_dyadic`, named apart from `write_far`'s shapes)
- Modify: `src/openconv/_core/assemble.pyx` (kind 3 column as `sent_column`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `shape_of`, `sent_column`, `SHAPED` (Task 3); `Factor(shape=...)` (Task 1).

- [ ] **Step 1: Write the failing tests:** add to `SENT_CASES` `"kk-de": (oc.kernels.kramers_kronig(), oc.grids.DoubleExp(r0=0.5, h=1/16, n=90), {"output_shift": 0.5})`, `"stieltjes-atomic": (oc.kernels.stieltjes(), oc.grids.Atomic(r0=1e-2, h=1/8, n=96), {})` and `"data-de"` (the `"data-log"` kernel and form on `DoubleExp(r0=0.5, h=1/8, n=45)`); in `test_the_core_finds_the_sites_of_a_real_point_sent_off_the_axis` assert `kind in (SENT, SHAPED)` and add `test_sent_points_on_log_and_doubleexp_grids_hold_shapes` asserting `SHAPED` occurs in `stieltjes-de`, `stieltjes-log`, `kk-de` and `data-de`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_core.py -k sent -q -n 8`. Expected: FAIL in `same_sites` (the core writes no shape).
- [ ] **Step 3: Implement** the core plumbing and the column; rebuild.
- [ ] **Step 4: Run** Step 2's command, then `.venv/bin/python -m pytest tests/test_core.py -q -n 8`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: the core holds whole factors of sent points (M9d3)`.

### Task 5: Docs, changelog and the timing gate

**Files:**
- Modify: `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (Section 8 M9d bullet: M9d3 as built, without Sinh, alpha < 0 only, u keeps $\varphi^{\alpha/2}$; Sections 9 and 10), `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (new Section 8.40: shapes in the moments), the user docs page that names the second-preimage warning (`grep -rn "second preimage" docs`), `CHANGELOG.md` (Unreleased)
- Test: `tests/test_package.py` (docs checks run as they are)

- [ ] **Step 1: Time** cold plans of `stieltjes()`, `kramers_kronig()` and `abel()` on DoubleExp(r0=0.5, h=1/16, n=90) and `stieltjes()` on Log(r0=1e-3, h=1/16, n=224), master against the branch, interleaved, 5 rounds, load below 2. Expected: each within 1.5 times master; a miss is a ruling with the numbers.
- [ ] **Step 2: Write** the docs and the changelog line (symptom first: DoubleExp plans of kernels with a factor at $-y$ lost digits near the grid start and warned of a second preimage; they now hold every preimage).
- [ ] **Step 3: Run** `.venv/bin/python -m pytest tests/test_package.py -q` and the docs build check the repo uses. Expected: PASS.
- [ ] **Step 4: Commit** `docs: whole-factor shapes (M9d3)`.
