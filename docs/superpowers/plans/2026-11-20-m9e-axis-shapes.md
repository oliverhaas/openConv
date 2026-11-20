# M9e: Axis Shapes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** W holds the whole factor $\lvert\varphi(t) - y\rvert^{\alpha}$ of a real kernel point $y$ on the axis, with every complex root of $\varphi(t) = y$, where one of those roots lies within reach; this fixes the first outputs of `kramers_kronig()` and `abel()` on DoubleExp grids and the Log starts.

**Architecture:** A real place gets an axis shape: with $\varphi(t) - y = c\,\mathrm{expm1}(g)$ the held weight is $W = e^{g} J\,\lvert \mathrm{expm1}(g)/g'_s\rvert^{\alpha}$, and $u$ keeps $\lvert\varphi'(z)\rvert^{\alpha} e^{-g}/J$ times the rest of the kernel and the data, as in the M8 product route. The weights package evaluates, expands and sums axis shapes in Python and in the C moments; the planner and the core give a kernel point the shape where the nearest root lies within `end_reach` steps.

**Tech Stack:** Python 3.14, Cython 3, FLINT/Arb, mpmath, numpy, scipy (`lambertw`).

**Spec:** `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (Section 8, M9d bullet: "The first output of `kramers_kronig()` keeps most of its error … which no rule holds yet"; Sections 9 and 10), with `docs/superpowers/specs/2026-11-01-compiled-core-design.md` Sections 8.40 and 8.41.

## Global Constraints

- The version stays 0.1.0.dev0: no tag, no release, no PyPI.
- Docstrings at most 3 lines, lines at most 120 characters, comment sentences at most 25 words, no comments in test files.
- `ruff check --no-fix` and `ruff format` clean (not on `.pyx`); `.venv/bin/ty check src tests` clean before the merge.
- Docs and comments use the "(M9e, Section …)" style and no history narration.
- Every count gets a `MAX_` limit with a clear `ValueError` (sane upper limits rule).
- `OPENCONV_PURE=1` (problem.py) and the compiled `_problem.pyx` give the same factors, hashes, canon keys, kinds and moments.
- Plans from the core and from Python agree as `same_sites` and `same_matrix` require.
- Builds need `source $SP/flint.env`; rebuild with `uv sync -q --reinstall-package openconv` after `.pyx` or `.pxd` edits.
- No environment switches: the prototype's `OPENCONV_AXIS*` variables, `leveled_sums`, `dispatch` and `axis_distance` do not ship.

## Decisions (prototype of 2026-11-20, `$SP/m9e-proto`)

- Kinds: `("expm1", h)` on Log and Atomic grids, $g = h\,d$; `("dem1", h, t_at)` on DoubleExp grids, $g = h d - E\,\mathrm{expm1}(-h d)$ with $E = e^{-t_{at}}$. $c = y$ on Log and DoubleExp, $y + r_0$ on Atomic. `reflected()` flips the sign of h. `("qexpm1", h)` and `("qdem1", h, t_at)` are $W/\lvert d\rvert^{\alpha}$, analytic at $d = 0$ with value 1; only `routes.head` makes them.
- Prefactor (ruling): $W = e^{g} J(d)\,\lvert\mathrm{expm1}(g)/g'_s\rvert^{\alpha}$, $g'_s = h$ on `expm1`, $h(1 + E)$ on `dem1`; $J = (1 + E e^{-h d})/(1 + E)$ on `dem1`, 1 on `expm1`. So $W \propto \lvert\varphi - y\rvert^{\alpha}\varphi'(t)/\varphi'(z)$ and $u$ = data times the rest of the kernel. The rule column of an axis place is $\lvert\varphi'(z)\rvert^{\alpha} e^{-g(t)}$, times $(1 + e^{-z})/(1 + e^{-t})$ on DoubleExp.
- Measured (pure Python, order 6, relative errors; off = master): `kramers_kronig()` on DoubleExp($r_0 = 1/2$, $h = 1/16$, $n = 90$), $(1 + r^2)^{-2}$: first output 2e-5 → 1e-11, middle 1e-10 → 3e-10, end 9e-8 → 3e-7; the same against $\sqrt{\cdot}$-decaying data: first 2e-5 → 5e-12, end 1e-9 → 3e-9; against $e^{-r}$: first 2e-5 → 2e-13, the rest unchanged. On Log($r_0 = 10^{-3}$, $h = 1/4$, $n = 80$): first 8e-9 → 2e-10, middle 5e-13 → 1e-15. `abel()` on DoubleExp($h = 1/16$, $n = 208$): first 2e-11 → 8e-15, tail 3e-8 → 1e-7. At $h = 1/8$ the right part loses up to 7 times (kk8 end 1e-6 → 7e-6). Tilts that keep $u$ as on master (prefactor "p") win by 2 to 3 times on DoubleExp tails against power-law data but lose 10 to 40 times at Log starts; no tilt wins on every data.
- Gate: a place takes the shape where its nearest root other than $d = 0$ lies within `end_reach` steps (range ends hold singularities nearer than that; farther ones cost less than eps). On Log and Atomic grids that is every place or none ($2\pi/h$ against `end_reach`); on DoubleExp grids the distance grows with $t_{at}$ from 0 to $2\pi/h$, so the places with $t_{at} < T$ take it, T once per grid by bisection.
- Roots of `dem1`: $t = c' + W_k(e^{-c'}) + 2\pi i j$, $c' = t_{at} - e^{-t_{at}}$, without $k = j = 0$; per branch the nearest has Im the distance of $\mathrm{Im}\,W_k$ to the nearest multiple of $2\pi$ ($2\pi$ on $k = 0$). Branches $\lvert k\rvert \le 1 + e^{R h - t_{at}}/(2\pi)$ as in M9d4, at most `MAX_BRANCHES`. Roots of `expm1`: $d = 2\pi i j/h$.
- Eligibility: a real place of a kernel point whose data factor is trivial (ruling: data-factor places stay plain), $-1 \le \alpha < 0$, no logs, odd allowed (the principal value of `kramers_kronig()`), Log, Atomic and DoubleExp grids.
- Decaying sides: `dem1` with $h < 0$ sums its nodes directly; `expm1` with $h \le -1$ too (ruling), else Euler-Maclaurin. Axis shapes take no large-gap series and no folded range end; `far_points` is empty where any factor has a shape; `side()` sends an axis own or far factor to `lifted_sums`.
- The C moments return $t = \log W(d)/e$ for axis kinds (e the stored exponent, $\alpha$), so the callers' `scale *= exp(t e)` stays.
- On DoubleExp grids every shaped output is its own problem ($t_{at}$ differs): cold plans grow. Task 5 measures it; a miss is a ruling.

## Review Focus

1. The growing side of an axis shape with $-1 < \alpha < 0$, where W grows like $e^{(1+\alpha) g}$ and only Euler-Maclaurin's regularized sum is defined: `abel()` on DoubleExp must still converge (Task 3's Abel test).
2. The principal value of `kramers_kronig()` (odd, $\alpha = -1$) next to the grid start, where its own place is also a range-end problem: `kinds.integral` must reflect the own shape for $s < 0$ (Task 1's side test with $s = -1$, Task 3's first output).
3. A loose eps on DoubleExp grids, where only places with $t_{at} < T$ take the shape and the rest stay plain: the outputs on both sides of T must keep the eps (Task 3's gate test).
4. Cache keys: a plan cached before M9e must not serve an axis-shaped problem (canon includes the shape; Task 1's Factor test).
5. Data forms with a factor at a kernel point's place (ruling c): no shape, no change (Task 3's data-factor guard).

---

### Task 1: Axis shapes in the weights package (Python)

**Files:**
- Modify: `src/openconv/weights/problem.py` (`SHAPES`, `AXIS`, `checked_shape`, `Problem.kind`), `src/openconv/weights/_problem.pyx` (`compute_kind`)
- Modify: `src/openconv/weights/routes.py`, `src/openconv/weights/kinds.py` (`integral` reflects the own factor for $s < 0$), `src/openconv/weights/tables.py` (`far_points`, `folds_at`)
- Test: `tests/weights/test_problem.py`, `tests/weights/test_routes.py`

**Interfaces:**
- Produces in `problem.py`: `SHAPES = {"exp": 2, "de": 4, "expm1": 2, "dem1": 3, "qexpm1": 2, "qdem1": 3}`, `AXIS = ("expm1", "dem1", "qexpm1", "qdem1")`; `checked_shape` takes axis kinds with lift 0 and no logs (odd allowed), else `ValueError("an axis shape needs a real point without logs")`; `Problem.kind` is `"outside"` for an own factor with a shape and no earlier sites.
- Produces in `routes.py`: `axis_g(f: Factor, d: Mp) -> tuple[Mp, Mp]` (g and $g'_s$), `axis_roots(f: Factor, reach: float) -> tuple[complex, ...]` (in steps from the point, nearest per branch, without $d = 0$), `c_shape(f)` returning kinds 3 `expm1`, 4 `dem1`, 5 `qexpm1`, 6 `qdem1` as `(kind, h, t_at, 0)`; `shape_entries` takes 3-tuples. `value`, `shape_size`, `shape_expansion`, `sums_directly`, `float_shape`, `float_level`, `head`, `side` handle axis kinds.

- [ ] **Step 1: Write the failing Factor tests** in `tests/weights/test_problem.py`, with `f = Factor(-1, at=F(1, 3), odd=True, shape=("dem1", F(1, 16), F(-3)))`:
  - `test_an_axis_shape_takes_a_real_point`: `f.reflected().shape == ("dem1", F(-1, 16), F(-3))`; `Factor(-1, F(1, 3), lift=F(2), shape=("expm1", F(1, 4)))` and `Factor(-1, F(1, 3), logs=1, shape=("expm1", F(1, 4)))` raise `ValueError` matching "axis shape"; `f != replace(f, shape=None)` in `==`, `hash` and `canon()`.
  - `test_a_problem_of_an_axis_shape_is_outside`: a Problem with own factor `f` and nothing else has kind `"outside"`, `"universal"` without the shape.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/weights/test_problem.py -k axis -q`, then with `OPENCONV_PURE=1`. Expected: FAIL (unknown shape kind).
- [ ] **Step 3: Implement** `SHAPES`, `AXIS`, the axis branch of `checked_shape`, `Problem.kind` and `compute_kind`. Rebuild.
- [ ] **Step 4: Run** Step 2's commands. Expected: PASS in both modes.
- [ ] **Step 5: Write the failing route tests** in `tests/weights/test_routes.py`, `routes.COMPILED` patched off, 40 digits, factors `("expm1", F(1, 4))` and `("dem1", F(1, 16), F(-3))` at alpha in {-1/2, -1}, odd for -1:
  - `test_the_value_of_an_axis_shape_is_the_whole_factor`: `routes.value([f], x)` equals $e^{g} J \lvert\mathrm{expm1}(g)/g'_s\rvert^{\alpha}\,\mathrm{sign}(d)^{odd}$ by mpmath at x in {-200, -3, 0.5, 7, 400}, 1e-35 relative; at $d = 0$ it raises `ValueError` matching "lies on a point".
  - `test_the_expansion_of_an_axis_shape_matches_its_taylor_series`: `shape_expansion(f, d, 12)` against `mp.taylor` of `shape_size(f, d + x) / shape_size(f, d)` at d in {-40, -2.5, 3, 60}, for the four kinds, 1e-30; the q kinds at $d = 0$ too.
  - `test_the_roots_of_an_axis_shape_are_zeros`: every root of `axis_roots(f, 200)` makes $e^{g} - 1$ vanish to 1e-12, none is 0, and for `expm1` the nearest is $2\pi i/h$.
  - `test_a_side_of_an_axis_shape_matches_brute_force_sums` over kind {expm1, dem1} and s {+1, -1}, `a = F(1, 2)`, own the shaped factor: on the decaying side ($s = -1$, alpha -1/2 and -1) $\sum_{j<N} W x_j^m - \int_0^{N} W x^m$ with N where $W x^{19} < 10^{-45}$; on the growing side (alpha -1, where W tends to its level $L = h$) $\sum_{j<N}(W - L) x_j^m - \int_0^N (W - L) x^m$ plus L times `side(origin, s, a, Factor(0, origin), [])`. Tolerance 1e-30 of the largest moment, m < 8.
  - `test_a_fast_decaying_axis_side_sums_directly`: `sums_directly` is True for `("expm1", F(-1))` and `("dem1", F(-1, 16), F(-3))`, False for `("expm1", F(-1, 2))`; the $h = 1$ factor on $s = -1$ matches the brute-force reference.
- [ ] **Step 6: Run** `.venv/bin/python -m pytest tests/weights/test_routes.py -k axis -q`. Expected: FAIL (no `axis_g`).
- [ ] **Step 7: Implement** the routes as the prototype did, without its switches: `shape_size` by logs; `shape_expansion` takes the series of g, then $E = e^{g}$ by $n e_n = \sum_k k g_k e_{n-k}$, then $\mathrm{expm1}(g)^{\alpha}$ by Miller's recurrence with $z_0 = \mathrm{expm1}(g_0)$, times the series of $e^{g}$ and, on `dem1`, of J; `head` splits an axis own into a plain own and its q factor and adds cuts at $c \pm \lambda 2^i$ around each root from `axis_roots`, and skips `moments.head_series` where a rest factor has a shape; `side` reflects own for $s < 0$; `lifted_sums` takes `max([0, …])`. Gate the C calls with `not any(axis …)` until Task 2.
- [ ] **Step 8: Run** Step 6's command, then `.venv/bin/python -m pytest tests/weights -q -x -n 8`. Expected: PASS.
- [ ] **Step 9: Commit** `feat: axis shapes in the weights package (M9e)`.

### Task 2: Axis shapes in the C moments

**Files:**
- Modify: `src/openconv/_core/moments.pyx`, `src/openconv/_core/moments.pyi`
- Modify: `src/openconv/weights/routes.py` (lift Task 1's gates)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: `routes.c_shape(f)` kinds 3 to 6 (Task 1).
- Produces: `checked_shape` takes kinds 3 to 6 with lift 0, $h \ne 0$, no logs, $-1 \le e < 0$ (odd allowed); `fill_rest` sets no `SINGULAR` for kinds 5 and 6 and no `set_root` root mode where a factor has an axis kind; `gap_weight` has a real-shape branch (kinds 3, 4: `SINGULAR` at $d = 0$, `ODD` sign; kinds 5, 6: 1 at $d = 0$); `shaped_expansion` has an axis branch whose $t$ is $\log W(d)/e$; `head_series` returns None where any rest tuple has a shape. The `SHAPED` flag no longer implies `LIFTED`.

- [ ] **Step 1: Write the failing test** `test_the_c_moments_of_an_axis_shape_match_python`, parametrized over the four kinds and the routes `node_sums`, `weighted_sums`, `head`, `taylor`, `em_tail` (via `euler_maclaurin` on the growing side): each with `routes.COMPILED` True and False at 40 digits, the Task 1 factors plus one plain real factor 3 steps away, 1e-35 relative to the largest moment; a patched counter shows the compiled call reached C.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/weights/test_routes.py -k c_moments_of_an_axis -q`. Expected: FAIL (the count is 0 under Task 1's gates).
- [ ] **Step 3: Implement** the C branches named in Interfaces with `arb` functions (`arb_expm1`, `arb_log`, `_arb_poly_exp_series`, `_arb_poly_pow_arb_series`); lift the gates.
- [ ] **Step 4: Rebuild and run** Step 2's command, then `.venv/bin/python -m pytest tests/weights tests/test_core.py -q -x -n 8 -k "moments or routes"`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: axis shapes in the C moments (M9e)`.

### Task 3: The planner holds axis shapes

**Files:**
- Modify: `src/openconv/trapezoid.py` (`AXIS = 4`, `Place.kind`, `weight_class`, `Sites.place`, the rule column, `axis_shape`, `axis_gap`, `axis_limit`, `axis_exponent`)
- Test: `tests/test_trapezoid.py`

**Interfaces:**
- Consumes: `Factor(shape=...)` with axis kinds, `routes.axis_roots` (Task 1).
- Produces: `AXIS = 4`; `axis_gap(grid: Grid, t_at: float) -> float` (steps to the nearest root other than the place, $2\pi/h$ on Log and Atomic); `axis_limit(grid: Grid, reach: float) -> float` (T: `inf` where every place has `axis_gap < reach`, `-inf` where none, else the bisection root of `axis_gap = reach` to 1e-12 in t); `Sites.axis_limit: float` from `end_reach`; `axis_shape(grid: Grid, t_at: float, factor: Factor) -> Shape | None`; `axis_exponent(grid: Grid, t: np.ndarray, z: np.ndarray) -> np.ndarray`. Task 4's core takes `Sites.axis_limit` as a double.

- [ ] **Step 1: Write the failing tests:**
  - `test_the_axis_gap_grows_with_t_on_doubleexp_grids`: on `DoubleExp(r0=0.5, h=1/16, n=90)` `axis_gap` is increasing on `np.linspace(-8, 8, 161)`, below 1 at -8 and within 1e-3 of $2\pi/h$ at 8; on `Log(r0=1e-3, h=1/4, n=80)` it is $8\pi$.
  - `test_the_axis_limit_splits_a_doubleexp_grid`: `axis_limit(grid, end_reach(6, 1e-8))` is finite and `axis_gap` there equals the reach to 1e-9; with `end_reach(6, EPS)` it is `inf`; on Log `h=1/32` it is `-inf`, on Log `h=1/4` `inf`.
  - `test_kramers_kronig_near_the_doubleexp_start`: now with output 0 and bound 1e-9 (master 2e-5 at output 0; prototype 6e-11); drop the docstring.
  - `test_kramers_kronig_near_the_log_start`: Log($r_0 = 10^{-3}$, $h = 1/4$, $n = 80$), theta 0.5, `lorentzian_square`: first output below 1e-9 (master 8e-9, prototype 2e-10).
  - `test_abel_near_the_doubleexp_start`: `doubleexp_start(builtin.abel(), 1/16, 208, lorentzian_square, 0.5)`, the first 5 outputs against $2\int f(\sqrt{y^2 + s^2})\,ds$ by `mp.quad`: below 1e-12 (master 2e-11 to 4e-11, prototype 8e-15).
  - `test_kramers_kronig_at_a_loose_eps_keeps_it`: as the DoubleExp start test with `eps=1e-8`: `sites.axis_limit` lies between the first and the last t of the outputs, AXIS occurs in the held kinds, and the first third errs below 1e-8.
  - `test_a_data_factor_at_a_kernel_point_keeps_it_plain` (a guard: it passes on master too): `abel()` on Log($r_0 = 10^{-3}$, $h = 1/4$, $n = 80$) with `data=oc.Form(oc.power(0.5, at=y10))`, y10 the output 10 of the same plan without data, against $(1 + r^2)^{-2}$: output 10 matches `mp.quad` of $f(r)\,2r/\sqrt{r + y}$ over $[y, b]$ to 1e-8.
- [ ] **Step 2: Run** `OPENCONV_PURE=1 .venv/bin/python -m pytest tests/test_trapezoid.py -k "axis or doubleexp_start or log_start or loose_eps or data_factor_at" -q`. Expected: FAIL (no `axis_gap`, error bounds); the guard passes.
- [ ] **Step 3: Implement:** `Place.kind` returns AXIS for a real place with a shape; `weight_class` checks `f.lift or f.shape` over the own and the product factors; `place()` gives a real kernel place with trivial data `axis_shape(...)` where `where < self.axis_limit`; the rule column for AXIS is $\lvert\varphi'(z)\rvert^{\alpha} e^{-g}$ with g from `axis_exponent`, times $(1 + e^{-z})/(1 + e^{-t})$ on DoubleExp. `axis_gap` on DoubleExp takes `routes.axis_roots` of the factor `Factor(-1, 0, shape=("dem1", exact(h), exact(t_at)))`.
- [ ] **Step 4: Run** Step 2's command, then `OPENCONV_PURE=1 .venv/bin/python -m pytest tests/test_trapezoid.py tests/test_builtins_log.py tests/test_chains.py -q -n 8`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: kernel points near a root of the map hold their whole factor (M9e)`.

### Task 4: The core holds axis shapes

**Files:**
- Modify: `src/openconv/_core/sites.pyx`, `src/openconv/_core/sites.pxd` (`EXPM1_SHAPE = 3`, `DEM1_SHAPE = 4`; `held_t` carries the place kind instead of `shaped`; `axis_shape` in `grouped` for real places below the limit; `layout` sets OUTSIDE for a shaped own; `write_factor` and `py_factor` for the new kinds; `folds` False; weight class 4; `tau_lift` 4 with `tlift` counting kinds 1 to 3 only; `keep` empties `far` where a factor has a shape; `ident`; `Analysis.taus` masks kinds 1 to 3)
- Modify: `src/openconv/_core/assemble.pyx` (a kind 4 column without `pow` of a ratio)
- Modify: `src/openconv/trapezoid.py` (pass `Sites.axis_limit` to `analyse`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `AXIS`, `axis_limit`, `axis_exponent` and the column (Task 3); `Factor(shape=...)` (Task 1).

- [ ] **Step 1: Write the failing tests:** `AXIS_CASES` with `"kk-de"` (as in `SENT_CASES`), `"abel-de-208"` (`DoubleExp(r0=0.5, h=1/16, n=208)`), `"kk-log"` (`Log(r0=1e-3, h=1/4, n=80)`, output shift 0.5), `"abel-atomic"` (`Atomic(r0=1e-2, h=1/8, n=96, t0=1/16)`) and `"kk-de-loose"` (`"kk-de"` with `eps=1e-8`); `test_the_core_holds_axis_shapes` over theta {0, 0.5}: AXIS occurs in the held kinds, `same_sites`, `same_taus`, and `same_matrix` of the core and the Python plans.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_core.py -k axis -q -n 8`. Expected: FAIL in `same_sites` (the core writes no axis shape).
- [ ] **Step 3: Implement** the core plumbing and the column; rebuild.
- [ ] **Step 4: Run** Step 2's command, then `.venv/bin/python -m pytest tests/test_core.py -q -n 8`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: the core holds axis shapes (M9e)`.

### Task 5: Docs, changelog and the timing gate

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (new "### 8.42 Axis shapes at M9e (2026-11-20)" before "## 9. Stages"; an "**M9e, axis shapes.**" bullet after the M9d4 one), `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (an M9e bullet after M9d; the M9d note on the first output of `kramers_kronig()` points to it; Sections 9 and 10), `CHANGELOG.md` (Unreleased), `docs/benchmarks.md` via `benchmarks/tables.py` where its rows change
- Test: `tests/test_package.py`

- [ ] **Step 1: Time** cold and later plans, master against the branch, interleaved, 5 rounds, load below 2: `kramers_kronig()`, `abel()` and `stieltjes()` on DoubleExp(r0=0.5, h=1/16, n=90); `stieltjes()` on Log(r0=1e-3, h=1/16, n=224); `abel()` on Log(r0=1e-3, h=1/16, n in {256, 2000}), on DoubleExp(r0=0.5, h=1/16, n in {256, 2000}) and on Atomic(r0=1e-2, h=1/16, n=2000). Expected: each within 1.5 times master; a miss is a ruling with the numbers.
- [ ] **Step 2: Write** the spec sections (the prefactor, the gate, the measurements, the rulings), the changelog line (symptom first: the first outputs of `kramers_kronig()` and `abel()` on DoubleExp grids and the starts of Log grids lost digits where a complex root of $\varphi(t) = y$ came within reach; kernel points there now hold every root), and rerun `benchmarks/tables.py` if its rows change.
- [ ] **Step 3: Run** `.venv/bin/python -m pytest tests/test_package.py -q`. Expected: PASS.
- [ ] **Step 4: Commit** `docs: axis shapes (M9e)`.
