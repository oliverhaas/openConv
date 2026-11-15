# M8b: The DoubleExp Grid Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `oc.grids.DoubleExp(r0, h, n, t0)` with $r = r_0 \exp(t - e^{-t})$, its complex inverse, parity, and the accuracy tests of every built-in that covers Log grids run on it, so that DoubleExp joins the grids of the built-ins that pass (spec goal 4).

**Architecture:** A map factory `double_exponential(r0)` and a frozen dataclass `DoubleExp` in `grids.py`, built like `Sinh`. Parity folds it like a Log grid (`mirrors.start` returns 0), and the $t$-axis length scales of `diagnostics.resolution` check it like Log. The planner needs no other change: every route reads the grid through its map. The built-in test modules gain a DoubleExp row each; the coverage tuples of `kernels/builtin.py` gain `(DoubleExp, None)` where the rows pass.

**Tech Stack:** Python 3.14, numpy, scipy (`scipy.special.wrightomega`), mpmath in the tests, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (approved, 4af0f38), Section 6.8, Section 7 (the DoubleExp line), milestone M8b. Probes: `$SP/m8b/de.py` (a Mapped DE grid), `probe_log.py`, `probe_radial.py`, `probe_near.py`, `probe_parity.py`.

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m8b-doubleexp-grid` is a worktree at `$SP/wt-m8b`. M8b changes Python only: copy the `.so` files of `src/openconv/_core` from the main checkout into the worktree and run the main checkout's `.venv` with `PYTHONPATH=$SP/wt-m8b/src`. Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P8='systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
source $SP/flint.env  # commits run the hooks, which rebuild the core
cd $SP/wt-m8b
T="OPENCONV_TEST_CACHE=$SP/m8b/cache PYTHONPATH=$SP/wt-m8b/src $P8 /home/ohaas/phd/openConv/.venv/bin/python -m pytest -p no:cacheprovider -q"
```

## Global Constraints

- The map (spec 6.8): $\phi(t) = r_0 \exp(t - e^{-t})$, $\phi'(t) = \phi(t)(1 + e^{-t})$, inverse $t = s + W_0(e^{-s})$ with $s = \log(r/r_0)$, complex for $r$ off the positive axis, $r = 0$ at $t = -\infty$.
- `DoubleExp` defaults: `r0 = 1.0`, `h = 0.02`, `n = 400`, `t0 = -3.0` (nodes from $9.4 \times 10^{-11} r_0$ to $148\, r_0$; Abel's bound at the first node is about 0.027, above the default step).
- The coverage rule, for every built-in test row on DoubleExp: the steps of the order tests are the coarsest pair $(h, h/2)$ with $h$ in $\{1/32, 1/64, 1/128\}$ (near-axis kernels: $\{1/16, 1/32, 1/64\}$) at which every order assert of the module passes; the order-10 step is the finer step of that pair at $k = 6$; tolerances are 5 times the largest error at the order-10 step, rounded up to a power of ten, as for the other grids. A row with no passing pair stays out of coverage: its test records its error (5 times the largest error at order 6, $h = 1/64$, rounded up to a power of ten) under `pytest.warns(UserWarning, match="the accuracy tests of")`.
- A coverage tuple gains `(DoubleExp, None)`, listed right after `(Log, None)`, only where every built-in that uses it passes. Where some do not, the ones that pass take a new tuple `<NAME>_DE = (*<NAME>[:i], (DoubleExp, None), *<NAME>[i:])` with `i` right after Log.
- Log-only branches stay Log-only (non-goals of M8b): the homogeneous `Fitted` and `Sampled` kernels, the Toeplitz route of `trapezoid.py`, the shipped `"log"` weight tables.
- Pytest turns every `UserWarning` into an error: a plan outside coverage in a test needs `pytest.warns` or a `filterwarnings` mark.
- Existing plans do not change: every test of master passes unchanged, except tests whose expected grid lists gain DoubleExp.

## Review Focus

1. **A `t0` that underflows the first nodes or a last node that overflows** (`t0 = -7`, or `t0 + (n - 1) h` past about $709 - \log r_0$): a `ValueError` that names it, not a grid with $r = 0$ or `inf` nodes. Rows in `test_grid_rejects` (Task 1).
2. **The inverse at the edges:** $r = 0$, $5 \times 10^{-324}$, $10^{300}$, negative real $r$ below and above $e\, r_0$ as float and as complex input, and conjugate pairs: finite (or $-\infty$ at 0), the $W_0$ value of the spec, $t(\bar r) = \overline{t(r)}$. `test_double_exponential_inverse_at_the_edges` (Task 1).
3. **The quotient for $t$ and $\tau$ far apart** (a span of 750 in $t$ at $r_0 = 10^{-200}$) and for complex $\tau$ next to the first node: finite and equal to mpmath's difference quotient. `test_double_exponential_quotient_far_apart_and_complex` (Task 1).
4. **Abel's point $r = -y$ at steps just below and above the bound**, at output shifts 0 and 1/2: plans below, raises above with the bound in the message. `test_abel_on_doubleexp_plans_below_the_reach_bound_and_raises_above` (Task 4).
5. **`estimate_error` where its coarse plans pass the bound** (Abel on DoubleExp at $h = 1/32$, coarse steps 1/16 and 1/8): the error names the coarse step, so that the bound in the message reads against it. `test_estimate_error_names_the_coarse_step_it_could_not_plan` (Task 4).

---

### Task 1: The DoubleExp grid and its map

**Files:**
- Modify: `src/openconv/grids.py` (`__all__`, a factory after `shifted_exponential`, the class after `Atomic`)
- Modify: `src/openconv/parity.py:63-77` (`start`, its error text)
- Modify: `src/openconv/diagnostics.py:15,78` (resolution)
- Modify: `src/openconv/plan.py:275` (the error text "or a Log grid")
- Modify: `docs/grids.md` (table at line 12, parity text near line 80), `docs/reference/api.md` (grids section near lines 219-253)
- Test: `tests/test_grids.py`, `tests/test_diagnostics.py`, `tests/test_parity.py`

**Interfaces:**
- Produces: `oc.grids.double_exponential(r0: float) -> Map` with `phi`, `dphi`, `inverse`, `quotient`; `oc.grids.DoubleExp(r0: float = 1.0, h: float = 0.02, n: int = 400, t0: float = -3.0)`, a frozen dataclass and `Grid` with field `map` (init=False), `shifted` inherited (moves `t0`).

- [ ] **Step 1: Write the failing tests**

In `tests/test_grids.py`:
- Append `grids.DoubleExp(r0=0.5, h=0.2, n=12, t0=-2.0)` to `GRIDS`, `"doubleexp"` to `IDS`, `lambda t: 0.5 * mp.exp(t - mp.exp(-t))` to `PHI`. Every parametrized test then covers it (nodes, derivative, inverse round trip, ratio, complex ratio, output grid, read-only nodes).
- `test_each_grid_has_its_map`: `assert np.allclose(grids.DoubleExp(r0=2.0).map.phi(t), 2.0 * np.exp(t - np.exp(-t)))`.
- `test_double_exponential_inverse_at_the_edges`: with `m = grids.double_exponential(1.0)` and the mpmath reference `ref(r) = s + mp.lambertw(mp.exp(-s))`, `s = mp.log(mp.mpc(r))` at `mp.dps = 30`:
  - `m.inverse(np.array([0.0]))[0] == -np.inf`;
  - real points `[5e-324, 1e-300, 1e-12, 0.5, 1.0, 7.0, 1e5, 1e300]` and complex points `[-1e-15 + 0j, -1e-6 + 0j, -0.5 + 0j, -10 + 0j, 0.3 + 0.2j, -1.7 + 0.1j, -1.7 - 0.1j, 2.5 - 0.4j, 1e-12 + 1e-13j]` within `1e-14 * max(1, |t|)` of `ref`; `m.inverse(-10 + 0j)` is `2.1907525338 + pi j` to 1e-9 (the $W_0$ value of the spec);
  - the float array `[-10.0, -1e-6]` gives the same values as the complex input;
  - `m.inverse(np.conj(z)) == np.conj(m.inverse(z))` for the complex points with nonzero imaginary part.
- `test_double_exponential_quotient_far_apart_and_complex`: `m = grids.double_exponential(1e-200)`; `t = np.array([-6.0, -5.0, 0.0, 744.0])`, `tau = np.array([744.0, -5.0 + 1e-9, -2.5 + 0.1j, -6.0])`; `m.ratio(t, tau)` is finite and within `1e-13` relative of mpmath's `(phi(t) - phi(tau)) / (t - tau)` at `mp.dps = 50` (at `t == tau` within a part in 1e9: `phi'`).
- `test_grid_rejects` rows: `(grids.DoubleExp, {"t0": -7.0}, ValueError, "underflows")`, `(grids.DoubleExp, {"t0": 700.0}, ValueError, "overflows")`, `(grids.DoubleExp, {"r0": 0.0}, ValueError, "r0 must be a positive finite number")`, `(grids.DoubleExp, {"t0": np.nan}, ValueError, "t0 must be a finite real number")`.

In `tests/test_diagnostics.py`: add `"doubleexp": lambda h: oc.grids.DoubleExp(r0=1.0, h=h, n=41)` to the `MULTIPOLE` grids, so `test_multipoles_warn_past_l_h_of_0_3` covers it.

In `tests/test_parity.py`: `test_parity_starts_a_doubleexp_grid_like_a_log_grid`: `parity.start(oc.grids.DoubleExp(h=1/16, n=40)) == 0` and `oc.Conv(oc.kernels.lorentzian(0.1), oc.grids.DoubleExp(r0=1.0, h=1/16, n=80, t0=-2.75), parity="even")` plans (inside `pytest.warns(UserWarning, match="the accuracy tests of")` until Task 3 adds coverage; Task 3 removes the `warns`).

- [ ] **Step 2: Run them to verify they fail**

Run: `eval $T tests/test_grids.py tests/test_diagnostics.py tests/test_parity.py -k "doubleexp or double_exponential or multipoles or rejects"`
Expected: FAIL at collection, `AttributeError: module 'openconv.grids' has no attribute 'DoubleExp'`.

- [ ] **Step 3: Implement `double_exponential(r0: float) -> Map` and `DoubleExp` in `src/openconv/grids.py`**

`phi`, `dphi` as in Global Constraints. `inverse` by `scipy.special.wrightomega`, which never forms $e^{-s}$ (no overflow for tiny $r$), with each side of the negative axis taken from its own half plane (scipy puts the cut $\operatorname{Im} z = -\pi$ on the other branch):

```python
s = _log(np.asarray(r) / r0)
flip = np.imag(s) > 0
w = wrightomega(np.where(flip, -np.conj(s), -s))
t = s + np.where(flip, np.conj(w), w)   # t - e^-t = s, with e^-t = w
# r == 0: -inf (real input) or -inf + 0j (complex input)
```

`quotient(t, tau)`: with $d = t - \tau$ and $q = 1 + e^{-\tau}\,\mathrm{exprel}(-d)$, $\phi(\tau)\,\mathrm{exprel}(d q)\, q$ where $|d| \le 1$ (via `_exprel`, complex-capable), and $(\phi(t) - \phi(\tau))/d$ where $|d| > 1$, which cancels nothing there and keeps $e^{-d}$ from overflowing. `DoubleExp.__post_init__`: `_check()`, `positive("r0")`, `finite("t0")`, the map; then from `self.r`: `ValueError(f"the first nodes of the DoubleExp grid underflow to r = {r[0]:g} at t0 = {t0:g}: raise t0")` where `r[0] == 0` or the nodes do not increase, `ValueError(f"the last node of the DoubleExp grid overflows at t = {t:g}: lower t0, h or n")` where `r[-1]` is not finite. Add `"DoubleExp"` and `"double_exponential"` to `__all__`.

Also: `parity.start` returns `Fraction(0)` for `(Log, DoubleExp)` and its error text says "or a Log or DoubleExp grid"; `diagnostics.resolution` checks `(Log, DoubleExp, Atomic)`; the `plan.py:275` text says "or a Log or DoubleExp grid". In `docs/grids.md` add the DoubleExp row (map, the defaults, "for data that decay like $e^{-r}$; $r = 0$ at $t = -\infty$") and DoubleExp next to Log in the parity text; in `api.md` add `DoubleExp` and `double_exponential` with one runnable block (`oc.grids.DoubleExp()` and its first and last `r`).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `eval $T tests/test_grids.py tests/test_diagnostics.py tests/test_parity.py tests/test_package.py`
Expected: PASS. If the quotient misses 1e-13 at the far-apart pair, ledger the measured error and keep the bound at 10 times it.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/grids.py src/openconv/parity.py src/openconv/diagnostics.py src/openconv/plan.py docs/grids.md docs/reference/api.md tests/test_grids.py tests/test_diagnostics.py tests/test_parity.py
git commit -m "feat: the DoubleExp grid, r = r0 exp(t - e^-t), with its complex inverse and parity"
```

---

### Task 2: Kernels 12 to 20 on DoubleExp grids

**Files:**
- Modify: `tests/test_builtins_log.py` (`GRIDS` at line 159, `declared`, the `grid` fixture, the two order tests)
- Modify: `tests/test_builtins_radial.py` (`GRIDS` at lines 285-292, cases with a `"log"` row)
- Modify: `src/openconv/kernels/builtin.py:13,28-31` (`ABEL`, `RADIAL`, `KRAMERS_KRONIG`, `LOG`)
- Test: `tests/test_diagnostics.py` (`test_builtins_plan_quietly_on_grids_their_accuracy_tests_cover`)

**Interfaces:**
- Consumes: `oc.grids.DoubleExp`, `oc.grids.double_exponential(r0).inverse` (Task 1).
- Produces: the test grid name `"doubleexp"` in both modules, and the coverage tuples with `(DoubleExp, None)` after Log where the rows pass.

- [ ] **Step 1: Write the DoubleExp rows**

In both modules: `doubleexp_grid(h)`: `n = round(3 / h) + 1`, `t1 = float(oc.grids.double_exponential(1.0).inverse(np.array(TOP)))` (radial module: its own top end), `oc.grids.DoubleExp(r0=1.0, h=h, n=n, t0=t1 - (n - 1) * h)`, so the last node lies on the top of the Log row and the first near $10^{-7}$. Add `"doubleexp": (doubleexp_grid, 0.5)` to each `GRIDS`. `declared(case, grid)` returns `None` for `"doubleexp"` as for `"log"`. In `test_builtins_log.py` the fixture reads `case.steps.get(request.param, {})` and both order tests `pytest.skip` a case with no row on the grid, naming `test_doubleexp_records_the_errors_outside_coverage`.

Measure every case with a `"log"` row on DoubleExp by the coverage rule (a scratch script that calls the module's `errors` at each step pair is enough), then write the passing rows into `steps["doubleexp"]` and `tolerances["doubleexp"]`. The probes from $10^{-12}$ suggest: abel and abel_inverse_kernel pass at 1/64; cormack needs 1/128; erdelyi_kober misses order 6 near the start at every pair (its pre-asymptotic order rises from 2 to 5.9 between 1/48 and 1/256); multipole-0/2, screened-0/1, thin_disc pass at 1/32 or 1/64; stieltjes and kramers_kronig need 1/64 (their order-6 errors reach rounding at 1/128, where the order assert reads noise: then take the pair whose fine errors stay above 1e-14). Rows that fail go to `OUTSIDE = {name: tolerance}` and `test_doubleexp_records_the_errors_outside_coverage(name)` (marked slow), per Global Constraints.

- [ ] **Step 2: Run them to verify the passing rows still warn**

Run: `eval $T -m slow tests/test_builtins_log.py tests/test_builtins_radial.py -k doubleexp`
Expected: FAIL with `UserWarning: the accuracy tests of abel cover Log grids, ...` (and the other passing kernels): the rows pass their asserts but the tuples do not list DoubleExp yet. The `OUTSIDE` rows PASS.

- [ ] **Step 3: Add DoubleExp to the coverage tuples**

`(DoubleExp, None)` after `(Log, None)` in `ABEL`, `RADIAL`, `KRAMERS_KRONIG`, `LOG` where all their kernels pass; else split per Global Constraints (`ABEL_DE` for abel, abel_inverse_kernel and cormack if erdelyi_kober stays out). Add one `quiet` row per changed tuple to `test_builtins_plan_quietly_on_grids_their_accuracy_tests_cover` on `oc.grids.DoubleExp(r0=1.0, h=1/32, n=97)` (ids `abel-doubleexp`, ...), and keep `test_builtins_warn_on_grids_their_accuracy_tests_do_not_cover` matching (DoubleExp listed after Log keeps its regexes valid; fix a regex only if its listed order changed).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `eval $T -m slow tests/test_builtins_log.py tests/test_builtins_radial.py -k doubleexp` and `eval $T tests/test_builtins_log.py tests/test_builtins_radial.py tests/test_diagnostics.py`
Expected: PASS, both.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/kernels/builtin.py tests/test_builtins_log.py tests/test_builtins_radial.py tests/test_diagnostics.py
git commit -m "test: kernels 12 to 20 on DoubleExp grids, which join the grids of those that pass"
```

---

### Task 3: Near-axis kernels and parity on DoubleExp grids

**Files:**
- Modify: `tests/test_builtins.py` (`RADIAL` at line 239, `radial_errors`, the `radial_name` fixture, the two radial tests, `RADIAL_10`)
- Modify: `tests/test_parity.py` (`GRIDS`, `STEPS`, `gap`, `error`, the `fold` fixture)
- Modify: `src/openconv/kernels/builtin.py:27,33-34` (`NEAR_AXIS`, `FOLD`, `FOLD_AND_LINE`)
- Test: `tests/test_diagnostics.py`

**Interfaces:**
- Consumes: `oc.grids.DoubleExp`, `double_exponential` (Task 1).
- Produces: `NEAR_AXIS`, `FOLD`, `FOLD_AND_LINE` with DoubleExp where the rows pass.

- [ ] **Step 1: Write the DoubleExp rows**

`tests/test_builtins.py`: `doubleexp_grid(h)` with `n = round(3.3 / h) + 1`, `t0 = t1 - (n - 1) h`, `t1 = inverse(1.0)` (from about $10^{-8}$ to 1); `RADIAL["doubleexp"] = (doubleexp_grid, 0.5)`. A dict `RADIAL_STEPS = {"doubleexp": (coarse, fine)}`, default `(1/8, 1/16)`, read by the fixture's prefetch, the order test and the order-10 test (at `fine`). Pick `coarse` by the coverage rule from $\{1/16, 1/32, 1/64\}$: the probe passes lorentzian at 1/8 but soft_coulomb's $k = 6$ end order only from 1/32 (5.87 and 6.1). `RADIAL_10["doubleexp"]` by the rule.

`tests/test_parity.py`: `"doubleexp": lambda h: oc.grids.DoubleExp(r0=1.0, h=h, n=round(5 / h) + 1, t0=-2.75)` (from $10^{-8}$ to past $r = 6$); `STEPS["doubleexp"] = 1/64`; `gap(name, sign, y, top)` integrates over $[0, \mathrm{top}]$ and `error` subtracts it with `top = g.r[0]` for `"log"` and `"doubleexp"`; the `fold` fixture takes `pytest.param("doubleexp", marks=pytest.mark.slow)`. Cases that fail on DoubleExp (the probe: hilbert even converges slowly next to the start, where its image point lies close in $t$; order 10 at 1/128 gives about $6 \times 10^{-12}$) go to `OUTSIDE = {(name, sign): tolerance}`: the order tests skip them by name, the fixture param takes `filterwarnings("ignore:the accuracy tests of")` only if `OUTSIDE` is not empty, and `test_doubleexp_parity_records_the_errors_outside_coverage` holds them under `pytest.warns`.

- [ ] **Step 2: Run them to verify the passing rows still warn**

Run: `eval $T -m slow tests/test_builtins.py tests/test_parity.py -k doubleexp`
Expected: FAIL with `UserWarning: the accuracy tests of lorentzian ...` (near-axis rows) and of the parity kernels that pass.

- [ ] **Step 3: Add DoubleExp to the tuples**

`NEAR_AXIS`, `FOLD`, `FOLD_AND_LINE` per Global Constraints. Remove the `pytest.warns` from Task 1's `test_parity_starts_a_doubleexp_grid_like_a_log_grid` if `NEAR_AXIS` now covers DoubleExp. Add `quiet` rows to `test_diagnostics.py` (`lorentzian-doubleexp`, `causal_exponential-doubleexp-parity`, `hilbert-doubleexp-parity` where covered), and keep `test_parity_lists_the_grids_of_the_parity_tests_too` matching.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `eval $T -m slow tests/test_builtins.py tests/test_parity.py -k doubleexp` and `eval $T tests/test_builtins.py tests/test_parity.py tests/test_diagnostics.py`
Expected: PASS, both.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/kernels/builtin.py tests/test_builtins.py tests/test_parity.py tests/test_diagnostics.py
git commit -m "test: near-axis kernels and parity on DoubleExp grids"
```

---

### Task 4: The reach bound, chains on DoubleExp, docs

**Files:**
- Modify: `src/openconv/plan.py:285-292` (the prefixes of `_plan_coarse`'s errors)
- Modify: `tests/test_chains.py:29`, `tests/test_interpolate.py:14`, `tests/radial.py` (drop `de_grid` if unused)
- Modify: `docs/kernels.md` (coverage table at lines 44-60: a DoubleExp column), `docs/reference/changelog.md` (Unreleased)
- Test: `tests/test_trapezoid.py` or the module that holds the reach tests (`grep -n "beyond reach" tests`), `tests/test_estimate.py` or the module of `estimate_error` tests

**Interfaces:**
- Consumes: `oc.grids.DoubleExp` (Task 1), the coverage tuples (Tasks 2 and 3).

- [ ] **Step 1: Write the failing tests**

`test_abel_on_doubleexp_plans_below_the_reach_bound_and_raises_above` (parametrized over `output_shift` 0 and 0.5): on `DoubleExp(r0=0.5, h=1/16, n=49, t0=-2.75)` `oc.Conv(oc.kernels.abel(), grid, output_shift=theta)` raises `NotImplementedError` matching `r"a step h below (\S+) moves it beyond reach"`; assert `0.01 < b < 0.06` (the table: about 0.034 at $y/r_0 = 10^{-8}$). At `output_shift` 0, with the same `t0` and `n`, `h = 0.99 * b` plans (the first output keeps its $y$, which sets the bound) and `h = 1.01 * b` raises; at 1/2 the outputs move with `h`, so only the raise and the range of `b` are checked.

`test_estimate_error_names_the_coarse_step_it_could_not_plan`: `oc.Conv(oc.kernels.abel(), DoubleExp(r0=1.0, h=1/32, n=129, t0=-2.75)).estimate_error(np.exp(-grid.r))` raises `NotImplementedError` matching `r"estimate_error could not plan on every second node \(h = 0.0625\): .* a step h below"`.

`tests/test_chains.py` and `tests/test_interpolate.py`: replace `radial.de_grid(rmax, h)` by `DoubleExp(r0=0.5, h=h, n=..., t0=...)` with the same first node ($10^{-15}$) and the last node on `rmax`; keep `BOUND["de"] = 1e-13` at $h = 1/128$ and drop the `filterwarnings` of `test_chains.py` for "the accuracy tests of abel" if `ABEL` now covers DoubleExp.

- [ ] **Step 2: Run them to verify they fail**

Run: `eval $T tests/test_chains.py tests/test_interpolate.py -k de` and the two new tests
Expected: the chain and interpolate rows PASS (the map is the same); the reach test PASSES its first raise (the message exists) and is only checked here for its bound; the `estimate_error` test FAILS: the message has no `(h = 0.0625)`.

- [ ] **Step 3: Implement**

In `_plan_coarse` the prefixes read `f"estimate_error could not plan on {nodes} (h = {coarse.h:.3g}): {err}"`, for `ValueError` and `NotImplementedError`. `docs/kernels.md`: a DoubleExp column in the coverage table from the tuples. Changelog, Unreleased, Improvements: "`oc.grids.DoubleExp(r0, h, n, t0)`, a grid with $r = r_0 \exp(t - e^{-t})$ for data that decay like $e^{-r}$: no end corrections near $r = 0$, parity as on Log grids, and the built-ins listed in the docs plan on it without the coverage warning. Abel's kernel needs steps below about 0.03 near $r = 10^{-8} r_0$ (the message gives the bound)." and Fixes: "`estimate_error` names the step of the coarse plan it could not make."

- [ ] **Step 4: Run the tests to verify they pass**

Run: `eval $T tests/test_chains.py tests/test_interpolate.py tests/test_plan.py tests/test_trapezoid.py` (with the modules that hold the two new tests), then the default suite `eval $T -n 8 tests` and the slow DoubleExp rows `eval $T -m slow -n 8 tests -k doubleexp`
Expected: PASS. Existing `estimate_error could not plan on` matches keep passing (the prefix only grows).

- [ ] **Step 5: Commit**

```bash
git add src/openconv/plan.py tests docs/kernels.md docs/reference/changelog.md
git commit -m "feat: chains on DoubleExp grids, and estimate_error names its coarse step"
```
