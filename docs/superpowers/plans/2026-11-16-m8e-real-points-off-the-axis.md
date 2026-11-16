# M8e: Real Points off the Axis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A real point that a grid's map sends off the axis within reach of the nodes (Abel's and Stieltjes' $r = -y$ on DoubleExp and Log grids, a data point at $r < 0$ on a Log grid) is held in W instead of raising `NotImplementedError`, in the Python planner and in the core, which removes the step bound of non-uniform spec Section 6.8.

**Architecture:** The point $\sigma$ is a zero of $\varphi(t) - \sigma$ at $\tau$ and at $\bar\tau$, each with the whole exponent $\alpha$. W holds it as one lifted factor of exponent $2\alpha$ at $\tau$ (a pair factor $((\xi - x)^2 + \lambda^2)^{\alpha'/2}$ with $\alpha' = 2\alpha$ is $\lvert t - \tau \rvert^{2\alpha}$), the coefficient column is $\rho^{2\alpha}$ with $\rho = \sqrt{\lvert \text{ratio}(t, \tau) \rvert / \lvert t - \tau \rvert}$, and $u$ takes the place with power $\alpha$ at the real $\sigma$. A place gets a kind: 0 real, 1 pair (complex $\sigma$), 2 sent (real $\sigma$, lifted). Points beyond reach stay in $u$ and range ends keep leaving far sent points in $u$ (core spec 4.2), so every plan that planned on master keeps its sites; only plans that raised change.

**Tech Stack:** Python 3.14, NumPy, Cython 3 (the core, `src/openconv/_core`), FLINT/Arb, mpmath for references, pytest.

**Spec:** `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (approved, 4af0f38), milestone M8e in Section 8 and Section 6.8; core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md` Sections 4.1, 4.2 and 9.1. Prototype: `$SP/m8e/trapezoid.proto.py` (the Python planner of Task 1, measured below). Probes in `$SP/m8e/`: `stieltjes_test.py` and `stieltjes_conv.py` (Stieltjes on DoubleExp), `datapoint3.py` (a data point at $-0.05$ on a Log grid), `log_cases.py` (which plans hold a sent point).

**Spec change 1.** The M8e text's "$\alpha/2$ each" is wrong (core spec 4.2 has $\alpha$ at $\tau$ and at $\bar\tau$); Task 3 corrects it.

**Measured with the prototype** (relative errors against mpmath; "u" is the prototype with the point left in $u$, which master would give without its raise):

| Case | W | u | master |
|---|---|---|---|
| Stieltjes on DoubleExp($r_0 = 1/2$, $h = 1/16$, $n = 90$), $e^{-r^2}$, first 12 outputs, $\theta = 0$ / $\tfrac12$ | 3.1e-6 / 3.0e-6 | 1.7e-4 / 2.6e-4 | raises |
| $\lvert r - y \rvert^{-1/2}$, data `Form(power(-0.5, at=-0.05))`, $f = 1$, Log($r_0 = 0.1$, $h = 1$, $n = 9$) | 1.13e-5 | 3.9e-5 | raises |
| abel, abel_inverse_kernel, erdelyi_kober on `doubleexp_grid(1/16)` of `test_builtins_log.py`, order 6 | max 4.2e-6, 2.7e-6 | | raises |

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m8e-real-points-off-the-axis` is a worktree at `$SP/wt-m8e` with its own `.venv` (`uv sync` under `flint.env` builds the core). Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P8='systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
source $SP/flint.env
cd $SP/wt-m8e
T="OPENCONV_TEST_CACHE=$SP/m8e/cache PYTHONPATH=$SP/wt-m8e/src $P8 .venv/bin/python -m pytest -p no:cacheprovider -q"
```

After a change under `src/openconv/_core`, rebuild with `uv sync` (under `flint.env`) before running tests.

## Global Constraints

- Plans that planned on master keep identical sites, keys and matrices: a sent point beyond reach stays far, range ends leave far sent points in $u$ (core spec 4.2), and kinds 0 and 1 hash as the bools `False` and `True` did.
- A sent point within reach still raises `NotImplementedError` where W cannot hold it: with log factors ($\log\lvert\varphi - \sigma\rvert$ is $2(L + e)$, which needs a factor of $2^q$), with an odd sign, and for a family (mixing) power. The message keeps "a step h below X moves it beyond reach" and names the cause.
- The core's record keys must equal Python's `Factor.canon` (else the Fallback "a record the store lacks"); Python and core plans agree bit for bit in `same_sites`, `same_taus` and `same_matrix`.
- Tests: no comments in test files, docstrings of 3 lines or fewer, one suite at a time, no `-W error::RuntimeWarning` on the merged suite (the pre-existing `[root-sinh0]` sqrt warning). `ty check src tests` before the merge.
- Docs: lines of at most 120 characters; the changelog entry goes under Unreleased, symptom first.

## Review Focus

1. **A data factor at a sent point:** the place's data part is doubled as its factor is, and $u$ halves it again; `Place.kernel` (factor minus data) stays consistent. Task 1 tests the data point at $-0.05$ against mpmath with a bound that $u$ misses; Task 2 runs it through the core.
2. **Outputs where the same point is within reach at some outputs and beyond at others** (DoubleExp: the lift shrinks as $y \to 0$): held and far outputs of one power in one plan. Task 1's Stieltjes test spans both (first 12 outputs held, later ones far), Task 2 compares the whole matrix.
3. **`estimate_error` on a grid whose coarse plans now plan:** the coarse plans at $2h$ and $4h$ on DoubleExp used to raise; Task 1 changes the `test_diagnostics.py` case to a kernel that still raises (a log factor at $-y$).
4. **The FMM backend:** the held column changes only the coefficient table, which FMM reads like dense; Task 2 runs both backends.
5. **Range ends near a sent point** leave far sent points in $u$: on DoubleExp at $h = 1/64$ the first Stieltjes outputs stall near $5 \times 10^{-8}$ (`estimate_error` reports $2.9 \times 10^{-7}$); ends that hold them give $4 \times 10^{-10}$ but change master's plans (core spec 9.1: 3.4x plan time on Log for under 1 % gain). Out of scope; Task 3 records the lead.

---

### Task 1: The Python planner holds sent points

**Files:**
- Modify: `src/openconv/trapezoid.py` (`Place.power` ~115, a `Place.kind` property and `SENT = 2`, `Group.__init__` ~210 `self.held`, `Sites.locate` ~318-354, `Sites.place` ~497, `Sites.smooth` ~1288, `product` ~1908, `split` ~1983)
- Test: `tests/test_trapezoid.py` (the error case at ~921), `tests/test_builtins_log.py` (replace `test_abel_on_doubleexp_plans_below_the_reach_bound_and_raises_above`), `tests/test_diagnostics.py` (~565)

**Interfaces:**
- Produces: `Place.kind -> int` (0 real, 1 pair, `SENT = 2` for a lifted place at a real $\sigma$); `Group.held: tuple[tuple[float, int], ...]` (exponent, kind); `product(group, x, *, data=False, lift=Fraction(0), sent=False) -> Factor` (exponent `tied(2 * added(...))` when `sent`); the `NotImplementedError` messages "with log factors", "with an odd sign", "for a family".

- [ ] **Step 1: Write the failing tests**

In `tests/test_trapezoid.py`, the error case at ~921 becomes a log factor (W cannot hold it), and two cases join it:

```python
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: -y, logs=1))),
            grids.Log(r0=0.1, h=1.0, n=10),
            {},
            NotImplementedError,
            r"sends the real point r = -0\.1 off the axis within reach with log factors, at y = 0\.1: a step h below 0\.573",
        ),
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: -y, odd=True))),
            grids.Log(r0=0.1, h=1.0, n=10),
            {},
            NotImplementedError,
            r"within reach with an odd sign",
        ),
```

and a new test next to it:

```python
def test_a_data_point_that_the_map_sends_off_the_axis_is_held_within_reach():
    """A data factor at r = -0.05 on a Log grid lies pi / h off the axis in t: W holds it, closer than u would."""
    grid = grids.Log(r0=0.1, h=1.0, n=9)
    kernel, form = Kernel(Term(1.0, power(-0.5, at=lambda y: y))), Form(power(-0.5, at=-0.05))
    sites = Sites(kernel, grid, order=6, data=form)
    assert any(kind == SENT for g in sites.groups.values() for _, kind in g.held)
    got = apply(planned(kernel, grid, order=6, data=form), np.ones(9))
    want = [quad(lambda r, v=v: 1 / mp.sqrt((r + 0.05) * abs(r - v)), grid.r[0], v, grid.r[-1]) for v in grid.r]
    assert np.max(np.abs(got / np.array(want) - 1)) < 2e-5
```

(`planned`, `apply` and `quad` are the module's helpers; `SENT` from `openconv.trapezoid`). In `tests/test_builtins_log.py`, replace `test_abel_on_doubleexp_plans_below_the_reach_bound_and_raises_above` by:

```python
@pytest.mark.parametrize("theta", THETAS)
def test_stieltjes_on_doubleexp_holds_minus_y_within_reach(theta):
    """The map sends r = -y off the axis by a lift in t that shrinks with y, within reach at the first outputs."""
    grid = oc.grids.DoubleExp(r0=0.5, h=1 / 16, n=90)
    conv = oc.Conv(oc.kernels.stieltjes(), grid, output_shift=theta)
    y, got = conv.y[:12], conv.execute(np.exp(-(grid.r**2)))[:12]
    with mp.workdps(30):
        start = mp.mpf(grid.r[0])
        want = [mp.quad(lambda r: mp.exp(-(r**2)) / (r + v), [start, v, 1, mp.inf]) for v in map(mp.mpf, y)]
    assert np.max(np.abs(got / np.array(want, float) - 1)) < 1e-5


@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("name", ["abel", "abel_inverse_kernel", "erdelyi_kober"])
def test_kernels_with_minus_y_plan_on_doubleexp_at_a_coarse_step(name):
    """At h = 1/16 the point -y comes within reach at the first outputs, where M8b raised."""
    assert max(errors(CASES[name], "doubleexp", 1 / 16, 6, 0.0)) < 1e-5
```

In `tests/test_diagnostics.py` (~565) the `NotImplementedError` case becomes `oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: -y, logs=1)))` on the same Log grid, and the docstring says the point $-y$ with a log factor comes within reach.

- [ ] **Step 2: Run them to verify they fail**

Run: `eval $T tests/test_trapezoid.py tests/test_builtins_log.py tests/test_diagnostics.py -k "map or doubleexp or coarse_plan or sent or minus_y"`
Expected: FAIL: `ImportError` of `SENT` (collection of `test_trapezoid.py`), the Stieltjes and Abel tests with `NotImplementedError` (master raises), the new messages not matched.

- [ ] **Step 3: Implement in `src/openconv/trapezoid.py`**

As the prototype (`diff -u src/openconv/trapezoid.py $SP/m8e/trapezoid.proto.py`), with these differences: `SENT = 2` next to the rank constants and `Place.kind` (`0 if not self.factor.lift else 1 if complex(self.sigma).imag else SENT`) used by `Place.power` (halve when `kind == SENT`), `Group.held` and `split()` (kind as the second entry; kinds 0 and 1 stay `False`/`True`-equal); in `place()` pass `sent=` from `lift` and the real `r`. In `locate`, raise for `near.any()` when `power.logs`, `power.odd` or `power in self.mixing`, with " with log factors", " with an odd sign" or " for a family" after "within reach"; update the `locate` docstring ("held within reach, where W can hold it") and the comment in `positions()` at ~390 (a far real point off the axis stays in $u$).

- [ ] **Step 4: Run them to verify they pass**

Run: the command of Step 2.
Expected: PASS.

- [ ] **Step 5: Run the planner modules**

Run: `eval $T tests/test_trapezoid.py tests/test_builtins_log.py tests/test_diagnostics.py tests/test_core.py`
Expected: PASS (the core falls back to Python for sent places until Task 2; `test_core.py` holds no sent case yet).

- [ ] **Step 6: Commit**

```bash
git add src/openconv/trapezoid.py tests/test_trapezoid.py tests/test_builtins_log.py tests/test_diagnostics.py
git commit -m "feat: hold a real point that the map sends off the axis within reach"
```

### Task 2: The core holds sent points

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`place_t` ~124 and `held_t` ~166 get `bint sent`; the constructors at ~819, ~1026, ~1100, `held_of` ~1504, ~2502, ~2519; `plan_t` gets `uint8_t *psent` next to `pdist`, allocated and freed with it; `positions()` ~743; `grouped()` ~819 and the fix-up loop ~840; `loose()` ~1472; the group ident ~3247; `new_group()` ~3049), `src/openconv/_core/sites.pxd:40` (comment: 0 real, 1 pair, 2 sent), `src/openconv/_core/assemble.pyx` ~405-428
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: Task 1's `Place.kind`, `Group.held` kinds and the doubled `Factor` of a sent place, which `same_sites` reads from the Python `Sites`.
- Produces: `group.tau_lift[c]` in {0, 1, 2}; `assemble` takes $\sqrt{\lvert \text{ratio} \rvert / \lvert t - \tau \rvert}$ for kind 2.

- [ ] **Step 1: Write the failing test**

In `tests/test_core.py`, after `test_a_plan_with_a_complex_or_far_point_on_a_mapped_grid_plans_in_the_core`:

```python
SENT_CASES = {
    "stieltjes-de": (oc.kernels.stieltjes(), oc.grids.DoubleExp(r0=0.5, h=1 / 16, n=90), {}),
    "abel-de": (oc.kernels.abel(), oc.grids.DoubleExp(r0=0.5, h=1 / 16, n=90), {}),
    "stieltjes-log": (oc.kernels.stieltjes(), oc.grids.Log(r0=1e-3, h=0.75, n=16), {}),
    "data-log": (
        oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y))),
        oc.grids.Log(r0=0.1, h=1.0, n=9),
        {"data": oc.Form(oc.power(-0.5, at=-0.05))},
    ),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("theta", [0.0, 0.5])
@pytest.mark.parametrize("name", SENT_CASES)
def test_the_core_finds_the_sites_of_a_real_point_sent_off_the_axis(name, theta):
    kernel, grid, options = SENT_CASES[name]
    sites = Sites(kernel, grid, order=6, theta=theta, **options)
    assert any(kind == SENT for g in sites.groups.values() for _, kind in g.held)
    same_sites(sites)
    same_taus(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize("name", SENT_CASES)
def test_a_plan_with_a_real_point_sent_off_the_axis_plans_in_the_core(monkeypatch, name, backend):
    kernel, grid, options = SENT_CASES[name]
    options = {"order": 6, "backend": backend, **options}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, grid, **options)
    conv = oc.Conv(kernel, grid, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(grid.r**2))[:, None] * np.array([1, 1j, 2])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())
```

- [ ] **Step 2: Run it to verify it fails**

Run: `eval $T tests/test_core.py -k sent_off_the_axis`
Expected: FAIL: `same_sites` differs (the core keys the place as a pair with $\alpha$, not $2\alpha$, or a `Fallback`), and `planner(conv)` is not `"planner: core"`.

- [ ] **Step 3: Implement in the core**

`positions()` sets `P.psent[loc] = lift != 0 and P.sigma_im[loc * P.nout + i] == 0`. `grouped()` sets `sent` from `P.psent` when it creates a place (a sent and a pair place never merge: the merge test compares `sent` too, as Python's key holds the kind), and the fix-up loop doubles a sent place before `q_tied`: `alpha`, `dalpha` and `kalpha` become `q_add(v, v)`, each through `good()`. `held_of` and the other `held_t` constructors copy `sent` (`False` at range ends). `loose()` halves: `q_to_double(q.alpha) / 2` when `q.sent`; `im` stays 0 and `pair` stays `q.lift != 0`, as Python's $u$ key of a lifted place's complex $\sigma$. The ident adds `buf_bool(sent)` after the lift of each held entry; `new_group()` sets `g.tau_lift[m] = 2 if sent else lift != 0` and counts `g.tlift += g.tau_lift[m] != 0`. In `assemble.pyx`, `lifts[filled] = group.tau_lift[c]`, `lifted = lifts.base != 0`, and kind 2 takes `np.sqrt(np.abs(ratio) / np.abs(t - z))` where kind 1 takes `np.abs(ratio)`. Rebuild with `uv sync`.

- [ ] **Step 4: Run it to verify it passes**

Run: `eval $T tests/test_core.py -k sent_off_the_axis`
Expected: PASS (16 tests).

- [ ] **Step 5: Run the core modules and the Task 1 tests**

Run: `eval $T tests/test_core.py tests/test_trapezoid.py tests/test_builtins_log.py tests/test_diagnostics.py`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/sites.pyx src/openconv/_core/sites.pxd src/openconv/_core/assemble.pyx tests/test_core.py
git commit -m "feat: the core holds a real point that the map sends off the axis"
```

### Task 3: Docs, changelog and spec changes

**Files:**
- Modify: `docs/grids.md:24-30` (DoubleExp bullet), `docs/math.md:236-238`, `docs/reference/changelog.md` (Unreleased), `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (M8e text ~165, Section 6.8 ~145, Section 6.2 "p − 2" → "p + 2", Section 3 the $r^\alpha$ row per M8d's docs fix), `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (4.2 ~154, ~623, ~831, ~1069)

- [ ] **Step 1: Write the docs**

`grids.md`: kernels 12 to 17 have a point at $r = -y$ that the map sends off the axis; within reach the plan holds it (no step bound), and a kernel with log factors or an odd sign there still raises `NotImplementedError` with the bound. Drop the 0.034/0.027 bound and $h \le 0.0067$. `math.md`: a real point that a map sends off the axis has its exponent at $\tau$ and at $\bar\tau$; beyond reach it stays in $u$, within reach W holds it as a pair factor of exponent $2\alpha$ with the smooth column $(\lvert\text{ratio}\rvert / \lvert t - \tau\rvert)^{\alpha}$. Changelog (Unreleased, symptom first): Abel-type kernels (12 to 17, Stieltjes) on DoubleExp grids with $h$ above about 0.027, and on Log grids, raised `NotImplementedError` "sends the real point ... off the axis within reach"; they now plan (Stieltjes at $h = 1/16$: 3e-6 against 2e-4 if the point stayed in $u$); log factors or an odd sign there still raise.

- [ ] **Step 2: Write the spec changes**

Non-uniform spec: the M8e text says $\alpha$ at $\tau$ and $\bar\tau$, one pair factor of exponent $2\alpha$ (spec change 1, with the measured table of this plan); Section 6.8 says M8e removed the bound except for log factors and odd signs; Section 6.2 "p − 2" reads "p + 2"; Section 3's $r^\alpha$ row says that $\alpha < 0$ at $r = 0$ takes `oc.power(alpha, at=0)` as a data factor on every grid (M8d's docs fix). Core spec: 4.2 and ~831 say a real point sent off the axis within reach is held (M8e) except with log factors, an odd sign or for a family; ~623 and ~1069 keep "stays in $u$" for range ends, with the lead of Review Focus 5.

- [ ] **Step 3: Check the docs**

Run: `PYTHONPATH=$SP/wt-m8e/src $P8 .venv/bin/mkdocs build --strict -d $SP/m8e/site 2>&1 | tail -3` and `eval $T tests/test_docs.py`
Expected: the build passes; the page tests pass.

- [ ] **Step 4: Commit**

```bash
git add docs
git commit -m "docs: real points off the axis within reach, spec changes of M8e"
```
