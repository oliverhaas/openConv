# M8f: Families at r = 0 on Grids That Start Past It, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** On grids that start within $p + 1$ steps past $r = 0$ (Uniform with `start = h/2`, Sinh and Atomic with
`t0 = h/2`), the families that a form declares at $r = 0$ hold above the first node too, as the zone fit does on grids
through 0.

**Architecture:** The interpolant fits the gap below the first node in $r$ with the families (spec 6.2). Above the
first node it takes the plain stencil, which loses about 5 digits on $r^2 \log r$ data. M8f gives the gap fit the
nodes up to $p + 1$ steps from $r = 0$, in Python (`Interpolant._classify`) and in the core (`classify`,
`classify_near` in `_core/interp.pxd`), by one bound in $r$: `Interpolant._top`, the C field `interp_t.r_top`.

**Tech Stack:** Python 3.14, numpy, Cython 3 (`src/openconv/_core`), pytest.

**Spec:** `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (Section 6.2, Section 8).

## Global Constraints

- The default order 6 gives $p = 9$; `ZONE = 1`; the gap fit keeps its 16 nodes, `FAMILY_DEGREE = 3` and `GROWTH`.
- Grids through $r = 0$, grids without families, Log and DoubleExp grids ($t(0) = -\infty$) plan as on master.
- Python and core plans agree within the noise of `tests/test_product.py` (`PLAN_NOISE`, `FIT_NOISE`).
- No comments in test files; docstrings of 3 lines or fewer; lines up to 120 characters.
- Commits need `source $SP/flint.env`; run `ty check src tests` before the push.

## Review Focus

- A gap wider than $p + 1$ steps ($\lfloor u_0 + p + 1 \rfloor < 0$, $u_0 = (t(0) - t_0)/h$): the first node keeps
  its sample and the stencil as on master (Task 1 test `test_interpolate_keeps_the_samples_above_a_wide_gap`).
- A gap where only the first node is within the zone (`GAP_DATA`, Uniform from 0.3 at $h = 1/32$: $u_0 = -9.6$):
  that node takes the fit in Python and in the core alike (existing PLAN case "data family on a gap").
- A `Mapped` grid whose inverse is not finite at $r = 0$, or Log and DoubleExp grids with families: no zone above
  the gap and no RuntimeWarning from the inverse at 0.
- Odd parity or no parity on a data grid from half a step with families: the gap fit's basis under parity decides,
  and the core follows Python.
- The first point past `r_top`: its stencil starts at node 0, and the error there stays at the stencil's level
  (the midpoint test of Task 1 holds that point).

---

### Task 1: The zone above the gap, in Python and in the core

**Files:**
- Modify: `src/openconv/interpolant.py` (class docstring, `__init__`, `_classify`)
- Modify: `src/openconv/_core/interp.pxd` (`interp_t`, `classify`, `classify_near`)
- Modify: `src/openconv/_core/interp.pyx` (`Interp.__init__`)
- Test: `tests/test_interpolate.py`, `tests/test_product.py`

**Interfaces:**
- Produces: `Interpolant._top: float`, the largest $r$ above the first node that takes the gap fit: `grid.r[k]` with
  `k = floor(u0 + degree + ZONE)` where the grid starts past 0, the form declares families and
  $u_0 = (t(0) - t_0)/h$ is finite and `k >= 0`; else `-math.inf`. C field `double r_top` of `interp_t`, set from it.

- [ ] **Step 1: Write the failing tests**

In `tests/test_interpolate.py`, add after `GRIDS`:

```python
HALF = {
    "uniform from h/2": oc.grids.Uniform(h=1 / 16, n=193, start=1 / 32),
    "sinh from h/2": oc.grids.Sinh(r0=0.5, h=1 / 32, n=125, t0=1 / 64),
    "atomic from h/2": oc.grids.Atomic(r0=0.5, h=1 / 32, n=107, t0=1 / 64),
}
```

Extend the parametrization of `test_interpolate_with_its_form_resolves_r2_log_r` with
`("uniform from h/2", 1e-9), ("sinh from h/2", 1e-10), ("atomic from h/2", 1e-10)` and take
`grid = {**GRIDS, **HALF}[name]`. Add:

```python
def test_interpolate_keeps_the_samples_above_a_wide_gap():
    grid = oc.grids.Uniform(h=1 / 16, n=193, start=0.7)
    v = np.exp(-grid.r)
    assert np.abs(oc.interpolate(v, grid, grid.r, FAMILY) - v).max() <= 4 * MACHINE
```

In `tests/test_product.py`, add next to `SINH` and `G`:

```python
SINH_HALF = oc.grids.Sinh(r0=0.5, h=1 / 64, n=365, t0=1 / 128)
G_HALF = oc.grids.Sinh(r0=0.5, h=1 / 64, n=319, t0=1 / 128)
```

and the test

```python
@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_exact_samples_give_the_e_r_chain_from_half_a_step(backend):
    kernel = Sampled(ga(SINH_HALF.r), grid=SINH_HALF, parity="even", form=FAMILY)
    conv = oc.Conv(kernel, G_HALF, parity="even", data=FAMILY, backend=backend, eps=1e-12)
    keep = G_HALF.r < 30
    assert np.abs(conv.execute(ga(G_HALF.r)) - chain(G_HALF.r))[keep].max() <= 1e-12
```

Add the KAPPA case `"families from half a step": lambda: (Sampled(ga(SINH_HALF.r), grid=SINH_HALF, parity="even",
form=FAMILY), spread(80))` and the PLAN case `"families from half a step": lambda: (that kernel, G_HALF, {"parity":
"even", "data": FAMILY}, ga(G_HALF.r))`.

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_interpolate.py tests/test_product.py -k "r2_log_r or wide_gap or half_a_step"`
Expected: the three "from h/2" cases of the interpolate test FAIL (about 5e-7 against 1e-10 on Sinh and Atomic);
the chain test FAILs on the kernel check's UserWarning "not smooth at the steps of its grid W"; the wide-gap test
passes (a guard).

- [ ] **Step 3: Implement `_top` and its use in `Interpolant._classify`**

In `__init__`, after `_gap`: `_top` as the Interfaces block says, with $t(0)$ from `grid.map.inverse` under
`np.errstate(all="ignore")`, its real part. In `_classify`, the gap takes `(r < grid.r[0]) | (r <= self._top)`.
Update the class docstring: the gap fit holds below the first node and, with families, up to `degree + ZONE`
steps from $r = 0$.

- [ ] **Step 4: Run the Python side**

Run: `OPENCONV_PURE=1 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_interpolate.py tests/test_product.py -k "r2_log_r or wide_gap or half_a_step"`
Expected: PASS.
Run: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_product.py -k "agrees_with_kappa or matches_the_python_plan"`
Expected: "families from half a step" and "data family on a gap" FAIL (the core still takes the stencil).

- [ ] **Step 5: Implement `r_top` in the core**

`interp_t` gets `double r_top` after `r_first`; `Interp.__init__` sets `I.r_top = float(interpolant._top)`;
`classify` and `classify_near` return `GAP_FIT` where `I.gap and (r < I.r_first or r <= I.r_top)`. Rebuild with
`source $SP/flint.env && uv sync` (or the worktree's build command).

- [ ] **Step 6: Run the tests**

Run: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_interpolate.py tests/test_product.py tests/test_core.py`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/openconv/interpolant.py src/openconv/_core/interp.pxd src/openconv/_core/interp.pyx tests/test_interpolate.py tests/test_product.py
git commit -m "fix: families at r = 0 hold above the first node of grids that start past it"
```

### Task 2: Docs and spec

**Files:**
- Modify: `docs/grids.md` (the paragraph "Below the first node $r_1$ ..."), `docs/reference/api.md`
  (`oc.interpolate`), `docs/reference/changelog.md` (the product-route entry under "Forms and chains")
- Modify: `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (6.2 "Below the first node", Section 8)

- [ ] **Step 1: Docs**

grids.md and api.md: on grids that start within $p + 1$ steps past $r = 0$, the fit of the families covers the nodes
up to $p + 1$ steps from $r = 0$ too. The changelog's product-route entry gets one sentence on it with the e^{-r}
chain from half a step (1.9e-13 against 6.6e-9 without, at $h = 1/64$).

- [ ] **Step 2: Spec**

6.2 "Below the first node": the fit also holds above the first node up to $p + 1$ steps from $r = 0$ where the form
declares families; spec change of M8f. Section 8 gets "M8f. Families above the gap" with the measured table.

- [ ] **Step 3: Check and commit**

Run: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_docs.py` (or the docs test that the repo has)
Expected: PASS.

```bash
git add docs
git commit -m "docs: families at r = 0 on grids that start past it, spec changes of M8f"
```
