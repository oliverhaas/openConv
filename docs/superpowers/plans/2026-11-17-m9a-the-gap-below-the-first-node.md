# M9a: The Gap Below the First Node, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Below the first node $r_0 > 0$ of a grid, the fit that stands in for the samples keeps its accuracy as $h$
shrinks; under parity `estimate_error` reports the error of that fit in the data, and the plan warns where the
kernel's samples on `W` do not fix the kernel below `W`'s first node.

**Architecture:** The fit below the first node (`Interpolant._gap_fit`) takes 16 nodes today, so its reach in $r$
shrinks with $h$ and its error grows (Uniform from 0.3: $5 \times 10^{-12}$ at $h = 1/32$, $7.8 \times 10^{-9}$ at
$1/64$). M9a takes the nodes up to the first $r$ where the Chebyshev ratio $\rho$ of the extrapolation to $r = 0$ falls
to `RHO = 2`, at a stride that keeps at most `MAX_FIT = 64`; the core's `fit_t` gets the stride. The coarse plans of
`estimate_error` fit the same gap alike and miss its error, which declared families make large (Uniform from 0.3 with
$\sqrt r$ data: $1.1 \times 10^{-5}$, estimated $1.5 \times 10^{-6}$). M9a adds the difference of the fit and a fit two
degrees lower on the same nodes, weighed as $C$ weighs the gap. The same pair checks the kernel below `W`'s first node.

**Tech Stack:** Python 3.14, numpy, scipy, Cython 3 (`src/openconv/_core`), pytest.

**Spec:** `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (Sections 6.2, 6.7, 8).

## Global Constraints

- Order 6 gives $p = 9$; `RHO = 2` gives the fit degree $q = 9$ by `GROWTH = 1e3`; `FIT = 16`, `MAX_FIT = 64`,
  `FAMILY_DEGREE = 3` stay.
- Grids that reach $\rho \le 2$ within 16 nodes (from `h/2`, Sinh and Atomic from `t0=h/2`, DoubleExp) keep their fit.
- Python and core plans agree within `PLAN_NOISE` of `tests/test_product.py`.
- `estimate_error` is unchanged on every plan that integrates no gap: other routes, no parity, grids from $r = 0$.
- No comments in test files; docstrings of 3 lines or fewer; lines up to 120 characters.
- Commits need `source $SP/flint.env`; run `ty check src tests` before the push.

## Spec changes

1. 6.2 "Below the first node": the fit takes the nodes up to the first $r_k$ with $\rho \le 2$ ($r_k \ge 3 r_0$ under
   parity, $9 r_0$ without), at most 64 by a stride; was the first 16 nodes.
2. 6.2 "Check": also below the first node of `W`, the fit against the fit two degrees lower on the same nodes.
3. 6.7: under parity on a data grid from $r_0 > 0$, `estimate_error` takes the larger of its Richardson error and the
   gap part of $C$ with the difference of those two fits; `summary` names both fits below a first node.
4. Section 8: an M9a entry with the measured table.

## Review Focus

- `f` of shape `(n, m)` and complex `f` in `estimate_error` with a gap: the gap term per column (Task 2 test).
- A result form ($1/R$ at the outputs) and data factors at the gap's points: the gap term carries both, as $C$ does.
- Odd parity: `Folded.of` with sign $-1$ and the odd fit (`Interpolant.parity = -1`).
- `n - 1` not divisible by 4: `fine` is the plan on the first `m` nodes, and the outputs index that plan.
- A grid that ends before $\rho \le 2$: the fit takes nodes to the last one, $q$ from `GROWTH`, at least the fit's
  minimum count `_size(...)`.

---

### Task 1: The fit below the first node keeps its reach, in Python and in the core

**Files:**
- Modify: `src/openconv/interpolant.py` (`RHO`, class docstring, `_gap_fit`)
- Modify: `src/openconv/_core/interp.pxd` (`fit_t`), `src/openconv/_core/interp.pyx` (`set_fit`),
  `src/openconv/_core/product.pyx` (`data_row` and its caller)
- Test: `tests/test_interpolate.py`, `tests/test_product.py`

**Interfaces:**
- Produces: `interpolant.RHO = 2.0`; `Interpolant._gap.nodes == np.arange(0, end + 1, s)[:MAX_FIT]`, equally spaced;
  C field `Py_ssize_t stride` of `fit_t` (1 for zone fits).

- [ ] **Step 1: Write the failing tests**

`tests/test_interpolate.py`:

```python
@pytest.mark.parametrize("h", [1 / 32, 1 / 64, 1 / 128])
def test_interpolate_below_the_first_node_holds_as_the_step_shrinks(h):
    grid = oc.grids.Uniform(h=h, n=round(6 / h), start=0.3)
    x = np.linspace(0.01, 0.29, 15)
    assert np.abs(oc.interpolate(np.exp(-grid.r), grid, x) - np.exp(-x)).max() < 1e-6
```

`tests/test_product.py`, after `PLAN_CASES`:

```python
@pytest.mark.parametrize("h", [1 / 64, 1 / 128])
def test_product_route_below_the_first_node_holds_as_the_step_shrinks(monkeypatch, h):
    data = oc.grids.Uniform(h=h, n=round(6.4 / h) + 1, start=0.3)
    kernel = Sampled(np.exp(-(GAP_W.r**2)), grid=GAP_W, parity="even")
    near = data.r < 4
    for conv in plans(monkeypatch, kernel, data, parity="even"):
        got = conv.execute(np.exp(-(data.r**2)))
        assert np.abs(got - np.sqrt(np.pi / 2) * np.exp(-(data.r**2) / 2))[near].max() < 1e-10
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_interpolate.py tests/test_product.py -k "shrinks"`
Expected: FAIL (master: interpolate 1.6e-4 at $h = 1/32$, the product route 7.8e-9 at $1/64$).

- [ ] **Step 3: Implement `_gap_fit` in Python**

```
m0 = self._size(self._unknowns(p, FAMILY_DEGREE), "below the first node")
rho(k): x = 1 + 2 r0 / (r_k - r0), under parity 1 + 2 r0^2 / (r_k^2 - r0^2); rho = x + sqrt(x^2 - 1)
end = the smallest k >= m0 - 1 with rho(k) <= RHO, else n - 1
s = ceil(end / (MAX_FIT - 1)); where end // s + 1 < m0: s = max(1, end // (m0 - 1))
nodes = arange(0, end + 1, s)[:MAX_FIT]; q = min(p, int(log(GROWTH) / log(rho(nodes[-1])))) where rho > 1, else p
```

Scale and family degree as on master, from `r[nodes]`.

- [ ] **Step 4: Run the tests**

Run: the command of Step 2. Expected: interpolate PASS; the product route PASS in Python and at $h = 1/64$ in the
core, FAIL at $1/128$ in the core (it reads the nodes as `first .. first + m - 1`).

- [ ] **Step 5: Implement the stride in the core**

`fit_t` gets `Py_ssize_t stride` after `first`; `set_fit` sets it from `fit.nodes[1] - fit.nodes[0]` (1 for one node)
and raises `ValueError` where the nodes are not equally spaced; `data_row` returns the stride through a
`Py_ssize_t *stride` argument (1 for a stencil), and its caller writes column `first + c * stride`. The kernel's
`gap_qv` already reads `values[fit.nodes]`. Rebuild with the worktree's build command.

- [ ] **Step 6: Run the tests**

Run: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_interpolate.py tests/test_product.py tests/test_core.py`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/openconv/interpolant.py src/openconv/_core tests/test_interpolate.py tests/test_product.py
git commit -m "fix: the fit below the first node keeps its reach in r as the step shrinks"
```

### Task 2: estimate_error holds the fit of the data below the first node

**Files:**
- Modify: `src/openconv/interpolant.py` (`below`, `extrapolation`)
- Modify: `src/openconv/product.py` (`_gap_radii`, `_gap_weights`, `Gap`, `Product.gap`, `_Assembly._exact`, `plan`)
- Modify: `src/openconv/plan.py` (`_plan`, `_plan_product`, `estimate_error`)
- Test: `tests/test_product.py`

**Interfaces:**
- Consumes: Task 1's `_gap_fit`.
- Produces: `Interpolant.below -> Fit | None` (property); `Interpolant.extrapolation(r: np.ndarray) ->
  tuple[np.ndarray, np.ndarray]`, dense rows `(r.size, nodes)` of the fit and of the fit of degree `max(q - 2, 0)`
  and family degree `max(fd - 1, 0)` on the same nodes (`None` below → `ValueError`); `product.Gap.error(f, outputs)
  -> np.ndarray`, $|(\text{gap part of } C \text{ with the difference}) f|$ at those outputs, shape `(k,)` or `(k, m)`;
  `Product.gap: Gap | None`; `Conv._gap`.

- [ ] **Step 1: Write the failing test**

```python
def test_estimate_error_holds_the_fit_below_the_first_node():
    data = oc.grids.Uniform(h=1 / 32, n=201, start=0.3)
    kernel = Sampled(np.exp(-(GAP_W.r**2)), grid=GAP_W, parity="even")
    conv = oc.Conv(kernel, data, parity="even", data=oc.Form(extra=[oc.power(0.5, at=0)]))
    f = np.sqrt(data.r) * np.exp(-(data.r**2))
    got, estimate = conv.execute(f), conv.estimate_error(f)
    for k in range(0, 112, 12):
        y = data.r[k]
        pieces = ((-np.inf, 0.0), (0.0, y), (y, np.inf))
        exact = sum(
            integrate.quad(lambda r: np.exp(-((y - r) ** 2) - r**2) * np.sqrt(abs(r)), a, b, epsabs=0, epsrel=1e-13)[0]
            for a, b in pieces
        )
        assert estimate.error[k // 4] >= abs(got[k] - exact)
    both = conv.estimate_error(np.stack([f, 2 * f], axis=1))
    assert np.array_equal(both.error[:, 0], estimate.error)
    assert np.allclose(both.error[:, 1], 2 * estimate.error)
    assert np.array_equal(pickle.loads(pickle.dumps(conv)).estimate_error(f).error, estimate.error)
    assert "data below the first node" in conv.summary()
```

- [ ] **Step 2: Run it to see it fail**

Run: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_product.py -k "holds_the_fit"`
Expected: FAIL at the first assert (the probe: true error $1.1 \times 10^{-5}$, Richardson $1.5 \times 10^{-6}$).

- [ ] **Step 3: Implement**

- `_gap_radii(r0, rule)`: `np.where(lower < 1 / 2, r0 * lower, r0 - r0 * upper)`, the points of `_exact`'s gap block;
  `_gap_weights(folded, grid, r0, rule, tau, y)`: `r0 * dw * folded.of(base + r0 * upper, y[:, None] + radii)` with
  `base` as in `_exact`. `_Assembly._exact` takes both, with the same arithmetic.
- `Gap` (dataclass): `folded`, `grid`, `rule`, `tau`, `y`, `nodes`, `difference` (`(fit - lower)` rows at the radii
  times `_factor(data, radii)[:, None]`), `scale`. `error` weighs `difference @ f[nodes]` with `_gap_weights` at the
  outputs, times `scale` at the outputs, in absolute value.
- `plan`: a `Gap` and the line `data below the first node, r < {r0:.6g}: a fit on {k} nodes to r = {r_last:.6g},
  {even|odd} polynomial of degree {2q|2q + 1}[, each family times degree {fd}]; estimate_error adds its error` where
  the sign is not None and `r[0] > 0`; else `gap=None`.
- `Conv._plan` sets `self._gap = None`; `_plan_product` sets `found.gap`; `estimate_error` takes
  `np.maximum(error, fine._gap.error(f[:m], np.arange(0, m, 4)))` where `fine._gap` is not None, and its docstring
  says so.

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_product.py tests/test_interpolate.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/interpolant.py src/openconv/product.py src/openconv/plan.py tests/test_product.py
git commit -m "feat: estimate_error holds the fit of the data below the first node under parity"
```

### Task 3: The kernel below the first node of its grid

**Files:**
- Modify: `src/openconv/product.py` (`GAP_POINTS`, `Kappa.below`, `plan`)
- Test: `tests/test_product.py`

**Interfaces:**
- Consumes: `Interpolant.below`, `Interpolant.extrapolation` (Task 2).
- Produces: `GAP_POINTS = 32`; `Kappa.below() -> str | None`, the warning where `W` starts past 0 and the fit and the
  lower fit at $x = w_0 (k + 1/2) / 32$, $k < 32$, differ by more than `eps * max|v| + 16 * MACHINE * (L + L') *
  max|v[nodes]|` ($L$, $L'$ the largest row sums of the two fits there); `plan` adds it to the messages and the line
  `kernel below the first node of W, x < {w0:.6g}: a fit on {k} nodes ..., check passed|warned`.

- [ ] **Step 1: Write the failing test**

```python
def test_plan_warns_where_the_samples_do_not_fix_the_kernel_below_its_first_node():
    own = oc.grids.Uniform(h=1 / 32, n=129, start=0.3)
    kernel = Sampled(np.exp(-((own.r / 0.25) ** 2)), grid=own, parity="even")
    data = oc.grids.Uniform(h=1 / 32, n=129, start=0.0)
    with pytest.warns(UserWarning, match="below the first node of its grid W"):
        conv = oc.Conv(kernel, data, parity="even")
    assert "kernel below the first node of W" in conv.summary()
```

The existing plans on `W` from half a step (`HALF`) and on Log and DoubleExp `W` run under `error::UserWarning` and
must stay silent.

- [ ] **Step 2: Run it to see it fail**

Run: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_product.py -k "fix_the_kernel"`
Expected: FAIL with "DID NOT WARN".

- [ ] **Step 3: Implement `Kappa.below` and the plan's message and line**

The warning: `the samples of the Sampled kernel do not fix it below the first node of its grid W, at x < {w0:.6g}:
there a fit two degrees lower differs by {d:.2g} times the largest sample, more than eps. Causes: W starts too far
from x = 0 for the kernel's variation there, or a family at x = 0 that the form does not declare`.

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_product.py tests/test_sampled.py tests/test_chains.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/product.py tests/test_product.py
git commit -m "feat: the plan checks the kernel below the first node of its grid W"
```

### Task 4: Docs and spec

**Files:**
- Modify: `docs/grids.md` (the paragraph "Below the first node $r_1$ ..."), `docs/declaring-kernels.md` (samples on a
  grid of their own), `docs/reference/api.md` (`oc.interpolate`, `estimate_error`), `docs/reference/changelog.md`
- Modify: `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (6.2, 6.7, 8)

- [ ] **Step 1: Docs**

grids.md: under parity a data grid from $r_0 > 0$ takes the data on $[0, r_0]$ from the fit on the nodes up to about
$3 r_0$; with declared families that fit has little to go on (Uniform from 0.3, $\sqrt r\, e^{-r^2}$:
$1.1 \times 10^{-5}$), and `estimate_error` reports its error; a grid from 0 or from half a step has none.
declaring-kernels.md: a `W` that starts past $x = 0$ takes the kernel there from the same fit, and the plan warns where
the samples do not fix it. api.md: `oc.interpolate` below the first node takes nodes up to about $9 r_0$, at most 64.
Changelog: one entry, symptom first.

- [ ] **Step 2: Spec**

The four spec changes above, each marked "Spec change of M9a", and the M9a entry in Section 8 with the table of
Task 1 and Task 2 numbers (before and after).

- [ ] **Step 3: Check and commit**

Run: `.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_docs.py` and the strict mkdocs build.
Expected: PASS.

```bash
git add docs
git commit -m "docs: the fit below the first node, spec changes of M9a"
```
