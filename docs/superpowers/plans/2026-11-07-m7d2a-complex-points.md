# M7d2a: Complex Points beyond the Range in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complex points run in the core: in T, the kernel and data factors at complex points (dense and FMM) and the complex offsets of the Toeplitz form; in C, the pairs of complex points that lie beyond the range of a Uniform grid (the first half of M7d2, design Section 9).

**Architecture:** A complex point becomes a table factor with a second table row, its imaginary part; the factor takes `hypot(d, im)` as its size in a branch that real points never enter, so real plans stay bit for bit. The shared FMM takes the NumPy test of `Shared.clear` once per chunk where an offset is complex. The sites key a point by its place and its lift, as Python does; a lifted group beyond the range joins the outer places of a range end, and the rows carry the imaginary parts of the loose points.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 6.1, 6.4, 7 and 9. Behavior reference: `src/openconv/trapezoid.py` (`Sites.positions`, `Sites.term`, `Sites.correct`, `Sites.layout`, `steep`, `steep_reach`, `end_reach`, `bends`, `linear`, `weight_class`, `Group`), `src/openconv/weights/problem.py` (`Factor.canon`, `Problem.kind`, `Problem.logged`, `Problem.product`, `merge`, `check_convergent`), `src/openconv/weights/tables.py` (`folds`, `far_points`), `src/openconv/kernels/terms.py` (`Power.__call__`, `Power.of`), `src/openconv/backends/fmm.py` (`Shared.clear`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `d284ec7` (M7d1), 2026-11-06:
- `Power.of` takes `size = np.abs(d)` at a complex `d = r - sigma`; `Power.__call__` rejects an odd factor at a complex point, so odd and complex never meet. A complex point stands for itself and its conjugate in the sites only; its value is `|r - sigma|^alpha (log |r - sigma|)^logs`.
- `kernel.affine` raises `Fallback("a complex point")` at about line 403 and `Kern.term` at about line 363; `fmm.setup` raises `Fallback("a complex offset of the Toeplitz form")` where the shared form has a complex offset; `dense.pyx` has no complex check. `sites.analyse` raises "a complex point" before "a far point" for every located point (about line 2833).
- `Shared.clear(level, a, b)` builds `s = np.linspace(-1, 1, SAMPLES) * w - ((b - a) * w)[:, None]` and keeps a pair where `bernstein((s + u) / (w / 2)).min(1) >= RHO` for every offset `u`; the C `shared_clear` takes real offsets and is bit for bit this test for them.
- Pairs beyond the range on `U(h=1/64, n=24 or 60, start=0.5/64)`, orders 2 and 6, both output shifts: the Python sites hold no far point and no pair inside the range; every lifted factor has unit 1; the lifts of 0.02 to 0.05 have denominators $2^{48}$ to $2^{53}$, a lift of $10^{-9}$ a denominator near $2^{76}$, which Python plans; the classes are "per site, Euler-Maclaurin" with "universal" or "table in n". 80 data points below the range (4 exponents, 4 places, 5 lifts) give only the kinds "outside" and "universal" and never the class "folded". At $n = 60$ the data point `0.4 + 0.01j` of "12+pair" lies inside the range (M7d2b); at $n = 24$ beyond it.
- `Factor.canon` appends the nested tuple `("lift", str(lift))` after the unit, where `str(lift)` is `str(Fraction(abs(im) / h))`, so a lift past $2^{62}$ in either part is printed exactly.
- `weight_class` takes, in order: families "mixed", rows "table in n", `tables.folds` "folded", a lift in `(*problem.product, *problem.lifted)` "per site, Euler-Maclaurin", then "universal" and the denominators.
- Python `rule()` with an empty cache: "1+below" and "1+above-log" under 0.5 s, "6+beyond" 2.5 to 4.2 s, "12+beyond" and "12+pair" 43 to 81 s.
- In-range pairs (anchors and hosts, `Problem.lifted`, `Earlier.lifted`) and complex points on mapped grids are M7d2b; they keep `Fallback("a complex point")` here.

Tests and scripts run throttled and in a memory cap. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-07-m7d2a-complex-points
```

`P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. Rebuild with `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble"`, never while a pytest runs in the tree, and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`. The weights cache in `~/.cache/openconv` is full; tests and probes set `OPENCONV_CACHE_DIR` to a folder of their own.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan; table factor and general curve as in the M7d1 plan. Pair: a complex point with its conjugate. Lift: `|im| / h`, the steps of a pair off the axis. Lifted group: the sites of one output at one (place, lift) with a lift above 0. Beyond the range: a place outside `[lo, hi]` of the term.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks. Callables, the NumPy test of the FMM and the point tables are called on whole arrays: once per block or chunk, never per entry.
- Real plans stay bit for bit: every path a real point takes computes what it computed on `d284ec7`.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- Upper limits: imaginary rows count with the table factors against `MAX_TERM_FACTORS`; general curves against `MAX_CURVES`.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7d2a-complex-points` from an up-to-date master (after M7d1), commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **Lifts whose `Fraction` passes 64 bits** (Task 3): a lift of $6.4 \times 10^{-8}$ (denominator near $2^{76}$) and a lift of 64 (an integer). Expected: the canon of the Python planner, byte for byte. Test: the rows "1+below-tiny" and "1+below-high" of `test_the_core_finds_the_sites_of_pairs_beyond_the_range`.
2. **A complex point that is real at every output** (Task 1): `np.emath.sqrt` with support `r > y`, complex only at the probes below the grid. Expected: the real path, and the plan in the core. Test: `test_a_point_complex_off_the_outputs_plans_in_the_core`.
3. **Real and complex offsets in one Toeplitz form** (Task 2). Expected: the groups and pairs of the Python FMM. Test: the row "mixed-offsets" of `test_the_core_fmm_shares_complex_offsets_as_the_python_fmm`.
4. **A pair beyond the range with logs, held and loose at once** (Tasks 3 and 4): "1+above-log". Expected: the corrections of the Python plan within $10^{-12}$ of each row's largest. Test: its rows in `test_the_core_plans_agree_with_the_python_plans`.
5. **A pair within the range, and a pair on a mapped grid** (Tasks 3 and 4). Expected: `Fallback("a complex point")`, and the Python plan. Test: `test_a_pair_within_the_range_leaves_the_core` and the rows of `MAPPED_FALLBACKS`.

**Spec changes for review:** Sections 6.1, 6.4, 7, a new 8.13 and 9, as Task 5, Step 2 lists them.

---

### Task 1: Kernels at complex points

**Files:**
- Modify: `src/openconv/_core/kernel.pxd` (`factor_t`), `src/openconv/_core/kernel.pyx` (`factor`, `wide`, `multiply`, `kern_outer`, `Kern.term`, `affine`, `describe`), `src/openconv/_core/kernel.pyi`
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: `factor_t.itable`, the table row of the imaginary part of a factor's point, or -1 for a real point; `affine(power, y) -> tuple[tuple[float, float] | None, bool]`, the fit and whether the point is complex at some y; a table of `K.ntable` rows, the real parts of the table factors first, then one imaginary row per complex factor; `kern_outer` reads both.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, after `NOT_AFFINE`:

```python
COMPLEX_KERNELS = {
    "pair": lambda: oc.Kernel(oc.Term(lambda _y, r: 1 + r * r, oc.power(-0.5, at=lambda y: y + 0.3j))),
    "pair-log": lambda: oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y + 0.2j, logs=1))),
    "pair-curved": lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y * y + 0.1j))),
    "emath": lambda: oc.Kernel(oc.Term(1.0, oc.power(0.5, at=np.emath.sqrt)), support="r > y"),
}
```

- Add `*COMPLEX_KERNELS` to the names of `test_the_core_kernel_agrees_with_numpy` (it reads `{**KERNELS, **USER, **NOT_AFFINE}`; add `COMPLEX_KERNELS` there).
- Generalize `curved_points(name)` to read `{**NOT_AFFINE, **COMPLEX_KERNELS}[name]`, and run `test_the_core_dense_matrix_of_points_not_affine_in_y_is_the_python_one` and `test_the_core_fmm_takes_the_pairs_of_points_not_affine_in_y` over `[*NOT_AFFINE, *COMPLEX_KERNELS]`.
- Add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["pair", "pair-log", "pair-curved"])
def test_a_complex_point_takes_a_table_and_a_general_curve(name):
    kern = describe(Sites(COMPLEX_KERNELS[name](), CURVED_GRID, order=0))
    assert len(kern.general) == 1
    assert kern.curves() == []


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize("grid", ["sinh", "uniform"])
def test_a_point_complex_off_the_outputs_plans_in_the_core(monkeypatch, grid, backend):
    at = {**MAPPED_GRIDS, "uniform": CURVED_GRID}[grid]
    kernel = COMPLEX_KERNELS["emath"]()
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, at, order=0, backend=backend)
    conv = oc.Conv(kernel, at, order=0, backend=backend)
    assert planner(conv) == "planner: core"
    f = np.exp(-(at.r**2))
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())
```

- Delete `test_a_complex_point_leaves_the_core`.

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_core.py -k "agrees_with_numpy or not_affine or table_and_a_general_curve or complex_off_the_outputs"`
Expected: the new rows FAIL with `Fallback: a complex point`; the old rows pass.

- [ ] **Step 3: Implement**

- `factor_t` gains `int itable`. `factor(f, d, im)`, `wide(K, c, t, point, ipoint)` and `multiply(f, point, im, n, t, row, low)` take the imaginary part. Where `im != 0.0`, the size is `hypot(d, im)`: the magnitude, the logs and the zero rule of `factor` on that size, in a loop of its own that `multiply` enters first; where `im == 0.0`, the code of `d284ec7` runs unchanged.
- `kern_outer` fills `ipoint[f]` from `points[(itable * pairs + q) * rows + i]` where `itable >= 0`, else 0.0.
- `affine(power, y)` returns `(None, True)` where a point is complex at some y, `(None, False)` where the probe call raises (M7d1), else `(fit, False)`. `describe` gives a complex factor a table row and an imaginary row; the curve of a non-polynomial complex factor goes to `general`, as for every table factor. `len(tables) + imaginary rows > MAX_TERM_FACTORS` raises `Fallback`.
- `Kern.term` writes `x[f] = real` and `x[itable] = imag` from one `power.point` call per table factor and block. A point complex at a block where `describe` found it real raises `Fallback("a complex point")`: `describe` saw every output.

- [ ] **Step 4: Run them to see them pass**

Run: the command of Step 2.
Expected: PASS. Then `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "dense or fmm or kernel"`: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/kernel.pxd src/openconv/_core/kernel.pyx src/openconv/_core/kernel.pyi tests/test_core.py docs/superpowers/plans/2026-11-07-m7d2a-complex-points.md
git commit -m "feat: evaluate kernels at complex points in the core"
```

### Task 2: Complex offsets of the Toeplitz form

**Files:**
- Modify: `src/openconv/backends/fmm.py` (`Shared.clear`), `src/openconv/_core/fmm.pyx` (`setup`, `admit_shared`, `shared_batch`), `src/openconv/_core/fmm.pyi`
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: the complex table factors of Task 1.
- Produces: `backends.fmm.shared_clear(offsets: Sequence[complex], w: float, d: np.ndarray) -> np.ndarray` (bool, one per lag `d = b - a`), which `Shared.clear` calls; `shared_batch(..., cleared: const uint8_t[::1])`, which takes `cleared` in place of the C test where it is not empty.

- [ ] **Step 1: Write the failing test**

```python
COMPLEX_OFFSETS = {
    "lorentzian-0.3": lambda: K.lorentzian(0.3),
    "lorentzian-1e-3": lambda: K.lorentzian(1e-3),
    "soft-coulomb": lambda: K.soft_coulomb(0.5),
    "mixed-offsets": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y + 0.3j)),
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y)),
        difference=True,
    ),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", COMPLEX_OFFSETS)
def test_the_core_fmm_shares_complex_offsets_as_the_python_fmm(name):
    sites = Sites(COMPLEX_OFFSETS[name](), CURVED_GRID, order=0)
    rule = sites.rule()
    python, far, near = python_fmm_pairs(rule.points, FMM_EPS)
    backend = core.CoreFMM(describe(sites), rule.points, FMM_EPS)
    assert backend.shared
    assert python.shared
    assert [len(group["d"]) for level in backend.far for group in level] == [
        len(groups) for level in python.groups for groups in level
    ]
    assert core_fmm_pairs(backend) == (far, near)
    meets_criterion_4(sites, rule, data(CURVED_GRID.n))
```

- [ ] **Step 2: Run it to see it fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_core.py -k complex_offsets`
Expected: FAIL with `Fallback: a complex offset of the Toeplitz form`. If a row's Python sites raise at order 0, ledger it and drop the row.

- [ ] **Step 3: Implement**

Factor `shared_clear` out of `Shared.clear` with `d = b - a`, the body unchanged. `admit_shared` computes `cleared = shared_clear(form.offsets, w, d[k]).view(np.uint8)` per chunk where any offset has an imaginary part, else passes an empty array; `shared_batch` reads `cleared[p]` in place of `shared_clear(count, offsets, lin, d, w)`. Remove the Fallback of `setup`.

- [ ] **Step 4: Run it to see it pass**

Run: the command of Step 2, then `-k "fmm"` of `tests/test_core.py` and `tests/test_fmm.py` under `P4 -n 4`.
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/backends/fmm.py src/openconv/_core/fmm.pyx src/openconv/_core/fmm.pyi tests/test_core.py
git commit -m "feat: share the complex offsets of a Toeplitz form in the core FMM"
```

### Task 3: Sites of pairs beyond the range

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (the structs `fac_t`, `place_t`, `held_t`, `loose_t`; `CLASSES`; `analyse`, `positions`, `grouped`, `term`, `correct`, `layout`, `steep`, `steep_reach`, `linear`, `bends`, `merge` with the kind of its problem at about line 1333, `logged_taus`, `write_factor`, `keep`, `new_group`, `Analysis`; a new `end_reach`), `src/openconv/_core/sites.pxd` (`group_t`), `src/openconv/_core/sites.pyi`, `src/openconv/_core/keys.pxd` (`buf_dyadic`), `src/openconv/_core/assemble.pyx` (a Fallback until Task 4)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: nothing of Tasks 1 and 2.
- Produces: `place_t.lift`, `fac_t.lift`, `held_t.lift` (double, 0.0 for a real point) and `loose_t.sigma_im`; `group_t.loose_pair` (one flag per loose column) and `group_t.imag` (their count); rows of `width = 4 + held + nlogged + nloose + imag`, the imaginary parts of the loose pairs after the real columns; `CLASSES[4] == "per site, Euler-Maclaurin"`; `Analysis.imag(g: int) -> np.ndarray` of shape `(count, imag)`; `assemble` raises `Fallback("a complex point")` on a group with `imag > 0` until Task 4.

- [ ] **Step 1: Write the failing tests**

After `DATA` in `tests/test_core.py`, and add `OUTER_PAIRS` to the dicts that `case()` reads:

```python
OUTER_PAIRS = {
    "1+below": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-2, at=-3 / 64 + 0.02j))}),
    "1+below-far": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-2, at=-0.5 + 0.02j))}),
    "1+below-tiny": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-2, at=-3 / 64 + 1e-9j))}),
    "1+below-high": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-1, at=-3 / 64 + 1.0j))}),
    "1+above-log": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-1, at=0.97 + 0.03j, logs=1))}),
    "6+beyond": (K.running_integral, {"data": oc.Form(oc.power(-1, at=1.0 + 0.01j))}),
    "12+beyond": (K.abel, {"data": oc.Form(oc.power(-1, at=1.05 + 0.05j))}),
    "12+pair": (K.abel, {"data": oc.Form(oc.power(-2, at=0.4 + 0.01j))}),
    "user-beyond": (
        lambda: oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y + 1.5 + 0.05j)), support="r > y"),
        {},
    ),
}
OUTER_SITES = [
    (name, order, theta, n)
    for name in OUTER_PAIRS
    for order, theta in ((2, 0.0), (6, 0.0), (6, 0.5))
    for n in (24, 60)
    if not (name == "12+pair" and n == 60)
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "order", "theta", "n"), OUTER_SITES)
def test_the_core_finds_the_sites_of_pairs_beyond_the_range(name, order, theta, n):
    same_sites(python_sites(name, order, 0.5, theta, n))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["2", "pair-log"])
@pytest.mark.parametrize("order", [0, 6])
def test_a_pair_within_the_range_leaves_the_core(name, order):
    kernel = {"2": lambda: K.lorentzian(0.3), "pair-log": COMPLEX_KERNELS["pair-log"]}[name]()
    with pytest.raises(Fallback, match="a complex point"):
        core.CoreSites(kernel, U(h=1 / 64, n=24, start=0.5 / 64), order=order).rule()
```

Probe "user-beyond" and the two new data rows with `Sites(...)` first; where Python raises or holds no pair, ledger it and drop the row.

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "pairs_beyond_the_range or pair_within_the_range"`
Expected: every row of the sites test FAILS with `Fallback: a complex point`; the in-range test passes.

- [ ] **Step 3: Implement the points and groups**

- `analyse` checks "a far point" first, then, on a mapped grid, "a complex point", and passes `sigma_im` and `tau_im`, `np.imag` of the located arrays, as two more `(points, outputs)` tables.
- `positions` takes `lift = fabs(tau_im) / h`; a lift that is not finite fails with "a far point"; the snap to `known[0]` applies only where `sigma_im` is 0, as `sigma.item(i) == self.y.item(i)` holds only for a real sigma.
- `grouped` keys on (x, lift) and puts the real groups first (`P.nreal`), then the lifted ones, each part in Python's order. The loops of `term` that place real points (converges and vanishes, left, places, the nodes of order 0) read the real groups only.
- A lifted group with `lo <= x <= hi` fails with "a complex point" (M7d2b). The others go, in Python's order, after the real outer places into `outer`, as `lifted` does in `Sites.correct`.
- `linear` and `bends` are false for a lifted place. `steep` takes `hypot(q_to_double(q.x - place.x), lift) < steep_reach(...)` for a lifted place, where `steep_reach` uses `alpha / 2` and a C `end_reach(k, eps) = pow(pow(10.0, max(0, k - 5)) / eps, 1.0 / (k + 1))`. A lifted outer point in a stencil that no range end holds fails with "a complex point", where Python's `layout` raises `NotImplementedError`.
- `merge` keys and sorts on (at, lift); `logged_taus` matches (x, lift); `kind` adds `alone`, as `Problem.kind`; the convergence check skips lifted factors, as `check_convergent` does.

- [ ] **Step 4: Implement the keys and records**

- `buf_dyadic(buf_t *b, double x)` in `keys.pxd` prints `str(Fraction(x))` for every finite `x >= 0`: with `x = m 2^e`, `m` odd, print `m 2^e` for `e >= 0`, else `m`, `/` and `2^-e`. The powers of 2 are decimal digit arrays, doubled `|e|` times (at most 1074, 324 digits); `m` is at most $2^{53}$.
- `write_factor` writes a fifth element, the tuple `("lift", buf_dyadic(lift))`, for a lifted factor, after the unit where the unit is not 1.
- `keep` sets `nfar = 0` where a lifted factor is among the outside or product factors (`tables.far_points` returns `()` there). The group ident adds the lift flags of the held, logged and loose columns; the row writes `sigma_im` of each loose pair after the real columns.
- `new_group` follows `weight_class`: families 3, rows 0, a BOUNDARY problem with a lifted product and no rows fails with "a complex point" (`tables.folds`, M7d2b), a lift among the product factors 4, then the classes of `d284ec7`. `CLASSES` gains `"per site, Euler-Maclaurin"`.
- `assemble` raises `Fallback("a complex point")` on a group with `imag > 0`; `Analysis.imag(g)` returns those columns.

- [ ] **Step 5: Run the tests to see them pass**

Run: the command of Step 2, then `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "sites or fallback or leaves"`.
Expected: PASS, except rows of `MAPPED_FALLBACKS` whose plans hold a far point and a complex point: they now name "a far point". Update those rows and ledger the list.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/sites.pyx src/openconv/_core/sites.pxd src/openconv/_core/sites.pyi src/openconv/_core/keys.pxd src/openconv/_core/assemble.pyx tests/test_core.py
git commit -m "feat: find the sites of pairs beyond the range in the core"
```

### Task 4: Assembly of pairs beyond the range

**Files:**
- Modify: `src/openconv/_core/assemble.pyx` (`assemble_group`, `assemble`), `src/openconv/_core/sites.pxd` (if a field moves)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `group_t.loose_pair`, `group_t.imag` and the rows of Task 3; the complex table factors of Task 1.
- Produces: corrections and classes of the Python planner for plans with pairs beyond the range on Uniform grids.

- [ ] **Step 1: Write the failing tests**

```python
OUTER_PLANS = [
    (name, order, 0.5, theta, n)
    for name in ("1+below", "1+below-far", "1+below-tiny", "1+below-high", "1+above-log", "user-beyond")
    for order, theta in ((2, 0.0), (6, 0.5))
    for n in (24, 60)
]
OUTER_PLANS += [("6+beyond", 6, 0.5, 0.0, 24)]
SLOW_OUTER = [
    pytest.param(name, 6, 0.5, theta, 24, marks=pytest.mark.slow)
    for name in ("6+beyond", "12+beyond", "12+pair")
    for theta in (0.0, 0.5)
    if (name, theta) != ("6+beyond", 0.0)
]
```

- Add `OUTER_PLANS + SLOW_OUTER` to the parameters of `test_the_core_plans_agree_with_the_python_plans`.
- Add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize("name", ["1+below", "1+above-log", "user-beyond"])
def test_a_plan_with_a_pair_beyond_the_range_plans_in_the_core(monkeypatch, name, backend):
    kernel, forms = case(name)
    grid = U(h=1 / 64, n=60, start=0.5 / 64)
    options: dict[str, Any] = {"order": 6, "backend": backend, **forms}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, grid, **options)
    conv = oc.Conv(kernel, grid, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(grid.r**2))[:, None] * np.array([1, 1j, 2])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["1+below", "6+beyond"])
def test_the_core_classes_pairs_beyond_the_range_as_python(name):
    kernel, forms = case(name)
    args = (kernel, U(h=1 / 64, n=24, start=0.5 / 64))
    python = Sites(*args, order=6, **forms)
    python.rule()
    sites = core.CoreSites(*args, order=6, **forms)
    sites.rule()
    assert sites.classes() == python.classes()
```

Adapt the `Conv` arguments to the data form as `test_a_plan_on_a_mapped_grid_plans_in_the_core` and the data tests pass them.

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "agree_with_the_python_plans and (below or above or beyond or pair) or pair_beyond_the_range or classes_pairs"`
Expected: FAIL with `Fallback: a complex point` from `assemble`.

- [ ] **Step 3: Implement**

Remove the Fallback of Task 3. In `assemble_group`, a loose column with its `loose_pair` flag takes `size = hypot(t - sigma, sigma_im)` from the row's imaginary column, with the magnitude and logs of a real loose column on that size; a column without the flag runs the code of `d284ec7`. Count the classes from `CLASSES[weight_class]` as before.

- [ ] **Step 4: Run them to see them pass**

Run: the command of Step 2; then the slow rows, `-m slow -k "agree_with_the_python_plans and beyond or 12+pair"` under `P4 -n 4`, and the default suite under `P6 -n 4` with a fresh `OPENCONV_CACHE_DIR`.
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/assemble.pyx src/openconv/_core/sites.pxd tests/test_core.py
git commit -m "feat: assemble the corrections of pairs beyond the range in the core"
```

### Task 5: Times and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (6.1, 6.4, 7, a new 8.13, 9), `docs/reference/changelog.md`, `docs/backends-and-accuracy.md`, `docs/reference/api.md` where they list what the core plans
- Create: a timing script in the session scratchpad (not in the repository)

- [ ] **Step 1: Time**

On a quiet machine (no suite running), interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, a fresh cache folder, warm plans: `gaussian(0.5)` with data `power(-2, at=-3 h + 0.02j)` and `running_integral()` with data `power(-1, at=1.0 + 0.01j)` on `U(h=1/n, n, start=h/2)` at order 6, $n = 2000$ and $10^4$, core against forced Python; and `execute` of T for `pair` (Task 1) and `lorentzian(0.3)` (Task 2) on the FMM at $n = 10^4$, order 0, against the Python FMM. Record the plan and execute times and the largest difference of the results.
Expected: the core plans within the M7c ratios (20 to 100 times faster); results within $10^{-14}$ of the largest.

- [ ] **Step 2: Docs**

- 6.1: a complex point is a table factor with an imaginary row; the size `hypot(d, im)` only where `im != 0`.
- 6.4: the shared FMM takes `shared_clear`, the NumPy test of `Shared.clear`, once per chunk where an offset is complex.
- 7: the rows that remain: complex points within the range and on mapped grids until M7d2b, far points until M7d3, folded kernels until M7d4.
- 8.13: the table of Step 1.
- 9: M7d2 in two plans: M7d2a (this plan), M7d2b (pairs within the range, the folded class, complex points on mapped grids).
- The changelog line, symptom first: plans with a complex point beyond the range, or a kernel at complex points at order 0 in T, took the Python planner; they now run in the core. The guide and the API page where they list the slice.

- [ ] **Step 3: Check and commit**

Run: `timeout 900 .venv/bin/ty check --python .venv src tests`, `ruff check`, `ruff format --check`, `mkdocs build --strict`, `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_package.py`.
Expected: clean, and the package tests pass.

```bash
git add docs
git commit -m "docs: record complex points beyond the range in the core"
```
