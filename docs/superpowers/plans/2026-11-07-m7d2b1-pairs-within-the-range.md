# M7d2b1: Pairs within the Range in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complex points within the range of a term run in the core on Uniform grids: their anchors, their host sites, the problems that carry them as lifted factors, and the class "folded" (the first half of M7d2b, design Section 9).

**Architecture:** A pair within the range is hosted at its anchor node, as `Sites.term` does: on the real place there, or on a new host place of rank END that the pair's rank lowers. Places carry the index of their host and the count of their pairs; `build` moves the pairs of the site and of each earlier site into the lifted factors of the problem, which the canon and the kind read as `Problem` and `Earlier` do. A C port of `tables.fall` gives the class "folded"; the records of folded and Euler-Maclaurin groups have one shape, so `assemble` stays as it is.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 7, 8 and 9. Behavior reference: `src/openconv/trapezoid.py` (`anchor`, `Place.trivial`, `Place.flat`, `Sites.output`, `Sites.term`, `Sites.correct`, `Sites.layout`, `Sites.out_of_reach`, `Sites.left_by_end`, `leavable`, `weight_class`), `src/openconv/weights/problem.py` (`Problem.kind`, `Problem.product`, `Problem.logged`, `Problem.canon`, `Earlier.canon`, `check_lifted`), `src/openconv/weights/tables.py` (`folds`, `fall`, `far_points`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `4df42db` (M7d2a), 2026-11-07:
- `Sites.term` hosts each non-trivial pair with `lo <= x <= hi` at `j = anchor(x, lo, hi) = min(max(ceil(x - 1/2), ceil(lo)), floor(hi))`: `places[j]` if a real place is there, else `self.place(i, j, [])` (rank END), appended to `places` after the real ones in creation order; the host takes `rank = min(host.rank, pair.rank)` (KERNEL 0, DATA 1, KINK 2, END 3) and `pairs += (pair,)`. The node loop skips hosts. Pairs beyond the range go to `outer` as in M7d2a. `Sites.output` adds every anchor of a lifted group with `lo < hi` and `lo <= x <= hi` to `left`.
- `Place.trivial` is `factor.trivial and not pairs`; `flat` is the place and then its pairs. A host is never END, so `layout` never passes it to `end_held` and `out_of_reach` gives it nothing; `leavable` and the split cut need `not q.pairs`. A host at an integer range end is that end: no second end place. The loose entry of a cut kernel point has `pairs=()`.
- `layout` builds `Earlier(q.factor.moved(x), s, o, lifted=moved(q.pairs, x), ...)` and `Problem(own, theta, on, before, moved(held, x), lifted=moved(place.pairs, x))`; `mine` is the place's `flat`, each earlier's `flat` and the held places; `data` skips `mine` and the cut places and reads `every` in the order of `correct`: each place of `places` followed by its pairs, then the pairs beyond the range, then the distant ones.
- `Problem.kind`: an end needs `not lifted`; with no earlier, a problem with lifted factors is "outside". `product` merges the earlier factors with their lifted ones and the outside factors. `logged` of a non-boundary problem reads own, earlier, outside, own lifted, then each earlier's lifted, the factors with logs only. The canon appends the tuple of lifted canons after `outside` where `lifted` is not empty; `Earlier.canon` appends it after `k`.
- `tables.folds`: kind "boundary", a lift in `product`, every `-s * at >= 0` with `s = -sides[0]`, `rho = hypot(-s at, lift)`, `min(rho) >= FOLD_GAP` (12) and `fall(product, rho) >= FOLD_DIGITS` (25); `fall` takes `FOLD_TERMS` (40) terms with `np.cumprod`, `np.convolve`, `math.lgamma(41)` and unit 1 (lifted factors have no rows). `far_points` returns `()` for every problem with a lift, so groups with pairs have no rows.
- Classes of the Python planner at order 6 on `U(h=1/64, n, start=h/2)`: `lorentzian(0.3)` at n = 24: 24 "per site, Euler-Maclaurin" and 46 "folded"; `lorentzian(0.01)`: 46 and 24; `gaussian(0.5)` with data `power(-2, at=0.3 + 0.02j)`: 48 and 24 (400 folded at n = 200); `abel` with data `power(-2, at=0.4 + 0.01j)`: 63 "table in n" and 26 folded at n = 64; a log pair `power(-1, at=0.6 + 0.03j, logs=1)`: "universal" at n = 24, folded from n = 64; a pair hosted on the low end (`at = 0.7/64 + 0.01j`): 24 "universal" and 24 folded. Python `rule()` with an empty cache at n = 24: 0.1 to 1.1 s for the Gaussian rows and `lorentzian(0.3)`, 2.4 to 12.5 s for `lorentzian(0.01)`, the running integral, a log pair kernel and a kernel with a kink and a pair at one place.
- Order 0 marks every lifted point far, so pairs within the range at order 0 give "a far point" (M7d3). Complex points on mapped grids keep "a complex point" (M7d2b2).

Tests and scripts run throttled and in a memory cap. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-07-m7d2b1-pairs-within-the-range
```

`P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. Rebuild with `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble"`, never while a pytest runs in the tree, and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`. The weights cache in `~/.cache/openconv` is full; tests and probes set `OPENCONV_CACHE_DIR` to a folder of their own.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan; pair, lift, lifted group and beyond the range as in the M7d2a plan. Within the range: a place in `[lo, hi]` of the term. Anchor: the node `anchor(x, lo, hi)`. Host: the place at an anchor, which carries the pairs anchored there; a new host is one that no real point makes.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks.
- Plans the core took on `4df42db` stay bit for bit: a place with no pairs takes every path it took there.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7d2b1-pairs-within-the-range` from `m7d2a-complex-points` (`4df42db`); it merges after M7d2a. Commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A pair hosted on a range end** (Task 1): "gauss+end-host", a data pair at `0.7/64 + 0.01j` anchored on node 0, the low end. Expected: one place at node 0 of the pair's rank, not END, with no second end place, and the sites of the Python planner. Test: its rows of `test_the_core_finds_the_sites_of_pairs_within_the_range`.
2. **A pair hosted on a real place** (Task 1): "kink+pair", a kernel with `power(-0.5, at=y)` and `power(-1, at=y + 0.2j)`, whose pair anchors on the kink at theta 0. Expected: the kink's place carries the pair, and its problem holds the kink's factor and the lifted one. Test: its rows of the sites and plans tests.
3. **Two pairs on one anchor** (Task 1): "two-pairs", data `power(-2, at=0.3 + 0.02j)` and `power(-1, at=0.3 + 0.05j)`. Expected: one host with both pairs in the order of the groups, and lifted factors merged as `check_lifted` merges them. Test: its rows of the sites and plans tests.
4. **A pair half a step between two nodes** (Task 1): `lorentzian(0.3)` at theta 0.5, where `x - 1/2` is an integer. Expected: the lower node, exactly in rationals. Test: the theta 0.5 rows of "lorentzian".
5. **A fall close to FOLD_DIGITS** (Task 2): `lorentzian(0.01)`, whose ends split between "folded" and "per site, Euler-Maclaurin". Expected: the counts of the Python planner. Test: its rows of `test_the_core_classes_pairs_within_the_range_as_python`.

**Spec changes for review:** Sections 7, a new 8.14 and 9, as Task 3, Step 2 lists them; the ruling on `fall` in 8.14.

---

### Task 1: Sites and plans of pairs within the range

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`place_t`, `earl_t`, `site_t`; `output`, `term`, `correct`, a `trivial` test of places, `kept`, `left_by_end` and the leavable test, `layout`, `build`, `write_earlier`, `write_canon`, `keep`, `new_group`, the size of `P.pl`), `src/openconv/_core/sites.pyi` if a signature changes
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: the lifted groups, `place_t.lift`, `fac_t.lift` and the rows of the loose pairs of M7d2a.
- Produces: `place_t.host` (the index in `P.pl` of the place that hosts a pair, -1 for a pair beyond the range or a trivial one) and `place_t.npairs` (the pairs a place hosts); `earl_t.lifted`, `earl_t.nlifted`, `site_t.lifted`, `site_t.nlifted` (merged `fac_t` moved to the site); a group whose BOUNDARY problem has a lifted product takes class 4 until Task 2.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, after `OUTER_PAIRS`, and add `INNER_PAIRS` to the dicts that `case()` reads:

```python
INNER_PAIRS = {
    "lorentzian": (lambda: K.lorentzian(0.3), {}),
    "lorentzian-tight": (lambda: K.lorentzian(0.01), {}),
    "ri+pair": (K.running_integral, {"data": oc.Form(oc.power(-1, at=0.5 + 0.01j))}),
    "gauss+pair": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-2, at=0.3 + 0.02j))}),
    "gauss+pair-log": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-1, at=0.6 + 0.03j, logs=1))}),
    "gauss+end-host": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-1, at=0.7 / 64 + 0.01j))}),
    "two-pairs": (
        lambda: K.gaussian(0.5),
        {"data": oc.Form(oc.power(-2, at=0.3 + 0.02j), oc.power(-1, at=0.3 + 0.05j))},
    ),
    "kink+pair": (
        lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.power(-1, at=lambda y: y + 0.2j))),
        {},
    ),
    "pair-log": (lambda: oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y + 0.2j, logs=1))), {}),
}
INNER_SITES = [
    (name, order, theta, n)
    for name in INNER_PAIRS
    for order, theta in ((2, 0.0), (6, 0.0), (6, 0.5))
    for n in (24, 60)
] + [("12+pair", order, theta, 60) for order, theta in ((2, 0.0), (6, 0.0), (6, 0.5))]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "order", "theta", "n"), INNER_SITES)
def test_the_core_finds_the_sites_of_pairs_within_the_range(name, order, theta, n):
    same_sites(python_sites(name, order, 0.5, theta, n))
```

- Next to `OUTER_PLANS`, the plan rows, fast where the Python rule takes about a second with an empty cache:

```python
INNER_PLANS = [
    (name, order, 0.5, theta, 24)
    for name in ("lorentzian", "gauss+pair", "gauss+pair-log", "gauss+end-host", "two-pairs")
    for order, theta in ((2, 0.0), (6, 0.5))
]
SLOW_INNER = [
    pytest.param(name, order, 0.5, theta, n, marks=pytest.mark.slow)
    for name in INNER_PAIRS
    for order, theta in ((2, 0.0), (6, 0.5))
    for n in (24, 60)
    if (name, order, 0.5, theta, n) not in INNER_PLANS
] + [pytest.param("12+pair", 6, 0.5, theta, 60, marks=pytest.mark.slow) for theta in (0.0, 0.5)]
```

- Add `INNER_PLANS + SLOW_INNER` to the parameters of `test_the_core_plans_agree_with_the_python_plans`.
- Add, after the test of pairs beyond the range of the same shape:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize("name", ["lorentzian", "gauss+pair-log"])
def test_a_plan_with_a_pair_within_the_range_plans_in_the_core(monkeypatch, name, backend):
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
```

- `test_a_pair_within_the_range_leaves_the_core` keeps order 0 only, with `match="a far point"`; rename it `test_a_pair_within_the_range_at_order_0_leaves_the_core`.
- `OUTER_SITES` drops its condition on "12+pair" at n = 60 (that row is within the range; `INNER_SITES` holds it).

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "pairs_within_the_range or pair_within_the_range or agree_with_the_python_plans and (lorentzian or gauss or pairs)"`
Expected: the sites and plan rows FAIL with `Fallback: a complex point`; the order-0 test passes.

- [ ] **Step 3: Implement the anchors and hosts**

- `q_t` helpers as needed for `anchor`: `min(max(q_ceil(x - 1/2), q_ceil(lo)), q_floor(hi))`, exact.
- `output`: the Fallback for a lifted group within the range becomes `add_left(P, anchor)` for every lifted group of every term with `lo < hi` and `lo <= x <= hi`, trivial ones included, as `Sites.output` does.
- `term`: after the skips and before the node loop, walk the lifted groups in their order. A trivial pair gets `host = -1` and joins nothing. A pair beyond the range gets `host = -1` and is outer. A pair within the range takes `j = anchor(x, lo, hi)`; the host is the real place at `j`, else a host made earlier at `j`, else a new place `P.pl[ngroups + nhosts]` at `j` with rank END, `loc = -1` and trivial factors, as the range ends are made. The host takes `rank = min(rank, pair.rank)` and `npairs += 1`; the pair takes `host`. An anchor outside `[lo, hi]` fails with "a complex point" (the grid ends are nodes, so it cannot occur). The node loop treats new hosts as places. Size `P.pl` for the new hosts.
- `correct`: `inner` is the real places within the range, then the new hosts, then the range ends that are neither (the seen test reads the hosts too); `outer` is the real places beyond the range with a non-trivial factor, then the non-trivial pairs with `host == -1` beyond the range. A place is trivial where its factor is trivial and `npairs == 0`.
- `left_by_end`, the leavable test and the split cut require `npairs == 0`; the cut kernel part that `kept` makes carries no pairs.

- [ ] **Step 4: Implement the problems**

- `layout` and `build`: `site_t.lifted` is the place's pairs, each factor moved to the site and merged as `check_lifted` merges; `earl_t.lifted` the same for each earlier place. `kind`: BOUNDARY needs `nlifted == 0`; with no earlier, OUTSIDE where `noutside` or `nlifted`. The product adds each earlier's lifted factors after its factor, as `Problem.product` does. `logged` of a non-boundary problem reads own, earlier, outside, own lifted, then each earlier's lifted. The held columns take the place and its pairs, each earlier place and its pairs, then the held places. The data loop reads every real place followed by its pairs, then the new hosts with their pairs, then the pairs beyond the range; it skips the site's place and pairs, the earlier places and their pairs, the held places, the cut places and trivial factors. A loose cut entry takes the kernel part with no pairs; other loose places add their pairs after their own power.
- `write_earlier` appends, after `k`, the tuple of the lifted canons where `nlifted` is not 0; `write_canon` of a non-boundary problem writes a 7-tuple with the lifted canons last where `nlifted` is not 0.
- `keep` sets `nfar = 0` where `nlifted` is not 0. `new_group`: a lift among the product or lifted factors takes class 4; the Fallback of a BOUNDARY problem with a lifted product goes, and that group takes class 4 until Task 2.

- [ ] **Step 5: Run them to see them pass**

Run: the command of Step 2; then `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py`.
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/sites.pyx src/openconv/_core/sites.pyi tests/test_core.py
git commit -m "feat: host the pairs within the range in the core"
```

### Task 2: The folded class

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`CLASSES`, `new_group`, new `fall` and `folds`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: the BOUNDARY problems with a lifted product of Task 1.
- Produces: `CLASSES[5] == "folded"`.

- [ ] **Step 1: Write the failing test**

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["lorentzian", "lorentzian-tight", "gauss+pair", "gauss+end-host", "two-pairs"])
@pytest.mark.parametrize("n", [24, 60])
def test_the_core_classes_pairs_within_the_range_as_python(name, n):
    kernel, forms = case(name)
    args = (kernel, U(h=1 / 64, n=n, start=0.5 / 64))
    python = Sites(*args, order=6, **forms)
    python.rule()
    sites = core.CoreSites(*args, order=6, **forms)
    sites.rule()
    assert sites.classes() == python.classes()
```

- [ ] **Step 2: Run it to see it fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k classes_pairs_within`
Expected: FAIL: the core counts "per site, Euler-Maclaurin" where Python counts "folded".

- [ ] **Step 3: Implement**

`cdef double fall(const fac_t *f, const double *rho, int count) noexcept nogil` as `tables.fall`: the cumulative products and the naive convolutions in the order of `tables.fall`, `log(rho)` for the unit 1, and `math.lgamma(41)` as a double literal, so the only difference from NumPy is the order of the sums in `np.convolve`. `folds(P, s)` as `tables.folds` on the site's product. `new_group`: a BOUNDARY problem with a lifted product takes class 5 where `folds`, else 4. `CLASSES` gains `"folded"`.

- [ ] **Step 4: Run it to see it pass**

Run: the command of Step 2, then `-k "classes or summary"` of `tests/test_core.py` under `P4 -n 4`.
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/sites.pyx tests/test_core.py
git commit -m "feat: class the folded ends in the core"
```

### Task 3: Times and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (7, a new 8.14, 9), `docs/reference/changelog.md`, `docs/backends-and-accuracy.md`, `docs/reference/api.md` where they list what the core plans
- Create: a timing script in the session scratchpad (not in the repository)

- [ ] **Step 1: Time**

On a quiet machine, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, a fresh cache folder, warm plans: `lorentzian(0.3)` and `gaussian(0.5)` with data `power(-2, at=0.3 + 0.02j)` on `U(h=1/n, n, start=h/2)` at order 6, $n = 2000$ and $10^4$, core against forced Python, with `execute` of one column and the largest difference of the results.
Expected: the core plans within the M7c ratios (20 to 100 times faster); results within $10^{-13}$ of the largest.

- [ ] **Step 2: Docs**

- 7: the core plans pairs within the range on Uniform grids since M7d2b1 (Section 8.14); complex points on mapped grids fall back until M7d2b2.
- 8.14: the table of Step 1, and the ruling: the C `fall` sums its convolutions in order, NumPy may not, so the class of an end whose fall lies within rounding of FOLD_DIGITS can differ; the records of both classes have one key and one shape, so only the counts of `summary()` can differ.
- 9: M7d2b in two plans, M7d2b1 (this plan) and M7d2b2 (complex points on mapped grids).
- The changelog line, symptom first: plans on Uniform grids with a complex point within the range of a term, such as `lorentzian(0.3)` or data `power(-2, at=0.3 + 0.02j)`, took the Python planner and `summary()` named "a complex point"; they now run in the core. The M7d2a line keeps its text but for "within the range". The guide and the API page where they list the slice.

- [ ] **Step 3: Check and commit**

Run: `timeout 900 .venv/bin/ty check --python .venv src tests`, `ruff check`, `ruff format --check`, `mkdocs build --strict`, `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_package.py`, then the default suite under `P6 -n 4` with a fresh `OPENCONV_CACHE_DIR`, and the slow rows `-m slow -k "agree_with_the_python_plans and (lorentzian or pair or kink)"` under `P4 -n 4`.
Expected: clean, and every run passes.

```bash
git add docs
git commit -m "docs: record pairs within the range in the core"
```
