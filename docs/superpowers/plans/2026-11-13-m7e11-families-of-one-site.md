# M7e11: Families of One Site Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A family with rows that holds one site, and whose rows records do not ship, takes the weights of its own problem: one solve in place of 34 or 35 rows. Both planners make the same choice.

**Architecture:** After the walk, `Sites.lone()` turns such a group into a group without rows that reads a weight record under `tables.direct_key`, solved by `by_powers(..., rows=False)`. The core does the same after `run()` (`lone()` in `sites.pyx`) and lists those records in `Analysis.direct()`. The `Primer` only walks during the analysis, and solves once after it, directly for the records the core lists.

**Tech Stack:** Python 3.14, Cython 3, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 8.35; main spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Section 9.3. Behavior reference: `trapezoid.Sites.keep`, `Sites.weights`, `Sites.records`, `weight_class`; `weights/tables.py` (`row_weights`, `by_powers`, `solved_weights`, `scaled`); `core.Primer`, `CoreSites.prime`; `_core/sites.pyx` (`keep`, `new_group`, `list_records`, `analyse`, `Analysis`); `_core/assemble.pyx` (`assemble_group`, `fetch`).

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e11-lone-families` is a worktree at `$SP/wt-m7e11` with its own `.venv`. Facts probed on `f39a408`, 2026-11-13:
- On `Uniform(h=1/100, n=101)` the Abel transform on data `power(-0.5, at=0.5 + h/4)` has 21 groups with rows: 19 of one site, one of 19 and one of 18. With `logs=1` on the data, the 19 families of one site have a far point with a log.
- The 18 families of one site of the shipped cases (abel and abel_inverse_kernel near the far grid end, 201 nodes) have rows that ship.
- A core group keeps the canon of its first site (`g.canon`), with rows too. Its records come from `list_records` at its creation; `assemble_group` reads a group without rows as `twos = records[0].i[0]` and `with_logs(..., turned=False)`, and `assemble.fetch` expects `record_sets[0] * k` doubles.
- `Store.origin(key)` is "shipped" for a record of the shipped table; `Store(shipped(), None)` holds the shipped table alone.
- A cold first plan of that Abel transform takes 4.5 s at $n = 101$ and 10 s at $n = 200$ on a busy machine.

Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports. Rebuild after each `.pyx` or `.pxd` change (`timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.store, openconv._core.sites, openconv._core.assemble"`) and never during a pytest run. Run tests with `OPENCONV_TEST_CACHE=$SP/m7e11/cache PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q`.

## Global Constraints

- Spec 9.3: a family whose rows ship keeps its rows; the shipped table and its builder do not change.
- Section 6.8: the sites and $C$ of a core plan stay the core's; the Primer only fills the store.
- The core and the Python planner (pure mode too) choose the same groups, with the same records and classes.

## Review Focus

1. **A family of one site whose rows ship** (abel on the shipped Uniform grid of 201 nodes): it keeps rows and its class stays "table in n". Test: `test_a_family_of_one_site_whose_rows_ship_keeps_them` (Task 1).
2. **Pure mode**: no store, yet the same choice. Test: `test_what_ships_is_read_in_pure_mode_too` (Task 1).
3. **Far logs**: the direct weights take logs in unit 1, the rows in the far point's distance; the corrections agree. Test: `test_a_family_of_one_site_takes_the_weights_of_its_own_problem` with `logs=1` (Task 1).
4. **The table builder**: `solved.records` still lists the rows of a family of one site, so a new shipped case ships its rows. Test: `test_the_table_lists_the_rows_of_a_family_of_one_site` (Task 1).
5. **A first plan whose spacing records the store lacks**: the Primer walks during the analysis, then solves after it, with the core's choice. Test: `test_a_first_plan_with_families_of_one_site_stays_in_the_core` (Task 2).

---

### Task 1: Families of one site in the Python planner

**Files:**
- Modify: `src/openconv/weights/tables.py` (`row_weights`, `by_powers`, `solved_weights`, `scaled`; new `direct_key`, `ships`)
- Modify: `src/openconv/weights/stored.py` (new `ships`)
- Modify: `src/openconv/trapezoid.py` (`weight_class`, `Group.__init__`, `Sites.analyse`, new `Sites.lone`, `Sites.records`, `Sites.weights`)
- Modify: `src/openconv/weights/solved.py` (`records`)
- Test: `tests/test_trapezoid.py`, `tests/weights/test_stored.py`, `tests/weights/test_shipped.py`

**Interfaces:**
- Produces: `tables.direct_key(problem: Problem, stencil: tuple[int, ...], k: int) -> bytes` = `encode(("direct", RULE, FORMAT, problem.canon(), stencil, k))`.
- Produces: `tables.ships(problem: Problem, stencil: tuple[int, ...], k: int) -> bool`: `stored.ships(rows_key(q, stencil, k))` for every `q` of `far_reduced(problem)`.
- Produces: `stored.ships(key: bytes) -> bool`: `origin == "shipped"` in `store()`, or in pure mode in a `Store(shipped(), None)` made once per path.
- Produces: `tables.by_powers(problem, stencil, k, *, rows: bool = True)`, `tables.solved_weights(problem, stencil, k, *, rows: bool = True)`, `tables.scaled(problem, stencil, k=None, *, direct: bool = False)`: with `rows=False` no reduced problem takes rows and no `to_unit_one`; `direct=True` reads and stores under `direct_key`.
- Produces: `Group.direct: bool` (False at creation); `Sites.lone() -> None` sets `rows, direct = False, True` on each group with `rows`, one site and `not tables.ships(...)`; `Sites.analyse` calls it after the walk.

- [ ] **Step 1: Write the failing tests**

In `tests/test_trapezoid.py`, with `H = 1 / 100` and `GRID = oc.grids.Uniform(h=H, n=101)`:

```python
@pytest.mark.parametrize("logs", [0, 1])
def test_a_family_of_one_site_takes_the_weights_of_its_own_problem(monkeypatch, logs):
    data = oc.Form(oc.power(-0.5, at=0.5 + H / 4, logs=logs))
    sites = Sites(oc.kernels.abel(), GRID, data=data)
    lone = [g for g in sites.groups.values() if g.direct]
    assert len(lone) == 19 and all(len(g) == 1 and not g.rows for g in lone)
    assert sites.classes()["per site"] == 19
    keys = set(sites.records())
    assert all(tables.direct_key(g.problem, g.offsets, len(g.offsets)) in keys for g in lone)
    direct = sites.rule().corrections
    monkeypatch.setattr(tables, "ships", lambda *_: True)
    rows = Sites(oc.kernels.abel(), GRID, data=data).rule().corrections
    assert (direct != rows).nnz  # other weights...
    np.testing.assert_allclose(direct.toarray(), rows.toarray(), rtol=1e-13, atol=1e-13 * abs(rows).max())  # ...as accurate


def test_a_family_of_one_site_whose_rows_ship_keeps_them():
    sites = Sites(oc.kernels.abel(), shipped.GRIDS["uniform"](shipped.N, shipped.STEP), order=shipped.ORDER)
    assert any(g.rows and len(g) == 1 for g in sites.groups.values())
    assert not any(g.direct for g in sites.groups.values())
```

In `tests/weights/test_stored.py`:

```python
def test_what_ships_is_read_in_pure_mode_too(monkeypatch):
    sites = Sites(oc.kernels.abel(), shipped.GRIDS["uniform"](shipped.N, shipped.STEP), order=shipped.ORDER)
    g = next(g for g in sites.groups.values() if g.rows)
    key = tables.rows_key(tables.far_reduced(g.problem)[0], g.offsets, len(g.offsets))
    monkeypatch.setattr(stored, "PURE", True)
    assert stored.store() is None
    assert stored.ships(key) and not stored.ships(b"no such key")
```

In `tests/weights/test_shipped.py`:

```python
def test_the_table_lists_the_rows_of_a_family_of_one_site():
    h = 1 / 100
    sites = Sites(oc.kernels.abel(), oc.grids.Uniform(h=h, n=101), data=oc.Form(oc.power(-0.5, at=0.5 + h / 4)))
    found = solved.records(sites)
    lone = [g for g in sites.groups.values() if g.direct]
    assert lone
    for g in lone:
        assert all(tables.rows_key(q, g.offsets, len(g.offsets)) in found for q in tables.far_reduced(g.problem))
        assert tables.direct_key(g.problem, g.offsets, len(g.offsets)) not in found
```

- [ ] **Step 2: Run them to verify they fail**

Run: `... pytest tests/test_trapezoid.py -k "family_of_one_site" tests/weights/test_stored.py -k "pure_mode_too or family_of_one_site" tests/weights/test_shipped.py`
Expected: FAIL with `AttributeError` (`Group` has no `direct`, `stored` has no `ships`).

- [ ] **Step 3: Implement the Interfaces above**

`weight_class` returns "per site" for a `direct` group, after the check for families. `Sites.records` lists `direct_key` for a direct group among the groups without rows. `Sites.weights` takes `tables.scaled(group.problem, group.offsets, direct=group.direct)`. `solved.records` lists the rows of groups with `g.rows or g.direct`, and its last loop skips direct groups.

- [ ] **Step 4: Run them to verify they pass**

Same command. Expected: PASS.

- [ ] **Step 5: Take scale once per row problem**

In `tables.row_weights`: `solve([z / size for z in moments(p)], stencil, problem.theta, k) for p in row_problems(problem) for size in [scale(p)]`. Run `tests/weights/test_rows.py`; expected PASS.

- [ ] **Step 6: Run the full suite, then commit**

Run: `... pytest -n 4 -rf`. Expected: all pass, or failures only where a core plan meets a Python plan with families of one site, which Task 2 fixes. Record those by name in the ledger.

```bash
git add src/openconv/weights/tables.py src/openconv/weights/stored.py src/openconv/trapezoid.py src/openconv/weights/solved.py tests/test_trapezoid.py tests/weights/test_stored.py tests/weights/test_shipped.py
git commit -m "perf: solve a family of one site whose rows do not ship from its own problem"
```

### Task 2: Families of one site in the core

**Files:**
- Modify: `src/openconv/_core/store.pxd`, `src/openconv/_core/store.pyx` (new `Store.ships`)
- Modify: `src/openconv/_core/sites.pxd` (`group_t.direct`), `src/openconv/_core/sites.pyx` (new `lone`, called in `analyse` after `run`; `Analysis.direct`), `src/openconv/_core/sites.pyi`
- Modify: `src/openconv/core.py` (`Primer.walk`, new `Primer.solve`, `CoreSites.prime`, `CoreSites.analyse`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `tables.direct_key`, `Group.direct`, `Sites.lone` (Task 1).
- Produces: `cdef bint Store.ships(self, const uint8_t *key, size_t length) noexcept`: the slot's origin is shipped (1), under the lock, False past `C_MAX_KEY`.
- Produces: `cdef int lone(result_t *r, Store store) except -1` in `sites.pyx`: for a group with `rows`, `count == 1` and a rows record (`record_rows[j]`) that does not ship: frees its records, sets one record `("direct", RULE, FORMAT, canon, offsets, k)` with `record_rows[0] = 0`, `record_ratio[0] = 0.0`, `record_sets[0] = nsets`, and `rows = False`, `direct = True`, `weight_class = 2`.
- Produces: `Analysis.direct(self) -> frozenset[bytes]`: the record of each direct group.
- Produces: `Primer.walk(i: int, void: set[int]) -> None` walks only; `Primer.solve(direct: frozenset[bytes]) -> None` solves every group it walked and has not solved, turning a group with rows whose `direct_key` is in `direct` into a direct one first, Fallback at an error as the walk. `CoreSites.prime(outputs, void, direct: frozenset[bytes] | None = None)`: with `direct`, solves after the walks.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, `records_of` returns `[tables.direct_key(group.problem, *s)]` for a direct group. Add:

```python
def test_the_core_takes_a_family_of_one_site_from_its_own_problem():
    h = 1 / 100
    sites = Sites(K.abel(), U(h=h, n=101), data=oc.Form(oc.power(-0.5, at=0.5 + h / 4)))
    same_sites(sites)
    found = analyse(sites)
    direct = [g for g in range(len(found)) if found.weight_class(g) == "per site"]
    assert len(direct) == 19
    assert found.direct() == {found.records(g)[0] for g in direct}


def test_a_first_plan_with_families_of_one_site_stays_in_the_core(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    h = 1 / 100
    arguments = (K.abel(), U(h=h, n=101))
    data = oc.Form(oc.power(-0.5, at=0.5 + h / 4))
    plan = oc.Conv(*arguments, data=data)
    assert "planner: core" in plan.summary()
    python = Sites(*arguments, data=data)
    assert plan.sites.classes() == python.classes()
    np.testing.assert_allclose(plan.rule.corrections.toarray(), python.rule().corrections.toarray(), rtol=1e-14, atol=1e-300)
```

(Use the names this module already uses for the plan's sites and rule; M7e10's `test_a_first_plan_whose_weights_the_store_lacks_stays_in_the_core` shows how to reach them and how to empty the store.)

- [ ] **Step 2: Run them to verify they fail**

Run: `... pytest tests/test_core.py -k "family_of_one_site or families_of_one_site or finds_the_sites"`
Expected: FAIL (`same_sites` finds rows where Python has none; `Analysis` has no `direct`).

- [ ] **Step 3: Implement the Interfaces above, rebuild**

`analyse` calls `lone(&out.r, store)` after `run` returns, with the GIL. `CoreSites.analyse` passes `analysis.direct()` to `prime`. `sites.fetch` keeps calling `prime([P.now], void)`, which only walks.

- [ ] **Step 4: Run them to verify they pass**

Same command. Expected: PASS.

- [ ] **Step 5: Run the full suite and commit**

Run: `... pytest -n 4 -rf`. Expected: all pass.

```bash
git add src/openconv/_core src/openconv/core.py tests/test_core.py
git commit -m "perf: take a family of one site from its own problem in the core"
```

### Task 3: Timings and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 8.35), `docs/reference/changelog.md`

- [ ] **Step 1: Time cold first plans**, master against the branch, interleaved, two rounds, quiet machine: the Abel transform on data `power(-0.5, at=0.5 + h/4)` at $n = 500$ and $2000$, and `logarithmic()` and `riesz(0.3)` on data `power(0.5, at=0.0)` at $n = 500$ (unchanged within noise). Use `$SP/m7e11/cold.py`.
- [ ] **Step 2: Write the table and the gate's outcome into Section 8.35, and a changelog line** under Unreleased: the symptom (cold first plans on data off the output lattice), the factor, no action needed.
- [ ] **Step 3: Build the docs** (`NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build --strict -q -d $SP/m7e11/site`); expected: no output. Commit `docs: time families of one site`.
