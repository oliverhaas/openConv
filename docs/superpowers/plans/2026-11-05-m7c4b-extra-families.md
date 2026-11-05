# M7c4b: Extra Families in the Compiled Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The fifth plan of M7c (design Section 9), second half: data forms with extra families on Uniform grids planned by the core, with their void nodes, absorbers and mixed weights.

**Architecture:** Task 1 puts the mixed weights and the stencil checks of absorbers into the store of solved weights, so that the core reads them as records and a later plan solves nothing. Task 2 lets a site's stencil have its own size in the core (absorbers take up to hundreds of nodes, blocked sites k + 2), with no change of behavior. Task 3 finds the void nodes, blocked stencils and the absorber of one station per term, with its problem, key and checks; Task 4 adds absorbers of several stations and absorbers that terms share, assembles mixed weights and opens the gate. Task 5 times the new plans and updates the documents.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design), Sections 5, 6.5, 6.8, 6.9, 7, 8 and 9 (M7c); the core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 7, 9.4 and 10. The behavior reference is `src/openconv/trapezoid.py` (`output`, `:389-427`, `unread`, `:429-440`, `families`, `:442-449`, `term`, `:498-555`, `correct`, `:569-617`, `absorbers`, `:797-816`, `dropped`, `:818-841`, `absorber_sites`, `:843-902`, `wide`, `:904-931`, `nearest`, `:933-975`, `merge`, `:1017-1040`, `keep`, `:1042-1053`, `skips`, `:1061-1110`, `stencil`, `:1180-1199`, `records`, `:1243-1258`, `weights`, `:1575-1608`, `stations`, `:1840-1851`, `preferred`, `:1853-1860`, `far_sides`, `:1862-1873`), `src/openconv/weights/problem.py` (`Earlier.of`, `:222-247`, `Earlier.canon`, `:267-275`, `quotient`, `:315-327`, `Problem`, `:330-503`), `src/openconv/weights/solve.py` (`rows`, `polynomial`) and `src/openconv/weights/mixed.py`. Line numbers below are those of `bfd89fc`.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on `bfd89fc`:
- The gates: `core.reason` row `(data is not None and bool(data.extra), "extra families")` (`core.py:50`), and the `analyse` row `(bool(sites.mixing), "extra families")` (`_core/sites.pyx`, in `analyse`, `:2103`). The other gates keep `own` (families of the kernel) empty, `far`, `distant` and `loose` empty and every point real, so `blocked` equals `void`, `dropped()` returns None and an absorber holds `(place, *usual places, *outer)`.
- `mixing` (`trapezoid.py`) holds the extra families with `Factor(p.alpha).alpha < order` or `family(p, 0).singular`. `located` lists them too, so the core's `P.pos` and `P.tau` already hold their positions per output; `P.gr` holds `grid.r` and `sites.sampled` the sampled r.
- `Sites.weights` (`:1575-1608`) solves mixed weights with `mixed.weights` once per plan (`solved` dict) and turns `SingularError` into the ValueError "the absorber at r = ... finds no regular stencil". `records()` (`:1243-1258`) lists None per absorber group, so `origins` counts them "computed", and `tests/test_diagnostics.py:358` pins that ("as_computed"). `nearest` (`:958`) calls `mixed.singular` for width 1, an mpmath solve under `LOCK`, at every output.
- `mixed.weights` returns sets keyed by `tables.powers(problem)` of `len(stencil)` doubles each, the power of 2 apart and the largest amplification; `tables.scaled` has the same shape without the amplification. `stored.solved(key, compute)` reads the store, else computes and puts; the spacing record (`tables.py:100-123`) holds ints and no doubles, and the core reads it with `fetch` (`sites.pyx:1607-1635`), memoized in a `table_t`.
- `Earlier.of` sets `problem`, so the canon of every earlier site of an absorber ends with `("problem", key)`, `key = sha256(repr((RULE, FORMAT, *canon)))` (`problem.py:501-503`). The core writes no such entry yet (`write_earlier`, `sites.pyx:1795-1812`), and `keys.pyx` has `encode` but no decode. A canon holds only tuples, str, int and bool, so `repr` of the decoded tuple is that of the Python canon.
- The core sizes every stencil by `P.k`: `around` (`sites.pyx:918`, called at `:1007` and `:1312`), `write_offsets` (`:1586`), `write_earlier`, `new_group`, `keep` and `list_records`. `around` fails (Python would raise) where no spare node exists; `stencil` of the Python planner suppresses that ValueError on its first tries (`:1192-1198`).
- Python planner timings, h = 1/64, cold mixed solves: the running integral with family `power(0.5, at=20/64)` plans in 2.6 to 3 s at n = 24 and 62 s at n = 60; Abel with `power(-0.5, at=20.25/64)` in 168 s at n = 60. At n = order + 2, orders 2 and 6 raise "takes extra families, whose weights need ...". The analysis alone (sites, no weights) takes the stencil checks only.

Tests and scripts run throttled and in a memory cap, because the machine is shared and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-05-m7c4b-extra-families
```

`P2` is for probes and single test files, `P4` for the slow runs and `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed; never run it while a pytest runs in the background. Rebuild with `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble"` and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan. Station: where an absorber sits (`stations`): at each family point inside the range, and at a range end for the families beyond it. Absorber: the site of a station. Mixed record: the stored mixed weights of an absorber. Singular record: the stored result of one stencil check (`mixed.singular`). Void node: a node of a family whose sample the plan does not read (`unread`).

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state.
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself. The core never warns.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks. A callback with the GIL runs at most once per distinct key (records, problem keys), memoized in a `table_t`.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Upper limits: every count and size has a `MAX_` constant or is bounded by one. Stencils are bounded by the grid (`MAX_CORE_POINTS`), stations by `MAX_FAMILIES` per term and output.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: a hook checks each `git commit` against the lines the branch adds in `*.py` and `*.md` files: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7c4b-extra-families` from an up-to-date master (`bfd89fc`), commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **An absorber whose stencil check the store lacks** (Task 4): the core raises Fallback, the Python planner checks and stores it, and the next plan is a core plan. Test: `test_a_plan_whose_stencil_checks_the_store_lacks_falls_back_and_stores_them`.
2. **A void node at the output's own family** (Task 3): T leaves it, C zeroes it, and a site on it takes k + 2 nodes, as in the Python plan. Tests: the "6+void" cases of the sites and agreement tests.
3. **Mixed weights that amplify the samples past GUARD** (Task 4): the plan warns once, as the Python planner does, since the core falls back. Test: `test_mixed_weights_that_lose_digits_to_the_samples_warn_once` (unchanged) and `test_a_loud_absorber_falls_back_to_the_python_planner`.
4. **An absorber the Python planner rejects** (Tasks 3 and 4): no room on the grid, all widths singular or a Problem check fails; the core raises Fallback, never plans past the Python error. Test: the n = k + 2 cases of the agreement test and `test_an_absorber_without_room_names_the_nodes_of_the_narrowest_width_short_of_them`.
5. **Families of a kernel of several terms** (Task 4): the absorbers of the terms at one station join where they agree, as `merge` does. Test: the "4+fam" cases.

## Spec changes for review

1. **Mixed weights and stencil checks are records** (Task 1, design 6.5): `mixed.stored_weights` and `mixed.stored_singular` keep them in the store; `records()` lists the mixed keys, so `summary()` counts them "cached" in a later process.
2. **Stencils of their own size** (Task 2, design 6.2).
3. **Absorbers in the core** (Tasks 3 and 4, design 6.3): the core decodes a canon to compute a problem's key, once per distinct canon, and ports the checks of `Problem` that an absorber's problem runs.
4. **A loud absorber falls back** (Task 4, design 6.8): the core never warns, so mixed weights past `GUARD` send the plan to the Python planner, which warns.
5. **The gate** (Task 4, design 7): data forms with extra families plan in the core; the reason "extra families" goes.
6. Design Sections 6.5, 7, 8.7 (new) and 9, `docs/backends-and-accuracy.md`, `docs/reference/api.md` and the changelog (Task 5).

---

### Task 1: Mixed weights and stencil checks in the store

**Files:**
- Add to git: `docs/superpowers/plans/2026-11-05-m7c4b-extra-families.md`
- Modify: `src/openconv/weights/mixed.py`, `src/openconv/trapezoid.py` (`nearest` `:958`, `records` `:1243-1258`, `weights` `:1575-1608`)
- Test: `tests/test_diagnostics.py:356-363`, `tests/test_families.py:207-212`, `tests/weights/test_mixed.py`

**Interfaces:**
- Produces in `mixed.py`:
  - `key(problem: Problem, families: Sequence[Factor], stencil: Sequence[int], k: int, settled: Sequence[Factor] = (), *, extra: int = 0) -> bytes`, `encode(("mixed", RULE, FORMAT, problem.canon(), tuple(stencil), k, tuple(f.canon() for f in families), tuple(f.canon() for f in settled), extra))`;
  - `stored_weights(...)`, the arguments of `weights`, `-> tuple[dict[tuple[int, ...], np.ndarray], int, float]`: the record under `key(...)` via `stored.solved`, ints `(twos,)`, doubles the sets in `tables.powers(problem)` order and then the amplification;
  - `singular_key(families: Sequence[Factor], k: int, nodes: Sequence[Fraction], extra: int = 0) -> bytes`, `encode(("singular", RULE, FORMAT, tuple(f.canon() for f in families), k, tuple(str(x) for x in nodes), extra))`;
  - `stored_singular(families, k, nodes, extra=0) -> bool`: the record ints `(1,)` or `(0,)`, no doubles, computed by `singular` on a miss.
- Produces in `trapezoid.py`: `nearest` calls `mixed.stored_singular`; `Sites.weights` calls `mixed.stored_weights` (the `SingularError` message stays); `records() -> list[bytes]` lists, after the table keys, `mixed.key(g.problem, g.families, g.offsets, self.order, g.settled, extra=g.extra)` once per absorber group, in the order of the groups.

- [ ] **Step 1: Write the failing tests**

Rename `test_summary_counts_the_mixed_weights_of_absorbers_as_computed` to `..._as_cached` and assert that the second plan's weights line ends `" 0 computed"`. In `tests/test_families.py:210` patch `mixed.stored_singular` in place of `mixed.singular`. Add to `tests/weights/test_mixed.py`:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode stores nothing")
def test_a_later_plan_takes_the_stencil_checks_of_absorbers_from_the_store(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    kernel, grid = oc.kernels.running_integral(), oc.grids.Uniform(h=1 / 64, n=24)
    data = oc.Form(extra=[oc.power(0.5, at=20 / 64)])
    first = oc.Conv(kernel, grid, order=2, data=data)
    monkeypatch.setattr(mixed, "singular", lambda *_args, **_kwargs: pytest.fail("solved again"))
    second = oc.Conv(kernel, grid, order=2, data=data)
    np.testing.assert_array_equal(first.execute(np.ones(24)), second.execute(np.ones(24)))
```

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q tests/test_diagnostics.py tests/test_families.py tests/weights/test_mixed.py > $WS/task1-red.txt 2>&1; tail -8 $WS/task1-red.txt`
Expected: FAIL in `..._as_cached` (" 1 computed") and in the stencil-check test ("solved again"); `test_families.py` fails on `mixed.stored_singular` missing.

- [ ] **Step 3: Implement the records**

As the Interfaces block says. `stored_weights` splits the doubles back by `len(stencil)` per set; the amplification stays a float.

- [ ] **Step 4: Run the tests and the family tests**

Run: the command of Step 2, then `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 tests/test_families.py tests/test_diagnostics.py tests/weights tests/test_plan_digests.py > $WS/task1-green.txt 2>&1; tail -5 $WS/task1-green.txt`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/plans/2026-11-05-m7c4b-extra-families.md src/openconv/weights/mixed.py src/openconv/trapezoid.py tests
git commit -m "feat(weights): keep mixed weights and stencil checks of absorbers in the store"
```

### Task 2: Stencils of their own size in the core

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`site_t`, `earl_t`, `plan_t`, `around` `:918-975`, its callers `:1007` and `:1312`, `write_offsets` `:1586-1591`, `write_earlier` `:1795-1812`, `keep`, `new_group`, `list_records`, `analyse`), `src/openconv/_core/sites.pxd` where the structs live
- Test: `tests/test_core.py` (unchanged)

**Interfaces:**
- Produces in `site_t`: `int noffsets` (the stencil's size); in `earl_t`: `int noffsets` and `int k` (the `k` of `Earlier.canon`).
- Produces: `cdef int around(plan_t *P, place_t q, int nbad, int64_t *base, int size) except -2 nogil` returns 0, or -1 where no spare node exists (no fail); `cdef int stencil(plan_t *P, site_t *s, place_t q, int nbad) except -1 nogil` calls it with `P.k` and fails with the message of today where it returns -1. `write_offsets` writes `s.noffsets` offsets, `write_earlier` writes `a.noffsets` offsets and `a.k`; `keep` writes `s.noffsets` as the `k` of `weights_key`, and a group's `k` is its first site's `noffsets`. `P.nodes` and `P.snap` hold `COUNT` entries (`routes.COUNT`, 20).

- [ ] **Step 1: Refactor**

As the Interfaces block says; every site and earlier site of this task has `noffsets = k = P.k`.

- [ ] **Step 2: Rebuild and run the core tests**

Run: the rebuild command, then `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_plan_digests.py > $WS/task2.txt 2>&1; tail -5 $WS/task2.txt`
Expected: PASS, the counts of `bfd89fc`.

- [ ] **Step 3: Commit**

```bash
git add src/openconv/_core
git commit -m "refactor(core): give each site's stencil its own size"
```

### Task 3: Void nodes, blocked stencils and one absorber per term

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`plan_t`, `output`, `term`, `skips`, the plain nodes, `correct`, `layout`, `keep`, `list_records`, `Analysis`, `analyse`), `src/openconv/_core/sites.pyi`, `src/openconv/_core/keys.pyx`, `src/openconv/_core/keys.pyi`, `src/openconv/core.py` (`CoreSites.analyse`)
- Test: `tests/test_core.py`, `tests/test_keys.py` (or the module that tests `encode`)

**Interfaces:**
- Produces in `keys.pyx`: `decode(data: bytes) -> object`, the inverse of `encode` (tags 0x01 to 0x04), ValueError on bytes `encode` cannot write.
- Produces in `plan_t`, from `analyse`: the mixing families as `mix_loc` (their index in `located`), `mix_alpha` (`q_of_double` then tied, as `Factor`), `mix_logs` and `mix_singular` (`family(p, 0).singular`); `uint8_t *void` of n bytes, `Analysis.void() -> np.ndarray` (uint8, n). `CoreSites.analyse` sets `self.void = set(np.flatnonzero(analysis.void()).tolist())`.
- Produces in the core, per output, as the Python planner:
  - `void`, before the limit return: the node of each family at a real node in the grid where `alpha <= 0`, `logs` or `P.sigma[loc * n + i] != P.gr[j]`; `blocked` is `void` (`own` is empty);
  - skips over the places and the family points, each family's factor merged into the place's; one that does not converge takes `vanishes`, else fails;
  - the plain nodes skip blocked nodes and family nodes inside the range;
  - `avoid` (`far_sides` of the families outside the range) as two thresholds, the nodes `>= A` or `< B` bad; the stencil wrapper of `Sites.stencil`: avoid first, then a site on a blocked node with `min(k + EXTRA, COUNT - 1)` nodes, then `k`, the first two without failing;
  - no `carry` where the term has families;
  - after the usual sites, the absorber of `stations` (one station; a second one raises `Fallback("several absorbers")` until Task 4): `wide` and `nearest` with `preferred`, `mixed.size` by the rows of `solve.rows` (`polynomial`), `mixed.EXTRA` rows where every own family is within a step and the stencil holds them, the stencil check from the singular record (a miss raises `Fallback("a record the store lacks")`), and its offsets in `P.offs`;
  - its held places `(place at x, rank DATA, the usual sites' places, outer)`, its loose data parts as `absorber_sites` (`data`), its problem `Problem(Factor(0), (-x) % 1, on, [Earlier.of(s.problem, s.x - x, s.offsets, len(s.offsets)) for s in usual], moved(outer, x))`, kind and canon as `Problem`, with `("problem", key)` per earlier site;
  - `problem_key(plan_t *P, const uint8_t *canon, size_t length)`: with the GIL, `hashlib.sha256(repr((RULE, FORMAT, *decode(canon))).encode()).hexdigest()`, memoized in a `table_t` by the canon;
  - the checks of `Problem.__init__` that its problem runs, ported: `check_convergent` of the earlier factors at 0, `check_positions`, the theta of each earlier problem, `check_nodes` with `quotient` of the problem's whole over the earlier problem's whole, and `check_sets`; each failure fails, so the Python planner raises its own error. Each ValueError of `wide` and `nearest` fails too;
  - the group key with the families, settled families and extra rows, weight class 3, `CLASSES = ("table in n", "universal", "per site", "mixed")`, and its one record `mixed.key(...)`.
- Produces in `tests/test_core.py`:
  - `FAMILIES`, name to `(kernel factory, options)`: "6+fam" `K.running_integral` with `oc.Form(extra=[oc.power(0.5, at=20 / 64)])`; "6+void" with `oc.power(-0.5, at=20 / 64)`; "6+inf" with `oc.power(-0.5, at=4.5 / 64)`; "6+r+fam" with `oc.Form(oc.power(1, at=0), extra=[oc.power(0.5, at=20 / 64)])`; "6+log" with `oc.power(0.5, at=20 / 64, logs=1)`; "9+fam" `K.logarithmic` with `oc.power(0.5, at=20.25 / 64)`; "12+fam" `K.abel` with `oc.power(-0.5, at=20.25 / 64)`;
  - `case` takes `FAMILIES`; `records_of` returns `[mixed.key(g.problem, g.families, g.offsets, g.order, g.settled, extra=g.extra)]` for a group with families (`g.order` from the sites); `same_sites` also compares `np.flatnonzero(found.void())` with `sorted(sites.void)`;
  - `FAST_FAMILIES`: the `FAMILIES` names at orders (1, 2, 6), n (order + 2, 60), start 0 and 0.5, theta 0.0 and 0.5, for the sites test.

- [ ] **Step 1: Write the failing tests**

The sites test runs also over `FAST_FAMILIES`. Add a test of `decode`: `decode(encode(v)) == v` for a nested canon of tuples, str, int and bool, and a ValueError for `b"\x09"`.

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_keys.py -k "finds_the_sites or decode" > $WS/task3-red.txt 2>&1; tail -15 $WS/task3-red.txt`
Expected: FAIL with `Fallback: extra families` on the `FAST_FAMILIES` cases and an ImportError of `decode`; the other cases pass.

- [ ] **Step 3: Implement decode and the problem key**

`decode` in `keys.pyx`, `problem_key` in `sites.pyx`, as the Interfaces block says.

- [ ] **Step 4: Implement void nodes, skips, plain nodes, avoid and blocked stencils**

As the Interfaces block says, removing the `analyse` gate row "extra families".

- [ ] **Step 5: Implement the absorber of one station**

As the Interfaces block says, after the usual sites of `correct`, in the order of `absorber_sites`.

- [ ] **Step 6: Rebuild and run the tests to verify they pass**

Run: the rebuild command, the command of Step 2, then `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_plan_digests.py > $WS/task3-green.txt 2>&1; tail -5 $WS/task3-green.txt`
Expected: PASS; a case with two stations is in `EXPECTED_FALLBACKS` with "several absorbers" until Task 4.

- [ ] **Step 7: Commit**

```bash
git add src/openconv/_core src/openconv/core.py tests
git commit -m "feat(core): find void nodes and the absorber of one station in the core"
```

### Task 4: Several stations, shared absorbers, mixed weights and the gate

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (absorbers, `merge_sites`), `src/openconv/_core/assemble.pyx` (`fetch` `:282-290`, `assemble`), `src/openconv/core.py` (`reason`)
- Test: `tests/test_core.py`, `tests/test_families.py`

**Interfaces:**
- Produces in the core: absorbers of every station in order, each taking the earlier ones as `Earlier.of(p, b - x, o, k, families=..., settled=..., extra=e)` (the `families`, `settled` and `("extra", n)` canon entries of `Earlier.canon`), with `mine` and `settled` of a station on a node inside the range as `absorber_sites` (`:869-871`); `merge_sites` groups absorbers by station, families, settled families and extra rows; the gate row "several absorbers" goes.
- Produces in `assemble.pyx`: a group of weight class 3 fetches `nsets * k + 1` doubles, and raises `Fallback("mixed weights past the guard")` where the last double exceeds `GUARD` (1e9, read from `mixed.GUARD` at import).
- Produces in `core.py`: `reason` without the row "extra families".
- Produces in `tests/test_core.py`: `MULTI_FAMILIES`: "6+two" with `oc.power(0.5, at=10 / 64)` and `oc.power(-0.5, at=33.5 / 64)`; "4+fam" `MULTI["4"]` with `oc.power(0.5, at=20.25 / 64)`; `FAMILY_PLANS`: "6+fam", "6+void", "6+inf", "6+r+fam", "6+log", "6+two", "4+fam" at (order, n) in ((1, 24), (2, 24), (6, 24), (2, 4), (6, 8)), (start, theta) in ((0, 0.0), (0.5, 0.5)); `SLOW_FAMILIES`, marked slow: every `FAMILIES` and `MULTI_FAMILIES` name at (order, n) in ((1, 60), (6, 60), (10, 24)), every start and theta, "12+fam" and "9+fam" there only.

- [ ] **Step 1: Write the failing tests**

The sites test runs also over the `MULTI_FAMILIES` names at the `FAST_FAMILIES` orders, the agreement test over `FAMILY_PLANS + SLOW_FAMILIES`. `test_summary_says_why_the_python_planner_took_a_plan` loses its "extra families" row, and a new parameter of `test_..._plans_in_the_core` (or a new test) asserts `planner: core` for its case. Add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_loud_absorber_falls_back_to_the_python_planner(monkeypatch):
    monkeypatch.setattr(mixed, "GUARD", 0.0)
    kernel, options = case("6+fam")
    with pytest.warns(UserWarning, match="amplify the rounding of the samples"):
        conv = oc.Conv(kernel, U(h=1 / 64, n=24), order=2, **options)
    assert planner(conv) == "planner: Python (mixed weights past the guard)"
```

`assemble.pyx` reads `GUARD` per call from `mixed`, so the patch reaches it. Add as well, after `tests/test_core.py:886-892`:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_plan_whose_stencil_checks_the_store_lacks_falls_back_and_stores_them(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    kernel, options = case("6+fam")
    first = oc.Conv(kernel, U(h=1 / 64, n=24), order=2, **options)
    second = oc.Conv(kernel, U(h=1 / 64, n=24), order=2, **options)
    assert (planner(first), planner(second)) == ("planner: Python (a record the store lacks)", "planner: core")
    same_matrix(second._corrections, first._corrections)  # noqa: SLF001
```

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "finds_the_sites or agree or summary or loud or stencil_checks" > $WS/task4-red.txt 2>&1; tail -15 $WS/task4-red.txt`
Expected: FAIL: "several absorbers" on the two-station cases, "extra families" on the plans and the store-miss test.

- [ ] **Step 3: Implement several stations and shared absorbers**

As the Interfaces block says.

- [ ] **Step 4: Implement the mixed records in the assembly and open the gate**

As the Interfaces block says.

- [ ] **Step 5: Rebuild, run the tests and the default suite**

Run: the rebuild command, the command of Step 2, then `PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -q -n 4 > $WS/task4-suite.txt 2>&1; tail -5 $WS/task4-suite.txt`
Expected: PASS. A test elsewhere that pins the Python planner for a data form with extra families now finds the core: give it the core's planner, and ledger each such change.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core src/openconv/core.py tests
git commit -m "feat(core): plan data forms with extra families in the core"
```

### Task 5: Times and documents

**Files:**
- Create: `$WS/timing.py` (not committed)
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (6.5 `:71-81`, Section 7 `:104-120`, a new Section 8.7 after 8.6, Section 9 `:237-243`), `docs/backends-and-accuracy.md`, `docs/reference/api.md`, `docs/reference/changelog.md`

- [ ] **Step 1: Time the new plans**

`$WS/timing.py` follows the M7c4a timing script (warm plans by the core and by the Python planner in one process, interleaved, best of 3 in each of 3 rounds, and the `execute` of one column) on `Uniform(h = 3 / n, n)` at order 6 for n = 2000 and 10^4, with two cases: the running integral with family `power(0.5, at=1.0)` at output shift 0.5, and Abel with family `power(-0.5, at=1.0 + 0.25 h)` at output shift 0.5. The first plan of each n, which solves the mixed weights, runs before the timing.

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -u $WS/timing.py > $WS/timing.txt 2>&1; cat $WS/timing.txt; uptime`
Expected: a row per case and n, `planner: core` for the core side, and results that agree within 1e-13 of the largest output.

- [ ] **Step 2: Update the documents**

Design 6.5: mixed weights and stencil checks are records of the store, under the keys "mixed" and "singular". Section 7: the reason "extra families" goes; a sentence on M7c4b (Section 8.7: void nodes, blocked stencils, absorbers and mixed weights plan in the core; the core decodes a canon for a problem's key; a loud absorber falls back). Section 8.7 takes the table of Step 1 in the form of 8.6. Section 9: M7c4b done. `backends-and-accuracy.md` and `api.md` add "extra families of a data form" to the list of what the core plans. The changelog adds, under "Plans and backends", one entry in that style with the times of Step 1 and the "cached" count of mixed weights.

- [ ] **Step 3: Check the documents**

Run: `NO_MKDOCS_2_WARNING=1 timeout 900 .venv/bin/mkdocs build --strict -d $WS/site > $WS/mkdocs.txt 2>&1; tail -3 $WS/mkdocs.txt; PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q tests/test_package.py > $WS/task5.txt 2>&1; tail -3 $WS/task5.txt`
Expected: the build passes, and the package tests pass.

- [ ] **Step 4: Commit**

```bash
git add docs
git commit -m "docs: record that extra families plan in the core"
```
