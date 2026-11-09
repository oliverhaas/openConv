# M7e10: First Plans in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A plan of the slice whose records the store lacks stays in the core: the Python planner walks only the outputs that need a record and puts the records into the store.

**Architecture:** `CoreSites.prime(outputs, void)` walks the given outputs with a `Primer` (a `Sites` whose `analyse` walks none) and solves the weights of its new groups, which puts every record into the store. The core calls it at a spacing or stencil-check miss during the analysis (`sites.fetch`, for the output in planning) and, after the analysis, for the first output of each group whose records the store lacks (`assemble.wanting`). A record still missing raises `Fallback` as before.

**Tech Stack:** Python 3.14, Cython 3, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 8.34 (with 6.5 step 4, 6.8, 6.9). Behavior reference: `trapezoid.Sites.output`, `Sites.weights`; the code is `src/openconv/core.py` (`CoreSites`), `src/openconv/_core/sites.pyx` (`plan_t`, `fetch`, `run`) and `src/openconv/_core/assemble.pyx` (`fetch`).

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e10-first-plans-in-the-core` is a worktree at `$SP/wt-probe9` with its own `.venv`. Facts probed on `8a57b6a`, 2026-11-09:
- A core group's records follow from its first site (`list_records`): one per tuple of `tables.powers` for a group with rows, else one. `group.values[1]` is the output of the first site.
- `sites.fetch(plan_t *P, key, length)` (with gil) reads the spacing records of `spacing()` and the stencil checks of `singular_check()`; `run()` calls `output(P, i)` for each output.
- `Sites.output(i)` reads and puts spacing records and stencil checks through `stored.solved`; `Sites.weights(group, chunk, solved)` puts the weights. `Sites.void` grows across outputs, and `Sites.output` reads it into `blocked`.
- `Store.put` never overwrites a key; with `limit=1` and no room it keeps nothing and warns "openconv keeps no more solved weights in memory".

Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports. Rebuild after each `.pyx` change (`timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.sites, openconv._core.assemble"`) and never during a pytest run. Run tests with `OPENCONV_TEST_CACHE=$SP/m7e10/cache PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q`.

## Global Constraints

- Section 6.8: the sites and $C$ of a core plan stay the core's; the walk only fills the store.
- Section 6.9: an error that the walk raises reaches the caller unchanged, as from the Python planner.
- The reason "a record the store lacks" stays for a record that the store still lacks after the walk.

## Review Focus

1. **Void nodes that differ by output** (extra families): the Primer takes the core's void nodes so far, not those of the Python walk at that output; a stencil that differs gives a miss and the Python planner, never other weights. Test: `test_a_first_plan_whose_stencil_checks_the_store_lacks_stays_in_the_core` (Task 2, kernel `6+fam`).
2. **A store at its limit**: the walk puts nothing, the core reads nothing, and the plan goes to the Python planner with the reason, without a second walk of the same output. Test: `test_a_store_that_keeps_no_records_hands_the_plan_to_python` (Task 1).
3. **An error inside the walk** (an absorber that finds no regular stencil, `tests/test_families.py:220`): the `ValueError` passes through `sites.fetch` (`except -1 with gil`) and `CoreSites.analyse` unchanged. Test: the existing test in `tests/test_families.py`, run with an empty cache folder in Task 2.
4. **Parity plans**: the Primer takes the plan's `first`, `start`, `images` and `sampled`. Test: `test_a_first_plan_with_parity_stays_in_the_core` (Task 2).
5. **Threads on an empty store**: each plan has its own Primer; the store's lock keeps records whole. Test: `test_first_plans_from_threads_stay_in_the_core` (Task 2).

---

### Task 1: Records after the analysis

**Files:**
- Modify: `src/openconv/core.py` (new class `Primer`; `CoreSites.__init__`, `CoreSites.prime`, `CoreSites.analyse`)
- Modify: `src/openconv/_core/assemble.pyx` (new `wanting`)
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: `assemble.wanting(analysis: Analysis, store: Store) -> list[int]`, the first output of each group with a record that `store.fetch` misses, sorted, each once.
- Produces: `CoreSites.prime(self, outputs: list[int], void: np.ndarray) -> None` (void: one `uint8` per node, nonzero where void); no-op for an empty list. `CoreSites.primer: Primer | None`.
- Produces: `Primer(Sites)` with `analyse()` that walks none and `prime(outputs: list[int], void: set[int]) -> None`: sets `self.void`, walks each output it has not walked, then calls `self.weights(group, chunk, self.solved)` for every chunk of each group it has not solved.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py` rename and change three tests; each keeps its body except the planner line and the name:

```python
def test_a_first_plan_of_a_later_problem_stays_in_the_core(tmp_path, monkeypatch):  # was ..._hands_the_next_plan_to_the_core
    ...
    assert (planner(first), planner(second)) == ("planner: core", "planner: core")


def test_a_first_plan_of_a_log_kernel_stays_in_the_core(tmp_path, monkeypatch):  # was test_a_store_miss_of_a_log_kernel_...
    ...
    assert (planner(first), planner(second)) == ("planner: core", "planner: core")


def test_a_first_plan_whose_weights_the_store_lacks_stays_in_the_core(tmp_path, monkeypatch):  # was ..._hands_the_plan_to_python_...
    ...
    assert (planner(first), planner(second)) == ("planner: core", "planner: core")
```

After the third, add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:openconv keeps no more solved weights")
def test_a_store_that_keeps_no_records_hands_the_plan_to_python(tmp_path, monkeypatch):
    full = Store(None, tmp_path, limit=1)
    monkeypatch.setattr(stored, "store", lambda: full)
    conv = oc.Conv(K.abel(), GRID, order=7)
    assert planner(conv) == "planner: Python (a record the store lacks)"
```

with `from openconv._core.store import Store` among the imports.

- [ ] **Step 2: Run them to verify the renamed tests fail**

Run: `... -m pytest tests/test_core.py -k "first_plan or keeps_no_records"`
Expected: the three renamed tests FAIL on the planner tuple (`'planner: Python (a record the store lacks)'` first). The new store test passes already: it pins that priming keeps the fallback (Review Focus 2); ledger it. A renamed test whose analysis misses a spacing record or a stencil check still fails after Step 3: move it to Task 2 with a ruling.

- [ ] **Step 3: Implement `wanting` and the priming before `assemble`**

`wanting` in `assemble.pyx` before `left_out`: for each group, the first record whose `store.fetch` returns 0 adds `int(group.values[1])`; free each found record. `CoreSites.__init__(self, kernel, grid, **arguments)` keeps `(kernel, grid, arguments)` before `super().__init__`. `CoreSites.analyse` calls `self.prime(wanting(analysis, stored.store()), analysis.void())` right after `analyse(self)`, before `self.void` is set. `prime` builds the Primer once per plan from the kept arguments and passes `set(np.flatnonzero(void).tolist())`.

- [ ] **Step 4: Rebuild and run the tests**

Run: rebuild, then `... -m pytest tests/test_core.py -k "first_plan or keeps_no_records or store_miss or stencil"`
Expected: PASS, apart from tests moved to Task 2 by a ruling.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/core.py src/openconv/_core/assemble.pyx tests/test_core.py
git commit -m "perf: solve the records of a first plan for the outputs that need them, and keep the plan in the core"
```

### Task 2: Records during the analysis

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`plan_t.now`, `run`, `fetch`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `CoreSites.prime(outputs, void)` from Task 1, called from `sites.fetch` as `P.sites.prime([P.now], numpy array of P.r.voids)`.
- Produces: `plan_t.now`, the output in planning, set by `run()` before `output(P, i)`.

- [ ] **Step 1: Write the failing tests**

Rename `test_a_plan_whose_stencil_checks_the_store_lacks_falls_back_and_stores_them` to `test_a_first_plan_whose_stencil_checks_the_store_lacks_stays_in_the_core`, its planner tuple `("planner: core", "planner: core")`. Add, each with `@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")` and the empty store of the tests above (`monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))`, `monkeypatch.setattr(stored, "shipped", lambda: None)`):

```python
def test_a_first_plan_walks_few_outputs(tmp_path, monkeypatch):
    walked = []
    output = Sites.output
    monkeypatch.setattr(Sites, "output", lambda self, i: walked.append(i) or output(self, i))
    conv = oc.Conv(K.riesz(0.3), U(h=1 / 1999, n=2000))
    assert planner(conv) == "planner: core"
    assert len(walked) <= 100


def test_a_first_plan_with_parity_stays_in_the_core(tmp_path, monkeypatch):
    options = {"order": 7, "output_shift": 0.5, "parity": "odd"}
    conv = oc.Conv(K.hilbert(), GRID, **options)
    assert planner(conv) == "planner: core"
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(K.hilbert(), GRID, **options)
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001


def test_first_plans_from_threads_stay_in_the_core(tmp_path, monkeypatch):
    with ThreadPoolExecutor(4) as pool:
        convs = list(pool.map(lambda _: oc.Conv(K.abel(), GRID, order=7), range(4)))
    assert {planner(conv) for conv in convs} == {"planner: core"}
    for conv in convs[1:]:
        same_matrix(conv._corrections, convs[0]._corrections)  # noqa: SLF001
```

- [ ] **Step 2: Run them to verify they fail**

Run: `... -m pytest tests/test_core.py -k "first_plan"`
Expected: the stencil-check test and `test_a_first_plan_walks_few_outputs` FAIL on the planner (`'planner: Python (a record the store lacks)'`). The parity and threads tests fail where their analysis misses a spacing record or a stencil check, else pass already (ledger which).

- [ ] **Step 3: Implement the priming at a miss**

`plan_t` gets `Py_ssize_t now  # the output in planning` after `nout`; `run()` sets `P.now = i` before `output(P, i)`. In `fetch`, at a miss, call `getattr(<object>P.sites, "prime", None)` with `[P.now]` and `np.array(<uint8_t[:P.r.n]>P.r.voids)` where it is not None, then fetch again; a second miss fails with "a record the store lacks" as before.

- [ ] **Step 4: Rebuild and run the tests, and the walk's error with an empty cache folder**

Run: rebuild, then `... -m pytest tests/test_core.py -k "first_plan or keeps_no_records"` and `OPENCONV_CACHE_DIR=$(mktemp -d -p $SP/m7e10) ... -m pytest tests/test_families.py`
Expected: PASS; the absorber test of `tests/test_families.py` raises its `ValueError` (Review Focus 3).

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/sites.pyx tests/test_core.py
git commit -m "perf: read the spacing records and stencil checks of a first plan from a walk of the output in planning"
```

### Task 3: Timings and docs

**Files:**
- Create: `$SP/m7e10/first.py` (not committed)
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 8.34), `docs/reference/changelog.md`, `docs/backends-and-accuracy.md:171`

- [ ] **Step 1: Time first and later plans, master against the branch**

`first.py n`: with a fresh `OPENCONV_CACHE_DIR` (`tempfile.mkdtemp` under `$SP/m7e10`), plan `oc.Conv(oc.kernels.riesz(0.3), oc.grids.Uniform(h=1 / (n - 1), n=n))` twice and print both times and both planner lines. Run it for n = 2000, 20000 and 100000 with master (`/home/ohaas/phd/openConv/.venv/bin/python`, `PYTHONPATH=/home/ohaas/phd/openConv/src`) and with the branch, interleaved, under `$P2`, with no suite running.
Expected: on the branch both planners are "core" and the first plan at $10^5$ takes less than 3 times the later one (the gate of Section 8.34); on master the first planner is Python.

- [ ] **Step 2: Docs**

Section 8.34 gets the table (n, master first, branch first, later). The changelog gets an entry under "Plans and backends" after the last one: the symptom (a first plan of a kernel without shipped weights took 19.7 s at $10^5$ against 0.43 s for a later one), the figures, "No action is needed", then the mechanism. `docs/backends-and-accuracy.md:171`: "a record the store lacks" now names a store that keeps no more records, not a first plan.

- [ ] **Step 3: Check and commit**

Run: `uv run --no-sync ruff check . && uv run --no-sync ruff format --check . && uv run --no-sync mkdocs build --strict -d $SP/m7e10/site`
Expected: clean.

```bash
git add docs/superpowers/specs/2026-11-01-compiled-core-design.md docs/reference/changelog.md docs/backends-and-accuracy.md
git commit -m "docs: time first plans in the core"
```
