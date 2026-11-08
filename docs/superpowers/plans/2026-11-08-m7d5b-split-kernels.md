# M7d5b: Split Kernels in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Plans of a split `Sampled` kernel run in the core: range ends past the reach of the split leave its members in $u$, and the absorbers of the data's extra families past that reach hold only the usual sites near their stations, such as `chain_kernel` of `test_sampled.py` with `data=Form(extra=[log(at=0)])`. This is the second plan of M7d5 of design Section 9; after it no `Sampled` or `Bound` kernel falls back.

**Architecture:** `analyse` sends every split kernel to Python with "a split kernel". With that row off, a probe found the core's $C$ equal to Python's for every split row without absorbers once `left_by_end` has the split clause of `Sites.left_by_end`; the rows with absorbers then fall back with "a record the store lacks", since the core's absorbers hold every usual site where `Sites.dropped` keeps only the ones near a station. Task 1 adds the split clause and keeps the absorber rows a fallback; Task 2 ports `Sites.absorbers` and `Sites.dropped`: the kept sites, the place at $y$ moved into $u$, and the redo with every usual site where a stencil comes within `order + 2` steps of $y$.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, GMP and MPFR, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 6.8, 7, 8 and 9; spec 6.4 of openConv (Sampled kernels, the split), 9.4 (extra families, absorbers). Behavior reference: `src/openconv/trapezoid.py` (`Sites.__init__`: `split_reach`; `Sites.left_by_end`, `Sites.kept`, `Sites.absorbers`, `Sites.dropped`, `Sites.absorber_sites`), `src/openconv/kernels/sampled.py` (`Sampled.bind`, `_split`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `a41a08d` (M7d5a) with `p1.py`, `p2.py` and `p3.py` in the session scratchpad's `m7d5b` folder, 2026-11-08:
- `Sites.split_reach` is `max(round(kernel.reach / grid.h), order + 2)` in steps where the kernel is a `Bound` with a `reach`, else None. A split kernel has no families of its own; its members are factors at $r = y$, one per term after the samples' term.
- With `analyse`'s row off and the split clause in `left_by_end` (`P.split`, the reach in steps, -1 without a split; the clause as `Sites.left_by_end`'s second line), the split rows of `test_sampled.py` without absorbers plan in the core: `test_sampled_takes_an_extra_family_of_its_samples` (WIDE), `test_a_split_sampled_kernel_beats_its_samples_alone` at both shifts, dense and FMM, the "x" rows of `test_sampled_reads_no_sample_where_its_family_is_infinite` and `test_sampled_lists_the_meetings_of_its_families`: $C$ equal, results within $4.8 \times 10^{-16}$ of the largest output. Without the clause they fall back with "a record the store lacks".
- The chain rows (`test_a_split_sampled_kernel_holds_the_order_of_its_plan`, odd parity, $n = 65$ and 129; the slow `test_a_split_sampled_kernel_keeps_the_factor_at_y_where_an_absorber_stencil_comes_near_y`, $h = 1/8$, $n = 33$) still fall back with "a record the store lacks". Counting the paths of `Sites.absorbers`: chain odd at 33 and 65 takes the dropped absorbers at every output, with no usual site kept and the place at $y$ moved; chain on $[0, 4]$ at $h = 1/8$, $n = 33$, order 6 takes them at 14 outputs and redoes 20; at $h = 1/4$, $n = 17$, order 4 at 6 and redoes 4; at order 6 it redoes every output; at $h = 1/8$, order 4 it takes them at every output.
- Since a split kernel has no factors but its members, the only place whose kernel part is not trivial is the place at $y$: `moved` holds at most that place.
- `Sites` of the chain rows builds in under 0.1 s; their cold Python plans took 31 to 119 s, the other split rows 11 to 39 s.

Tests and scripts run throttled and in a memory cap. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev; export CPATH=$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$GM/usr/lib/x86_64-linux-gnu
```

`P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. Rebuild with `timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble, openconv.weights._problem"`, never while a pytest runs in the tree, and run tests with `OPENCONV_TEST_CACHE=<folder> PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider ...`.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan. Split reach: `Sites.split_reach`. Member: a factor of a split kernel at $r = y$. Kept site: a usual site of the term within split reach of a station. Moved place: a place that a usual site holds, no kept site holds, and whose kernel part is not trivial.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks.
- Plans the core took on M7d5a's head stay bit for bit: a plan without a split kernel takes every path it took there.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7d5b-split-kernels` from `master` after M7d5a. Commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A stencil near $y$** (Task 2): an absorber of the dropped path whose stencil comes within `order + 2` steps of $y$. Expected: the absorbers of that output are built again with every usual site, and nothing of the first try stays in the plan's arrays. Test: the chain sites rows at $h = 1/4$ and $1/8$, order 4 and 6, which take both paths.
2. **A kept site that holds the factor at $y$** (Task 2): `Sites.dropped` returns None where a kept site's whole problem has a member at $y$. Expected: the absorbers with every usual site. Test: the chain sites rows compare every output with Python's; Step 5 of Task 2 counts the outputs of each path per row.
3. **A member and a data factor at one place** (Task 2): chain odd, with `log(at=0)` of the data at the output $y = 0$. Expected: the place's data part in the absorbers' data, its whole factor in their loose powers, as Python. Test: the "chain odd" row of the plan test.
4. **An infinite member** (Task 1): $|x|^{-1/2}$ at $y$ with a placeholder sample of $10^{300}$ on the FMM. Expected: no sample read there. Test: the "x inf" rows of the sites test and of the plan test.
5. **A singular moved place** (Task 2): Python's `bad` takes `singular(loose)`, which the core does not compute. Expected: equal stencils, since a stencil that would take the node at $y$ comes within `order + 2` steps of $y$ in both planners and is redone. Test: no row can tell the two apart; the ledger records the argument as a ruling for the reviewer.

**Spec changes for review:** Sections 7, a new 8.22 and 9, as Task 3, Step 2 lists them.

---

### Task 1: Range ends leave members past the split reach

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`plan_t`, `analyse`, `left_by_end`, `absorbers`), `src/openconv/_core/sites.pxd` only if `plan_t` lives there
- Test: `tests/test_core.py`; `tests/test_sampled.py` runs unchanged

**Interfaces:**
- Consumes: `planner`, `same_matrix`, `same_sites`, `same_taus`, `infinite`, `log_family`, `OWN_CASES`, `PLAN_EPS`, `SAMPLED_GRID` of `tests/test_core.py`; `with_family`, `lattice`, `smooth`, `WIDE` of `tests/test_sampled.py`.
- Produces: `plan_t.split` (`int64_t`, the split reach in steps, -1 without a split); `fail(b"a split kernel")` in `absorbers` where `P.split >= 0`, which Task 2 removes; `SPLIT_CASES` in `tests/test_core.py`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, after `test_a_sampled_kernel_with_families_plans_in_the_core_or_raises`:

```python
SPLIT_CASES: dict[str, tuple[Any, Any, Any]] = {
    "x log": (log_family, SAMPLED_GRID, None),
    "wide": (lambda g, theta: ts.Sampled(ts.with_family(ts.lattice(g, theta), 1 / 8), form=...), ts.WIDE, None),
    "x inf": (infinite(0), ts.WIDE, None),
    "ones": OWN_CASES["ones"],
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "order", "theta"), thin(itertools.product(SPLIT_CASES, (4, 6), (0.0, 0.5))))
def test_the_core_finds_the_sites_of_a_split_kernel(name, order, theta):
    make, grid, data = SPLIT_CASES[name]
    kernel = make(grid, theta).bind(grid, theta, order=order, eps=PLAN_EPS)
    sites = Sites(kernel, grid, order=order, theta=theta, data=data)
    assert sites.split_reach is not None
    same_sites(sites)
    same_taus(sites)
```

The form of "wide" is `oc.Form(extra=[oc.power(2, at=0, logs=1)])`, as in `test_sampled_takes_an_extra_family_of_its_samples`. Wrap the product as `thin` wants it; skip a row where binding or `Sites` raises `ValueError`, as the kernel-families test does. Then `test_a_split_kernel_plans_in_the_core`, parametrized over "x log" at shift 0 dense, "x log" at shift 0.5 FMM and "x inf" with placeholder $10^{300}$ on the FMM, order 6: forced Python first, then the core, `planner(conv) == "planner: core"`, `same_matrix` and the results within `1e-13 * (max|want| + |C| @ |f|)` of Python's, as the kernel-families plan test does.

- [ ] **Step 2: Run them to make sure they fail**

Run: `OPENCONV_TEST_CACHE=$SP/m7d5b/cache $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "split_kernel"`
Expected: FAIL with `Fallback: a split kernel` in the sites test and `planner: Python (a split kernel)` in the plan test.

- [ ] **Step 3: Leave members past the split reach**

Add `int64_t split` to `plan_t` after `reach`; set it in `analyse` from `sites.split_reach` (-1 for None). In `left_by_end`, keep the leavable test and add the split clause of `Sites.left_by_end`: distance at least `P.split` steps, rank KERNEL, a trivial data part, no pairs and no lift. Drop the "a split kernel" row of `analyse` and call `fail(b"a split kernel")` at the start of `absorbers` where `P.split >= 0`. Update the docstring of `left_by_end`.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: the command of Step 2, then `OPENCONV_TEST_CACHE=$SP/m7d5b/cache PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_sampled.py tests/test_meetings.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/sites.pyx tests/test_core.py
git commit -m "feat: leave the members of a split kernel past its reach in the core"
```

### Task 2: Absorbers past the split reach

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`plan_t`, its allocation and `free`, `absorbers`, `absorber`, `check_nodes`, a new `dropped`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `plan_t.split`, `SPLIT_CASES` and the plan test of Task 1; `chain_kernel`, `chain_data` of `tests/test_sampled.py`.
- Produces: `cdef bint dropped(plan_t *P, size_t first, size_t usual, int count) except -1 nogil`; `plan_t` arrays `size_t *early` (the found indices of an absorber's earlier sites: the kept usual sites, then the absorbers before it), `nkept`, `char *mv` (per place: 1 held by a kept site, 2 moved), `int *moved` and `nmoved`.

- [ ] **Step 1: Write the failing tests**

Add to `SPLIT_CASES` a chain kernel with its data, `lambda g, _: ts.chain_kernel(g, g.n)` with `oc.Form(extra=[oc.log(at=0)])`, on `U(h=1/4, n=17)` as "chain 17" and on `U(h=1/8, n=33)` as "chain 33"; give the sites test the rows ("chain 17", 4, 0.0), ("chain 17", 6, 0.0), ("chain 33", 4, 0.0) and ("chain 33", 6, 0.0) next to the product of Task 1, which keeps its shift rows for the other cases. Add to the plan test the row "chain odd": `chain_kernel` on `U(h=4/64, n=65)` with `2 * n - 1` samples, order 6, `parity="odd"`, data `Form(extra=[log(at=0)])`, executed on `chain_data(grid.r)`; and the slow row "chain 33" with `grid.n` samples, order 6, no parity.

- [ ] **Step 2: Run them to make sure they fail**

Run: `OPENCONV_TEST_CACHE=$SP/m7d5b/cache $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "split_kernel" -m ""`
Expected: FAIL with `Fallback: a split kernel` on the chain rows; the rows of Task 1 pass.

- [ ] **Step 3: Port `Sites.dropped` and `Sites.absorbers`**

`dropped` returns False where `P.split < 0` or a station lies within split reach of $y$ (`P.known[0]`). Otherwise it fills `P.early` with the found indices of the kept sites, in their order; returns False where a kept site's whole problem (its own factor, lifted factors and product merged, as `check_nodes` builds it) has a factor at $y - x$ with no lift that is not trivial; marks in `P.mv` every place a kept site holds (its place and pairs, the places of its earlier sites and their pairs, and its `done` held places); and lists in `P.moved`, in the order of the usual sites and of what each holds, the unmarked places whose `kernel_part` is not trivial, marking them 2. A moved place with pairs, or a pair, fails with "a split kernel".

`absorber` reads its earlier sites from `P.early` (the kept sites, then the absorbers before it) wherever it reads `found[first + n]` now, also in `check_nodes` and the theta check; an earlier site is a usual one for `n < P.nkept`. It takes `near` from the `done` entries of the kept sites, skips the outer places marked 2 in its outside points and helds, takes the place flats of the kept sites only, adds the moved real places to its loose powers after the distant ones (where not `bare`), and in its data skips the places and pairs of the kept sites and the outer places not marked 2.

`absorbers` saves `nfound`, `nfacs`, `nearls`, `nhelds`, `nlooses` and `noffs`, and where `dropped` holds builds every absorber from the kept sites. Where each absorber's stencil `[base + offs[0], base + offs[-1]]` lies at least `P.k + 2` steps from $y$ on one side, it returns; otherwise it restores the counts, clears `P.mv`, sets `P.early` to every usual site and builds the absorbers again, as now. Remove the fail of Task 1.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: the command of Step 2, then `OPENCONV_TEST_CACHE=$SP/m7d5b/cache PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q -m "" tests/test_sampled.py -k "split or chain"`
Expected: PASS.

- [ ] **Step 5: Probe**

Rerun `p1.py` of the `m7d5b` folder unpatched. Expected: every row names `planner: core`, with $C$ within $10^{-16}$ and results within $10^{-13}$ of the largest output. Count with `p2.py` the outputs of each path of `Sites.absorbers` for the chain sites rows, and ledger them.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/sites.pyx tests/test_core.py
git commit -m "feat: plan the absorbers past the reach of a split kernel in the core"
```

### Task 3: Timing and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 7, 8, 9), `docs/backends-and-accuracy.md`, `docs/reference/changelog.md`

- [ ] **Step 1: Time warm plans**

Fill a fresh cache folder with one cold plan of each case, then time on a quiet machine, interleaved, best of 3 in each of 3 rounds, warm plans by the core and by the forced Python planner: `Sampled(with_family(lattice(grid, 0), 2), form=Form(extra=[power(2, at=0, logs=1)]))` on `Uniform(h=3/n, n)` at order 6, shift 0, at $n = 2000$ and $10^4$; and `chain_kernel` with `data=Form(extra=[log(at=0)])`, odd parity, on `Uniform(h=4/(n-1), n)` at order 6, at $n = 257$ and 1025. Record the times of the cold fills; a cold fill past 30 minutes drops that size, with a ruling.

- [ ] **Step 2: Write the docs**

Spec Section 7: add "Since M7d5b (Section 8.22) the core also plans split kernels" and drop the sentence that a split kernel falls back. A new Section 8.22: the table of Step 1, the probes of Paths and Step 5 of Task 2, and what the split changes in the core (`P.split` in `left_by_end`, the kept sites and moved place of the absorbers, the redo). Section 9: M7d5b, split kernels (Section 8.22). `docs/backends-and-accuracy.md`: the example reason "a split kernel" goes. Changelog, symptom first: plans of split `Sampled` kernels took the Python planner, and `summary()` named "a split kernel"; they now run in the core, with the times.

- [ ] **Step 3: Check and run the suite**

Run: `timeout 900 nice --adjustment=19 .venv/bin/ty check --python .venv src tests`, `uv run ruff check . && uv run ruff format --check .`, `uv run mkdocs build --strict -d $SP/m7d5b/site`, and the default suite: `OPENCONV_TEST_CACHE=$SP/m7d5b/cache PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4`
Expected: no diagnostics, no ruff finding, a strict build, and the suite passes.

- [ ] **Step 4: Commit**

```bash
git add docs
git commit -m "docs: record split kernels in the core"
```
