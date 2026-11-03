# M7c2: Kernels of Several Terms and Kernels with a Value in the Compiled Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The second plan of M7c (design Section 9): plans of kernels of several terms and of kernels with a value on Uniform grids (the built-ins 4, 14 at m >= 2, 18 and 19, and user kernels of that kind) planned by the core, with their sites, C and T in C.

**Architecture:** Task 1 gives the core's kernel every term: `Kern` holds one `kern_t` per term, sums them as `Kernel.by_terms` does, calls a value as a Python callback per block, and passes the FMM the union of the curves of all terms. Task 2 runs the sites of each term in `_core/sites.pyx` as `Sites.output` does, with one `left` and one set of pinned pairs per output, and merges the sites of all terms at a range end as `Sites.merge` does. Task 3 takes the coefficient of each group's term, or the value, in the assembly, and checks that the terms add up to the value as `Sites.corrections` does. Task 4 lifts the gate, times the new plans and updates the documents.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design), Sections 5, 6.3, 6.4, 6.8, 6.9, 7, 8 and 9 (M7c); the core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 6.2 (rule 3), 10 and 17. The behavior reference is `src/openconv/trapezoid.py`: `Sites.output`, `term`, `merge`, `within`, `keep`, `plain`, `corrections`, `smooth`, `check_value`, `curves` and `points`, and `src/openconv/kernels/terms.py` (`Kernel.__call__`, `by_terms`). Line numbers below are those of `5a0f2e2`.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on `5a0f2e2`:
- `core.reason` (`core.py:57-58`) sends kernels with a value ("a kernel with a value") and of several terms ("a kernel of several terms") to Python; `analyse` (`_core/sites.pyx:1626-1627`) repeats both rows. Under these rows today: kernels 4, 18-0, 18-1, 18-2, 19-1 and 20 (a value), 14-2 and 14-4 (two terms). Kernel 17 has "a principal value" and kernel 20 log factors as their next reasons, so both stay in Python until M7c3.
- `Sites.output` (`trapezoid.py:389-421`) builds one `left` per output for all terms (range ends, the nodes of the real located points of every term, and `x_y` where any term's support is not "all"), runs `term` for each term per round, pins the union of the spoiled pairs of all terms and repeats while that union is not empty, then calls `keep(merge(i, found))`. Without data forms, `keeps` stays empty and the dry round does not run, so these are the only couplings of the terms.
- `Sites.merge` (`trapezoid.py:1017-1040`) joins the sites of all terms at one place when there is one per term, their `shape` (problem key, base, offsets and held places with their x and factors) is equal, every held factor is trivial (no data here) and `within(i, base + offsets)` holds for `{kernel.support, *term supports}`. The joined site has `term=None` and no loose powers; its u takes `kernel(y, r)` (`smooth`, `trapezoid.py:1260-1283`).
- `Sites.corrections` (`trapezoid.py:1488-1519`) runs `check_value` on the entries of the sites of single terms in the order of their numbers, then on the plain nodes of single terms, before the weights, where the kernel has a value.
- With kernel 4 at n = 60, order 6, the Python planner keeps sites of term 0, of term 1 and joined ones (groups `{0: 2, 1: 16, None: 2}`, sites `{0: 12, 1: 70, None: 108}`); 14-2, 14-4, 18 and 19 never merge, and a user kernel of a value or of three terms merges only at order 19.
- Warm Python plans at n = 2000, order 6, `Uniform(h = 3 / (n - 0.5), n, start = h / 2)`: kernel 4, 794 ms; 14-2, 1525 ms; 14-4, 1646 ms; 18-0, 708 ms; 18-2, 852 ms; 19-1, 2149 ms.
- `_core/kernel.pyx` `describe` (`:239-271`) reads `kernel.terms[0]` only; `Kern.values` (`:179-202`) evaluates one term; `fmm.pyx` `clear` (`:270`) reads `K.curves`, `K.curve_a` and `K.curve_b` of that one `kern_t`. `Sites.points` (`trapezoid.py:1555-1574`) gives `support` = `kernel.support` where a value is given, else the one support of all terms or "all"; `Sites.curves` gives the non-polynomial powers of all terms, deduplicated, and the diagonal where any term's support is not "all".
- `_core/assemble.pyx` (`:224-226`) calls `kernel.terms[0].coefficient_at` once on all entries, outside `np.errstate`.

Tests and scripts run throttled and in a memory cap, because the machine is shared and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-03-m7c2-several-terms-and-values
```

`P2` is for probes and single test files, `P6` for the default suite with `-n 4` (about 25 minutes). `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed; never run it while a pytest runs in the background. Rebuild with `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble"` and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`.

**Terms.**
- Core plan, Python plan, Fallback, agree: as in the M7b2 plan (`docs/superpowers/plans/2026-11-01-m7b2-core-sites.md`, Terms).
- Whole kernel: a kernel of several terms or with a value, where `Sites.merge` and `Sites.plain` can join the terms (`whole` in `Sites.plain`).
- Joined site: a site of term -1 in C, `term=None` in Python, whose u takes the kernel as a whole.
- Criterion 4: the bound of `Reference.check` in `tests/test_fmm.py`.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state.
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself. The core never warns. A `ValueError` that a method `CoreSites` inherits from `Sites` raises (`check_value`, `not_finite`) is the Python planner's own message and stays.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks. Python runs per plan, per term of a block and per batch of pairs: callable coefficients and values are called on whole NumPy blocks.
- Floats: extensions build with `-ffp-contract=off` and `-fno-math-errno`. A value is the Python callable's own result on the block, so T of a kernel with a value is bitwise `Sites.kernel_in_t`; the terms of a kernel without a value add in their order, from 0, as `Kernel.by_terms` adds them.
- No FFT anywhere; it is never a fast path.
- Upper limits (user rule 2026-09-30): every count and size has a `MAX_` constant or is bounded by one. `MAX_TERMS` (1000) and `MAX_FACTORS` (16) bound the terms and their factors; the FMM's curves get `MAX_CURVES` = 64.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: a hook checks each `git commit` against the lines the branch adds in `*.py` and `*.md` files: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7c2-several-terms-and-values` from an up-to-date master (`git pull` first), commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **Terms that do not add up to the value** (Task 3). A user kernel whose value is twice its term, and two terms that cancel to a value of 0, must raise in the core the `ValueError` of `check_value` with the Python planner's text, not plan. `test_the_core_checks_that_the_terms_add_up_to_the_value` pins both.
2. **Merges at mixed supports** (Task 2). A range end whose stencil crosses `r = y` must not merge where one term's support is "r > y" and another's "r < y"; the user kernel "mixed" and kernels 18 run in `test_the_core_finds_the_sites_of_the_python_planner` at start 0 and 0.5, theta 0 and 0.5.
3. **A value or a coefficient that returns complex values or raises** (Tasks 1 and 3). The assembly turns the `ValueError` of `coefficient_at` into `Fallback`, so the Python planner raises its own error; through `oc.Conv`, `check_flags` raises first. `test_a_complex_coefficient_leaves_the_core` pins the first.
4. **Terms that cancel** (Tasks 1 and 3). Kernel 4 near `r = y`: joined sites take `kernel(y, r)`, and T of a kernel with a value is bitwise `kernel_in_t`, so no digits go. `test_the_core_kernel_of_several_terms_agrees_with_numpy` asserts the value case bitwise, and the agreement test covers kernel 4's C.
5. **Many terms and curves** (Task 1). A kernel of 40 terms with distinct points has 40 curves: `describe` keeps them up to `MAX_CURVES`, and past it raises `Fallback("a kernel past MAX_CURVES curves")`, which `_build` turns into a Python plan. `test_a_kernel_past_max_curves_leaves_the_core` pins it.

## Spec changes for review

1. **The gate** (Task 4, design 7). Kernels of several terms and kernels with a value plan in the core; `core.reason` and `analyse` lose their rows "a kernel with a value" and "a kernel of several terms", and `summary()` names the next reason for the others (kernel 20: "log factors").
2. **Values and callable coefficients stay Python callbacks** (Tasks 1 and 3, against design 6.4, "Built-in kernels carry C implementations"). A value is called once per block of T and once on the entries of the joined sites in the assembly; a callable coefficient once per term and block. The built-ins' values are NumPy formulas whose cost per block is small against the plan.
3. **Sites of every term and their merge in C** (Task 2, design 6.3). `_core/sites.pyx` runs the terms of an output in order with one `left` and one set of pinned pairs, numbers each site with its term, and merges the sites of all terms at a range end as `Sites.merge` does; joined sites form groups of term -1, which `Analysis.term(g)` gives as None.
4. **`Sites.check_terms`** (Task 3). The check of `Sites.corrections` on the entries of single terms and the plain nodes of single terms moves into `Sites.check_terms(i, j, plain)`, which `Sites.corrections` and `CoreSites.corrections` call, so both planners raise the same error at the same pair.
5. **The curves of the core FMM** (Task 1, design 6.6). The C FMM tests far pairs against the union of the curves of all terms, deduplicated by point, and the diagonal where any support ends at y, as `Sites.curves` gives them; past `MAX_CURVES` = 64 the plan goes to Python.
6. **Kernels 17 and 20 move to M7c3** (Task 4, design 9). Their principal value and their log factors are M7c3's; M7c2 takes 4, 14 at m >= 2, 18 and 19.
7. **Descriptive changes:** design Sections 7, 8.3 (new: the times of Task 4) and 9, core spec 10 and 17, `docs/backends-and-accuracy.md`, `docs/reference/api.md` and the changelog.

---

### Task 1: The core's kernel of every term, and of a value

**Files:**
- Add to git: `docs/superpowers/plans/2026-11-03-m7c2-several-terms-and-values.md`
- Modify: `src/openconv/_core/kernel.pxd`, `src/openconv/_core/kernel.pyx:176-271`, `src/openconv/_core/kernel.pyi`, `src/openconv/_core/fmm.pyx:22`, `:270-283` and `:507`
- Test: `tests/test_core.py`

**Interfaces:**
- Produces in `kernel.pxd`: `kern_t` is one term (coefficient, constant, m, support, count, factors), without curves; `ctypedef struct curves_t: int count; double a[MAX_CURVES]; double b[MAX_CURVES]` with `MAX_CURVES = 64`; `cdef class Kern` holds `kern_t *K` (one per term, freed in `__dealloc__`), `int nterms`, `curves_t curves`, `object terms` (the kernel's terms, for callable coefficients) and `object value` (the kernel where it has a value, else None). `Kern.values(...)` keeps its signature.
- Produces: `Kern.values` takes, where `value` is set, `self.value(y, r)` on the block under `np.errstate(all="ignore")`, copied into `out`; with one term, the path of today; with several, `out` set to 0 and each term's `kern_outer` (its own callable coefficient on the block) into a scratch block added to `out` in term order.
- Produces: `Kern.curves() -> list[tuple[float, float]]`, the `(a, b)` of its curves, in the `.pyx` and the `.pyi`.
- Produces: `describe(sites) -> Kern` over every term, with each term's support from `kernel.support_of(term)`, the curves of every non-polynomial factor of every term deduplicated by `(a, b)` in order of first appearance, then `(1.0, 0.0)` where any term's support is not "all"; `Fallback("a kernel past MAX_CURVES curves")` past 64.
- Produces in `fmm.pyx`: `cdef bint clear(const curves_t *C, double ca, double cb, double w) noexcept nogil`, called as `clear(&kern.curves, ca, cb, w)`.
- Produces in `tests/test_core.py`: `MULTI = {"4": lambda: K.exponential(1.0), "14-2": lambda: K.cormack(2), "14-4": lambda: K.cormack(4), "18-0": lambda: K.multipole(0), "18-1": lambda: K.multipole(1), "18-2": lambda: K.multipole(2), "19-1": lambda: K.screened_multipole(1, 1.0), "value": ..., "three": ..., "mixed": ...}` with the user kernels of the probe:
  - "value": `oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y)), support="r > y", value=lambda y, r: 1 / np.sqrt(r - y))`;
  - "three": `oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y)), oc.Term(lambda _y, r: np.cos(r), oc.power(1, at=lambda y: y)), oc.Term(0.5, support="r > y"))`;
  - "mixed": `oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y), support="r > y"), oc.Term(lambda _y, r: np.cos(r), support="r < y"), oc.Term(2.0, oc.power(0.5, at=0)))`.
- Produces: `python_points(name, n=60, start=0.5) -> tuple[Sites, Rule]`, the Python sites of `MULTI[name]()` on `U(h=1 / 64, n=n, start=start / 64)` at order 6 and their rule, skipping where the Python planner raises.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", MULTI)
def test_the_core_kernel_of_several_terms_agrees_with_numpy(name):
    sites = Sites(MULTI[name](), GRID, order=6)
    rng = np.random.default_rng(1)
    s, t = rng.uniform(0.01, 1.5, (40, 7)), rng.uniform(0.01, 1.5, (40, 9))
    s = np.concatenate([s, np.tile(GRID.t[:7], (5, 1))])
    t = np.concatenate([t, np.tile(np.r_[GRID.t[:7], GRID.t[3], GRID.t[5]], (5, 1))])
    got = describe(sites).outer(s, t)
    y, r = s[:, :, None], t[:, None, :]
    with np.errstate(all="ignore"):
        want = sites.kernel_in_t(y, r)
        size = sum(np.abs(np.where(inside(sites.kernel.support_of(q), y, r), q(y, r), 0.0)) for q in sites.kernel.terms)
    if sites.kernel.value is not None:
        np.testing.assert_array_equal(got, want)
        return
    np.testing.assert_array_equal(np.isfinite(got), np.isfinite(want))
    ok = np.isfinite(want)
    assert np.all(np.abs(got[ok] - want[ok]) <= 1e-12 * size[ok])
```

`inside` comes from `openconv.kernels.terms`. Over `MULTI`, as the existing tests are over `DENSE` and `PLANS` but with `python_points`: `test_the_core_dense_matrix_of_several_terms_agrees_with_the_python_one` (n = 60, start 0.5: zeros equal, entries within `1e-12` of each row's largest, as the dense test of today), `test_the_core_fmm_takes_the_pairs_of_a_kernel_of_several_terms` ((n, start) in (8, 0.5), (300, 0), (300, 0.5): the body of `test_the_core_fmm_takes_the_pairs_of_the_python_fmm`) and `test_the_core_fmm_meets_criterion_4_on_a_kernel_of_several_terms` ((8, 0.5), (21, 0), (300, 0), (300, 0.5)). And:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_kernel_past_max_curves_leaves_the_core():
    terms = [oc.Term(1.0, oc.power(-0.5, at=lambda y, c=c: y + c)) for c in np.arange(40) / 7]
    sites = Sites(oc.Kernel(*terms, support="r > y"), GRID, order=6)
    assert len(describe(sites).curves()) == 41
    many = [oc.Term(1.0, oc.power(-0.5, at=lambda y, c=c: y + c)) for c in np.arange(70) / 7]
    with pytest.raises(Fallback, match="MAX_CURVES"):
        describe(Sites(oc.Kernel(*many, support="r > y"), GRID, order=6))
```

`Kern.curves()` returns the curves as a list of `(a, b)`; add it to the stub. If `Sites` refuses the kernels of 40 or 70 terms on `GRID` (a point off the lattice or past `MAX_CORE_POINTS` does not matter here: `describe` does not read the sites), shift the points by multiples of `GRID.h` instead, with a ruling.

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "several_terms or max_curves"`
Expected: FAIL: the kernels of several terms or with a value differ from NumPy (`describe` takes term 0), and `Kern` has no `curves`.

- [ ] **Step 3: Implement `kern_t` per term, `curves_t`, `Kern.values` and `describe`**

As the Interfaces block says. `describe` raises `Fallback("a grid near the largest float")` as now, once; `affine` runs per factor of every term. `Kern.__dealloc__` frees `K`. `values` allocates its scratch block once per call with NumPy. In `fmm.pyx`, `clear` takes `&kern.curves`.

- [ ] **Step 4: Rebuild and run the tests to verify they pass**

Run: the rebuild command, then the command of Step 2, then `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_fmm.py tests/test_dense.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/plans/2026-11-03-m7c2-several-terms-and-values.md src/openconv/_core/kernel.pxd src/openconv/_core/kernel.pyx src/openconv/_core/kernel.pyi src/openconv/_core/fmm.pyx tests/test_core.py
git commit -m "feat(core): evaluate kernels of several terms and kernels with a value in the core"
```

### Task 2: The sites of every term in C

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`held_t`, `site_t`, `plan_t`, `output` `:516-568`, `vanishes` `:571-573`, `term` `:576-607`, `layout` `:1012-1083`, `build` `:990-994`, `new_group` `:1319`, `write_canon` `:1364`, `keep` `:1389-1477`, `Analysis`, `analyse` `:1612-1713`), `src/openconv/_core/sites.pxd` if `group_t` needs it, `src/openconv/_core/sites.pyi`
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `MULTI` from Task 1.
- Produces in `sites.pyx`: `held_t` gains `q_t x` (the held place's position) and `bint plain` (its unmoved factor is trivial, `trivial(P.pl[c])`); `site_t` gains `int term`. `plan_t` gains `int nterms`, `int t` (the term in planning), `int *term_decl` (nterms + 1 offsets into the declared factors of all terms, concatenated in term order), `int *term_support`, `size_t spoil_mark`, `bint whole` (nterms > 1 or a value), `bint partial` (any term's support is not "all"), `bint need_above`, `bint need_below` (from `{kernel.support, *term supports}`), `const double *gr` (`grid.r`), a second canon buffer `buf_t other` and the scratch of the merge. `P.size` is the largest declared count of one term plus 2; the `MAX_CORE_POINTS` check covers the located powers and the declared factors of all terms.
- Produces: `output` puts `x_y` into `left` where `P.partial`; per round it resets the counts once, then for each term t groups `P.pl` from that term's declared factors, sets `P.t`, `P.support = P.term_support[t]` and `P.spoil_mark = P.nspoiled`, and calls `term`; `layout` resets `P.nspoiled` to `P.spoil_mark` and checks duplicates from there. After the rounds, `merge_sites(P, i)` where `P.whole`, then `keep`.
- Produces: `term` writes its plain entries with term `P.t`; `vanishes` passes `P.t`; `build` stores `s.term = P.t` and the `x` and `plain` of each held place.
- Produces: `cdef int merge_sites(plan_t *P, Py_ssize_t i) except -1 nogil`, `Sites.merge` on `P.found`: group the sites whose `held[0].plain` holds by `held[0].x`, in order of first appearance; a group joins where it has `P.nterms` sites, equal canon bytes (`write_canon(P, s, buf_t *out)`), equal base and offsets, equal `nheld` with equal `x` and `plain` at every held entry and every held entry plain, and every stencil node `P.gr[base + offset]` above `P.y[i]` where `need_above` and below it where `need_below`. The joined site is the group's first with `term = -1` and `nloose = 0`. `P.found` becomes the sites that did not join, in order, then the joined ones, in the order of their groups.
- Produces: `keep` writes the term into the ident first; `new_group` sets `g.term = s.term`. `Analysis.term(g: int) -> int | None` (None for -1), in the `.pyx` and the `.pyi`.
- Produces in `tests/test_core.py`: `groups_of` gives `(g.term, canon, offsets, rows, members)` and `same_sites` compares `found.term(g)` with it; `FAST_MULTI`, the `MULTI` names at orders (1, 6, 19) with the starts, thetas and n of `FAST`; `test_the_core_finds_the_sites_of_the_python_planner` runs over `FAST + FAST_MULTI`; `python_sites` looks names up in `{**PLANS, **MULTI}`.

- [ ] **Step 1: Write the failing tests**

Change `groups_of`, `same_sites`, the sites test and `python_sites` as the Interfaces block says. Add, after `same_sites`:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_joins_the_sites_of_kernel_4_at_the_range_ends():
    sites = python_sites("4", 6, 0.5, 0.0, 60)
    sites.rule()
    found = analyse(sites)
    joined = [g for g in range(len(found)) if found.term(g) is None]
    assert sum(len(found.members(g)[0]) for g in joined) == sum(len(g) for g in sites.groups.values() if g.term is None)
    assert joined
```

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "finds_the_sites or joins_the_sites" -x`
Expected: FAIL with `Fallback: a kernel of several terms` (or "a kernel with a value") on a `MULTI` case, or an `AttributeError` on `term`.

- [ ] **Step 3: Implement the terms in `output` and `term`, the merge and the term of a group**

As the Interfaces block says, and drop the two rows of `analyse`. `Sites.vanishes(i, t, span)` already takes the term. The decls of all terms concatenate in term order, and the located powers stay those of `sites.located`, so `left` holds the real located points of every term.

- [ ] **Step 4: Rebuild and run the tests to verify they pass**

Run: the rebuild command, the command of Step 2 without `-x`, then `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_plan_digests.py`
Expected: PASS. The agreement test takes `MULTI` in Task 3.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/sites.pyx src/openconv/_core/sites.pxd src/openconv/_core/sites.pyi tests/test_core.py
git commit -m "feat(core): find the sites of every term in the core and join them as Sites.merge does"
```

### Task 3: The assembly of every term, and the check of the value

**Files:**
- Modify: `src/openconv/_core/assemble.pyx:197-284`, `src/openconv/_core/assemble.pyi`, `src/openconv/trapezoid.py:1488-1497` (`corrections`) and a new method after `check_value`, `src/openconv/core.py:90-92` (`CoreSites.corrections`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `Analysis.term(g)` and groups of term -1 from Task 2; `MULTI` from Task 1.
- Produces in `assemble.pyx`: per entry, `numbers` (the site number, `values[s * width]`) and `terms` (the group's term, -1 for joined sites) as `int64` arrays; the coefficient of each entry from `kernel(y, r)` where its term is -1, else `kernel.terms[t].coefficient_at(y, r)`, one call per distinct term on its entries, under `np.errstate(divide="ignore", over="ignore", invalid="ignore")`; a `ValueError` of that call becomes `Fallback("a coefficient the core cannot take")` raised from it. `Assembly` gains `numbers` and `terms`, in the `.pyx` and the `.pyi`.
- Produces in `trapezoid.py`: `Sites.check_terms(self, i: np.ndarray, j: np.ndarray, plain: list[tuple[Term | None, tuple[np.ndarray, np.ndarray, np.ndarray]]]) -> None`: `check_value` on `i, j` followed by the outputs and nodes of the plain groups of single terms, in their order. `Sites.corrections` calls it with the entries it passes today.
- Produces in `core.py`: `CoreSites.corrections` computes `plain = self.plain()` once and, where the kernel has a value, calls `self.check_terms(rows, cols, plain)` on the entries of `terms >= 0` sorted stably by `numbers`, then `with_plain(plain, ...)`.
- Produces in `tests/test_core.py`: `python_rule` returns the `ValueError` where the Python planner raises; `test_the_core_plans_agree_with_the_python_plans` then expects either `Fallback` from `core.CoreSites(...)` or a `ValueError` of the same text from its `rule()`. The test runs over `FAST + FAST_MULTI + SLOW + SLOW_MULTI`, where `SLOW_MULTI` takes the `MULTI` names at orders (1, 2, 6, 10, 19) with n in (k + 2, k + 9, 300) and (6, 3000), starts 0 and 0.5 and thetas 0 and 0.5, marked slow.

- [ ] **Step 1: Write the failing tests**

Change `python_rule` and the agreement test as the Interfaces block says:

```python
def python_rule(*args, **options):
    try:
        return Sites(*args, **options).rule()
    except ValueError as err:
        return err
```

In the agreement test, look the kernel up in `{**PLANS, **MULTI}`, and where `python` is a `ValueError`: `try: found = core.CoreSites(*args, **options)` / `except Fallback: return`, then `with pytest.raises(ValueError) as caught: found.rule()` and `assert str(caught.value) == str(python)`. Add:

```python
WRONG = {
    "mismatch": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y)), support="r > y", value=lambda y, r: 2 / np.sqrt(r - y)
    ),
    "growth": lambda: oc.Kernel(
        oc.Term(1.0, oc.power(-0.5, at=lambda y: y)),
        oc.Term(-1.0, oc.power(-0.5, at=lambda y: y)),
        support="r > y",
        value=lambda y, r: np.zeros(np.broadcast_shapes(np.shape(y), np.shape(r))),
    ),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", WRONG)
def test_the_core_checks_that_the_terms_add_up_to_the_value(name):
    with pytest.raises(ValueError) as python:
        Sites(WRONG[name](), GRID, order=6).rule()
    found = core.CoreSites(WRONG[name](), GRID, order=6)
    with pytest.raises(ValueError) as caught:
        found.rule()
    assert str(caught.value) == str(python.value)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_complex_coefficient_leaves_the_core():
    kernel = oc.Kernel(oc.Term(lambda y, r: 1j * np.cos(r - y), oc.power(-0.5, at=lambda y: y)), support="r > y")
    with pytest.raises(Fallback, match="coefficient"):
        core.CoreSites(kernel, GRID, order=6)
```

If `Sites(WRONG["growth"]())` raises the first message ("the terms add up to") rather than the growth one, keep the case: the test pins that the core raises Python's text.

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "agree_with_the_python_plans or add_up or complex_coefficient"`
Expected: FAIL: `MULTI` cases differ in C (the assembly takes term 0's coefficient everywhere) and the core plans the `WRONG` kernels without raising.

- [ ] **Step 3: Implement the terms of the assembly, `check_terms` and `CoreSites.corrections`**

As the Interfaces block says. `check_terms` keeps the order of the entries of today, so the first pair that fails is the same in both planners.

- [ ] **Step 4: Rebuild and run the tests to verify they pass**

Run: the rebuild command, the command of Step 2, then `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_trapezoid.py tests/test_plan.py tests/test_plan_digests.py`
Expected: PASS. If a case of `FAST_MULTI` leaves the core with a `Fallback` that the Python planner does not raise, record it in `EXPECTED_FALLBACKS` with a ruling in the ledger, unless the cause is a defect of this plan (then fix it).

- [ ] **Step 5: Run the slow cases of the new kernels**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 -m slow tests/test_core.py -k "agree_with_the_python_plans and (4- or 14-2 or 14-4 or 18- or 19- or value or three or mixed)" > $WS/slow-multi.txt 2>&1; tail -3 $WS/slow-multi.txt`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/assemble.pyx src/openconv/_core/assemble.pyi src/openconv/trapezoid.py src/openconv/core.py tests/test_core.py
git commit -m "feat(core): assemble the sites of every term and check that the terms add up to the value"
```

### Task 4: Kernels of several terms and kernels with a value plan in the core

**Files:**
- Modify: `src/openconv/core.py:57-58` (`reason`), `tests/test_core.py`
- Modify: `docs/backends-and-accuracy.md:165-167`, `docs/reference/api.md:132-134`, `docs/reference/changelog.md` (Plans and backends), `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 7, 8.3 new, 9), `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 10, line 703; Section 17, the milestone paragraph)

**Interfaces:**
- Consumes: Tasks 1 to 3.
- Produces: `reason` without the rows `(lambda: kernel.value is not None, "a kernel with a value")` and `(lambda: len(kernel.terms) != 1, "a kernel of several terms")`.

- [ ] **Step 1: Write the failing tests**

In `test_summary_says_why_the_python_planner_took_a_plan`, the row of `K.cormack(2)` becomes `(K.thin_disc, GRID, {}, "planner: Python (log factors)")`. Add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", MULTI)
@pytest.mark.parametrize("n", [60, 500])
def test_a_kernel_of_several_terms_plans_in_the_core(name, n):
    grid = U(h=1 / 64, n=n, start=0.5 / 64)
    rule = Sites(MULTI[name](), grid, order=6).rule()
    conv = oc.Conv(MULTI[name](), grid, order=6)
    assert planner(conv) == "planner: core"
    f = data(n)
    Reference(rule.points, f).check(conv._backend.apply(f), EPS)  # noqa: SLF001
```

`test_a_core_plan_copies_and_executes_in_threads_alike` gains `("fmm", "18-1")`, with its kernel from `{**PLANS, **MULTI}`.

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "summary_says_why or several_terms_plans or threads_alike"`
Expected: FAIL: `planner: Python (a kernel with a value)` and `planner: Python (a kernel of several terms)`.

- [ ] **Step 3: Drop the gate's rows**

- [ ] **Step 4: Run the tests to verify they pass**

Run: the command of Step 2, then `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_plan.py tests/test_conv.py tests/test_diagnostics.py`
Expected: PASS. A test elsewhere that expects "a kernel with a value" or "a kernel of several terms" in a summary takes the next reason of its kernel.

- [ ] **Step 5: Time the new core plans against the Python planner**

On a quiet machine (load average below 2, no suite running), time warm plans and the `execute` of one column of kernels 4 (kappa 1), 14-2, 14-4, 18-0, 18-2 and 19-1 (kappa 1) at order 6, n = 2000 and 10^4, `Uniform(h = 3 / (n - 0.5), n, start = h / 2)`, core and Python (forced through `core.reason`, as the script of M7c1 does), interleaved, best of 3 in each of 3 rounds, with a scratch script in `$WS`.
Expected: every core plan takes less time than the Python plan of the same kernel and size; record the table.

- [ ] **Step 6: Update the documents**

- `docs/backends-and-accuracy.md:165-167` and `docs/reference/api.md:132-134`: the core's slice reads "kernels without logs, principal values or jumps on Uniform grids, difference kernels, kernels of several terms and kernels with a value among them".
- Changelog, Plans and backends: one line: plans of kernels of several terms and kernels with a value (the exponential, Cormack kernels of order 2 and more, the multipole kernels and the screened ones) plan in the compiled core, with the times of Step 5 at n = 2000.
- Design Section 7: the paragraph after the list says that kernels of several terms and kernels with a value are in the core since M7c2, and drops them from the rows that remain. New Section 8.3, "Kernels of several terms at M7c2": the table of Step 5 and its protocol, in the format of Section 8.2. Section 9: the M7c2 item reads "kernels of several terms and kernels with a value (4, 14 at $m \ge 2$, 18 and 19)", and the M7c3 item takes "17 and 20".
- Core spec line 703: "since M7c1, for difference kernels of one term" becomes "since M7c1 and M7c2, for difference kernels, kernels of several terms and kernels with a value". Section 17: the M7c list as design Section 9 now has it, and "M7c2 is done (date, commit), with spec changes 1 to 7 of its plan."

- [ ] **Step 7: Run the default suite**

Run: `PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -q -n 4 > $WS/suite.txt 2>&1; tail -3 $WS/suite.txt`, then `timeout 900 uv run ty check src tests` and `timeout 900 uv run mkdocs build --strict -q`
Expected: all pass.

- [ ] **Step 8: Commit**

```bash
git add src/openconv/core.py tests/test_core.py docs/
git commit -m "feat(core): plan kernels of several terms and kernels with a value in the core"
```
