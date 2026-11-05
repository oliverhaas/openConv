# M7c4a: Data and Result Forms in the Compiled Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The fifth plan of M7c (design Section 9), first half: plans with data factors, result forms and limit rows on Uniform grids planned by the core; data forms with extra families stay in Python until M7c4b.

**Architecture:** Task 1 gives the core's places their data part, as `trapezoid.Place` has it: ranks, the cut of linear kinks at a range end and the factors in W and u follow it, for kernels of one term without a value. Task 2 adds what kernels of several terms need with data factors: kinks across terms, the data points a range end keeps in one term and leaves in another (pinned in every term), and joined sites that take the data points they leave as loose powers. Task 3 lets the core plan limit outputs, with C's limit rows from `limits.rows`. Task 4 opens the gate, and Task 5 times the new plans and updates the documents.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design), Sections 6.3, 6.8, 7, 8 and 9 (M7c); the core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 8, 9.1 and 10. The behavior reference is `src/openconv/trapezoid.py` (`Place`, `:101-148`, `Sites.output`, `:389-427`, `place`, `:465-496`, `correct`, `:586-612`, `layout`, `:658-737`, `kept`, `:739-752`, `merge`, `:1017-1040`, `shape`, `:1993-1997`) and `src/openconv/limits.py` (`scale`, `rows`, `row`). Line numbers below are those of `d7f441d`.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on `d7f441d`:
- `core.reason` (`core.py:52-55`) sends a data form, and a result form with factors or extra families, to Python ("a data or result form"). `analyse` (`_core/sites.pyx:1950-1951`) raises `Fallback("a data form")` for data factors or mixing families and `Fallback("limit rows")` for limit outputs, and `CoreSites.analyse` (`core.py:69-70`) raises `Fallback("limit rows")` before it. A result form without limit outputs needs nothing more: T applies `points.scale`, and a probe of M7c3b with the gate open agreed within 4e-16.
- `Sites.declared` (`trapezoid.py:290-291`) lists a term's factors with the flag True, then `data.factors` with False. The core's `decl_*` arrays hold the data factors already, without the flag.
- A `Place` holds `factor` (every factor there) and `data` (the data factors there, `product(group, x, data=True)`); `Place.kernel` is `tied(f.alpha - d.alpha)`, `f.logs - d.logs`, `f.odd != d.odd`. `place()` ranks END where the factor is trivial, else KINK or KERNEL by `kinked(kernel)` where a kernel factor is there, else KINK where x is in `kinks` and DATA otherwise. `kinks` (`:406`) holds the positions where a term's kernel factors are kinked (`kinked(*kernel_power(group))`); with one term no data-only place lies there.
- The cut (`:709-723`): an end site that is not late replaces every taken place whose kernel part is linear off its hull by `replace(q, factor=q.data)`, keeps an earlier one where that is not trivial or a guard and a held one where it is not trivial, and adds the kernel part to u. An end site's own place is trivial and no guard, so no later site takes it as an earlier one: a cut never reaches another site.
- `Site.data` (`:733`): the data parts of the term's places that the site neither owns, holds, takes as earlier nor cuts. Only `merge` reads it: a joined site takes `loose=first.data` (`:1039`).
- With several terms and data factors (`:406-420`), a dry pass of `kept` per term finds the pairs (site, data point) that one term keeps and another leaves (`split`), which every pass then pins; the passes repeat while `split` finds conflicts or spoiled pairs. `kept` (`:739-752`) notes, per term, each pair of a site of rank DATA or END and an earlier place of rank DATA, with whether the site keeps it.
- At a limit output `output` returns its left-out nodes before the terms (`:404-405`). `limits.rows` (`:307`) runs after every output and reads only the prelude (`positions`, `declared`, `span`, `at`, `mixing`, `own`); `corrections` puts its entries first (`:1506`).
- Cold Python plans of the cases below take at most 0.05 s for one term and 0.28 s for several terms at n up to 300, and 0.32 s with limit rows. `abel_inverse_kernel` with data `power(-0.5, at=17/64)` diverges, so its case takes -0.25. Kernel 6 with result `power(1, at=0)` raises "the result form is zero at y = 0" in the prelude where an output lies on 0.

Tests and scripts run throttled and in a memory cap, because the machine is shared and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-05-m7c4a-data-and-result-forms
```

`P2` is for probes and single test files, `P4` for the slow runs and `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4` (40 to 66 minutes). `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed; never run it while a pytest runs in the background. Rebuild with `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble"` and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan. Data part and kernel part: `Place.data` and `Place.kernel`. Pure: a held place whose factor is its data part (`q.factor == q.data`); a cut place is pure. Conflict: a pair (site, data point) that one term keeps and another leaves (`kept & dropped` in `split`).

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state.
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself. The core never warns.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner's problems, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Upper limits (user rule 2026-09-30): every count and size has a `MAX_` constant or is bounded by one. The new buffers are bounded by the places of a term (`P.size`) and the located points (`MAX_CORE_POINTS`).
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: a hook checks each `git commit` against the lines the branch adds in `*.py` and `*.md` files: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7c4a-data-and-result-forms` from an up-to-date master (`git pull` first), commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A kink with a data factor at a range end** (Task 1): the end site keeps the data factor in W and puts only the kernel's |r - c| into u. Test: `test_a_range_end_cuts_the_kernel_part_of_a_kink_with_data`.
2. **A data point that one term keeps and another leaves** (Task 2): every term keeps it, as in the Python planner. Test: `test_a_data_point_that_one_term_keeps_is_kept_in_every_term`.
3. **A joined site with data points it does not hold** (Task 2): their data parts go into u after the kernel's value. Test: `test_a_joined_site_takes_the_data_points_it_leaves_in_u`.
4. **A limit output** (Task 3): T's row is 0, C's row is the limit row, and T leaves out the nodes of the Python plan. Test: `test_a_limit_row_plans_in_the_core`.
5. **Extra families** (Task 4): those of a data form stay in Python, those of a result form plan in the core. Tests: `test_summary_says_why_the_python_planner_took_a_plan`, `test_a_result_form_with_extra_families_plans_in_the_core`.

## Spec changes for review

1. **The gate** (Task 4, design 7): only a data form with extra families goes to Python.
2. **Data parts of places** (Tasks 1 and 2, design 6.3).
3. **Limit rows after the core** (Task 3, design 6.8): `CoreSites` takes C's limit rows from `limits.rows`.
4. **The M7c4 split** (design 9): M7c4a here; M7c4b takes extra families with their absorbers, mixed weights and void nodes.
5. Design Sections 7, 8.6 (new) and 9, `docs/backends-and-accuracy.md`, `docs/reference/api.md` and the changelog (Task 5).

---

### Task 1: Data parts of places, for kernels of one term

**Files:**
- Add to git: `docs/superpowers/plans/2026-11-05-m7c4a-data-and-result-forms.md`
- Modify: `src/openconv/_core/sites.pyx` (`place_t` `:85-91`, `plan_t` `:162-259`, the predicates `:312-332`, `grouped` `:555-575`, `moved` `:966-971`, `build` `:974-1098`, `layout` `:1101-1213`, `free_plan`, `analyse` `:1936-2053`)
- Test: `tests/test_core.py`

**Interfaces:**
- Produces in `plan_t`: `uint8_t *decl_kern`, per declared factor `declared[d][1]`.
- Produces in `place_t`: `q_t dalpha`, `bint dodd`, `int dlogs` (the data factors there, `dalpha` tied as `product(..., data=True)`) and `bint kern` (a kernel factor is there). `grouped` fills them, and ranks END where `trivial(q)`, else by the kernel part: KINK where `bends(kernel_part(q))`, else KERNEL, where `q.kern`; else DATA.
- Produces: `cdef inline place_t kernel_part(place_t q)` (as `Place.kernel`, its data part zero) and `cdef inline place_t data_part(place_t q)` (alpha, odd and logs from the data part). `moved(q, x, cut)` returns the data part where `cut`. The cut of `layout` tests `linear(kernel_part(q))`; there, and in the filter `if end and not nheld`, an earlier place stays where `trivial(data_part(q) if cut else q)` fails or it is a guard, a held one where that fails. `build` moves the held places of the site with their cut, writes each `held_t` of a cut place from its data part, and writes a loose entry that the cut added from `kernel_part(q)`.
- Produces in `analyse`: the row `(bool(sites.mixing), "extra families")` in place of "a data form", and until Task 2 `(bool(sites.data.factors) and (len(kernel.terms) > 1 or kernel.value is not None), "a data form of several terms or a value")`.
- Produces in `tests/test_core.py`:
  - `FORMS = {"r": oc.Form(oc.power(1, at=0)), "sqrt": oc.Form(oc.power(0.5, at=1 / 32)), "inner": oc.Form(oc.power(-0.3, at=40 / 64))}`;
  - `DATA`, of name to `(kernel factory, options)`:
    - "12+r": `K.abel`, `{"data": FORMS["r"]}`; "12+sqrt": `K.abel`, `{"data": oc.Form(oc.power(0.5, at=0))}`; "6+r": `K.running_integral`, `{"data": FORMS["r"]}`;
    - "13+inner": `K.abel_inverse_kernel`, `{"data": oc.Form(oc.power(-0.25, at=17 / 64))}`;
    - "1+two": `lambda: K.gaussian(0.5)`, `{"data": oc.Form(oc.power(0.5, at=0), oc.power(-0.3, at=40 / 64))}`;
    - "9+log": `K.logarithmic`, `{"data": oc.Form(oc.log(at=20 / 64))}`;
    - "12+meet": `K.abel`, `{"data": oc.Form(oc.power(-0.3, at=30 / 64))}`;
    - "12+jump": `K.abel`, `{"data": oc.Form(oc.power(0, at=40 / 64, odd=True))}`;
    - "kink+data": `lambda: oc.Kernel(oc.Term(lambda _y, r: np.cos(r), oc.power(1, at=1 / 32)))`, `{"data": oc.Form(oc.power(0.5, at=1 / 32))}`;
  - `case(name) -> tuple[Kernel, dict]`: the kernel and options of a name of `DATA` (Task 2 adds `MULTI_DATA`, Task 3 `RESULT`), else of the merged tables with `{}`; `python_sites` and `test_the_core_plans_agree_with_the_python_plans` build from it;
  - `FAST_DATA`: the `DATA` names at orders (1, 6, 19), with the starts, thetas and n of `FAST_MULTI`, for the sites test; `DATA_PLANS`: orders (1, 6), n (k + 2, 60), (start, theta) in ((0, 0.0), (0.5, 0.5)); `SLOW_DATA`, marked slow: orders (1, 2, 6, 10, 19), n (k + 2, k + 9, 300), every start and theta.

- [ ] **Step 1: Write the failing tests**

The sites test runs over `FAST + FAST_MULTI + FAST_LATER + FAST_SINGULAR + FAST_LOGS + FAST_DATA`, the agreement test also over `DATA_PLANS + SLOW_DATA`. Add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_a_range_end_cuts_the_kernel_part_of_a_kink_with_data(theta):
    sites = python_sites("kink+data", 6, 0, theta, 60)
    assert any(alpha == 0.5 for g in sites.groups.values() for alpha, _ in g.held)
    same_sites(sites)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "finds_the_sites or agree or kink_with_data" > $WS/task1-red.txt 2>&1; tail -15 $WS/task1-red.txt`
Expected: FAIL with `Fallback: a data form` on the `DATA` cases and the new test; the other cases pass.

- [ ] **Step 3: Implement the data parts, ranks and the cut**

As the Interfaces block says. The kernel part ranks as `Place.kink` (`kinked(kernel.alpha, kernel.logs)`, the predicate `bends` of the core), the guards keep testing the whole factor (`linear(q.factor)`, `:600`).

- [ ] **Step 4: Rebuild and run the tests to verify they pass**

Run: the rebuild command, the command of Step 2, then `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_plan_digests.py > $WS/task1-green.txt 2>&1; tail -5 $WS/task1-green.txt`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/plans/2026-11-05-m7c4a-data-and-result-forms.md src/openconv/_core/sites.pyx tests/test_core.py
git commit -m "feat(core): plan data factors of kernels of one term in the core"
```

### Task 2: Data factors of kernels of several terms

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`held_t` `:109-114`, `site_t` `:124-140`, `plan_t`, `grouped`, `output` `:578-620`, `correct` `:662-706`, `kept` `:734-783`, `build`, `agrees` `:1302-1319`, `joins` `:1322-1334`, `merge_sites` `:1337-1382`, `free_plan`, `analyse`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `place_t.dalpha`, `dodd`, `dlogs`, `kern`, `kernel_part` and `data_part` of Task 1.
- Produces in `plan_t`: `q_t *kinks` with `int nkinks` (at most `P.nloc` per output), `bint dry`, `bint has_data` (`sites.data.factors`), and a buffer of `keep_t {q_t s; q_t q; bint kept}` with `size_t nkeeps, ckeeps, keep_mark`.
- Produces: `output` finds the kinks of every term before the passes: the positions where the tied sum of a term's kernel exponents there is a positive integer with no logs (`kinked(*kernel_power(group))`); `grouped` ranks a data-only place KINK where its x is a kink. Where `P.nterms > 1 and P.has_data`, a dry pass runs `term` with `P.dry` for every term, and `correct` calls `kept` after the guards and returns. The pins then start as the conflicts; each pass pins its conflicts and its spoiled pairs, and the passes stop when it finds neither.
- Produces: `kept` resets `nkeeps` to the term's `keep_mark` and notes, for each ordered site `s` of rank DATA or END and each earlier ordered place `q` of rank DATA, `keep_t(s.x, q.x, not gone)`.
- Produces in `held_t`: `bint odd`, `q_t dalpha`, `bint dodd`, `int dlogs`, `int rank` and `bint pure` in place of `plain`: the factor that `build` moves, its data part and the place's rank, pure where the two are equal. `agrees` compares `x`, the factor, the data part and the rank of each held point (`shape`); `joins` requires every held point pure; `merge_sites` groups the sites whose first held point has rank DATA or END by its x.
- Produces in `site_t`: `size_t data, ndata` into `looses`: `build` writes a `loose_t` of the data part of each place of the term (`P.pl[0:P.ngroups]`) that the site neither owns, holds, takes as earlier nor cuts, and whose data part is not trivial, in place order. A joined site takes `loose, nloose = data, ndata`.
- Produces in `analyse`: the temporary row of Task 1 goes.
- Produces in `tests/test_core.py`: `MULTI_DATA = {f"{name}+{form}": (MULTI_KERNELS[name], {"data": FORMS[form]}) for name in MULTI_KERNELS for form in FORMS}` with `MULTI_KERNELS` the `MULTI` entries "4", "14-2", "18-1", "19-1", "value", "three" and "mixed", plus "pinned": `lambda: oc.Kernel(oc.Term(1.0, oc.power(1, at=294 / 64)), oc.Term(lambda _y, r: np.cos(r)))`; `case` looks names up in it. `FAST_MULTI_DATA` as `FAST_DATA`, `MULTI_DATA_PLANS`: (order, n) in ((1, 3), (6, 60)), (start, theta) in ((0, 0.0), (0.5, 0.5)); `SLOW_MULTI_DATA`, marked slow: (order, n) in ((2, 4), (2, 60), (6, 300), (10, 12), (10, 60), (19, 21), (19, 60)) with the same starts and thetas.

- [ ] **Step 1: Write the failing tests**

The sites test also runs over `FAST_MULTI_DATA`, the agreement test over `MULTI_DATA_PLANS + SLOW_MULTI_DATA`. Add:

```python
class Pinning(Sites):
    def split(self):
        found = super().split()
        self.pinning = getattr(self, "pinning", False) or bool(found - {p for s in self.spoiled.values() for p in s})
        return found


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_data_point_that_one_term_keeps_is_kept_in_every_term():
    kernel, options = case("pinned+sqrt")
    sites = Pinning(kernel, U(h=1 / 64, n=300), order=6, **options)
    assert sites.pinning
    same_sites(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["4+inner", "pinned+r"])
def test_a_joined_site_takes_the_data_points_it_leaves_in_u(name):
    sites = python_sites(name, 6, 0.5, 0.5, 60)
    assert any(g.term is None and g.loose for g in sites.groups.values())
    same_sites(sites)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "finds_the_sites or agree or every_term or leaves_in_u" > $WS/task2-red.txt 2>&1; tail -15 $WS/task2-red.txt`
Expected: FAIL with `Fallback: a data form of several terms or a value` on the `MULTI_DATA` cases and the new tests; the other cases pass.

- [ ] **Step 3: Implement the kinks, the dry pass, the conflicts and the joined sites with data**

As the Interfaces block says. `Pinning` counts only the conflicts, so a case whose pins are all spoiled pairs fails it; where `pinned+sqrt` at n = 300 has no conflict, rule on a case that has one and ledger it.

- [ ] **Step 4: Rebuild and run the tests to verify they pass**

Run: the rebuild command, the command of Step 2, then `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_plan_digests.py > $WS/task2-green.txt 2>&1; tail -5 $WS/task2-green.txt`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/sites.pyx tests/test_core.py
git commit -m "feat(core): plan data factors of kernels of several terms in the core"
```

### Task 3: Limit rows

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`plan_t`, `output`, `analyse`), `src/openconv/core.py` (`CoreSites.analyse` `:68-74`, `CoreSites.corrections` `:85-91`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces in `plan_t`: `const uint8_t *limit`, per output 1 where `i in sites.limits`; `analyse` drops the row "limit rows". `output` finds the left-out nodes of a limit output and skips its passes, `merge_sites` and `keep`.
- Produces in `core.py`: `CoreSites.analyse` sets `self.limited = limits.rows(self)` after the core's analysis, and `CoreSites.corrections` puts the entries of `self.limited` before those of the sites.
- Produces in `tests/test_core.py`: `RESULT`, of name to `(kernel factory, options)`, with `C = 30 / 64`:
  - "mode-2": `lambda: oc.Kernel(oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)), support="r > y")`, `{"data": oc.Form(oc.power(-2, at=0)), "result": oc.Form(oc.power(-2, at=0))}`;
  - "12/r": `K.abel`, `{"result": oc.Form(oc.power(-1, at=0))}`;
  - "meet/c": `lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.75, at=lambda y: y)))`, `{"data": oc.Form(oc.power(-0.75, at=C)), "result": oc.Form(oc.power(-0.5, at=C))}`;
  - "8-0.3/r": `lambda: K.riemann_liouville(0.3)`, `{"data": oc.Form(oc.power(-0.5, at=0)), "result": oc.Form(oc.power(-0.2, at=0))}`;
  - "7-0.7/c": `lambda: K.riesz(0.7)`, `{"data": oc.Form(oc.power(-0.7, at=C)), "result": oc.Form(oc.power(-0.4, at=C))}`;
  - "6/r": `K.running_integral`, `{"result": oc.Form(oc.power(1, at=0))}` (the prelude raises at theta 0 from 0);
  - `FAST_RESULT` as `FAST_DATA`; `RESULT_PLANS`: orders (1, 6), n (k + 2, 60), every start and theta; `SLOW_RESULT`, marked slow: orders (2, 10, 19) at n (k + 2, 60) and order 6 at n 300, every start and theta.

- [ ] **Step 1: Write the failing tests**

The sites test also runs over `FAST_RESULT`, the agreement test over `RESULT_PLANS + SLOW_RESULT`; `python_sites` returns None on the prelude's `ValueError` as before. Add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "start", "theta"), [("mode-2", 0, 0.0), ("meet/c", 0.5, 0.5), ("7-0.7/c", 0, 0.0)])
def test_a_limit_row_plans_in_the_core(name, start, theta):
    kernel, options = case(name)
    args = (kernel, U(h=1 / 64, n=60, start=start / 64))
    python = Sites(*args, order=6, theta=theta, **options)
    found = core.CoreSites(*args, order=6, theta=theta, **options)
    assert python.limits
    assert len(python.limited[0])
    agree(found.rule(), python.rule())
```

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "finds_the_sites or agree or limit_row" > $WS/task3-red.txt 2>&1; tail -15 $WS/task3-red.txt`
Expected: FAIL with `Fallback: limit rows` on the cases with limit outputs and the new test; the other `RESULT` cases pass.

- [ ] **Step 3: Implement the limit outputs and the limit rows**

As the Interfaces block says.

- [ ] **Step 4: Rebuild and run the tests to verify they pass**

Run: the rebuild command, the command of Step 2, then `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_limits.py > $WS/task3-green.txt 2>&1; tail -5 $WS/task3-green.txt`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/sites.pyx src/openconv/core.py tests/test_core.py
git commit -m "feat(core): plan limit rows of result forms in the core"
```

### Task 4: The gate

**Files:**
- Modify: `src/openconv/core.py` (`reason` `:52-55`)
- Test: `tests/test_core.py`, `tests/test_plan_digests.py` (`CORE` `:26-30`)

**Interfaces:**
- Consumes: Tasks 1 to 3.
- Produces in `core.reason`: the row `(lambda: data is not None and bool(data.extra), "extra families")` in place of "a data or result form".

- [ ] **Step 1: Write the failing tests**

In `test_summary_says_why_the_python_planner_took_a_plan`, the data case takes `oc.Form(oc.power(1, at=0), extra=[oc.power(-0.5, at=0.33)])` and expects `"planner: Python (extra families)"`. Add `"abel-data": lambda: core.CoreSites(K.abel(), U(h=1 / 16, n=16, start=0.5 / 16), order=4, data=F(P(1, at=0)))` to `CORE` in `tests/test_plan_digests.py`; it matches the digests that `CASES["abel-data"]` stored. Add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(
    ("name", "theta", "n"), [(name, theta, n) for name, theta in (("12+r", 0.5), ("4+sqrt", 0.5), ("mode-2", 0.0)) for n in (60, 500)]
)
def test_a_data_or_result_form_plans_in_the_core(name, theta, n):
    kernel, options = case(name)
    grid = U(h=1 / 64, n=n, start=theta / 64)
    rule = Sites(kernel, grid, order=6, theta=theta, **options).rule()
    conv = oc.Conv(kernel, grid, order=6, output_shift=theta, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, rule.corrections)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_result_form_with_extra_families_plans_in_the_core():
    result = oc.Form(oc.power(-0.5, at=0), extra=[oc.power(0.5, at=0.33)])
    assert planner(oc.Conv(K.abel(), GRID, order=6, output_shift=0.5, result=result)) == "planner: core"
```

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_plan_digests.py -m "" -k "summary or form or abel-data" > $WS/task4-red.txt 2>&1; tail -10 $WS/task4-red.txt`
Expected: FAIL: the summary says "a data or result form", the new tests find `planner: Python (a data or result form)`; `abel-data` of `CORE` passes.

- [ ] **Step 3: Implement the gate**

As the Interfaces block says.

- [ ] **Step 4: Run the tests and the default suite**

Run: the command of Step 2, then `PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -q -n 4 > $WS/task4-suite.txt 2>&1; tail -5 $WS/task4-suite.txt`
Expected: PASS. A test elsewhere that pins `planner: Python (a data or result form)` now finds the core: give it the "extra families" case or the core's planner, and ledger each such change.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/core.py tests
git commit -m "feat(core): send only data forms with extra families to the Python planner"
```

### Task 5: Times and documents

**Files:**
- Create: `$WS/timing.py` (not committed)
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 7 `:113` and `:119`, a new Section 8.6 after `:220`, Section 9 `:225`), `docs/backends-and-accuracy.md:165-167`, `docs/reference/api.md:131-134`, `docs/reference/changelog.md` (after `:35`)

- [ ] **Step 1: Time the new plans**

`$WS/timing.py` follows the M7c3b timing script (warm plans by the core and by the Python planner in one process, interleaved, best of 3 in each of 3 rounds, and the `execute` of one column of each) on `Uniform(h = 3 / n, n)` at order 6 for n = 2000 and 10^4, with three cases: kernel 12 with data `power(1, at=0)` at output shift 0.5, kernel 4 with data `power(0.5, at=0)` at output shift 0.5, and kernel 12 with result `power(-1, at=0)` at output shift 0 (a limit row at y = 0).

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -u $WS/timing.py > $WS/timing.txt 2>&1; cat $WS/timing.txt; uptime`
Expected: a row per case and n, `planner: core` for the core side, and results that agree within 1e-13 of the largest output.

- [ ] **Step 2: Update the documents**

Design Section 7: line 113 loses "no data form, no result form" and "no limit rows"; line 119 adds a sentence on M7c4a (Section 8.6: data factors, result forms and limit rows plan in the core; places carry their data part, a range end cuts only a kink's kernel part, a data point that one term keeps is kept in every term, joined sites take the data points they leave in u, and C's limit rows come from `limits.rows`) and names "extra families of a data form" in place of "a data or result form" among the rows that remain. Section 8.6 takes the table of Step 1 in the form of Section 8.5. Section 9: M7c takes seven plans, with M7c4a (data factors, result forms and limit rows; Section 8.6) and M7c4b (extra families, absorbers, mixed weights and void nodes) in place of M7c4. `backends-and-accuracy.md` and `api.md` add "data and result forms" to the list of what the core plans. The changelog adds, under "Plans and backends" after the log entry, one entry in that style with the times of Step 1.

- [ ] **Step 3: Check the documents**

Run: `NO_MKDOCS_2_WARNING=1 timeout 900 .venv/bin/mkdocs build --strict -d $WS/site > $WS/mkdocs.txt 2>&1; tail -3 $WS/mkdocs.txt; PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q tests/test_package.py > $WS/task5.txt 2>&1; tail -3 $WS/task5.txt`
Expected: the build passes, and the package tests pass.

- [ ] **Step 4: Commit**

```bash
git add docs
git commit -m "docs: record that data and result forms plan in the core"
```
