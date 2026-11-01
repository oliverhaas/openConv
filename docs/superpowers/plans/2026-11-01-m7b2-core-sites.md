# M7b2: Core Sites and Assembly Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The second plan of M7b (design Sections 6 to 9): a core in C that analyses the sites of every plan of the slice and assembles C from stored weights, so that `Conv` plans the slice in the core and hands every other plan, and every plan that the core cannot finish, to the Python planner with the same result.

**Architecture:** `plan._sites` asks `core.reason()` whether the core covers a plan. If it does, it builds `core.CoreSites`, a subclass of `trapezoid.Sites` that keeps the Python prelude (outputs, located points, scale) and replaces the loop over the outputs by `_core.sites.analyse` (Task 3: places, sites, problems and groups as C structs, canons written as the bytes of `keys.encode`) and the weights and C by `_core.assemble.assemble` (Task 4: records from the store, interpolation and products in C, the matrix from C's entries). Where the core cannot finish, it raises `Fallback` and `_sites` builds the Python `Sites`. Task 5 gates on the plan hashes of the default suite and times the slice.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0 (`cython.pymutex`), NumPy, SciPy, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design, approved 2026-11-01), Sections 3, 6.5, 6.8, 6.9, 7, 8, 9 (M7b), 10 and 11; the core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 5.2, 9.5, 10, 13 and 17. Line numbers below are those of `5b86f7d`.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on `5b86f7d` (orders 1, 2, 3, 4, 6, 10 and 19; start 0 and h/2; n = k + 1, k + 8, 60 and 300; output shift 0 and 1/2; h = 1/64):
- Kernels 12 and 13 plan everywhere except at n < k + 2 (the plan raises) and kernel 13 with an output at y = 0 (the integral diverges). Kernel 14 at m = 3: 82 plans, 2 warn. Kernel 15 at nu = 0.3 and 1.5: 84 plans each. Kernel 16: 21 raise (start 0, shift 0: the point -y meets the range start with exponent -1), 63 warn; the warning comes from `diagnostics.support` in `Conv.__init__` (`plan.py:68-74`), before the sites.
- Kernel terms: 12, 13, 14 at m = 0, 1, 3, 15 and 16 have one term each; 14 at m = 2 has two. None sets `value`.
- At n = 60, order 6, kernels 12 and 13 have no limit rows, problems of kind universal, outside and boundary only, 51 to 69 groups of which 4 or 5 have rows, and no plain nodes (`sites.nodes` is empty).
- The map of a `Uniform` grid has `ratio` equal to 1 (`grids.py:105`) and `dphi` equal to 1.

Tests and scripts run throttled and in a memory cap, because the machine is shared (31 GB, other sessions) and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-01-m7b2-core-sites
mkdir -p "$WS"
```

`P2` is for probes and single test files, `P4` for the default suite, `P6` for `-m ""`. `WS` is the plan's workspace, which git ignores. `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed, which takes about a minute.

**Terms.**
- Slice (design 7): a `Uniform` grid; an output shift that snaps (`exact_shift` returns a denominator of at most `DENOMINATOR`); a kernel of one term (spec change 4) whose factors have no logs; supports `"all"`, `"r > y"` or `"r < y"`; not a difference kernel; no `value`; no parity, no data or result form; not `Fitted`, `Sampled` or `Bound`; order 1 to 19; backend `"auto"`, `"dense"` or `"fmm"`.
- Prelude: what `Sites.__init__` sets before its loop over the outputs (`trapezoid.py:245-280`): `shift`, `lattice`, `targets`, `y`, `scale`, `limits`, `end_reach`, `real_reach`, `split_reach`, `affine`, `declared`, `located` and the empty collections.
- Core plan: a plan whose sites are a `CoreSites` that finished. Python plan: one whose sites are a `trapezoid.Sites`.
- Fallback: the exception `openconv._core.Fallback`. Its message is the reason that `summary()` prints after `planner: Python`.
- Exact parts: the indices, index pointers and shape of C, the void and zero nodes, the left-out pairs, the problem canons and the group order. Floats: the data of C and the weights, targets, sources and scale of the points.
- Agree: two rules agree when their exact parts are equal and each float is within `1e-12` of the largest absolute value in its row of the Python rule (design goal 4, read by rows, since entries that cancel in a sum keep only the accuracy of their row).
- Break: a change of one line that a person can make by mistake, which a test catches. The task makes it after its commit, runs the test, and restores the file with `git restore`.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` is free-threading compatible (the `setup.py` directive), keeps no module-level mutable state, and takes the store's lock wherever it reads the store.
- Keys: the moment keys stay as they are (`RULE = "trapezoid"`, `FORMAT = 3`), and the store's `FORMAT` stays 1: the spacing records of Task 1 are a new kind of key and change no existing record.
- Design 6.9: the core never raises an error for the user and never warns. Wherever the Python planner raises or warns, the core raises `Fallback`, and the Python planner then raises or warns itself.
- No Python object per output, site, place or factor inside the core's loops, and those loops run in `with nogil:` blocks (design 6.2 and 6.10). The core reads each array of the prelude once and calls Python between the loops: once per plan (the coefficient and the plain values over all their pairs) or once per record. A loop that meets a Fallback leaves with a reason code, and the raise follows the block.
- Rationals in C are `q_t` (int64 numerator and denominator in lowest terms). A value past int64 raises `Fallback("a number past int64")`.
- Floats: the core reads the doubles that Python computed (`located`, `y`, `scale`, `grid.r`, `grid.map.dphi(grid.t)`) and snaps positions with the same double operations in the same order as `Sites.positions`. Extensions build with `-ffp-contract=off`, so no multiply-add contracts.
- No FFT anywhere; it is never a fast path.
- Upper limits (user rule 2026-09-30): every count and size has a `MAX_` constant. The core's capacities (`MAX_CORE_SITES`, `MAX_CORE_GROUPS`, `MAX_CORE_POINTS`) raise `Fallback` naming the constant, and the Python planner then applies its own limits with their `ValueError`s (spec change 5).
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error. Commits run the pre-commit hooks of M1. Ruff does not read `.pyx` files; it reads `.pyi` stubs.
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, docstrings of more than 3 non-blank lines, comments in test files other than `# noqa`, a list of vague words in prose, and en or em dashes; its message names the line. The tests-general hook blocks the first commit attempt of a test change; where its finding is a false positive, commit the same tree again.
- Git: the branch `m7b2-core-sites` from an up-to-date master, commits as the tasks say, no attribution lines in commit messages. No task pushes or starts a workflow.

## Review Focus

1. **A plan that the core abandons halfway** (Tasks 2 and 4). A store miss or a non-finite value after the analysis must leave nothing behind: no warning, no record put by the core, no state in the next plan; the Python plan that follows equals a plan made with the core off. `test_a_store_miss_hands_the_plan_to_python_and_the_next_one_to_the_core` covers it.
2. **Edge grids** (Tasks 3 and 4). At n = k + 2 every site lies near both ends; at n = 3000 the capacities and the index types are under load. The agreement matrix holds n = k + 2 in the default suite and n = 3000 in the slow one.
3. **Threads** (Tasks 3 and 4). Under 3.14t with the GIL off, plans in parallel threads share the store and no C state, and give the same rules as one after another. `test_threads_plan_in_the_core_alike` covers it; the 3.14t CI job runs it with the GIL off.
4. **A user kernel in the slice** (Task 4). A kernel with a callable coefficient and points of its own plans in the core; the coefficient sees all pairs in one call, and the rule agrees with the Python one. `test_a_user_kernel_in_the_slice_plans_in_the_core` covers it.
5. **An exponent past int64 or a point off the lattice** (Tasks 3 and 4). A factor with exponent `1e-5` (denominator `2**69`) or a grid that starts at `0.3 h` plans in Python, and `summary()` says why. `test_the_python_planner_takes_what_the_core_cannot_hold` covers both.

## Spec changes for review

1. **A store miss sends the whole plan to Python** (Tasks 1 and 4, design 6.5 step 4). The design solves a missing record in Python and goes on in the core; this plan hands the whole plan to the Python planner, which stores the record, so the next plan of that kind runs in the core. For that, the memos of `tables` that hold records (`_FLOAT_ROWS`, and `_SPACINGS` from Task 1) move behind the store: a memo in front would keep a process that changed its cache folder from putting the record into the new store, and the core would miss it on every plan. The alternative calls `tables.scaled` from the core mid-plan, which needs a `Problem` object per missing record and a second path through the assembly.
2. **Spacing records** (Task 1, core spec 9.5). The analysis must know whether a problem has rows before it can name the rows record, and that needs the spacing c. `tables.spaced` stores c under `("spacing", RULE, FORMAT, far points)` with `ints = (c,)` and no doubles, and `solved.bin` ships those of the built-ins. The store's `FORMAT` stays 1, since no existing record changes.
3. **summary() names the planner in M7b2** (Task 2, core spec 13). The line `planner: core` or `planner: Python (<reason>)` comes now, not in M7b4, since the agreement tests and the gate read it.
4. **Coverage** (Task 2, design 7). One-term kernels only: 12, 13, 14 at odd m and at m = 0, 15 and 16. Kernels of several terms (14 at even m from 2) and kernels with `value` plan in Python until M7c, with the runtime fallbacks of Tasks 3 and 4.
5. **Capacities fall back** (Tasks 3 and 4). A core capacity reached raises `Fallback`, not `ValueError`: the Python planner then plans or raises its own error.
6. **The laps** (Task 2, core spec 13). All the core's work happens in the `CoreSites` constructor, so that a plan the core abandons never reaches `rule()`; the lap "sites" then holds the analysis and the assembly, and "weights and C" only the wrapping of the rule.
7. **T stays in Python** until M7b3 (design 9).
8. **Descriptive changes:** core spec 5.2 (the modules `core.py`, `_core/sites`, `_core/assemble`, and the times of Task 5), 10 (the planner runs in the core for the slice) and 17 (M7b2 done); the summary on `docs/reference/api.md` and `docs/backends-and-accuracy.md`; the changelog.

---

### Task 1: Rationals, key writers, store lookups in C and spacing records

**Files:**
- Add to git: `docs/superpowers/plans/2026-11-01-m7b2-core-sites.md`
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 9.5, the bullet on solved weights at line 679)
- Create: `src/openconv/_core/ratio.pxd`, `src/openconv/_core/keys.pxd`, `src/openconv/_core/store.pxd`
- Modify: `src/openconv/weights/_problem.pxd:1-45` (the rational C moves to `ratio.pxd`), `src/openconv/_core/keys.pyx` (`encode` on the writers of `keys.pxd`), `src/openconv/_core/store.pyx` (`fetch`; `get` on `fetch`), `src/openconv/_core/__init__.py` (`Fallback`), `src/openconv/weights/tables.py:92-104` and `155-162` (`spacing_key`, `spaced` through the store, `float_rows` with its memo behind the store), `src/openconv/weights/solved.py:21-35` (spacing records), `src/openconv/weights/solved.bin` (rebuilt), `setup.py:12`
- Test: `tests/weights/test_stored.py`

**Interfaces:**
- Consumes: M7b1's `keys.encode`, `Store` and `stored.solved`.
- Produces:
  - `openconv/_core/ratio.pxd`: `ctypedef struct q_t` (`int64_t n, d`; `d == 0` marks a value past int64), the existing `q_add`, `q_neg`, `q_cmp`, and `q_t q_of(int64_t n, int64_t d)`, `q_t q_sub(q_t, q_t)`, `q_t q_mul(q_t, q_t)`, `int64_t q_floor(q_t)`, `int64_t q_ceil(q_t)`, `double q_to_double(q_t)`, `q_t q_of_double(double)`, `q_t q_tied(q_t)`, all `noexcept nogil`.
  - `openconv/_core/keys.pxd`: `ctypedef struct buf_t` (`uint8_t *data; size_t used, size`), `int buf_tuple(buf_t *, uint32_t count) except -1`, `int buf_str(buf_t *, const char *, size_t) except -1`, `int buf_int(buf_t *, int64_t) except -1`, `int buf_bool(buf_t *, bint) except -1`, `int buf_ratio(buf_t *, q_t) except -1`, `int buf_raw(buf_t *, const uint8_t *, size_t) except -1`, `void buf_free(buf_t *) noexcept nogil`.
  - `openconv/_core/store.pxd`: the declaration of `cdef class Store` with its attributes, `ctypedef struct record_t` (`uint32_t ints, doubles; int64_t *i; double *d`), `cdef int fetch(self, const uint8_t *key, uint32_t length, record_t *out) except -1` and `void record_free(record_t *) noexcept nogil`.
  - `openconv._core.Fallback(Exception)`.
  - `tables.spacing_key(problem: Problem) -> bytes`.

**Decisions.**
- `ratio.pxd` takes the inline C block of `weights/_problem.pxd` as it is, and `_problem.pxd` cimports `q_t`, `q_add`, `q_neg` and `q_cmp` from it; `h_load` and `h_store` stay in `_problem.pxd`. The new functions follow `q_norm`: `__int128` intermediates, `d == 0` out where the reduced result leaves int64, and a `d == 0` input gives a `d == 0` result.
- `q_to_double` rounds n/d once, to nearest with ties to even, as `float(Fraction)` does: long division in `__int128` to 54 significant bits with a sticky bit, then `ldexp`. `(double)n / d` rounds twice and differs past `2**53`.
- `q_of_double` is exact, as `Fraction(float)`: `frexp`, the 53-bit integer mantissa, the power of two moved into n or d; `d == 0` where the denominator passes int64 (the exponent `1e-5` has denominator `2**69`).
- `q_tied` is `problem.tied` with `TIE = 1e-9`: an integer stays; otherwise `x = q_to_double(a)`, `r = nearbyint(x)` (ties to even, as Python's `round`), and the result is `r` where `fabs(x - r) <= 1e-9`.
- The writers produce the bytes of the M7b1 encoding table (tags `0x01` tuple, `0x02` str, `0x03` int, `0x04` bool, little-endian, u32 counts and lengths). `buf_ratio` writes the `str` of the Fraction: `"n"` where `d == 1`, else `"n/d"`. Past `MAX_KEY` bytes they raise the `ValueError` that `encode` raises now. `encode` walks the Python value and calls the writers, so the existing encode tests pin their bytes, and one layout exists.
- `fetch` takes the lock, finds the record, and on a miss refreshes from the cache file as `get` does (`store.pyx:313-329`), with the same warnings for a damaged file. It copies ints and doubles into one `malloc` block in `out` and returns 1 (shipped), 2 (cached), 3 (computed) or 0 (a miss). A copy, because another thread's `put` can move the arena after the lock is released. `get` becomes a wrapper of `fetch`.
- `Fallback` lives in `openconv/_core/__init__.py`, with the docstring "The core leaves a plan to the Python planner; the message says why."
- `spacing_key(problem)` encodes `("spacing", RULE, FORMAT, moved)`, with `moved` the tuple of `(str(alpha), str(at / shape), logs, odd)` over `far_points(problem)` as `family()` forms it (`tables.py:147-150`). `spaced()` calls `stored.solved(key, compute)` on every call, with `compute` returning `((c,), np.zeros(0))` and reading `_SPACINGS` before it runs `taylor()`. `float_rows()` does the same with `_FLOAT_ROWS` inside its `compute`. So each Python plan puts every record it reads into the store of the current folder (spec change 1); pure mode, which has no store, keeps the memos as now.
- `solved.records()` adds a spacing record for every group problem with far points: `family()` asks for c there, rows or not.
- `setup.py` passes `extra_compile_args=["-O3", "-ffp-contract=off"]`.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git status --short && git fetch -q && git status -sb | head -1
git switch master && git pull --rebase && git switch -c m7b2-core-sites && git log --oneline -1
```
Expected: no changes but the untracked plan; master even with `origin/master` at `5b86f7d` or at newer Dependabot merges; the new branch there.

- [ ] **Step 2: Add the plan and the spacing records to the spec, and commit**

In core spec Section 9.5, append to the bullet on solved weights: "Spacing records hold the spacing c of the rows of a set of far points (Section 9.3), under the key `("spacing", RULE, FORMAT, far points)`, with no doubles: the analysis of the compiled core reads c to tell whether a problem has rows, before it names the rows record."

Run:
```bash
git add docs/superpowers/plans/2026-11-01-m7b2-core-sites.md docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(plan): M7b2, the core's sites and assembly"
```
Expected: one commit; the guard passes.

- [ ] **Step 3: Write the failing tests**

Add to `tests/weights/test_stored.py` (the module imports `openconv as oc`, `stored`, `tables` and `Store` already; add `from openconv.trapezoid import Sites`):

```python
@pytest.mark.skipif(stored.PURE, reason="the Python reference solves every weight")
def test_a_python_plan_puts_its_records_into_the_store_of_each_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(stored, "shipped", lambda: None)
    grid = oc.grids.Uniform(h=1 / 64, n=60, start=0.5 / 64)
    for folder in ("first", "second"):
        monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path / folder))
        sites = Sites(oc.kernels.abel(), grid, order=6)
    rows = [g for g in sites.groups.values() if g.rows]
    spacings = {tables.spacing_key(g.problem) for g in rows}
    keys = spacings | {tables.rows_key(q, g.offsets, len(g.offsets)) for g in rows for q in tables.far_reduced(g.problem)}
    assert rows
    assert {stored.store().origin(key) for key in keys} == {"computed"}
    assert all(stored.store().get(key)[1].size == 0 for key in spacings)


def test_the_shipped_table_holds_the_spacings_of_the_builtins():
    sites = Sites(oc.kernels.abel(), oc.grids.Uniform(h=1 / 64, n=60, start=0.5 / 64), order=6)
    table = Store(stored.shipped(), None)
    keys = {tables.spacing_key(g.problem) for g in sites.groups.values() if tables.far_points(g.problem)}
    assert keys
    assert all(table.get(key) is not None for key in keys)
```

- [ ] **Step 4: Run them to verify they fail**

Run: `$P2 uv run pytest -q tests/weights/test_stored.py -k "each_folder or spacings"`
Expected: 2 failed, `AttributeError: module 'openconv.weights.tables' has no attribute 'spacing_key'`.

- [ ] **Step 5: Implement `ratio.pxd`, `keys.pxd`, `store.pxd`, `fetch`, `Fallback`, `spacing_key` and the stored spacings**

As the Interfaces and Decisions say. Then rebuild the shipped table:

Run:
```bash
$P4 uv run python -m openconv.weights.solved
ls -l src/openconv/weights/solved.bin
```
Expected: a line `N records in ... s to .../solved.bin`, with N above M7b1's count by the number of distinct spacing keys (an estimate: 20 to 80), and the file a few kB larger.

- [ ] **Step 6: Run the tests to verify they pass**

Run: `$P2 uv run pytest -q tests/weights/ tests/test_plan_digests.py tests/test_package.py`
Expected: all pass; the plan digests are unchanged, so moving the rational C and the new compile flag changed no plan.

- [ ] **Step 7: Commit**

Run:
```bash
git add setup.py src/openconv/_core src/openconv/weights tests/weights/test_stored.py
git commit -m "feat(core): rationals and key writers in C, store lookups from C, spacing records"
```
Expected: one commit; the guard passes.

- [ ] **Step 8: Break**

In `tables.float_rows`, return from `_FLOAT_ROWS` before `stored.solved`, as on master. Run `$P2 uv run pytest -q tests/weights/test_stored.py -k each_folder`: 1 failed at its `origin` assert, with `None` among the origins. `git restore src/openconv/weights/tables.py`.

---

### Task 2: Routing, the planner in the summary, and the Python planner split

**Files:**
- Create: `src/openconv/core.py`
- Modify: `src/openconv/trapezoid.py` (`Sites.__init__` at 282-283 calls `analyse()`; `rule()` at 1445-1521 split into `corrections()`, `left_out()` and `points()`; `classes()`, `origins()`; `weight_class` moved here), `src/openconv/diagnostics.py:179-227` (`weight_class` moved out; `report` on `classes()` and `origins()`; `Report.planner`; the summary line), `src/openconv/plan.py:274-305` (`_sites`)
- Test: `tests/test_core.py` (new), `tests/test_diagnostics.py` (the summary tests that compare whole texts)

**Interfaces:**
- Consumes: `Fallback` (Task 1).
- Produces:
  - `core.reason(kernel: Kernel, line: mirrors.Parity, theta: float, options: dict[str, Any], *, data: Form | None, images: int | None) -> str | None`: why the core leaves a plan to Python, or None where it covers it.
  - `core.CoreSites(trapezoid.Sites)`: same constructor; `planner = "core"`; overrides `analyse()`, `corrections()`, `left_out()`, `classes()` and `origins()`.
  - `trapezoid.Sites.planner: str = "Python"` (class attribute, which `_sites` sets on a fallback), `Sites.analyse(self) -> None`, `Sites.corrections(self) -> sparse.csr_array`, `Sites.left_out(self) -> tuple[np.ndarray, np.ndarray]` (node weights and the pairs as an `(m, 2)` int array), `Sites.points(self, weights: np.ndarray, pairs: np.ndarray) -> Points`, `Sites.classes(self) -> dict[str, int]`, `Sites.origins(self) -> dict[str, int]`, and `trapezoid.weight_class(group: Group) -> str`.
  - `diagnostics.Report.planner: str`, and `summary()` prints `planner: {report.planner}` after the line `weights: ...`.

**Decisions.**
- `reason()` checks in this order and returns the first that applies, the exact text that `summary()` shows:

  | condition | reason |
  |---|---|
  | `stored.PURE` | `"OPENCONV_PURE=1"` |
  | `options["backend"] == "fft"` | `"backend fft"` |
  | not `isinstance(line.grid, Uniform)` | `"a mapped grid"` |
  | `line.mirror is not None or images is not None or line.first` | `"parity"` |
  | `data is not None or options["result"]` has factors or extra families | `"a data or result form"` |
  | `isinstance(kernel, Fitted \| Sampled \| Bound)` | `"a fitted or sampled kernel"` |
  | `kernel.value is not None` | `"a kernel with a value"` |
  | `len(kernel.terms) != 1` | `"a kernel of several terms"` |
  | `kernel.difference` | `"a difference kernel"` |
  | a factor with `logs` | `"log factors"` |
  | `options["order"] == 0` | `"order 0"` |
  | `exact_shift(theta)[0].denominator > DENOMINATOR` | `"an output shift that does not snap"` |

- `Sites.__init__` ends with `self.analyse()`, whose body is today's last two lines (`self.left`, then `self.limited`). `Sites.rule()` keeps its order of work and reads `corrections = self.corrections()` (lines 1447-1500, through the `finite` call), `weights, pairs = self.left_out()` (lines 1501-1503), then `Rule(self.points(weights, pairs), corrections, void, zeros)`; `points()` holds lines 1504-1518. Only these parts read `self.left` and `self.limited`, apart from `kept_pair()`, which `toeplitz()` reaches for difference kernels only; so `CoreSites` sets neither. The plan hashes of Task 5 check that this split changed no plan.
- `Sites.classes()` is the loop of `diagnostics.report` over the groups with `weight_class`; `Sites.origins()` is its `Counter` over `records()`. `weight_class` moves to `trapezoid` unchanged, and `diagnostics` imports it, since `trapezoid` must not import `diagnostics`.
- `CoreSites.analyse()` raises `Fallback("the core analyses no sites yet")` in this task; Tasks 3 and 4 replace it.
- `_sites` computes `why = core.reason(...)`; where it is None it tries `CoreSites(...)` and on `Fallback` keeps the message as `why`; where `why` is set it builds `Sites(...)` and sets `sites.planner = f"Python ({why})"`. The FFT checks stay where they are.
- `diagnostics.report(sites, timings)` builds `Report(sites.classes(), sites.origins(), timings, meetings, sites.planner)`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_core.py`:

```python
import pytest

import openconv as oc
from openconv.weights import stored

K, U = oc.kernels, oc.grids.Uniform
GRID = U(h=1 / 64, n=60, start=0.5 / 64)


def planner(conv):
    return next(line for line in conv.summary().splitlines() if line.startswith("planner: "))


def logged():
    return oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y, logs=1)), support="r > y")


@pytest.mark.parametrize(
    ("kernel", "grid", "options", "expected"),
    [
        (K.abel, oc.grids.Log(r0=1e-3, h=0.05, n=40), {}, "planner: Python (a mapped grid)"),
        (K.abel, GRID, {"order": 0}, "planner: Python (order 0)"),
        (lambda: K.cormack(2), GRID, {}, "planner: Python (a kernel of several terms)"),
        (K.hilbert, U(h=0.05, n=41, start=-1), {"output_shift": 0.5}, "planner: Python (a difference kernel)"),
        (logged, GRID, {"order": 2}, "planner: Python (log factors)"),
        (K.running_integral, U(h=0.05, n=21), {"data": oc.Form(oc.power(1, at=0))}, "planner: Python (a data or result form)"),
    ],
)
def test_summary_says_why_the_python_planner_took_a_plan(kernel, grid, options, expected):
    assert planner(oc.Conv(kernel(), grid, **options)) == expected


def test_summary_names_pure_mode_as_the_reason(monkeypatch):
    monkeypatch.setattr(stored, "PURE", True)
    assert planner(oc.Conv(K.abel(), GRID)) == "planner: Python (OPENCONV_PURE=1)"
```

- [ ] **Step 2: Run them to verify they fail**

Run: `$P2 uv run pytest -q tests/test_core.py`
Expected: 7 failed, each with `StopIteration`: no summary has a `planner:` line yet.

- [ ] **Step 3: Implement `core.py`, the split of `Sites`, the report and `_sites`**

As the Interfaces and Decisions say. Update the summary tests of `tests/test_diagnostics.py` that compare a whole text: insert the line `planner: Python (the core analyses no sites yet)` or the reason of their plan after the line `weights: ...`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$P2 uv run pytest -q tests/test_core.py tests/test_diagnostics.py tests/test_meetings.py tests/test_plan_digests.py`
Expected: all pass.

- [ ] **Step 5: Run the default suite**

Run: `PYTHONPATH= $P4 uv run pytest -q -n 3 > "$WS/task2-suite.txt" 2>&1; tail -3 "$WS/task2-suite.txt"`
Expected: all pass (`2061 passed` on M7b1's master, plus this task's tests). A failure names a test that compares a summary text or calls `diagnostics.report` on a stand-in; fix the test.

- [ ] **Step 6: Commit**

Run:
```bash
git add src/openconv/core.py src/openconv/trapezoid.py src/openconv/diagnostics.py src/openconv/plan.py tests/test_core.py tests/test_diagnostics.py
git commit -m "feat(plan): route plans of the slice to the core, which hands them to Python for now; summary names the planner"
```
Expected: one commit; the guard passes.

- [ ] **Step 7: Break**

In `core.reason`, delete the row of `order 0`. Run `$P2 uv run pytest -q tests/test_core.py -k order`: 1 failed, the planner line reading `the core analyses no sites yet`. `git restore src/openconv/core.py`.

---

### Task 3: The sites in C

**Files:**
- Create: `src/openconv/_core/sites.pxd`, `src/openconv/_core/sites.pyx`, `src/openconv/_core/sites.pyi`
- Modify: `src/openconv/core.py` (`CoreSites.analyse`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `q_t` and its functions, the writers of `keys.pxd`, `Store.fetch` and `record_t` (Task 1); `stored.store()`; `Fallback`; the prelude of a built `Sites` (Task 2's `analyse()` split).
- Produces:
  - `openconv._core.sites.analyse(sites: trapezoid.Sites) -> Analysis`: reads the prelude of `sites` only, and works on a `CoreSites` and on a finished Python `Sites` alike (the tests use the latter).
  - `cdef class Analysis`, declared in `sites.pxd` so that `assemble.pyx` reads its structs, with these Python methods: `__len__()` (groups), `canon(g: int) -> bytes` (the problem's canon, as `encode(problem.canon())`), `offsets(g: int) -> tuple[int, ...]`, `rows(g: int) -> bool`, `weight_class(g: int) -> str`, `members(g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]` (site numbers, outputs, bases and gaps of the group's sites, as `Group.values` holds them), `left() -> tuple[np.ndarray, np.ndarray]` (the outputs and nodes of every left-out pair, by output then node), `plain() -> np.ndarray` (an `(m, 4)` float array: output, node, term, share, as `sites.nodes`), and the attribute `count: int` (sites).
  - `sites.pxd` structs for Task 4: `group_t` (term, offsets, canon bytes, rows flag, the rows and weights record keys, gap shape and far factors for `sizes`, held exponents, loose powers by index into `located`, the sites' number, output, base, gap and point arrays) and `MAX_CORE_SITES = 2**26`, `MAX_CORE_GROUPS = 2**20`, `MAX_CORE_POINTS = 2**12`.

**Decisions.**
- The analysis ports the loop over the outputs of the Python planner for the slice, function by function, on C structs: `positions` (`trapezoid.py:330-360`), `output` (365-397), `split` (398-403), `span` (427-435), `place` (437-472), `term` (474-530), `correct` (545-593, with its restart), `carry` (594-633), `layout` (634-714), `kept` and `out_of_reach` (715-753), `left_by_end` (754-762), `end_held` and `steep` (961-992), `skips` (1037-1089), `stencil` and `around` (1156-1194), `keep` (1018-1029) and the module functions they call (`grouped`, `product`, `added`, `moved`, `anchor`, `kernel_power`, `kinked`, `bends`, `linear`, `spoils`, `singular`, `far_sides`, `preferred`, `stations`, `sides`, `converges`, `real_reach`, `leavable`, `split`). Of `problem.py` it ports `Factor` with `merge` and `moved`, `Earlier`, `Problem.__init__` with `check_convergent` and `check_positions`, `kind`, `canon`; of `tables.py`, `far_points`, `gap` and `family`. The branches for data factors, mixing families, absorbers, complex points, lifts and limit rows are outside the slice and need no port: where the analysis reaches one, it raises `Fallback`.
- Positions follow `Sites.positions` to the bit: `x = (t - t0) / h` and `tol` from `located`; `on = nearbyint(x * lattice) / lattice` as a `q_t`; a point whose `sigma` equals `y` exactly sits at the output; otherwise `on` where `fabs(x - q_to_double(on)) <= tol`, else a known point within `tol`, else `Fallback("a point off the lattice")`. A `sigma` or `tau` with an imaginary part raises `Fallback("a complex point")`.
- Exponents enter as `q_of_double(power.alpha)` and sums pass `q_tied`, as `added` does; `Group.p` is the sum of `q_to_double` of the held exponents in their order, as the Python sum of floats.
- Every place where the Python planner raises or warns raises `Fallback("a plan the Python planner rejects")` (design 6.9): `check_convergent`, a divergent site in `skips`, `check_sets`, the `MAX_LOGS` check, and any `raise` in the ported functions.
- A problem with kind `"later"`, or an `Earlier` that would need its own problem (the `("problem", key)` part of its canon), raises `Fallback("a problem the core does not build")`.
- `family()` needs c, and a miss at `fetch` refreshes from the file with Python calls, so the analysis runs in three passes: the sites and problems of every output (without the GIL); the spacing records of the distinct far-point keys, written with the writers and fetched once each, with `Fallback("a record the store lacks")` on a miss (with the GIL); then `family()` and the groups, site by site in their order (without the GIL). The group key is (term, offsets, the rows key's family part or the canon, the shared part of `split(site)`), so the groups come in the order of the Python dict.
- `weight_class(g)` follows `trapezoid.weight_class` for the slice: `"table in n"` for rows, `"universal"`, then `"table in n"` where every product factor's position has a denominator of at most `DENOMINATOR`, else `"per site"`.
- The analysis keeps every set in C arrays with linear search or a small open-addressing table; no Python `set`, `dict` or `Fraction` inside the loop over the outputs.
- `CoreSites.analyse()` raises `Fallback("limit rows")` where `self.limits` is not empty, then sets `self.analysis = analyse(self)`, then raises `Fallback("the core assembles no plans yet")` until Task 4.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_core.py` (imports: `import numpy as np`, `from openconv.trapezoid import Sites`, `from openconv._core import Fallback`, `from openconv._core.keys import encode`, `from openconv._core.sites import analyse`):

```python
KERNELS = {
    "12": K.abel,
    "13": K.abel_inverse_kernel,
    "14-0": lambda: K.cormack(0),
    "14-1": lambda: K.cormack(1),
    "14-3": lambda: K.cormack(3),
    "15-0.3": lambda: K.erdelyi_kober(0.3),
    "15-1.5": lambda: K.erdelyi_kober(1.5),
    "16": K.stieltjes,
}
FAST = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name in KERNELS
    for order in (1, 2, 6, 10, 19)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (order + 2, 60)
]


def python_sites(name, order, start, theta, n):
    try:
        return Sites(KERNELS[name](), U(h=1 / 64, n=n, start=start / 64), order=order, theta=theta)
    except ValueError:
        return None


def groups_of(sites):
    return [
        (encode(g.problem.canon()), g.offsets, g.rows, np.frombuffer(g.values).reshape(-1, g.width)[:, :4])
        for g in sites.groups.values()
    ]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "order", "start", "theta", "n"), FAST)
def test_the_core_finds_the_sites_of_the_python_planner(name, order, start, theta, n):
    sites = python_sites(name, order, start, theta, n)
    if sites is None:
        pytest.skip("the Python planner rejects this plan")
    found = analyse(sites)
    assert len(found) == len(sites.groups)
    for g, (canon, offsets, rows, members) in enumerate(groups_of(sites)):
        assert (found.canon(g), found.offsets(g), found.rows(g)) == (canon, offsets, rows)
        np.testing.assert_array_equal(np.column_stack(found.members(g)), members)
    pairs = [(i, j) for i, left in enumerate(sites.left) for j in sorted(left)]
    assert list(zip(*found.left(), strict=True)) == pairs
    np.testing.assert_array_equal(found.plain(), np.array(sites.nodes, float).reshape(-1, 4))
    assert found.count == sites.count
```

and:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_leaves_an_exponent_past_int64_to_python():
    kernel = oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.power(1e-5, at=0)), support="r > y")
    with pytest.raises(Fallback, match="int64"):
        analyse(Sites(kernel, GRID, order=6))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_leaves_a_point_off_the_lattice_to_python():
    with pytest.raises(Fallback, match="off the lattice"):
        analyse(Sites(K.abel(), U(h=1 / 64, n=60, start=0.3 / 64), order=6))
```

Where a case of `FAST` is a plan the Python planner raises for, the test skips it; Task 4 tests that the core hands those plans to Python.

- [ ] **Step 2: Run them to verify they fail**

Run: `$P2 uv run pytest -q tests/test_core.py -k "core_finds or int64 or lattice"`
Expected: an `ImportError` for `openconv._core.sites` at collection.

- [ ] **Step 3: Implement `sites.pxd`, `sites.pyx`, `sites.pyi` and `CoreSites.analyse`**

As the Interfaces and Decisions say. Build the port in the order of the Decisions' first list, and after each function run the test on the cases that reach it, kernel 12 at order 6 and n = 60 first: `$P2 uv run pytest -q tests/test_core.py -k "core_finds and 12-k6" -x`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$P2 uv run pytest -q tests/test_core.py`
Expected: all pass (about 320 cases of `FAST`, the skipped ones the plans that the Python planner rejects), in under 2 minutes.

- [ ] **Step 5: Commit**

Run:
```bash
git add src/openconv/_core/sites.pxd src/openconv/_core/sites.pyx src/openconv/_core/sites.pyi src/openconv/core.py tests/test_core.py
git commit -m "feat(core): the sites of a plan of the slice in C"
```
Expected: one commit; the guard passes.

- [ ] **Step 6: Break**

In the port of `positions`, compare `fabs(x - on) < tol` in place of `<=`. Run `$P2 uv run pytest -q tests/test_core.py -k core_finds -x`: a case fails at its canons or left-out pairs, or no case does; in that case a point exactly `tol` off never occurs in the matrix, and the ledger says so. `git restore src/openconv/_core/sites.pyx`. Then in `buf_ratio`, write `"n/1"` for integers: the first case fails at its canon. `git restore src/openconv/_core/keys.pxd src/openconv/_core/keys.pyx`.

---

### Task 4: The weights and C in C

**Files:**
- Create: `src/openconv/_core/assemble.pyx`, `src/openconv/_core/assemble.pyi`
- Modify: `src/openconv/core.py` (`CoreSites.analyse` assembles; `corrections`, `left_out`, `classes`, `origins`)
- Test: `tests/test_core.py`, `tests/conftest.py` (the fixture `python_planner`)

**Interfaces:**
- Consumes: `Analysis` and `group_t` (Task 3); `fetch`, `record_t` (Task 1); `Sites.points` and the split of `rule()` (Task 2).
- Produces:
  - `openconv._core.assemble.assemble(sites: trapezoid.Sites, analysis: Analysis) -> Assembly`.
  - `Assembly` with the attributes `rows: np.ndarray`, `cols: np.ndarray`, `values: np.ndarray` (the entries of C from the sites, in the Python planner's order: groups, then sites, then stencil nodes), `weights: np.ndarray` (node weights), `pairs: np.ndarray` (`(m, 2)`, the left-out pairs without the nodes that every output leaves out), `classes: dict[str, int]` and `origins: dict[str, int]`.
  - `CoreSites.corrections()` returns the CSR matrix of the entries and the plain values; `CoreSites.left_out()` returns `(assembly.weights, assembly.pairs)`.

**Decisions.**
- Records, by group: a rows group reads, for each reduced problem of `far_reduced` (one, without logs), the rows record under `rows_key` (`tables.py:170-175`) and takes c from its ints; a single group reads the weight record under `weights_key` (`tables.py:165-168`), once per key. Keys are written with the writers and read with `fetch`; a miss raises `Fallback("a record the store lacks")`. The fetch codes give `origins` (`"shipped"`, `"cached"`, `"computed"`), each key counted once as `records()` lists them.
- A rows group's weights follow `tables.batch` without logs (`tables.py:216-260`): `x = 1 / gaps`, `start = clip(floor(1024 c x) - 2, 0, 29)`, `t = 1024 c x - start`, the Lagrange basis on nodes 0 to 5 with the products in the order of the Python list, then `size` times the basis applied to rows `start` to `start + 5`. `size` follows `tables.sizes` in double, with the odd sign; where a factor or a partial product is not a normal float, `Fallback("sizes past the doubles")`.
- u follows `Sites.smooth` (`trapezoid.py:1225-1245`): the coefficient, then `dphi` at the node, `scale` at the output, the held factors, and the loose factors `|r - sigma|^alpha` (times the sign where odd), with `sigma` from `located` at the site's output, all as one product with the binary exponents apart, as `wide_product` does. The held factors are `|ratio|^alpha` with `ratio` equal to 1 on a `Uniform` grid: the core skips them, which is exact, since a mantissa of 0.5 times a mantissa is exact.
- The coefficient comes from one call `term.coefficient_at(y[outputs], grid.r[nodes])` over the stencil nodes of every site of the plan. It and the `fetch` of the records come before the loops over groups and sites.
- `step(h, 1 + p)` follows `trapezoid.step` with `pow`; outside `TINY` to `BIG`, `Fallback("a power of h past the doubles")`. The entry is the `wide_product` of `m`, the weight and u, with `e + twos` added, as `rule()` forms it (`trapezoid.py:1474-1476`).
- A non-finite u or entry raises `Fallback("values that are not finite")`; the Python planner then raises its `not_finite` error.
- The plain values (none in the probed plans, but `term()` adds them at left-out nodes that no site takes) come in `CoreSites.corrections()` from one call `term(y, r)` over all plain pairs, times `data(r)`, `dphi` and `scale`, times `h * share`, as `rule()` computes them (`trapezoid.py:1483-1496`).
- `CoreSites.corrections()` passes the entries and the plain values to `sparse.coo_array(...).tocsr()` in the order of `rule()`, then to `self.finite`, so the sums of duplicate entries add in the same order.
- `pairs` and `weights` follow `rule()` and `node_weights()`: `everywhere` is the set of nodes that every output leaves out, computed in C from `analysis.left()`.
- `CoreSites.analyse()` runs `analyse` and `assemble` and keeps both; no state outside the object changes before both finish, so a `Fallback` leaves nothing behind.
- `tests/conftest.py` gains the fixture `python_planner(monkeypatch)`, which sets `core.reason` to return `"a test of the Python planner"`, for the existing tests that patch the Python planner's internals.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_core.py`:

```python
SLOW = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}", marks=pytest.mark.slow)
    for name in KERNELS
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for order, n in [*((k, m) for k in range(1, 20) for m in (k + 2, k + 9, 300)), (1, 3000), (6, 3000), (19, 3000)]
]
EXPECTED_FALLBACKS: dict[str, str] = {}


def python_rule(*args, **options):
    try:
        return Sites(*args, **options).rule()
    except ValueError:
        return None


def same_matrix(a, b):
    assert a.shape == b.shape
    np.testing.assert_array_equal(a.indptr, b.indptr)
    np.testing.assert_array_equal(a.indices, b.indices)
    largest = np.repeat([np.abs(b.data[s:e]).max(initial=0) for s, e in itertools.pairwise(b.indptr)], np.diff(b.indptr))
    assert np.all(np.abs(a.data - b.data) <= 1e-12 * largest)


def agree(core_rule, python):
    same_matrix(core_rule.corrections, python.corrections)
    for x, y in zip(core_rule.points.left_out, python.points.left_out, strict=True):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_allclose(core_rule.points.weights, python.points.weights, rtol=1e-12, atol=0)
    assert (core_rule.void, core_rule.zeros) == (python.void, python.zeros)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "order", "start", "theta", "n"), FAST + SLOW)
def test_the_core_plans_agree_with_the_python_plans(request, name, order, start, theta, n):
    args, options = (KERNELS[name](), U(h=1 / 64, n=n, start=start / 64)), {"order": order, "theta": theta}
    python = python_rule(*args, **options)
    if python is None:
        with pytest.raises(Fallback):
            core.CoreSites(*args, **options)
        return
    try:
        found = core.CoreSites(*args, **options)
    except Fallback as err:
        assert EXPECTED_FALLBACKS.get(request.node.callspec.id) == str(err)
        return
    agree(found.rule(), python)
```

and the tests of the Review Focus:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_summary_names_the_core_for_a_plan_of_the_slice():
    assert planner(oc.Conv(K.abel(), GRID, order=6, output_shift=0.5)) == "planner: core"


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_store_miss_hands_the_plan_to_python_and_the_next_one_to_the_core(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    first = oc.Conv(K.abel(), GRID, order=7)
    second = oc.Conv(K.abel(), GRID, order=7)
    assert (planner(first), planner(second)) == ("planner: Python (a record the store lacks)", "planner: core")
    same_matrix(second._corrections, first._corrections)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_threads_plan_in_the_core_alike():
    def plan(name):
        return core.CoreSites(KERNELS[name](), GRID, order=6, theta=0.5).rule()

    with ThreadPoolExecutor(4) as pool:
        rules = list(pool.map(plan, ["12", "13", "12", "13"] * 4))
    for rule, alone in zip(rules, map(plan, ["12", "13"] * 8), strict=True):
        agree(rule, alone)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_user_kernel_in_the_slice_plans_in_the_core():
    kernel = oc.Kernel(oc.Term(lambda y, r: 1 + r * r, oc.power(-0.5, at=lambda y: y)), support="r > y")
    oc.Conv(kernel, GRID, order=6)
    assert planner(oc.Conv(kernel, GRID, order=6)) == "planner: core"
    agree(core.CoreSites(kernel, GRID, order=6).rule(), Sites(kernel, GRID, order=6).rule())


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    ("kernel", "grid", "reason"),
    [
        (
            lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.power(1e-5, at=0)), support="r > y"),
            GRID,
            "a number past int64",
        ),
        (K.abel, U(h=1 / 64, n=60, start=0.3 / 64), "a point off the lattice"),
    ],
)
def test_the_python_planner_takes_what_the_core_cannot_hold(kernel, grid, reason):
    assert planner(oc.Conv(kernel(), grid, order=6)) == f"planner: Python ({reason})"


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_divergent_plan_raises_the_python_planners_error():
    with pytest.raises(ValueError, match="diverges"):
        oc.Conv(K.abel_inverse_kernel(), U(h=1 / 64, n=60), order=6)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `$P2 uv run pytest -q tests/test_core.py -k "agree or names_the_core or store_miss or threads or user_kernel or cannot_hold or divergent" -x`
Expected: an `ImportError` for `openconv._core.assemble` once `CoreSites` imports it; before that, the first agreement case fails at `EXPECTED_FALLBACKS.get(...) == str(err)` with `the core assembles no plans yet`.

- [ ] **Step 3: Implement `assemble.pyx`, `assemble.pyi`, the `CoreSites` methods and the fixture**

As the Interfaces and Decisions say.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$P2 uv run pytest -q tests/test_core.py > "$WS/task4-core.txt" 2>&1; tail -3 "$WS/task4-core.txt"`
Expected: all pass. A case that falls back with a reason other than those of the Python planner's rejections is a gap in the port: fix it, or, for a reason the slice cannot avoid, add its id to `EXPECTED_FALLBACKS` with a ledger ruling.

- [ ] **Step 5: Run the slow matrix**

Run: `$P6 uv run pytest -q -n 3 -m slow tests/test_core.py > "$WS/task4-slow.txt" 2>&1; tail -3 "$WS/task4-slow.txt"`
Expected: all pass (1920 cases), in under 30 minutes.

- [ ] **Step 6: Run the default suite**

Run: `PYTHONPATH= $P4 uv run pytest -q -n 3 > "$WS/task4-suite.txt" 2>&1; tail -3 "$WS/task4-suite.txt"`
Expected: all pass. A failure is either a disagreement of the core, which the matrix lacks a case for (add the case to `FAST`, then fix the core), or a test that patches the Python planner's internals for a plan of the slice (give it the fixture `python_planner`). Note each in the ledger.

- [ ] **Step 7: Commit**

Run:
```bash
git add src/openconv/_core/assemble.pyx src/openconv/_core/assemble.pyi src/openconv/core.py tests/test_core.py tests/conftest.py
git commit -m "feat(core): the weights and C of a plan of the slice in C"
```
Expected: one commit; the guard passes. Commit any test given `python_planner` in Step 6 with it.

- [ ] **Step 8: Break**

In the port of the Lagrange basis, swap `start + 5` for `start + 4` as the last row. Run `$P2 uv run pytest -q tests/test_core.py -k "agree and 12-k6" -x`: a case with rows fails at its data. `git restore src/openconv/_core/assemble.pyx`.

---

### Task 5: The gate, the times and the docs

**Files:**
- Modify: `tests/test_plan_digests.py` (core cases), `tests/plan_hashes.py` (exact-part hashes, core counts)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (5.2 at lines 239 and 250, 10 at line 697, 17 at 995-997), `docs/reference/api.md` and `docs/backends-and-accuracy.md` (the summary's text), `docs/reference/changelog.md`
- Test: the plan digests; the default suite in three runs

**Interfaces:**
- Consumes: everything above.
- Produces: `plan_hashes.digest(rule, exact: bool = False) -> str`; each line of the `.jsonl` files gains `"x"` (the digest of the exact parts) and `"core"` (whether the sites were a `CoreSites`); `compare()` adds the lines `plans differ in exact parts: N` and `core plans: a and b`.

**Decisions.**
- `tests/test_plan_digests.py` adds `CORE`, a dict of the cases `"abel"` and `"abel-10-theta"` built as `core.CoreSites` with the arguments of `CASES`, and `test_core_plans_match_the_stored_digests_of_the_python_planner` (skipped in pure mode): it compares `parts(CORE[name]().rule())` with the stored parts of that name, by the loop of `test_corrections_and_points_match_the_stored_ones`, which moves into a helper both tests call. The keys digest hashes `Problem.key`, a `repr` of the canon that the core does not write; Task 3's test already compares the core's canons with the Python ones, so the core cases skip the keys test. No digest is stored anew.
- `plan_hashes.py` keeps patching `trapezoid.Sites.rule`, which `CoreSites` inherits, so core plans are hashed too.
- The gate: the default suite on master (`5b86f7d` or the base of the branch), on the branch, and on the branch with `OPENCONV_PURE=1`. Pure against master: `0 differ`. Branch against master: `0 differ in exact parts`, with the count of core plans reported.
- The times: kernel 12 at shift 0 and 1/2 and kernel 13 at shift 1/2, order 6, n = 2000 and 10^4, warm (a second `Conv` in the process), the laps "sites" plus "weights and C" from `conv._report.timings`, best of 3, interleaved with master on a quiet machine. The target of this plan is half of design goal 1's budget: 4.5 ms at n = 2000 and 27 ms at 10^4. A miss is recorded in the ledger and the spec, not a stop: M7b4 trims.

- [ ] **Step 1: Write the core digest cases**

Add `CORE` and the test to `tests/test_plan_digests.py` as the Decisions say.

- [ ] **Step 2: Run them, then break the core to see them fail**

Run: `$P2 uv run pytest -q tests/test_plan_digests.py -k core`
Expected: 2 passed, since Tasks 3 and 4 hold. Then in `assemble.pyx`, drop the `e + twos` exponent of the entries: both fail at `data`. Restore with `git restore src/openconv/_core/assemble.pyx`.

- [ ] **Step 3: Extend `plan_hashes.py`**

As the Interfaces say.

- [ ] **Step 4: Run the three suites and compare**

Run:
```bash
BASE=$(git merge-base master HEAD)
git worktree add "$WS/master" "$BASE"
(cd "$WS/master" && /home/ohaas/phd/openConv/.venv/bin/python setup.py -q build_ext --inplace)
PYTHONPATH="$WS/master/src:$WS/master/tests" PLAN_HASHES="$WS/h-master" $P4 .venv/bin/python -m pytest -q -n 3 -p plan_hashes "$WS/master/tests" > "$WS/suite-master.txt" 2>&1
PYTHONPATH=tests PLAN_HASHES="$WS/h-branch" $P4 uv run pytest -q -n 3 -p plan_hashes > "$WS/suite-branch.txt" 2>&1
OPENCONV_PURE=1 PYTHONPATH=tests PLAN_HASHES="$WS/h-pure" $P4 uv run pytest -q -n 3 -p plan_hashes > "$WS/suite-pure.txt" 2>&1
tail -1 "$WS"/suite-*.txt
uv run python tests/plan_hashes.py "$WS/h-master" "$WS/h-pure"
uv run python tests/plan_hashes.py "$WS/h-master" "$WS/h-branch"
```
Expected: three green suites; master against pure: `0 differ`; master against branch: `plans differ in exact parts: 0`, and `core plans: 0 and N` with N in the hundreds (an estimate). The master run imports the master `.so` files that the worktree build makes; if the branch's `PYTHONPATH` reaches the master tree, the ledger records it and the run repeats with the paths above.

- [ ] **Step 5: Time the slice**

Write `$WS/times.py` (not committed): for each case of the Decisions, three rounds; in each round, in a fresh `OPENCONV_CACHE_DIR=$(mktemp -d)`, one `Conv` to warm, then one timed `Conv`, printing the laps. Run it on the branch and on master interleaved, with no suite running (`uptime` load below 2):

```bash
for round in 1 2 3; do
  PYTHONPATH="$WS/master/src" $P2 .venv/bin/python "$WS/times.py" master
  $P2 uv run python "$WS/times.py" branch
done > "$WS/times.txt"
git worktree remove --force "$WS/master"
```
Expected: per case, the best of 3 on the branch below master's, and at or under the targets of the Decisions; a miss goes to the ledger with its numbers.

- [ ] **Step 6: Update the spec, the docs and the changelog**

Core spec 5.2: under `_core/`, add `core.py  which plans the core takes, and the sites of a core plan`, `_core/sites  the sites of the slice in C`, `_core/assemble  the weights and C of the slice in C`, in the format around them; in the times paragraph at line 250, the numbers of Step 5 for warm plans. Section 10 at line 697: replace "The planner runs in Python, once per `Conv`." by "The planner runs once per `Conv`: in the compiled core for the plans of its slice (`docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 7), else in Python, which is also the reference." Section 17: mark M7b2 done with its date and commit, and note spec changes 1 to 7 of this plan. In `docs/reference/api.md` and `docs/backends-and-accuracy.md`, add the line `planner: core` to every summary text shown and one sentence on what the line says. The changelog's Unreleased section: "Plans of one-term kernels on uniform grids (the Abel transform, its inverse kernel, Cormack and Erdélyi-Kober kernels without logs, Stieltjes) now find their sites and build C in compiled code, from weights that the package ships or that an earlier plan stored. `summary()` names the planner on a new line. No action is needed."

Run: `uv run mkdocs build --strict 2>&1 | tail -2`
Expected: the build passes.

- [ ] **Step 7: Commit**

Run:
```bash
git add tests/test_plan_digests.py tests/plan_hashes.py docs
git commit -m "docs(core): M7b2 gates, times and the planner line in the summary"
```
Expected: one commit; the guard passes.

- [ ] **Step 8: Break**

In `core.reason`, drop the check of `kernel.difference`. Run `$P2 uv run pytest -q tests/test_core.py -k difference`: 1 failed (the core takes a difference kernel and plans it, or falls back with another reason). `git restore src/openconv/core.py`.
