# M7d3c: Exact Numbers Past int64 in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Plans whose exact numbers pass int64 run in the core: abel() on Atomic grids from about 5000 nodes, kernel pairs on Sinh grids, output shifts with a full mantissa, and points whose Fraction passes int64. Every "a number past int64" and "a point off the lattice" fallback goes. This is the second of three plans of M7d3 (design Section 9; the user ruled on 2026-11-07 that GMP and MPFR are allowed C dependencies).

**Architecture:** `q_t` stays two int64 and keeps its fast path. A value that does not fit is held in a thread-local arena of GMP `mpq_t` that `analyse` creates and frees; `q_t` then holds a handle (`d == 0`, `n` the signed handle), so sign and zero tests on `n` keep their meaning. The arena has a kept region (the prelude) and a scratch region that each output resets; a handle carries its generation, and a stale or unknown handle marks the overflow flag as today. Doubles round through MPFR, strings through GMP. No big value leaves `analyse`: `far_t` holds doubles.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, GMP 6.3, MPFR 4.2, NumPy, SciPy, mpmath, setuptools, uv, cibuildwheel, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 6.3, 8 and 9. Behavior reference: `src/openconv/trapezoid.py` (`Sites.positions`, `Sites.term`, `tied`), Python's `Fraction` and `float(Fraction)`.

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `5dbaab8` (M7d3a) with the scripts `bits.py`, `where.py` and `scan.py` in the session scratchpad's `m7d3c` folder, 2026-11-07:
- Every "a number past int64" of the test matrix and of the timing cases comes from exact sums or differences of positions in steps, Fractions of floats with different binary exponents: `positions` (the output's position plus a shift with a full mantissa), the kernel pairs of `term`, and the far points of Atomic grids. Python's canons stay small: in abel() on Atomic at n = 5000, 729 numbers of the canons, the widest 54 bits. The wide values are intermediates; a few canon points of Sinh grids pass int64.
- `ratio.pxd` is C in a verbatim block: each extension module has its own copy of its `static _Thread_local` state. `weights/_problem.pyx` keeps its own flag and never sees the arena of `sites.pyx`, so its shadow ratios fall back to Fractions as today.
- In `sites.pyx`, `n` or `d` is read as a number in these places only: `qeq` (both fields), `fail` and `good`, `positions` (`at.d == 0` after `q_of_double`, "a point off the lattice"), `vanishes` (`Fraction(lo.n, lo.d)`), `leaves` (`P.reach.d != 0`, where `d == 0` marks no reach), `weight_class` (`at.d > C_DENOMINATOR`), the four `q_of(shape.d, shape.n)` reciprocals, the identity (`buf_int` of `alpha.n` and `alpha.d`), `ratio` and the declared exponents in `analyse`. Reads of `d == 1` (a node) and of the sign or zero of `n` keep their meaning for a handle.
- `q_t` values live past one output only in the prelude (`shift`, `reach`, `decl_alpha`, `mix_alpha` and the others that `analyse` sets before `run`); the groups of the result hold `far_t` only.
- Timing on `937226b` (`m7d3/timing/out.txt`): abel() on `Atomic(r0=0.01, h=10/n, n, t0=h/2)` at n = 10^4 plans in Python in 2.8 s, "a number past int64".
- This machine has the GMP and MPFR runtimes but no headers. The headers of `libgmp-dev 6.3.0` and `libmpfr-dev 4.2.1` are unpacked in `~/.local/opt/gmp-mpfr-dev`, with `libgmp.so` and `libmpfr.so` pointing at the system's runtimes; a test program builds and links against them.

Tests and scripts run throttled and in a memory cap. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev
export CPATH=$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$GM/usr/lib/x86_64-linux-gnu
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-07-m7d3c-big-ratios
```

`CPATH` and `LIBRARY_PATH` must be set in every shell that builds, syncs or commits (the commit hook runs `uv sync`). `P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. Rebuild with `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble, openconv.weights._problem"`, never while a pytest runs in the tree, and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`. `OPENCONV_TEST_CACHE=<folder>` keeps the test cache warm across runs of one task.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan. Small: a `q_t` with `d > 0`. Big: a value past int64, held in the arena; its `q_t` is a handle. Invalid: `n == 0` and `d == 0`. Kept and scratch: the arena's two regions.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10). The arena is thread-local and belongs to one call of `analyse`.
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks. The arena allocates no memory once its regions have grown to a plan's need.
- Plans the core took on `5dbaab8` stay bit for bit, and plans with small values only take the same paths: the big path starts where a small operation would have marked the flag.
- Exactness: a big value is the exact Fraction that Python holds; `q_to_double` rounds it once, to nearest with ties to even, as `float(Fraction)`.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, big numbers included.
- Sane limits (user rule 2026-09-30): `MAX_CORE_RATIOS = 2**16` big values per region and `MAX_RATIO_BITS = 2**12` bits per numerator or denominator, in `src/openconv/_core/sites.pyx` beside `MAX_CORE_SITES`; past either the plan falls back with "a plan past MAX_CORE_RATIOS" or "a plan past MAX_RATIO_BITS".
- Dependencies: GMP and MPFR, linked by every extension module. Wheels bundle them (auditwheel, delocate); the sdist needs their headers.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7d3c-big-ratios` from `master` after M7d3a merges. Commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A handle read as a number** (Task 1): any place that reads `n` or `d` of a big value as digits writes a handle into a key or an index. Expected: none; the identity, the keys and the reciprocals go through `q_*` helpers. Test: the big-ratio rows of `same_sites`, whose records the Python planner's keys match.
2. **A big value across outputs** (Task 1): a scratch handle kept past its output. Expected: the generation check marks the flag, and the plan falls back instead of reading another value. Test: `test_a_stale_handle_marks_the_flag`.
3. **Ties of big sums** (Task 1): `q_tied` of a big value within 1e-9 of an integer, such as an exponent sum. Expected: the integer, as `tied`. Test: the tie row of `test_big_ratios_compute_as_fractions`.
4. **Two plans in one thread, and threads** (Task 1): the arena of one `analyse` freed before the next, and two threads planning at once. Expected: each plan as alone. Test: `test_plans_in_threads_keep_their_own_arena`.
5. **Building without the headers** (Task 2): an sdist build on a machine without GMP. Expected: the compiler's error names `gmp.h`, and the getting-started page says which packages to install. Test: none; the install note and CI.

**Spec changes for review:** Sections 6.3, 8.17 (new) and 9, as Task 3, Step 3 lists them.

---

### Task 1: Big ratios in the core

**Files:**
- Modify: `src/openconv/_core/ratio.pxd`, `src/openconv/_core/keys.pxd`, `src/openconv/_core/sites.pxd`, `src/openconv/_core/sites.pyx`, `src/openconv/_core/sites.pyi`, `src/openconv/_core/assemble.pyx`, `setup.py`
- Test: `tests/test_core.py`, `tests/test_ratio.py` (new)

**Interfaces:**
- Produces in `ratio.pxd` (all `noexcept nogil`): `q_eq(q_t a, q_t b) -> bint` (value equality), `q_valid(q_t a) -> bint` (not invalid), `q_inv(q_t a) -> q_t` (1/a for a != 0), `q_den_gt(q_t a, int64_t bound) -> bint` (the denominator of a passes bound), `q_strlen(q_t a) -> size_t` and `q_str(q_t a, char *out) -> size_t` (the str of the Fraction, "n" or "n/d"), `q_arena_open(size_t ratios, size_t bits) -> void *` (makes and installs this thread's arena, returns the one it replaces), `q_arena_close(void *previous) -> void`, `q_arena_output() -> void` (resets the scratch region, next generation), `q_capped() -> int` (0, or 1 for MAX_CORE_RATIOS, 2 for MAX_RATIO_BITS; clears), and `q_of_text(const char *text) -> q_t` (a base-16 "n/d"). The existing `q_*` functions keep their signatures and take big operands.
- Produces in `src/openconv/_core/sites.pyx`: `MAX_CORE_RATIOS = 2**16`, `MAX_RATIO_BITS = 2**12`, read by `analyse` and `ratio_ops` at each call.
- Produces in `sites.pxd`: `far_t` with `double alpha`, `double at`, `bint odd`, `int logs`.
- Produces in `src/openconv/_core/sites.pyx` (a test entry, with its stub): `ratio_ops(texts: list[str], stale: bool = False) -> list[str]`, which opens an arena, parses each base-16 "n/d" and returns, as decimal strs of Fractions and reprs of floats, the results of `q_add`, `q_sub`, `q_mul`, `q_cmp`, `q_floor`, `q_ceil`, `q_to_double`, `q_tied`, `q_inv`, `q_eq` and `q_neg` for each pair of neighbours; the test compares them with Fraction arithmetic. With `stale`, it calls `q_arena_output()` between `q_add` of the first pair and a `q_cmp` of that sum, and returns `["flag"]` where the flag is set.

- [ ] **Step 1: Write the failing tests**

In `tests/test_ratio.py`:

```python
CASES = [
    (Fraction(2**62 + 1, 3), Fraction(-(2**61), 7)),
    (Fraction(0.123456789) + 199, Fraction(1, 2**60)),
    (Fraction(2**100 + 1, 2**64), Fraction(-(2**100), 2**64 + 1)),
    (Fraction(10**30) + Fraction(1, 10**12), Fraction(-(10**30))),
    (Fraction(1e-5) + Fraction(0.99999), Fraction(2**70 + 1, 2**70)),
]


@pytest.mark.parametrize(("a", "b"), CASES)
def test_big_ratios_compute_as_fractions(a, b):
    got = ratio_ops([f"{x.numerator:x}/{x.denominator:x}" for x in (a, b)])
    assert got == reference(a, b)
```

`reference(a, b)` builds the same list from Fraction arithmetic: `str(a + b)`, `str(a - b)`, `str(a * b)`, the sign of `a - b`, `math.floor(a)`, `math.ceil(a)`, `repr(float(a))`, `str(tied(a))` with `openconv.weights.problem.tied`, `str(1 / a)`, `a == b`, `str(-a)`. The fifth row is the tie row: `Fraction(1e-5) + Fraction(0.99999)` lies within 1e-9 of 1. Add `test_a_stale_handle_marks_the_flag`: `ratio_ops` of the first row with `stale=True` returns `["flag"]`. Add `test_a_full_arena_names_the_cap`: with `monkeypatch.setattr(sites, "MAX_CORE_RATIOS", 1)` and the third row, whose operands are both big, `ratio_ops` raises `Fallback("a plan past MAX_CORE_RATIOS")`; with `MAX_RATIO_BITS = 64` and the third row, `Fallback("a plan past MAX_RATIO_BITS")`.

In `tests/test_core.py`, replace `test_a_ratio_past_int64_within_an_output_stops_the_core` by `test_a_ratio_past_int64_within_an_output_plans_in_the_core` (same rows, `same_sites` instead of `pytest.raises`), `test_a_plan_after_a_ratio_past_int64_plans_in_the_core` by `test_plans_in_threads_keep_their_own_arena` (the second row of that test and `Sites(K.abel(), GRID, order=6)`, each planned in two threads of a `ThreadPoolExecutor` at once and then once more in this thread, every run through `same_sites`), and `test_an_output_shift_past_int64_at_later_outputs_leaves_the_core` by `test_an_output_shift_past_int64_plans_in_the_core` (the same plan: `planner(conv) == "planner: core"`, and `same_matrix` against `Sites(...).rule()` as `test_an_output_shift_that_does_not_snap_plans_in_the_core`). Add:

```python
BIG_PLANS = {
    "atomic-abel": lambda: (K.abel(), Atomic(r0=0.01, h=10 / 200, n=200, t0=0.1 * 10 / 200)),
    "sinh-lorentzian": lambda: (K.lorentzian(0.01), Sinh(r0=1, h=8 / 100, n=100, t0=4 / 100)),
    "pair-at-0": lambda: (
        oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.power(1e-5, at=0)), support="r > y"),
        GRID,
    ),
    "off-lattice": lambda: (K.abel(), U(h=1 / 64, n=60, start=1e-4 / 64)),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("name", BIG_PLANS)
def test_plans_with_ratios_past_int64_plan_in_the_core(name):
    kernel, grid = BIG_PLANS[name]()
    same_sites(Sites(kernel, grid, order=6))
    assert planner(oc.Conv(kernel, grid, order=6)) == "planner: core"
```

`test_the_python_planner_takes_what_the_core_cannot_hold` keeps its name and takes two rows: the "pair-at-0" plan with `MAX_CORE_RATIOS = 0`, reason "a plan past MAX_CORE_RATIOS", and with `MAX_RATIO_BITS = 32`, reason "a plan past MAX_RATIO_BITS" (a `monkeypatch` argument and a `cap` parameter). `BY_DESIGN` becomes `("mixed weights past the guard",)`.

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_ratio.py tests/test_core.py -k "ratio or arena or past_int64 or cannot_hold or stale or cap" 2>&1 | tail -15`
Expected: FAIL: `ratio_ops` cannot be imported; the core rows fail with `Fallback: a number past int64` or `a point off the lattice`.

- [ ] **Step 3: Implement the arena and the big path in `ratio.pxd`**

Encoding: a big value's `q_t` is `{±((gen << 32) | (slot + 1)), 0}`, the sign that of the value, the slot holding its absolute value; `gen` 0 is the kept region, scratch generations run from 1 to `2**30 - 1` and wrap past it. `q_norm` and `q_of_double` create a big value where they would have marked the flag, if this thread has an arena; otherwise they behave as today. An operation with a big operand loads both into the arena's scratch `mpq_t`, computes with `mpq_add`, `mpq_mul` or `mpq_cmp`, and stores the result through one `q_put`, which returns a small `q_t` where numerator and denominator fit int64. `q_neg` flips the handle's sign. `q_floor` uses `mpz_fdiv_q` and marks the flag past int64. `q_to_double` rounds with `mpfr_set_q` at 53 bits and `MPFR_RNDN`, then `mpfr_get_d`. `q_tied` of a big value rounds that double and returns the integer within 1e-9 where it fits int64, else the value. A handle whose region, generation or slot does not exist loads as 0 and marks the flag; past `MAX_CORE_RATIOS` or `MAX_RATIO_BITS`, `q_put` sets the cap and the flag and returns invalid. The arena allocates its slots in blocks and reuses each `mpq_t` after a reset; `q_arena_close` clears every slot it initialised.

- [ ] **Step 4: Run `tests/test_ratio.py`**

Run: `timeout 900 uv run python -c "import openconv._core.sites" && PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_ratio.py 2>&1 | tail -5`
Expected: PASS.

- [ ] **Step 5: Make `sites.pyx`, `keys.pxd` and `assemble.pyx` take big values**

`analyse` opens the arena with the two caps at its start, before it converts any Fraction, and closes it in a `finally`, restoring the arena it replaced; `run` calls `q_arena_output()` before each output. `fail` raises the cap's reason where `q_capped()` names one, else "a number past int64" where the flag is set, as today. The places the Paths list names change thus: `qeq` becomes `q_eq`; `good` and the check after `q_of_double` in `positions` test `q_valid`, so "a point off the lattice" goes; `vanishes` passes `q_fraction(lo)` and `q_fraction(hi)`, a helper that reads `q_str`; `leaves` tests `q_valid(P.reach)`; `weight_class` uses `q_den_gt`; the reciprocals use `q_inv`; the identity writes each held exponent with a new `buf_q`, which writes `buf_int(n)` and `buf_int(d)` for a small value and `buf_int(0)`, `buf_int(0)` and `buf_ratio` for a big one; `ratio` and the declared exponents parse a Fraction past int64 with `q_of_text(f"{x.numerator:x}/{x.denominator:x}")`; the `fabs(v) >= 2**62` check in `positions` stays (a position past 2**62 steps is no node). `buf_ratio` in `keys.pxd` writes `q_str` for a big value. `far_t` takes `q_to_double` of `alpha` and of `at` where the groups are built, and `assemble.pyx` reads the doubles. `setup.py` passes `libraries=["mpfr", "gmp"]` to every extension.

- [ ] **Step 6: Run the new and the changed tests**

Run: `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble, openconv.weights._problem" && PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_ratio.py tests/test_core.py 2>&1 | tail -15`
Expected: PASS, except rows of `MAPPED_SITES`, `FAR_SITES` and `test_the_core_agrees` that now plan in the core where they fell back; fix any of those whose `same_sites` or `agree` fails before going on.

- [ ] **Step 7: Run the default suite**

Run: `OPENCONV_TEST_CACHE=$WS/cache PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 > $WS/suite-1.txt 2>&1; tail -5 $WS/suite-1.txt`
Expected: all pass.

- [ ] **Step 8: Commit**

```bash
git add src/openconv/_core setup.py tests/test_ratio.py tests/test_core.py docs/superpowers/plans/2026-11-07-m7d3c-big-ratios.md
git commit -m "feat(core): hold exact numbers past int64 in GMP and plan them in the core"
```

### Task 2: Packaging with GMP and MPFR

**Files:**
- Modify: `.github/workflows/ci.yml`, `.github/workflows/docs.yml`, `.github/workflows/slow.yml`, `.github/workflows/publish.yml`, `pyproject.toml` (`[tool.cibuildwheel]`), `README.md`, `docs/getting-started.md`

**Interfaces:**
- Consumes: `setup.py`'s `libraries=["mpfr", "gmp"]` (Task 1).

- [ ] **Step 1: Install the headers in every job that builds**

Every job that runs `uv sync` or builds the sdist gets, before it, on Linux `sudo apt-get install -y libgmp-dev libmpfr-dev`, and on macOS `brew install gmp mpfr` followed by appending `CPATH=$(brew --prefix)/include` and `LIBRARY_PATH=$(brew --prefix)/lib` to `$GITHUB_ENV`; matrix jobs use `if: runner.os == 'Linux'` and `if: runner.os == 'macOS'`.

- [ ] **Step 2: Bundle the libraries in the wheels**

`[tool.cibuildwheel.linux]` takes `before-all = "dnf install -y gmp-devel mpfr-devel"` (AppStream of manylinux_2_28). `[tool.cibuildwheel.macos]` takes `before-all = "brew install gmp mpfr"` and `environment = { CPATH = "$(brew --prefix)/include", LIBRARY_PATH = "$(brew --prefix)/lib", MACOSX_DEPLOYMENT_TARGET = "$(sw_vers -productVersion | cut -d. -f1).0" }`; auditwheel and delocate copy the libraries into the wheels.

- [ ] **Step 3: Say what a source build needs**

In `README.md` and `docs/getting-started.md`, the sentence on the sdist becomes: "elsewhere builds the package from the sdist, which needs GCC or Clang and the GMP and MPFR headers (`libgmp-dev libmpfr-dev` on Debian and Ubuntu, `gmp-devel mpfr-devel` on Fedora, `brew install gmp mpfr` on macOS)."

- [ ] **Step 4: Verify**

Run: `.venv/bin/python -c "import yaml, pathlib; [yaml.safe_load(p.read_text()) for p in pathlib.Path('.github/workflows').glob('*.yml')]" && .venv/bin/python -c "import tomllib; tomllib.load(open('pyproject.toml', 'rb'))" && .venv/bin/mkdocs build --strict -d $WS/site 2>&1 | tail -2 && uv build --sdist -o $WS/dist 2>&1 | tail -1 && tar tzf $WS/dist/*.tar.gz | grep -c "ratio.pxd"`
Expected: no error; the sdist builds and holds `ratio.pxd` once.

- [ ] **Step 5: Commit**

```bash
git add .github/workflows pyproject.toml README.md docs/getting-started.md
git commit -m "build: install GMP and MPFR in CI and bundle them in the wheels"
```

### Task 3: Timing and documentation

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, `docs/reference/changelog.md`, `docs/backends-and-accuracy.md`

- [ ] **Step 1: Time the plans that left the core**

With the throttled `P2` and no suite running, time warm plans interleaved, as `m7d3/timing/timing.py`: abel() on `Atomic(r0=0.01, h=10/n, n, t0=h/2)`, `lorentzian(2 * 8 / n)` on `Sinh(r0=1, h=8/n, n, t0=4/n)` and `running_integral()` on `U(h=1/64, n)` with `output_shift=0.7071`, order 6, at n = 2000 and 10^4. Record plan and execute times of both planners and the planner line of the core plan in `$WS/timing.txt`.
Expected: every core plan names "planner: core", and agrees with the Python plan to 1e-12 of the largest output.

- [ ] **Step 2: Changelog**

A new entry after the M7d3a entry: the symptom (these plans took the Python planner, and `summary()` named "a number past int64" or "a point off the lattice"), the timings of Step 1, "No action is needed", and that building from the sdist now needs the GMP and MPFR headers. The sentences of the earlier entries that say a plan "plans in Python once its ratios pass int64" or "names a number past int64" change to the present behavior. The Packaging section names GMP and MPFR beside Cython.

- [ ] **Step 3: Spec**

6.3 "Exact numbers": `q_t` with the arena, as the Architecture above. A new 8.17: what M7d3c moved, its rulings and its timings. Section 9: M7d3c done, with "every 'a number past int64' fallback" instead of the kernel pairs of mapped grids. `docs/backends-and-accuracy.md`: drop the fallbacks that no longer occur.

- [ ] **Step 4: Verify the docs**

Run: `.venv/bin/mkdocs build --strict -d $WS/site 2>&1 | tail -2 && grep -rn "past int64\|off the lattice" docs README.md src | grep -v superpowers`
Expected: no warning; the grep prints only the flag's code paths in `src` and the changelog's past behavior.

- [ ] **Step 5: Commit**

```bash
git add docs
git commit -m "docs: exact numbers past int64 in the core"
```
