# M7b4: Trims and the Timing Against openAbel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The fourth plan of M7b (design Sections 3, 8 and 9): the script that times openConv against openAbel lives in the repository, the measured costs of a core plan are trimmed without changing any exact part of a plan, and the specs record the ratios of goals 1 to 3 and whether M7b is done.

**Architecture:** `benchmarks/vs_openabel.py` runs every measurement in a fresh process and prints the ratios. The trims follow the profile of the warm plan at `8ff88a2` (py-spy, kernel 12, shift 1/2, n = 2000): the key writers are called across modules through pointers and format ratios with `snprintf` (about 21 % of the plan); `q_to_double` and `q_norm` take 128-bit loops where 64-bit operations give the same values; `keep()` writes the canon and the far factors where no reader needs them; the kernel loops cannot vectorize `sqrt` while it sets `errno`, and evaluate tiles that the support zeroes whole; the first plan resolves the shipped table through `importlib.resources`.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, openAbel 0.7.0 (the `crosscheck` group), setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design, approved 2026-11-01), Sections 2, 3, 5, 8 and 9; the core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 5.2 and 17. Line numbers below are those of `8ff88a2`.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on `8ff88a2`:
- Baseline (prototype of Task 1, 3 rounds, quiet machine; times in ms; ratios first / later / cold / execute):

  | kernel, shift | n | openAbel plan | openAbel execute | first | later | cold | execute | ratios |
  |---|---|---|---|---|---|---|---|---|
  | 12, 0 | 2000 | 2.84 | 0.06 | 23.53 | 18.18 | 22.98 | 0.13 | 8.29 / 6.40 / 8.09 / 2.36 |
  | 12, 0.5 | 2000 | 2.87 | 0.06 | 23.61 | 18.60 | 23.66 | 0.14 | 8.22 / 6.47 / 8.23 / 2.33 |
  | 13, 0.5 | 2000 | 2.86 | 0.06 | 20.79 | 15.95 | 20.74 | 0.14 | 7.27 / 5.57 / 7.25 / 2.33 |
  | 12, 0 | 10^4 | 17.11 | 0.30 | 96.92 | 79.33 | 97.09 | 0.55 | 5.67 / 4.64 / 5.67 / 1.82 |
  | 12, 0.5 | 10^4 | 17.23 | 0.30 | 99.16 | 80.55 | 99.07 | 0.55 | 5.76 / 4.68 / 5.75 / 1.82 |
  | 13, 0.5 | 10^4 | 17.06 | 0.31 | 87.34 | 68.20 | 87.66 | 0.55 | 5.12 / 4.00 / 5.14 / 1.79 |

- Warm laps, kernel 12, shift 1/2: at n = 2000, the C analysis 8.9 ms, `assemble` 1.5 ms, `rule()` 0.3 ms, `core.backend` 7.5 ms; at 10^4, 45.8, 8.6, 1.8 and 31.7 ms. Every weight is shipped (`weights: 67 shipped, 0 cached, 0 computed`), and the backend is `CoreFMM` at both sizes.
- Profile shares of the warm plan at n = 2000: `keep()` 31 %, `buf_ratio` 21 % (most of it `snprintf`), `write_far` 11 %, `term()` 13 %, `correct()` 13 %, the kernel 19 % (`multiply` at `kernel.pyx:94`, the `-0.5` power, 7 % alone), the FMM's admission 20 %, its near blocks 16 %, `q_to_double` 4 %, `__Pyx_ErrOccurredWithGIL` 2 % (after each `moved()`, which is `except *`), `q_gcd` with `__modti3` 2 %.
- The first plan in a fresh process costs 4 to 5 ms more than a later one at n = 2000: `stored.store()` takes 2 ms (1 ms of it `importlib.resources` in `stored.shipped()`), the C analysis 2 ms and T 1 ms (first use of memory and caches).
- Ratio text in keys: the user kernel `|r - y|^-0.001` gives ratios of 37 characters (`-1152921504606847/1152921504606846976`, a 19-digit denominator) in its canons, and the core plans its sites; points off the lattice raise `Fallback("a point off the lattice")`, so ratios past 2^53 come from exponents only.
- `keys.pyx` holds the writers (`grow` 15-29, `buf_ratio` 70-81); `sites.pyx` cimports them from `keys.pxd`, so each call goes through a pointer and none inlines. `setup.py:15` compiles every extension with `-O3 -ffp-contract=off`.

Tests and scripts run throttled and in a memory cap, because the machine is shared and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-02-m7b4-trims-and-timing
mkdir -p "$WS"
```

`P2` is for probes and single test files, `P6` for the default suite with `-n 4` (about 22 minutes). `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed; never run it while a background pytest runs. Timings run with no suite running (`timeout 900 uv run python -c "import openconv._core.sites"` first, so that no build falls inside a timing). Prefix runs with `PYTHONPATH=$PWD/src`.

**Terms.** Slice, core plan, Python plan, Fallback, agree, break: as in the M7b2 plan. A trim: a change that makes a core plan faster and leaves every exact part and every float of the plan as it is. A break step: a deliberate fault in the new code that a named test must catch, then undone.

## Global Constraints

- Design anti-goal 2: a core plan equals the Python plan in every exact part; keys stay byte-identical, since the shipped table and `solved.bin` are keyed by them.
- Every trim leaves the floats of a core plan bitwise as they are at `8ff88a2`, except where a spec change says otherwise (none in this plan).
- Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state.
- Floats: extensions keep `-ffp-contract=off`.
- No Python object per output, site, factor or problem in the core's loops (design anti-goal 1).
- No FFT anywhere; it is never a fast path.
- Upper limits (user rule 2026-09-30): every count and size keeps its `MAX_` constant and its error.
- Timings (design 8): interleaved, each measurement in a fresh process after its imports, best of 3 in 3 rounds, on a quiet machine, never while a suite or another timing runs.

## Review Focus

1. **Ratios of 19 digits in keys** (Task 2). A key holds ratios up to `±(2^63 - 1) / (2^63 - 1)`; the hand-written text must equal `str(Fraction)` for every one, negative numerators and 19-digit denominators too. `test_the_core_finds_the_sites_of_a_kernel_of_19_digit_ratios` covers 16- and 19-digit parts.
2. **A tile at the edge of the support** (Task 5). A tile of 256 columns where only its last column lies inside the support, or only its first, keeps every value; a tile with none is all zeros. `test_the_core_kernel_keeps_a_tile_at_the_edge_of_the_support` covers both edges.
3. **A rows group made after a store miss** (Task 4). Where the canon is written only for a new group, a new rows group must still carry its canon, and a weights site must still key its record by it. The canons of every group are compared in `test_the_core_finds_the_sites_of_the_python_planner`, and `test_a_store_miss_hands_the_plan_to_python_and_the_next_one_to_the_core` covers the miss.
4. **The cold and warm columns of the script** (Task 1). The cold process must read no file of the user's cache, and the warm first plan must be the first plan of its process, after a warm-up process that filled the cache. `test_the_timing_script_prints_the_ratios_of_goals_1_to_3` checks the columns and the planner; the script prints the cache folder of each column.
5. **A loaded machine** (Tasks 1 and 6). Timings on a busy machine look like a regression or a gain. The script prints the load average before and after, and Task 6 repeats a round where the load average passes 2.

## Spec changes for review

1. **The timing script** (Task 1, design 8): `benchmarks/vs_openabel.py`. openAbel's plan is the best of its later plans in the process, the stricter denominator; openConv's first plan is the first in a fresh process, with the user's cache after a warm-up process (goal 1), and its cold plan the first in a process with an empty cache folder (goal 3); `execute` is the best of 20 calls on one column (goal 2).
2. **`-fno-math-errno`** (Task 5): every extension compiles with it, so that `sqrt` vectorizes. The C library returns the same values; only `errno` is no longer set, and no code reads it.
3. **The shipped table's path** (Task 5): `stored.shipped()` returns the file next to `stored.py`, without `importlib.resources`. The package needs a file system for its extensions already.
4. **The record** (Task 6): the design gains Section 8.1 with the measured table and the verdict; where a ratio of goals 1 or 2 stays above 3, M7b stays open, and 8.1 names the next plan (M7b5) with the profile of the remaining costs. Core spec 5.2 and 17 and the changelog follow.

---

### Task 1: The timing script

**Files:**
- Create: `benchmarks/vs_openabel.py`
- Modify: `MANIFEST.in` (`recursive-include benchmarks *.py`)
- Test: `tests/test_openabel.py`

**Interfaces:**
- Produces: `python benchmarks/vs_openabel.py [--rounds R] [--sizes N ...] [--cases K:S ...] [--plans P] [--executes E]`, defaults 3, `2000 10000`, `12:0 12:0.5 13:0.5`, 3 and 20. It prints the load average, one table row per case, `goals 1 and 2: met` or `goals 1 and 2: missed, largest ratio <x> at <kernel> <shift> <n>`, and `goal 3: largest cold ratio <x>`. Each row reads `<kernel> <shift> <n> | <openAbel plan> <openAbel execute> | <first> <later> <cold> <execute> | <planner> | <ratio first> <ratio later> <ratio cold> <ratio execute>`, times in ms with 2 decimals, ratios with 2.
- `--child SIDE KERNEL SHIFT N` (SIDE `openabel` or `openconv`) prints one JSON line: `first`, `later` (best of `--plans` later plans), `execute` (best of `--executes`), `planner` (the summary's planner line without `planner: `, `openAbel` for openAbel).

**Decisions.** The protocol of design Section 3 and the prototype `vs.py` (session scratchpad): L = 3, h = L / (n - 1 + shift), the grid `Uniform(h=h, n=n, start=shift * h)`, data `exp(-r^2)`, `oc.Conv(kernel(), grid, order=6)` with `kernels.abel` for 12 and `kernels.abel_inverse_kernel` for 13, `openabel.Abel(n, mode, shift, h, method=3, order=6)` with mode -1 for 12 and 2 for 13. Imports happen before the clock starts. Before the rounds, one openconv child per case and size fills the user's cache. Per round, size and case: openabel, openconv, openconv with `OPENCONV_CACHE_DIR` set to a fresh `tempfile.mkdtemp()`, which the script removes afterwards. Each value is the least over the rounds. Ratios divide openConv's first, later and cold plans by openAbel's later plan, and openConv's execute by openAbel's.

- [ ] **Step 1: Write the failing test**

In `tests/test_openabel.py` (which skips without openabel), with `import os`, `import subprocess`, `import sys` and `from pathlib import Path`:

```python
SCRIPT = Path(__file__).parents[1] / "benchmarks" / "vs_openabel.py"


def test_the_timing_script_prints_the_ratios_of_goals_1_to_3():
    args = ["--rounds", "1", "--sizes", "300", "--cases", "12:0.5", "--plans", "1", "--executes", "1"]
    out = subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True, check=True, env=os.environ)
    rows = [line for line in out.stdout.splitlines() if line.split()[:3] == ["12", "0.5", "300"]]
    assert len(rows) == 1
    fields = rows[0].split("|")
    assert fields[3].strip() == "core"
    ratios = [float(x) for x in fields[4].split()]
    assert len(ratios) == 4
    assert all(r > 0 for r in ratios)
    assert any(line.startswith("goals 1 and 2: ") for line in out.stdout.splitlines())
```

- [ ] **Step 2: Run it to verify it fails**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_openabel.py -k timing_script -q -p no:randomly > $WS/t1_red.txt 2>&1; tail -5 $WS/t1_red.txt`
Expected: FAIL, the script does not exist (`CalledProcessError`, exit status 2).

- [ ] **Step 3: Write `benchmarks/vs_openabel.py`**

A module docstring naming the design section and the usage line; `argparse` for both modes; the child runs through `subprocess.run([sys.executable, __file__, "--child", ...], env=..., check=True)` and the parent reads the last line of its output as JSON.

- [ ] **Step 4: Run the test, then break it**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_openabel.py -q -p no:randomly > $WS/t1_green.txt 2>&1; tail -3 $WS/t1_green.txt`
Expected: all pass. Break: print openAbel's planner for the openconv child; the test fails on `fields[3]`. Restore. The cold path (Review Focus 4) has no assertion; the final review reads it.

- [ ] **Step 5: Measure the baseline with the script**

Run, with no suite running: `PYTHONPATH=$PWD/src timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31 .venv/bin/python benchmarks/vs_openabel.py > $WS/t1_baseline.txt 2>&1; cat $WS/t1_baseline.txt`
Expected: six rows within 10 % of the table under Paths, planner `core` in each, `goals 1 and 2: missed`. Ledger the table.

- [ ] **Step 6: Commit**

```bash
git add benchmarks/vs_openabel.py MANIFEST.in tests/test_openabel.py
git commit -m "test(bench): time core plans against openAbel in a script of the repository"
```

---

### Task 2: Key writers inline, ratio text without snprintf

**Files:**
- Modify: `src/openconv/_core/keys.pxd`, `src/openconv/_core/keys.pyx:1-87`
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: nothing from Task 1 except the script for the timing step.
- Produces: `keys.pxd` defines `buf_tuple`, `buf_str`, `buf_int`, `buf_bool`, `buf_ratio`, `buf_raw` and `buf_free` as `cdef inline` functions with the signatures they have now, and `cdef enum: KEY_LIMIT = 65536`; `keys.pyx` keeps `MAX_KEY = KEY_LIMIT`, `walk`, `encode` and `hash128`. `sites.pyx` cimports as before.

**Decisions.** `grow` splits into an inline check of `b.used + extra <= b.size` (and of `MAX_KEY`) and a slow path that reallocates, in the pxd as well. `buf_ratio` writes the digits of `|n|` from a `uint64_t` backwards into a `char[48]`, then `/` and the digits of `d` where `d != 1`, then the sign; the text and the errors stay those of today (`ValueError("a key holds ratios of int64 only")` at `d == 0`, the `MAX_KEY` error).

- [ ] **Step 1: Write the gate test**

In `tests/test_core.py`, a kernel `"small"` in `USER` (so that `test_the_core_kernel_agrees_with_numpy` takes it too), and a test after `USER` that runs the body of `test_the_core_finds_the_sites_of_the_python_planner` on it (move lines 122-130 into a helper `same_sites(sites)` that both tests call):

```python
    "small": lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.001, at=lambda y: y)), support="r > y"),


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_the_core_finds_the_sites_of_a_kernel_of_19_digit_ratios(theta):
    sites = Sites(USER["small"](), GRID, order=6, theta=theta)
    assert any(b"/1152921504606846976" in encode(g.problem.canon()) for g in sites.groups.values())
    same_sites(sites)
```

- [ ] **Step 2: Run it on the current code**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py -k "19_digit or finds_the_sites" -q -p no:randomly > $WS/t2_base.txt 2>&1; tail -3 $WS/t2_base.txt`
Expected: all pass. This is the gate of a trim: it holds before and after, and Step 5 proves that it catches a fault.

- [ ] **Step 3: Move the writers into `keys.pxd` as inline functions and write the ratio text by hand**

- [ ] **Step 4: Rebuild and run the gates**

Run: `timeout 900 uv run python -c "import openconv._core.keys, openconv._core.sites" && PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py tests/weights/test_stored.py tests/weights/test_shipped.py -q -p no:randomly -n 4 > $WS/t2_green.txt 2>&1; tail -3 $WS/t2_green.txt`
Expected: all pass.

- [ ] **Step 5: Break it twice**

Break: write the digits of `d` in the wrong order; `test_the_core_finds_the_sites_of_a_kernel_of_19_digit_ratios` fails on a canon. Break: drop the sign; `test_the_core_finds_the_sites_of_the_python_planner` fails on a canon. Restore, rebuild.

- [ ] **Step 6: Time it**

Run the script with `--sizes 2000 10000` (all cases), no suite running.
Expected: every first and later plan at least 10 % faster than Task 1's baseline. Ledger the table.

- [ ] **Step 7: Commit**

```bash
git add src/openconv/_core/keys.pxd src/openconv/_core/keys.pyx tests/test_core.py
git commit -m "perf(core): write the keys of the core inline and their ratios without snprintf"
```

---

### Task 3: Ratio arithmetic in 64 bits where it fits

**Files:**
- Modify: `src/openconv/_core/ratio.pxd:15-21` (`q_norm`), `52-79` (`q_to_double`); `src/openconv/_core/sites.pyx:885` (`moved`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `USER["small"]` and `same_sites` from Task 2.
- Produces: no new names; `q_norm`, `q_to_double` and `moved` keep their signatures, and `moved` becomes `noexcept nogil`.

**Decisions.**
- `q_to_double`: where `|n| <= 2^53` and `d <= 2^53`, return `(double)n / (double)d`. Both operands are exact doubles and IEEE division rounds the exact quotient once, to nearest with ties to even, as `float(Fraction)` does. Elsewhere the 128-bit path stays.
- `q_norm`: where `|n|` and `d` fit in `int64`, the gcd runs on `uint64_t` with hardware division; the 128-bit gcd stays for wider values.
- `moved`: `q_sub` cannot raise, so `moved` is `noexcept`, and Cython drops the GIL check after each call.

- [ ] **Step 1: Write the gate test**

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_the_core_plans_a_kernel_of_19_digit_ratios_as_the_python_planner(theta):
    python = Sites(USER["small"](), GRID, order=6, theta=theta).rule()
    agree(core.CoreSites(USER["small"](), GRID, order=6, theta=theta).rule(), python)
```

- [ ] **Step 2: Run it on the current code**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py -k "19_digit" -q -p no:randomly > $WS/t3_base.txt 2>&1; tail -3 $WS/t3_base.txt`
Expected: all pass (the first run solves the weights of the new exponent and stores them; ledger its time).

- [ ] **Step 3: Implement the fast paths and make `moved` noexcept**

- [ ] **Step 4: Rebuild and run the gates**

Run: `timeout 900 uv run python -c "import openconv._core.sites, openconv._core.assemble" && PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py tests/test_plan_digests.py -q -p no:randomly -n 4 > $WS/t3_green.txt 2>&1; tail -3 $WS/t3_green.txt`
Expected: all pass.

- [ ] **Step 5: Break it twice**

Break: divide by `(double)(d + 1)` on the fast path of `q_to_double`; `test_the_core_finds_the_sites_of_the_python_planner` fails on the shapes in the members. Break: return 1 from the 64-bit gcd; the same test fails on the canons. Restore, rebuild.

- [ ] **Step 6: Time it**

Run the script, no suite running.
Expected: no plan slower than after Task 2. Ledger the table.

- [ ] **Step 7: Commit**

```bash
git add src/openconv/_core/ratio.pxd src/openconv/_core/sites.pyx tests/test_core.py
git commit -m "perf(core): take 64-bit ratio arithmetic where the values fit"
```

---

### Task 4: `keep()` writes what its readers need

**Files:**
- Modify: `src/openconv/_core/sites.pyx:1257-1298` (`write_far`, `spacing`), `1309-1360` (`new_group`), `1363-1466` (`keep`), and the buffers of `plan_t` (`sites.pyx:151`) and `free_plan` (`1485`)
- Test: existing gates only

**Interfaces:**
- Consumes: Task 2's inline writers.
- Produces: `cdef int write_canon(plan_t *P, site_t *s) except -1 nogil`, `Problem.canon` of the site into `P.canon`, out of `keep()`; a buffer `P.far` with the far factors of the site as `write_far` writes them.

**Decisions.**
- `keep()` writes the far bytes once per site into `P.far` (where `nfar` and the gap reaches `C_FIRST_ROW_GAP`), and `spacing()` and the rows key copy them with `buf_raw`.
- `keep()` writes the canon before the key only for a weights site; for a rows site it writes it only where `table_get` misses, before `new_group`, which copies `P.canon` as today.

- [ ] **Step 1: Run the gates on the current code**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py -k "finds_the_sites or plans_agree or store_miss or 19_digit" -q -p no:randomly -n 4 > $WS/t4_base.txt 2>&1; tail -3 $WS/t4_base.txt`
Expected: all pass.

- [ ] **Step 2: Implement `write_canon`, `P.far` and the order of `keep()`**

- [ ] **Step 3: Rebuild and run the gates**

Run: `timeout 900 uv run python -c "import openconv._core.sites" && PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py tests/test_plan_digests.py tests/test_openabel.py -q -p no:randomly -n 4 > $WS/t4_green.txt 2>&1; tail -3 $WS/t4_green.txt`
Expected: all pass.

- [ ] **Step 4: Break it twice**

Break: skip `write_canon` on a miss of a rows site; `test_the_core_finds_the_sites_of_the_python_planner` fails on the canon of a rows group. Break: write `P.far` without the scale by the shape; the rows keys miss the store and the FAST plans fail or fall back. Restore, rebuild.

- [ ] **Step 5: Time it**

Run the script, no suite running.
Expected: every first and later plan faster than after Task 3. Ledger the table.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/sites.pyx
git commit -m "perf(core): write the canon and the far factors of a site once, where a reader needs them"
```

---

### Task 5: The kernel's loops and the first plan

**Files:**
- Modify: `setup.py:15`, `src/openconv/_core/kernel.pyx:112-155` (`kern_outer`), `src/openconv/weights/stored.py:21-23` (`shipped`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: no new names.

**Decisions.**
- `setup.py`: `extra_compile_args=["-O3", "-ffp-contract=off", "-fno-math-errno"]` (spec change 2).
- `kern_outer`: for a support `ABOVE` (`BELOW`), a tile whose columns all fail `tr[j] > si` (`tr[j] < si`) is set to 0.0 and skips the coefficient, the factors and the check. The test of a tile is the same comparison as the mask, so NaN columns count as outside, as today.
- `stored.shipped()`: `Path(__file__).with_name(SOLVED)`; `from importlib import resources` goes (spec change 3).

- [ ] **Step 1: Write the test**

```python
EDGES = {
    "12": (K.abel, -1e-9, 2.0),
    "user": (USER["user"], -1e-9, 2.0),
    "below": (lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y)), support="r < y"), 1e-9, -1.0),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", EDGES)
def test_the_core_kernel_keeps_a_tile_at_the_edge_of_the_support(name):
    kernel, step, outside = EDGES[name]
    sites = Sites(kernel(), GRID, order=6)
    t = np.tile(np.linspace(0.0, 1.0, 512), (3, 1))
    s = np.array([[t[0, 255] + step], [t[0, 256] + step], [outside]])
    got = describe(sites).outer(s, t)
    with np.errstate(all="ignore"):
        want = sites.kernel_in_t(s[:, :, None], t[:, None, :])
    np.testing.assert_array_equal(got == 0, want == 0)
    ok = np.isfinite(want) & (want != 0)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-12, atol=0)
```

Above the support (`r > y`), row 0 keeps columns 255 onward (only the last column of the first tile), row 1 columns 256 onward (the first tile none); below it (`r < y`), row 0 keeps columns up to 255 (the second tile none), row 1 up to 256 (only the first column of the second tile); row 2 keeps none.

- [ ] **Step 2: Run it on the current code**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py -k "kernel" -q -p no:randomly > $WS/t5_base.txt 2>&1; tail -3 $WS/t5_base.txt`
Expected: all pass.

- [ ] **Step 3: Implement the flag, the tile test and `shipped()`**

- [ ] **Step 4: Rebuild every extension and run the gates**

Run: `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.fmm, openconv._core.dense, openconv._core.sites, openconv._core.assemble, openconv._core.keys, openconv._core.store" && PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py tests/test_fmm.py tests/test_plan_digests.py tests/test_openabel.py -q -p no:randomly -n 4 > $WS/t5_green.txt 2>&1; tail -3 $WS/t5_green.txt`
Expected: all pass; the plan digests hold bitwise where they did.

- [ ] **Step 5: Break it**

Break: skip a tile when its first column is outside the support; case "12" fails at row 0. Break: skip a tile when its last column is outside; case "below" fails at row 1. Restore, rebuild.

- [ ] **Step 6: Time it**

Run the script, no suite running.
Expected: T laps faster than after Task 4; the first plans gain up to 1 ms more than the later ones. Ledger the table.

- [ ] **Step 7: Commit**

```bash
git add setup.py src/openconv/_core/kernel.pyx src/openconv/weights/stored.py tests/test_core.py
git commit -m "perf(core): vectorize the kernel's square roots, skip tiles outside the support, find the shipped table directly"
```

---

### Task 6: The measurement and the record

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (new Section 8.1), `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 5.2 and 17), `docs/reference/changelog.md`
- Test: the default suite

**Interfaces:**
- Consumes: the script of Task 1 and the trims of Tasks 2 to 5.

- [ ] **Step 1: Measure**

Run the script with its defaults (3 rounds) on a quiet machine, no suite running; repeat any round whose load average passes 2.
Expected: six rows, planner `core` in each. Ledger the table.

- [ ] **Step 2: Profile the remaining costs where goals 1 or 2 are missed**

Run: `PYTHONPATH=$PWD/src timeout 600 uvx --from py-spy py-spy record --native -r 1000 -f raw -o $WS/k12_2000.raw -- .venv/bin/python $WS/loop.py 12 0.5 2000 200` (`loop.py KERNEL SHIFT N COUNT` plans `oc.Conv` COUNT times on the grid of Task 1), and the same at 10^4 with 40 plans; aggregate self and inclusive time by function.
Expected: the five largest costs with their shares, ledgered.

- [ ] **Step 3: Write the record**

- Design 8.1, "Measured at M7b4 (2026-11-02)": the table of Step 1 next to the baseline, the verdict ("M7b is done" where every ratio of goals 1 and 2 is at most 3, else "M7b stays open"), and, where open, M7b5 with the costs of Step 2.
- Core spec 5.2: Step 1's table next to M7b3's times. Core spec 17: "M7b4 is done (2026-11-02), with spec changes 1 to 4 of its plan", and the verdict.
- Changelog, under the Unreleased "Plans and backends": "Core plans plan faster: the Abel transform at n = 2000 plans in <first> ms in a fresh process and <later> ms after, instead of 24 and 18 ms. No action is needed."

- [ ] **Step 4: Run the default suite**

Run: `PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -n 4 -q -p no:randomly > $WS/t6_suite.txt 2>&1; tail -3 $WS/t6_suite.txt`
Expected: all pass (2796 passed on master, plus this plan's tests).

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/specs/2026-11-01-compiled-core-design.md docs/superpowers/specs/2026-09-28-openconv-core-design.md docs/reference/changelog.md
git commit -m "docs(core): record the times of core plans against openAbel"
```
