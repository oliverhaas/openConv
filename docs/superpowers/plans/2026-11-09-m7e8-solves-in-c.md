# M7e8: The Solves in C Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The linear systems of `weights.solve` (plain weights and mixed weights) are built, factored and solved in C, with mpmath kept as the reference.

**Architecture:** `moments.system` computes the entries $x^m$ times a factor's value with the `Sum` machinery of `node_sums`, then runs mpmath's LU with partial pivoting in FLINT's arf numbers rounded to nearest. It returns a `System` that solves for each set of moments. `solve.solve` and `solve.solver` route to it unless `routes.COMPILED` is off.

**Tech Stack:** Python 3.14, Cython 3, FLINT 3.0 (arf, Arb), mpmath, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 8.32; spec 9.4 of `2026-09-28-openconv-core-design.md` for the singular test. Behavior reference: `src/openconv/weights/solve.py` (`solve`, `scaled_rows`, `determinant`, `solver`, `Solver`, `mixed`) and mpmath's `LU_decomp`, `L_solve`, `U_solve`, `lu_solve`, `mnorm`, `fsum`, `fdot` (`.venv/lib/python3.14/site-packages/mpmath/matrices/linalg.py`).

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e8-solves-in-c` is a worktree at `$SP/wt-m7e8` with its own `.venv`. Facts probed on `0259255`, 2026-11-09:
- `mpf.man_exp` returns the unsigned mantissa: read `z._mpf_` (sign, man, exp, bc); a special value has man 0 and exp not 0.
- `mpmath.libmp.from_man_exp(man, exp)` with no precision is exact, for a signed mantissa.
- mpmath rounds to nearest with ties to even, as `ARF_RND_NEAR`; `ctx.eps` is $2^{1 - \text{prec}}$.
- `LU_decomp` checks the last pivot only where `p` is not empty ($n \ge 2$); a 1 by 1 system with a 0 fails later in `U_solve`.
- `lu_solve` returns its values at `prec + 10` bits, unrounded; `solve()` passes them on; `earlier_weights` rounds mixed ones with `+d`.
- FLINT's arf.h has `arf_sum` (exact, rounded once), `arf_fmpz_div_fmpz`, `arf_ui_div`, `arf_set_d`, `arf_swap`, `arf_neg`, `_arf_vec_init` and `_arf_vec_clear`.

Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports. Rebuild `openconv._core.moments` after each `.pyx` change (`timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.moments"`) and never during a pytest run. Run tests with `OPENCONV_TEST_CACHE=$SP/m7e8/cache PYTHONPATH=$PWD/src`.

## Global Constraints

- Accuracy: weights within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$ (worst relative difference, as `test_routes.worst`).
- `MAX_SYSTEM` = 2048 rows or nodes; `ValueError` past every limit.
- The shipped archive stays mpmath's: `routes.reference()` turns the C solves off.
- The singular test of square mixed systems keeps `CHECK` = 133 bits and `MOVED` = 1e-3 from `solve.py`, passed as arguments.

## Review Focus

1. **Two rows tie for the pivot** (`test_mixed` case at 1, $k = 2$, nodes $-1..2$): exact sums may break the tie the other way; the determinant test must still call it regular. Test: `test_system_tells_singular_systems_from_regular_ones` and the `test_mixed` case on both paths.
2. **A family with a positive exponent on a node**: its entries there are exact zeros, not a failure. Test: row `positive exponent on a node` of `MIXED`.
3. **A moment that is not finite** on the C path: `ArithmeticError`, not a silent zero from `man_exp`. Test: `test_compiled_solve_rejects_a_moment_that_is_not_finite`.
4. **A cached C system under `routes.reference()`**: the reference must not reuse it. Test: `test_reference_takes_the_mpmath_systems`.
5. **Weights of a square system keep `prec + 10` bits** and those of Gram systems `prec` bits, converted exactly. Test: `test_compiled_systems_meet_mpmath` at the accuracy rule; the stored-table tests in the suite run.

---

### Task 1: `moments.system` in C

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (externs; `MAX_SYSTEM`; `lu`, `forward`, `backward`, `determinant`, `gram`, `entries`; `cdef class System`; `def system`)
- Modify: `src/openconv/_core/moments.pyi`
- Test: `tests/weights/test_solve.py`

**Interfaces:**
- Produces: `moments.system(rows, nodes, prec, check, moved) -> System | None`, rows a sequence of `(part | None, m)` with part `(at, alpha, logs, unit, lift, odd)`, nodes a sequence of Fractions; `System.solve(z: Sequence[tuple[int, int]]) -> list[tuple[int, int]]`; `System.scales -> list[tuple[int, int]]`; `MAX_SYSTEM = 2048`.

- [ ] **Step 1: Write the failing tests**

In `tests/weights/test_solve.py` (imports: `moments` from `openconv._core`, `routes`, `rows`, `solver`, `CHECK`, `MOVED`, `Factor`):

```python
PREC, MIXED_PREC = 136, 269
PLAIN = {  # stencil, theta, k
    "square": (range(-2, 4), THIRD, 6),
    "minimum norm": (range(-4, 4), THIRD, 4),
    "one-sided": (range(1, 13), Fraction(0), 12),
}
MIXED = {  # family, k, stencil, theta, extra
    "square family": (Factor(HALF), 4, range(10), HALF, 2),
    "logs and units": (Factor(-HALF, at=THIRD, logs=1, unit=2), 3, range(-6, 6), Fraction(0), 0),
    "odd": (Factor(HALF, at=Fraction(1, 4), odd=True), 4, range(-6, 6), Fraction(0), 0),
    "lifted": (Factor(-HALF, at=1, lift=HALF), 4, range(-6, 6), Fraction(0), 0),
    "positive exponent on a node": (Factor(Fraction(3, 2), at=2), 4, range(8), Fraction(0), 0),
}
```

Helpers: `part(f)` gives the tuple, `parts(conditions)` maps rows, `pairs(z)` reads `_mpf_`, `numbers(found)` gives exact mpf through `from_man_exp`, `right_side(n)` gives `(-1)^i / (i + 2)` as mpf.

- `test_compiled_systems_meet_mpmath[name]` over `PLAIN` and `MIXED`: `got` from `moments.system(...).solve(pairs(z))` at the row's precision (check 0 for `PLAIN`, `CHECK` for `MIXED`); `want` and `exact` from the mpmath path under `routes.reference()` at the precision and at 64 bits more (`solve(z, stencil, theta, k)` for `PLAIN`, `solver(conditions, nodes, prec)(z)` for `MIXED`); `assert worst(got, exact) <= max(4 * worst(want, exact), 2 ** (10 - prec))`.
- `test_system_tells_singular_systems_from_regular_ones[case]` over the three cases of `test_mixed.py`: `(moments.system(parts(rows([Factor(HALF, at=at)], k, nodes, extra)), nodes, MIXED_PREC, CHECK, MOVED) is None) is expected`.
- `test_system_rejects_a_node_on_a_singular_point`: rows `((part(Factor(-HALF, at=1)), 0),)` on nodes 0 and 1: `ValueError` matching "weight is infinite".
- `test_system_of_a_zero_row_is_none`: rows `((None, 1),)` on the node 0 with `CHECK`: None.
- `test_system_rejects[args-message]`: prec 1 and `MAX_PREC + 1` ("precision"), two rows on one node ("rows"), `MAX_SYSTEM + 1` nodes ("nodes"), m = -1 and m = `MAX_SYSTEM` ("power"); `System.solve` with one pair too many ("pairs").
- `test_systems_give_the_same_bits_from_threads`: four threads each build the `square family` system and solve it 20 times; every result equals the first.

- [ ] **Step 2: Run them to verify they fail**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_solve.py`
Expected: FAIL with `AttributeError: module 'openconv._core.moments' has no attribute 'system'` (collection may fail on `MAX_SYSTEM`).

- [ ] **Step 3: Implement `moments.system` and `System`**

In `moments.pyx`, all arithmetic in arf at `ARF_RND_NEAR`:
- `lu(arf_ptr a, slong n, slong *piv, slong p) -> bint`, nogil: mpmath's `LU_decomp` in place. Tolerance: the largest column sum of $|a|$ (`arf_sum`, rounded at p) times $2^{1-p}$. For each column j: each row k from j gets $s$, the sum of $|a_{kl}|$ for $l \ge j$; $s \le$ tol fails; current $= (1/s) |a_{kj}|$, each rounded; strict `>` picks the first largest. Swap the whole rows; $|a_{jj}| \le$ tol fails; $a_{ij} /= a_{jj}$, $a_{ik} -= a_{ij} a_{jk}$ (a product rounded, then a difference rounded). Last: $|a_{n-1,n-1}| \le$ tol fails, for every n.
- `forward` and `backward`: `L_solve` (swaps by `piv`, then $b_i -= L_{ij} b_j$) and `U_solve` ($x_i -= U_{ij} x_j$, then $x_i /= U_{ii}$).
- `determinant(arf_t out, arf_ptr lu, slong n, slong p)`: the absolute product of the diagonal, rounded at each step.
- `gram(arf_ptr g, arf_ptr a, slong r, slong c, slong p)`: $A A^T$ with exact products and `arf_sum` rounded once.
- `entries(...)`: per distinct part, one `Sum` of one factor (`open_rest`, `fill_rest` at `bits + GUARD`); per node the gap from integers as in `node_sums`, `gap_weight`, times $x^m$ (`fmpz_pow_ui` of numerator and denominator); rows of None by `arf_fmpz_div_fmpz`. Each entry is rounded once to `bits`. With `check`, each row is divided by its largest absolute entry; a row of zeros makes `system` return None. A singular node raises the `ValueError` of `node_sums` after the nogil loop.
- `system(rows, nodes, prec, check, moved)`: checks, entries at `prec`. Square: LU at `prec + 10`, kept. With `check` it also takes an LU at `prec` (coarse) and the entries and LU at `prec + check` (fine). It returns None where either fails or |coarse - fine| > moved · fine (at `prec`, `moved` by `arf_set_d`). Otherwise: `gram` at `prec`, LU at `prec + 10`. Any failed LU returns None.
- `System.solve(z)`: $b_i = -z_i / s_i$ at `prec + 10` (`arf_neg` without `check`), `forward`, `backward`; square: y as pairs; else $A^T y$ (exact products, `arf_sum` at `prec`). `System.scales` as pairs.

Add `MAX_SYSTEM`, `System` and `system` to `moments.pyi`.

- [ ] **Step 4: Rebuild and run the tests**

Run: rebuild, then `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_solve.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/moments.pyx src/openconv/_core/moments.pyi tests/weights/test_solve.py
git commit -m "feat: build, factor and solve the weights' linear systems in C"
```

### Task 2: Route the solves to C

**Files:**
- Modify: `src/openconv/weights/solve.py`
- Test: `tests/weights/test_solve.py`, `tests/weights/test_mixed.py`

**Interfaces:**
- Consumes: `moments.system`, `System.solve`, `System.scales`, `MAX_SYSTEM` (Task 1).
- Produces: `solve.Compiled` (frozen dataclass: `system`, `scales: tuple[Mp, ...]`, `__call__(z) -> list[Mp]`), `solve.compiled(conditions, nodes, prec, check) -> Compiled | None` (lru, `MAX_SOLVERS`), `solve.factored(conditions, nodes, prec) -> Solver | None` (the mpmath body of `solver`, lru), `solve.solver` dispatching between them, `solve.fits(rows: int, nodes: int, prec: int) -> bool`.

- [ ] **Step 1: Write the failing tests**

- `test_mixed.py`: parametrize `test_singular_tells_singular_systems_from_regular_ones` over `path` in ("compiled", "reference"), the reference under `routes.reference()`.
- `test_solve.py`:
  - `test_a_zero_row_is_singular_on_both_paths[path]`: `solver(((None, 1),), (Fraction(0),), PREC) is None`.
  - `test_compiled_solve_rejects_a_moment_that_is_not_finite`: `solve([CTX.inf, *z[1:6]], range(-2, 4), THIRD)` raises `ArithmeticError`.
  - `test_reference_takes_the_mpmath_systems`: after `solver(...)` of `square family` on the C path, `solver(...)` under `routes.reference()` returns a `Solver`, and outside it a `Compiled`.
  - `test_compiled_systems_are_faster`: `compiled.__wrapped__` against `factored.__wrapped__` on `square family` at `MIXED_PREC`, then a solve with each, the best of 3 runs: mpmath at least 10 times slower.

- [ ] **Step 2: Run them to verify they fail**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_solve.py tests/weights/test_mixed.py -k "singular or zero_row or not_finite or reference or faster"`
Expected: FAIL: the zero row raises `ZeroDivisionError`; `compiled` and `factored` do not exist.

- [ ] **Step 3: Implement the routing**

- `fits`: `routes.COMPILED and prec <= MAX_PREC and rows <= nodes <= MAX_SYSTEM`.
- `compiled`: `system(...)` with each `Factor` row as its part tuple, `Compiled(found, scales)` with exact numbers, or None.
- `Compiled.__call__`: pairs from `_mpf_`, `ArithmeticError("a moment of the solve is not finite")` for a special value, results exact through `from_man_exp`.
- `solver`: `compiled(conditions, nodes, prec, CHECK)` where `fits`, else `factored(conditions, nodes, prec)`. In `factored`, `scaled_rows` moves inside the `try`, so a row of zeros gives None.
- `solve`: where `fits(k, len(stencil), CTX.prec)`, `compiled(tuple((None, m) for m in range(k)), nodes, CTX.prec, 0)`; None raises `ZeroDivisionError("matrix is numerically singular")`, as mpmath's LU. Else the mpmath code.

- [ ] **Step 4: Run the tests**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/weights/test_solve.py tests/weights/test_mixed.py tests/weights/test_stored_tables.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/weights/solve.py tests/weights/test_solve.py tests/weights/test_mixed.py
git commit -m "perf: take the plain and mixed weights from the systems in C"
```

### Task 3: Timings, docs and the suite

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 8.32: the timing table)
- Modify: `docs/reference/changelog.md`

- [ ] **Step 1: Time cold plans**

Run `$SP/m7e8/time.sh` (`$SP/m7e7/time.sh` with its branch paths on `wt-m7e8`) on a quiet machine: riesz, log, exp-data, abel-family, log-data, exp-q, main against branch, interleaved.
Expected: abel-family and log-data faster on the branch; no plan slower beyond noise.

- [ ] **Step 2: Write the timing table into Section 8.32 and the changelog entry**

The table as in Section 8.31, with the solves' wall time of abel-family from `$SP/m7e7/probe/walls2.py` on the branch. Changelog: one entry after the M7e7 entry at the end of "### Plans and backends": the symptom (first plans with extra families of the data spent seconds in the solves of their weights), the times, "No action is needed.". Check with `grep -n '^## ' docs/reference/changelog.md`.

- [ ] **Step 3: Run the checks and the suite**

Run: `uv run --no-sync ruff check . && uv run --no-sync ruff format --check .`, `.venv/bin/ty check --python .venv src tests`, `uv run --no-sync mkdocs build --strict -d $SP/m7e8/site`, then `$P6 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 -rf > $SP/m7e8/suite.log 2>&1`
Expected: all clean; the suite passes.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/specs/2026-11-01-compiled-core-design.md docs/reference/changelog.md
git commit -m "docs: record the solves in C"
```
