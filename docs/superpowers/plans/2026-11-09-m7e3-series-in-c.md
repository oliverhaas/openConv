# M7e3: The Series in C Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The large-gap series of `routes.series` (up to 92 % of a cold plan of data with a power at 0) comes from C on Arb, within 4 times mpmath's error and with None in the same places, while the shipped archive stays mpmath's.

**Architecture:** `openconv._core.moments` gains `hurwitz(alpha, a, logs, prec)`, the 219 zeta values of a series from a cached set built with Arb's Hurwitz zeta at small $s$ and Hurwitz's formula past it, and `series(parts, a, alpha, logs, sgn, prec)`, the Taylor coefficients of the far factors and the 20 cut sums. `routes.series` calls it unless `COMPILED` is off or a limit is passed, and takes mpmath's path on `ArithmeticError`.

**Tech Stack:** Python 3.14, Cython 3, FLINT 3.0 (Arb), mpmath, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 8.27 (and 8.25 for the conventions of `moments`). Behavior reference: `src/openconv/weights/routes.py` (`hurwitz`, `cut_sum`, `product`, `size`, `expansion`, `series`, `side`) and `src/openconv/_core/moments.pyx` (`nearest`, `exact`, `pair`, `node_set`, `checked`).

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e3-series-in-c` is a worktree at `$SP/wt-m7e3` with its own `.venv`. Facts probed on `3269112`, 2026-11-09:
- `side` calls `series` only with far factors on the axis (no lift) at $d \ge 30$, and $a$ from `first_node`, in $(0, 1]$.
- `mpf.man_exp` drops the sign: `CTX.mpf(-0.75).man_exp == (3, -2)`; `routes.fraction` has one caller, `head`, whose points are $\ge 0$.
- Factor logs stop at `problem.MAX_LOGS = 10`; `check_convergent` keeps the own exponent at $-1$ or above.
- The series finds no sum at about 300 bits for $d \approx 30$: the recorded call `own = Factor(1)`, far `[(61/2, Factor(1/2))]`, $a = 1/2$ at 299 bits gives 20 None; `own = Factor(0)`, far `[(93/2, Factor(-1/2))]`, $a = 1$ at 312 bits gives None at $l = 18, 19$.
- FLINT 3.0.1 declares `arb_hurwitz_zeta`, `_arb_poly_zeta_series`, `_arb_poly_gamma_series`, `acb_dirichlet_stieltjes`, `arb_dot`, `arb_sin_cos_pi`, `arb_add_error_2exp_si`, `arf_cmpabs`, `arf_mul_2exp_si`.

Define in each shell (`P2` for probes and single test files, `P4` for files with `-n 4`, `P6` for the default suite):

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports. Rebuild with `timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble, openconv._core.lattice, openconv._core.moments, openconv.weights._problem"`, never while a pytest runs in the tree; run tests with `OPENCONV_TEST_CACHE=$SP/m7e3/cache PYTHONPATH=$PWD/src`.

## Global Constraints

- Accuracy: each row within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$; the zeta values within $2^{10 - \text{prec}}$ times the larger of the value and $2 \Gamma(s) (2 \pi)^{-s}$ (1 for $s \le 1$).
- None in the same places as mpmath's `routes.series`.
- The shipped archive stays mpmath's: `routes.reference()` turns the C path of `series` off too.
- Limits (sane upper limits): M7e1's `MAX_PREC`, `MAX_PARTS`, `MAX_LOGS`; new `MAX_ZETA_SETS = 64`. Past them `moments` raises `ValueError` and `routes.series` takes mpmath's path.
- Threads: the GIL released around the zeta values and the sums; the zeta sets built outside `_LOCK` and never changed after they are stored.
- No FFT anywhere.

## Review Focus

1. **Exact zeros of the zeta values** (integer $\alpha$ with $a \in \{1/2, 1\}$: $\zeta(-2k, 1) = 0$): mpmath gives 0, C a tiny midpoint. Expected: the same cut and the same values, as `cut_sum` decides on the larger of two neighbors. Test: the SERIES row "own power at a half".
2. **Precisions where the asymptotic series cannot reach** $2^{1 - \text{prec}}$: None where mpmath has None, all 20 or the last few. Test: `test_the_compiled_series_finds_no_sum_where_mpmath_finds_none`.
3. **One set serving several precisions**: 136 and 170 bits share $P = 192$, 203 and 236 share 256; the bits must not depend on which call built the set or on threads. Test: `test_the_compiled_series_gives_the_same_bits_from_threads`.
4. **Far logs whose unit is their gap** (the lead $> 0$), and own logs with $\alpha = -1$ (the Stieltjes constants). Test: the SERIES rows "far log at its unit" and "alpha -1 with a log".
5. **Fallbacks**: more far factors than `MAX_PARTS`, $a > 1$, an `ArithmeticError` from C. Expected: mpmath's bits exactly. Test: `test_series_takes_mpmath_past_the_limits`.

---

### Task 1: The zeta values in C

**Files:**
- Modify: `src/openconv/_core/moments.pyx`, `src/openconv/_core/moments.pyi`
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: M7e1's `nearest`, `exact`, `pair`, `_LOCK`.
- Produces: `moments.hurwitz(alpha: Fraction, a: Fraction, logs: int, prec: int) -> list[tuple[int, int]]`, the `ZETAS = 219` values $\text{hurwitz}(-\alpha - m, a, \text{logs})$, $m < 219$; `moments.MAX_ZETA_SETS = 64`; in the module, `cdef ZetaSet zeta_set(alpha, a, logs, slong P)` with `ZetaSet.v`, an `arb_ptr` of 219 midpoints rounded to $P$ bits.

- [ ] **Step 1: Write the failing tests**

In `tests/weights/test_routes.py`, `HURWITZ`, rows `(alpha, a, logs)`: "riesz own" `(F(0), F(1), 0)`; "data power at a half" `(F(1), HALF, 0)`; "float exponent" `(F(-0.3), F(3, 4), 0)`; "own log" `(F(0), F(3, 4), 1)`; "alpha -1 with a log" `(F(-1), F(1), 1)`; "two logs, small a" `(THIRD, F(1, 10), 2)`.

`test_the_compiled_hurwitz_values_hold_their_bits`, parametrized over `HURWITZ` and `prec` in `[136, 299]`: `got = moments.hurwitz(alpha, a, logs, prec)`; for `m in range(0, 219, 9)`, inside `CTX.workprec(prec + 64)`, `want = hurwitz(-num(alpha) - m, num(a), logs)` and `size` = $2 \Gamma(s) (2 \pi)^{-s}$ at $s = 1 + \alpha + m$, 1 for $s \le 1$; assert `abs(CTX.mpf(got[m]) - want) <= 2.0 ** (10 - prec) * max(abs(want), size)`.

`test_the_compiled_hurwitz_values_reject_inputs_outside_their_rule`, each `pytest.raises(ValueError)` on `moments.hurwitz(F(0), F(1), 0, 136)` with one change: alpha -3/2; a 0; a 3/2; logs -1; logs `MAX_LOGS + 1`; prec 1; prec `MAX_PREC + 1`.

- [ ] **Step 2: Run them to see them fail**

Run: `OPENCONV_TEST_CACHE=$SP/m7e3/cache PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k "hurwitz_values"`
Expected: FAIL: `moments` has no `hurwitz`.

- [ ] **Step 3: Write `zeta_set` and `moments.hurwitz`**

$P$ = `prec + 20` rounded up to a multiple of 64, $W = P + 32$, $s_m = 1 + \alpha + m$, $\sigma_m = s_m - 1$, size as in Step 1. $\alpha$, $a$, $s_m$ and $s'_m = -\alpha - m$ enter Arb through `fmpz` numerators and denominators by `arb_fmpz_div_fmpz` at the precision in use, so the GIL stays released. Each value passes when its radius is at most $2^{10 - P}$ times the larger of its midpoint's magnitude and size; it is stored as its midpoint rounded to $P$ bits by `nearest`.

- **Stieltjes** ($s_m = 0$): `acb_dirichlet_stieltjes(logs, a)`, real part.
- **Direct** while $\sigma_m < \max(P / 8, \text{logs})$ or $N(\sigma_m) > 4096$: at $P + $ extra bits, `arb_hurwitz_zeta(s', a)` for logs 0, else $(-1)^\text{logs} \text{logs}! \cdot$ coefficient `logs` of `_arb_poly_zeta_series([s', 1], a, deflate 0, logs + 1)`. Extra bits start at 32, or at those that passed for $m - 1$, and double up to 4096; past it, `ArithmeticError(f"the zeta value at {s'} has no digits at 4096 extra bits")`.
- **Hurwitz's formula** from the first $m$ past that, at $W$ bits. $N(\sigma)$ is the least $N \ge 2$ with $1 - \sigma \log_2 N + \text{logs} \log_2(\ln N + 2) - \log_2 \sigma \le -W$ (doubles). At the first such $m$: $u_n = e^{i \pi s / 2} (e^{-2 \pi i a})^n n^{-s}$ for $n \le N$, the phase $s / 2$ reduced mod 2 exactly before it enters Arb, $(e^{-2 \pi i a})^n$ by repeated products, $n^{-s} = \exp(-s \ln n)$, $\ln n$ kept; $G_j$, $j \le \text{logs}$, the coefficients of $2 \Gamma(s + x) (2 \pi)^{-s - x}$ from `_arb_poly_gamma_series([s, 1])` times $(2 \pi)^{-s} (-\ln 2 \pi)^k / k!$. For each $m$: $S_j = \sum_{n \le N} \text{Re}[u_n w_n^j] / j!$, $w_n = -\ln n + i \pi / 2$ (one product per $j$, no table), plus `arb_add_error` of $2 N^{-\sigma} (\ln N + 2)^j / (j! \, \sigma)$; the value $\text{logs}! \sum_j G_{\text{logs} - j} S_j$; a miss raises `ArithmeticError`. Then $N \leftarrow N(\sigma_{m + 1})$, $u_n \leftarrow u_n i / n$ for $n \le N$, $G_j \leftarrow (G_j s + G_{j - 1}) / 2 \pi$ from $j = \text{logs}$ down, $s \leftarrow s_{m + 1}$.

`zeta_set` looks the key `(alpha, a, logs, P)` up under `_LOCK`; on a miss it builds the set with the GIL released and outside the lock, then stores it unless another thread stored one first, dropping the oldest past `MAX_ZETA_SETS`. `ZetaSet.__dealloc__` clears `v`. `hurwitz` checks as Step 1 lists (alpha $\ge -1$, $0 < a \le 1$, logs in 0 to `MAX_LOGS`, prec in 2 to `MAX_PREC`) and returns `pair` of each value rounded to `prec` by `nearest`. `moments.pyi` declares `ZETAS`, `MAX_ZETA_SETS` and `hurwitz`.

- [ ] **Step 4: Build and run the tests**

Run the rebuild, then the command of Step 2.
Expected: PASS.

- [ ] **Step 5: Revert check**

Drop the term $G_{j - 1}$ in the update of $G$ for one run: the rows with logs fail past the first value of the formula. Accept every direct value at 32 extra bits without its radius test: the rows at 299 bits fail at their assert. Restore and rebuild.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/moments.pyx src/openconv/_core/moments.pyi tests/weights/test_routes.py
git commit -m "perf: compute the zeta values of the large-gap series in C on Arb"
```

### Task 2: The series in C

**Files:**
- Modify: `src/openconv/_core/moments.pyx`, `src/openconv/_core/moments.pyi`, `src/openconv/weights/routes.py` (`series`, `fraction`)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: Task 1's `zeta_set`, `ZetaSet.v`, `ZETAS`; M7e1's `checked` limits.
- Produces: `moments.series(parts: Sequence[tuple[Fraction, Fraction, int, Fraction]], a: Fraction, alpha: Fraction, logs: int, sgn: int, prec: int) -> list[tuple[int, int] | None]`, 20 entries; `routes.series` unchanged in signature.

- [ ] **Step 1: Write the failing tests**

`SERIES`, rows `(own, far, a, sgn)` for `routes.series`, run with `both(..., default=4)`:

| id | own | far | a | sgn |
|---|---|---|---|---|
| one far power | `Factor(0)` | `[(F(61, 2), Factor(HALF))]` | 1/2 | 1 |
| own power at a half | `Factor(1)` | `[(F(63, 2), Factor(HALF))]` | 1/2 | 1 |
| far log at its unit | `Factor(HALF)` | `[(F(31), Factor(0, logs=1, unit=31))]` | 3/4 | 1 |
| alpha -1 with a log | `Factor(-1, logs=1)` | `[(F(35), Factor(F(-3, 10)))]` | 1 | -1 |
| two far factors with logs | `Factor(-HALF)` | `[(F(40), Factor(-HALF, logs=2)), (F(61), Factor(1))]` | 3/10 | 1 |
| own logs, small a | `Factor(THIRD, logs=2)` | `[(F(45), Factor(-2))]` | 1/10 | -1 |

`test_the_compiled_series_is_as_accurate_as_mpmath`: `got = routes.series(*row)`; under `routes.reference()`, `want = routes.series(*row)` and, inside `CTX.workprec(CTX.prec + 64)`, `exact`; the None of `got` equal those of `want`; over the entries where all three are numbers, `worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - CTX.prec))`.

`test_the_compiled_series_finds_no_sum_where_mpmath_finds_none`, parametrized: `(Factor(1), [(F(61, 2), Factor(HALF))], HALF, 1)` at 299 bits and `(Factor(0), [(F(93, 2), Factor(-HALF))], F(1), 1)` at 312 bits; inside `CTX.workprec(bits)`, the positions of None from `routes.series` equal those under `routes.reference()`, and are not empty.

`test_series_comes_from_c`, skipped where `OPENCONV_PURE` is `"1"`: a spy on `moments.series` sees one call for the row "one far power", and `routes.series(*row) != want` with `worst < 2.0 ** (10 - CTX.prec)`.

`test_the_compiled_series_gives_the_same_bits_from_threads`: `moments.series` on the row "two far factors with logs" as converted inputs at 136, 170, 203 and 236 bits, each twice from a `ThreadPoolExecutor(4)`, equal entry for entry to calls in the main thread.

`test_series_takes_mpmath_past_the_limits`, parametrized: `moments.MAX_PARTS` patched to 0; $a = 3/2$ on the row "one far power"; `moments.series` patched to raise `ArithmeticError`. `routes.series` equals, exactly, its value under `routes.reference()`.

`test_the_compiled_series_rejects_inputs_outside_its_rule`, each `pytest.raises(ValueError)` on `moments.series([(F(40), F(-1, 2), 0, F(1))], HALF, F(0), 0, 1, 136)` with one change: alpha -3/2; a 0; a 3/2; logs `MAX_LOGS + 1`; a far logs `MAX_LOGS + 1`; d 0; unit 0; `MAX_PARTS + 1` parts; sgn 2; prec `MAX_PREC + 1`.

`test_fraction_keeps_the_sign`: `routes.fraction(CTX.mpf(-0.75)) == F(-3, 4)`.

- [ ] **Step 2: Run them to see them fail**

Run: `OPENCONV_TEST_CACHE=$SP/m7e3/cache PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k "series or fraction"`
Expected: FAIL: `moments` has no `series`; `test_series_comes_from_c` and `test_fraction_keeps_the_sign` fail at their asserts. The accuracy rows and the fallbacks pass already.

- [ ] **Step 3: Write `moments.series`, the call in `routes.series` and the sign of `fraction`**

At $p$ = `prec + 20`, with the GIL released after the inputs are converted:

- **Coefficients.** Per far factor $(d, e, \text{logs}, \text{unit})$: $b_0 = 1$, $b_r = b_{r - 1} (e - r + 1) / r$; logs times, $b \leftarrow b \cdot [\ln(d / \text{unit}), 1, -1/2, 1/3, \dots]$ to 200 terms; $b_r \leftarrow b_r / d^r$; $c \leftarrow c \cdot b$ to 200 terms. Products by `arb_dot` over a reversed copy. scale $= \prod \exp(e \ln d)$. lead = the sum of the logs of the far factors with $d$ = unit.
- **Cut sums.** `zeta_set(alpha, a, logs, P)`; for $i < 20$ the loop of `routes.cut_sum` over $t_r = c_{\text{lead} + r} \, v_{i + \text{lead} + r}$, $r < 200 - \text{lead}$, with every test on the midpoints by `arf_cmpabs`: $\epsilon \lvert \text{total} \rvert$ as `arf_mul_2exp_si(total, 1 - prec)`, $10^4 \lvert \text{total} \rvert$ by `arf_mul_ui` exact, the envelope's infinity by `arf_pos_inf`. A sum is `sgn * scale * total` rounded to `prec` by `nearest`, as `pair`; no sum is None. A lead of 200 or more gives 20 None.

`checked_series` validates as Step 1 lists, with M7e1's messages. `routes.series`: where `COMPILED`, `CTX.prec <= moments.MAX_PREC`, `len(far) <= moments.MAX_PARTS` and `0 < a <= 1`, call `moments.series([(d, f.alpha, f.logs, f.unit) for d, f in far], a, own.alpha, own.logs, sgn, CTX.prec)` and return its pairs through `CTX.mpf`; on `ArithmeticError`, mpmath's path. `fraction` reads `man_exp` and applies the sign of `x._mpf_[0]`.

- [ ] **Step 4: Build and run the tests**

Run the rebuild, then the command of Step 2.
Expected: PASS.

- [ ] **Step 5: Revert check**

Set lead to 0 for one run: the row "far log at its unit" fails. Drop the `envelope` test that returns None: the test of None fails. Restore and rebuild.

- [ ] **Step 6: Run the weights tests and commit**

Run: `OPENCONV_TEST_CACHE=$SP/m7e3/cache PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/weights`
Expected: PASS.

```bash
git add src/openconv/_core/moments.pyx src/openconv/_core/moments.pyi src/openconv/weights/routes.py tests/weights/test_routes.py
git commit -m "perf: compute the large-gap series of the moments in C on Arb"
```

### Task 3: Timing and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 8.27), `docs/reference/changelog.md`

- [ ] **Step 1: Time cold plans**

Interleaved, main tree (`3269112`) and branch, each with an empty `OPENCONV_CACHE_DIR`, $n = 200$: the six plans of `$SP/m7e3/record.py` (`riesz`, `log`, `exp-data`, `exp-q`, `abel-family`, `log-data`). Record the cold plan and the time in `series`.
Expected: `series` at least 10 times faster in each plan with more than 10 calls.

- [ ] **Step 2: Write the docs**

Section 8.27: the times of Step 1 next to the table and what leads after it. Changelog, symptom first, after the M7e2 entry: first plans of kernels and data whose points lie 30 steps or more from an output take the new times; no action needed.

- [ ] **Step 3: Check and run the suite**

Run: `.venv/bin/ty check --python .venv src tests`, `uv run --no-sync ruff check . && uv run --no-sync ruff format --check .`, `uv run --no-sync mkdocs build --strict -d $SP/m7e3/site`, and the default suite with `OPENCONV_TEST_CACHE=$SP/m7e3/cache PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4`.
Expected: clean, and the suite passes.

- [ ] **Step 4: Commit**

```bash
git add docs
git commit -m "docs: record the large-gap series in C"
```
