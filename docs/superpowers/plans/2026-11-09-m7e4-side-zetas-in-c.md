# M7e4: The Sides with No Far Factor in C Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `side` with no far factor takes its 20 zeta values from M7e3's cached sets in C instead of mpmath's `zeta` on every call, within 4 times mpmath's error, while the shipped archive stays mpmath's.

**Architecture:** `routes.zeta_values(alpha, a, logs)` calls `moments.hurwitz` and keeps its first `COUNT` values, with mpmath's `hurwitz` past the limits or on `ArithmeticError`; `side` calls it where `far` is empty. No C change.

**Tech Stack:** Python 3.14, Cython 3 (unchanged), FLINT 3.0 (Arb), mpmath, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 8.28 (8.27 for `moments.hurwitz`). Behavior reference: `src/openconv/weights/routes.py` (`hurwitz`, `side`, `series`, `reference`) and `src/openconv/_core/moments.pyx` (`checked_zeta`, `zeta_set`, `hurwitz`).

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e4-side-zetas-in-c` is a worktree at `$SP/wt-m7e4` with its own `.venv`. Facts probed on `3aaf75d`, 2026-11-09:
- `side` with no far factor gets $a$ from `first_node`, in $(0, 1]$, and an own factor whose exponent `check_convergent` keeps at $-1$ or above; its exponent may be a Fraction with a denominator of $2^{54}$ (from a float, as $-0.3$).
- `moments.hurwitz(alpha, a, logs, prec)` returns 219 (mantissa, exponent) pairs and raises `ValueError` for $\alpha < -1$, $a$ outside $(0, 1]$, logs past `MAX_LOGS` or `prec` past `MAX_PREC`, `ArithmeticError` where a set has no digits.
- `moments._ZETAS` is a module dict that a test can replace with `monkeypatch.setattr`; `zeta_set` then fills the new one.

Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports. Run tests with `OPENCONV_TEST_CACHE=$SP/m7e4/cache PYTHONPATH=$PWD/src`.

## Global Constraints

- Accuracy: each row within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$.
- The shipped archive stays mpmath's: `routes.reference()` turns this path off too.
- Limits: M7e1's `MAX_PREC`, M7e3's rule of `moments.hurwitz` ($\alpha \ge -1$, $0 < a \le 1$). Past them `zeta_values` takes mpmath's path.
- No FFT anywhere.

## Review Focus

1. **Exact zeros** ($\zeta(-2k, 1/2) = 0$ for an integer own exponent at $a = 1/2$): C gives a tiny midpoint, mpmath 0. Expected: within the bound, as `worst` measures a vanishing moment against $10^{-30}$. Test: the row "integer power at a half".
2. **Precisions of later sites** (136 to 352 bits): the values hold at 299 bits. Test: every row at 299 bits in the accuracy test.
3. **Moments about an origin** (`side(o, ...)` of a later site, $o \ne 0$): the shifted sums cancel alike in C and mpmath. Test: the row "odd with an origin".
4. **Exponents below $-1$, $a$ past 1, `MAX_PREC`, a miss in C**: mpmath's bits exactly. Test: `test_side_without_far_factors_takes_mpmath_past_the_limits`.
5. **A set built by either precision from threads** (136 and 170 bits share $P = 192$): the same bits. Test: `test_the_zeta_sets_give_the_same_bits_from_threads`.

---

### Task 1: The zeta values of a side in C

**Files:**
- Modify: `src/openconv/weights/routes.py` (new `zeta_values`, `side`)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: M7e3's `moments.hurwitz(alpha, a, logs, prec) -> list[tuple[int, int]]` (219 pairs), `moments.MAX_PREC`.
- Produces: `routes.zeta_values(alpha: Fraction, a: Fraction, logs: int) -> list[Mp]`, `COUNT` entries.

- [ ] **Step 1: Write the failing tests**

`SIDES`, rows `(own, a, s, origin)` for `routes.side(origin, s, a, own, [])`:

| id | own | a | s | origin |
|---|---|---|---|---|
| plain power | `Factor(-HALF)` | 1/2 | 1 | 0 |
| log at a quarter | `Factor(0, logs=1)` | 1/4 | -1 | 0 |
| Stieltjes | `Factor(-1, logs=1)` | 1 | 1 | 0 |
| integer power at a half | `Factor(2)` | 1/2 | 1 | 0 |
| odd with an origin | `Factor(F(-3, 10), odd=True)` | 3/4 | -1 | 2 |
| two logs, small a | `Factor(THIRD, logs=2)` | 1/10 | 1 | 0 |

`test_side_without_far_factors_is_as_accurate_as_mpmath`, parametrized over the rows and `bits` in (136, 299), the first four cases by default (`both(..., default=4)`), the rest slow: inside `CTX.workprec(bits)`, `got = routes.side(origin, s, a, own, [])`; under `routes.reference()`, `want` the same and, inside `CTX.workprec(bits + 64)`, `exact`; `worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - bits))`.

`test_side_without_far_factors_comes_from_c`, skipped where `OPENCONV_PURE` is `"1"`: a spy on `moments.hurwitz` sees one call for the row "log at a quarter", and `got != want` with `worst(got, want) < 2.0 ** (10 - CTX.prec)`.

`test_side_without_far_factors_takes_mpmath_past_the_limits`, parametrized: own `Factor(F(-3, 2))` on the row "plain power"; $a = 3/2$; `moments.MAX_PREC` patched to 100; `moments.hurwitz` patched to raise `ArithmeticError` (`fail`). `routes.side(...)` equals, exactly, its value under `routes.reference()`.

`test_the_zeta_sets_give_the_same_bits_from_threads`: `moments.hurwitz(F(-3, 10), F(1, 4), 1, prec)` for `precs = [170, 136, 236, 203] * 2` from a `ThreadPoolExecutor(4)` on an empty `moments._ZETAS` (`monkeypatch.setattr`), then on another empty one in the main thread over `reversed(precs)`; equal entry for entry.

- [ ] **Step 2: Run them to see them fail**

Run: `OPENCONV_TEST_CACHE=$SP/m7e4/cache PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k "without_far or zeta_sets"`
Expected: FAIL: `test_side_without_far_factors_comes_from_c` at its call count. The accuracy rows, the fallbacks and the thread test pass already: they pin mpmath's path and M7e3's sets.

- [ ] **Step 3: Write `zeta_values` and call it from `side`**

`zeta_values` mirrors the bridge of `routes.series`: where `COMPILED`, `CTX.prec <= moments.MAX_PREC`, `alpha >= -1` and `0 < a <= 1`, it returns `[CTX.mpf(x) for x in moments.hurwitz(alpha, a, logs, CTX.prec)[:COUNT]]`, with `ArithmeticError` suppressed; otherwise `[hurwitz(-num(alpha) - i, num(a), logs) for i in range(COUNT)]`. `side` with no far factor: `t = [sgn * s**i * x for i, x in enumerate(zeta_values(own.alpha, a, own.logs))]`.

- [ ] **Step 4: Run the tests**

Run the command of Step 2.
Expected: PASS.

- [ ] **Step 5: Revert check**

Drop `alpha >= -1` from the condition for one run: the fallback row with own `Factor(F(-3, 2))` fails with `ValueError`. Restore.

- [ ] **Step 6: Run the weights tests and commit**

Run: `OPENCONV_TEST_CACHE=$SP/m7e4/cache PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/weights`
Expected: PASS.

```bash
git add src/openconv/weights/routes.py tests/weights/test_routes.py
git commit -m "perf: take the zeta values of sides with no far factor from C"
```

### Task 2: Timing and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 8.28), `docs/reference/changelog.md`

- [ ] **Step 1: Time cold plans**

Interleaved, main tree (`3aaf75d`) and branch, each with an empty `OPENCONV_CACHE_DIR`, $n = 200$: `log-data`, `exp-q`, `exp-data` and `riesz` of `$SP/m7e3/record.py`. Record the cold plan.
Expected: `log-data` under 20 s and `exp-q` under 10 s on the branch.

- [ ] **Step 2: Write the docs**

Section 8.28: the times of Step 1 and what leads after it. Changelog, symptom first, after the M7e3 entry: first plans of kernels on data with a power at a grid end take the new times; no action needed.

- [ ] **Step 3: Check and run the suite**

Run: `.venv/bin/ty check --python .venv src tests`, `uv run --no-sync ruff check . && uv run --no-sync ruff format --check .`, `uv run --no-sync mkdocs build --strict -d $SP/m7e4/site`, and the default suite with `OPENCONV_TEST_CACHE=$SP/m7e4/cache PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4`.
Expected: clean, and the suite passes.

- [ ] **Step 4: Commit**

```bash
git add docs
git commit -m "docs: record the sides with no far factor in C"
```
