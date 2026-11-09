# M7e7: The Integrands of Abel-Plana and Head by Products and Roots Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The integrands of `moments.abel_plana`, `moments.head` and `moments.node_sums` take their weights and powers by products and roots where the exponents allow it, and apply the weight of each node of a rule once.

**Architecture:** Each sum learns at setup whether all exponents of its factors are integers over one denominator $D \le 8$; then `far` and `gap_weight` multiply the bases into a numerator and a denominator and take one root. The powers $v^q$, $x^\alpha$ and $v^{qa}$ keep their exponents as small integer pairs. The integrands gain the node weight as an argument.

**Tech Stack:** Python 3.14, Cython 3, FLINT 3.0 (Arb), mpmath, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 8.31. Behavior reference: `src/openconv/_core/moments.pyx` (`Sum`, `far`, `powers`, `tail`, `far_tail`, `head_power`, `head_finite`, `gap_weight`, `whole`, `near_power`, `near_finite`, `ts_interval`, `gauss`, `gather`, `open_rest`, `fill_rest`, `clear_rest`, `abel_plana`, `head`).

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e7-faster-integrands` is a worktree at `$SP/wt-m7e7` with its own `.venv`. Facts probed on `9b60ccd`, 2026-11-09:
- `checked` requires $d > 0$ for each far factor of `abel_plana`, and `far` runs at $x \ge 0$, so its bases are positive; `gap_weight` takes $|x - \text{at}| > 0$ or $d^2 + \text{lift}^2 > 0$.
- In `head`, $q = 1 / (1 + \min(\alpha, 0))$ and $qa = q (1 + \alpha) - 1$, so $qa \ne 0$ only where $q = 1$.
- `abel_plana` calls `powers` after its quadratures for the end terms; a node weight left in `Sum` would scale them and fails 34 tests of `test_builtins*.py`.
- On a loaded machine, `moments.node_sums` over 200 nodes with eight factors at $-1/2$: 0.47 ms with roots against 0.92 ms with logs (prototype).

Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports. Rebuild `openconv._core.moments` after each `.pyx` change (`timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.moments"`) and never during a pytest run. Run tests with `OPENCONV_TEST_CACHE=$SP/m7e7/cache PYTHONPATH=$PWD/src`.

## Global Constraints

- Accuracy: each row within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$.
- The root path: one $D \le 8$ over all factors of a sum and $\sum_j |k_j| \le 64$; small powers: denominator at most 8, numerator at most 64 in absolute value.
- The shipped archive stays mpmath's; no change to `routes`.
- No FFT anywhere.

## Review Focus

1. **Exponents whose $D$ is small but whose numerators sum past 64** ($-65/2$): the log path, with no overflow converting the numerators. Test: row `powers past 64` of `NODES`.
2. **A lifted factor**: its exponent halves before $D$ is taken ($-3/2$ gives $-3/4$). Test: row `lifted root` of `NODES`.
3. **The end terms of `abel_plana` after its quadratures**: unscaled by any node weight. Test: every row of `PLANA`; the `test_builtins*.py` orders in the suite run.
4. **Head's own power over a denominator past 8** ($-5/9$) next to $q = 9/4$, which is small: $x^\alpha$ by logs, $v^q$ by a power and a root. Test: row `own power past the bound` of `HEAD`.
5. **Factors with logs on the root path**: the log is still taken for its power. Test: rows `exponents over 3` of `PLANA` and `own power over 3 with logs` of `HEAD`.

---

### Task 1: Weights and powers by products and roots

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (`Sum`, new `rational_power`, `raise_into`, `settle`, `set_root`, `small`; `far`, `gap_weight`, `head_power`, `whole`, `near_power`, `open_rest`, `fill_rest`, `clear_rest`, `abel_plana`, `head`; externs `arb_sqrt`, `arb_root_ui`, `arb_inv`)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Produces: `Sum.root` ($D$, or 0 for the log path), `Sum.pw` ($k_j$ per factor, 0 on the log path), `Sum.qn, qd, an, ad, qan, qad` (the small pairs of $q$, $\alpha$, $qa$; denominator 0 where not small); `set_root(Sum *S, list exponents)`, `small(x) -> tuple[int, int]`, `rational_power(out, x, n, d, p)` for $x > 0$.

- [ ] **Step 1: Write the failing test and the guard rows**

In `tests/weights/test_routes.py`, rows added to `PLANA`:

```python
    "exponents over 3": ([(40, F(1, 3), 0, 1), (45, F(-2, 3), 1, 1)], F(1, 3), HALF, 0, F(0), 1, 1),
    "exponents over 4 and 8": ([(40, F(-3, 4), 0, 1), (45, F(3, 8), 0, 1)], HALF, -THIRD, 0, F(1, 4), 1, -1),
    "exponent over 7": ([(38, F(5, 7), 0, 1)], F(2, 3), -HALF, 1, F(0), -1, 1),
    "denominator past 8": ([(40, F(1, 9), 0, 1)], HALF, F(1, 10), 0, F(0), 1, 1),
```

to `HEAD`:

```python
    "roots over 4 and 8": (Factor(-THIRD), [Factor(F(-3, 4), F(-1, 4)), Factor(F(3, 8), F(3, 2))], F(2), 1),
    "own power over 3 with logs": (Factor(F(2, 3), logs=1), [Factor(F(5, 7), -3)], F(2), -1),
    "own power past the bound": (Factor(F(-5, 9)), [Factor(F(1, 9), F(5, 2))], HALF, 1),
```

to `NODES`:

```python
    "roots over 3": ([Factor(-THIRD, 7), Factor(F(-2, 3), F(-1, 2))], F(1, 4), 1, 6),
    "lifted root": ([Factor(F(-3, 2), F(1, 4), lift=F(3, 10)), Factor(HALF, -1)], THIRD, 0, 8),
    "powers past 64": ([Factor(F(-65, 2), -3), Factor(HALF, -1)], THIRD, 1, 9),
```

and after the node-sum timing test:

```python
ROOTS = [(F(-40 - 7 * i), -HALF, 0, F(1), F(0), False) for i in range(8)]


def rooted(alpha):
    rest = [(at, alpha, *more) for at, _, *more in ROOTS]
    start = time.perf_counter()
    moments.node_sums(rest, THIRD, 1, 201, 136)
    return time.perf_counter() - start


def test_exponents_over_small_denominators_take_roots():
    logs = -HALF + F(1, 10**9)
    assert min(rooted(-HALF) for _ in range(5)) < min(rooted(logs) for _ in range(5)) / 1.5
```

- [ ] **Step 2: Run them**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k "abel_plana or head or node_sums or roots"`
Expected: the timing test FAILs at its assert (about equal times); every row passes.

- [ ] **Step 3: Products and roots**

`set_root(S, exponents)` takes the exponents as Fractions ($e/2$ for a lifted factor in `fill_rest`; the far factors' $e$ in `abel_plana`), sets `S.root` to their common denominator $D$ where $D \le 8$ and $\sum |D e_j| \le 64$, else 0, and `S.pw[j]` to $D e_j$ only where `S.root` is set (0 otherwise, so no numerator past `int` is converted). `S.pw` is allocated with the other arrays: in `open_rest` and in `abel_plana`'s setup, freed in `clear_rest` and `abel_plana`'s `finally`. In `far` and `gap_weight`, with `S.root` set, each base multiplies a top or bottom product by its power (`raise_into`), the log is taken only where `S.logs[j]`, and `settle` takes top / bottom to $1/D$: `arb_sqrt` once, twice or three times for $D = 2, 4, 8$, `arb_root_ui` otherwise; without it, the exp of the sum of the logs as before. Rebuild; run Step 2's command.
Expected: the timing test passes; the rows pass.

- [ ] **Step 4: Small powers**

`small(x)` returns `(numerator, denominator)` for a denominator up to 8 and a numerator up to 64 in absolute value, else `(0, 0)`. `abel_plana` sets `S.qn, S.qd = small(1 / (1 + alpha))` unless finite; `head` sets `S.qn, S.qd`, `S.an, S.ad` and `S.qan, S.qad` from $q$, $\alpha$ and $qa$. `rational_power(out, x, n, d, p)`: `arb_pow_ui` of $|n|$, `arb_inv` for $n < 0$, then the root of `settle` for $d$. `head_power` and `near_power` take $X = v^q$ from it where `qd` is set, and the log of $X$ only for an own log; `near_power` takes $v^{qa}$ from it where `qad` is set or $qa = 0$; `whole` takes $x^\alpha$ from it where `ad` is set and the log of $x$ only for an own log. Rebuild; run Step 2's command and `.venv/bin/ty check --python .venv src tests`.
Expected: PASS, and ty clean.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/moments.pyx tests/weights/test_routes.py
git commit -m "perf: take the weights and powers of exponents over small denominators by products and roots"
```

### Task 2: The node weight as an argument of the integrands

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (`Integrand`, `powers`, `tail`, `far_tail`, `head_power`, `head_finite`, `whole`, `near_power`, `near_finite`, `ts_interval`, `gauss`, `gather`)
- Test: `tests/weights/test_routes.py` (existing rows)

**Interfaces:**
- Consumes: Task 1's integrands.
- Produces: `ctypedef void (*Integrand)(Sum *, const arb_t x, const arb_t w, arb_ptr out)`; `powers(S, y, x, w, out)` with `w` NULL for no weight; `gather(raw, mass, y, p)`.

- [ ] **Step 1: Pass the weight**

`ts_interval` and `gauss` pass `rule.w + j` and `gl.w + j` to `f`; `gather` adds `y[k]` and `|y[k]|` without a product. `powers` puts $y w$ in `out[0]` and `out[l - 1] (origin + s x)` in `out[l]`. `tail` multiplies its complex value by `w` before the powers; `far_tail` passes $64 w / u^2$ to `tail` and drops its own loop. `head_finite` calls `powers` with NULL and multiplies each difference by $w (\log x)^{\text{own}} / x$; `near_finite` multiplies its log factor by `w`. `abel_plana`'s end terms call `powers` with NULL. No weight lives in `Sum`. Rebuild; run `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py tests/test_builtins.py -k "abel_plana or head or node_sums or roots or natural_grid"`.
Expected: PASS.

- [ ] **Step 2: Time head**

Run `$SP/m7e6/calib.py` on the branch: `PYTHONPATH=$PWD/src timeout 600 nice --adjustment=19 taskset -c 8-15,24-31 .venv/bin/python $SP/m7e6/calib.py`.
Expected: `head -1/2` below Task 1's value; ledger both.

- [ ] **Step 3: Commit**

```bash
git add src/openconv/_core/moments.pyx
git commit -m "perf: apply the weight of a node once in the integrands"
```

### Task 3: Timing and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 8.31), `docs/reference/changelog.md`

- [ ] **Step 1: Time cold plans**

Interleaved, main tree (`9b60ccd`) and branch, each with an empty `OPENCONV_CACHE_DIR`, $n = 200$: `riesz`, `log`, `exp-data`, `abel-family`, `log-data` and `exp-q` of `$SP/m7e6/record.py`, as `$SP/m7e6/time-proto.sh` runs them, pointed at `$SP/wt-m7e7`.
Expected: `abel-family` and `log-data` faster on the branch; no plan slower beyond noise.

- [ ] **Step 2: Write the docs**

Section 8.31: a table of Step 1's times and the leads after them. Changelog, symptom first, after the M7e6 entry: first plans of kernels and data with exponents such as $-1/2$ or $1/3$ spent most of their integrals in logs and exps; these weights now come from products and roots; no action needed.

- [ ] **Step 3: Check and run the suite**

Run: `.venv/bin/ty check --python .venv src tests`, `uv run --no-sync ruff check . && uv run --no-sync ruff format --check .`, `uv run --no-sync mkdocs build --strict -d $SP/m7e7/site`, and the default suite with `$P6 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4`.
Expected: clean, and the suite passes.

- [ ] **Step 4: Commit**

```bash
git add docs
git commit -m "docs: record the integrands by products and roots"
```
