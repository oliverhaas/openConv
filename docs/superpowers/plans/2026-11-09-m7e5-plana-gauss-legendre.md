# M7e5: The Tails of Abel-Plana by Gauss-Legendre Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `moments.abel_plana` integrates the tail and the far tail of Abel-Plana with Gauss-Legendre instead of tanh-sinh, about 4 times fewer evaluations, within 4 times mpmath's error, and grades the first interval for first nodes below 1/8.

**Architecture:** `Nodes` builds either rule; `gauss` runs Gauss-Legendre per interval with a mass that grows over the intervals of both tails and falls back to the tanh-sinh of `quad` on an interval that does not converge. `routes.plana` passes `legendre`. The head keeps tanh-sinh.

**Tech Stack:** Python 3.14, Cython 3, FLINT 3.0 (Arb), mpmath, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 8.29. Behavior reference: `src/openconv/_core/moments.pyx` (`Nodes`, `quad`, `node_set`, `checked`, `abel_plana`), `src/openconv/weights/routes.py` (`plana`, `abel_plana`, `TAIL`, `converged`) and the prototype `$SP/m7e5/scheme.py`.

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e5-plana-gauss-legendre` is a worktree at `$SP/wt-m7e5` with its own `.venv`. Facts probed on `eb18ed0`, 2026-11-09:
- `arb_hypgeom_legendre_p_ui_root(res, weight, n, k, prec)` (`flint/arb_hypgeom.h`) gives the root $k$ of $P_n$ in decreasing order and its weight on $[-1, 1]$; roots $k < n/2$ are positive, the root $(n-1)/2$ of odd $n$ is 0.
- mpmath's `GaussLegendre` degree $d$ has $3 \cdot 2^{d-1}$ nodes; `guess_degree` is 8 at 136 bits, 9 at 309, 10 at 700.
- `routes.converged` is mpmath's estimate for both rules; C has it as `converged`.

Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports. Rebuild `openconv._core.moments` after each `.pyx` change and never during a pytest run. Run tests with `OPENCONV_TEST_CACHE=$SP/m7e5/cache PYTHONPATH=$PWD/src`.

## Global Constraints

- Accuracy: each row within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$.
- The shipped archive stays mpmath's: `routes.reference()` and `routes.abel_plana` keep tanh-sinh.
- Limits: `MAX_LEGENDRE = 9`, `MAX_GRADES = 64`, `MAX_NODE_SETS = 16` over both rules; `ValueError` past them where the caller chooses.
- No FFT anywhere.

## Review Focus

1. **700 bits**, where `guess_degree` is 10 but `legendre` stops at 9 and the far tail counts: within the bound. Test: `test_the_compiled_abel_plana_holds_at_700_bits` (slow).
2. **First nodes below 1/8** (1/10, 1/1000): within the bound, and graded. Test: `test_the_compiled_abel_plana_holds_small_first_nodes`.
3. **Intervals where Gauss-Legendre does not converge**: tanh-sinh's values. Test: `test_the_compiled_abel_plana_falls_back_to_tanh_sinh` (`legendre = 3`).
4. **Both rules' node sets built from threads at four precisions**: the same bits. Test: the thread test, now on both rules.
5. **Rows whose moments cancel** (the finite part at $\alpha = -1$, $s = -1$, an origin): within the bound. Test: the rows of `PLANA`.

---

### Task 1: Gauss-Legendre on the tails

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (`Nodes`, `quad`, new `gauss`, `node_set`, `checked`, `abel_plana`), `src/openconv/weights/routes.py` (`GAUSS_LEGENDRE`, `plana`)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Produces: `moments.abel_plana(parts, a, alpha, logs, origin, s, sgn, prec, degrees, legendre)`; `moments.MAX_LEGENDRE = 9`; `routes.GAUSS_LEGENDRE`.

- [ ] **Step 1: Write the failing tests**

`compiled(..., prec=None, degrees=None, legendre=None)` passes `legendre = min(routes.GAUSS_LEGENDRE.guess_degree(prec), moments.MAX_LEGENDRE)` by default.

```python
def tails(legendre):
    start = time.perf_counter()
    compiled(*PLANA["logs"], prec=136, legendre=legendre)
    return time.perf_counter() - start

def test_the_compiled_abel_plana_takes_gauss_legendre_on_the_tails():
    compiled(*PLANA["logs"], prec=136)  # builds both node sets
    compiled(*PLANA["logs"], prec=136, legendre=0)
    assert min(tails(None) for _ in range(3)) < min(tails(0) for _ in range(3)) / 2
```

`test_the_compiled_abel_plana_falls_back_to_tanh_sinh`: every row of `PLANA` with `legendre=3`, the accuracy assertion of `test_the_compiled_abel_plana_is_as_accurate_as_mpmath`. `test_the_compiled_abel_plana_holds_at_700_bits` (slow): row `logs` under `CTX.workprec(700)`, the same assertion. The rejection test gains `{"legendre": -1}` and `{"legendre": moments.MAX_LEGENDRE + 1}`.

- [ ] **Step 2: Run them**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k abel_plana`
Expected: FAIL, `abel_plana()` takes 9 arguments.

- [ ] **Step 3: Add `legendre` to `checked` and `abel_plana`, still tanh-sinh**

`checked` raises `ValueError` for `legendre` outside 0 to `MAX_LEGENDRE`. `routes.plana` passes the default of Step 1. Rerun: the rejections pass, the timing test fails at its assert.

- [ ] **Step 4: Gauss-Legendre without the fallback**

`Nodes(rule, degrees, prec)`: rule 0 tanh-sinh as now, rule 1 the Gauss-Legendre roots $k < \lceil n/2 \rceil$ of $n = 3 \cdot 2^{d-1}$ for $d = 1$ to `degrees`, at `prec + 40`, the middle root of odd $n$ set to 0, pushed as now. `node_set(rule, degrees, prec)` keys on all three. `quad`'s body per interval becomes `ts_interval(S, f, rule, lo, hi, out, cum)`, unchanged in bits; it adds its last `step * mass` to `cum` when `cum` is not NULL. `gauss(S, f, gl, ts, points, npoints, prec, total, cum)`: per interval and degree, `res = half * sum(w y)`, `m = half * sum |w y|`; from degree 3, done when `converged(res_d, res_{d-1}, res_{d-2}, cum + m)` holds for every moment, then `cum += m`. The tail and the far tail share one `cum`, zero at the start. Rebuild; the timing test passes and the fallback test fails.

- [ ] **Step 5: The fallback**

An interval not done by degree `legendre` takes `ts_interval`; `legendre = 0` skips Gauss-Legendre. Rebuild and run Step 2's command and the thread test.
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/moments.pyx src/openconv/weights/routes.py tests/weights/test_routes.py
git commit -m "perf: integrate the tails of Abel-Plana by Gauss-Legendre in C"
```

### Task 2: Graded first intervals

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (`abel_plana`)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: Task 1's `abel_plana(..., legendre)` and `gauss`.

- [ ] **Step 1: Write the failing tests**

```python
SMALL = {"first node 1/10": ([(F(1, 4), -HALF, 0, 1)], F(1, 10), -HALF, 0, F(0), 1, 1),
         "first node 1/1000": ([(5, -HALF, 0, 1)], F(1, 1000), -HALF, 0, F(0), 1, 1)}
```

`test_the_compiled_abel_plana_holds_small_first_nodes`: both rows, the accuracy assertion, the second slow. `test_the_compiled_abel_plana_grades_small_first_nodes`: with the factors of `first node 1/1000`, best of 3 at $a = 1/1000$ under 4 times best of 3 at $a = 1$, both after a warm call.

- [ ] **Step 2: Run them**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k "small_first_nodes" -m ""`
Expected: the timing test FAILs at its assert (no grading, about 15 times); the accuracy rows pass.

- [ ] **Step 3: Grade the tail**

`m` is the least integer $\ge 2$ with $2^{-m} \le 2a$, at most `MAX_GRADES`; the tail's points are 0, $2^{-m}, \dots, 2^{-3}$ and $2^{-2}, \dots, 2^6$. Rebuild; run Step 2's command.
Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add src/openconv/_core/moments.pyx tests/weights/test_routes.py
git commit -m "perf: grade the first interval of Abel-Plana's tail near small first nodes"
```

### Task 3: Timing and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 8.29 and 9), `docs/reference/changelog.md`

- [ ] **Step 1: Time cold plans**

Interleaved, main tree (`eb18ed0`) and branch, each with an empty `OPENCONV_CACHE_DIR`, $n = 200$: `riesz`, `log`, `exp-data`, `abel-family` and `log-data` of `$SP/m7e3/record.py`, as `$SP/m7e3/time.sh` runs them.
Expected: each cold plan faster on the branch; `routes.plana` its share down by about 3 times.

- [ ] **Step 2: Write the docs**

Section 8.29: the times of Step 1 and what leads after them. Section 9 keeps its M7e5 note. Changelog, symptom first, after the M7e4 entry: first plans of kernels whose sites take Abel-Plana take the new times; no action needed.

- [ ] **Step 3: Check and run the suite**

Run: `.venv/bin/ty check --python .venv src tests`, `uv run --no-sync ruff check . && uv run --no-sync ruff format --check .`, `uv run --no-sync mkdocs build --strict -d $SP/m7e5/site`, and the default suite with `$P6 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4`.
Expected: clean, and the suite passes.

- [ ] **Step 4: Commit**

```bash
git add docs
git commit -m "docs: record the tails of Abel-Plana by Gauss-Legendre"
```
