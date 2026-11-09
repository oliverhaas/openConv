# M7e6: The Node Sums of Later Problems in C Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `kinds.segment` takes its sums over the nodes between two sites from `moments.node_sums` in C, with exact gaps, instead of a loop of `routes.value` on mpmath.

**Architecture:** `moments.node_sums` walks the nodes with integer numerators of each gap and of $x$, evaluates the factors with the code of `weight`, which takes the gaps in place of $x$, and sums $W x^m$ at `prec + 20` bits. `routes.node_sums` chooses C or the Python loop; `powers` moves from `kinds` to `routes`.

**Tech Stack:** Python 3.14, Cython 3, FLINT 3.0 (Arb), mpmath, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 8.30. Behavior reference: `src/openconv/weights/routes.py` (`value`, `num`, `head`), `src/openconv/weights/kinds.py` (`powers`, `segment`, `correction`) and `src/openconv/_core/moments.pyx` (`weight`, `checked_head`, `head`, `exact`, `nearest`, `pair`).

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e6-node-sums-in-c` is a worktree at `$SP/wt-m7e6` with its own `.venv`. Facts probed on `c9f9db1`, 2026-11-09:
- In `kinds.later`, the bounds give $j_1 \ge j_0$: $j_0 = \lfloor b_0 - \theta \rfloor + 1$, $j_1 = \lceil b_1 - \theta \rceil$, $b_1 > b_0$.
- `Factor.logs` is at most `problem.MAX_LOGS = 10`, below `moments.MAX_LOGS = 64`.
- `weight` already holds the rules of `routes.value`: a lifted factor takes $r^2 = d^2 + \text{lift}^2$, a singular point sets `S.hit`, a positive exponent at its point gives 0 and stops, in factor order.

Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports. Rebuild `openconv._core.moments` after each `.pyx` change and never during a pytest run. Run tests with `OPENCONV_TEST_CACHE=$SP/m7e6/cache PYTHONPATH=$PWD/src`.

## Global Constraints

- Accuracy: each row within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$.
- The shipped archive stays mpmath's: `routes.reference()` turns the C sums off.
- Limits: `MAX_NODES = 2**20` nodes, `MAX_PARTS`, `MAX_PREC`; `ValueError` from C past them, and `routes.node_sums` takes the loop instead.
- No FFT anywhere.

## Review Focus

1. **Nodes far from 0 next to a point at a non-dyadic place** ($x \approx 10^6$, point at $10^6 + 2/5$, $\theta = 1/3$): within the bound. Test: row `far nodes`.
2. **A node on a positive exponent's point**: that node gives 0, as in `routes.value`. Test: row `positive exponent hit`.
3. **A node on a singular point**: `ValueError` "where the weight is infinite" on both paths. Test: `test_node_sums_refuse_a_node_on_a_singular_point`.
4. **More nodes than `MAX_NODES`, more factors than `MAX_PARTS`, precision past `MAX_PREC`**: the loop's values. Test: `test_node_sums_take_mpmath_past_the_limits`.
5. **No node between two sites** ($j_0 = j_1$): zeros. Test: row `no node` of the accuracy test, and `{"j1": -3}` passes in `compiled_nodes`.

---

### Task 1: Node sums in C

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (`weight`, `checked_head`, `head`, new `checked_rest`, `fill_rest`, `checked_nodes`, `node_sums`, `MAX_NODES`, `fmpz_sgn`), `src/openconv/_core/moments.pyi`, `src/openconv/weights/routes.py` (new `powers`, `node_sums`), `src/openconv/weights/kinds.py` (`segment`, imports; `powers` leaves)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Produces: `moments.node_sums(rest, theta, j0, j1, prec) -> list[tuple[int, int]]` with `rest` the tuples `(at, alpha, logs, unit, lift, odd)` of `moments.head`; `moments.MAX_NODES = 2**20`; `routes.powers(total, w, x)`; `routes.node_sums(factors: Sequence[Factor], theta: Fraction, j0: int, j1: int) -> list[Mp]`.

- [ ] **Step 1: Write the failing tests**

In `tests/weights/test_routes.py`, after the head tests:

```python
NODES = {
    "powers": ([Factor(-HALF), Factor(HALF, 7)], HALF, 1, 7),
    "logs with units": ([Factor(-HALF, logs=1, unit=THIRD), Factor(F(-3, 10), 9, logs=2)], F(1, 4), 1, 9),
    "odd": ([Factor(-THIRD), Factor(-HALF, 5, odd=True)], F(1, 5), -3, 5),
    "lifted with logs": ([Factor(-2, F(1, 4), logs=1, lift=F(3, 10)), Factor(HALF, -1)], THIRD, 0, 12),
    "positive exponent hit": ([Factor(HALF, 2), Factor(-HALF, -1)], F(0), 0, 6),
    "point between nodes": ([Factor(-HALF, F(5, 7)), Factor(1, F(-3, 2))], THIRD, -4, 8),
    "far nodes": ([Factor(-HALF, F(1, 2)), Factor(-HALF, 10**6 + F(2, 5))], THIRD, 10**6 - 50, 10**6),
    "no node": ([Factor(-HALF, F(1, 2))], THIRD, 3, 3),
}
```

`test_the_compiled_node_sums_are_as_accurate_as_mpmath(name)`: the assertion of `test_the_compiled_head_is_as_accurate_as_mpmath` on `routes.node_sums(*NODES[name])`. `test_node_sums_come_from_c` (skipped under `OPENCONV_PURE=1`): a spy on `moments.node_sums` sees one call for row `powers`, and the result is within $2^{10 - \text{prec}}$ of the reference. `test_node_sums_refuse_a_node_on_a_singular_point(on)`, `on` in True and False with `routes.COMPILED` set to it: `routes.node_sums([Factor(-HALF, F(2, 3))], F(2, 3), -2, 3)` raises `ValueError` matching "where the weight is infinite". `test_node_sums_take_mpmath_past_the_limits(change)`, `change` in `MAX_NODES` 4, `MAX_PARTS` 1, `MAX_PREC` 100, each set on `moments` with `moments.node_sums` replaced by `fail`: row `powers` equals the reference exactly.

```python
def compiled_nodes(prec=136, **change):
    args: dict[str, Any] = {
        "rest": [(F(-4), F(-3, 10), 2, F(1), F(0), False), (F(0), -HALF, 0, F(1), HALF, False)],
        "theta": THIRD,
        "j0": -3,
        "j1": 9,
        "prec": prec,
    }
    return moments.node_sums(**(args | change))
```

`test_the_compiled_node_sums_give_the_same_bits_from_threads`: the thread test of `compiled_head` on `compiled_nodes`. `test_the_compiled_node_sums_reject_inputs_outside_their_rule(change)`: `ValueError` for `rest` with unit 0, lift $-1$, lift with `odd`, logs `MAX_LOGS + 1`, `MAX_PARTS + 1` factors; `{"j1": -4}`; `{"j1": -3 + moments.MAX_NODES + 1}`; `{"prec": 1}`; `{"prec": moments.MAX_PREC + 1}`.

```python
SPAN = ([Factor(-HALF, logs=1), Factor(F(-3, 10), 300, logs=2), Factor(HALF, -2)], THIRD, 1, 200)


def spent(pure):
    start = time.perf_counter()
    with routes.reference() if pure else contextlib.nullcontext():
        routes.node_sums(*SPAN)
    return time.perf_counter() - start


def test_the_compiled_node_sums_are_faster_than_the_loop():
    assert min(spent(False) for _ in range(3)) < min(spent(True) for _ in range(3)) / 4
```

- [ ] **Step 2: Run them**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k node_sums`
Expected: FAIL, `routes` has no `node_sums`.

- [ ] **Step 3: `routes.powers` and `routes.node_sums`, the loop only**

`powers` moves to `routes` unchanged; `kinds` imports it for `correction`. `node_sums` is the loop of `kinds.segment` over `range(j0, j1)`; `segment` calls it. Run Step 2's command.
Expected: the Python rows pass; the spy, rejection, thread and timing tests fail at their asserts or on `moments.node_sums`.

- [ ] **Step 4: Gaps into `weight`**

`weight(S, x, g)` becomes `gaps(S, x, d)`, which fills `d[j]` with the midpoint of $x - \text{at}_j$, and `weight(S, d, g)`, which reads the gaps; `head`'s integrands call both, in the same bits. `checked_rest(rest)` and `fill_rest(S, rest, p)` take the checks and the setup of `rest` out of `checked_head` and `head`. Rebuild; run `-k head` of `test_routes.py`.
Expected: PASS.

- [ ] **Step 5: `moments.node_sums`**

`checked_nodes(rest, theta, j0, j1, prec)` raises `ValueError` past `checked_rest`, for `prec` outside 2 to `MAX_PREC` and for $j_1 - j_0$ outside 0 to `MAX_NODES`. Per factor, with $\theta - \text{at} = N_j / D_j$: the numerator $t_j = j_0 D_j + N_j$ as `fmpz`, plus $D_j$ per node; $x$'s numerator $j_0 \cdot \text{den}(\theta) + \text{num}(\theta)$, plus the denominator per node. Per node: `fmpz_is_zero(t_j)` puts an exact 0 in `d[j]`, else `arb_fmpz_div_fmpz` at `prec + 20`; `weight`; $W x^m$ added to 20 sums. The loop runs under `with nogil:` and stops at the first hit; after it, a hit raises `ValueError(f"a node at {j + theta} lies on a point with exponent {alpha}, where the weight is infinite")`. Each sum goes through `nearest` at `prec`, then `pair`. `routes.node_sums` takes C when `COMPILED`, `CTX.prec <= moments.MAX_PREC`, `len(factors) <= moments.MAX_PARTS` and `j1 - j0 <= moments.MAX_NODES`, as `CTX.mpf` of each pair. The stub gains `MAX_NODES: int` and `node_sums`. Rebuild; run Step 2's command and `.venv/bin/ty check --python .venv src tests`.
Expected: PASS, and ty clean.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/moments.pyx src/openconv/_core/moments.pyi src/openconv/weights/routes.py src/openconv/weights/kinds.py tests/weights/test_routes.py
git commit -m "perf: sum the nodes between the sites of later problems in C"
```

### Task 2: Timing and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 8.30), `docs/reference/changelog.md`

- [ ] **Step 1: Time cold plans**

Interleaved, main tree (`c9f9db1`) and branch, each with an empty `OPENCONV_CACHE_DIR`, $n = 200$: `riesz`, `log`, `exp-data`, `abel-family` and `log-data` of `$SP/m7e5/record.py`, as `$SP/m7e5/time.sh` runs them, pointed at `$SP/wt-m7e6`.
Expected: `abel-family`, `log-data` and `exp-data` faster on the branch by about their node-sum times of Section 8.30; `riesz` and `log` unchanged.

- [ ] **Step 2: Write the docs**

Section 8.30: a table of Step 1's times and the leads after them. Changelog, symptom first, after the M7e5 entry: first plans of later problems (data, extra families) spent seconds summing the nodes between sites; these sums now run in C; no action needed.

- [ ] **Step 3: Check and run the suite**

Run: `.venv/bin/ty check --python .venv src tests`, `uv run --no-sync ruff check . && uv run --no-sync ruff format --check .`, `uv run --no-sync mkdocs build --strict -d $SP/m7e6/site`, and the default suite with `$P6 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4`.
Expected: clean, and the suite passes.

- [ ] **Step 4: Commit**

```bash
git add docs
git commit -m "docs: record the node sums of later problems in C"
```
