# M7e9: The Node Sets and Tail Integrand of Abel-Plana Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `moments.abel_plana` and `moments.head` share their tanh-sinh node sets across precisions within 64 bits, and the tail integrand of `abel_plana` costs less per node.

**Architecture:** Both functions take `node_set(TANH_SINH, degrees, ...)` at the precision rounded up to `ROOT_BITS`, as the Gauss-Legendre sets already are. The tail of `abel_plana` drops the own log where it is trivial, scales by one real factor and forms its 20 moments by a real three-term recurrence; the quadratures keep their error mass as `mag_t`.

**Tech Stack:** Python 3.14, Cython 3, FLINT 3.0 (Arb, mag), mpmath, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 8.33 (bound of Section 8.25). Behavior reference: `routes.abel_plana`, `routes.head`; the code is `src/openconv/_core/moments.pyx` (`tail`, `gather`, `ts_interval`, `gauss`, `abel_plana`, `head`, `node_set`, `Sum`).

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e9-plana-integrand` is a worktree at `$SP/wt-m7e9` with its own `.venv`. Facts probed on `90a5953`, 2026-11-09:
- `_NODES` maps `(rule, degrees, prec)` to a `Nodes` set; `node_set` drops the oldest past `MAX_NODE_SETS = 16`.
- With $z = u + i v$, $\operatorname{Im}(L z^l)$ satisfies $y_{l+1} = 2u\,y_l - |z|^2 y_{l-1}$, as $z$ and $\bar z$ are the roots of $X^2 - 2uX + |z|^2$.
- $\operatorname{sgn} \cdot w / (1 - e^{-2\pi t}) = -\operatorname{sgn} \cdot w / \operatorname{expm1}(-2\pi t)$.
- FLINT's mag.h has `mag_add`, `mag_zero`, `_mag_vec_init`, `_mag_vec_clear`; arb.h has `arb_get_mag`, `arb_submul`; `arf_set_mag` puts a bound into a midpoint.

Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports. Rebuild `openconv._core.moments` after each `.pyx` change (`timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.moments"`) and never during a pytest run. Run tests with `OPENCONV_TEST_CACHE=$SP/m7e9/cache PYTHONPATH=$PWD/src`.

## Global Constraints

- Accuracy: values within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$ (`test_routes.as_accurate_as_mpmath`).
- `ROOT_BITS = 64`, `MAX_NODE_SETS = 16`, `MAX_PREC = 2048` stay.
- The shipped archive stays mpmath's.

## Review Focus

1. **A precision just past a multiple of 64** (193 after 192): its set is built at 256 bits, with more nodes per degree than at 193; the stop rule must still converge at the same degrees or later, never return a worse value. Test: `test_the_compiled_abel_plana_is_as_accurate_as_mpmath` at 136 bits (sets at 192) and `test_the_compiled_abel_plana_holds_at_700_bits` (slow).
2. **$\alpha = 0$ with a log of the own factor**: the own log must stay. Test: row `logs` of `PLANA`.
3. **$u = 0$** (origin $= -s a$): the recurrence gives $y_l$ from $t$ alone. Test: a `PLANA` row with origin $-1$, $s = 1$, $a = 1$ added in Task 2.
4. **Large $t$ in the far tail** ($t$ up to about $2^{210}$): $u^2 + t^2$ and the powers stay finite where $e^{-2\pi t}$ underflows to 0 times them. Test: rows `riesz far point` and `log far point` of `PLANA`.
5. **Threads on an empty `_NODES`**: one set per rounded precision, the same bits. Test: `test_the_compiled_abel_plana_gives_the_same_bits_from_threads`.

---

### Task 1: Node sets by rounded precision

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (`abel_plana`, `head`: the `node_set(TANH_SINH, ...)` calls)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Produces: tanh-sinh keys in `moments._NODES` of the form `(0, degrees, ceil(prec / 64) * 64)`.

- [ ] **Step 1: Write the failing test**

In `tests/weights/test_routes.py`, after `test_the_compiled_abel_plana_gives_the_same_bits_from_threads`:

```python
@pytest.mark.parametrize(
    "call",
    [
        lambda prec: compiled(*PLANA["riesz far point"], prec=prec, degrees=8),
        lambda prec: compiled_head(prec, degrees=8),
    ],
    ids=["abel_plana", "head"],
)
def test_the_compiled_quadratures_share_tanh_sinh_nodes_within_64_bits(monkeypatch, call):
    built = {}
    monkeypatch.setattr(moments, "_NODES", built)
    for prec in range(193, 257, 9):
        call(prec)
    assert len([key for key in built if key[0] == 0]) == 1
```

- [ ] **Step 2: Run it to verify it fails**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k share_tanh_sinh`
Expected: FAIL, `assert 8 == 1` for both ids.

- [ ] **Step 3: Implement**

In `abel_plana` and `head`, build the tanh-sinh set at `-(-prec // ROOT_BITS) * ROOT_BITS`, as the Gauss-Legendre set of `abel_plana`. The sums keep `prec + GUARD`.

- [ ] **Step 4: Rebuild and run the tests**

Run: rebuild, then `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/moments.pyx tests/weights/test_routes.py
git commit -m "perf: share the tanh-sinh node sets of Abel-Plana and head within 64 bits"
```

### Task 2: The tail integrand and the error mass

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (externs; `Sum` fields `cz`, `rz`; `tail`; `gather`; `mass_arb`; `ts_interval`; `gauss`; `abel_plana`; the other `Sum` users set `cz` and `rz` to NULL)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces: `cdef void tail(Sum *S, const arb_t t, arb_struct *w, arb_ptr out) noexcept nogil` with the same signature and values within the bound; `gather(arb_ptr raw, mag_ptr mass, arb_ptr y, slong p)`.

- [ ] **Step 1: Add the row of Review Focus 3**

To `PLANA`: `"origin at -a": ([(F(5, 2), -HALF, 0, 1)], F(1), F(0), 0, F(-1), 1, 1)`. It runs in every test over `PLANA`.

- [ ] **Step 2: Run the tests over `PLANA` on the unchanged tail**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k "abel_plana or plana"`
Expected: PASS: the row holds the bound on the current tail, which this task must keep.

- [ ] **Step 3: Rework the tail**

- Externs: `mag_ptr`, `_mag_vec_init`, `_mag_vec_clear`, `mag_add`, `mag_zero`, `mag_init`, `mag_clear`, `arb_get_mag`, `arb_submul`, `acb_zero`.
- `Sum` gains `acb_ptr cz` (5 complex scratch values) and `arb_ptr rz` (6 real: 4 scratch, then $u$, $2u$ and $u^2$ at offsets 3 to 5), allocated and freed by `abel_plana` around its quadratures; `head`, `node_sums` and `system` set both to NULL.
- `tail`: the own log only where `S.own` or $\alpha \ne 0$; the far factors as before; one real factor $q = w / \operatorname{expm1}(-2\pi t)$ (or $1 / \operatorname{expm1}$ without a weight), negated where `sgn > 0`, times $L$; then $y_0 = \operatorname{Im} L$, $y_1 = s t \operatorname{Re} L + u \operatorname{Im} L$, $y_{l+1} = 2u\,y_l - (u^2 + t^2)\,y_{l-1}$.
- `gather` adds $y_l$ to `raw` and `arb_get_mag` of $y_l$ to a `mag_ptr` mass; `ts_interval` and `gauss` hold the mass as `_mag_vec_init(COUNT)` and turn it into a ball by `mass_arb(out, h, m, p)`, $h$ times the bound, where they used the ball.

- [ ] **Step 4: Rebuild and run the tests**

Run: rebuild, then `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/moments.pyx tests/weights/test_routes.py
git commit -m "perf: form the moments of the Abel-Plana tails by a real recurrence"
```

### Task 3: Timings and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 8.33: the table)
- Modify: `docs/reference/changelog.md` (end of "### Plans and backends")

- [ ] **Step 1: Time master against the branch**

Run: `$SP/m7e9/time.sh` pointed at `$SP/wt-m7e9`, on a quiet machine: cold plans at $n = 200$ with an empty cache, master (`90a5953`) and M7e9 interleaved, twice.
Expected: every plan of Section 8.32's table at most as long as on master.

- [ ] **Step 2: Add the table to Section 8.33 and the changelog entry**

The table has the columns plan, master, M7e9, for the six plans of Section 8.32. The changelog entry: the symptom first (first plans of kernels without shipped tables), the times, ending "No action is needed."

- [ ] **Step 3: Run the docs checks**

Run: `uv run --no-sync mkdocs build --strict -d $SP/m7e9/site`
Expected: no warnings.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/specs/2026-11-01-compiled-core-design.md docs/reference/changelog.md
git commit -m "docs: time the node sets and tail integrand of Abel-Plana"
```
