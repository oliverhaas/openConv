# M7e13: Head Integrals by Series Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `routes.head` takes the integral from the Taylor series of the other factors where that series reaches, so the heads of later problems cost a fraction of tanh-sinh and gain digits.

**Architecture:** A new `moments.head_series` in `_core/moments.pyx` builds the Taylor coefficients of the factors other than the own one at 0 (a recurrence of order K for the powers, term-by-term products for polynomials, `_arb_poly_mullow` for logs), integrates each term against the own factor in closed form and takes the 20 moments by `arb_dot`. It returns None where the series does not serve; `routes.head` then takes `moments.head` (tanh-sinh) as before.

**Tech Stack:** Python 3.14, Cython 3, FLINT/Arb, mpmath, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 8.37. Behavior reference: `routes.head`, `routes.value`, `moments.head`, `checked_head`, `exact`, `nearest`, `pair`.

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e13-head-series` is a worktree at `$SP/wt-m7e13` with its own `.venv`. Facts probed on `f8f9ef9`, 2026-11-13:
- An mpmath prototype of the series, at prec + 20 bits, matched `moments.head` bit for bit on 30 heads of `logarithmic()` with data $x^{1/2}$ and stayed within 0.92 units in the last place of a reference 120 bits finer on 21 heads of the Abel transform, where `moments.head` missed by up to 37. It took 269 to 431 terms.
- `test_the_compiled_head_stops_at_the_degree_of_mpmath` compares `moments.head` with mpmath bit for bit on a head the series would take.
- Captured heads of the four timing cases are in `$SP/m7e13/*.pkl`; `$SP/m7e13/cold.py` times a cold first plan.

Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports. Rebuild after each `.pyx` or `.pyi` change (`timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.moments"`) and never during a pytest run. Run tests with `OPENCONV_TEST_CACHE=$SP/m7e13/cache PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q`.

## Global Constraints

- Pure mode (`OPENCONV_PURE=1`) and `routes.reference()` run the mpmath code of `f8f9ef9` bit for bit; the shipped archive and table do not change.
- `head_series` checks its inputs as `checked_head` does for the points `[0, end]` and raises the same ValueErrors; values that are not finite raise ArithmeticError.
- Results round to nearest at prec bits, as `nearest` does; Fractions enter through `exact`.
- `MAX_HEAD_TERMS = 1024` caps the terms; past it, and wherever Section 8.37 says so, `head_series` returns None.

## Review Focus

1. **Moments that cancel** (a log whose unit lies inside the head, odd factors): accurate to $2^{-\text{prec}}$ of the mass, as tanh-sinh is. Case "own log changes sign" in `SERIES` (Task 1).
2. **Two singular points at one distance** (the Abel kernel's $\pm y$): the recurrence keeps its digits. Case "two points at one distance" (Task 1).
3. **Coefficients that grow** (a steep pole ahead, many logs): either enough terms or None. Cases "steep pole ahead" in `SERIES` and "growth past the terms" in `DECLINED` (Task 1).
4. **Points with large numerators and denominators** (mapped grids, data off the lattice): exact inputs. Case "large denominators" (Task 1).
5. **Precisions near `MAX_PREC`**: None past `MAX_HEAD_TERMS`, then tanh-sinh. Case "precision past the terms" in `DECLINED` (Task 1).

---

### Task 1: The series head in C

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (`MAX_HEAD_TERMS`, `head_series`, the extern declarations of `_arb_poly_mullow` and `arf_cmpabs_mag`), `src/openconv/_core/moments.pyi`
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Produces: `moments.head_series(own: tuple[Fraction | int, int, Fraction | int] | None, rest: Sequence[tuple[at, alpha, logs, unit, lift, odd]], end: Fraction | int, sgn: int, prec: int) -> list[tuple[int, int]] | None` and `moments.MAX_HEAD_TERMS: int`.

- [ ] **Step 1: Write the failing tests**

```python
SERIES = {  # (own, rest, end, sgn), each within the reach of the series
    "data end, log ahead": (Factor(HALF), [Factor(0, 2, logs=1)], F(1), 1),
    "log end, power ahead": (Factor(0, logs=1), [Factor(HALF, 2)], F(1), 1),
    "two points at one distance": (Factor(-HALF), [Factor(-HALF, 2), Factor(-HALF, -2), Factor(1, F(-5, 2))], F(1), 1),
    "finite part with a log": (Factor(-1, logs=1), [Factor(-HALF, -3)], F(1), -1),
    "own logs over a unit": (Factor(F(-1, 3), logs=2, unit=THIRD), [Factor(F(-3, 10), -4, logs=2), Factor(F(2, 3), 3, odd=True)], F(3, 2), -1),
    "steep pole ahead": (Factor(0), [Factor(F(-7, 2), F(5, 2))], F(1), 1),
    "polynomials only": (Factor(HALF), [Factor(2, 3), Factor(1, -2, odd=True)], F(1), 1),
    "large denominators": (Factor(-HALF), [Factor(-HALF, F(4389250418081793, 35184372088832)), Factor(-HALF, F(-13185343440289793, 35184372088832)), Factor(1, F(-8787296929185793, 35184372088832))], F(4389250418081793, 70368744177664), 1),
}
CANCELLING = {"own log changes sign": (Factor(0, logs=1, unit=HALF), [Factor(-HALF, 3)], F(1), 1)}


def series_head(own, rest, end, sgn, prec=None):
    mine = None if own.trivial else (own.alpha, own.logs, own.unit)
    parts = [(f.at, f.alpha, f.logs, f.unit, f.lift, f.odd) for f in rest]
    found = moments.head_series(mine, parts, end, sgn, prec or CTX.prec)
    return None if found is None else [CTX.mpf(x) for x in found]


@pytest.mark.parametrize("name", SERIES)
def test_the_series_head_is_exact_to_its_precision(name):
    got = series_head(*SERIES[name])
    with routes.reference(), CTX.workprec(CTX.prec + 64):
        exact = head(*SERIES[name])
    assert worst(got, exact) <= 2.0 ** (2 - CTX.prec)


def test_the_series_head_is_as_accurate_as_mpmath_where_moments_cancel():
    got = series_head(*CANCELLING["own log changes sign"])
    with routes.reference():
        want = head(*CANCELLING["own log changes sign"])
        with CTX.workprec(CTX.prec + 64):
            exact = head(*CANCELLING["own log changes sign"])
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - CTX.prec))


DECLINED = {
    "lifted factor": (Factor(0), [Factor(-2, F(5, 2), lift=F(3, 10))], F(1), 1, None),
    "point within the head": (Factor(0), [Factor(-HALF, HALF)], F(1), 1, None),
    "point at the head's length": (Factor(0), [Factor(-HALF, 1)], F(1), 1, None),
    "polynomial within the head": (Factor(0), [Factor(1, HALF), Factor(-HALF, 3)], F(1), 1, None),
    "growth past the terms": (Factor(-1), [Factor(-100, -3)], F(2), 1, None),
    "precision past the terms": (Factor(HALF), [Factor(0, 2, logs=1)], F(1), 1, 2000),
}


@pytest.mark.parametrize("name", DECLINED)
def test_the_series_head_declines_where_its_series_does_not_reach(name):
    *case, prec = DECLINED[name]
    assert series_head(*case, prec) is None


@pytest.mark.parametrize(
    ("change", "match"),
    [({"prec": 1}, "precision"), ({"sgn": 0}, "sgn"), ({"own": (-2, 0, 1)}, "alpha >= -1"), ({"end": 0}, "rise from 0")],
)
def test_the_series_head_checks_its_inputs(change, match):
    args = {"own": None, "rest": [(F(2), HALF, 0, F(1), F(0), False)], "end": F(1), "sgn": 1, "prec": 136}
    with pytest.raises(ValueError, match=match):
        moments.head_series(**(args | change))
```

Format the long dict lines with ruff. `head`, `worst`, `F`, `HALF`, `THIRD` exist in the file.

- [ ] **Step 2: Run them to verify they fail**

Run: `... -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k "series_head"`
Expected: FAIL with `AttributeError: module 'openconv._core.moments' has no attribute 'head_series'`.

- [ ] **Step 3: Implement `head_series` in `moments.pyx`**

Inputs through `checked_head(own, rest, [0, end], sgn, prec, 1)`. In Python, before any Arb: return None where a factor has a lift; split the rest into polynomials (integer alpha >= 0, no logs) and the others; return None where a polynomial has `abs(at) <= end` or the nearest other point has `R <= end`; with $g$ and $N$ as in Section 8.37 (logs to base 2 of Fractions by `math.log2` of numerator and denominator), return None where `N + degrees > MAX_HEAD_TERMS`. Work at `p = prec + GUARD + ceil(log2 N)` with `nogil` for the arithmetic:

- The coefficients of the powers by $(n + 1) p_{n+1} = \sum_{i < K} e_i p_{n-i} - \sum_{1 \le i \le K} d_i (n + 1 - i) p_{n+1-i}$, $p_0 = 1$, for the factors with alpha other than 0; then each polynomial $(1 - x/c)^{\alpha}$ by $\alpha$ steps of $p_n \leftarrow p_n - p_{n-1}/c$; then each log $(\log(|c|/u) - \sum_{n \ge 1} x^n / (n c^n))$ $l$ times by `_arb_poly_mullow` to $N$ terms (copy instead where the coefficients are still $1, 0, 0, \ldots$).
- scale $= $ sgn $\prod |c|^{\alpha}$ times $-1$ for each odd factor with $c > 0$.
- $J_n$, $n < N + 20$, from $h^{\alpha + 1}$ (`arb_pow`; 1 at $\alpha = -1$) times $h$ per step, as in Section 8.37.
- $T_m$ by `arb_dot` of $g$ against $J + m$; the mass by `arb_dot` of $|g|$ against $|J| + m$. Return None where `arf_cmpabs_mag` finds the radius of $T_m$ above $2^{-\text{prec} - 4}$ of the mass, or one of the last four $|g_k J_{k+m}|$ above $2^{-\text{prec} - 20}$ of it. Else `nearest` at prec and `pair`.

Free every vector in a `finally`. Add the stub to `moments.pyi` after `head`, and `MAX_HEAD_TERMS: int`.

- [ ] **Step 4: Rebuild and run the tests**

Run: rebuild, then `... -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k "series_head"`
Expected: 17 passed.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/moments.pyx src/openconv/_core/moments.pyi tests/weights/test_routes.py
git commit -m "feat(core): take head integrals from the Taylor series of the other factors"
```

### Task 2: `routes.head` takes the series

**Files:**
- Modify: `src/openconv/weights/routes.py` (`head`)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: `moments.head_series` (Task 1).
- Produces: `routes.head(own, rest, end, sgn)` unchanged in signature; in C it takes `moments.head_series` first where no factor of `rest` has a lift, inside `contextlib.suppress(ArithmeticError)`, and `moments.head` where that gives None.

- [ ] **Step 1: Write the failing test and pin the tanh-sinh test to tanh-sinh**

```python
@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference takes tanh-sinh")
def test_head_takes_its_series_in_c(monkeypatch):
    calls = {"series": 0, "tanh-sinh": 0}
    series, tanh_sinh = moments.head_series, moments.head

    def spy(name, f):
        def call(*args):
            calls[name] += 1
            return f(*args)
        return call

    monkeypatch.setattr(moments, "head_series", spy("series", series))
    monkeypatch.setattr(moments, "head", spy("tanh-sinh", tanh_sinh))
    got = head(*HEAD["one real factor ahead"])
    assert calls == {"series": 1, "tanh-sinh": 0}
    assert got == series_head(*HEAD["one real factor ahead"])
```

In `test_the_compiled_head_stops_at_the_degree_of_mpmath`, add `monkeypatch.setattr(moments, "head_series", lambda *args: None)` (the test takes the `monkeypatch` fixture) so it still compares tanh-sinh with mpmath.

- [ ] **Step 2: Run it to verify it fails**

Run: `... -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k "series_in_c or stops_at_the_degree"`
Expected: `test_head_takes_its_series_in_c` FAILS with `{"series": 0, "tanh-sinh": 1}`; the other passes.

- [ ] **Step 3: Call the series in `routes.head`**

In the `COMPILED` branch, before `moments.head`: where `not any(f.lift for f in rest)`, call `moments.head_series(mine, parts, fraction(end), sgn, CTX.prec)` inside `contextlib.suppress(ArithmeticError)` and return its values as `CTX.mpf` where it is not None. Add one sentence to the docstring: the series first, where it reaches (spec 8.37).

- [ ] **Step 4: Run the routes and later tests, then the full suite**

Run: `... -m pytest -p no:cacheprovider -q tests/weights/test_routes.py tests/weights/test_later.py`, then the full suite with `-n 4 -rf` (MemoryMax=6G).
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/weights/routes.py tests/weights/test_routes.py
git commit -m "perf(weights): take head integrals by series where they reach"
```

### Task 3: Timings

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 8.37: timing table, gate result), `docs/reference/changelog.md` (one entry under "### Plans and backends", after M7e12's)

- [ ] **Step 1: Time cold first plans, master (`f8f9ef9`) against the branch**

Two interleaved rounds with `$SP/m7e13/cold.py` on a quiet machine, empty cache folders: `logarithmic()`, `riesz(0.3)` and `exponential(1.0)` with data $x^{1/2}$ at 0 at $n = 500$; the Abel transform with data $|x - 0.5 - h/4|^{-1/2}$ at $n = 500$ and $2000$. Record the load. Compare the matrices of the four plans at $n = 500$ with master's: the largest relative difference.
Expected: `logarithmic()` at most 0.75 of master's; Abel at 2000 at most 0.9.

- [ ] **Step 2: Write the table and the changelog entry**

The table as in Section 8.36, the gate result in one sentence, the matrix difference in one sentence. The changelog entry by the symptom: cold first plans with a data point spent time in the integrals between sites, the timings before and after, results that agree, "No action is needed."

- [ ] **Step 3: Build the docs and commit**

Run: `NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build --strict -q -d $SP/m7e13/site`
Expected: no output.

```bash
git add docs/superpowers/specs/2026-11-01-compiled-core-design.md docs/reference/changelog.md
git commit -m "docs: time head integrals by series"
```
