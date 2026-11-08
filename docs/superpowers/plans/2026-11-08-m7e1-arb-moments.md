# M7e1: The Quadratures of Abel-Plana in C Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The regularized moments that `routes.abel_plana` computes (95 % of a cold plan of `riesz` or `logarithmic`) come from one C function on FLINT's Arb, within $2^{10 - \text{prec}}$ of mpmath's, while the shipped archive stays mpmath's.

**Architecture:** A new Cython module `openconv._core.moments` links FLINT and holds `abel_plana`, which runs mpmath's tanh-sinh rule of `routes.quad` on the three integrals of `routes.abel_plana` (the head, the tail on `TAIL`, the tail past 64) in Arb and returns the 20 moments as (mantissa, exponent) pairs. `routes.side` calls it through a wrapper `plana`, unless `routes.COMPILED` is off (`OPENCONV_PURE=1`, or inside `routes.reference()`). `cache.reference` computes under `routes.reference()`, and `shipped.main` and the slow shipped test use it.

**Tech Stack:** Python 3.14, Cython 3, FLINT 3 (Arb), mpmath, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 8.25, 9 (M7e) and 10. Behavior reference: `src/openconv/weights/routes.py` (`abel_plana`, `far_product`, `quad`, `converged`, `monomials`, `side`) and mpmath's `TanhSinh.calc_nodes` and `QuadratureRule.get_nodes`.

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e1-arb-moments` is a worktree at `$SP/wt-m7e1` with its own `.venv`. Facts probed on `98d8619`, 2026-11-08:
- Cold plans at $n = 200$: `riesz(0.3)` 157.8 s, of which `abel_plana` 151.0 s in 61 calls; `logarithmic()` 144.0 s, 141.7 s in 61 calls (spec 8.25).
- mpmath: `CTX.eps` is $2^{1 - \text{prec}}$; `guess_degree` gives 8 at 136 and 170 bits, 9 at 269 and 400, 11 at 1000, 13 at 4096. `get_nodes(-1, 1, degree, prec)` computes the nodes in `calc_nodes` at `prec + 40` bits and returns them untransformed. `CTX.mpf((man, exp))` takes a pair and rounds it to the context's precision.
- `check_convergent` keeps the exponent of a site's own factor at $-1$ or above, so `abel_plana` never sees $\alpha < -1$.
- FLINT 3.0.1 is installed from Debian packages under `$HOME/.local/opt/flint-dev` (shared library only); the tarballs of GMP 6.3.0, MPFR 4.2.2 and FLINT 3.6.0 are in `$SP/m7e/tarballs`.

Tests and scripts run throttled and in a memory cap. Define these in each shell that runs them (`P2` for probes and single test files, `P4` for test files with `-n 4`, `P6` for the default suite):

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports, since the commit hook's `uv sync` builds the extensions. Rebuild with `timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble, openconv._core.lattice, openconv._core.moments, openconv.weights._problem"`, never while a pytest runs in the tree, and run tests with `OPENCONV_TEST_CACHE=$SP/m7e1/cache PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider ...`.

## Global Constraints

- Agreement: every moment of the C path lies within $2^{10 - \text{prec}}$ relative of `routes.abel_plana`'s at the same precision ($1.2 \times 10^{-38}$ at 136 bits), not bit for bit.
- The shipped archive of moments stays mpmath's: `shipped.main` and `test_the_shipped_moments_are_those_computed_afresh` compute through `cache.reference`.
- FLINT 3.0 or later, linked by `openconv._core.moments` only; the other modules keep `mpfr` and `gmp`.
- Limits (sane upper limits): `MAX_PREC = 2048` bits, `MAX_PARTS = 256` far factors, `MAX_DEGREES = 16`, `MAX_LOGS = 64` per log power, `MAX_NODE_SETS = 16`; past them `ValueError`. `routes.plana` takes mpmath's path where `CTX.prec` exceeds `MAX_PREC`.
- Threads (spec 6.10): the module is free-threading compatible; the GIL is released only around the quadratures, which touch no Python object. The node sets are the one module-level state: built under a module lock, never changed after, the oldest dropped past `MAX_NODE_SETS`.
- No FFT anywhere; it is never a fast path.

## Review Focus

1. **Huge $t$ in the far tail**: $t = 64 / u$ up to about $2^{210}$ at the smallest nodes of $u$. Expected: every moment finite, never NaN or inf, from the one-exp form of Task 1 Step 3. Test: every row of `test_the_compiled_abel_plana_matches_mpmath` runs the far tail; the row "large exponents" pushes its integrand to $t^{30}$.
2. **$\alpha = -1$**: the finite part, whose $(y - y_0) / x$ cancels near 0. Expected: within the tolerance, with and without logs. Test: the rows "alpha -1, s -1" and "alpha -1 with a log".
3. **Precision above 136 bits**: later problems run under `extradps`, the 80-digit test at 269 bits. Expected: within $2^{10 - \text{prec}}$ at that precision, its own node set. Test: the row "80 digits"; `test_moments_hold_at_80_digits`.
4. **Threads and the node cache**: plans in several threads, the free-threaded build. Expected: the same bits as one thread, no crash while a set is built. Test: `test_the_compiled_abel_plana_gives_the_same_bits_from_threads`.
5. **The reference switch in worker processes**: `shipped.main` and the slow test map over a process pool. Expected: each worker computes mpmath's bits, since `cache.reference` sets the switch inside the worker. Test: `test_reference_computes_the_moments_in_mpmath` in one process; the slow shipped test across processes.

---

### Task 1: `abel_plana` in C

**Files:**
- Create: `src/openconv/_core/moments.pyx`, `src/openconv/_core/moments.pyi`
- Modify: `setup.py` (libraries of the moments module)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Produces: `openconv._core.moments.abel_plana(parts: Sequence[tuple[Fraction | int, Fraction | int, int, Fraction | int]], a: Fraction | int, alpha: Fraction | int, logs: int, origin: Fraction | int, s: int, sgn: int, prec: int, degrees: int) -> list[tuple[int, int]]`, 20 pairs (mantissa, exponent) of the moments rounded to `prec` bits; each part is (d, e, logs, unit) of a far factor as `routes.far_product` takes them. Constants `MAX_PREC = 2048`, `MAX_PARTS = 256`, `MAX_DEGREES = 16`, `MAX_LOGS = 64`, `MAX_NODE_SETS = 16`.

- [ ] **Step 1: Write the failing tests**

In `tests/weights/test_routes.py`, a helper `compiled(parts, a, alpha, logs, origin, s, sgn)` that calls `moments.abel_plana(..., CTX.prec, routes.TANH_SINH.guess_degree(CTX.prec) + 2)` and maps the pairs through `CTX.mpf`, and a helper `reference(parts, a, alpha, logs, origin, s, sgn)` that returns `abel_plana(far_product([(d, Factor(e, logs=lg, unit=u)) for d, e, lg, u in parts], sgn), a, alpha, logs, origin, s)`.

`test_the_compiled_abel_plana_matches_mpmath`, parametrized with ids, each asserting `worst(compiled(...), reference(...)) < 2.0 ** (10 - CTX.prec)`:

| id | parts | a | alpha | logs | origin | s | sgn |
|---|---|---|---|---|---|---|---|
| no parts | `[]` | 1/2 | 5/4 | 2 | 0 | 1 | 1 |
| one far factor | `[(40, -7/10, 0, 1)]` | 1/3 | -3/10 | 0 | 0 | 1 | 1 |
| logs | `[(35, 1/2, 1, 1), (50, -1/2, 0, 1)]` | 7/10 | 1/2 | 1 | 3/10 | 1 | 1 |
| alpha -1, s -1 | `[(31, 2, 2, 1/2)]` | 1 | -1 | 0 | 5/2 | -1 | -1 |
| alpha -1 with a log | `[(3, -1/2, 0, 1)]` | 1/2 | -1 | 1 | 0 | 1 | 1 |
| near branch point | `[(1/2, -1/2, 0, 1)]` | 1 | 0 | 0 | 0 | 1 | 1 |
| large exponents | `[(2, -2, 0, 1)]` | 1/2 | 3 | 0 | 7 | 1 | 1 |

and the row "80 digits": the "logs" row under `CTX.workdps(80)` (the precision read inside it).

`test_the_compiled_abel_plana_gives_the_same_bits_from_threads`: the "logs" row at the precisions 136, 170, 203 and 236 bits, each twice, from a `ThreadPoolExecutor(4)`; every result equals, pair for pair, the result of a call in the main thread at that precision.

`test_the_compiled_abel_plana_rejects_inputs_outside_its_rule`, parametrized, each `pytest.raises(ValueError)` on the "one far factor" row with one change: `alpha=-3/2`; `a=0`; a part with `d=0`; a part with `unit=0`; `prec=moments.MAX_PREC + 1`; `moments.MAX_PARTS + 1` parts; `degrees=0`; `degrees=moments.MAX_DEGREES + 1`; `logs=-1`; `logs=moments.MAX_LOGS + 1`; `s=0`; `sgn=2`.

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k compiled`
Expected: FAIL with `ModuleNotFoundError: No module named 'openconv._core.moments'`.

- [ ] **Step 3: Write `moments.pyx` and `moments.pyi`, and link FLINT in `setup.py`**

`setup.py`: `libraries=["flint", "mpfr", "gmp"] if pyx.stem == "moments" else ["mpfr", "gmp"]`.

The module declares the FLINT functions it uses (`flint/arb.h`, `flint/acb.h`, `flint/fmpz.h`, `flint/arf.h`) with `cdef extern ... nogil`. Its algorithm, at the working precision `p = prec + 20` unless stated:

- **Inputs.** Each number goes through `Fraction`; its numerator and denominator reach `fmpz` by their decimal strings, and the quotient is taken at `p`. `logunit_j = log(unit_j)`. The checks of Step 1 run first, before any allocation.
- **Nodes.** A `cdef class` holding, per degree 1 to `degrees`, the nodes $x \ge 0$ and weights of `calc_nodes`: at `prec + 40` bits, `t0 = 2^-degree`, the node $(0, \pi/2)$ and `h = t0` at degree 1, else `h = 2 t0`; `a = pi/4 exp(t0)`, `b = pi/4 / exp(t0)`, then up to `20 * 2^degree + 1` times `c = exp(a - b)`, `x = (c - 1/c) / (c + 1/c)`, `w = (a + b) / ((c + 1/c) / 2)^2`, stopping before a node with $|x - 1| \le 2^{-\text{prec} - 10}$ (compared with `arf_cmp`, never as doubles), `a *= exp(h)`, `b /= exp(h)`. Midpoints kept, rounded to `p`. The quadrature takes $\pm x$ of each node. A dict keyed by `(degrees, prec)` holds the sets, under a `threading.Lock`, at most `MAX_NODE_SETS`, the oldest dropped.
- **`quad(f, points)`**, as `routes.quad`: per interval, `half` and `mid`; per degree, `raw[l] += w y_l` and `mass[l] += |w y_l|` over the nodes $\pm x$ at `mid + half x`; `step = half 2^-degree`; the results of each degree kept; past degree 2, stop once every `l` passes `converged`. The sum over the intervals of the last results, rounded to `prec`.
- **`converged`**, as `routes.converged` with `eps = 2^(1 - p)` and `size = step mass[l]`: true where `d1 <= eps size`; false where `d2 == 0`; else `e1`, `e2` are `log10(d1 / size)` and `log10(d2 / size)` taken in Arb and then as doubles (a quotient as a double underflows past $2^{-1074}$), and the test `min(0, max(e1^2 / e2, 2 e1)) <= log10(eps)`.
- **`G(x)`**, real $x > 0$ or $x = 0$: `sgn` times, over the parts, `exp(e_j log(x + d_j)) (log(x + d_j) - logunit_j)^logs_j`.
- **The tail** at $t > 0$, in `acb`: $x = a + i t$; `L = alpha log(x) + sum_j e_j log(x + d_j)` (principal logs); `P = log(x)^logs prod_j (log(x + d_j) - logunit_j)^logs_j`; `r` the midpoint of $2 \pi t$; subtract `r` from the real part of `L`; `y = sgn exp(L) P / (-expm1(-r))`; `out[l] = Im(y z^l)` with `z = origin + s x`. One complex exp per node, finite for every $t$ (spec 8.25).
- **The far tail** at $u \in (0, 1]$: `64 / u^2` times the tail at `64 / u`.
- **The head.** For $\alpha > -1$: `q = 1 / (1 + alpha)`, over $[0, a^{1/q}]$ the integrand `(origin + s X)^l q (q log v)^logs G(X)`, `X = exp(q log v)`. For $\alpha = -1$: `lead[l] = origin^l G(0)` (`origin^0 = 1`); over $[0, a]$ the integrand `log(x)^logs ((origin + s x)^l G(x) - lead[l]) / x`; then `head[l] += lead[l] log(a)^(logs + 1) / (logs + 1)`.
- **The result.** `near = quad(tail, [0, *TAIL])` with `TAIL` the octaves $2^{-2}$ to $2^6$; `far = quad(far tail, [0, 1])`; `ends[l] = (origin + s a)^l a^alpha log(a)^logs G(a)`; each rounded to `prec`, then `ends / 2 - 2 (near + far) - head` at `prec`. The midpoints as `arf_get_fmpz_2exp` pairs, converted to Python ints.

The GIL is held for the inputs, the node sets and the outputs, and released around the three quadratures. The `.pyi` names the constants and `abel_plana`. Directives as in `lattice.pyx`, with `# cython: freethreading_compatible=True` from `setup.py`.

- [ ] **Step 4: Build and run the tests**

Run the rebuild, then: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py -k compiled`
Expected: PASS.

- [ ] **Step 5: Revert check**

Replace the midpoint of $2 \pi t$ in the tail by the ball itself, and `-expm1(-r)` with `exp(L)` taken before the subtraction (the form that loses its midpoint) for one run. Expected: the row "large exponents" or another row fails, or every row passes with the far tail at 0; record which. Then drop `lead[l] log(a)^(logs + 1) / (logs + 1)` for one run. Expected: both $\alpha = -1$ rows fail. Restore and rebuild.

- [ ] **Step 6: Commit**

```bash
git add setup.py src/openconv/_core/moments.pyx src/openconv/_core/moments.pyi tests/weights/test_routes.py
git commit -m "perf: compute the sums of Abel-Plana in C on Arb"
```

### Task 2: The moments take the C path

**Files:**
- Modify: `src/openconv/weights/routes.py` (`COMPILED`, `reference`, `plana`, `side`), `src/openconv/weights/cache.py` (`reference`), `src/openconv/weights/shipped.py` (`main`), `.github/workflows/ci.yml` (the PURE step)
- Test: `tests/weights/test_routes.py`, `tests/weights/test_cache.py`, `tests/weights/test_shipped.py`, `tests/test_package.py`

**Interfaces:**
- Consumes: `moments.abel_plana` and `moments.MAX_PREC` from Task 1.
- Produces: `routes.COMPILED: bool`, `os.environ.get("OPENCONV_PURE") != "1"` at import; `routes.reference() -> contextlib.AbstractContextManager[None]`, which holds `LOCK` and turns `COMPILED` off while it lasts; `routes.plana(far: Sequence[tuple[Fraction, Factor]], sgn: int, a: Fraction, alpha: Fraction, logs: int, origin: Fraction = Fraction(0), s: int = 1) -> list[Mp]`; `cache.reference(problem: Problem) -> list[str]`, `work(problem)` under `routes.reference()`.

- [ ] **Step 1: Write the failing tests**

`tests/weights/test_routes.py`, skipped where `OPENCONV_PURE` is `"1"`: `test_the_moments_of_a_far_point_come_from_c_within_its_tolerance`. `problem = FAMILIES["logs"](5, HALF)`; `got = compute(problem)`; with `monkeypatch.setattr(routes, "COMPILED", False)`, `want = compute(problem)`. Assert `got != want` and `worst(got, want) < 2.0 ** (10 - CTX.prec)`.

`tests/weights/test_cache.py`: `test_reference_computes_the_moments_in_mpmath`. The same problem; `before = routes.COMPILED`; with `routes.COMPILED` patched to False, `want = cache.work(problem)`; after `monkeypatch.undo()`, assert `cache.reference(problem) == want` and `routes.COMPILED == before`.

`tests/test_package.py`: `test_moments_are_compiled_unless_pure`: `routes.COMPILED` is `os.environ.get("OPENCONV_PURE") != "1"`.

- [ ] **Step 2: Run them to see them fail**

Run: `OPENCONV_TEST_CACHE=$SP/m7e1/cache PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/weights/test_routes.py tests/weights/test_cache.py tests/test_package.py -k "far_point_come or reference_computes or compiled_unless_pure"`
Expected: FAIL: `routes` has no `COMPILED`, `cache` no `reference`.

- [ ] **Step 3: Write the switch and the wrapper**

`routes.py`: `COMPILED` from the environment (not `stored.PURE`, which imports `cache` and closes a cycle); `reference()` a `contextlib.contextmanager` that takes `LOCK`, sets the global off and restores it in `finally`; `plana` returns `abel_plana(far_product(far, sgn), a, alpha, logs, origin, s)` where `COMPILED` is off or `CTX.prec > moments.MAX_PREC`, else `moments.abel_plana([(d, f.alpha, f.logs, f.unit) for d, f in far], a, alpha, logs, origin, s, sgn, CTX.prec, TANH_SINH.guess_degree(CTX.prec) + 2)` through `CTX.mpf`. Both calls of `abel_plana` in `side` become `plana`. `cache.reference(problem)` runs `work` under `routes.reference()`. `shipped.main` maps `cache.reference`; so does `test_the_shipped_moments_are_those_computed_afresh`. The PURE step of `ci.yml` adds `tests/test_package.py::test_moments_are_compiled_unless_pure`.

- [ ] **Step 4: Run them to see them pass**

Run: the command of Step 2.
Expected: PASS.

- [ ] **Step 5: Revert check**

Drop `routes.reference()` from `cache.reference` for one run. Expected: `test_reference_computes_the_moments_in_mpmath` fails at its assert. Restore.

- [ ] **Step 6: Run the weights tests**

Run: `OPENCONV_TEST_CACHE=$SP/m7e1/cache PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/weights tests/test_package.py`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/openconv/weights/routes.py src/openconv/weights/cache.py src/openconv/weights/shipped.py .github/workflows/ci.yml tests/weights/test_routes.py tests/weights/test_cache.py tests/weights/test_shipped.py tests/test_package.py
git commit -m "perf: take the moments of Abel-Plana from C, the shipped ones from mpmath"
```

### Task 3: Builds, timing and docs

**Files:**
- Create: `ci/build-flint.sh`
- Modify: `pyproject.toml` (`[tool.cibuildwheel.linux]`, `[tool.cibuildwheel.macos]`), `.github/workflows/ci.yml`, `slow.yml`, `publish.yml`, `docs.yml`, `README.md`, `docs/getting-started.md`, `docs/reference/changelog.md`, `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 8.25, 9)

- [ ] **Step 1: The wheel build script**

`ci/build-flint.sh PREFIX` (bash, `set -euo pipefail`): downloads, unless `$TARBALLS` names a folder that holds them, `https://ftp.gnu.org/gnu/gmp/gmp-6.3.0.tar.xz`, `https://ftp.gnu.org/gnu/mpfr/mpfr-4.2.2.tar.xz` and `https://github.com/flintlib/flint/releases/download/v3.6.0/flint-3.6.0.tar.gz`; checks them with `sha256sum -c` against

```
a3c2b80201b89e68616f4ad30bc66aee4927c3ce50e33929ca819d5c43538898  gmp-6.3.0.tar.xz
b67ba0383ef7e8a8563734e2e889ef5ec3c3b898a01d00fa0a6869ad81c6ce01  mpfr-4.2.2.tar.xz
b95e2c7792f5eea4a1c8d2d42c4098434756832e57a094b295eb5dfdc9b4c36b  flint-3.6.0.tar.gz
```

and builds each into `PREFIX` with `./configure --prefix=PREFIX --disable-static` (MPFR and FLINT `--with-gmp=PREFIX`, FLINT `--with-mpfr=PREFIX`), `make -j"$(nproc)"`, `make install`. `pyproject.toml`: Linux `before-all = "dnf install -y m4 && bash {project}/ci/build-flint.sh /usr/local"` with `environment = { CPATH = "/usr/local/include", LIBRARY_PATH = "/usr/local/lib", LD_LIBRARY_PATH = "/usr/local/lib" }`; macOS `brew install gmp mpfr flint`.

- [ ] **Step 2: Run the script and the module on FLINT 3.6**

Run: `TARBALLS=$SP/m7e/tarballs $P4 bash ci/build-flint.sh $SP/m7e1/prefix`, then a second `.venv` of the worktree built with `CPATH=$SP/m7e1/prefix/include LIBRARY_PATH=$SP/m7e1/prefix/lib LDFLAGS=-Wl,-rpath,$SP/m7e1/prefix/lib`, and in it the tests of Task 1.
Expected: the libraries install, and the tests pass on FLINT 3.6.0.

- [ ] **Step 3: CI and the install docs**

Every `apt-get install` line of the four workflows adds `libflint-dev`; every `brew install gmp mpfr` adds `flint`. `README.md` and `docs/getting-started.md` name FLINT 3.0 or later beside GMP and MPFR: `libflint-dev` on Debian 13 and Ubuntu 24.04, `flint-devel` on Fedora, `brew install gmp mpfr flint`.

- [ ] **Step 4: Time cold plans**

On a quiet machine (no load above 2 from other jobs), each with an empty `OPENCONV_CACHE_DIR`, $n = 200$: the `riesz`, `log`, `sinh` and `abel` cases of `$SP/m7e/routes.py` on the main tree (`98d8619`) and on the branch. Record the cold plan and the time in `abel_plana` (or `plana`).
Expected: `riesz` and `log` at least 10 times faster in `abel_plana`; `sinh` and `abel` unchanged.

- [ ] **Step 5: Write the docs**

Section 8.25: the table of Step 4 and the FLINT 3.6 run of Step 2. Section 9: M7e1, the quadratures of Abel-Plana in C (Section 8.25). Changelog, symptom first: cold plans of kernels whose moments take Abel-Plana (`riesz`, `logarithmic`, and others with points a few steps away) take the new times; a build from the sdist needs FLINT 3.0 or later.

- [ ] **Step 6: Check and run the suite**

Run: ty, `uv run ruff check . && uv run ruff format --check .`, `uv run mkdocs build --strict -d $SP/m7e1/site`, and the default suite with `OPENCONV_TEST_CACHE=$SP/m7e1/cache PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4`.
Expected: clean, and the suite passes.

- [ ] **Step 7: Commit**

```bash
git add ci pyproject.toml .github README.md docs
git commit -m "build: build FLINT for the wheels; record the sums of Abel-Plana in C"
```
