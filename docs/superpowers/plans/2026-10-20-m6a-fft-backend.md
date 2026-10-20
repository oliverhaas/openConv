# M6a: The FFT Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The FFT backend of spec Section 11, a comparison for Toeplitz sums that `"auto"` never takes, with its line in `summary()`, and how-to example 5 of Section 15, on the backends and their timing. This is the first part of milestone M6 (Section 17), which this plan splits into M6a to M6d.

**Architecture:** Task 1 adds `src/openconv/backends/fft.py`. `FFT(points)` takes the Toeplitz form that the planner already builds for the FMM (`Points.toeplitz`), and `apply(f)` computes $T f$ as one circular convolution with `scipy.fft`, at the length `next_fast_len(m + n - 1)`, plus a sparse matrix that takes off the terms of the pairs that sites leave out. On a Log grid the factor of the targets holds $y^{q+1}$, so the FFT moves that power into the terms (the tilt); `trapezoid.toeplitz_power(kernel, grid)` gives the power, and the new field `Toeplitz.power` carries it. Task 2 lets plans take `backend="fft"`: `backends.choose` returns `FFT(points)`, `Conv` checks for a Toeplitz form before the weights, and `summary()` gives the length of the FFT and what its error scales with. Task 3 adds `examples/example105_backends.py` with its docs page. Task 4 measures the FFT and amends the spec.

**Tech Stack:** Python 3.14, NumPy, SciPy (`fft.rfft`, `fft.irfft`, `fft.next_fast_len`, `sparse.csr_array`, `special.erf`), matplotlib (Task 3), pytest, ruff, ty, MkDocs.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 11, 13, 14, 15 and 17.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of `7b21a11` with Python 3.14.8, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1, matplotlib 3.11.2 and MkDocs 1.6.1, and the Expected lines come from that run. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed at the commits of Tasks 1 to 4, the pre-commit hooks of M1 changed no file at any commit, and the checks of the commit guard (Global Constraints) passed on the whole branch. Tests and scripts run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`). They run in a systemd scope with `MemoryMax=4G` (`6G` for `-m ""`), so that a run that grows past it is killed and leaves the rest of the machine alone, under `choom -n 1000`, so that the kernel kills that run first when the machine runs short of memory, and under `timeout`. Look at `free -h` before a long run: other sessions share the 31 GB. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty cache folder of its own (`tests/conftest.py`), while the shipped moments still come from the package.

**Terms.**
- Toeplitz form: `Toeplitz(core, left, right, offsets, power)` in `openconv.backends`, the terms of a plan as `left[i] core((j - first - i - theta) h) right[j]`, that is $\ell_i\, c(t_j - s_i)\, \rho_j$ of Section 11, with $\rho_j = h\, S(r_j)$ and zero where the weight is zero. The planner builds it for difference kernels on Uniform grids and for homogeneous kernels on Log grids, where the terms are the same at every output; `Points.layout` holds `first`, `h` and `theta`.
- Lag: $i - j$ for the output $i$ and the node $j$, from $-(n - 1)$ to $m - 1$ for $m$ outputs and $n$ nodes. The FFT takes the core once at every lag.
- The tilt: on a Log grid $\ell_i = y_i^{q+1}/R(y_i)$ for a kernel homogeneous of degree $q$, so $c$ grows with the lag. The FFT multiplies $\ell_i$ by $e^{-(q+1)h(i - i_0)}$, $\rho_j$ by $e^{(q+1)h(j - i_0)}$ and $c$ at the lag $i - j$ by $e^{(q+1)h(i - j)}$, with $i_0 = (n - 1)/2$, so each term stays the same and $\ell_i$ becomes $1/R(y_i)$ times a constant. `Toeplitz.power` is $q + 1$ there and 0 on a Uniform grid.
- Exact sums: `Reference(points, f).exact` in `tests/test_fmm.py`, the compensated sum of the float64 terms that a backend keeps (criterion 4).
- $u$: the machine epsilon, $2.2 \times 10^{-16}$ (`MACHINE` in the tests).

## Global Constraints

- FFT (Section 11): "**FFT.** It applies only to Toeplitz cases: difference kernels on Uniform and homogeneous kernels on Log. It uses `scipy.fft` and is never chosen by `"auto"`. `summary()` states that its error scales with the largest output. The timing how-to uses it to plot the per-output error against the FMM." Tasks 1 and 2 add it, and Task 3 plots its error against the dense and FMM backends (Spec changes for review, items 1, 2 and 4).
- Backends (Section 11): "The FFT does not meet it, which is why it is only a comparison." The FFT meets no per-output bound like criterion 4; its error scales with the largest output, and `summary()` says so (item 3).
- Inputs (Section 13): "the backend name, and `"fft"` only for Toeplitz cases." Task 2 checks for a Toeplitz form before the weights, and the FFT raises where the terms are not the same at every output (item 2).
- Summary (Section 13): "the backend and its parameters: $p$, levels, shared or per-pair operators, and the far pairs that take rates of their own (Section 11);" Task 2 adds the length of the FFT and what its error scales with (item 3).
- Testing (Section 14): "backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against dense, per output;" Task 1 tests the FFT against the exact sums, since it misses them by less than it differs from the dense backend (item 1); Task 2 compares it with the dense backend on the full line of parity, as the FMM test of parity does.
- How-to examples (Section 15): "backends and timing, with the FFT comparison plotting the per-output error;" Task 3 adds `example105_backends` (item 4).
- Layout (Section 15): "The hundreds of NNN give the kind (M5a): 0NN for the kernel examples, with NN the kernel's number in the catalogue of Section 6.5 and `name` its constructor, 1NN for the how-to examples and 2NN for the chain examples, numbered in the order of their lists above." Backends and timing is the fifth how-to, so its number is 105.
- Examples (Section 14): "The default run executes every example with the Agg backend, and checks that it saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that a kernel example transforms the kernel it is named after, that every built-in has its example, and that the docs page of each embeds it." Example 105 passes these checks with the error of the FMM.
- Milestones (Section 17): the table row of M6, "how-to examples, the FFT comparison backend and its example, the docs site, the changelog, wheels, the release". Task 4 splits M6 into M6a to M6d (item 5).
- Limits (Section 13): "Grids and kernels check their own parameters when they are made, and every count has an upper limit". M6a adds no count: the length of the FFT follows from the grid, whose size has its limit.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error, and the slow workflow runs `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only.
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, the `git add` and the lint before the commit included, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, docstrings of more than 3 non-blank lines, and in prose, outside inline code, words such as `should`, `may`, `ensure`, `once the`, `currently` and `appropriate`; the code and the prose of this plan pass it. Where a commit adds tests or module-level helpers, it can hold the new tree once with a note that lists them: commit the same tree again, which passes.
- Git: the branch `m6a-fft-backend` from an up-to-date master, with one commit per task and no attribution lines in commit messages. No task pushes, publishes or starts a workflow: GitHub Actions bills this private repository's minutes and has refused to run since 2026-10-09 for billing, and the release is the author's (Section 17, M6d). The version stays `0.1.0.dev0`. Prose and comments use no en or em dashes.

## Review Focus

1. **Homogeneous kernels on Log grids.** There $\ell_i$ holds $y_i^{q+1}$, so the convolution that the FFT computes grows like $y^{-(q+1)}$ toward the small outputs, and its rounding error, times $\ell_i$, swamps the outputs at large $y$. The FFT must move $y^{q+1}$ into the terms, and raise where the factors leave the floats. Pinned in Task 1, Step 1, by `test_the_fft_errs_by_the_largest_output_on_the_built_ins`, whose Abel, Cormack and Erdélyi-Kober kernels lie on Log grids with $q + 1 > 0$, and `test_the_fft_rejects_a_factor_y_to_a_power_that_leaves_the_floats`, and in Step 10, where the tilt is left out and 5 tests fail.
2. **A kernel that is not finite at pairs that sites leave out.** Kernels such as $\log \lvert r - y \rvert$ are infinite at $r = y$, where at $\theta = 0$ the sites leave the pairs out. The FFT must take the core as zero there, and raise `NotFiniteError` at the pair that the dense backend names where the sum keeps such a term, or a source factor that is not finite. Pinned in Task 1, Step 1, by `test_the_fft_raises_at_the_same_pair_as_dense`, and in Steps 13 and 14, where the FFT checks only the weights or never checks the factors.
3. **A pair that two sites leave out.** `left_out` can list a pair twice, and the dense backend leaves it out once. Pinned in Task 1, Step 1, by `test_the_fft_leaves_out_pairs_like_dense`, which lists 25 pairs twice, and in Step 12, where the FFT takes them off twice.
4. **Parity.** On the full line of a Uniform grid the nodes are the $2n - 1$ or $2n$ mirrored nodes, and the outputs start at node `first` = $n - 1$ or $n$ of them. The FFT must take the lags from the layout. Pinned in Task 2, Step 1, by `test_the_fft_sums_the_full_line_like_the_dense_backend`, and in Step 10, where the FFT leaves out `first` and the test fails.
5. **A plan that the FFT cannot take.** The weights of a plan can take minutes, so `backend="fft"` on a kernel or grid without a Toeplitz form must raise before them, and with a result form that has limit rows after them, with a message that names the cause. Pinned in Task 2, Step 1, by the cases `backend-fft-toeplitz` and `backend-fft-same-terms` of `test_conv_rejects`, and in Step 9, where `Conv` leaves out the early check and the test fails.

## Spec changes for review

Task 4 puts these changes into the spec, as blocks you can read there. The first five need your decision. I recommend accepting each of them; each names the alternative.

1. **The FFT and its tests** (Sections 11 and 14). $T$ is one circular convolution of $c$ at every lag with $\rho_j f_j$, at the length that `scipy.fft.next_fast_len` gives for $m + n - 1$. The pairs that sites leave out come off as a sparse matrix, terms outside the support are zero, and a term that is not finite raises `NotFiniteError` at the pair that the dense backend names. On the 13 built-ins of the FMM tests with a Toeplitz form, at $N = 3000$ with the result form $R = y + 4$, the error of each output is at most $7.8u$ times the largest $\lvert g \rvert$, divided by $\lvert R \rvert$ at the output, while the FFT and the dense backend differ by up to $26u$ of the largest output. So the tests take the exact sums, with a bound of $100u$. The alternative tests against the dense backend, as the spec said, with a bound that the dense backend sets.
2. **The checks of a plan** (Sections 11 and 13). `Conv` raises `ValueError` before the weights where the kernel and grid have no Toeplitz form, and the FFT raises `ValueError` where the terms are not the same at every output: limit rows of the result form, singular curves that move with the output, and $\ell_i$ that is not finite. The alternative raises only after the weights, which can take minutes.
3. **The tilt and the summary** (Sections 11 and 13). The FFT moves $y^{q+1}$ into the terms (Terms), through logarithms, so that no factor overflows where a term is small, and raises `ValueError` where the factors leave the floats, naming the dense and FMM backends. Without it the Abel, Cormack and Erdélyi-Kober kernels on their Log grids miss the bound of $100u$. `summary()` gives the length of the FFT and its memory, and says that its error scales with the largest output, and under a result form with the largest output times $R$, divided by $R$ at the output. The alternative keeps $y^{q+1}$ in $\ell_i$, where those three kernels miss by up to $3.1 \times 10^9 u$ in the same units.
4. **How-to example 5** (Section 15). `examples/example105_backends.py` plans the Gaussian of example 1 on Uniform grids from 0 to 8 with 257 to 4097 points on each backend, plots the time to plan and to execute, and the error of each backend at every output of the largest grid, divided by the result. The dense and FMM backends miss each output by less than $10^{-14}$ of it, and the FFT misses the outputs near $y = 8$, which are down to $3 \times 10^{-19}$, by up to about 200 times their size. The example took 5 s in Task 3, Step 4, and the spec says under 10 s. The alternative plots the error against the FMM alone, as the spec said, which hides the error of the FMM itself.
5. **The parts of M6** (Section 17). M6a, the FFT backend and how-to example 5; M6b, the other how-to examples; M6c, the pages of the docs, with the math page from the notes, the API reference, the changelog and the README; M6d, the wheels and the sdist, ready for the release, which the author publishes. The alternative keeps M6 as one milestone with one plan.
6. **Descriptive changes** carry the items above into the spec: Section 11, FFT, in two paragraphs; Section 13, the inputs and the summary; Section 14, the backends and the diagnostics; Section 15, the how-to examples; Section 17, the parts of M6.

---

### Task 1: The FFT backend

**Files:**
- Create: `src/openconv/backends/fft.py`
- Modify: `src/openconv/backends/__init__.py` (`Toeplitz.power`)
- Modify: `src/openconv/trapezoid.py` (`Sites.toeplitz`; new `toeplitz_power`)
- Modify: `src/openconv/backends/fmm.py` (`_outer` becomes `outer`)
- Modify: `tests/test_fmm.py` (the helper `left_out_twice`, six new tests)
- Add to git: `docs/superpowers/plans/2026-10-20-m6a-fft-backend.md`

**Interfaces:**
- Consumes, from M1 to M5e:
  - in `openconv.backends`: `Points(targets, sources, weights, kernel, left_out, scale, curves, layout, toeplitz, support)`, `Layout(t0, h, theta, first)` and `Toeplitz(core, left, right, offsets)`;
  - in `openconv.backends.dense`: `Dense(points)` with `apply(f)`, and `NotFiniteError`, with the fields `target` and `source`;
  - in `openconv.backends.fmm`: `_outer(left, right, points) -> Pair | None`, the first pair the sum keeps where the factor of its target or of its source is not finite;
  - in `openconv.kernels.terms`: `inside(support, y, r)`, true where $(y, r)$ lies in the support;
  - in `openconv.trapezoid`: `Sites.toeplitz(weights, curves) -> Toeplitz | None`, `MAX_EXP`, `difference_core` and `homogeneous_core`;
  - in `tests/test_fmm.py`: `BUILT_INS`, `rule(kernel, grid, theta)`, `Reference(points, f)` with `exact`, `data(n, seed)`, `MACHINE`, `N`, `LOG`, `NONE`, `one_sided(kind)`, `bad(case)`, `reciprocal`, `pole` and `gauss(width)`.
- Produces: in `openconv.backends.fft`, `FFT(points)` with `apply(f)` and the fields `length` and `flat`, the messages `TOEPLITZ` and `SAME`, and `tilted(x, a)`; the field `Toeplitz.power: float = 0.0`; `openconv.trapezoid.toeplitz_power(kernel, grid) -> float | None`; `openconv.backends.fmm.outer`, without the underscore, since `fft.py` imports it.

**Decisions.**
- The sum (Spec changes for review, item 1). `apply` computes $\ell_i \sum_j c_{i - j}\, \rho_j f_j$ with `rfft` and `irfft` at the length $L$ that `next_fast_len(m + n - 1, real=True)` gives, with $c$ at the lag $i - j$ at the index $(i - j) \bmod L$: the lags run from $-(n - 1)$ to $m - 1$, so no term wraps around. The pairs that sites leave out come off as a sparse matrix of $-c$ at those pairs, after `np.unique`, since two sites can list the same pair. The core is zero where `inside` puts the lag outside the support, whatever the kernel gives there. Complex data go through one real FFT as two columns, the real and the imaginary parts.
- Terms that are not finite. Where the core is infinite or nan at a lag, as $\log \lvert u \rvert$ at $u = 0$, the FFT looks for the first pair at that lag that the sum keeps: weight not zero, and not left out. With `outer`, the first kept pair where a factor is not finite, it raises `NotFiniteError` at the smallest of these pairs, the pair that the dense backend names. Else the core is zero there.
- The tilt (item 3). On a Log grid the FFT multiplies `left`, `right` and the core by the factors of Terms, with `tilted(x, a)`, which takes $\operatorname{sign}(x)\, e^{\log \lvert x \rvert + a}$, so that $e^a$ does not overflow alone where $x$ is small. Where a factor is still not finite, it raises `ValueError` and names the dense and FMM backends. On a Uniform grid `power` is 0 and the FFT takes the form as it is.
- The power. `toeplitz_power(kernel, grid)` takes the conditions out of `Sites.toeplitz`: 0 for a difference kernel on a Uniform grid, $q + 1$ for a kernel homogeneous of degree $q$ on a Log grid with $(n + 1) h$ below `MAX_EXP`, and None otherwise. Task 2 calls it before the weights, so the plan and the backend take the same rule.
- `flat` is true where the result form is 1 at every output; Task 2's line in `summary()` reads it.
- The tests live in `tests/test_fmm.py`, next to the FMM tests whose helpers they share. `assert_fft_close` holds each output within $100u$ of the largest output times $\lvert R \rvert$, divided by $\lvert R \rvert$ at the output, under the result form $R = y + 4$ of `rule`. The exact sums are the reference, since the FFT misses them by at most $7.8u$ in these units, while it differs from the dense backend by up to $26u$ of the largest output (Task 4, Step 1). `TOEPLITZ_BUILT_INS` leaves out the two cases on Sinh grids, which have no Toeplitz form. `left_out_twice()` holds the points of the FMM test of the pairs listed twice, so that the FFT test takes the same points.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-20-m6a-fft-backend.md` only; then the last commit `7b21a11 fix(sampled): split only where the fit holds at the order of the plan, and keep the absorbers next to data factors` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m6a-fft-backend`
Expected: `Switched to a new branch 'm6a-fft-backend'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-20-m6a-fft-backend.md
git commit -q -m "docs: add the M6a plan (the FFT backend)"
git log --oneline -1
```
Expected: the commit hooks pass or skip, and the new commit `docs: add the M6a plan (the FFT backend)`.

- [ ] **Step 3: Write the failing tests**

In `tests/test_fmm.py`, replace:
```python
"""The FMM backend (spec Section 11): far and near pairs of boxes, and the sum against the dense backend."""
```
with:
```python
"""The FMM and FFT backends (spec Section 11): far and near pairs of boxes, and the sums against the dense backend and
exact sums."""
```

In `tests/test_fmm.py`, replace:
```python
import weakref
```
with:
```python
import weakref
from dataclasses import replace
```

In `tests/test_fmm.py`, replace:
```python
from openconv.backends.dense import Dense, NotFiniteError, terms
```
with:
```python
from openconv.backends.dense import Dense, NotFiniteError, terms
from openconv.backends.fft import FFT
```

In `tests/test_fmm.py`, replace:
```python
def test_a_toeplitz_form_leaves_out_pairs_like_dense():
```
with:
```python
def left_out_twice():
```

In `tests/test_fmm.py`, replace:
```python
    points = Points(i * h, i * h, weights, pole, left_out, layout=Layout(0.0, h, 0.0), toeplitz=z)
    assert_close(points, FMM(points, EPS), data(n))
```
with:
```python
    return Points(i * h, i * h, weights, pole, left_out, layout=Layout(0.0, h, 0.0), toeplitz=z)


def test_a_toeplitz_form_leaves_out_pairs_like_dense():
    points = left_out_twice()
    assert_close(points, FMM(points, EPS), data(3000))
```

In `tests/test_fmm.py`, replace:
```python
    assert time.perf_counter() - start < 30
```
with:
```python
    assert time.perf_counter() - start < 30


def assert_fft_close(points, f, got):
    """Within 100 u of the largest output times R, divided by R at the output, under a result form R (spec 11)."""
    exact = Reference(points, f).exact
    scale = np.ones((len(exact), 1)) if points.scale is None else np.abs(points.scale)[:, None]
    assert np.all(np.abs(got - exact) <= 100 * MACHINE * scale * (np.abs(exact) / scale).max(axis=0))


TOEPLITZ_BUILT_INS = {name: case for name, case in BUILT_INS.items() if not name.endswith("sinh")}


@pytest.mark.parametrize(("kernel", "grid", "theta"), TOEPLITZ_BUILT_INS.values(), ids=TOEPLITZ_BUILT_INS.keys())
def test_the_fft_errs_by_the_largest_output_on_the_built_ins(kernel, grid, theta):
    """On Log grids the core of a homogeneous kernel grows with the lag: the FFT moves y^(q + 1) into the terms."""
    points = rule(kernel, grid, theta)
    f = data(N)
    assert_fft_close(points, f, FFT(points).apply(f))


def test_the_fft_leaves_out_pairs_like_dense():
    points = left_out_twice()
    f = data(3000)
    assert_fft_close(points, f, FFT(points).apply(f))


def test_the_fft_zeroes_terms_outside_the_support_whatever_the_kernel_gives_there():
    points = one_sided("toeplitz")
    f = data(3000)
    assert_fft_close(points, f, FFT(points).apply(f))


def test_the_fft_takes_complex_data_and_columns():
    points = rule(builtin.abel(), LOG, 0.25)
    fft = FFT(points)
    f = data(N) + 1j * data(N, seed=1)
    got = fft.apply(f)
    assert got.shape == (len(points.targets), 9)
    assert fft.apply(f[:, 0]).shape == (len(points.targets),)
    for part, value in ((f.real, got.real), (f.imag, got.imag)):
        assert_fft_close(points, part, value)


@pytest.mark.parametrize("core", [reciprocal, np.cos], ids=["core", "source-factor"])
def test_the_fft_raises_at_the_same_pair_as_dense(core):
    """1 / u is infinite on the diagonal, left out at node 0 only, and the factor of source 7 is infinite, left out at
    target 0: the first pair the sum keeps is (1, 1) with 1 / u and (1, 7) with cos."""
    points = bad("toeplitz")
    right = points.toeplitz.right.copy()
    right[7] = np.inf
    z = replace(points.toeplitz, core=core, right=right)
    points = replace(points, left_out=(np.array([0, 0]), np.array([0, 7])), toeplitz=z)
    with pytest.raises(NotFiniteError) as dense:
        Dense(points)
    with pytest.raises(NotFiniteError) as fft:
        FFT(points)
    assert (fft.value.target, fft.value.source) == (dense.value.target, dense.value.source)


def test_the_fft_rejects_a_factor_y_to_a_power_that_leaves_the_floats():
    """y^3 moves into the terms as e^(3 (j - 299.5)) on 600 steps of h = 1, which overflows 237 steps from the middle."""
    n = 600
    i = np.arange(n, dtype=float)
    z = Toeplitz(np.cos, np.ones(n), np.ones(n), (), power=3.0)
    points = Points(i, i, np.ones(n), gauss(0.3), NONE, layout=Layout(0.0, 1.0, 0.0), toeplitz=z)
    with pytest.raises(ValueError, match="leave the floats"):
        FFT(points)
```

- [ ] **Step 4: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k "fft or a_toeplitz_form_leaves_out"`
Expected: `1 error in 0.11s`. Collection stops with `ModuleNotFoundError: No module named 'openconv.backends.fft'`: the module of the FFT backend does not exist yet.

- [ ] **Step 5: Write the FFT backend**

Create `src/openconv/backends/fft.py`:
```python
"""The FFT backend (spec Section 11): T of a Toeplitz form by scipy.fft. Its error scales with the largest output, so
it is a comparison only, and "auto" never takes it."""

from typing import TYPE_CHECKING

import numpy as np
from scipy import fft, sparse

from openconv.backends.dense import NotFiniteError
from openconv.backends.fmm import outer
from openconv.kernels.terms import inside

if TYPE_CHECKING:
    from openconv.backends import Points

TOEPLITZ = (
    "backend 'fft' takes Toeplitz sums only: difference kernels on Uniform grids and homogeneous kernels on Log"
    " grids (spec 11)"
)
SAME = (
    "backend 'fft' needs the same terms at every output: limit rows of the result form, singular curves that move with"
    " the output and target factors that are not finite break them (spec 11)"
)


class FFT:
    """T as one circular convolution of the core at every lag with right f, long enough that no term wraps around;
    apply changes no state."""

    def __init__(self, points: Points) -> None:
        z, lay = points.toeplitz, points.layout
        if z is None or lay is None:
            raise ValueError(SAME)
        m, n = len(points.targets), len(points.sources)
        lag = np.arange(-(n - 1), m)  # i - j
        u = (-lag - lay.first - lay.theta) * lay.h  # t - s at each lag
        with np.errstate(all="ignore"):
            core = np.asarray(z.core(u), float)
        core[~inside(points.support, np.zeros_like(u), u)] = 0.0
        w = np.asarray(points.weights, float)
        pairs = np.asarray(points.left_out[0], np.int64) * n + points.left_out[1]
        left_out = np.unique(pairs)  # a pair listed twice once
        rows, cols = left_out // n, left_out % n
        found = [] if (pair := outer(z.left, z.right, points)) is None else [pair]
        for e in lag[~np.isfinite(core)]:
            i = np.arange(max(e, 0), min(m, n + e))
            kept = (w[i - e] != 0) & ~np.isin(i * n + i - e, left_out)
            found += [(int(i[kept][0]), int(i[kept][0] - e))] if kept.any() else []
        if found:
            raise NotFiniteError(*min(found))
        core[~np.isfinite(core)] = 0.0
        left, right = np.asarray(z.left, float), np.asarray(z.right, float)
        if z.power:  # y^power leaves left for core and right: a core that grows with the lag spoils every output
            middle = (n - 1) / 2
            left = tilted(left, -z.power * lay.h * (np.arange(m) - middle))
            right = tilted(right, z.power * lay.h * (np.arange(n) - middle))
            core = tilted(core, z.power * lay.h * lag)
            if not (np.isfinite(left).all() and np.isfinite(right).all() and np.isfinite(core).all()):
                raise ValueError(
                    f"backend 'fft' moves the factor y^{z.power:g} of the targets into the terms, and on this grid of"
                    f" {n} steps of {lay.h:.3g} they leave the floats: the dense and FMM backends take it (spec 11)",
                )
        self.length = fft.next_fast_len(m + n - 1, real=True)
        wrapped = np.zeros(self.length)
        wrapped[lag % self.length] = core
        self.spectrum = fft.rfft(wrapped)
        self.left_out = sparse.csr_array((-core[rows - cols + n - 1], (rows, cols)), shape=(m, n))
        self.left, self.right = left, right
        scale = points.scale
        self.flat = scale is None or bool(np.all(scale == scale[0]))  # else summary names the result form

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        f = np.asarray(f)
        x = f.reshape(len(f), -1)
        if np.iscomplexobj(x):
            x = np.concatenate([x.real, x.imag], axis=1)
        g = self.right[:, None] * x
        out = fft.irfft(self.spectrum[:, None] * fft.rfft(g, self.length, axis=0), self.length, axis=0)
        out = (out[: len(self.left)] + self.left_out @ g) * self.left[:, None]
        if np.iscomplexobj(f):
            out = out[:, : x.shape[1] // 2] + 1j * out[:, x.shape[1] // 2 :]
        return out.reshape((len(out), *f.shape[1:]))


def tilted(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """x e^a from the logarithm of |x|, so that e^a does not overflow where x is small."""
    with np.errstate(divide="ignore", over="ignore"):
        return np.sign(x) * np.exp(np.log(np.abs(x)) + a)
```

- [ ] **Step 6: Give the Toeplitz form its power, and let the FFT import `outer`**

In `src/openconv/backends/__init__.py`, replace:
```python
    offsets: tuple[complex, ...]  # tau(s) - s of each curve, the same at every target
```
with:
```python
    offsets: tuple[complex, ...]  # tau(s) - s of each curve, the same at every target
    power: float = 0.0  # left holds y^power: q + 1 for a homogeneous kernel on a log grid, else 0
```

In `src/openconv/trapezoid.py`, replace:
```python
        grid, kernel, q = self.grid, self.kernel, self.kernel.homogeneous
        if isinstance(grid, Uniform) and kernel.difference:
            left, core = self.scale, partial(difference_core, kernel)
        elif isinstance(grid, Log) and q is not None and (grid.n + 1) * grid.h < MAX_EXP:
            with np.errstate(all="ignore"):
                left = self.y ** (q + 1) * self.scale
            core = partial(homogeneous_core, kernel)
        else:
            return None
```
with:
```python
        grid, kernel, power = self.grid, self.kernel, toeplitz_power(self.kernel, self.grid)
        if power is None:
            return None
        if isinstance(grid, Uniform):
            left, core = self.scale, partial(difference_core, kernel)
        else:
            with np.errstate(all="ignore"):
                left = self.y**power * self.scale
            core = partial(homogeneous_core, kernel)
```

In `src/openconv/trapezoid.py`, replace:
```python
        return Toeplitz(core, left, right, offsets)
```
with:
```python
        return Toeplitz(core, left, right, offsets, power)
```

In `src/openconv/trapezoid.py`, replace:
```python
    return np.asarray(s, complex)


def difference_core(kernel: Kernel, u: np.ndarray) -> np.ndarray:
```
with:
```python
    return np.asarray(s, complex)


def toeplitz_power(kernel: Kernel, grid: Grid) -> float | None:
    """The power of y in the target factor of the Toeplitz form: 0 for a difference kernel on a uniform grid, q + 1
    for a homogeneous kernel on a log grid, and None where the terms are not a function of t - s."""
    if isinstance(grid, Uniform) and kernel.difference:
        return 0.0
    if isinstance(grid, Log) and kernel.homogeneous is not None and (grid.n + 1) * grid.h < MAX_EXP:
        return kernel.homogeneous + 1
    return None


def difference_core(kernel: Kernel, u: np.ndarray) -> np.ndarray:
```

In `src/openconv/backends/fmm.py`, replace:
```python
        found = [x for x in (bad, _outer(self.left, self.right, points)) if x is not None]
```
with:
```python
        found = [x for x in (bad, outer(self.left, self.right, points)) if x is not None]
```

In `src/openconv/backends/fmm.py`, replace:
```python
def _outer(left: np.ndarray, right: np.ndarray, points: Points) -> Pair | None:
```
with:
```python
def outer(left: np.ndarray, right: np.ndarray, points: Points) -> Pair | None:
```

- [ ] **Step 7: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k "fft or a_toeplitz_form_leaves_out"`
Expected: `20 passed, 88 deselected in 82.62s (0:01:22)`.

- [ ] **Step 8: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1687 passed, 379 deselected in 1507.48s (0:25:07)`, after about 25 minutes.

- [ ] **Step 9: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/backends/__init__.py src/openconv/backends/fft.py src/openconv/backends/fmm.py src/openconv/trapezoid.py tests/test_fmm.py
git commit -q -m "feat(backends): the FFT backend, a comparison for Toeplitz sums, with a tilt on Log grids"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that lists the tests and the module-level helpers that the branch adds; then run the same command again. Then `110 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(backends): the FFT backend, a comparison for Toeplitz sums, with a tilt on Log grids`; `git status --short` prints nothing.

- [ ] **Step 10: Leave out the tilt, to see the tests catch it**

In `src/openconv/backends/fft.py`, replace:
```python
        if z.power:  # y^power leaves left for core and right: a core that grows with the lag spoils every output
```
with:
```python
        if False:  # y^power leaves left for core and right: a core that grows with the lag spoils every output
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k "fft_errs or fft_takes_complex or leaves_the_floats"
git restore src/openconv/backends/fft.py
git status --short
```
Expected: `src/openconv/backends/fft.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `5 failed, 10 passed, 93 deselected in 63.49s (0:01:03)`. The cases [abel], [cormack] and [erdelyi-kober] of `test_the_fft_errs_by_the_largest_output_on_the_built_ins` fail with `AssertionError: assert np.False_` in `assert_fft_close`: without the tilt the core grows with the lag, and its rounding error swamps the outputs. `test_the_fft_takes_complex_data_and_columns`, which uses the Abel kernel on a Log grid, fails the same way, and `test_the_fft_rejects_a_factor_y_to_a_power_that_leaves_the_floats` fails with `Failed: DID NOT RAISE ValueError`. After the restore, `git status --short` prints nothing.

- [ ] **Step 11: Keep the finite terms outside the support, to see the test catch it**

In `src/openconv/backends/fft.py`, replace:
```python
        core[~inside(points.support, np.zeros_like(u), u)] = 0.0
```
with:
```python
        core[~inside(points.support, np.zeros_like(u), u) & ~np.isfinite(core)] = 0.0
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k fft_zeroes
git restore src/openconv/backends/fft.py
git status --short
```
Expected: `src/openconv/backends/fft.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 107 deselected in 1.01s`. `test_the_fft_zeroes_terms_outside_the_support_whatever_the_kernel_gives_there` fails with `AssertionError: assert np.False_` in `assert_fft_close`: the finite terms outside the support stay in the sum. After the restore, `git status --short` prints nothing.

- [ ] **Step 12: Take off a pair listed twice twice, to see the test catch it**

In `src/openconv/backends/fft.py`, replace:
```python
        left_out = np.unique(pairs)  # a pair listed twice once
```
with:
```python
        left_out = pairs  # a pair listed twice once
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k fft_leaves_out
git restore src/openconv/backends/fft.py
git status --short
```
Expected: `src/openconv/backends/fft.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 107 deselected in 1.13s`. `test_the_fft_leaves_out_pairs_like_dense` fails with `AssertionError: assert np.False_` in `assert_fft_close`: a pair listed twice comes off twice. After the restore, `git status --short` prints nothing.

- [ ] **Step 13: Check only the weights where the core is not finite, to see the test catch it**

In `src/openconv/backends/fft.py`, replace:
```python
            kept = (w[i - e] != 0) & ~np.isin(i * n + i - e, left_out)
```
with:
```python
            kept = w[i - e] != 0
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k fft_raises
git restore src/openconv/backends/fft.py
git status --short
```
Expected: `src/openconv/backends/fft.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 1 passed, 106 deselected in 0.32s`. The case [core] fails at `assert (0, 0) == (1, 1)`: the FFT names the pair (0, 0), which the sum leaves out (1 / u is infinite on the diagonal, and the plan leaves it out at node 0 only), where the dense backend names (1, 1). The case [source-factor] passes. After the restore, `git status --short` prints nothing.

- [ ] **Step 14: Never check the factors, to see the test catch it**

In `src/openconv/backends/fft.py`, replace:
```python
        found = [] if (pair := outer(z.left, z.right, points)) is None else [pair]
```
with:
```python
        found = []
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k fft_raises
git restore src/openconv/backends/fft.py
git status --short
```
Expected: `src/openconv/backends/fft.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 1 passed, 106 deselected in 0.32s`. The case [source-factor] fails with `Failed: DID NOT RAISE NotFiniteError`: the factor of source 7 is infinite, and nothing checks it. The case [core] passes. After the restore, `git status --short` prints nothing.

- [ ] **Step 15: Join the parts of complex data with the wrong sign, to see the test catch it**

In `src/openconv/backends/fft.py`, replace:
```python
            out = out[:, : x.shape[1] // 2] + 1j * out[:, x.shape[1] // 2 :]
```
with:
```python
            out = out[:, : x.shape[1] // 2] - 1j * out[:, x.shape[1] // 2 :]
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_fmm.py -k fft_takes_complex
git restore src/openconv/backends/fft.py
git status --short
```
Expected: `src/openconv/backends/fft.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 107 deselected in 18.63s`. `test_the_fft_takes_complex_data_and_columns` fails with `AssertionError: assert np.False_` in `assert_fft_close`: the imaginary part comes back with the wrong sign. After the restore, `git status --short` prints nothing.

---

### Task 2: Backend `"fft"` in plans, and its line in `summary()`

**Files:**
- Modify: `src/openconv/backends/__init__.py` (`check` and `choose`)
- Modify: `src/openconv/plan.py` (`Conv.__init__`, the check before the weights)
- Modify: `src/openconv/diagnostics.py` (`summary`, the line of T for the FFT)
- Modify: `tests/test_dense.py` (the case `"fft"` of `test_choose_rejects`)
- Modify: `tests/test_plan.py` (two cases of `test_conv_rejects`)
- Modify: `tests/test_diagnostics.py` (one new test)
- Modify: `tests/test_parity.py` (one new test)

**Interfaces:**
- Consumes, from Task 1: `FFT(points)` with `apply(f)`, `length` and `flat`, and the messages `TOEPLITZ` and `SAME`, in `openconv.backends.fft`; `toeplitz_power(kernel, grid) -> float | None` in `openconv.trapezoid`.
- Consumes, from M1 to M5e:
  - in `openconv.backends`: `NAMES`, which already holds `"fft"`; `check(name)`, which raises `NotImplementedError` for `"fft"`; `choose(name, points, eps) -> Dense | FMM`;
  - in `openconv.plan`: `Conv.__init__`, which folds the kernel where parity takes a fold (`mirrors.folded`, which keeps `homogeneous` and drops `difference`), then builds `Sites` on `line.grid`, then calls `choose`;
  - in `openconv.diagnostics`: `summary(...)`, whose second line names T, with `held(x)`, the bytes that an object holds, and `size(n)`;
  - in `tests/test_parity.py`: `CASES`, `GRIDS`, `STEPS`, `NAMES`, `data(sign, r)` and `relative(got, exact)`; in `tests/test_diagnostics.py`: `LOG`; in `tests/test_plan.py`: `GRID` and the ids of `test_conv_rejects`.
- Produces: `choose("fft", points, eps) -> FFT`; `oc.Conv(..., backend="fft")`, which raises `ValueError(TOEPLITZ)` before the weights and `ValueError(SAME)` at `choose`; in `summary()`, the line `T: FFT of length <L>, <bytes>; its error scales with <...>: a comparison only (spec 11)`. Task 3 takes all three.

**Decisions.**
- The checks of a plan (Spec changes for review, item 2). `Conv.__init__` asks `toeplitz_power` after the fold of parity and before the weights, which take most of the time of a plan. It takes the folded kernel on `line.grid`, as `Sites` does: a fold keeps `homogeneous`, and parity on a Uniform grid sums over the full line, a Uniform grid. A kernel without a Toeplitz form on the grid raises `ValueError(TOEPLITZ)` there. Where the terms are not the same at every output, `Sites.toeplitz` returns None and `FFT(points)` raises `ValueError(SAME)` at `choose`, after the weights: only the sites know the limit rows and the curves.
- The line in `summary()`. Under a result form that is not constant, the outputs are $g / R$ and the error scales with the largest $\lvert g \rvert$, so the line names that bound in place of the largest output. `FFT.flat` tells the two apart.
- The cases. `abel` on `GRID` is not a difference kernel; the result form $R = y^{-1}$ takes a limit row at $y = 0$. The parity test (Review Focus, item 4) takes the Hilbert kernel on both Uniform grids of `GRIDS`, where the targets start at node `first` of the full line.

- [ ] **Step 1: Write the failing tests**

In `tests/test_dense.py`, replace:
```python
        ("fft", 5, NotImplementedError, "the FFT backend arrives in M6"),
```
with:
```python
        ("fft", 5, ValueError, "backend 'fft' needs the same terms at every output"),
```

In `tests/test_plan.py`, replace:
```python
        ((RL, GRID), {"backend": "direct"}, ValueError, "backend must be one of"),
```
with:
```python
        ((RL, GRID), {"backend": "direct"}, ValueError, "backend must be one of"),
        ((oc.kernels.abel(), GRID), {"backend": "fft"}, ValueError, "backend 'fft' takes Toeplitz sums only"),
        (
            (oc.kernels.gaussian(0.1), GRID),
            {"backend": "fft", "result": oc.Form(oc.power(-1, at=0))},
            ValueError,
            "backend 'fft' needs the same terms at every output",
        ),
```

In `tests/test_plan.py`, replace:
```python
        "backend",
```
with:
```python
        "backend",
        "backend-fft-toeplitz",
        "backend-fft-same-terms",
```

In `tests/test_diagnostics.py`, replace:
```python
    assert "T: FMM with p = 19, 7 levels and shared operators" in text
```
with:
```python
    assert "T: FMM with p = 19, 7 levels and shared operators" in text


@pytest.mark.parametrize(
    ("result", "scaled"),
    [(None, False), (oc.Form(oc.power(1, at=-1)), True)],
    ids=["flat", "form"],
)
def test_summary_reports_an_fft_plan(result, scaled):
    """Under a result form R the outputs are g / R, and the error of g scales with the largest of g (spec 11)."""
    text = oc.Conv(oc.kernels.abel(), LOG, backend="fft", result=result).summary()
    assert "T: FFT" in text
    assert "error scales with the largest output" in text
    assert ("times R" in text) == scaled
```

In `tests/test_parity.py`, replace:
```python
    assert relative(fmm, dense) < 1e-10
```
with:
```python
    assert relative(fmm, dense) < 1e-10


@pytest.mark.parametrize("sign", [1, -1], ids=["even", "odd"])
@pytest.mark.parametrize("grid", ["uniform", "uniform_half"])
def test_the_fft_sums_the_full_line_like_the_dense_backend(grid, sign):
    """The full line of a Uniform grid is a Uniform grid, with the targets from its node n - 1 or n (spec 7)."""
    kernel, theta, _, _ = CASES["hilbert"]
    g = GRIDS[grid](STEPS[grid])
    f = data(sign, g.r)
    fft, dense = (
        oc.Conv(kernel, g, output_shift=theta, parity=NAMES[sign], backend=b).execute(f) for b in ("fft", "dense")
    )
    assert relative(fft, dense) < 1e-13
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py tests/test_plan.py tests/test_diagnostics.py tests/test_parity.py -k fft`
Expected: `9 failed, 1 passed, 311 deselected in 14.01s`. The nine new cases fail with `NotImplementedError: the FFT backend arrives in M6`, from the `choose` of master: `test_choose_rejects[fft]`, the cases [backend-fft-toeplitz] and [backend-fft-same-terms] of `test_conv_rejects`, the cases [flat] and [form] of `test_summary_reports_an_fft_plan`, and the 4 parity cases. The case of the name 'direct' passes, since the message of master already lists 'fft'.

- [ ] **Step 3: Let `choose` take the FFT**

In `src/openconv/backends/__init__.py`, replace:
```python
from openconv.backends.dense import Dense
```
with:
```python
from openconv.backends.dense import Dense
from openconv.backends.fft import FFT
```

In `src/openconv/backends/__init__.py`, replace:
```python
    if name == "fft":
        raise NotImplementedError("the FFT backend arrives in M6")


def choose(name: str, points: Points, eps: float) -> Dense | FMM:
    """The backend of that name on the points; "auto" takes the dense one up to DENSE_LIMIT sources, else the FMM."""
    check(name)
```
with:
```python


def choose(name: str, points: Points, eps: float) -> Dense | FMM | FFT:
    """The backend of that name on the points; "auto" takes the dense one up to DENSE_LIMIT sources, else the FMM."""
    check(name)
    if name == "fft":
        return FFT(points)
```

- [ ] **Step 4: Check the kernel before the weights**

`_plan` holds 49 statements, and ruff allows 50 (PLR0915). The check adds two, so the two assignments at its end, of `self._n` and `self.y`, become one.

In `src/openconv/plan.py`, replace:
```python
from openconv.backends.dense import NotFiniteError
```
with:
```python
from openconv.backends.dense import NotFiniteError
from openconv.backends.fft import TOEPLITZ
```

In `src/openconv/plan.py`, replace:
```python
from openconv.trapezoid import EPS, Sites
```
with:
```python
from openconv.trapezoid import EPS, Sites, toeplitz_power
```

In `src/openconv/plan.py`, replace:
```python
            images, kernel = len(kernel.terms), mirrors.folded(kernel, line.sign)
```
with:
```python
            images, kernel = len(kernel.terms), mirrors.folded(kernel, line.sign)
        if options["backend"] == "fft" and toeplitz_power(kernel, line.grid) is None:  # before the weights
            raise ValueError(TOEPLITZ)
```

In `src/openconv/plan.py`, replace:
```python
        self._n = grid.n
        self.y = sites.y
```
with:
```python
        self._n, self.y = grid.n, sites.y
```

- [ ] **Step 5: Name the FFT in `summary()`**

In `src/openconv/diagnostics.py`, replace:
```python
from openconv.backends.dense import Dense
```
with:
```python
from openconv.backends.dense import Dense
from openconv.backends.fft import FFT
```

In `src/openconv/diagnostics.py`, replace:
```python
    backend: Dense | FMM,
```
with:
```python
    backend: Dense | FMM | FFT,
```

In `src/openconv/diagnostics.py`, replace:
```python
        t = f"T: dense, a {rows:,} x {cols:,} matrix, {size(held(backend))}"
```
with:
```python
        t = f"T: dense, a {rows:,} x {cols:,} matrix, {size(held(backend))}"
    elif isinstance(backend, FFT):
        largest = "the largest output" if backend.flat else "the largest output times R, divided by R at the output"
        t = f"T: FFT of length {backend.length:,}, {size(held(backend))}; its error scales with {largest}: a comparison"
        t += " only (spec 11)"
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_dense.py tests/test_plan.py tests/test_diagnostics.py tests/test_parity.py -k fft`
Expected: `10 passed, 311 deselected in 14.95s`.

- [ ] **Step 7: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1695 passed, 379 deselected in 1492.54s (0:24:52)`, after about 25 minutes.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/backends/__init__.py src/openconv/plan.py src/openconv/diagnostics.py tests/test_dense.py tests/test_plan.py tests/test_diagnostics.py tests/test_parity.py
git commit -q -m "feat(plan): backend 'fft' in plans, checked before the weights, with its line in the summary"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that lists the tests and the module-level helpers that the branch adds; then run the same command again. Then `110 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(plan): backend 'fft' in plans, checked before the weights, with its line in the summary`; `git status --short` prints nothing.

- [ ] **Step 9: Leave out the check before the weights, to see the test catch it**

In `src/openconv/plan.py`, replace:
```python
        if options["backend"] == "fft" and toeplitz_power(kernel, line.grid) is None:  # before the weights
```
with:
```python
        if False:  # before the weights
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q "tests/test_plan.py::test_conv_rejects[backend-fft-toeplitz]"
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed in 7.54s`. `test_conv_rejects[backend-fft-toeplitz]` fails with `AssertionError: Regex pattern did not match.`: without the check the plan builds the weights, and `choose` raises its message for terms that change with the output in place of "backend 'fft' takes Toeplitz sums only". After the restore, `git status --short` prints nothing.

- [ ] **Step 10: Leave out the node where the targets start, to see the test catch it**

In `src/openconv/backends/fft.py`, replace:
```python
        u = (-lag - lay.first - lay.theta) * lay.h  # t - s at each lag
```
with:
```python
        u = (-lag - lay.theta) * lay.h  # t - s at each lag
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_parity.py -k fft_sums
git restore src/openconv/backends/fft.py
git status --short
```
Expected: `src/openconv/backends/fft.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `4 failed, 180 deselected in 1.10s`. The four cases [uniform-even], [uniform-odd], [uniform_half-even] and [uniform_half-odd] of `test_the_fft_sums_the_full_line_like_the_dense_backend` fail at `assert relative(fft, dense) < 1e-13`, with 1.01 to 1.17: without `lay.first` the lags miss the node where the targets start on the full line. After the restore, `git status --short` prints nothing.

- [ ] **Step 11: Name the plain largest output under every result form, to see the test catch it**

In `src/openconv/diagnostics.py`, replace:
```python
        largest = "the largest output" if backend.flat else "the largest output times R, divided by R at the output"
```
with:
```python
        largest = "the largest output"
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py::test_summary_reports_an_fft_plan
git restore src/openconv/diagnostics.py
git status --short
```
Expected: `src/openconv/diagnostics.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 1 passed in 9.83s`. The case [form] fails at `assert 'times R' in ...`: the line of T names the plain largest output. The case [flat] passes. After the restore, `git status --short` prints nothing.

---

### Task 3: How-to example 5, the backends

**Files:**
- Create: `examples/example105_backends.py`
- Create: `docs/examples/example105.md`
- Create: `docs/examples/example105_backends.png` (the plot that the example saves, Step 4)
- Modify: `docs/examples/index.md` (the section of the how-to examples)
- Modify: `mkdocs.yml` (the page in the navigation)
- Modify: `tests/test_examples.py` (the comment on the numbers of the examples)

**Interfaces:**
- Consumes:
  - from Tasks 1 and 2: `oc.Conv(..., backend="fft")` and its line of T in `summary()`;
  - from M1 to M5e, in `openconv`: `Conv(kernel, grid, *, backend)` with `execute(f)`, `y` and `summary()`; `kernels.gaussian(sigma)`; `grids.Uniform(h, n)`;
  - in `tests/test_examples.py`: `test_example_plots_its_result_against_its_reference` and `test_example_has_its_docs_page`, which take every `examples/example*.py`: the first runs the example and asks that it saves its plot before it shows it and that the name `error` it leaves stays below `BOUND`, $10^{-8}$; the second asks that the page `docs/examples/exampleNNN.md` takes the script as a snippet.
- Produces: `examples/example105_backends.py`, which leaves the names `conv`, `y`, `reference`, `results`, `relative` and `error`, the error of the FMM; its page and plot; the section "How-to examples" of the index, which M6b adds to.

**Decisions.**
- The example (Spec changes for review, item 4). The Gaussian of example 1, $\sigma = 0.5$, on the data $e^{-r^2}$ on $[0, 8]$, whose closed form is the reference; Uniform grids of 257 to 4097 points; each backend timed once to plan, with `time.perf_counter`, and ten times to execute, with `timeit`. The plot shows both times and, on the largest grid, the error of each backend at every output divided by the result. The outputs fall to $3 \times 10^{-19}$ near $y = 8$, so the plot shows the FFT's error, which scales with the largest output, next to the dense and FMM errors, which scale with each output.
- `error` is the error of the FMM, the backend that `"auto"` takes at $n = 4097$: the test of every example bounds it.
- The number. 1NN is a how-to; 105 is how-to example 5 of Section 15, the others arrive in M6b. The comment of `KERNELS` names the how-tos.
- The page quotes the numbers of Task 4, Step 2: 134 MB and 1.5 MB, and the largest errors divided by the result. It quotes no times, which change from run to run. The plot changes in each run too, so this plan quotes no size in bytes.
- No test of its own: the two tests of every example take it as soon as the file exists. Steps 7 and 8 break the example and its page, to see them catch it.
- No run of the default suite: the task adds an example, its page and its plot, and changes no code under `src`; Step 3 runs the two tests of the example, and Step 4 of Task 4 runs every test on the code of Tasks 1 to 3.

- [ ] **Step 1: Write the example**

Create `examples/example105_backends.py`:
```python
"""How-to example 5: the backends and their timing. The Gaussian of example 1 on [0, 8], planned on each backend for
grids of 257 to 4097 points, with the time to plan and to execute, and the error of each backend at every output."""

import time
import timeit
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

import openconv as oc

sigma = 0.5
sizes = [257, 513, 1025, 2049, 4097]
backends = ["dense", "fmm", "fft"]  # "auto" takes the dense backend up to n = 2000 and the FMM above
planned = {backend: [] for backend in backends}
executed = {backend: [] for backend in backends}
results = {}
for n in sizes:
    grid = oc.grids.Uniform(h=8 / (n - 1), n=n)
    f = np.exp(-(grid.r**2))
    for backend in backends:
        start = time.perf_counter()
        conv = oc.Conv(oc.kernels.gaussian(sigma), grid, backend=backend)
        planned[backend].append(time.perf_counter() - start)
        executed[backend].append(timeit.timeit(partial(conv.execute, f), number=10) / 10)
        results[backend] = conv.execute(f)
        print(f"n = {n}, {backend}: plan {planned[backend][-1]:.3f} s, execute {executed[backend][-1] * 1e3:.3f} ms")
print(conv.summary().splitlines()[1])  # T of the last plan, on the FFT

# The integral of exp(-(y - r)^2 / (2 sigma^2) - r^2) over r from 0 to 8, as in example 1.
y = conv.y
c, m = 1 + 1 / (2 * sigma**2), y / (1 + 2 * sigma**2)
reference = np.exp(-c * m * (y - m)) * np.sqrt(np.pi / c) / 2 * (erf(np.sqrt(c) * (8 - m)) + erf(np.sqrt(c) * m))
error = np.abs(results["fmm"] - reference)
print(f"largest error {error.max():.1e}")
relative = {backend: np.abs(results[backend] - reference) / reference for backend in backends}
for backend in backends:
    print(f"{backend}: largest error divided by the result {relative[backend].max():.1e}")

fig, axes = plt.subplot_mosaic([["plan", "execute"], ["error", "error"]], layout="constrained")
for backend in backends:
    axes["plan"].loglog(sizes, planned[backend], "o-", label=backend)
    axes["execute"].loglog(sizes, executed[backend], "o-", label=backend)
    axes["error"].semilogy(y, relative[backend], label=backend)
for name in ["plan", "execute"]:
    axes[name].set_xticks(sizes[::2], [str(n) for n in sizes[::2]])
    axes[name].minorticks_off()
    axes[name].set_xlabel("n")
    axes[name].set_ylabel(f"time to {name} in s")
axes["execute"].legend()
axes["error"].set_xlabel("y")
axes["error"].set_ylabel("error divided by the result")
plt.savefig("example105_backends.png", dpi=150)
plt.show()
```

- [ ] **Step 2: Write its docs page, and add it to the index and the navigation**

Create `docs/examples/example105.md`:
````markdown
# example105_backends

How-to example 5, the backends. A plan takes `backend="auto"`, `"dense"`, `"fmm"` or `"fft"`, and `"auto"` takes the
dense backend up to $n = 2000$ and the FMM above. The script plans the Gaussian of example 1 on Uniform grids from 0 to
8 with 257 to 4097 points on each backend, times the plan and the execute, and plots the error of each backend at
every output of the largest grid, divided by the result there.

The plan takes most of the time, and one plan serves any number of executes. The dense backend keeps the whole matrix,
134 MB at $n = 4097$, where the FMM keeps 1.5 MB. On the larger grids the FFT executes fastest, but its error scales
with the largest output, and `summary()` says so. The dense and FMM backends miss each output by less than $10^{-14}$
of it, while the FFT misses the outputs near $y = 8$, which are down to $3 \times 10^{-19}$, by up to about 200 times
their size. So the FFT is a comparison only, and `"auto"` never takes it. It applies only to Toeplitz sums: difference
kernels on Uniform grids and homogeneous kernels on Log grids.

![The time to plan and to execute, and the error divided by the result.](example105_backends.png)

```{ .python }
--8<-- "examples/example105_backends.py"
```
````

In `docs/examples/index.md`, replace:
```
- [example020_thin_disc](example020.md): kernel 20, the thin disc.

## Chain examples
```
with:
```
- [example020_thin_disc](example020.md): kernel 20, the thin disc.

## How-to examples

Each shows one task on a problem with a closed form, and plots what the task shows.

- [example105_backends](example105.md): how-to example 5, the backends and their timing, with the error of the FFT at
  every output.

## Chain examples
```

In `mkdocs.yml`, replace:
```
      - examples/example020.md
```
with:
```
      - examples/example020.md
      - examples/example105.md
```

In `tests/test_examples.py`, replace:
```python
KERNELS = [path for path in EXAMPLES if path.name.startswith("example0")]  # 0NN: kernel NN, 2NN: a chain
```
with:
```python
KERNELS = [path for path in EXAMPLES if path.name.startswith("example0")]  # 0NN: kernel NN, 1NN: a how-to, 2NN: a chain
```

- [ ] **Step 3: Run the tests of the example**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k example105`
Expected: `2 passed, 49 deselected in 5.72s`.

- [ ] **Step 4: Save the plot of the example for its page**

Run:
```bash
cache=$(mktemp -d)
SECONDS=0
(cd docs/examples && OPENCONV_CACHE_DIR="$cache" MPLBACKEND=Agg systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python -W "ignore:FigureCanvasAgg is non-interactive" ../../examples/example105_backends.py)
echo "$SECONDS s"
rm -rf "$cache"
git status --short
```
Expected: 15 lines `n = <n>, <backend>: plan <time> s, execute <time> ms`, whose times change from run to run; then:
```
T: FFT of length 8,640, 167 kB; its error scales with the largest output: a comparison only (spec 11)
largest error 7.8e-16
dense: largest error divided by the result 6.4e-15
fmm: largest error divided by the result 5.6e-15
fft: largest error divided by the result 2.1e+02
```
then about `5 s` with an empty cache folder; then `git status --short` lists `M docs/examples/index.md`, `M mkdocs.yml` and `M tests/test_examples.py`, and `??` for `docs/examples/example105.md`, `docs/examples/example105_backends.png` and `examples/example105_backends.py`.

- [ ] **Step 5: Build the docs**

Run:
```bash
site=$(mktemp -d)
uv run mkdocs build --strict --site-dir "$site"
rm -rf "$site"
```
Expected: the notice of the Material for MkDocs team on MkDocs 2.0, then `INFO    -  Documentation built in 0.37 seconds`; no line starts with `WARNING`, which `--strict` turns into an error.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add docs/examples/example105.md docs/examples/example105_backends.png docs/examples/index.md examples/example105_backends.py mkdocs.yml tests/test_examples.py
git commit -q -m "feat(examples): how-to example 5, the backends and their timing, with the error of the FFT at every output"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that lists the tests and the module-level helpers that the branch adds; then run the same command again. Then `112 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(examples): how-to example 5, the backends and their timing, with the error of the FFT at every output`; `git status --short` prints nothing.

- [ ] **Step 7: Show the plot before saving it, to see the test catch it**

In `examples/example105_backends.py`, replace:
```python
plt.savefig("example105_backends.png", dpi=150)
plt.show()
```
with:
```python
plt.show()
plt.savefig("example105_backends.png", dpi=150)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "plots_its_result and example105"
git restore examples/example105_backends.py
git status --short
```
Expected: `examples/example105_backends.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 50 deselected in 5.37s`. The test fails at `assert shown == [True]` (`At index 0 diff: False != True`): when the example calls `plt.show()`, its plot `example105_backends.png` does not exist yet, and an interactive backend closes the figure with its window. After the restore, `git status --short` prints nothing.

- [ ] **Step 8: Let the page take the script of another example, to see the test catch it**

In `docs/examples/example105.md`, replace:
```
--8<-- "examples/example105_backends.py"
```
with:
```
--8<-- "examples/example020_thin_disc.py"
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "docs_page and example105"
git restore docs/examples/example105.md
git status --short
```
Expected: `docs/examples/example105.md | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 50 deselected in 0.23s`. `test_example_has_its_docs_page[example105_backends]` fails at `assert '--8<-- "examples/example105_backends.py"' in ...`: the page takes the script of another example. After the restore, `git status --short` prints nothing.

---

### Task 4: Measurements and the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 11, 13, 14, 15 and 17)

**Interfaces:**
- Consumes:
  - from Tasks 1 to 3: `FFT(points)` with `apply(f)`, and `Toeplitz.power`; `oc.Conv(..., backend=...)` with `execute(f)` and `summary()`;
  - from M1 to M5e: `Dense(points)` in `openconv.backends.dense`; `kernels.gaussian(sigma)` and `grids.Uniform(h, n)` in `openconv`; `BUILT_INS`, `MACHINE`, `N`, `Reference`, `data` and `rule` in `tests/test_fmm.py`.
- Produces: the spec with items 1 to 6 of the Spec changes for review. No code.

**Decisions.**
- Step 1 (items 1 and 3) runs the FFT on every built-in of the FMM tests at $N = 3000$ under the result form $R = y + 4$ of `rule`: its error against the exact sums, in the unit of `assert_fft_close`; its distance from the dense backend, in $u$ of the largest output; and on the Log grids with $q + 1 > 0$, its error without the tilt, with `power` set to 0 by `dataclasses.replace`. The script imports the helpers of `tests/test_fmm.py`, so it runs from the root of the repository.
- Step 2 (item 4) runs the three backends of example 105 at $n = 4097$ against the closed form of example 1: the line of T in `summary()`, and the largest error divided by the result, with the output where it lies. The page of Task 3 quotes these numbers.
- The spec. The blocks of Step 3 carry items 1 to 6 into the spec, in 6 places. The row of M6 in the table of Section 17 stays as it is: M6d, the last part, amends it.

- [ ] **Step 1: Measure the FFT on the built-ins**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/accuracy.py" <<'EOF'
"""The FFT on the built-ins of the FMM tests that have a Toeplitz form, under the result form R = y + 4: its error
against the exact sums in u times the largest |g| divided by |R| at the output, and its distance from dense."""

import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, "tests")
from test_fmm import BUILT_INS, MACHINE, N, Reference, data, rule

from openconv.backends.dense import Dense
from openconv.backends.fft import FFT

f = data(N)
for name, (kernel, grid, theta) in BUILT_INS.items():
    points = rule(kernel, grid, theta)
    if points.toeplitz is None:
        print(f"{name}: no Toeplitz form")
        continue
    exact, scale = Reference(points, f).exact, np.abs(points.scale)[:, None]
    unit = MACHINE * scale * (np.abs(exact) / scale).max(axis=0)
    got, dense = FFT(points).apply(f), Dense(points).apply(f)
    apart = (np.abs(got - dense) / (MACHINE * np.abs(dense).max(axis=0))).max()
    line = f"{name}: power {points.toeplitz.power:g}, error {(np.abs(got - exact) / unit).max():.2f} u"
    line += f", apart from dense {apart:.2f} u"
    if points.toeplitz.power:
        flat = replace(points, toeplitz=replace(points.toeplitz, power=0.0))
        line += f", without the tilt {(np.abs(FFT(flat).apply(f) - exact) / unit).max():.3g} u"
    print(line)
EOF
SECONDS=0
OPENCONV_CACHE_DIR="$tmp/cache" systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/accuracy.py"
echo "$SECONDS s"
rm -rf "$tmp"
```
Expected:
```text
gaussian: power 0, error 3.60 u, apart from dense 9.80 u
exponential: power 0, error 3.60 u, apart from dense 8.88 u
causal-exponential: power 0, error 3.74 u, apart from dense 4.27 u
running-integral: power 0, error 6.18 u, apart from dense 26.35 u
riesz: power 0, error 3.23 u, apart from dense 10.63 u
riemann-liouville: power 0, error 3.30 u, apart from dense 4.72 u
logarithmic: power 0, error 3.91 u, apart from dense 9.60 u
hilbert: power 0, error 3.32 u, apart from dense 6.58 u
finite-hilbert: power 0, error 2.78 u, apart from dense 5.99 u
abel: power 1, error 7.84 u, apart from dense 10.53 u, without the tilt 3.09e+09 u
abel-inverse: power 0, error 3.29 u, apart from dense 10.49 u
cormack: power 1, error 7.31 u, apart from dense 8.86 u, without the tilt 4.38e+05 u
erdelyi-kober: power 0.5, error 5.45 u, apart from dense 9.51 u, without the tilt 2.41e+04 u
```
then about `62 s`. Each output misses the exact sums by at most $7.8u$ in the unit of `assert_fft_close`, at the Abel kernel, while the FFT and the dense backend differ by up to $26u$ of the largest output, at the running integral (item 1). Without the tilt, the three kernels with $q + 1 > 0$ miss by up to $3.1 \times 10^9 u$ (item 3). The two kernels on Sinh grids have no Toeplitz form.

- [ ] **Step 2: Measure the backends of example 105**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/example.py" <<'EOF'
"""The backends of example 105 at n = 4097: the line of T that summary() gives, and the error at every output divided
by the result, the largest and where, against the closed form of example 1."""

import numpy as np
from scipy.special import erf

import openconv as oc

sigma, n = 0.5, 4097
grid = oc.grids.Uniform(h=8 / (n - 1), n=n)
f = np.exp(-(grid.r**2))
y = grid.r
c, m = 1 + 1 / (2 * sigma**2), y / (1 + 2 * sigma**2)
reference = np.exp(-c * m * (y - m)) * np.sqrt(np.pi / c) / 2 * (erf(np.sqrt(c) * (8 - m)) + erf(np.sqrt(c) * m))
print(f"smallest result {reference.min():.1e} at y = {y[reference.argmin()]:g}")
for backend in ["dense", "fmm", "fft"]:
    conv = oc.Conv(oc.kernels.gaussian(sigma), grid, backend=backend)
    relative = np.abs(conv.execute(f) - reference) / reference
    print(conv.summary().splitlines()[1])
    print(f"{backend}: largest error divided by the result {relative.max():.1e} at y = {y[relative.argmax()]:.4f}")
EOF
OPENCONV_CACHE_DIR="$tmp/cache" systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/example.py"
rm -rf "$tmp"
```
Expected:
```text
smallest result 3.0e-19 at y = 8
T: dense, a 4,097 x 4,097 matrix, 134 MB
dense: largest error divided by the result 6.4e-15 at y = 7.8301
T: FMM with p = 19, 7 levels and shared operators, 1.5 MB
fmm: largest error divided by the result 5.6e-15 at y = 7.7363
T: FFT of length 8,640, 167 kB; its error scales with the largest output: a comparison only (spec 11)
fft: largest error divided by the result 2.1e+02 at y = 7.9902
```
At $n = 4097$ the dense backend keeps 134 MB and the FMM 1.5 MB. The dense and FMM backends miss each output by less than $10^{-14}$ of it, and the FFT misses the outputs near $y = 8$, down to $3 \times 10^{-19}$, by up to about 200 times their size (item 4).

- [ ] **Step 3: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**FFT.** It applies only to Toeplitz cases: difference kernels on Uniform and homogeneous kernels on Log. It uses `scipy.fft` and is never chosen by `"auto"`. `summary()` states that its error scales with the largest output. The timing how-to uses it to plot the per-output error against the FMM.
```
with:
```
**FFT.** It applies only to Toeplitz cases: difference kernels on Uniform and homogeneous kernels on Log. It uses `scipy.fft` and is never chosen by `"auto"`. $T$ is one circular convolution of $c$ at every lag with $\rho_j f_j$, at the length that `scipy.fft.next_fast_len` gives for $m + n - 1$, so that no term wraps around. The terms of the pairs that leave out nodes on sites come off as a sparse matrix, terms outside the support are zero, and a term that is not finite raises `NotFiniteError` at the pair that the dense backend names. The plan checks for a Toeplitz form before the weights, and raises `ValueError` where the terms are not the same at every output: limit rows of the result form, singular curves that move with the output, and $\ell_i$ that is not finite (M6a).

  Its error scales with the largest value of the convolution, not with the sum of each output. On a Log grid $\ell_i$ holds $y_i^{\,q+1}$, so the convolution grows like $y^{-(q+1)}$ toward the small outputs, and its error times $\ell_i$ swamps the large ones. So the FFT moves $y^{\,q+1}$ into the terms: it multiplies $\ell_i$ by $e^{-(q+1)h(i - i_0)}$, $\rho_j$ by $e^{(q+1)h(j - i_0)}$ and $c$ at the lag $i - j$ by $e^{(q+1)h(i - j)}$, with $i_0 = (n - 1)/2$, through logarithms, so that no factor overflows where a term is small. Each term stays the same, and $\ell_i$ becomes $1/R(y_i)$ times a constant. Where these factors leave the floats, it raises `ValueError` and names the dense and FMM backends. On the 13 built-ins of the FMM tests that have a Toeplitz form, at $N = 3000$ with the result form $R = y + 4$, the error of each output is then at most $7.8u$ times the largest $\lvert g \rvert$, divided by $\lvert R \rvert$ at the output. The FFT and the dense backend differ by up to $26u$ of the largest output there, more than the FFT misses the exact sums, so the tests take the exact sums, with a bound of $100u$; without the tilt, the Abel, Cormack and Erdélyi-Kober kernels on their Log grids miss it (M6a). `summary()` states that the error scales with the largest output, and under a result form with the largest output times $R$, divided by $R$ at the output. The timing how-to plots the per-output error of the FFT against the dense and FMM backends (Section 15).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
  - the backend name, and `"fft"` only for Toeplitz cases.
```
with:
```
  - the backend name, and `"fft"` only for Toeplitz cases with the same terms at every output (Section 11).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- the backend and its parameters: $p$, levels, shared or per-pair operators, and the far pairs that take rates of their own (Section 11);
```
with:
```
- the backend and its parameters: $p$, levels, shared or per-pair operators, and the far pairs that take rates of their own (Section 11); for the FFT its length, and what its error scales with (M6a);
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against dense, per output; the FMM also on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources, and its growth from $N = 10^4$ to $10^6$ (criterion 5, slow), with the Gaussian's per-pair operators at the width where they take most, at $\varepsilon = u$ and at the default `eps`; on every backend, zero terms outside the support even where the kernel is not zero;
- diagnostics: each warning of Section 13 at its bound and past it, a built-in on the grids its tests cover and on others, with parity, the warning before an error, and the line a warning names; `summary` on the dense backend, on the FMM and under parity, with moments shipped, cached and computed; `estimate_error` against the true error of six built-ins with $\theta = 0$, of the Abel kernel on a Log grid and of kernel 5 under parity, with data sets in columns and complex data, a missing declaration, its leading part, its errors with the grid they name, its warnings, and its plans kept, shared by threads, copied with the plan and listed by `summary`;
```
with:
```
- backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against the exact sums, per output, on the built-ins with a Toeplitz form, with data in columns and complex data, and against the dense backend on the full line of parity (M6a); the FMM also on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources, and its growth from $N = 10^4$ to $10^6$ (criterion 5, slow), with the Gaussian's per-pair operators at the width where they take most, at $\varepsilon = u$ and at the default `eps`; on every backend, zero terms outside the support even where the kernel is not zero;
- diagnostics: each warning of Section 13 at its bound and past it, a built-in on the grids its tests cover and on others, with parity, the warning before an error, and the line a warning names; `summary` on the dense backend, on the FMM, on the FFT with and without a result form, and under parity, with moments shipped, cached and computed; `estimate_error` against the true error of six built-ins with $\theta = 0$, of the Abel kernel on a Log grid and of kernel 5 under parity, with data sets in columns and complex data, a missing declaration, its leading part, its errors with the grid they name, its warnings, and its plans kept, shared by threads, copied with the plan and listed by `summary`;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- backends and timing, with the FFT comparison plotting the per-output error;
```
with:
```
- backends and timing, `example105_backends`: the Gaussian of example 1 on Uniform grids from 0 to 8 with 257 to 4097 points, planned on each backend, with the time to plan and to execute, and the error of each backend at every output, divided by the result. The dense and FMM backends miss each output by less than $10^{-14}$ of it, and the FFT misses the outputs near $y = 8$, down to $3 \times 10^{-19}$, by up to about 200 times their size. It takes under 10 s (M6a);
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after checks U and V in the notes, which extend check R to $k = 11$ to $19$, with outside points and earlier sites, and place the absorbers; M5c, `Sampled` kernels with the FMM interpolation and the extra families of their forms, with the minor items M5b left; M5d, grid ends that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), with the minor items M5c left; M5e, chain example 1 and criterion 6, with the split of `Sampled` kernels with extra families (Section 6.4) and the minor items M5d left. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```
with:
```
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after checks U and V in the notes, which extend check R to $k = 11$ to $19$, with outside points and earlier sites, and place the absorbers; M5c, `Sampled` kernels with the FMM interpolation and the extra families of their forms, with the minor items M5b left; M5d, grid ends that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), with the minor items M5c left; M5e, chain example 1 and criterion 6, with the split of `Sampled` kernels with extra families (Section 6.4) and the minor items M5d left. M6 gets several: M6a, the FFT backend and how-to example 5, on the backends; M6b, the other how-to examples; M6c, the pages of the docs, with the math page from the notes, the API reference, the changelog and the README; M6d, the wheels and the sdist, ready for the release, which the author publishes. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```

Run: `git diff --stat`
Expected: `.../superpowers/specs/2026-09-28-openconv-core-design.md | 16 +++++++++-------` and `1 file changed, 9 insertions(+), 7 deletions(-)`.

- [ ] **Step 4: Run every test**

Run: `systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `2076 passed in 3742.73s (1:02:22)`.

- [ ] **Step 5: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): M6a, the FFT backend and how-to example 5, and the split of M6"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that lists the tests and the module-level helpers that the branch adds; then run the same command again. Then the commit hooks pass or skip, and the new commit `docs(spec): M6a, the FFT backend and how-to example 5, and the split of M6`; `git status --short` prints nothing.
