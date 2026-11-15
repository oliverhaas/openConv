# M8a: The Product Route Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `oc.kernels.Sampled(values, grid=W, difference=True, ...)` plans on any data grid by trapezoid sums plus per-output windows (route B of the spec), and `oc.interpolate` moves samples to other points, so that the chain Abel, Abel, convolve runs on every grid.

**Architecture:** A new module `interpolate.py` holds one local Lagrange interpolant in $t$ of a grid (fits at $r = 0$ and below the first node, rows linear in the samples, logs for the kernel). A new module `product.py` plans $T$ as `Points` for the dense and FMM backends with the folded kernel from that interpolant, and $C$ as a sparse matrix of windows: tanh-sinh pieces split at $r = y_i$ and $r = 0$, minus $T$ on the window, minus Euler-Maclaurin terms at the window's inner ends. `Conv._plan` sends `Sampled` kernels with a grid to `product.plan` before `mirrors.resolve`; `execute` is unchanged.

**Tech Stack:** Python 3.14, numpy, scipy (sparse, special), pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (approved, 4af0f38), Sections 4 to 8, milestone M8a. Probes: `$SP/pipeline/window2.py` (windows, `em_weights`) and `$SP/pipeline/split_any2.py` (stencils, family fit, the DE map, route A).

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m8a-product-route` is a worktree at `$SP/wt-m8a`. M8a changes Python only: copy the `.so` files of `src/openconv/_core` from the main checkout (built from 4af0f38) into the worktree and run the main checkout's `.venv` with `PYTHONPATH=$SP/wt-m8a/src`. Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P8='systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
source $SP/flint.env  # commits run the hooks, which rebuild the core
cd $SP/wt-m8a
T="OPENCONV_TEST_CACHE=$SP/m8a/cache PYTHONPATH=$SP/wt-m8a/src $P8 /home/ohaas/phd/openConv/.venv/bin/python -m pytest -p no:cacheprovider -q"
```

## Global Constraints

- The parameters of the product route, from `order` and `eps` (spec 10, "left to the builder"): degree $p = $ `order` $+ 3$ (9 at the default order 6); window half-width $d = p + 1$; Euler-Maclaurin half-width $s = \lceil (p + 1)/2 \rceil + 1$ (terms $B_2$ to $B_{2s}$, 6 at order 6); tanh-sinh on $u \in [-4, 4]$ with step $1/16$ (129 nodes) where `eps` $< 10^{-10}$, else $1/8$ (65 nodes).
- Limits, each a module constant with a `ValueError` that names it: `MAX_DEGREE = 15` (so `order` $\le 12$ on the product route), `MAX_FIT = 64`, `MAX_HALF_WIDTH = 16`, `MAX_PIECE_NODES = 129`, `MAX_WINDOWS = 4`, and the grids' `MAX_NODES`.
- Non-goals raise `NotImplementedError` naming M8: homogeneous kernels with `grid=`, `support` other than `"all"` with `grid=`, data factors or families at points other than 0, result factors that are 0 or infinite at an output.
- No FFT path, no silent truncation: $\kappa$ past the ends of `W` is 0 only where the 16 samples at that end are below `eps` times the largest sample.
- Pytest turns every `UserWarning` into an error: tests that meet the check of spec 6.2 pass an `eps` the samples meet or catch the warning with `pytest.warns`.
- Existing plans do not change: every test of master passes unchanged, except the public-API listing that gains `interpolate`.

## Review Focus

1. **Outputs within a window of the grid start under parity** (small $y$ on Log, DoubleExp-like and Sinh grids, the image point $-y$ next to the range): accurate to the goal bounds. Rows $y < 10^{-6}$ in `test_exact_e_r_chain` (Task 5) and `test_small_outputs_under_parity` (Task 3).
2. **Kernel samples with noise** (an Abel plan's $g_a$ at the default `eps`): the plan warns once, names noise or coarse steps, and still plans. `test_check_warns_on_noisy_samples_and_plans` (Task 2).
3. **Grids that start at $r_0 > 0$ under parity** (Log, Uniform from $h/2$): the gap $[0, r_0]$ is integrated, and its fit stays bounded on Log grids where $r_0$ is tiny. `test_gap_under_parity` (Task 3).
4. **`output_shift` $\theta > 0$** (outputs between nodes, `estimate_error`'s coarse plans): the window at $r = y$ spans $d$ nodes on each side of $y$. `test_output_shift_matches_reference` (Task 3).
5. **Data grids through $r = 0$ without parity** (Uniform from $-L$): a window at $r = 0$ for data families, and $W$ must reach $x < 0$. `test_zero_window_without_parity` (Task 3).

---

### Task 1: The interpolant and `oc.interpolate`

**Files:**
- Create: `src/openconv/interpolate.py`
- Modify: `src/openconv/__init__.py` (export `interpolate`), `docs/reference/api.md` (the `__all__` line, a section `openconv.interpolate`), `tests/test_package.py:53` (the `__all__` list)
- Test: `tests/test_interpolate.py`, helper module `tests/radial.py` (`de_grid(rmax, h)`: the probe's DE map of `split_any2.py` as `Mapped`, from $r = 10^{-15}$; test modules import it as `from radial import de_grid`)

**Interfaces:**
- Produces:
  - `MAX_DEGREE = 15`, `FIT = 16`, `MAX_FIT = 64`, `TAIL = 16`, `GROWTH = 10.0`, `FAMILY_DEGREE = 3`, `ZONE = 1` (steps past $p$ for the family zone: points within $p + 1$ steps of $r = 0$).
  - `class Interpolant(grid: Grid, degree: int, form: Form | None = None)`: `.rows(r: np.ndarray, t: np.ndarray | None = None) -> sparse.csr_array` of shape `(r.size, grid.n)`, the linear weights of the interpolant at the points `r` (at `t` of the grid's map where given, to keep digits near the ends of $t$); rows past the last node are zero, the caller applies the tail rule; points below `low` raise `ValueError`. `.values(samples: np.ndarray, r, t=None, *, logs: bool = False) -> np.ndarray`: with `logs`, a stencil whose samples share one sign and are nonzero interpolates $\log \lvert v \rvert$; the fits take values. `.low: float`, the lowest point it takes: 0 where `grid.r[0] > 0` (the gap), else `grid.r[0]`.
  - `def interpolate(values: ArrayLike, grid: Grid, r: ArrayLike, form: Form | None = None, *, order: int = 6, eps: float = EPS) -> np.ndarray`, exported as `oc.interpolate`. `values` are samples as `execute` takes them under `data=form` ($f / S$), real or complex, shape `(n,)` or `(n, m)`; the result has shape `r.shape` or `r.shape + (m,)`.

Rules the code follows (spec 6.2):

- Stencil: the $p + 1$ nodes nearest the point in $t$, start index `clip(floor(u) - p // 2, 0, n - p - 1)` with `u = (t - t0) / h`; barycentric Lagrange weights in $u$.
- Family zone: where `grid.r[0] <= 0 <= grid.r[-1]` and the form has families (`form.extra`), points within $p + 1$ steps of $t(0)$ take a least-squares fit on the `max(FIT, unknowns + 2)` nodes nearest $t(0)$: a polynomial of degree $p$ in $t - t(0)$ plus each family (`Power.of(r)`) times a polynomial of degree `FAMILY_DEGREE` in $t - t(0)$.
- Gap: where `grid.r[0] > 0`, points $0 \le r < r_0$ take a least-squares fit in $r$ on the first `max(FIT, unknowns + 2)` nodes: a polynomial of degree $q$ plus each family times a polynomial of degree `min(FAMILY_DEGREE, q)`, where $q \le p$ is the largest degree with $\rho^q \le$ `GROWTH`, $\rho = x + \sqrt{x^2 - 1}$, $x = 1 + 2 r_0 / (r_{m-1} - r_0)$ over the $m$ fit nodes.
- Fit nodes past `MAX_FIT`, or more than the grid has, raise `ValueError`; so does `degree` outside `1..MAX_DEGREE` or `grid.n < degree + 1`.
- Form factors or families at points other than 0 raise `NotImplementedError` naming M8.
- `interpolate`: past the last node, zero where `max |values[-TAIL:]| < eps * max |values|`, else `ValueError` with the largest `r` asked and `grid.r[-1]`; non-finite samples raise `ValueError`.

- [ ] **Step 1: Write the failing tests** in `tests/test_interpolate.py`

```python
GRIDS = {  # each reaches r = 12 at a step where the degree-9 interpolant of a Gaussian holds 1e-11
    "uniform": oc.grids.Uniform(h=1 / 16, n=193, start=0.0),
    "sinh": oc.grids.Sinh(r0=0.5, h=1 / 32, n=125),
    "atomic": oc.grids.Atomic(r0=0.5, h=1 / 32, n=107),
    "log": oc.grids.Log(r0=1e-6, h=1 / 32, n=525),
    "de": de_grid(12.0, 1 / 32),
}

@pytest.mark.parametrize("name", GRIDS)
def test_interpolate_gives_the_samples_at_the_nodes(name):
    grid = GRIDS[name]; v = np.exp(-grid.r**2 / 2)
    assert np.abs(oc.interpolate(v, grid, grid.r) - v).max() <= 4 * MACHINE

@pytest.mark.parametrize("name", GRIDS)
def test_interpolate_is_accurate_at_midpoints(name):
    grid = GRIDS[name]; mid = grid.shifted(0.5).r[:-1]
    got = oc.interpolate(np.exp(-grid.r**2 / 2), grid, mid)
    assert np.abs(got - np.exp(-mid**2 / 2)).max() <= 1e-11

@pytest.mark.parametrize("name", ["uniform", "sinh", "atomic"])
def test_interpolate_with_its_form_resolves_r2_log_r(name):
    grid = GRIDS[name]; family = oc.Form(extra=[oc.power(2, at=0, logs=1)])
    f = lambda r: np.exp(-r) + r**2 * np.log(np.where(r > 0, r, 1)) * np.cos(r)
    mid = grid.shifted(0.5).r[:16]
    plain = np.abs(oc.interpolate(f(grid.r), grid, mid) - f(mid)).max()
    fitted = np.abs(oc.interpolate(f(grid.r), grid, mid, family) - f(mid)).max()
    assert fitted <= 1e-10 and plain >= 100 * fitted

def test_interpolate_fills_the_gap_below_a_log_grid():
    grid = GRIDS["log"]; r = np.array([0.0, 2.5e-7, 9e-7])
    assert np.abs(oc.interpolate(np.cos(grid.r), grid, r) - np.cos(r)).max() <= 1e-13

def test_interpolate_past_the_end_is_zero_where_the_samples_decayed(): ...  # Gaussian on "uniform", r = 13 -> 0.0
def test_interpolate_past_the_end_raises_where_they_did_not(): ...  # e^{-r/4}: ValueError naming 13 and 12
def test_interpolate_raises_below_the_grid(): ...  # Uniform(start=-1.0) at r = -2: ValueError
def test_interpolate_takes_complex_samples_and_columns(): ...  # (1 + 2j) * v stacked with v: shape (k, 2), each column right
def test_interpolate_rejects_forms_at_other_points(): ...  # Form(oc.power(-0.5, at=1.0)): NotImplementedError, "M8"
def test_interpolate_order_past_max_degree_raises(): ...  # order=13: ValueError naming MAX_DEGREE
def test_fit_past_max_fit_raises(monkeypatch): ...  # monkeypatch interpolate.MAX_FIT = 8, a form with a family: ValueError naming MAX_FIT
```

The bodies marked `...` assert exactly what their comment says.

- [ ] **Step 2: Run them to verify they fail**

Run: `eval $T tests/test_interpolate.py`
Expected: FAIL, `AttributeError: module 'openconv' has no attribute 'interpolate'` (or a collection error on the import of `openconv.interpolate`).

- [ ] **Step 3: Implement `src/openconv/interpolate.py`** with the interfaces and rules above; export `interpolate` in `openconv/__init__.py` (`__all__` sorted: `["Conv", "Form", "Kernel", "Term", "grids", "interpolate", "kernels", "log", "power"]`), update `tests/test_package.py:53` and the `oc.__all__` line of `docs/reference/api.md`, and add a section `## openconv.interpolate` to `api.md` with one runnable block (a Log grid's samples moved to a Uniform grid's nodes) and the rules of spec 6.2 in four lines.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `eval $T tests/test_interpolate.py tests/test_package.py`
Expected: PASS. A bound that misses by less than 10 times is a ruling (ledger the measured error and the new bound); more than that is a bug.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/interpolate.py src/openconv/__init__.py tests/test_interpolate.py tests/radial.py tests/test_package.py docs/reference/api.md
git commit -m "feat: interpolate samples on any grid"
```

---

### Task 2: `Sampled(grid=)` and the kernel interpolant

**Files:**
- Modify: `src/openconv/kernels/sampled.py` (`grid` field and its checks)
- Create: `src/openconv/product.py` (`Kappa`, the constants)
- Test: `tests/test_product.py`

**Interfaces:**
- Consumes: `Interpolant`, `TAIL`, `MAX_DEGREE` from Task 1.
- Produces:
  - `Sampled.__init__(..., form=None, grid: Grid | None = None)`; attribute `Sampled.grid: Grid | None`. With a grid: `TypeError` if not a `Grid`; `NotImplementedError` naming M8 for `homogeneous=` or `support != "all"`; `ValueError` if `len(values) != grid.n`, or if `parity` is given and `grid.r[0] < 0` ("a kernel with parity takes samples at x >= 0"). Without a grid nothing changes.
  - `product.degree(order: int) -> int` ($p$, `ValueError` naming `MAX_DEGREE` past it).
  - `class product.Kappa(kernel: Sampled, degree: int, eps: float)`: `__call__(x: np.ndarray) -> np.ndarray`, $\kappa(x) = S_\kappa(x)\, v(x)$ with the kernel form's factors $S_\kappa$ and the interpolant $v$ of the samples (logs where a stencil has one sign, the form's families in the fit); with parity $P_\kappa$, $\kappa(x) = P_\kappa\, \kappa(\lvert x \rvert)$ for $x < 0$; past either end of `W`: 0 where the `TAIL` samples at that end are below `eps` times the largest, else NaN (the FMM then takes such pairs in its near field). `.reach() -> tuple[float, float]`: the range of $x$ where $\kappa$ is defined without NaN. `.check() -> str | None`: compares the interpolants of degree $p$ and $p - 2$ (fits included) at the midpoints of `W`; past `eps * max|v| + 4 * MACHINE * LEBESGUE[p] * max|stencil|` it returns the warning text, which names the worst $x$ and the causes "a kink, a jump, a family that the form does not declare, noise in the samples, or steps of W too coarse for eps"; else None.

- [ ] **Step 1: Write the failing tests** in `tests/test_product.py`

```python
@pytest.mark.parametrize(("kwargs", "error", "words"), [
    ({"homogeneous": 0.0}, NotImplementedError, "M8"),
    ({"difference": True, "support": "r > y"}, NotImplementedError, "M8"),
    ({"difference": True, "values": np.ones(5)}, ValueError, "samples"),
    ({"difference": True, "parity": "even", "grid": oc.grids.Uniform(h=0.1, n=21, start=-1.0)}, ValueError, "x >= 0"),
])
def test_sampled_on_its_own_grid_checks_its_arguments(kwargs, error, words): ...

def test_kernel_keeps_relative_digits_in_its_tail():
    W = oc.grids.Log(r0=1e-6, h=1 / 64, n=1270)  # to r = 7
    kappa = Kappa(Sampled(np.exp(-W.r**2), grid=W, difference=True, parity="even"), 9, EPS)
    x = W.shifted(0.5).r[(W.r > 5.5)[:-1]]
    assert np.abs(kappa(x) / np.exp(-x**2) - 1).max() <= 1e-13

def test_odd_kernel_changes_sign_at_negative_x(): ...  # kappa(-x) == -kappa(x) on W's midpoints
def test_kernel_past_its_grid_is_nan_unless_the_samples_decayed(): ...  # e^{-x}: nan past W.r[-1] = 10; e^{-x^2}: 0.0
def test_check_warns_for_a_kink(): ...  # (1 - x)_+ on Uniform(1/16) to x = 4, eps 1e-12: text names x within 1/16 of 1
def test_check_stays_silent_for_ga_with_its_family(): ...  # 2xK1(x) on Sinh(0.5, 1/64) to 73 with r^2 log r, eps 1e-12: None
def test_check_warns_on_noisy_samples_and_plans(): ...  # Review Focus 2: ga from an Abel plan, default eps: one warning naming noise, then the Conv plan of Task 3 executes (xfail(strict=True) until Task 3 lands)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `eval $T tests/test_product.py`
Expected: FAIL at the import of `openconv.product` or on `grid=` (`TypeError: unexpected keyword argument 'grid'`).

- [ ] **Step 3: Implement** the `grid` field in `Sampled` and `product.Kappa`, `product.degree` and the constants `MAX_DEGREE` (re-exported from `interpolate`), `MAX_HALF_WIDTH = 16`, `MAX_PIECE_NODES = 129`, `MAX_WINDOWS = 4`, `LEBESGUE` (the Lebesgue constants of the centered stencils of degree 1 to 15, computed once at import). `bind` raises `TypeError` for a kernel with a grid ("the plan takes such kernels by the product route").

- [ ] **Step 4: Run the tests to verify they pass**

Run: `eval $T tests/test_product.py tests/test_sampled.py`
Expected: PASS, with the noisy-samples test reported XFAIL.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/kernels/sampled.py src/openconv/product.py tests/test_product.py
git commit -m "feat: sampled kernels on a grid of their own"
```

---

### Task 3: The product planner: $T$, windows and $C$

**Files:**
- Modify: `src/openconv/product.py` (`plan`, `Product`, `Folded`, `windows`, `tanh_sinh`, `em_weights`), `src/openconv/plan.py` (`Conv._plan` dispatch, `_plan_coarse`), `src/openconv/diagnostics.py` (`Report.lines`, `summary`)
- Test: `tests/test_product.py`; `tests/radial.py` gains `ga`, `chain` and `FAMILY` (below)

**Interfaces:**
- Consumes: `Interpolant` (Task 1); `Kappa`, `degree` (Task 2); `backends.Points`, `Layout`, `choose`, `NotFiniteError`; `trapezoid.diagonal`; `Map.ratio`.
- Produces:
  - `class product.Folded(kappa: Kappa, sign: int | None)`: picklable, `__call__(y, r) -> np.ndarray` gives $\kappa(y - r)$, plus `sign` $\cdot\, \kappa(y + r)$ where `sign` is not None.
  - `@dataclass product.Product`: `points: Points`, `corrections: sparse.csr_array`, `y: np.ndarray`, `lines: tuple[str, ...]`, `messages: list[str]`.
  - `def product.plan(kernel: Sampled, grid: Grid, theta: float, *, order: int, eps: float, parity: str | None, data: Form | None, result: Form | None) -> Product`.
  - `def product.windows(grid: Grid, i: np.ndarray, theta: float, d: int, s: int, *, folded: bool) -> list[list[tuple[int, int]]]`: per output, the node ranges of its windows after snapping and merging.
  - `def product.tanh_sinh(step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: for a unit piece, the distances of the nodes from its lower and upper end and the weights.
  - `def product.em_weights(s: int) -> np.ndarray`: the $2s + 1$ weights on nodes $e - s .. e + s$ that give $\sum_{k=1}^{s} \frac{B_{2k} h^{2k}}{(2k)!} g^{(2k-1)}(t_e)$ in units of $h$ (the probe's `em_weights`).
  - `Report.lines: tuple[str, ...] = ()`; `summary` prints them in place of the block of weight classes and origins where they are set.

The plan (spec 6.1 to 6.5), for outputs $y_i = \varphi(t_0 + (i + \theta) h)$:

- Fold: with `parity`, $K = \kappa(y - r) + P \kappa(y + r)$, $P = \pm 1$ the data parity, integrated over $[0, r_{n-1}]$; `grid.r[0] < 0` raises `ValueError`. Without, $K = \kappa(y - r)$ over $[r_0, r_{n-1}]$.
- Reach: the plan computes the offsets it needs, $y_i - r_j$ and under parity $y_i + r_j$ (and $\lvert\cdot\rvert$ for a kernel with parity), and raises `ValueError` where they leave `kappa.reach()`, naming the largest offset needed, the end of `W`, and, without kernel parity, that `W` must hold $x < 0$.
- $T$: `Points(targets=y, sources=grid.r, weights=w, kernel=Folded(...), left_out=pairs with r_j == y_i where K is not finite, scale=None, curves=(diagonal,) + (image,) if folded, layout=Layout(grid.t0, grid.h, theta))`, $w_j = h_j \varphi'(t_j)$ with $h_j = h/2$ at both ends and $h$ inside. `image(s) = map.inverse(-map.phi(real(s)) + 0j)`. The backend comes from `backends.choose(backend, points, eps)`; `"fft"` raises `ValueError` ("the product route has no FFT path").
- Windows per output (`windows`): at $r = y_i$, nodes $i - d$ to $i + d + [\theta > 0]$; at the grid start (under parity from $r = 0$) and at the grid end, $d$ nodes each, always; without parity on grids with $r_0 < 0 < r_{n-1}$, $d$ nodes on each side of the node nearest $t(0)$. An end within $s$ nodes of a grid end moves to it; windows less than $2s + 1$ nodes apart merge; more than `MAX_WINDOWS` per output raise `ValueError`.
- Window rows of $C$: $C_i = E_i - T_{i,\text{win}} - \sum_k c_k [g^{(2k-1)}(t_L) - g^{(2k-1)}(t_R)]$ per window $[t_L, t_R]$, with $g_j = w'_j K(y_i, r_j)$ ($w'_j = \varphi'(t_j)$, the trapezoid's $T$ values on the window as $T$ computes them, left-out pairs 0) and the term dropped at an end that is a grid end. $E_i$: tanh-sinh on the pieces of the window, cut at $\tau_i = t_0 + (i + \theta) h$, at $t(0)$ for the window at $r = 0$, and, under parity on grids with $r_0 > 0$, a piece $[0, r_0]$ in $r$; at each point $q$, weight $\cdot\, \varphi'(t_q) K(y_i, r_q)$ times the row of `Interpolant(grid, p, data).rows(r_q, t_q)`. Near $\tau_i$, $y_i - r_q$ = `map.ratio(t_q, tau_i) * (tau_i - t_q)` with $\tau_i - t_q$ the node's distance from the piece end; in the gap piece, $y_i - r_q = (y_i - r_0) + \delta_q$.
- Assembly: all outputs at once in chunks of `CHUNK = 256` outputs, as sparse products (points of a chunk x data nodes); no Python loop per output.
- `Conv._plan`: `isinstance(kernel, Sampled) and kernel.grid is not None` takes `product.plan` before `mirrors.resolve` and sets `self._n`, `self.y`, `self._backend`, `self._corrections`, `self._mirror = None`, `self._void` and `self._zeros` to empty int arrays, `self._report = Report({}, {}, timings, (), "product route in Python", lines)`; it returns `product.messages`. `_plan_coarse` skips the parity start check for the product route.
- `lines`: `"route: product (spec M8)"`, `f"windows per output: {low} to {high}, half-width {d}, Euler-Maclaurin to B_{2s}, tanh-sinh {nodes} nodes per piece"`, `f"interpolation: degree {p}, check {'passed' if ... else 'warned at x = ...'}"`.

- [ ] **Step 1: Write the failing tests** in `tests/test_product.py`

```python
# tests/radial.py
def ga(x): return np.where(x == 0, 2.0, 2 * np.abs(x) * k1(np.maximum(np.abs(x), 1e-300)))
def chain(y): return np.pi**2 / 4 * np.exp(-y) * (3 + 3 * y + y**2)
FAMILY = oc.Form(extra=[oc.power(2, at=0, logs=1)])

# tests/test_product.py
G = oc.grids.Sinh(r0=0.5, h=1 / 64, n=319)  # to r = 36
W = oc.grids.Sinh(r0=0.5, h=1 / 64, n=364)  # to r = 73

@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_exact_samples_give_the_e_r_chain_on_a_sinh_grid(backend):
    kernel = oc.kernels.Sampled(ga(W.r), grid=W, difference=True, parity="even", form=FAMILY)
    conv = oc.Conv(kernel, G, parity="even", data=FAMILY, backend=backend, eps=1e-12)
    out = conv.execute(ga(G.r)); keep = G.r < 30
    assert np.abs(out - chain(G.r))[keep].max() <= 1e-12

def test_output_shift_matches_reference(): ...  # Review Focus 4: output_shift=0.5, outputs conv.y: <= 1e-12
def test_small_outputs_under_parity(): ...  # Review Focus 1: Log(1e-13, 1/64) G and W, no forms; y < 1e-6 rows: <= 1e-12
def test_gap_under_parity(): ...  # Review Focus 3: Uniform(1/32, start=1/64) parity even, Gaussian chain; and Log as above: <= 1e-12
def test_zero_window_without_parity(): ...  # Review Focus 5: Uniform(1/16, start=-36) G, W from -73 to 73, no parity, FAMILY data: <= 1e-8
def test_kernel_without_parity_needs_negative_x(): ...  # W from 0, parity=None on G through 0: ValueError "x < 0"
def test_short_kernel_grid_raises(): ...  # W to 40 with e^{-x/4} samples: ValueError naming 72 and 40
def test_fft_backend_raises(): ...  # backend="fft": ValueError "no FFT path"
def test_summary_names_the_product_route(): ...  # "route: product" and "degree 9" in conv.summary()
def test_product_plan_survives_pickle_and_deepcopy(): ...  # pickle.loads(pickle.dumps(conv)).execute(f) == conv.execute(f)
def test_max_windows_raises(monkeypatch): ...  # product.MAX_WINDOWS = 1: ValueError naming MAX_WINDOWS
def test_max_half_width_raises(monkeypatch): ...  # product.MAX_HALF_WIDTH = 8: ValueError naming MAX_HALF_WIDTH
def test_max_piece_nodes_raises(monkeypatch): ...  # product.MAX_PIECE_NODES = 64 at eps 1e-12: ValueError naming MAX_PIECE_NODES
```

Remove the `xfail` of `test_check_warns_on_noisy_samples_and_plans` in the same step.

- [ ] **Step 2: Run them to verify they fail**

Run: `eval $T tests/test_product.py`
Expected: FAIL; the plan raises `TypeError` from `bind` (Task 2) for kernels with a grid.

- [ ] **Step 3: Implement** `product.plan` and its parts, the dispatch in `Conv._plan`, the skip in `_plan_coarse` and `Report.lines`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `eval $T tests/test_product.py tests/test_plan.py tests/test_diagnostics.py`
Expected: PASS. Then the whole default suite, `eval $T -n 8 > $SP/m8a/suite3.log 2>&1; tail -3 $SP/m8a/suite3.log`: no failures.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/product.py src/openconv/plan.py src/openconv/diagnostics.py tests/test_product.py tests/radial.py
git commit -m "feat: plan sampled kernels on their own grid by product integration"
```

---

### Task 4: Forms on the product route

**Files:**
- Modify: `src/openconv/product.py` (data factors, result factors), `docs/reference/api.md` (`grid=` of `Sampled`), `docs/reference/changelog.md` (one entry under Forms and chains)
- Test: `tests/test_product.py`

**Interfaces:**
- Consumes: `product.plan` (Task 3), `Form.__call__`, `Power.of`.
- Produces: no new names. `plan` with `data` multiplies the weights of $T$ and every window point by $S(r)$ (a weight is 0 where $S$ is not finite, the windows integrate there), and the data interpolant takes `data`'s families; with `result`, `points.scale` and the rows of $C$ take $1 / R(y_i)$.

- [ ] **Step 1: Write the failing tests** in `tests/test_product.py`

```python
def test_data_factor_at_zero_enters_t_and_the_windows():
    # f = r^{-1/2} e^{-r} given as f / S with S = r^{-1/2}; kernel e^{-x^2} on W; reference by route A (scipy quad split at 0 and y)
    ...  # max error <= 1e-11 on Sinh(0.5, 1/64)

def test_result_factor_divides_each_output(): ...  # result Form(oc.power(1, at=0)) on a grid from r0 > 0: out * y == plain plan's out
def test_result_factor_zero_at_an_output_raises(): ...  # same factor on a grid with an output at y = 0: NotImplementedError "M8"
def test_data_form_at_other_points_raises(): ...  # data Form(oc.power(-0.5, at=1.0)): NotImplementedError "M8"
```

- [ ] **Step 2: Run them to verify they fail**

Run: `eval $T tests/test_product.py -k "factor or form"`
Expected: FAIL (forms ignored: wrong values, no error).

- [ ] **Step 3: Implement** the data and result factors and the `NotImplementedError`s; document `grid=` in the `Sampled` section of `api.md` (one runnable block: a Gaussian sampled on a Log grid, planned on a Sinh grid) and add the changelog entry: "Kernels from samples on a grid of their own: `Sampled(values, grid=W, difference=True)` plans on any data grid, and `oc.interpolate` moves samples to other points, so that a chain of Abel transforms and a convolution runs on Sinh, Atomic, Log and mapped grids. Plans in Python for now."

- [ ] **Step 4: Run the tests to verify they pass**

Run: `eval $T tests/test_product.py tests/test_package.py`
Expected: PASS (the docs test runs the new blocks of `api.md`).

- [ ] **Step 5: Commit**

```bash
git add src/openconv/product.py tests/test_product.py docs/reference/api.md docs/reference/changelog.md
git commit -m "feat: data and result forms on the product route"
```

---

### Task 5: The chains of goals 2 and 3

**Files:**
- Test: `tests/test_chains.py` (new), with `de_grid`, `ga`, `chain` and `FAMILY` from `tests/radial.py`

**Interfaces:**
- Consumes: everything above; `oc.kernels.abel()`, `gaussian(sigma)`, `exponential(kappa)`; `Conv.estimate_error`.

Grids, as in spec 2: data grids reach $r = 36$, kernel grids $r = 73$, outputs below $r = 30$ count. Uniform $h = 1/8$ (`start=0`), Sinh and Atomic $r_0 = 1/2$, $h = 1/64$ (`t0 = 0`), Log $r_0 = 10^{-13}$, $h = 1/64$, the DE map ($r_0 = 1/2$, from $r = 10^{-15}$) as `Mapped` at $h = 1/128$. Uniform, Sinh and Atomic declare `FAMILY` for data and kernel; Log and DE none. `eps` is `1e-8` on Uniform and `1e-12` elsewhere (the check of spec 6.2 at the default `eps` warns on Abel-computed $g_a$).

- [ ] **Step 1: Write the tests**

```python
BOUND = {"uniform": 2e-8, "sinh": 1e-12, "atomic": 1e-12, "log": 1e-12, "de": 1e-13}  # goal 2

@pytest.mark.parametrize("name", GRIDS)
def test_exact_e_r_chain(name):  # goal 2, on every grid
    ...  # Sampled(ga(W.r), grid=W, parity="even"), Conv(..., G, parity="even").execute(ga(G.r)); max over y < 30 <= BOUND[name]

@pytest.mark.parametrize("name", GRIDS)
def test_abel_then_convolve_e_r_chain(name):  # goal 3
    ...  # fa = Conv(abel(), G, result=form).execute(exp(-G.r)), ga likewise on W; chain error <= 10 * max |fa - 2rK1(r)|

@pytest.mark.parametrize("name", GRIDS)
def test_abel_then_convolve_gaussian_chain(name):  # goal 3
    ...  # f = g = e^{-r^2}: fa = sqrt(pi) e^{-y^2}, result pi sqrt(pi / 2) e^{-y^2 / 2}; <= 10 * max |fa error| + 1e-14

@pytest.mark.parametrize("builtin", [oc.kernels.gaussian(1.0), oc.kernels.exponential(1.0)])
def test_sampled_agrees_with_its_builtin(builtin):  # spec 7
    ...  # G = Uniform(1/16, 257, start=0), W = Uniform(1/16, 513, start=0), parity "even", data e^{-r^2/2}, eps 1e-12;
    # kappa samples builtin(W.r, 0 * W.r); |a - b| <= 10 * max(est_a, est_b) + 100 * MACHINE * max |a|

def test_route_a_reference_for_a_kernel_without_closed_form():  # spec 7
    ...  # g = 1/(1 + r^2)^2, ga = pi / (2 (1 + x^2)^{3/2}) sampled on Sinh W; data 2rK1 on Sinh G with FAMILY;
    # reference: scipy.integrate.quad over [0, y] and [y, 36] of fa(r) (ga(y - r) + ga(y + r)), epsabs 1e-15, at 12 outputs; <= 1e-12
```

Rows whose plans take longer than 10 s on the quiet machine get `pytest.mark.slow` (ledger which).

- [ ] **Step 2: Run them**

Run: `eval $T tests/test_chains.py -m ""`
Expected: PASS. A row that misses its goal bound is a finding against Tasks 1 to 4: debug it (systematic-debugging) before any change of bound; goal bounds are the spec's and do not move.

- [ ] **Step 3: Commit**

```bash
git add tests/test_chains.py
git commit -m "test: chains of Abel transforms and a convolution on every grid"
```

---

### Task 6: Measure

**Files:**
- Create: `$SP/m8a/timing.py` (not committed)
- Modify: the ledger only

- [ ] **Step 1: Time plans and execute** on a quiet machine (no suite running), interleaved, best of 5: the $e^{-r}$ chain's convolution on Sinh grids at $n = 2000$ and $10^4$, dense and FMM; plan time split into $T$, windows and backend set-up (`Report.timings`), and `execute` of one column. Compare `execute` with `oc.kernels.exponential(1.0)` on the same Uniform grid and backend (the M8c gate is "within 2 times").

Run: `$P8 nice --adjustment=19 /home/ohaas/phd/openConv/.venv/bin/python $SP/m8a/timing.py`
Expected: a table of plan and execute times; ledger it as `Task 6: timings ...`, with the M8c gates it implies (spec 8: core plan at least 10 times faster than these Python plans at $n = 2000$).

- [ ] **Step 2: Full suite, ty, ruff**

Run: `eval $T -n 8 > $SP/m8a/suite6.log 2>&1; tail -3 $SP/m8a/suite6.log; uv run ty check src; uv run ruff check src tests`
Expected: all pass; the suite counts 4675 + the new tests passed.
