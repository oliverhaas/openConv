# M8d: Docs and Examples Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A chain example on every grid, the table of spec Section 3 in the docs, and a how-to for a kernel from samples on a grid of its own, so that a reader can run the chain "Abel f, Abel g, convolve" on any built-in grid from the docs alone.

**Architecture:** Two new example scripts with their docs pages and checks in `tests/test_examples.py`: chain example 3 (`example203_chains_on_every_grid.py`) and how-to example 7 (`example107_sampled_on_its_grid.py`). The guide pages get the table of what each grid needs at its ends (`grids.md`), a section on samples on a grid of their own with the advice on `eps` (`declaring-kernels.md`), and links; the changelog counts the new examples. No change under `src/`.

**Tech Stack:** Python 3.14, NumPy, SciPy, matplotlib, mkdocs-material, pytest.

**Spec:** `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (approved, 4af0f38), Section 3 (the table) and milestone M8d in Section 8. Probes: `$SP/m8d/draft/example203_chains_on_every_grid.py` and `$SP/m8d/draft/example107_sampled_on_its_grid.py` (the computations of both examples, without plots), `$SP/m8d/eps_probe.py` (which `eps` the check of the samples accepts on each grid).

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m8d-docs-examples` is a worktree at `$SP/wt-m8d` with its own `.venv` (`uv sync` builds the core). Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P8='systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
source $SP/flint.env
cd $SP/wt-m8d
T="OPENCONV_TEST_CACHE=$SP/m8d/cache PYTHONPATH=$SP/wt-m8d/src $P8 .venv/bin/python -m pytest -p no:cacheprovider -q"
```

## Global Constraints

- No change under `src/`. A docs claim that the code contradicts is a ruling, not a code change.
- Example rules (`tests/test_examples.py`): the name `example1NN_*.py` for a how-to, `example2NN_*.py` for a chain; a module docstring; `error`, a NumPy array of errors against a closed form, below `BOUND = 1e-8`; `plt.savefig("<stem>.png", dpi=150)` before `plt.show()`; a docs page `docs/examples/exampleNNN.md` that holds `--8<-- "examples/<file>"`; an entry in `docs/examples/index.md` and in the nav of `mkdocs.yml`.
- pytest turns a `UserWarning` into an error. An example lets none escape: it records the warning it shows with `warnings.catch_warnings(record=True)`, and it silences the coverage warning of `abel()` on Sinh and DoubleExp grids only around the Abel plans, with a comment that the closed form checks them.
- Numbers on a page: the page test runs the code blocks of each guide page in order and compares the numbers of each printed line with "largest" in it, in order, with the numbers of the paragraph after the block (within a factor of 3); each line of a `text` block is a line of output of the block before it (but `plan time`, and in pure mode `weights:` and `planner:`). Example pages are not run; their numbers come from the run of the script, rounded as it prints them.
- Tests: no comments in test files, docstrings of 3 lines or fewer, one suite at a time. `mkdocs build --strict` passes. `ty check src tests` before the merge.

## Review Focus

1. **The default `eps` with samples exact to rounding:** the check of the samples warns at $10 \epsilon_{\text{mach}}$ on Uniform, Sinh and Atomic grids (`$SP/m8d/eps_probe.py`: Sinh and Atomic with $h = 1/64$, $r_0 = 1/2$ pass from $10^{-12}$, Uniform with $h = 1/16$ from $10^{-10}$; Log and DoubleExp pass at the default). A reader who copies a page without `eps` gets that warning. The pages pass `eps` and say why (Task 3: the page test runs the code under `error::UserWarning`, so a warning fails it).
2. **A data grid whose doubled range passes the end of W:** the plan reads the kernel up to $y + r$, twice the data range under parity. Example 107 takes data to 37.1 and W to 73.7, so the plan reads past W where the samples have decayed (counts as 0); the page states the rule and the `ValueError` where they have not (Task 3).
3. **Pure mode:** with `OPENCONV_PURE=1` the summary of a product plan differs in its `planner:` line only, which the page test exempts. Task 3 runs the page test of `declaring-kernels.md` in pure mode too.
4. **The first run with an empty cache:** the docs index lists the examples whose first run is slow. Both new examples run in about 1 s and 2 s with an empty `OPENCONV_CACHE_DIR` (probes), so they stay off that list; Tasks 1 and 2 time them cold.
5. **A Log or DoubleExp data grid with forms:** the table says those grids need no family at $r = 0$; example 203 runs them without forms. The check in Task 1 bounds their errors below $10^{-11}$, so a regression that needs the forms fails it.

---

### Task 1: Chain example 3, the chain on every grid

**Files:**
- Create: `examples/example203_chains_on_every_grid.py`, `docs/examples/example203.md`
- Modify: `tests/test_examples.py` (a check in `LESSONS`), `docs/examples/index.md` (Chain examples), `mkdocs.yml` (nav after `examples/example202.md`)

**Interfaces:**
- Produces: the script's names `cases` (dict: grid name to `(grid, own, form, eps)`), `errors` (dict: grid name to error array), `error` (`np.concatenate` of `errors`); the page `docs/examples/example203.md`, which Task 3 links.

- [ ] **Step 1: Write the check**

In `tests/test_examples.py`:

```python
def chains_on_every_grid(names, _out):
    errors = names["errors"]
    assert max(errors[name].max() for name in ("Sinh", "Atomic", "Log", "DoubleExp")) < 1e-11
```

and `"203": chains_on_every_grid` in `LESSONS`.

- [ ] **Step 2: Write the script**

From `$SP/m8d/draft/example203_chains_on_every_grid.py`, without its timing. Module docstring: "Chain example 3: the projections of e^-r, each the result of an Abel transform, convolved on the line, on each of the five grids. The kernel is a Sampled kernel on a grid of its own." The cases, data grid to about 36 and kernel grid `own` to about 73 (the plan reads the kernel up to $y + r$):

| name | data grid | `own` | form | eps |
|---|---|---|---|---|
| Uniform | `Uniform(h=1/16, n=577)` | `Uniform(h=1/16, n=1169)` | `family` | `1e-10` |
| Sinh | `Sinh(r0=0.5, h=1/64, n=320)` | `Sinh(r0=0.5, h=1/64, n=365)` | `family` | `1e-12` |
| Atomic | `Atomic(r0=0.5, h=1/64, n=276)` | `Atomic(r0=0.5, h=1/64, n=321)` | `family` | `1e-12` |
| Log | `Log(r0=1e-13, h=1/64, n=2147)` | `Log(r0=1e-13, h=1/64, n=2192)` | `None` | `1e-12` |
| DoubleExp | `DoubleExp(r0=0.5, h=1/128, n=935)` | `DoubleExp(r0=0.5, h=1/128, n=1023)` | `None` | `1e-12` |

with `family = oc.Form(extra=[oc.power(2, at=0, logs=1)])`, the family $y^2 \log y$ of the Abel transform of $e^{-r}$, which the grids with a linear map at $r = 0$ need and the Log and DoubleExp grids do not (comments say so, and that `eps` is the accuracy of the samples on the steps of `own`). Per case: the Abel plans on `grid` and on `own` with `result=form` inside `warnings.catch_warnings()` with `filterwarnings("ignore", "the accuracy tests of abel")`; `oc.kernels.Sampled(samples, grid=own, difference=True, parity="even", form=form)`; `oc.Conv(kernel, grid, parity="even", data=form, eps=eps)`; the reference $\frac{\pi^2}{4} e^{-y} (3 + 3y + y^2)$; print `f"{name}: {grid.n} nodes, largest error {errors[name].max():.1e}"`. Plot: top, `semilogy` of the reference and, dashed, the result of each grid; bottom, `semilogy` of the error of each grid with a legend; save `example203_chains_on_every_grid.png`.

- [ ] **Step 3: Run the example tests: the page check fails**

Run: `eval $T tests/test_examples.py -k example203`
Expected: `test_example_plots_its_result_against_its_reference[example203...]` PASS, `test_example_has_its_docs_page[example203...]` FAIL with `FileNotFoundError` (no page yet).

- [ ] **Step 4: Write the page, the index entry and the nav entry**

`docs/examples/example203.md` in the format of `example202.md`: title, a paragraph on the chain (two Abel transforms, $f = g = e^{-r}$, and the convolution of the projections on the line, $\frac{\pi^2}{4} e^{-y} (3 + 3y + y^2)$, the kernel a Sampled kernel on a second grid of the same kind, twice as long), the largest error per grid as the script prints it (probe: Uniform $1.5 \times 10^{-10}$, Sinh $2.2 \times 10^{-12}$, Atomic $3.5 \times 10^{-12}$, Log $2.3 \times 10^{-12}$, DoubleExp $3.5 \times 10^{-14}$), which grids declare the family and why (link `../grids.md#ends-on-the-product-route`, which Task 3 writes), the image, the source block. Index: `- [example203_chains_on_every_grid](example203.md): chain example 3, two Abel transforms and a convolution on each of the five grids, with a kernel from samples on a grid of its own.` Nav: `- examples/example203.md` after `examples/example202.md`.

- [ ] **Step 5: Run the example tests and time the script cold**

Run: `eval $T tests/test_examples.py -k example203` then `rm -rf $SP/m8d/coldcache && OPENCONV_CACHE_DIR=$SP/m8d/coldcache $P8 bash -c 'time .venv/bin/python examples/example203_chains_on_every_grid.py'` in a scratch folder.
Expected: 2 passed; the script prints five lines with the errors of the probe and takes a few seconds (below 30 s keeps it off the slow list of the index).

- [ ] **Step 6: Commit**

```bash
git add examples/example203_chains_on_every_grid.py docs/examples/example203.md docs/examples/index.md mkdocs.yml tests/test_examples.py
git commit -m "docs: chain example 3, the chain on every grid"
```

### Task 2: How-to example 7, a kernel from samples on a grid of its own

**Files:**
- Create: `examples/example107_sampled_on_its_grid.py`, `docs/examples/example107.md`
- Modify: `tests/test_examples.py` (a check in `LESSONS`), `docs/examples/index.md` (How-to examples), `mkdocs.yml` (nav after `examples/example106.md`)

**Interfaces:**
- Produces: the script's names `error` (the declared plan), `estimate` (`estimate_error` of the plan without the data family), `moved_error` (the result moved onto a Uniform grid); the page `docs/examples/example107.md`, which Task 3 links.

- [ ] **Step 1: Write the check**

```python
def sampled_on_its_grid(names, out):
    assert "not smooth" in next(line for line in out.splitlines() if line.startswith("without the kernel family"))
    assert names["error"].max() < 1e-12
    assert names["moved_error"].max() < 1e-12
    assert 2.5 < np.nanmedian(names["estimate"].order) < 3.5
```

and `"107": sampled_on_its_grid` in `LESSONS`.

- [ ] **Step 2: Write the script**

From `$SP/m8d/draft/example107_sampled_on_its_grid.py`: `own = Atomic(r0=0.5, h=1/64, n=321)` (W, to 73.7), `grid = Sinh(r0=0.5, h=1/64, n=321)` (to 37.1; $n - 1$ divisible by 4, so `estimate_error` uses every node), `family` as in Task 1, `eps = 1e-12`, the samples $2|x| K_1(|x|)$ from SciPy, `plan(kernel_form, data_form)`. It prints the `route`, `windows`, `interpolation` and `planner` lines of `summary()`, then the four lines `declared: largest error ...`, `without the kernel family: <the warning>` and `... largest error ...`, `without the data family: largest error ..., estimated ..., median order ...`, `on a Uniform grid: largest error ...` (`oc.interpolate(result, conv.output_grid, uniform.r, order=6, eps=eps)` onto `Uniform(h=1/8, n=241)`). Plot: top, `semilogy` of the error of the three plans and, as dots, the estimate of the plan without the data family; bottom, its order (`semilogx`, as in example 106); save `example107_sampled_on_its_grid.png`.

- [ ] **Step 3: Run the example tests: the page check fails**

Run: `eval $T tests/test_examples.py -k example107`
Expected: the plot test PASS, `test_example_has_its_docs_page[example107...]` FAIL with `FileNotFoundError`.

- [ ] **Step 4: Write the page, the index entry and the nav entry**

`docs/examples/example107.md` in the format of `example106.md`: what `grid=` does; the numbers the script prints (probe: declared $1.8 \times 10^{-13}$; without the kernel family the check warns near $x = 0.007$ and the plan misses by $2.4 \times 10^{-8}$; without the data family it misses by $2.4 \times 10^{-8}$ with no warning, and `estimate_error` gives $2.4 \times 10^{-8}$ with median order 3.0, the order of a family $r^2 \log r$ left out; on the Uniform grid $8.2 \times 10^{-14}$); why `eps = 1e-12` (at the default eps the check warns for these exact samples: the interpolant of degree 9 holds them to about $10^{-13}$, and the steps of W set that); link `../declaring-kernels.md#samples-on-a-grid-of-their-own`. Index: `- [example107_sampled_on_its_grid](example107.md): how-to example 7, a kernel from its samples on a grid of its own, with its family declared and left out, and the result moved onto another grid.` Nav after `examples/example106.md`.

- [ ] **Step 5: Run the example tests and time the script cold**

Run: `eval $T tests/test_examples.py -k "example107 or example203"` and the cold run as in Task 1.
Expected: 4 passed; the printed numbers as in the probe; about 1 s cold.

- [ ] **Step 6: Commit**

```bash
git add examples/example107_sampled_on_its_grid.py docs/examples/example107.md docs/examples/index.md mkdocs.yml tests/test_examples.py
git commit -m "docs: how-to example 7, a kernel from samples on a grid of its own"
```

### Task 3: The guide pages: the table, samples on a grid of their own, the changelog

**Files:**
- Modify: `docs/grids.md` (new section after `## Ends`), `docs/declaring-kernels.md` (`## Sampled kernels`), `docs/forms-and-chains.md` (`## Chains`), `docs/reference/api.md` (the paragraph after the `Sampled` example), `docs/reference/changelog.md` (Forms and chains, Examples and documentation)
- Test: `tests/test_package.py::test_page_code_prints_what_the_page_quotes` (existing), `mkdocs build --strict`

**Interfaces:**
- Consumes: the pages of Tasks 1 and 2.
- Produces: the anchors `grids.md#ends-on-the-product-route` and `declaring-kernels.md#samples-on-a-grid-of-their-own`, which Tasks 1 and 2 link.

- [ ] **Step 1: `grids.md`, section `## Ends on the product route`**

After `## Ends`: a `Sampled` kernel with a grid of its own plans by the product route (link to the new section of `declaring-kernels.md`), which needs no end corrections of the moment route; what it needs depends on the map near $r = 0$. The table of spec Section 3 verbatim in its columns (grid, map near $r = 0$, singular data at $r = 0$, top end with decaying data, top end with data that stop at a finite value), with "needs a form" as "a family in the data form", "end window" as "a window, which the plan places", and "DoubleExp (Section 6.8)" as "DoubleExp". Then the two paragraphs of spec Section 3 after the table, in the words of the guide: the Sinh grid is not a sinh-tanh grid; the point $r = y$ moves with the output, so every grid takes a window there, which the plan places. Last: [example203](examples/example203.md) runs one chain on each grid, with the family on Uniform, Sinh and Atomic grids and without forms on Log and DoubleExp grids.

- [ ] **Step 2: `declaring-kernels.md`, subsection `### Samples on a grid of their own`**

Add `grid=None` to the signature line of `## Sampled kernels` and change "The values belong to one grid, so a Sampled kernel serves the plans on that grid only." to say so for kernels without `grid`. The subsection, at the end of `## Sampled kernels`:

1. `grid=W` takes the values at the nodes of W, for a difference kernel (`difference=True`), at $x \ge 0$ under parity; the plan takes any data grid, solves no weights and integrates the product of the interpolated kernel and the interpolated data (link `math.md` only if it has the route; otherwise none).
2. A python block: `own`, `grid`, `family`, `kernel`, `conv = oc.Conv(kernel, grid, parity="even", data=family, eps=1e-12)` as in example 107, `print(conv.summary())`, then a text block with its `route`, `windows`, `interpolation` and `planner` lines, then a python block that prints `largest error` (probe $1.8 \times 10^{-13}$) and the paragraph that quotes it.
3. **Reach.** The plan reads the kernel at $y - r$, and under parity at $y + r$, up to twice the range of the data. Past the last node of W the kernel counts as 0 where the last 16 samples lie below `eps` times the largest, and the plan raises `ValueError` elsewhere; without parity W holds the offsets $x < 0$ too.
4. **Families.** The form declares the families of the kernel at $x = 0$, the data form those of the data at $r = 0$. The plan checks the samples: at the midpoints of W it compares the interpolant of degree 9 (order 6) with one of degree 11 and warns where they differ by more than `eps` times the largest sample, naming the point. Without the kernel family the example warns near $x = 0.007$ and misses by $2.4 \times 10^{-8}$; without the data family it misses as much with no warning, and `estimate_error` shows it by its order 3 (link example 107).
5. **eps.** Pass the `eps` that the samples hold. At the default, $10 \epsilon_{\text{mach}}$, the check warns even for samples exact to rounding where the steps of W near $x = 0$ hold the interpolant to more than that: on the Sinh and Atomic grids of example 203 it passes from $10^{-12}$, on its Uniform grid with steps 1/16 from $10^{-10}$, on its Log and DoubleExp grids at the default.
6. `summary()` names the route and the planner (`planner: product route in the core`, or in Python and why); the backends as for other plans (link `backends-and-accuracy.md`).

- [ ] **Step 3: `forms-and-chains.md`, `api.md`, `changelog.md`**

`## Chains`, after the example201 sentence: [example203](examples/example203.md) chains two Abel transforms and a convolution on each of the five grids with a kernel from samples on a grid of its own, and [example107](examples/example107.md) shows that kernel alone. `api.md`, at the end of the paragraph after the `Sampled` example: pass the `eps` of the samples, and a link to `../declaring-kernels.md#samples-on-a-grid-of-their-own`. `changelog.md`: "28 example scripts" becomes "30 example scripts with their plots: one for each built-in kernel, seven how-to examples and three chain examples"; the documentation line names "grids and what each needs at its ends".

- [ ] **Step 4: Run the page test, compiled and pure, and build the site**

Run: `eval $T tests/test_package.py -k page`, then `OPENCONV_PURE=1` with the same command, then `$P8 .venv/bin/mkdocs build --strict -d $SP/m8d/site`.
Expected: all page tests pass in both modes; the build prints no warning.

- [ ] **Step 5: Commit**

```bash
git add docs/grids.md docs/declaring-kernels.md docs/forms-and-chains.md docs/reference/api.md docs/reference/changelog.md
git commit -m "docs: what each grid needs at its ends, samples on a grid of their own"
```

- [ ] **Step 6: Run the examples and package tests together**

Run: `eval $T tests/test_examples.py tests/test_package.py`
Expected: all pass.
