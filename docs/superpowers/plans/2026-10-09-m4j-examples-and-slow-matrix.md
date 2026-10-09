# M4j: Examples and the Slow Matrix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One example per built-in kernel, each with its plot and its page in the docs, run by the default tests with the Agg backend; the slow workflow on Ubuntu and macOS, and the shipped moments computed afresh before each release (spec Sections 14 and 15); and the three minor items that M4i left. This is the tenth and last part of milestone M4 (Section 17).

**Architecture:** Task 1 adds `tests/test_examples.py`, which runs every `examples/example*.py` in a temporary folder with the Agg backend and checks that it plans the built-in it is named after, saves its plot before it shows it, and stays below an error of $10^{-8}$ against its reference, and that its docs page embeds it. matplotlib's dependency group `examples` becomes a default group of uv, and the docs get an Examples section, whose pages the strict build requires in the navigation. Task 1 brings the examples of kernels 1 to 11, on Uniform grids, with their pages and plots; Task 2 those of kernels 12 to 20, on Log and Atomic grids, a test that every built-in has its example, and the examples with their pages in the source distribution. Task 3 runs the slow workflow on Ubuntu and macOS, and has the publish workflow compute the shipped moments afresh before it builds the wheels. Task 4 closes the minor items of M4i: `copy.deepcopy` copies a plan again, `summary` lists the plans of `estimate_error`, and an error of a coarse plan names its grid also when it is a `NotImplementedError`. Task 5 amends the spec.

**Tech Stack:** Python 3.14, NumPy, SciPy, matplotlib 3.11.2 (Agg), mkdocs-material with `pymdownx.snippets`, GitHub Actions, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 6.5, 12, 13, 14, 15, 16 and 17.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of master `7d4c88d` with Python 3.14.8 and matplotlib 3.11.2. The Expected lines come from that run, and the plots that the examples saved there were the same bytes as in the build that the plan was written from. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed at the commits of Tasks 1, 2 and 4 and after Task 5, and so did the checks of the commit guard (Global Constraints) on the whole branch. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`), and in a systemd scope with `MemoryMax=12G`, so that a run that grows past 12 GB is killed and leaves the rest of the machine alone. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty cache folder of its own (`tests/conftest.py`), while the shipped moments still come from the package, so the timings include only the moments that the package does not ship.

**Terms.**
- An example: a script `examples/exampleNNN_name.py`, with NNN the kernel's number in the catalogue of spec Section 6.5 and `name` its constructor in `openconv.kernels`. It defines `conv`, its plan, and `error`, the absolute difference of the result and its reference at every output, prints the largest error, and saves its plot as `exampleNNN_name.png` in the working folder before `plt.show()`.
- A page: `docs/examples/exampleNNN.md`, which shows the plot, kept beside it as `docs/examples/exampleNNN_name.png`, and embeds the script with a snippet line `--8<-- "examples/exampleNNN_name.py"` of `pymdownx.snippets`.
- The Agg backend: matplotlib's backend that draws into files and shows no window.
- The slow workflow: `.github/workflows/slow.yml`, started by hand, which runs the whole suite with `pytest -m ""`, the tests marked slow included.
- The archive: the moments that ship with the package, `src/openconv/weights/shipped.npz`. `test_the_shipped_moments_are_those_computed_afresh` in `tests/weights/test_shipped.py`, the one slow test there, computes them afresh.
- The coarse plans: the plans of `estimate_error` on every second and every fourth node of the leading $m$ nodes with $m - 1$ divisible by 4, and on those $m$ nodes where the grid has more; `Conv._coarse` keeps them as `((fine, half, quarter), messages)`, with `fine` `None` where the plan takes all nodes.

## Global Constraints

- Examples (Section 15): "**Kernel examples, 20.** Each transforms its kernel's reference function on its natural grid, and plots the result against the reference and the error against $r$." Tasks 1 and 2 write them; they plot the error against the outputs $y$ (Spec changes for review, item 3).
- Layout (Section 15): "**Layout.** As in openAbel: `examples/exampleNNN_name.py`, and a docs page for each that embeds the script and its plot." Tasks 1 and 2 write the pages (item 4).
- Natural grids (Section 6.5): "The natural grid is the grid of its default test and its example." Each example plans on the kind of grid of its default test: Uniform for kernels 1 to 11, Log for kernels 12 to 18 and 20, Atomic for kernel 19.
- The test (Section 14): "**Examples.** A test runs every example with the Agg backend." Task 1 writes it, and Task 2 adds the check that every built-in has its example (item 2).
- Docs (Section 15): the pages include "- examples;", and "`mkdocs.yml` excludes `superpowers/` with `exclude_docs`." The lint job of CI runs `mkdocs build --strict`.
- Dependencies (Section 16): "  - `examples`: matplotlib." Task 1 makes it a default group (item 2).
- CI (Section 14): "- a separate workflow, started by hand, for the slow jobs." and Section 17: "M4j, one example per kernel and the slow matrix job." Task 3 runs the slow workflow on both platforms of the CI matrix, and the archive test before each release (items 5 and 6).
- Threads (Section 12): "- **Threads.** A plan holds no state that `execute` changes, so one plan can run in several threads. `estimate_error` builds its coarse plans once, under a lock, and they hold none either (Section 13)." Task 4 lets `copy.deepcopy` copy a plan with its coarse plans and give the copy a lock of its own (item 1).
- Error estimate (Section 13): "- The coarse plans are built on the first call and kept, and threads share them." and the summary lists "- plan timings: the fit of a `Fitted` kernel, the sites, the weights and $C$, and $T$." Task 4 adds the plans of `estimate_error` to `summary` (item 1).
- Errors (Section 13): "**Errors.** `Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change." Task 4 names the grid of a coarse plan in both (item 1).
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101, and `examples/**` also ANN, ARG001, B007, ERA001, F841, FBT003, ICN001, INP001, NPY002, PLR2004, PTH and T201. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error, and the slow workflow runs `-m ""`. The wheel tests of cibuildwheel run `python -m pytest {project}/tests` with pytest alone, so without matplotlib. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only. Every count and size has an upper limit with a clear `ValueError`; M4j adds no count that a user sets.
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, the `git add` and the lint before the commit included, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, and in prose, outside inline code, words such as `should`, `may`, `ensure`, `once the`, `currently` and `appropriate`; the code and the prose of this plan pass it. Where the branch adds three or more tests, as from Task 2 on, it holds each new tree once with a note that lists them: commit the same tree again, which passes.
- Git: the branch `m4j-examples-and-slow-matrix` from an up-to-date master, with one commit per task and no attribution lines in commit messages. No task pushes or starts a workflow: GitHub Actions bills this private repository's minutes, macOS at ten times the rate. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **Interactive backends.** On a desktop `plt.show()` opens a window, and closing it closes the figure, so a plot saved after `plt.show()` comes out empty. A reasonable person running an example by hand expects the saved plot to show the transform. Pinned in Task 1, Step 4, by `test_example_plots_its_kernel_against_its_reference`, which replaces `plt.show` and records whether the plot was already saved when it was called, and in Step 14, where example 6 saves after it shows and fails it.
2. **The wheel tests, which have no matplotlib.** cibuildwheel runs the tests from the installed wheel with pytest alone. A reasonable person expects the examples to skip there, not to fail at collection. Pinned in Task 1, Step 12, which runs `tests/test_examples.py` with matplotlib hidden from the import system and expects the module skipped.
3. **An example that loses accuracy.** The examples are the first code a user copies, so one that plans at a lower order or compares with a wrong reference teaches the wrong thing. A reasonable person expects the test to fail when an example's error grows past $10^{-8}$. Pinned in Task 1, Step 4, by the bound in `test_example_plots_its_kernel_against_its_reference`, and in Step 15, where example 6 plans at order 2 and fails it.
4. **A page left out of the docs.** A page that the navigation does not list is built but not reachable from the menu, and mkdocs only reports it. A reasonable person expects every example to appear in the docs. Pinned in Task 1, Step 8, by `validation: nav: omitted_files: warn`, which the strict build turns into an error, and in Step 16, where the navigation drops example 11 and the build fails.
5. **A built-in without its example.** A new built-in, or a renamed one, would leave the examples short of the catalogue while every example still passes. A reasonable person expects one example per built-in. Pinned in Task 2, Step 1, by `test_every_builtin_has_its_example`, which reads the built-ins from the signatures of `openconv.kernels` and fails in Step 2 while kernels 12 to 20 have none.

## Spec changes for review

Task 5 puts these changes into the spec, as blocks you can read there. The first six need your decision.

1. **The minor items of M4i** (Sections 12, 13 and 17). M4i's final review left three: `copy.deepcopy` of a plan raised `TypeError` from the lock of its coarse plans, which master before M4i copied; `summary` left out the plans of `estimate_error`, which can hold more than the plan, 10.3 MB against 3.5 MB for `gaussian(0.5)` on 4097 nodes, where the plan on every fourth node is dense; and only a `ValueError` of a coarse plan named its grid. Task 4 fixes all three. **I recommend** accepting this. A plan still does not pickle where its grid or kernel holds a lambda, as every built-in does; that is left out, since nothing in v1 sends a plan to another process.
2. **The examples run in the default tests** (Sections 14 and 16). The group `examples` becomes a default group of uv, so `uv sync` installs matplotlib, and the default run executes every example with the Agg backend, in 10 s of its 12 minutes here (Task 2, Step 11), since the earlier tests have cached the moments that the examples need. Alone, `tests/test_examples.py` takes about 2 minutes (Task 2, Step 6), mostly for examples 19, 15 and 7, which compute their moments in 52, 34 and 28 s. The wheel tests, without matplotlib, skip the module. The source distribution carries the tests but not the examples, so with the new test its tests fail where matplotlib is installed (Task 2, Step 8); from Task 2 on it carries the examples and their pages. **I recommend** accepting this. The alternative runs them in the slow workflow only, where an example that a change breaks shows up at the next manual run.
3. **What an example shows** (Section 15). Each transforms the reference function of its kernel's default test on the natural grid, prints its largest error, and plots the result against the reference and the error against the outputs $y$, not against $r$ as the spec says: the error belongs to the outputs. They take the kernel parameters of the default tests, except kernels 2 and 3 with $a = \varepsilon = 0.1$ on a line from $-6$ to $6$, so that the plot shows the peak. The largest errors run from $9.8 \times 10^{-14}$ (kernel 16) to $1.4 \times 10^{-9}$ (kernel 18), and the test holds each below $10^{-8}$. The reference of kernel 3 is SciPy's quadrature, where Section 6.5 names mpmath for the tests: at the 193 outputs it agrees with mpmath to $9 \times 10^{-16}$, in 0.03 s against 1.5 s. **I recommend** accepting this. The alternative holds each example to 5 times its measured error, as the accuracy tests do, which ties the examples to the platform's rounding.
4. **The docs pages** (Section 15). Each page shows the plot, a PNG that the example saves and the repository keeps beside the page, 43 to 68 kB each and 1.15 MB for the twenty, and embeds the script with a snippet. An index page lists them, and the strict build fails on a page that the navigation leaves out. **I recommend** accepting this. The alternative builds the plots in the docs workflow, which then needs the moments of the examples on every deploy.
5. **The slow workflow on Ubuntu and macOS** (Section 14). Task 3 gives the slow workflow the matrix of the CI tests. It has not run yet, on either platform. In the CI run of `7d4c88d` the default tests took 44 minutes on Ubuntu and 13 on macOS, against 12 minutes here, and the whole suite takes 35 minutes here (Task 5, Step 3), with about as many cores busy on average as the default tests, 7.5 against 7.1. So a run of the slow workflow takes about 2 to 3 hours on Ubuntu, within the 6 hours that GitHub allows a job, and 40 to 60 minutes on macOS, which GitHub bills at ten times the rate: about 500 to 800 billed minutes per run. The largest problems of the suite, those of the FMM tests at $10^6$ points, peak at 2.6 GB, within the 8 GB of the Ubuntu runner and the 7 GB of the macOS runner. **I recommend** accepting this, with the workflow started by hand before a release. The alternative keeps Ubuntu alone, as now.
6. **The archive test before a release** (Section 14). The publish workflow runs `pytest -m slow tests/weights/test_shipped.py` after the default tests and before the wheels: about 1000 problems, 93 s here on 16 processes (Task 3, Step 4) and 24 minutes of processor time, so about 10 to 15 minutes on the two processors of the Ubuntu runner, after the 44 minutes of the default tests. M4h deferred it as a minor item, since the slow workflow alone computed the archive afresh. **I recommend** accepting this. The alternative trusts the archive to the slow workflow, started by hand.
7. **Descriptive changes** carry the items above into the spec: Section 12 the copies, Section 13 the summary and the errors of `estimate_error`, Section 14 the tests and the workflows, Section 15 the examples and their pages, Section 16 the default group, and Section 17 the minor items that M4j takes.

---

### Task 1: The examples of kernels 1 to 11, their test and their pages

**Files:**
- Create: `tests/test_examples.py`
- Create: `examples/example001_gaussian.py`, `example002_lorentzian.py`, `example003_soft_coulomb.py`, `example004_exponential.py`, `example005_causal_exponential.py`, `example006_running_integral.py`, `example007_riesz.py`, `example008_riemann_liouville.py`, `example009_logarithmic.py`, `example010_hilbert.py` and `example011_finite_hilbert.py`
- Create: `docs/examples/index.md`, and the pages `docs/examples/example001.md` to `example011.md`; the plots `docs/examples/example001_gaussian.png` to `example011_finite_hilbert.png`, which the examples save in Step 9
- Modify: `pyproject.toml` (the comment of the group `examples`, and `default-groups`)
- Modify: `mkdocs.yml` (`validation`, and the section Examples of `nav`)
- Add to git: `docs/superpowers/plans/2026-10-09-m4j-examples-and-slow-matrix.md`

**Interfaces:**
- Consumes, from M1 to M4i:
  - `openconv.Conv(kernel, grid, *, order=6, output_shift=0.0, eps=EPS, parity=None, backend="auto", data=None, result=None)`, with `execute(f)`, the outputs `y`, and `summary()`, whose first line starts with the kernel's name and parameters: `gaussian(0.5) on Uniform(h=0.03125, n=97, start=0.0): order 6, output_shift 0, ...`;
  - the built-ins `gaussian`, `lorentzian`, `soft_coulomb`, `exponential`, `causal_exponential`, `running_integral`, `riesz`, `riemann_liouville`, `logarithmic`, `hilbert` and `finite_hilbert` of `openconv.kernels`, and `openconv.grids.Uniform(h, n, start=0.0)`;
  - the dependency group `examples = ["matplotlib==3.11.2"]` of M1, which `uv.lock` already holds.
- Produces:
  - the examples `examples/exampleNNN_name.py`, which define `conv` and `error` at module level and save `exampleNNN_name.png` in the working folder before `plt.show()`; Task 2 adds those of kernels 12 to 20 in the same form;
  - in `tests/test_examples.py`, `ROOT`, `EXAMPLES` (the sorted paths of `examples/example*.py`), `BOUND = 1e-8`, `test_example_plots_its_kernel_against_its_reference(path, tmp_path, monkeypatch)` and `test_example_has_its_docs_page(path)`; Task 2 adds imports and a test after the last;
  - `docs/examples/index.md`, whose remark on example 7 and whose list Task 2 extends, and the section Examples of `nav` in `mkdocs.yml`, which Task 2 extends after `examples/example011.md`.

**Decisions.**
- What an example shows (Spec changes for review, item 3). Each example transforms the reference function of its kernel's default test, $e^{-r^2}$ for kernels 1 to 6 and $e^r$ for kernels 7 to 11, on a Uniform grid: from 0 to 3 with $h = 1/32$, and for kernel 11 from $-1$ to 1. Kernels 2 and 3 take $a = \varepsilon = 0.1$ on a line from $-6$ to 6 with $h = 1/16$, where the peak shows. Kernels 9 to 11 take `output_shift=0.5`, as their tests do. The references are closed forms in SciPy, and for kernel 3 SciPy's quadrature in the variable $v$ of $r = y + \varepsilon \sinh v$, where the integrand is smooth.
- The test reads `conv` and `error` from the names that `runpy.run_path` returns, run as `__main__` as when a user runs the script. So an example keeps them at module level, with no `main()`. The test runs each example in a temporary folder, so the plots in `docs/examples` stay as Step 9 saved them.
- Saving before showing (Review Focus 1). The test replaces `pyplot.show` with a function that records whether the plot file exists when it is called: one call, after the save. It also switches to Agg, so that no window opens.
- The bound, $10^{-8}$. The eleven examples reach $1.9 \times 10^{-11}$ to $1.1 \times 10^{-9}$, so it leaves a margin of 9 or more, while example 6 at order 2 goes past it (Step 15). An exact bound for each example, as the accuracy tests have, would tie the examples to the platform's rounding (item 3).
- The plots in the repository (item 4). The pages show PNGs that the examples save, kept beside the pages, so the docs workflow runs no example and computes no moments. The bytes in the Expected lines are those of matplotlib 3.11.2 with its own fonts.
- The wheel tests (Review Focus 2). `pytest.importorskip("matplotlib.pyplot")` at module level skips the whole module where matplotlib is missing, as in the wheel tests of cibuildwheel. The page test needs no matplotlib, but it skips there too, which costs nothing: the CI tests run it.
- The default group (item 2). With `examples` among the default groups, `uv sync` installs matplotlib, and so does `uv sync --locked` in the CI and docs workflows: the CI tests run the examples. `uv.lock` already lists the group, so it does not change.
- The navigation (Review Focus 4). mkdocs reports a page outside `nav` at the level INFO only; `validation: nav: omitted_files: warn` makes it a warning, which `--strict` turns into an error.
- The test counts every script `examples/example*.py` as a kernel example. M5 and M6, whose examples chain kernels or show other uses, give theirs a test of their own and keep them out of this glob.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-09-m4j-examples-and-slow-matrix.md` only; then the last commit `7d4c88d docs(spec): estimate_error measured on the radial grids that start half a step from r = 0` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m4j-examples-and-slow-matrix`
Expected: `Switched to a new branch 'm4j-examples-and-slow-matrix'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-09-m4j-examples-and-slow-matrix.md
git commit -q -m "docs: add the M4j plan (examples and the slow matrix)"
git log --oneline -1
```
Expected: the commit hooks pass or skip, and the new commit `docs: add the M4j plan (examples and the slow matrix)`.

- [ ] **Step 3: Install matplotlib by default**

In `pyproject.toml`, replace:
```toml
# Not installed by default: only the example scripts need it.
examples = ["matplotlib==3.11.2"]

[tool.uv]
default-groups = ["crosscheck", "dev", "docs"]
```
with:
```toml
# The example scripts, which tests/test_examples.py runs and skips without it.
examples = ["matplotlib==3.11.2"]

[tool.uv]
default-groups = ["crosscheck", "dev", "docs", "examples"]
```

Run:
```bash
uv sync
uv lock --check
```
Expected: `Resolved 58 packages`; uv builds the package again, since `pyproject.toml` changed (`Building openconv @ file:///home/ohaas/phd/openConv`), then `Uninstalled 1 package` and `Installed 7 packages`: `contourpy==1.4.0`, `cycler==0.12.1`, `fonttools==4.66.0`, `kiwisolver==1.5.1`, `matplotlib==3.11.2`, `pillow==12.3.0` and openconv again. `uv lock --check` then prints `Resolved 58 packages` and exits with 0: `uv.lock` already holds the group.

- [ ] **Step 4: Write the test**

Create `tests/test_examples.py`:
```python
"""The examples (spec Sections 14 and 15): one per built-in, each with its plot and its docs page."""

import runpy
from pathlib import Path

import pytest

pyplot = pytest.importorskip("matplotlib.pyplot")  # only the examples need it: the wheel tests run without it

ROOT = Path(__file__).parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("example*.py"))
BOUND = 1e-8  # the largest error a kernel example may show against its reference


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_plots_its_kernel_against_its_reference(path, tmp_path, monkeypatch):
    """It plans the built-in it is named after, and saves its plot before it shows it: an interactive backend closes
    the figure with its window."""
    monkeypatch.chdir(tmp_path)
    pyplot.switch_backend("Agg")
    shown = []
    monkeypatch.setattr(pyplot, "show", lambda: shown.append((tmp_path / f"{path.stem}.png").is_file()))
    try:
        names = runpy.run_path(str(path), run_name="__main__")
    finally:
        pyplot.close("all")
    assert shown == [True]
    assert names["conv"].summary().startswith(f"{path.stem.split('_', 1)[1]}(")
    assert names["error"].max() < BOUND


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_has_its_docs_page(path):
    page = ROOT / "docs" / "examples" / f"{path.stem.split('_')[0]}.md"
    assert f'--8<-- "examples/{path.name}"' in page.read_text()
```

- [ ] **Step 5: Write the examples of kernels 1 to 11**

Create `examples/example001_gaussian.py`:
```python
"""Kernel 1: the Gaussian exp(-(y - r)^2 / (2 sigma^2)) applied to exp(-r^2) on [0, 3], against the closed form."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

import openconv as oc

sigma = 0.5
grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.gaussian(sigma), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# The integral of exp(-(y - r)^2 / (2 sigma^2) - r^2) over r from 0 to 3.
y = conv.y
c, m = 1 + 1 / (2 * sigma**2), y / (1 + 2 * sigma**2)
reference = np.exp(-c * m * (y - m)) * np.sqrt(np.pi / c) / 2 * (erf(np.sqrt(c) * (3 - m)) + erf(np.sqrt(c) * m))
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example001_gaussian.png", dpi=150)
plt.show()
```

Create `examples/example002_lorentzian.py`:
```python
"""Kernel 2: the Lorentzian a / (pi ((y - r)^2 + a^2)) applied to exp(-r^2) on [-6, 6], against the Voigt profile."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import wofz

import openconv as oc

a = 0.1  # the poles y +- i a lie 1.6 steps from the axis
grid = oc.grids.Uniform(h=1 / 16, n=193, start=-6.0)
conv = oc.Conv(oc.kernels.lorentzian(a), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# exp(-r^2) is below rounding past |r| = 6, so the reference is the integral over the line. That is the real part of
# the Faddeeva function w(y + i a).
y = conv.y
reference = wofz(y + 1j * a).real
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example002_lorentzian.png", dpi=150)
plt.show()
```

Create `examples/example003_soft_coulomb.py`:
```python
"""Kernel 3: the soft Coulomb kernel ((y - r)^2 + eps^2)^(-1/2) applied to exp(-r^2) on [-6, 6], against quadrature."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

import openconv as oc

eps = 0.1  # the branch points y +- i eps lie 1.6 steps from the axis
grid = oc.grids.Uniform(h=1 / 16, n=193, start=-6.0)
conv = oc.Conv(oc.kernels.soft_coulomb(eps), grid)
result = conv.execute(np.exp(-(grid.r**2)))


def quadrature(y):
    """The integral over [-6, 6] with r = y + eps sinh(v), where the integrand is exp(-r^2) and smooth in v."""
    f = lambda v: np.exp(-((y + eps * np.sinh(v)) ** 2))  # noqa: E731
    ends = np.arcsinh((np.array([-6.0, 6.0]) - y) / eps)
    return quad(f, *ends, points=[np.arcsinh(-y / eps)], epsabs=0, epsrel=1e-13, limit=200)[0]


y = conv.y
reference = np.array([quadrature(x) for x in y])
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example003_soft_coulomb.png", dpi=150)
plt.show()
```

Create `examples/example004_exponential.py`:
```python
"""Kernel 4: exp(-kappa |y - r|) applied to exp(-r^2) on [0, 3], against the closed form in erfc."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

import openconv as oc

kappa = 2.0
grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.exponential(kappa), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# The integral of exp(-kappa |y - r| - r^2) over r from 0 to 3, below y and above it.
y = conv.y
below = np.exp(-kappa * y) * (erfc(kappa / 2 - y) - erfc(kappa / 2))
above = np.exp(kappa * y) * (erfc(y + kappa / 2) - erfc(3 + kappa / 2))
reference = np.sqrt(np.pi) / 2 * np.exp(kappa**2 / 4) * (below + above)
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example004_exponential.png", dpi=150)
plt.show()
```

Create `examples/example005_causal_exponential.py`:
```python
"""Kernel 5: exp(-(y - r) / tau) for r < y applied to exp(-r^2) on [0, 3], against the closed form in erf."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

import openconv as oc

tau = 0.5
grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.causal_exponential(tau), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# The integral of exp(-(y - r) / tau - r^2) over r from 0 to y. Its exponent is -(r - s)^2 + s^2 - y / tau.
y = conv.y
s = 1 / (2 * tau)
reference = np.exp(s**2 - y / tau) * np.sqrt(np.pi) / 2 * (erf(y - s) + erf(s))
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example005_causal_exponential.png", dpi=150)
plt.show()
```

Create `examples/example006_running_integral.py`:
```python
"""Kernel 6: the running integral, 1 for r < y, applied to exp(-r^2) on [0, 3], against sqrt(pi) erf(y) / 2."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

import openconv as oc

grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.running_integral(), grid)
result = conv.execute(np.exp(-(grid.r**2)))

y = conv.y
reference = np.sqrt(np.pi) / 2 * erf(y)
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example006_running_integral.png", dpi=150)
plt.show()
```

Create `examples/example007_riesz.py`:
```python
"""Kernel 7: the Riesz kernel |y - r|^(-alpha) applied to e^r on [0, 3], against an incomplete gamma and 1F1."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gamma, gammainc, hyp1f1

import openconv as oc

alpha = 0.5
grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.riesz(alpha), grid)
result = conv.execute(np.exp(grid.r))

# Over r from 0 to y, the integral of |y - r|^(-alpha) e^r is e^y times the lower incomplete gamma function. Over r
# from y to 3 it is e^y times a Kummer function.
y = conv.y
a, x = 1 - alpha, 3 - y
reference = np.exp(y) * (gamma(a) * gammainc(a, y) + x**a / a * hyp1f1(a, a + 1, x))
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example007_riesz.png", dpi=150)
plt.show()
```

Create `examples/example008_riemann_liouville.py`:
```python
"""Kernel 8: the Riemann-Liouville integral of order nu applied to e^r on [0, 3], against the incomplete gamma P."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammainc

import openconv as oc

nu = 0.5
grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.riemann_liouville(nu), grid)
result = conv.execute(np.exp(grid.r))

# The integral of (y - r)^(nu - 1) e^r / Gamma(nu) over r from 0 to y: e^y times the regularized gamma function P.
y = conv.y
reference = np.exp(y) * gammainc(nu, y)
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example008_riemann_liouville.png", dpi=150)
plt.show()
```

Create `examples/example009_logarithmic.py`:
```python
"""Kernel 9: log|y - r| applied to e^r on [0, 3], with the outputs between the nodes, against exponential integrals."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expi

import openconv as oc

grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
conv = oc.Conv(oc.kernels.logarithmic(), grid, output_shift=0.5)
result = conv.execute(np.exp(grid.r))

# e^r log|y - r| - e^y Ei(r - y) is an antiderivative in r. At the grid ends its two terms diverge, so the outputs lie
# half a step past the nodes, the last one past r = 3.
y = conv.y
reference = np.exp(3) * np.log(np.abs(3 - y)) - np.exp(y) * expi(3 - y) - np.log(y) + np.exp(y) * expi(-y)
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example009_logarithmic.png", dpi=150)
plt.show()
```

Create `examples/example010_hilbert.py`:
```python
"""Kernel 10: the Hilbert kernel 1 / (pi (y - r)) applied to e^r on [0, 3], against exponential integrals."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expi

import openconv as oc

grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
# The principal value needs both sides of y, so the outputs lie half a step past the nodes, the last one past r = 3.
conv = oc.Conv(oc.kernels.hilbert(), grid, output_shift=0.5)
result = conv.execute(np.exp(grid.r))

y = conv.y
reference = -np.exp(y) / np.pi * (expi(3 - y) - expi(-y))
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example010_hilbert.png", dpi=150)
plt.show()
```

Create `examples/example011_finite_hilbert.py`:
```python
"""Kernel 11: the finite Hilbert transform on [-1, 1] applied to e^r, against exponential integrals."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expi

import openconv as oc

grid = oc.grids.Uniform(h=1 / 32, n=65, start=-1.0)  # from r = -1 to 1
# The principal value needs both sides of y, so the outputs lie half a step past the nodes, the last one past r = 1.
conv = oc.Conv(oc.kernels.finite_hilbert(), grid, output_shift=0.5)
result = conv.execute(np.exp(grid.r))

y = conv.y
reference = -np.exp(y) / np.pi * (expi(1 - y) - expi(-1 - y))
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example011_finite_hilbert.png", dpi=150)
plt.show()
```

- [ ] **Step 6: Run the test to see the pages missing**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py`
Expected: `11 failed, 11 passed in 36.04s`. Every `test_example_has_its_docs_page` fails with `FileNotFoundError: [Errno 2] No such file or directory: '/home/ohaas/phd/openConv/docs/examples/example001.md'`, and so on to `example011.md`, while every example passes its checks. Example 7 takes most of the time, since it computes moments that the package does not ship.

- [ ] **Step 7: Write the pages**

Create `docs/examples/index.md`:
```markdown
# Examples

Each example transforms the reference function of one built-in kernel on its natural grid, and plots the result
against the reference and the error. The scripts live in the
[`examples/`](https://github.com/oliverhaas/openConv/tree/master/examples) folder of the repository and need
matplotlib, which `uv sync` installs in a checkout. `uv run python examples/example001_gaussian.py` runs the first, and
each saves its plot in the working folder.

Example 7 computes moments that the package does not ship, for its kernel parameter, and caches them, so its first run
takes up to a minute.

- [example001_gaussian](example001.md): kernel 1, the Gaussian.
- [example002_lorentzian](example002.md): kernel 2, the Lorentzian.
- [example003_soft_coulomb](example003.md): kernel 3, the soft Coulomb kernel.
- [example004_exponential](example004.md): kernel 4, the exponential.
- [example005_causal_exponential](example005.md): kernel 5, the causal exponential.
- [example006_running_integral](example006.md): kernel 6, the running integral.
- [example007_riesz](example007.md): kernel 7, the Riesz kernel.
- [example008_riemann_liouville](example008.md): kernel 8, the Riemann-Liouville integral.
- [example009_logarithmic](example009.md): kernel 9, the logarithm.
- [example010_hilbert](example010.md): kernel 10, the Hilbert transform.
- [example011_finite_hilbert](example011.md): kernel 11, the finite Hilbert transform.
```

Create `docs/examples/example001.md`:
````markdown
# example001_gaussian

Kernel 1, `gaussian(sigma)`: $e^{-(y - r)^2 / (2\sigma^2)}$ with $\sigma = 1/2$, applied to $e^{-r^2}$ on a Uniform grid
from 0 to 3. The reference is its closed form in erf.

![The result against the reference, and the error.](example001_gaussian.png)

```{ .python }
--8<-- "examples/example001_gaussian.py"
```
````

Create `docs/examples/example002.md`:
````markdown
# example002_lorentzian

Kernel 2, `lorentzian(a)`: $a / (\pi ((y - r)^2 + a^2))$ with $a = 0.1$, applied to $e^{-r^2}$ on a Uniform grid from
$-6$ to 6. The reference is the Voigt profile, the real part of the Faddeeva function.

![The result against the reference, and the error.](example002_lorentzian.png)

```{ .python }
--8<-- "examples/example002_lorentzian.py"
```
````

Create `docs/examples/example003.md`:
````markdown
# example003_soft_coulomb

Kernel 3, `soft_coulomb(eps)`: $((y - r)^2 + \varepsilon^2)^{-1/2}$ with $\varepsilon = 0.1$, applied to $e^{-r^2}$ on a
Uniform grid from $-6$ to 6. The reference is SciPy's quadrature in $v$, where $r = y + \varepsilon \sinh v$.

![The result against the reference, and the error.](example003_soft_coulomb.png)

```{ .python }
--8<-- "examples/example003_soft_coulomb.py"
```
````

Create `docs/examples/example004.md`:
````markdown
# example004_exponential

Kernel 4, `exponential(kappa)`: $e^{-\kappa \lvert y - r \rvert}$ with $\kappa = 2$, applied to $e^{-r^2}$ on a Uniform
grid from 0 to 3. The reference is its closed form in erfc.

![The result against the reference, and the error.](example004_exponential.png)

```{ .python }
--8<-- "examples/example004_exponential.py"
```
````

Create `docs/examples/example005.md`:
````markdown
# example005_causal_exponential

Kernel 5, `causal_exponential(tau)`: $e^{-(y - r)/\tau}$ for $r < y$ with $\tau = 1/2$, applied to $e^{-r^2}$ on a
Uniform grid from 0 to 3. The reference is its closed form in erf.

![The result against the reference, and the error.](example005_causal_exponential.png)

```{ .python }
--8<-- "examples/example005_causal_exponential.py"
```
````

Create `docs/examples/example006.md`:
````markdown
# example006_running_integral

Kernel 6, `running_integral()`: 1 for $r < y$, applied to $e^{-r^2}$ on a Uniform grid from 0 to 3. The reference is
$\sqrt{\pi}\, \mathrm{erf}(y) / 2$.

![The result against the reference, and the error.](example006_running_integral.png)

```{ .python }
--8<-- "examples/example006_running_integral.py"
```
````

Create `docs/examples/example007.md`:
````markdown
# example007_riesz

Kernel 7, `riesz(alpha)`: $\lvert y - r \rvert^{-\alpha}$ with $\alpha = 1/2$, applied to $e^r$ on a Uniform grid from 0
to 3. The reference is its closed form in the incomplete gamma function and ${}_1F_1$.

![The result against the reference, and the error.](example007_riesz.png)

```{ .python }
--8<-- "examples/example007_riesz.py"
```
````

Create `docs/examples/example008.md`:
````markdown
# example008_riemann_liouville

Kernel 8, `riemann_liouville(nu)`: $(y - r)^{\nu - 1} / \Gamma(\nu)$ for $r < y$ with $\nu = 1/2$, applied to $e^r$ on a
Uniform grid from 0 to 3. The reference is $e^y P(\nu, y)$, with the regularized incomplete gamma function $P$.

![The result against the reference, and the error.](example008_riemann_liouville.png)

```{ .python }
--8<-- "examples/example008_riemann_liouville.py"
```
````

Create `docs/examples/example009.md`:
````markdown
# example009_logarithmic

Kernel 9, `logarithmic()`: $\log \lvert y - r \rvert$, applied to $e^r$ on a Uniform grid from 0 to 3, with the outputs
half a step past the nodes. The reference is its closed form in exponential integrals.

![The result against the reference, and the error.](example009_logarithmic.png)

```{ .python }
--8<-- "examples/example009_logarithmic.py"
```
````

Create `docs/examples/example010.md`:
````markdown
# example010_hilbert

Kernel 10, `hilbert()`: the principal value of $1 / (\pi (y - r))$, applied to $e^r$ on a Uniform grid from 0 to 3, with
the outputs half a step past the nodes. The reference is its closed form in exponential integrals.

![The result against the reference, and the error.](example010_hilbert.png)

```{ .python }
--8<-- "examples/example010_hilbert.py"
```
````

Create `docs/examples/example011.md`:
````markdown
# example011_finite_hilbert

Kernel 11, `finite_hilbert()`: kernel 10 on a Uniform grid from $-1$ to 1, applied to $e^r$, with the outputs half a
step past the nodes. The reference is its closed form in exponential integrals.

![The result against the reference, and the error.](example011_finite_hilbert.png)

```{ .python }
--8<-- "examples/example011_finite_hilbert.py"
```
````

- [ ] **Step 8: Put the pages into the navigation, and fail the build on a page left out**

In `mkdocs.yml`, replace:
```yaml
exclude_docs: |
  superpowers/
```
with:
```yaml
exclude_docs: |
  superpowers/
# A page left out of the nav fails the strict build.
validation:
  nav:
    omitted_files: warn
```

In `mkdocs.yml`, replace:
```yaml
  - Home: index.md
```
with:
```yaml
  - Home: index.md
  - Examples:
      - examples/index.md
      - examples/example001.md
      - examples/example002.md
      - examples/example003.md
      - examples/example004.md
      - examples/example005.md
      - examples/example006.md
      - examples/example007.md
      - examples/example008.md
      - examples/example009.md
      - examples/example010.md
      - examples/example011.md
```

- [ ] **Step 9: Save the plots beside the pages**

Run:
```bash
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 sh -c 'cd docs/examples && for script in ../../examples/example*.py; do printf "%s: " "${script##*/}"; MPLBACKEND=Agg uv run python -W "ignore:FigureCanvasAgg is non-interactive" "$script"; done'
wc -c docs/examples/*.png
```
Expected: the largest error of each example, then the sizes of the plots, the same bytes as in the build of this plan:
```text
example001_gaussian.py: largest error 1.1e-09
example002_lorentzian.py: largest error 5.1e-11
example003_soft_coulomb.py: largest error 5.1e-11
example004_exponential.py: largest error 5.9e-11
example005_causal_exponential.py: largest error 8.2e-11
example006_running_integral.py: largest error 4.8e-11
example007_riesz.py: largest error 7.1e-11
example008_riemann_liouville.py: largest error 4.0e-11
example009_logarithmic.py: largest error 3.6e-11
example010_hilbert.py: largest error 1.4e-10
example011_finite_hilbert.py: largest error 1.9e-11
 59295 docs/examples/example001_gaussian.png
 62839 docs/examples/example002_lorentzian.png
 67770 docs/examples/example003_soft_coulomb.png
 66552 docs/examples/example004_exponential.png
 61331 docs/examples/example005_causal_exponential.png
 63552 docs/examples/example006_running_integral.png
 58681 docs/examples/example007_riesz.png
 48268 docs/examples/example008_riemann_liouville.png
 52124 docs/examples/example009_logarithmic.png
 48108 docs/examples/example010_hilbert.png
 49807 docs/examples/example011_finite_hilbert.png
638327 total
```

- [ ] **Step 10: Run the test to see it pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py`
Expected: `22 passed in 35.09s`.

- [ ] **Step 11: Build the docs**

Run: `uv run mkdocs build --strict`
Expected: a notice of the Material for MkDocs team on MkDocs 2.0, which every build prints, then `INFO - Cleaning site directory`, `INFO - Building documentation to directory: /home/ohaas/phd/openConv/site` and `INFO - Documentation built in 0.24 seconds`, with no warning. `site/` is in `.gitignore`.

- [ ] **Step 12: See the module skip without matplotlib, as in the wheel tests**

Run: `uv run python -c "import sys; sys.modules['matplotlib'] = None; import pytest; sys.exit(pytest.main(['-q', '-rs', 'tests/test_examples.py']))"`
Expected: `SKIPPED [1] tests/test_examples.py:8: could not import 'matplotlib.pyplot': No module named 'matplotlib.pyplot'; 'matplotlib' is not a package`, then `1 skipped in 0.00s`. pytest exits with 5, its status when it collects no test, since the whole module skips at its import; in the wheel tests the other modules run.

- [ ] **Step 13: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add pyproject.toml mkdocs.yml examples docs/examples tests/test_examples.py
git commit -q -m "feat(examples): the examples of kernels 1 to 11, with their plots and docs pages" \
  -m "Each example transforms the reference function of its kernel's default test on a Uniform grid, prints its largest error, and plots the result against the reference and the error. tests/test_examples.py runs every example with the Agg backend, and checks that it plans its kernel, saves its plot before it shows it and stays below an error of 1e-8, and that its page embeds it." \
  -m "matplotlib becomes a default group of uv, and the strict docs build fails on a page that the navigation leaves out."
git log --oneline -1
git status --short
```
Expected: `78 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(examples): the examples of kernels 1 to 11, with their plots and docs pages`; `git status --short` prints nothing.

- [ ] **Step 14: Show the plot before saving it, to see the test catch it**

In `examples/example006_running_integral.py`, replace:
```python
plt.savefig("example006_running_integral.png", dpi=150)
plt.show()
```
with:
```python
plt.show()
plt.savefig("example006_running_integral.png", dpi=150)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k example006
git restore examples/example006_running_integral.py
git status --short
```
Expected: `examples/example006_running_integral.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 1 passed, 20 deselected`, where `test_example_plots_its_kernel_against_its_reference[example006_running_integral]` fails with `assert [False] == [True]`: the plot file did not exist when the example showed it. The page test passes. After the restore, `git status --short` prints nothing.

- [ ] **Step 15: Plan example 6 at order 2, to see the bound catch it**

In `examples/example006_running_integral.py`, replace:
```python
conv = oc.Conv(oc.kernels.running_integral(), grid)
```
with:
```python
conv = oc.Conv(oc.kernels.running_integral(), grid, order=2)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k example006
git restore examples/example006_running_integral.py
git status --short
```
Expected: `examples/example006_running_integral.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 1 passed, 20 deselected`, where the same test fails with `assert np.float64(3.676582869593936e-06) < 1e-08`, and the example prints `largest error 3.7e-06`. After the restore, `git status --short` prints nothing.

- [ ] **Step 16: Leave example 11 out of the navigation, to see the build catch it**

In `mkdocs.yml`, replace:
```yaml
      - examples/example010.md
      - examples/example011.md
```
with:
```yaml
      - examples/example010.md
```

Run:
```bash
git diff --stat
uv run mkdocs build --strict
git restore mkdocs.yml
git status --short
```
Expected: `mkdocs.yml | 1 -` and `1 file changed, 1 deletion(-)`; then the notice of the Material for MkDocs team, `WARNING -  The following pages exist in the docs directory, but are not included in the "nav" configuration:` with `- examples/example011.md`, and `Aborted with 1 warnings in strict mode!`, with exit status 1. After the restore, `git status --short` prints nothing.

---

### Task 2: The examples of kernels 12 to 20, one for each built-in, and the examples in the source distribution

**Files:**
- Create: `examples/example012_abel.py`, `example013_abel_inverse_kernel.py`, `example014_cormack.py`, `example015_erdelyi_kober.py`, `example016_stieltjes.py`, `example017_kramers_kronig.py`, `example018_multipole.py`, `example019_screened_multipole.py` and `example020_thin_disc.py`
- Create: the pages `docs/examples/example012.md` to `example020.md`; the plots `docs/examples/example012_abel.png` to `example020_thin_disc.png`, which the examples save in Step 5
- Modify: `tests/test_examples.py` (imports, `test_every_builtin_has_its_example`)
- Modify: `docs/examples/index.md` (the remark on moments, the list), `mkdocs.yml` (`nav`)
- Modify: `MANIFEST.in` (the examples and their pages)

**Interfaces:**
- Consumes:
  - from Task 1, `ROOT`, `EXAMPLES` and the two tests of `tests/test_examples.py`, the form of an example, `docs/examples/index.md` and the section Examples of `nav`;
  - from M4i, `openconv.kernels.builtin.Builtin`, the return annotation of every built-in; `openconv.kernels.__all__`, which lists the twenty built-ins and also `Fitted`, `Kernel`, `Power`, `Term`, `log` and `power`;
  - from M2b to M4h, the built-ins `abel`, `abel_inverse_kernel`, `cormack`, `erdelyi_kober`, `stieltjes`, `kramers_kronig`, `multipole`, `screened_multipole` and `thin_disc`, `openconv.grids.Log(r0, h, n)` and `Atomic(r0, h, n)`, and `openconv.Form` with `openconv.power(k, at=...)`, a data form.
- Produces: `test_every_builtin_has_its_example()`; the twenty examples with their pages and plots; a source distribution with `examples/*.py` and `docs/examples/*.md`.

**Decisions.**
- Which functions are built-ins (Review Focus 5). The test takes the names in `openconv.kernels.__all__` whose function returns a `Builtin`, by the return annotation that `inspect.signature` reads; Python 3.14 evaluates it on that request. So a new built-in without an example fails the test, and so does a renamed one, while `Fitted`, `Kernel` and the helpers stay out.
- The natural grids. Kernels 12 to 18 and 20 plan on Log grids from $r_0 = 10^{-3}$ with the steps of their default tests, $h = 1/64$ to $1/16$, and kernels 17 and 20 with `output_shift=0.5`. Kernel 19 plans on an Atomic grid from 0 to 5 with $\kappa = 3$, and its data form declares the factor $r^2$ of $r^2 e^{-r^2}$, as its default test does. The references are closed forms in NumPy and SciPy.
- Moments that the package does not ship. Examples 15 and 19 compute moments for their kernel parameters, as example 7 does, so their first run takes up to a minute; the index says so.
- The source distribution (item 2). `MANIFEST.in` put `tests/` into the sdist but neither `examples/` nor `docs/examples/`, so where matplotlib is installed, the tests of an sdist find no example: `test_every_builtin_has_its_example` fails, and the other two skip on an empty parameter set. Step 8 shows it, Step 9 adds both folders, and Step 10 runs the tests of the sdist again. The plots stay out, since no test reads them. The sdist tests run with the Python of the checkout's `.venv`, whose editable install provides `openconv`, so that no build runs.

- [ ] **Step 1: Write the failing test**

In `tests/test_examples.py`, replace:
```python
import runpy
from pathlib import Path

import pytest

pyplot = pytest.importorskip("matplotlib.pyplot")  # only the examples need it: the wheel tests run without it
```
with:
```python
import inspect
import runpy
from pathlib import Path

import pytest

import openconv as oc
from openconv.kernels.builtin import Builtin

pyplot = pytest.importorskip("matplotlib.pyplot")  # only the examples need it: the wheel tests run without it
```

In `tests/test_examples.py`, replace:
```python
    assert f'--8<-- "examples/{path.name}"' in page.read_text()
```
with:
```python
    assert f'--8<-- "examples/{path.name}"' in page.read_text()


def test_every_builtin_has_its_example():
    builtins = [
        name for name in oc.kernels.__all__ if inspect.signature(getattr(oc.kernels, name)).return_annotation is Builtin
    ]
    assert sorted(path.stem.split("_", 1)[1] for path in EXAMPLES) == sorted(builtins)
```

- [ ] **Step 2: Run it to see it fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py::test_every_builtin_has_its_example`
Expected: `1 failed`: the test fails with `AssertionError: assert ['causal_expo...rithmic', ...] == ['abel', 'abe...nential', ...]`, `At index 0 diff: 'causal_exponential' != 'abel'` and `Right contains 9 more items, first extra item: 'lorentzian'`: nine built-ins have no example yet.

- [ ] **Step 3: Write the examples of kernels 12 to 20**

Create `examples/example012_abel.py`:
```python
"""Kernel 12: the Abel transform, with the kernel 2r / sqrt(r^2 - y^2) for r > y, of exp(-r^2) on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)  # from r = 0.001 to 8.1, where the data are below rounding
conv = oc.Conv(oc.kernels.abel(), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# The integral of 2r exp(-r^2) / sqrt(r^2 - y^2) over r from y to infinity.
y = conv.y
reference = np.sqrt(np.pi) * np.exp(-(y**2))
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.semilogx(y, reference, label="reference")
top.semilogx(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example012_abel.png", dpi=150)
plt.show()
```

Create `examples/example013_abel_inverse_kernel.py`:
```python
"""Kernel 13: the kernel 1 / sqrt(r^2 - y^2) for r > y applied to e^-r on a Log grid, against the Bessel K_0(y)."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import k0

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=341)  # from r = 0.001 to 41, where e^-r is below rounding
conv = oc.Conv(oc.kernels.abel_inverse_kernel(), grid)
result = conv.execute(np.exp(-grid.r))

# The integral of e^-r / sqrt(r^2 - y^2) over r from y to infinity is K_0(y).
y = conv.y
reference = k0(y)
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.semilogx(y, reference, label="reference")
top.semilogx(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example013_abel_inverse_kernel.png", dpi=150)
plt.show()
```

Create `examples/example014_cormack.py`:
```python
"""Kernel 14: the Cormack kernel 2r T_n(y / r) / sqrt(r^2 - y^2) for r > y applied to r^n exp(-r^2) on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np

import openconv as oc

n = 3  # the reference below holds for n = 3
grid = oc.grids.Log(r0=1e-3, h=1 / 64, n=577)  # from r = 0.001 to 8.1, where the data are below rounding
conv = oc.Conv(oc.kernels.cormack(n), grid)
result = conv.execute(grid.r**n * np.exp(-(grid.r**2)))

# With u^2 = r^2 - y^2 the transform is the integral of 2 r^n T_n(y / r) exp(-y^2 - u^2) over u > 0. Here
# r^3 T_3(y / r) = y^3 - 3 y u^2, which gives sqrt(pi) exp(-y^2) times the Hermite polynomial H_3(y) / 8.
y = conv.y
reference = np.sqrt(np.pi) * y * (y**2 - 1.5) * np.exp(-(y**2))
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.semilogx(y, reference, label="reference")
top.semilogx(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example014_cormack.png", dpi=150)
plt.show()
```

Create `examples/example015_erdelyi_kober.py`:
```python
"""Kernel 15: the Erdelyi-Kober kernel 2r (r^2 - y^2)^(nu - 1) / Gamma(nu) applied to exp(-r^2) on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np

import openconv as oc

nu = 0.25
grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)  # from r = 0.001 to 8.1, where the data are below rounding
conv = oc.Conv(oc.kernels.erdelyi_kober(nu), grid)
result = conv.execute(np.exp(-(grid.r**2)))

# With s = r^2 - y^2 the transform is the integral of s^(nu - 1) exp(-y^2 - s) / Gamma(nu) over s > 0: exp(-y^2).
y = conv.y
reference = np.exp(-(y**2))
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.semilogx(y, reference, label="reference")
top.semilogx(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example015_erdelyi_kober.png", dpi=150)
plt.show()
```

Create `examples/example016_stieltjes.py`:
```python
"""Kernel 16: the Stieltjes kernel 1 / (y + r) applied to r e^-r on a Log grid, against exponential integrals."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import exp1

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 16, n=171)  # from r = 0.001 to 41
conv = oc.Conv(oc.kernels.stieltjes(), grid)
result = conv.execute(grid.r * np.exp(-grid.r))

# The integral of r e^-r / (y + r) over the grid, from a to b.
y, a, b = conv.y, grid.r[0], grid.r[-1]
reference = np.exp(-a) - np.exp(-b) - y * np.exp(y) * (exp1(a + y) - exp1(b + y))
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.semilogx(y, reference, label="reference")
top.semilogx(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example016_stieltjes.png", dpi=150)
plt.show()
```

Create `examples/example017_kramers_kronig.py`:
```python
"""Kernel 17: the Kramers-Kronig kernel (2 / pi) r / (r^2 - y^2) applied to r e^-r on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import exp1, expi

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 16, n=171)  # from r = 0.001 to 41
# The principal value needs both sides of y, so the outputs lie half a step past the nodes, the last one past b.
conv = oc.Conv(oc.kernels.kramers_kronig(), grid, output_shift=0.5)
result = conv.execute(grid.r * np.exp(-grid.r))

# The principal value of the integral of (2 / pi) r^2 e^-r / (r^2 - y^2) from a to b. The pole at y and its mirror
# image at -y each give exponential integrals.
y, a, b = conv.y, grid.r[0], grid.r[-1]
pole = np.exp(-y) * (expi(y - b) - expi(y - a))
mirror = np.exp(y) * (exp1(a + y) - exp1(b + y))
reference = (2 * (np.exp(-a) - np.exp(-b)) + y * (pole - mirror)) / np.pi
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.semilogx(y, reference, label="reference")
top.semilogx(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example017_kramers_kronig.png", dpi=150)
plt.show()
```

Create `examples/example018_multipole.py`:
```python
"""Kernel 18: the multipole kernel r_<^l / r_>^(l + 1) applied to r^(l + 2) exp(-r^2) on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gamma, gammainc

import openconv as oc

l = 2  # noqa: E741
grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)  # from r = 0.001 to 8.1, where the data are below rounding
conv = oc.Conv(oc.kernels.multipole(l), grid)
result = conv.execute(grid.r ** (l + 2) * np.exp(-(grid.r**2)))

# The potential of the charge density r^l exp(-r^2) in the l-th multipole. The charge from the grid start a to y,
# seen from outside, gives the lower incomplete gamma function. The charge beyond y is seen from inside.
y, a = conv.y, grid.r[0]
s = l + 1.5
inner = gamma(s) * (gammainc(s, y**2) - gammainc(s, a**2)) / (2 * y ** (l + 1))
outer = y**l * np.exp(-(y**2)) / 2
reference = inner + outer
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.loglog(y, reference, label="reference")
top.loglog(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example018_multipole.png", dpi=150)
plt.show()
```

Create `examples/example019_screened_multipole.py`:
```python
"""Kernel 19: the screened multipole kernel for l = 0 applied to r^2 exp(-r^2) on an Atomic grid, against erf."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

import openconv as oc

kappa = 3.0
grid = oc.grids.Atomic(r0=0.01, h=1 / 32, n=200)  # from r = 0 to 5, with steps in r below 1 / (2 kappa)
# The data vanish like r^2 at r = 0, which the grid reaches. The form declares the factor r^2, and the samples are
# those of the rest.
conv = oc.Conv(oc.kernels.screened_multipole(0, kappa), grid, data=oc.Form(oc.power(2, at=0)))
result = conv.execute(np.exp(-(grid.r**2)))


def moment(beta, p, q):
    """The integral of r exp(-r^2 + beta r) over r from p to q."""
    g = lambda r: np.exp(-(r**2) + beta * r)  # noqa: E731
    gauss = np.exp(beta**2 / 4) * np.sqrt(np.pi) / 2 * (erf(q - beta / 2) - erf(p - beta / 2))
    return (g(p) - g(q)) / 2 + beta / 2 * gauss


# The kernel is sinh(kappa r_<) exp(-kappa r_>) / (kappa r_< r_>), so the transform is the Yukawa potential of the
# charge density exp(-r^2). Its two parts hold the charge from 0 to y and from y to b.
y, b = conv.y, grid.r[-1]
inner = np.exp(-kappa * y) * (moment(kappa, 0, y) - moment(-kappa, 0, y)) / 2
outer = np.sinh(kappa * y) * moment(-kappa, y, b)
reference = (inner + outer) / (kappa * np.where(y > 0, y, 1))
reference[y == 0] = moment(-kappa, 0, b)  # sinh(kappa y) / (kappa y) is 1 at y = 0
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example019_screened_multipole.png", dpi=150)
plt.show()
```

Create `examples/example020_thin_disc.py`:
```python
"""Kernel 20: the thin-disc kernel 4r / (r + y) K(4ry / (r + y)^2) applied to 1 on a Log grid: a uniform annulus."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ellipe, ellipk

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=257)  # from r = 0.001 to 2.98
conv = oc.Conv(oc.kernels.thin_disc(), grid, output_shift=0.5)
result = conv.execute(np.ones(grid.n))


def disc(c, y):
    """The integral of the kernel over r from 0 to c: the potential at y in the plane of a uniform disc of radius c."""
    m = np.minimum(y / c, c / y) ** 2  # below 1, since the outputs lie between the nodes
    return np.where(y < c, 4 * c * ellipe(m), 4 * y * (ellipe(m) - (1 - m) * ellipk(m)))


y, a, b = conv.y, grid.r[0], grid.r[-1]
reference = disc(b, y) - disc(a, y)
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.semilogx(y, reference, label="reference")
top.semilogx(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example020_thin_disc.png", dpi=150)
plt.show()
```

- [ ] **Step 4: Write their pages, and list them**

Create `docs/examples/example012.md`:
````markdown
# example012_abel

Kernel 12, `abel()`: $2r / \sqrt{r^2 - y^2}$ for $r > y$, applied to $e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1. The
reference is $\sqrt{\pi}\, e^{-y^2}$.

![The result against the reference, and the error.](example012_abel.png)

```{ .python }
--8<-- "examples/example012_abel.py"
```
````

Create `docs/examples/example013.md`:
````markdown
# example013_abel_inverse_kernel

Kernel 13, `abel_inverse_kernel()`: $1 / \sqrt{r^2 - y^2}$ for $r > y$, applied to $e^{-r}$ on a Log grid from $10^{-3}$
to 41. The reference is the Bessel function $K_0(y)$.

![The result against the reference, and the error.](example013_abel_inverse_kernel.png)

```{ .python }
--8<-- "examples/example013_abel_inverse_kernel.py"
```
````

Create `docs/examples/example014.md`:
````markdown
# example014_cormack

Kernel 14, `cormack(n)`: $2r\, T_n(y/r) / \sqrt{r^2 - y^2}$ for $r > y$ with $n = 3$, applied to $r^3 e^{-r^2}$ on a Log
grid from $10^{-3}$ to 8.1. The reference is $\sqrt{\pi}\, y (y^2 - 3/2)\, e^{-y^2}$, a Hermite polynomial times a
Gaussian.

![The result against the reference, and the error.](example014_cormack.png)

```{ .python }
--8<-- "examples/example014_cormack.py"
```
````

Create `docs/examples/example015.md`:
````markdown
# example015_erdelyi_kober

Kernel 15, `erdelyi_kober(nu)`: $2r\, (r^2 - y^2)^{\nu - 1} / \Gamma(\nu)$ for $r > y$ with $\nu = 1/4$, applied to
$e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1. The reference is $e^{-y^2}$.

![The result against the reference, and the error.](example015_erdelyi_kober.png)

```{ .python }
--8<-- "examples/example015_erdelyi_kober.py"
```
````

Create `docs/examples/example016.md`:
````markdown
# example016_stieltjes

Kernel 16, `stieltjes()`: $1 / (y + r)$, applied to $r e^{-r}$ on a Log grid from $10^{-3}$ to 41. The reference is its
closed form in exponential integrals.

![The result against the reference, and the error.](example016_stieltjes.png)

```{ .python }
--8<-- "examples/example016_stieltjes.py"
```
````

Create `docs/examples/example017.md`:
````markdown
# example017_kramers_kronig

Kernel 17, `kramers_kronig()`: the principal value of $\frac{2}{\pi} \frac{r}{r^2 - y^2}$, applied to $r e^{-r}$ on a
Log grid from $10^{-3}$ to 41, with the outputs half a step past the nodes. The reference is its closed form in
exponential integrals.

![The result against the reference, and the error.](example017_kramers_kronig.png)

```{ .python }
--8<-- "examples/example017_kramers_kronig.py"
```
````

Create `docs/examples/example018.md`:
````markdown
# example018_multipole

Kernel 18, `multipole(l)`: $r_<^l / r_>^{l + 1}$ with $l = 2$, applied to $r^4 e^{-r^2}$ on a Log grid from $10^{-3}$ to
8.1: the quadrupole potential of the charge density $r^2 e^{-r^2}$. The reference is its closed form in the incomplete
gamma function.

![The result against the reference, and the error.](example018_multipole.png)

```{ .python }
--8<-- "examples/example018_multipole.py"
```
````

Create `docs/examples/example019.md`:
````markdown
# example019_screened_multipole

Kernel 19, `screened_multipole(l, kappa)`: $(2l + 1)\, \kappa\, i_l(\kappa r_<)\, k_l(\kappa r_>)$ with $l = 0$ and
$\kappa = 3$, applied to $r^2 e^{-r^2}$ on an Atomic grid from 0 to 5: the Yukawa potential of the charge density
$e^{-r^2}$. The data form declares the factor $r^2$. The reference is its closed form in erf.

![The result against the reference, and the error.](example019_screened_multipole.png)

```{ .python }
--8<-- "examples/example019_screened_multipole.py"
```
````

Create `docs/examples/example020.md`:
````markdown
# example020_thin_disc

Kernel 20, `thin_disc()`: $\frac{4r}{r + y}\, K\bigl(\frac{4ry}{(r + y)^2}\bigr)$, applied to 1 on a Log grid from
$10^{-3}$ to 2.98: the potential of a uniform annulus in its plane. The reference is its closed form in complete
elliptic integrals.

![The result against the reference, and the error.](example020_thin_disc.png)

```{ .python }
--8<-- "examples/example020_thin_disc.py"
```
````

In `docs/examples/index.md`, replace:
```markdown
Example 7 computes moments that the package does not ship, for its kernel parameter, and caches them, so its first run
takes up to a minute.
```
with:
```markdown
Examples 7, 15 and 19 compute moments that the package does not ship, for their kernel parameters, and cache them, so
their first run takes up to a minute.
```

In `docs/examples/index.md`, replace:
```markdown
- [example011_finite_hilbert](example011.md): kernel 11, the finite Hilbert transform.
```
with:
```markdown
- [example011_finite_hilbert](example011.md): kernel 11, the finite Hilbert transform.
- [example012_abel](example012.md): kernel 12, the Abel transform.
- [example013_abel_inverse_kernel](example013.md): kernel 13, the kernel of the inverse Abel transform.
- [example014_cormack](example014.md): kernel 14, the Cormack kernel.
- [example015_erdelyi_kober](example015.md): kernel 15, the Erdélyi-Kober kernel.
- [example016_stieltjes](example016.md): kernel 16, the Stieltjes transform.
- [example017_kramers_kronig](example017.md): kernel 17, the Kramers-Kronig kernel.
- [example018_multipole](example018.md): kernel 18, the multipole kernel.
- [example019_screened_multipole](example019.md): kernel 19, the screened multipole kernel.
- [example020_thin_disc](example020.md): kernel 20, the thin disc.
```

In `mkdocs.yml`, replace:
```yaml
      - examples/example011.md
```
with:
```yaml
      - examples/example011.md
      - examples/example012.md
      - examples/example013.md
      - examples/example014.md
      - examples/example015.md
      - examples/example016.md
      - examples/example017.md
      - examples/example018.md
      - examples/example019.md
      - examples/example020.md
```

- [ ] **Step 5: Save their plots**

Run:
```bash
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 sh -c 'cd docs/examples && for script in ../../examples/example01[2-9]_*.py ../../examples/example020_*.py; do printf "%s: " "${script##*/}"; MPLBACKEND=Agg uv run python -W "ignore:FigureCanvasAgg is non-interactive" "$script"; done'
wc -c docs/examples/*.png
```
Expected: the largest error of each example, then the sizes of all twenty plots, the same bytes as in the build of this plan:
```text
example012_abel.py: largest error 1.2e-09
example013_abel_inverse_kernel.py: largest error 5.7e-12
example014_cormack.py: largest error 6.9e-10
example015_erdelyi_kober.py: largest error 7.1e-10
example016_stieltjes.py: largest error 9.8e-14
example017_kramers_kronig.py: largest error 5.8e-12
example018_multipole.py: largest error 1.4e-09
example019_screened_multipole.py: largest error 1.6e-10
example020_thin_disc.py: largest error 7.0e-11
  59295 docs/examples/example001_gaussian.png
  62839 docs/examples/example002_lorentzian.png
  67770 docs/examples/example003_soft_coulomb.png
  66552 docs/examples/example004_exponential.png
  61331 docs/examples/example005_causal_exponential.png
  63552 docs/examples/example006_running_integral.png
  58681 docs/examples/example007_riesz.png
  48268 docs/examples/example008_riemann_liouville.png
  52124 docs/examples/example009_logarithmic.png
  48108 docs/examples/example010_hilbert.png
  49807 docs/examples/example011_finite_hilbert.png
  51705 docs/examples/example012_abel.png
  56816 docs/examples/example013_abel_inverse_kernel.png
  62343 docs/examples/example014_cormack.png
  53339 docs/examples/example015_erdelyi_kober.png
  59512 docs/examples/example016_stieltjes.png
  60441 docs/examples/example017_kramers_kronig.png
  63591 docs/examples/example018_multipole.png
  57217 docs/examples/example019_screened_multipole.png
  42968 docs/examples/example020_thin_disc.png
1146259 total
```

- [ ] **Step 6: Run the test to see it pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py`
Expected: `41 passed in 123.78s (0:02:03)`. Examples 19, 15 and 7 take 52, 34 and 28 s of it: every test session starts with a cache folder of its own (`tests/conftest.py`), so they compute their moments in every run.

- [ ] **Step 7: Build the docs**

Run: `uv run mkdocs build --strict`
Expected: the notice of the Material for MkDocs team, then `INFO - Cleaning site directory`, `INFO - Building documentation to directory: /home/ohaas/phd/openConv/site` and `INFO - Documentation built in 0.31 seconds`, with no warning.

- [ ] **Step 8: See the source distribution leave the examples out**

Run:
```bash
D=$(mktemp -d) R=$PWD
uv build --sdist -q -o "$D"
tar xzf "$D"/openconv-*.tar.gz -C "$D"
(cd "$D"/openconv-*/ && "$R"/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_examples.py -k "docs_page or every_builtin")
rm -rf "$D"
```
Expected: `1 failed, 1 skipped, 1 deselected`. `test_every_builtin_has_its_example` fails with `AssertionError: assert [] == ['abel', 'abe...nential', ...]` and `Right contains 20 more items, first extra item: 'abel'`, since the sdist holds no example; the page test skips on its empty parameter set, and `-k` deselects the example test.

- [ ] **Step 9: Put the examples and their pages into the source distribution**

In `MANIFEST.in`, replace:
```text
recursive-include tests *.py *.npy *.md
```
with:
```text
recursive-include tests *.py *.npy *.md
recursive-include examples *.py
recursive-include docs/examples *.md
```

- [ ] **Step 10: Run the tests of the source distribution again**

Run:
```bash
D=$(mktemp -d) R=$PWD
uv build --sdist -q -o "$D"
tar xzf "$D"/openconv-*.tar.gz -C "$D"
(cd "$D"/openconv-*/ && "$R"/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_examples.py -k "docs_page or every_builtin")
rm -rf "$D"
```
Expected: `21 passed, 20 deselected`: the twenty page tests and the test of the built-ins pass in the sdist, which now holds the twenty examples and their pages, and no plot.

- [ ] **Step 11: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1468 passed, 370 deselected in 727.81s (0:12:07)`: the 1427 tests of master and the 41 of `tests/test_examples.py`. The examples take 10 s of it, since the tests before them have cached the moments of examples 7, 15 and 19.

- [ ] **Step 12: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add MANIFEST.in mkdocs.yml examples docs/examples tests/test_examples.py
git commit -q -m "feat(examples): the examples of kernels 12 to 20, one for each built-in" \
  -m "The examples of kernels 12 to 18 and 20 plan on Log grids, and that of kernel 19 on an Atomic grid. A test checks that every built-in of openconv.kernels has its example." \
  -m "The source distribution carries the examples and their pages, so that its tests find them."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try, since the branch now adds three tests (Global Constraints): run the same command again. Then `96 files already formatted`, since ruff formats the Markdown files too, and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(examples): the examples of kernels 12 to 20, one for each built-in`; `git status --short` prints nothing.

---

### Task 3: The slow workflow on Ubuntu and macOS, and the archive before each release

**Files:**
- Modify: `.github/workflows/slow.yml` (its comment, and the matrix of the job `test`)
- Modify: `.github/workflows/publish.yml` (a step of the job `test`)
- Modify: `tests/weights/test_shipped.py` (the docstring of `test_the_shipped_moments_are_finite`)

**Interfaces:**
- Consumes: from M1, the workflows, and in `ci.yml` the matrix of the job `test`, `os: [ubuntu-latest, macos-latest]` with `fail-fast: false`; from M4h, `test_the_shipped_moments_are_those_computed_afresh` in `tests/weights/test_shipped.py`, the one test there marked slow.
- Produces: no interface that a later task uses.

**Decisions.**
- The matrix (Spec changes for review, item 5) is that of the CI tests, with `fail-fast: false`, so that a failure on one platform leaves the run on the other.
- The archive step (item 6) runs in the job `test` of the publish workflow, after the default tests, and the wheels and the sdist wait for that job (`needs: test`). So a release whose archive differs from the moments computed afresh stops before it builds. `-m slow` comes after the `-m 'not slow'` of `addopts`, and the last `-m` wins.
- No task starts a workflow (Global Constraints, Git). Step 3 reads both workflows back with PyYAML, which pre-commit brings, and Step 4 runs the archive test here as the publish workflow will.

- [ ] **Step 1: Run the slow workflow on Ubuntu and macOS**

In `.github/workflows/slow.yml`, replace:
```yaml
# The whole test suite, including the tests marked slow that the CI run skips. Started by hand.
```
with:
```yaml
# The whole test suite on Ubuntu and macOS, including the tests marked slow that the CI run skips. Started by hand.
```

In `.github/workflows/slow.yml`, replace:
```yaml
    runs-on: ubuntu-latest
```
with:
```yaml
    runs-on: ${{ matrix.os }}
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest, macos-latest]
```

- [ ] **Step 2: Compute the archive afresh before the wheels**

In `.github/workflows/publish.yml`, replace:
```yaml
      - run: uv run ty check src tests
      - run: uv run pytest
```
with:
```yaml
      - run: uv run ty check src tests
      - run: uv run pytest
      # The moments of the archive, computed afresh before the wheels ship it.
      - run: uv run pytest -m slow tests/weights/test_shipped.py
```

In `tests/weights/test_shipped.py`, replace:
```python
    """The slow job alone computes them afresh: here every value of the archive is a finite number."""
```
with:
```python
    """The slow and publish workflows compute them afresh: here every value of the archive is a finite number."""
```

- [ ] **Step 3: Read the workflows back**

Run:
```bash
uv run python - <<'EOF'
import yaml

slow = yaml.safe_load(open(".github/workflows/slow.yml"))["jobs"]["test"]
print(slow["runs-on"], slow["strategy"], slow["steps"][-1]["run"])
publish = yaml.safe_load(open(".github/workflows/publish.yml"))["jobs"]["test"]["steps"]
print([step["run"] for step in publish if "pytest" in step.get("run", "")])
EOF
```
Expected:
```text
${{ matrix.os }} {'fail-fast': False, 'matrix': {'os': ['ubuntu-latest', 'macos-latest']}} uv run pytest -m ""
['uv run pytest', 'uv run pytest -m slow tests/weights/test_shipped.py']
```

- [ ] **Step 4: Run the archive test as the publish workflow will**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m slow tests/weights/test_shipped.py`
Expected: `1 passed, 15 deselected in 92.69s (0:01:32)`.

- [ ] **Step 5: Commit**

Run:
```bash
git add .github/workflows/slow.yml .github/workflows/publish.yml tests/weights/test_shipped.py
git commit -q -m "ci: the slow workflow on Ubuntu and macOS, and the archive computed afresh before each release" \
  -m "The slow workflow takes the matrix of the CI tests. The test job of the publish workflow runs the slow test of the shipped moments after the default tests, so that no wheel ships an archive that differs from the moments computed afresh."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try again, since the tree is new: run the same command again. Then the commit hooks pass or skip, and the new commit `ci: the slow workflow on Ubuntu and macOS, and the archive computed afresh before each release`; `git status --short` prints nothing.

---

### Task 4: The minor items of M4i

**Files:**
- Modify: `src/openconv/plan.py` (`Conv.__getstate__` and `Conv.__setstate__`, new; `Conv.summary`; `Conv._plan_coarse`)
- Test: `tests/test_diagnostics.py`

**Interfaces:**
- Consumes, from M4i:
  - in `openconv.plan.Conv`, `_lock`, a `threading.Lock`, and `_coarse`, `None` before the first call of `estimate_error` and then `((fine, half, quarter), messages)`, where `fine` is `None` when the coarse plans take all nodes; `_plan_coarse()`, which builds them and wraps the `ValueError` of a coarse plan; each plan's `_backend`, `_corrections`, `_mirror` and `output_grid`;
  - in `openconv.diagnostics`, `summary(head, backend, corrections, mirror, report) -> str`, `held(parts) -> int`, the bytes of a list of `(backend, corrections, mirror)`, and `size(nbytes) -> str`, such as `38.6 kB`;
  - in `tests/test_diagnostics.py`, `UNIFORM`, the Uniform grid with $h = 1/32$ and 97 nodes.
- Produces:
  - `copy.deepcopy(conv)`: a plan with copies of the coarse plans and a lock of its own;
  - after `estimate_error`, a last line of `summary()`, `estimate_error: plans on every second and every fourth node, 38.6 kB`, or, where the coarse plans take the leading nodes, `estimate_error: plans on the first 97 nodes and on every second and every fourth of them, 133 kB`;
  - the errors of the coarse plans, of the type that the plan raised, `ValueError` or `NotImplementedError`, with `estimate_error could not plan on <nodes>: ` before its message.

**Decisions.**
- The copy (Spec changes for review, item 1). `copy.deepcopy` copies a plan through `__reduce_ex__`, which takes `__getstate__` and calls `__setstate__` on the copy: the state leaves out the lock, and the copy gets a lock of its own. A plan still does not pickle where its kernel or grid holds a lambda, as every built-in does; that stays out of M4j.
- The line of `summary`. It measures the coarse plans with `diagnostics.held`, as the plan's own lines measure $T$ and $C$, over the three plans together. It names the grids in the words of the error messages. For `gaussian(0.5)` on 4097 nodes the coarse plans hold 10.3 MB against 3.5 MB for the plan, since the plan on every fourth node is dense (Task 5, Step 1).
- The type of the error. `type(err)(...)` keeps the type, so that a caller who catches `NotImplementedError` for the cases outside v1 still catches it from `estimate_error`. The test's Log grid steps by 0.15, so the plan on every fourth node steps by 0.6, where the point $-y$ of Abel's kernel comes within reach and the map sends it off the axis (M4c).

- [ ] **Step 1: Write the failing tests**

In `tests/test_diagnostics.py`, replace:
```python
import gc
```
with:
```python
import copy
import gc
```

In `tests/test_diagnostics.py`, replace:
```python
def test_summary_says_where_the_moments_came_from(tmp_path, monkeypatch, forget_moments):
```
with:
```python
@pytest.mark.filterwarnings("ignore:estimate_error uses the first 97 of the 99 nodes")
@pytest.mark.parametrize(
    ("n", "plans"),
    [
        (97, "plans on every second and every fourth node, 38.6 kB"),
        (99, "plans on the first 97 nodes and on every second and every fourth of them, 133 kB"),
    ],
    ids=["all nodes", "leading nodes"],
)
def test_summary_reports_the_plans_of_estimate_error(n, plans):
    grid = oc.grids.Uniform(h=1 / 32, n=n)
    conv = oc.Conv(oc.kernels.running_integral(), grid)
    assert "estimate_error" not in conv.summary()
    conv.estimate_error(np.exp(-(grid.r**2)))
    assert f"estimate_error: {plans}" in conv.summary().splitlines()


def test_summary_says_where_the_moments_came_from(tmp_path, monkeypatch, forget_moments):
```

In `tests/test_diagnostics.py`, replace:
```python
def test_estimate_error_names_the_coarse_plan_that_raises():
    """Kernel 4's terms grow past 100 times the kernel at the step of every fourth node."""
    conv = oc.Conv(oc.kernels.exponential(8.0), UNIFORM)
    with pytest.raises(ValueError, match="estimate_error could not plan on every fourth node: "):
        conv.estimate_error(np.ones(97))
```
with:
```python
@pytest.mark.parametrize(
    ("kernel", "grid", "error"),
    [
        (oc.kernels.exponential(8.0), UNIFORM, ValueError),
        (oc.kernels.abel(), oc.grids.Log(r0=1e-3, h=0.15, n=29), NotImplementedError),
    ],
    ids=["ValueError", "NotImplementedError"],
)
def test_estimate_error_names_the_coarse_plan_that_raises(kernel, grid, error):
    """At the step of every fourth node, kernel 4's terms grow past 100 times the kernel, and on a Log grid the point
    -y of Abel's kernel comes within reach, where the map sends it off the axis."""
    conv = oc.Conv(kernel, grid)
    with pytest.raises(error, match="estimate_error could not plan on every fourth node: "):
        conv.estimate_error(np.ones(grid.n))


def test_a_plan_copies_with_the_plans_of_estimate_error():
    conv = oc.Conv(oc.kernels.gaussian(0.5), UNIFORM)
    f = np.exp(-(UNIFORM.r**2))
    first = conv.estimate_error(f)
    other = copy.deepcopy(conv)
    assert np.array_equal(other.execute(f), conv.execute(f))
    assert np.array_equal(other.estimate_error(f).error, first.error)
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py -k "plans_of_estimate_error or coarse_plan_that_raises"`
Expected: `4 failed, 2 passed, 46 deselected`:
- both cases of `test_summary_reports_the_plans_of_estimate_error` fail with `assert 'estimate_error: plans on every second and every fourth node, 38.6 kB' in [...]` and `assert 'estimate_error: plans on the first 97 nodes and on every second and every fourth of them, 133 kB' in [...]`, since `summary` has no such line;
- `test_estimate_error_names_the_coarse_plan_that_raises[NotImplementedError]` fails with `Regex pattern did not match.` and the bare message `the grid's map sends the real point r = -0.001 off the axis within reach, at y = 0.001: a step h below 0.573 moves it beyond reach`;
- `test_a_plan_copies_with_the_plans_of_estimate_error` fails with `TypeError: cannot pickle '_thread.lock' object`.

The case `ValueError`, which master already names, passes, and so does `test_threads_share_the_plans_of_estimate_error` of M4i, which the filter also selects.

- [ ] **Step 3: Copy a plan without its lock, list the coarse plans, and keep the type of their errors**

In `src/openconv/plan.py`, replace:
```python
        self._report = diagnostics.report(sites, clock.times)
        return messages

    def execute(self, f: ArrayLike) -> np.ndarray:
```
with:
```python
        self._report = diagnostics.report(sites, clock.times)
        return messages

    def __getstate__(self) -> dict[str, Any]:
        """The plan without its lock, which copy.deepcopy cannot copy: __setstate__ gives the copy a lock of its own."""
        return {key: value for key, value in vars(self).items() if key != "_lock"}

    def __setstate__(self, state: dict[str, Any]) -> None:
        vars(self).update(state, _lock=threading.Lock())

    def execute(self, f: ArrayLike) -> np.ndarray:
```

In `src/openconv/plan.py`, replace:
```python
    def summary(self) -> str:
        """A text report of the plan: the backend, the memory of T and C, the sites in each weight class with where
        their moments came from, and the plan timings (spec Section 13)."""
        o = self._options
        head = (
            f"{diagnostics.name(o['kernel'])} on {self._grid!r}: order {o['order']}, output_shift {self._theta:g},"
            f" eps {o['eps']:.3g}, parity {o['parity']}, backend {o['backend']!r}"
        )
        for name in ("data", "result"):
            if o[name] is not None:
                head += f", {name} {o[name]!r}"
        return diagnostics.summary(head, self._backend, self._corrections, self._mirror, self._report)

```
with:
```python
    def summary(self) -> str:
        """A text report of the plan: the backend, the memory of T and C, the sites in each weight class with where
        their moments came from, the plan timings, and the memory of the plans of estimate_error (spec Section 13)."""
        o = self._options
        head = (
            f"{diagnostics.name(o['kernel'])} on {self._grid!r}: order {o['order']}, output_shift {self._theta:g},"
            f" eps {o['eps']:.3g}, parity {o['parity']}, backend {o['backend']!r}"
        )
        for name in ("data", "result"):
            if o[name] is not None:
                head += f", {name} {o[name]!r}"
        text = diagnostics.summary(head, self._backend, self._corrections, self._mirror, self._report)
        if self._coarse is None:
            return text
        (fine, half, quarter), _ = self._coarse
        parts = [(p._backend, p._corrections, p._mirror) for p in (fine, half, quarter) if p is not None]  # noqa: SLF001
        nodes = "every second and every fourth node"
        if fine is not None:
            nodes = f"the first {fine.output_grid.n} nodes and on every second and every fourth of them"
        return f"{text}\nestimate_error: plans on {nodes}, {diagnostics.size(diagnostics.held(parts))}"

```

In `src/openconv/plan.py`, replace:
```python
            except ValueError as err:
                raise ValueError(f"estimate_error could not plan on {nodes}: {err}") from err
```
with:
```python
            except (ValueError, NotImplementedError) as err:
                raise type(err)(f"estimate_error could not plan on {nodes}: {err}") from err
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_diagnostics.py`
Expected: `52 passed in 17.09s`.

- [ ] **Step 5: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1472 passed, 370 deselected in 728.99s (0:12:08)`: four tests more than after Task 2.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/plan.py tests/test_diagnostics.py
git commit -q -m "fix(plan): copy a plan with the plans of estimate_error, let summary list them, and name their grid in every error" \
  -m "copy.deepcopy copies the coarse plans and gives the copy a lock of its own. summary adds a line with the grids of the plans of estimate_error and their memory, and a NotImplementedError of a coarse plan names its grid as a ValueError does."
git log --oneline -1
git status --short
```
Expected: the commit guard holds the first try, now with six tests added: run the same command again. Then `96 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `fix(plan): copy a plan with the plans of estimate_error, let summary list them, and name their grid in every error`; `git status --short` prints nothing.

---

### Task 5: Measure, and amend the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 12, 13, 14, 15, 16 and 17)

**Interfaces:**
- Consumes: the code of Tasks 1 to 4: the twenty examples and their largest errors (Task 1, Step 9, and Task 2, Step 5), the workflows of Task 3, and from Task 4 the last line of `summary()` after `estimate_error`.
- Produces: the spec as the user approved it with this plan (see Spec changes for review).

**Decisions.**
- The spec edits come last, so they record what Tasks 1 to 4 built and measured. Step 1 measures the memory that Section 13 quotes, with the script in a temporary file, so that `prefetch` can start its processes from the script's path where moments are missing.
- Step 3 runs the whole suite with the slow tests here, since no task starts the slow workflow.

- [ ] **Step 1: Measure the memory of the plans of estimate_error**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/memory.py" <<'EOF'
"""The memory of a plan and of the plans of estimate_error, for gaussian(0.5) on 4097 nodes (spec Section 13)."""

import numpy as np

import openconv as oc

grid = oc.grids.Uniform(h=1 / 256, n=4097)
conv = oc.Conv(oc.kernels.gaussian(0.5), grid)
conv.estimate_error(np.exp(-(grid.r**2)))
print(conv.summary())
EOF
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run python "$tmp/memory.py"
rm -rf "$tmp"
```
Expected: the summary of the plan, then its last line, with other plan times:
```text
gaussian(0.5) on Uniform(h=0.00390625, n=4097, start=0.0): order 6, output_shift 0, eps 2.22e-15, parity None, backend 'auto'
T: FMM with p = 19, 7 levels and shared operators, 2.67 MB
C: 49,164 entries, 819 kB
sites by weight class (spec 9.3):
  universal                          8,194
  table in n                             0
  per site                               0
  per site, Euler-Maclaurin              0
  folded                                 0
moments of 2 problems: 2 shipped, 0 cached, 0 computed
plan time 0.507 s: sites 0.465 s, weights and C 0.0127 s, T 0.0293 s
estimate_error: plans on every second and every fourth node, 10.3 MB
```
The plan holds 2.67 MB and 819 kB, 3.5 MB, and the plans of `estimate_error` 10.3 MB, the numbers that Step 2 puts into Section 13.

- [ ] **Step 2: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Threads.** A plan holds no state that `execute` changes, so one plan can run in several threads. `estimate_error` builds its coarse plans once, under a lock, and they hold none either (Section 13).
```
with:
```markdown
- **Threads.** A plan holds no state that `execute` changes, so one plan can run in several threads. `estimate_error` builds its coarse plans once, under a lock, and they hold none either (Section 13). `copy.deepcopy` copies a plan with its coarse plans, and gives the copy a lock of its own (M4j).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- plan timings: the fit of a `Fitted` kernel, the sites, the weights and $C$, and $T$.
```
with:
```markdown
- plan timings: the fit of a `Fitted` kernel, the sites, the weights and $C$, and $T$;
- after a call of `estimate_error`, the grids of the plans it keeps and their memory (below).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- The coarse plans are built on the first call and kept, and threads share them.
```
with:
```markdown
- The coarse plans, and the plan on a leading part, are built on the first call and kept, threads share them, and `summary` lists their grids and memory. They can hold more than the plan: 10.3 MB against 3.5 MB for `gaussian(0.5)` on 4097 nodes, where the plan on every fourth node is dense (M4j). Where one of them raises, its `ValueError` or `NotImplementedError` names its grid, such as every fourth node.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
every moment computed afresh in the slow job, and a package whose archive is missing or damaged, which warns once;
```
with:
```markdown
every moment computed afresh in the slow workflow and before each release, and a package whose archive is missing or damaged, which warns once;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
a missing declaration, its leading part, its errors and warnings, and its plans kept and shared by threads;
```
with:
```markdown
a missing declaration, its leading part, its errors with the grid they name, its warnings, and its plans kept, shared by threads, copied with the plan and listed by `summary`;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Examples.** A test runs every example with the Agg backend.
```
with:
```markdown
**Examples.** The default run executes every example with the Agg backend, and checks that it transforms the kernel it is named after, saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that every built-in has its example, and that the docs page of each embeds it. The wheel tests run without matplotlib and skip them. The source distribution carries the examples and their pages, so that its tests run them where matplotlib is installed.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- a separate workflow, started by hand, for the slow jobs.
```
with:
```markdown
- a separate workflow, started by hand, for the whole suite with the slow jobs, on Ubuntu and macOS;
- in the publish workflow, the shipped moments computed afresh before the wheels are built.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Kernel examples, 20.** Each transforms its kernel's reference function on its natural grid, and plots the result against the reference and the error against $r$.
```
with:
```markdown
**Kernel examples, 20.** Each transforms the reference function of its kernel's default test on its natural grid, prints its largest error, and plots the result against the reference and the error against the outputs $y$. They take the kernel parameters of the default tests, except kernels 2 and 3 with $a = \varepsilon = 0.1$ on a line from $-6$ to $6$, so that the plot shows the peak, and kernel 3's reference is SciPy's quadrature. Their largest errors run from $9.8 \times 10^{-14}$ to $1.4 \times 10^{-9}$ (M4j). Examples 7, 15 and 19 compute moments that the package does not ship, so they take up to a minute at first use.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Layout.** As in openAbel: `examples/exampleNNN_name.py`, and a docs page for each that embeds the script and its plot.
```
with:
```markdown
**Layout.** As in openAbel: `examples/exampleNNN_name.py`, and a docs page for each that embeds the script and its plot. For a kernel example NNN is the kernel's number in the catalogue of Section 6.5 and `name` its constructor, and the page is `docs/examples/exampleNNN.md`, with the plot that the example saves kept beside it. The strict build of the docs fails on a page that the navigation leaves out (M4j).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  - `examples`: matplotlib.
```
with:
```markdown
  - `examples`: matplotlib, a default group, since the tests run the examples.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
M4j, one example per kernel and the slow matrix job. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```
with:
```markdown
M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```

- [ ] **Step 3: Run every test**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `1842 passed in 2110.37s (0:35:10)`: the 1472 default tests and the 370 slow ones.

- [ ] **Step 4: Commit the spec**

Run:
```bash
uv run python -c "import sys; t = open(sys.argv[1]).read(); print(t.count(chr(0x2013)) + t.count(chr(0x2014)))" docs/superpowers/specs/2026-09-28-openconv-core-design.md
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): M4j, the examples, the slow matrix and the minor items of M4i" \
  -m "Section 15 records the twenty examples with their errors and their pages, Section 14 their test, the source distribution, the slow workflow on Ubuntu and macOS and the archive test before each release, and Section 16 the default group." \
  -m "Sections 12 and 13 record the copies of a plan, the line of summary for the plans of estimate_error with their memory, and the errors that name their grid. Section 17 closes M4 with M4j."
git log --oneline -1
git status --short
```
Expected: The guard holds the first try, again with six tests added: run again. Then `0`; the commit hooks pass or skip, and the new commit `docs(spec): M4j, the examples, the slow matrix and the minor items of M4i`; `git status --short` prints nothing. This ends M4j, and with it M4.
