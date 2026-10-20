# M6c and M6d: The Docs Site and the Release Build Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The pages of the docs site of spec Section 15, with the math page from the notes, the API reference, the changelog and the README (M6c), and one pure Python wheel and the sdist, ready for the release, which the author publishes (M6d). These are the last two parts of milestone M6 (Section 17).

**Architecture:** Task 1 fixes three public signatures that `inspect.signature` and `help()` cannot evaluate, and gives `oc.grids` its `__all__`, with a test that walks every public callable. Task 2 adds the guide pages, from getting started to the math, to the navigation, and a test in `tests/test_package.py` that runs the code blocks of each page and of the README. Task 3 drops the Cython build: setuptools alone builds one `py3-none-any` wheel and the sdist, and the publish workflow tests the wheel installed alone and runs the tests that read the tables from the unpacked sdist on it. Task 4 adds the API reference, and rewrites the changelog for 0.1.0 and the README, whose code joins the test of Task 2. No task publishes: the version stays `0.1.0.dev0`, and the release is the author's.

**Tech Stack:** Python 3.14, setuptools (>= 77), uv (`uv build`, `uv lock`), MkDocs with Material and the snippets of pymdownx, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 3, 14, 15, 16 and 17. The math page takes its derivations from the author's notes in `notes/`, which git ignores.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of `154e0a9`, Tasks 3 and 4 in a second clone from the commit of Task 2 of the first, with Python 3.14.8, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1, matplotlib 3.11.2, MkDocs 1.6.1 and uv 0.12.23, and the Expected lines come from that run. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed at the commits of Tasks 1 to 4, the pre-commit hooks of M1 changed no file at any commit, and the checks of the commit guard (Global Constraints) passed on the whole branch. Tests and scripts run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`). They run in a systemd scope with `MemoryMax=4G`, so that a run that grows past it is killed and leaves the rest of the machine alone, under `choom -n 1000`, so that the kernel kills that run first when the machine runs short of memory, and under `timeout`. Look at `free -h` before a long run: other sessions share the 31 GB. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty cache folder of its own (`tests/conftest.py`), while the shipped moments still come from the package. Task 3 runs `uv lock` and `uv build`, which read the package index, so it needs the network.

**Terms.**
- Page code: the `python` code blocks of a page, which the test of Task 2 runs in order, as one script, in an empty folder.
- Moments: the integrals of the polynomials of the rule against the declared factors, which a plan computes for the sites of its grid and keeps in the cache folder (Section 9.5). The package ships the moments of the built-ins on their natural grids; a page with other factors or grids computes its own.
- The wheel installed alone: the wheel in a fresh environment with pytest and nothing else of the repository, so that `import openconv` finds the wheel and not `src/`, as the publish workflow tests it.
- Break: a change of one line that a person could make by mistake, which a test or the strict build catches. The task makes it, runs the check, and restores the file with `git restore`.

## Global Constraints

- Docs (Section 15): "**Docs.** mkdocs-material with mike, with these pages: getting started; the kernel catalogue: formula, singular points, structure, natural grid, reference and plot for each kernel; grids; declaring kernels; forms and chains; backends and accuracy; the math, taken from the notes; examples; the API reference; the changelog. `mkdocs.yml` excludes `superpowers/` with `exclude_docs`." The examples and the changelog exist; Tasks 2 and 4 add the other pages.
- Criterion 8 (Section 3): "8. **Engineering.** CI passes on the matrix of Section 14, `mkdocs build --strict` passes, and a test runs every example." GitHub Actions bills this private repository's minutes and has refused to run since 2026-10-09 for billing, so the local runs of the same commands stand in: ruff, ty, the strict build, the default suite and the wheel test.
- Package (Section 16): "**Package.** It is `openconv` in `src/`, imported as `import openconv as oc`. The PyPI name is checked at release. The license stays GPL version 3, declared as `GPL-3.0-or-later` as in openAbel 0.7.0."
- Build (Section 16): "build: setuptools ($\ge 77$) and Cython ($\ge 3.1$), for modules that a benchmark moves to Cython (Section 5.2). v1 has none so far, so M6 settles the build requirements and whether the wheels need cibuildwheel". Task 3 settles them (Spec changes for review, item 1).
- Publish workflow (Section 14): "in the publish workflow, the shipped moments computed afresh before the wheels are built."
- Milestones (Section 17): "M6c, the pages of the docs, with the math page from the notes, the API reference, the changelog and the README; M6d, the wheels and the sdist, ready for the release, which the author publishes." The author asked for no upload to PyPI, no GitHub release and no change of the repository's visibility in this plan. The version stays `0.1.0.dev0`.
- Changelog: one header for the unreleased version, changed with replace blocks, never rewritten as a new file; entries are never deleted or reordered.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error. Commits run the pre-commit hooks of M1, among them add-trailing-comma, ruff format (which formats the `python` blocks of Markdown files too) and a check of `uv.lock` against `pyproject.toml`. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only.
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, the `git add` and the lint before the commit included, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, docstrings of more than 3 non-blank lines, comments in test files, and in prose, outside inline code, words such as `should`, `may`, `ensure`, `once the`, `currently` and `appropriate`; the code and the prose of this plan pass it.
- Git: the branch `m6c-docs-and-release` from an up-to-date master, with one commit per task and no attribution lines in commit messages. No task pushes, publishes or starts a workflow. Prose and comments use no en or em dashes.

## Review Focus

1. **Public signatures** (Task 1). Python 3.14 evaluates annotations when a program asks for them, so `help(oc.Form)`, an IDE or `inspect.signature` raise `NameError` on a name that the module imports only under `TYPE_CHECKING`. The test of Task 1 walks every name in `__all__` of `openconv`, `oc.grids` and `oc.kernels` and the public methods of their classes, 72 (55 distinct) callables, so a later import of that kind in any public signature fails it.
2. **The wheel installed alone** (Task 3). The wheel carries the package, the shipped moments and `py.typed`, and the tests of the package and of the shipped moments pass on it in a fresh environment, where `import openconv` finds the wheel. Step 5 of Task 3 runs them as the publish workflow does, and prints where `openconv` comes from.
3. **The sdist** (Task 3). It carries the tests with their data, the examples and the pages in Markdown, and leaves out `docs/superpowers` and the plots. `uv build` builds the wheel from the sdist, and Step 6 of Task 3 runs the tests that read `tests/data` from the unpacked sdist, against the wheel, as the publish workflow does.
4. **Pages that compute moments** (Task 2). The pages on forms and chains and on backends and accuracy compute moments that the package does not ship, for about 38 and 31 s with an empty cache, in each default run and in the wheel test of the publish workflow. The spec gives these times (Section 14).
5. **Links** (Tasks 2 and 4). The strict build fails on a page that the navigation leaves out and, from Task 2 on, on a link to a missing heading; Step 10 of Task 2 breaks one to see it. The README is the home page through a snippet, so its links are absolute addresses of the site and the repository, which the build does not check, and its formulas show as TeX on PyPI, which renders no math.

## Spec changes for review

The tasks put these changes into Sections 14, 15 and 16 of the spec, as blocks you can read there. The first four need your decision. I recommend accepting each of them; each names the alternative.

1. **One pure wheel** (Task 3). v1 compiles nothing, so the build of M1 makes a `py3-none-any` wheel already, and cibuildwheel 4.3.0, which the publish workflow pins, stops on such a wheel with "Build failed because a pure Python wheel was generated" (`platforms/linux.py:378` and `platforms/macos.py:604` of its source): the workflow of today cannot build the release. So the build requires setuptools >= 77 alone, `setup.py` goes, and `uv build` makes one `py3-none-any` wheel for every platform and the sdist, without cibuildwheel. The publish workflow tests the wheel installed alone, and runs the tests that read the tables from the unpacked sdist on it. A module that a benchmark moves to Cython later brings back Cython, a `setup.py` and cibuildwheel. The alternative keeps Cython and `setup.py` for the modules to come and builds the pure wheel with `uv build` too, so each build still installs Cython and SciPy for nothing.
2. **The API reference by hand** (Task 4). One page lists the signatures, the defaults, the errors, the limits and the warnings, with code that runs in the test of Task 2. The alternative renders the docstrings with mkdocstrings, which adds a docs dependency and shows docstrings that cite spec sections for developers.
3. **The docs test in the default run** (Task 2). The code of the README and of each page runs in each default run, for about 73 s with an empty cache. The alternative marks it slow, so the pages can go stale between the runs of the slow workflow.
4. **Links to headings** (Task 2). `mkdocs.yml` validates the anchors of links, so the strict build fails on a link to a missing heading. The alternative keeps the default of MkDocs, which reports them as info only.
5. **Descriptive changes** carry the items above into the spec: the docs test in Section 14, the home page and the anchors in Section 15, and the PyPI name, which a GET of `https://pypi.org/pypi/openconv/json` found free (404) on 2026-10-20, the build, the dependency groups and the workflows in Section 16.

---

### Task 1: Public signatures that evaluate on Python 3.14

**Files:**
- Modify: `tests/test_package.py` (a test that walks the public callables)
- Modify: `src/openconv/grids.py` (`__all__`)
- Modify: `src/openconv/forms.py` (the import of `Iterable`)
- Modify: `src/openconv/plan.py` (the import of `ArrayLike`)
- Add to git: `docs/superpowers/plans/2026-10-20-m6c-docs-and-release.md`

**Interfaces:**
- Consumes, from M1 to M6b, in `openconv`: `__all__`, the 8 names `Conv`, `Form`, `Kernel`, `Term`, `grids`, `kernels`, `log` and `power`; `kernels.__all__`, the 27 constructors of the built-ins with `Fitted` and `Sampled`; the classes of `oc.grids`, `Uniform`, `Log`, `Sinh`, `Atomic` and `Mapped`, their base `Grid`, the map type `Map` and the maps `linear`, `exponential`, `hyperbolic` and `shifted_exponential`.
- Produces: `openconv.grids.__all__`, the 11 names above, which the API reference of Task 4 lists; signatures of `Form`, `Conv.execute` and `Conv.estimate_error` that evaluate; and `test_every_public_signature_evaluates_its_annotations` in `tests/test_package.py`, which Task 2 extends with the test of the pages.

**Decisions.**
- The cause. Python 3.14 evaluates the annotations of a function when a program asks for them: `inspect.signature`, `help()` and IDEs. `forms.py` imports `Iterable` and `plan.py` imports `ArrayLike` only under `TYPE_CHECKING`, so the signatures of `Form`, `Conv.execute` and `Conv.estimate_error` raise `NameError`. Both imports move to run time. Ruff's rules TC003 and TC002 move such imports back under `TYPE_CHECKING`, so each carries its `noqa`.
- The test walks every public callable: the names in `__all__` of `openconv`, `oc.grids` and `oc.kernels` and the public methods of their classes, 72 (55 distinct) in all, so that a later import of that kind in any of them fails it, not only in the three of today.
- `oc.grids` gets `__all__` (scope growth): it had none, so its namespace shows `np`, `math` and `dataclass` next to the grids. The test reads it, so Step 3 writes it with the test, as its arrange, and the failure of Step 4 comes from the assertion of the test, with the three callables.
- No run of the default suite: the task moves two imports and adds a list of names, and Step 7 of Task 3 runs the default suite on the code of Tasks 1 to 3.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-20-m6c-docs-and-release.md` only; then the last commit `154e0a9 feat(examples): how-to example 6, the estimate of the error and its order, with and without a declared zero of the data` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m6c-docs-and-release`
Expected: `Switched to a new branch 'm6c-docs-and-release'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-20-m6c-docs-and-release.md
git commit -q -m "docs: add the M6c and M6d plan (the docs site and the release build)"
git log --oneline -1
```
Expected: the commit hooks pass or skip, and the new commit `docs: add the M6c and M6d plan (the docs site and the release build)`.

- [ ] **Step 3: Write the failing test, and the `__all__` of `oc.grids` that it walks**

In `tests/test_package.py`, replace:
```python
import re
```
with:
```python
import inspect
import re
```

In `tests/test_package.py`, replace:
```python
    assert all(hasattr(openconv, name) for name in openconv.__all__)
```
with:
```python
    assert all(hasattr(openconv, name) for name in openconv.__all__)


def test_every_public_signature_evaluates_its_annotations():
    """help(), IDEs and inspect.signature evaluate the annotations of a signature, so each name in them must exist when
    the program runs."""
    modules = (openconv, openconv.grids, openconv.kernels)
    public = [getattr(module, name) for module in modules for name in module.__all__]
    methods = [getattr(cls, name) for cls in public if inspect.isclass(cls) for name in dir(cls) if name[0] != "_"]
    failing = []
    for function in filter(callable, [*public, *methods]):
        try:
            inspect.signature(function)
        except NameError as err:
            failing.append((function, str(err)))
    assert failing == []
```

In `src/openconv/grids.py`, replace:
```python
from openconv.checks import count, finite, positive
```
with:
```python
from openconv.checks import count, finite, positive

__all__ = [
    "Atomic",
    "Grid",
    "Log",
    "Map",
    "Mapped",
    "Sinh",
    "Uniform",
    "exponential",
    "hyperbolic",
    "linear",
    "shifted_exponential",
]
```

- [ ] **Step 4: Run it to see it fail**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_package.py`
Expected: `1 failed, 2 passed in 0.64s`, with `assert failing == []` and `Left contains 3 more items, first extra item: (<class 'openconv.forms.Form'>, "name 'Iterable' is not defined")`. The three are `Form`, `Conv.execute` and `Conv.estimate_error`: their annotations name `Iterable` and `ArrayLike`, which `forms.py` and `plan.py` import only under `TYPE_CHECKING`.

- [ ] **Step 5: Import the names of the annotations at run time**

In `src/openconv/forms.py`, replace:
```python
from dataclasses import dataclass
from typing import TYPE_CHECKING
```
with:
```python
from collections.abc import Iterable  # noqa: TC003
from dataclasses import dataclass
```

In `src/openconv/forms.py`, replace:
```python
from openconv.kernels.terms import Power

if TYPE_CHECKING:
    from collections.abc import Iterable
```
with:
```python
from openconv.kernels.terms import Power
```

In `src/openconv/plan.py`, replace:
```python
from typing import TYPE_CHECKING, Any

import numpy as np
```
with:
```python
from typing import Any

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002
```

In `src/openconv/plan.py`, replace:
```python
from openconv.trapezoid import EPS, Sites, toeplitz_power

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
```
with:
```python
from openconv.trapezoid import EPS, Sites, toeplitz_power
```

- [ ] **Step 6: Run it to see it pass**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_package.py`
Expected: `3 passed in 0.01s`.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/forms.py src/openconv/grids.py src/openconv/plan.py tests/test_package.py
git commit -q -m "fix: inspect.signature evaluates the annotations of every public callable, Form and two methods of Conv among them"
git log --oneline -1
git status --short
```
Expected: `122 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `fix: inspect.signature evaluates the annotations of every public callable, Form and two methods of Conv among them`; `git status --short` prints nothing.

---

### Task 2: The guide pages, and a test that runs their code

**Files:**
- Modify: `tests/test_package.py` (the test of the pages)
- Create: `docs/getting-started.md`
- Create: `docs/kernels.md` (the kernel catalogue)
- Create: `docs/grids.md`
- Create: `docs/declaring-kernels.md`
- Create: `docs/forms-and-chains.md`
- Create: `docs/backends-and-accuracy.md`
- Create: `docs/math.md`
- Modify: `mkdocs.yml` (the pages in the navigation, and the check of anchors)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 14 and 15)

**Interfaces:**
- Consumes, from Task 1: `tests/test_package.py` with its imports `inspect` and `re` and `openconv`. From M1 to M6b: the public API, `Conv(kernel, grid, *, order, output_shift, eps, parity, backend, data, result)` with `execute(f)`, `y`, `estimate_error(f)` and `summary()`, the declarations, the grids and the kernels; the pages of the examples, `docs/examples/exampleNNN.md`, and their plots, which the kernel catalogue links and shows.
- Produces: the seven pages and their entries in the navigation, under "Getting started" and "Guide"; `ROOT`, `CODE`, `SITE` and `PAGES` in `tests/test_package.py`, and `test_page_code_runs_and_prints_its_results`, with one case for each page in `PAGES`: the README and the pages of `docs/` and `docs/reference/` that hold a `python` block, found by glob, so that the API reference and the README of Task 4 join it without a change of the test.

**Decisions.**
- The pages (Section 15). Getting started installs the package, plans the Abel transform of $e^{-r^2}$ and the Hilbert transform of $e^r$ with outputs half a step past the nodes, and shows `summary()` and `estimate_error`. The kernel catalogue gives each of the 20 built-ins with its formula, singular points, structure and natural grid, the grids its accuracy tests cover, the reference of its example and the plot of that example. Grids, declaring kernels, forms and chains, and backends and accuracy each take a task of the user through code that checks against a closed form. The math page takes the derivations of the author's notes: the corrected trapezoidal rule, sites with several points, the moments, grids, the fast multipole method, singular data and results, and the stored tables.
- The test of the pages. It sits in `tests/test_package.py`, not in `tests/test_examples.py`, which skips its whole module without matplotlib, which no page needs, and the wheel test of Task 3 runs `tests/test_package.py`. It runs the blocks of a page in order in one namespace, in an empty folder, and asks that the page prints a line with `largest`, the errors that the page quotes. pytest turns a `UserWarning` into an error, so a page whose code warns fails too.
- Its time. The pages on forms and chains and on backends and accuracy compute moments that the package does not ship, for about 38 and 31 s, and the module takes about 73 s with an empty cache, at each default run, as the examples do (Spec changes for review, item 3).
- Links to headings. `validation: links: anchors: warn` in `mkdocs.yml` makes the strict build fail on a link to a missing heading, as it fails on a page that the navigation leaves out (item 4). Step 10 breaks a link to see it.
- No failure before the pages. The test finds no page with code before Step 3, since the README and the changelog have none, so Step 2 sees pytest skip its empty set of cases. Step 11 renames `Conv.summary`, which the code of getting started calls, to see the test catch a page that the code left behind.

- [ ] **Step 1: Write the test of the pages**

In `tests/test_package.py`, replace:
````python
import re

import openconv
````
with:
````python
import re
from pathlib import Path

import pytest

import openconv

ROOT = Path(__file__).parents[1]
CODE = re.compile(r"^```python\n(.*?)^```$", flags=re.MULTILINE | re.DOTALL)
SITE = [ROOT / "README.md", *sorted(ROOT.glob("docs/*.md")), *sorted(ROOT.glob("docs/reference/*.md"))]
PAGES = [path for path in SITE if CODE.search(path.read_text())]
````

In `tests/test_package.py`, replace:
```python
    assert failing == []
```
with:
```python
    assert failing == []


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_page_code_runs_and_prints_its_results(page, tmp_path, monkeypatch, capsys):
    """The code blocks of a page run in order, as one script, and print the errors that the page quotes."""
    monkeypatch.chdir(tmp_path)
    namespace = {}
    for block in CODE.findall(page.read_text()):
        exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    assert "largest" in capsys.readouterr().out
```

- [ ] **Step 2: Run it before the pages exist**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -rs tests/test_package.py`
Expected: `3 passed, 1 skipped in 0.02s`, and the reason `got empty parameter set for (page)`. No page has code yet.

- [ ] **Step 3: Write getting started, the kernel catalogue and the grids**

Create `docs/getting-started.md`:
````markdown
# Getting started

## Install

openConv needs Python 3.14 on Linux or macOS. pip installs NumPy, SciPy, mpmath and platformdirs with it.

```bash
pip install openconv
```

A checkout of the repository installs the package with the tools for the tests, the examples and the docs:

```bash
git clone https://github.com/oliverhaas/openConv
cd openConv
uv sync
uv run pytest
```

## A first transform

The Abel transform

$$
g(y) = \int_y^\infty \frac{2r\, f(r)}{\sqrt{r^2 - y^2}}\, \mathrm{d}r
$$

of $f(r) = e^{-r^2}$ is $\sqrt{\pi}\, e^{-y^2}$. Its kernel is a built-in, and a Log grid holds the data from near
$r = 0$ to far out with few nodes:

```python
import numpy as np

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)  # from r = 0.001 to 8.1
abel = oc.Conv(oc.kernels.abel(), grid)
f = np.exp(-(grid.r**2))
g = abel.execute(f)

reference = np.sqrt(np.pi) * np.exp(-(abel.y**2))
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of about $10^{-9}$, and each halving of the step $h$ divides it by about 90, as the order 6.5
of the corrections at the point $r = y$ predicts. `oc.Conv` makes the plan: it takes the kernel and the grid, computes
the weights that correct the trapezoidal sum near the singular points of the kernel and near the grid ends, and keeps
them. `execute` applies the plan to the samples at the nodes `grid.r` and returns the result at the outputs `abel.y`,
here the nodes themselves. One plan serves any number of data sets, each at the cost of a matrix product, and samples of
shape `(n, m)` transform `m` data sets in one call.

## What the plan did

`summary()` reports the backend, the memory, the sites of the corrections and where their moments came from, the points
where the result can turn singular, and the time that each part of the plan took:

```python
print(abel.summary())
```

The line of the meeting points says that the result can carry the terms $(8.1 - y)^{1/2}$, $(8.1 - y)^{3/2}$ and so on
near the grid end, where the point $r = y$ of the kernel meets it. A plan that takes this result as its data declares
them ([forms and chains](forms-and-chains.md)).

`estimate_error(f)` reruns the transform on every second and every fourth node and returns, for every fourth output, an
estimate of the error and the order that the three grids show:

```python
estimate = abel.estimate_error(f)
print(f"largest estimate {estimate.error.max():.1e}, median order {np.nanmedian(estimate.order):.1f}")
```

It prints the largest estimate $1.4 \times 10^{-9}$ and the median order 6.8. An order well below the order of the plan,
6 by default, points to a singular point of the kernel or of the data that the plan does not know of. [Backends and
accuracy](backends-and-accuracy.md) says how far the estimate holds.

## Outputs between the nodes

The Hilbert transform

$$
g(y) = \frac{1}{\pi} \, \mathrm{p.v.} \int_0^3 \frac{f(r)}{y - r}\, \mathrm{d}r
$$

is a principal value, which needs nodes on both sides of $y$. The outputs can sit a fixed fraction of a step past the
nodes, here half a step:

```python
from scipy.special import expi

grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
hilbert = oc.Conv(oc.kernels.hilbert(), grid, output_shift=0.5)
g = hilbert.execute(np.exp(grid.r))

y = hilbert.y
reference = -np.exp(y) / np.pi * (expi(3 - y) - expi(-y))
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of about $10^{-10}$. The last output lies half a step past the grid end. With `output_shift=0`
the first output sits on the grid end $r = 0$, where the principal value has nodes on one side only, and the plan raises
a `ValueError` that names the output and suggests `output_shift=0.5`.

## Next steps

- [The kernel catalogue](kernels.md) lists the 20 built-in kernels and the grids each one supports.
- [Grids](grids.md) shows the grids, the outputs and the data that are even or odd about $r = 0$.
- [Declaring kernels](declaring-kernels.md) shows how to declare a kernel of your own by its singular points, fit one
  from a function, or take one from its samples.
- [Forms and chains](forms-and-chains.md) shows how a plan takes data and returns results that are singular at known
  points, so that the result of one plan is the data of the next.
- [Backends and accuracy](backends-and-accuracy.md) compares the backends and shows how the order and the accuracy goal
  set the error.
- [The math](math.md) derives the corrections and their weights.
- [The examples](examples/index.md) show each kernel and each of these tasks in a script with its plot.
````

Create `docs/kernels.md`:
````markdown
# The kernel catalogue

A plan computes

$$
g(y) = \int_a^b K(y, r)\, f(r)\, \mathrm{d}r
$$

on the range $[a, b]$ of its grid. The 20 kernels in `oc.kernels` come with their singular points declared, so a plan
corrects the trapezoidal sum at each of them without further input:

| # | constructor | $K(y, r)$ | singular points | structure | natural grid |
|---|---|---|---|---|---|
| 1 | `gaussian(sigma)` | $e^{-(y - r)^2 / (2\sigma^2)}$ | none | difference | Uniform |
| 2 | `lorentzian(a)` | $\frac{a}{\pi ((y - r)^2 + a^2)}$ | poles at $y \pm \mathrm{i} a$ | difference | Uniform |
| 3 | `soft_coulomb(eps)` | $((y - r)^2 + \varepsilon^2)^{-1/2}$ | branch points at $y \pm \mathrm{i} \varepsilon$ | difference | Uniform |
| 4 | `exponential(kappa)` | $e^{-\kappa \lvert y - r \rvert}$ | kink at $y$ | difference | Uniform |
| 5 | `causal_exponential(tau)` | $e^{-(y - r)/\tau}$, $r < y$ | jump at $y$ | difference | Uniform |
| 6 | `running_integral()` | $1$, $r < y$ | jump at $y$ | difference | Uniform |
| 7 | `riesz(alpha)` | $\lvert y - r \rvert^{-\alpha}$, $0 < \alpha < 1$ | power at $y$ | difference | Uniform |
| 8 | `riemann_liouville(nu)` | $(y - r)^{\nu - 1} / \Gamma(\nu)$, $r < y$ | one-sided power at $y$, meets the grid start | difference | Uniform |
| 9 | `logarithmic()` | $\log \lvert y - r \rvert$ | log at $y$ | difference | Uniform |
| 10 | `hilbert()` | $\frac{1}{\pi (y - r)}$ | principal value at $y$ | difference | Uniform |
| 11 | `finite_hilbert()` | $\frac{1}{\pi (y - r)}$ on $[-1, 1]$ | principal value at $y$, meets the ends | difference | Uniform |
| 12 | `abel()` | $\frac{2r}{\sqrt{r^2 - y^2}}$, $r > y$ | power at $y$, meets $-y$ | homogeneous, $q = 0$ | Log |
| 13 | `abel_inverse_kernel()` | $\frac{1}{\sqrt{r^2 - y^2}}$, $r > y$ | as 12 | homogeneous, $q = -1$ | Log |
| 14 | `cormack(n)` | $\frac{2r\, T_n(y/r)}{\sqrt{r^2 - y^2}}$, $r > y$ | as 12, and a pole of order $n - 1$ at $r = 0$ for $n \ge 2$ | homogeneous, $q = 0$ | Log |
| 15 | `erdelyi_kober(nu)` | $\frac{2r\, (r^2 - y^2)^{\nu - 1}}{\Gamma(\nu)}$, $r > y$ | power at $y$, meets $-y$ | homogeneous, $q = 2\nu - 1$ | Log |
| 16 | `stieltjes()` | $\frac{1}{y + r}$ | pole at $-y$, meets the end $r = 0$ | homogeneous, $q = -1$ | Log |
| 17 | `kramers_kronig()` | $\frac{2}{\pi} \frac{r}{r^2 - y^2}$ | principal value at $y$, pole at $-y$ | homogeneous, $q = -1$ | Log |
| 18 | `multipole(l)` | $r_<^l / r_>^{l + 1}$ | kink at $y$ | homogeneous, $q = -1$ | Log |
| 19 | `screened_multipole(l, kappa)` | $(2l + 1)\, \kappa\, i_l(\kappa r_<)\, k_l(\kappa r_>)$ | kink at $y$ | none | Atomic |
| 20 | `thin_disc()` | $\frac{4r}{r + y}\, K\bigl(\frac{4ry}{(r + y)^2}\bigr)$ | log at $y$, meets $-y$ | homogeneous, $q = 0$ | Log |

**Structure.** A difference kernel depends on $y - r$ alone. A homogeneous kernel of degree $q$ satisfies
$K(\lambda y, \lambda r) = \lambda^q K(y, r)$ for $\lambda > 0$. On a grid that matches the structure, a Uniform grid
for a difference kernel and a Log grid for a homogeneous one, the corrections repeat from output to output, and the plan
computes them once.

**Special functions.** $r_< = \min(r, y)$ and $r_> = \max(r, y)$. $T_n$ is the Chebyshev polynomial of the first kind.
The modified spherical Bessel functions are $i_l(x) = \sqrt{\pi/(2x)}\, I_{l + 1/2}(x)$ and
$k_l(x) = \sqrt{2/(\pi x)}\, K_{l + 1/2}(x)$, so kernel 19 tends to kernel 18 as $\kappa \to 0$. $K(m)$ is the complete
elliptic integral of the first kind with parameter $m$, as in `scipy.special.ellipk`.

## Grids, steps and moments

**Grids.** Each kernel supports the grids that its accuracy tests cover. On another grid it plans, and warns that its
accuracy there is not known. No built-in supports Mapped grids. A grid "from $r = 0$" has its first node at $r = 0$, and
a grid "from half a step" has it half a step past $r = 0$ in $t$: `Uniform` with `start=0` or `start=h / 2`, and `Sinh`
or `Atomic` with `t0=0` or `t0=h / 2` ([grids](grids.md)).

| kernels | Uniform | Log | Sinh | Atomic |
|---|---|---|---|---|
| 1, 4 to 11 | any start | | | |
| 2, 3 | any start | yes | any start | from $r = 0$ and from half a step |
| 12 to 15 | from $r = 0$ and from half a step | yes | | from $r = 0$ and from half a step |
| 16, 18, 19 | | yes | | from $r = 0$ and from half a step |
| 17 | from $r = 0$ | yes | from $r = 0$ and from half a step | |
| 20 | | yes | | |

Data that is even or odd about $r = 0$ ([grids](grids.md#data-that-is-even-or-odd)) adds grids for kernels 5 and 10, and
rules out kernels 16, 17 and 20, as their sections say.

**Steps.** The corrections handle the singular points of a kernel, not its length scales. Kernels 1, 4, 5, 18 and 19
warn where the largest step passes a bound, which their sections name. At order 6 the bounds keep the errors near the
grid ends at about $10^{-3}$ or below in the tests that set them, and the errors grow fast past them.

**Moments.** The package ships the moments of the corrections of the built-ins at the default order 6, for the outputs
on the nodes and half a step past them, on their natural grids. Moments that depend on a parameter are computed at the
first plan that needs them and cached on disk: those of the exponents of kernels 7, 8 and 15, of the powers at $r = 0$
of kernels 14, 18 and 19, and of the complex points of kernels 2 and 3. That first plan can take a minute or more
([backends and accuracy](backends-and-accuracy.md#the-cache)).

## 1. Gaussian

$$
K(y, r) = e^{-(y - r)^2 / (2\sigma^2)}
$$

`gaussian(sigma)` has no singular points, so its plans correct only at the grid ends. It is a difference kernel and
supports Uniform grids. The steps need $h \le \sigma/2$. [example001](examples/example001.md) applies it with
$\sigma = 1/2$ to $e^{-r^2}$ on a Uniform grid from 0 to 3, against the closed form in erf.

![Kernel 1: the result against the reference, and the error.](examples/example001_gaussian.png)

## 2. Lorentzian

$$
K(y, r) = \frac{a}{\pi \bigl((y - r)^2 + a^2\bigr)}
$$

`lorentzian(a)` has poles at $y \pm \mathrm{i} a$, off the real axis. One complex point declares the pair. As $a$
shrinks the poles come near the axis, and the corrections keep their accuracy at any distance, so the steps need not
resolve $a$. It is a difference kernel. It supports Uniform and Sinh grids from any start, such as lines with $r = 0$ in
their middle, Log grids, and Atomic grids from $r = 0$ and from half a step. On Uniform grids the moments depend on
$a/h$. On the other grids the poles move with the output in $t$, and a first plan computes moments for each output.
[example002](examples/example002.md) applies it with $a = 0.1$ to $e^{-r^2}$ on a Uniform grid from $-6$ to 6, against
the Voigt profile, the real part of the Faddeeva function.

![Kernel 2: the result against the reference, and the error.](examples/example002_lorentzian.png)

## 3. Soft Coulomb

$$
K(y, r) = \bigl((y - r)^2 + \varepsilon^2\bigr)^{-1/2}
$$

`soft_coulomb(eps)` has branch points at $y \pm \mathrm{i} \varepsilon$, which one complex point declares, as for kernel
2. It is a difference kernel and supports the grids of kernel 2. [example003](examples/example003.md) applies it with
   $\varepsilon = 0.1$ to $e^{-r^2}$ on a Uniform grid from $-6$ to 6, against SciPy's quadrature in $v$, where
   $r = y + \varepsilon \sinh v$.

![Kernel 3: the result against the reference, and the error.](examples/example003_soft_coulomb.png)

## 4. Exponential

$$
K(y, r) = e^{-\kappa \lvert y - r \rvert}
$$

`exponential(kappa)` has a kink at $y$, where its first derivative jumps. It is declared as one term with the factor
$\lvert r - y \rvert$, so the rule reaches order $k + 2$ at the kink, and $k + 1$ near the grid ends. It is a difference
kernel and supports Uniform grids. The steps need $\kappa h \le 1/2$: near the grid ends the terms grow to about
$e^{(k - 1) \kappa h}$ times the kernel, and where they pass 100 times, from about $\kappa h = 0.92$ at order 6, the
plan raises. [example004](examples/example004.md) applies it with $\kappa = 2$ to $e^{-r^2}$ on a Uniform grid from 0 to
3, against the closed form in erfc.

![Kernel 4: the result against the reference, and the error.](examples/example004_exponential.png)

## 5. Causal exponential

$$
K(y, r) = e^{-(y - r)/\tau} \quad \text{for } r < y, \qquad 0 \quad \text{for } r > y
$$

`causal_exponential(tau)` jumps at $y$. It is a difference kernel and supports Uniform grids, and for data that is even
or odd about $r = 0$ also Log grids and Atomic grids from $r = 0$ and from half a step. The steps need $h \le \tau/2$.
[example005](examples/example005.md) applies it with $\tau = 1/2$ to $e^{-r^2}$ on a Uniform grid from 0 to 3, against
the closed form in erf.

![Kernel 5: the result against the reference, and the error.](examples/example005_causal_exponential.png)

## 6. Running integral

$$
K(y, r) = 1 \quad \text{for } r < y, \qquad 0 \quad \text{for } r > y
$$

so that $g(y) = \int_a^y f(r)\, \mathrm{d}r$. `running_integral()` jumps at $y$. It is a difference kernel and supports
Uniform grids. [example006](examples/example006.md) applies it to $e^{-r^2}$ on a Uniform grid from 0 to 3, against
$\sqrt{\pi}\, \mathrm{erf}(y) / 2$.

![Kernel 6: the result against the reference, and the error.](examples/example006_running_integral.png)

## 7. Riesz

$$
K(y, r) = \lvert y - r \rvert^{-\alpha}, \quad 0 < \alpha < 1
$$

`riesz(alpha)` has a power at $y$. It is a difference kernel and supports Uniform grids. A first plan computes the
moments of its exponent. [example007](examples/example007.md) applies it with $\alpha = 1/2$ to $e^r$ on a Uniform grid
from 0 to 3, against the closed form in the incomplete gamma function and ${}_1F_1$.

![Kernel 7: the result against the reference, and the error.](examples/example007_riesz.png)

## 8. Riemann-Liouville

$$
K(y, r) = \frac{(y - r)^{\nu - 1}}{\Gamma(\nu)} \quad \text{for } r < y, \qquad 0 \quad \text{for } r > y
$$

`riemann_liouville(nu)`, for $\nu > 0$, is the fractional integral of order $\nu$. Its one-sided power at $y$ meets the
grid start at $y = a$. It is a difference kernel and supports Uniform grids. A first plan computes the moments of its
exponent. [example008](examples/example008.md) applies it with $\nu = 1/2$ to $e^r$ on a Uniform grid from 0 to 3,
against $e^y P(\nu, y)$, with the regularized incomplete gamma function $P$.

![Kernel 8: the result against the reference, and the error.](examples/example008_riemann_liouville.png)

## 9. Logarithm

$$
K(y, r) = \log \lvert y - r \rvert
$$

`logarithmic()` has a log at $y$. It is a difference kernel and supports Uniform grids.
[example009](examples/example009.md) applies it to $e^r$ on a Uniform grid from 0 to 3, with the outputs half a step
past the nodes, against the closed form in exponential integrals.

![Kernel 9: the result against the reference, and the error.](examples/example009_logarithmic.png)

## 10. Hilbert

$$
K(y, r) = \frac{1}{\pi (y - r)}
$$

`hilbert()` has a principal value at $y$, which needs nodes on both sides of $y$. On an output at a grid end the
integral diverges, and the plan raises and suggests `output_shift=0.5`. It is a difference kernel and supports Uniform
grids, and for data that is even or odd about $r = 0$ also Log grids, Atomic grids from $r = 0$ and from half a step,
and Sinh grids from $r = 0$ and from half a step. [example010](examples/example010.md) applies it to $e^r$ on a Uniform
grid from 0 to 3, with the outputs half a step past the nodes, against the closed form in exponential integrals.

![Kernel 10: the result against the reference, and the error.](examples/example010_hilbert.png)

## 11. Finite Hilbert

$$
K(y, r) = \frac{1}{\pi (y - r)}, \quad -1 \le r \le 1
$$

`finite_hilbert()` is kernel 10 on a grid from $-1$ to 1, where the principal value meets the ends. It is a difference
kernel and supports Uniform grids. [example011](examples/example011.md) applies it to $e^r$, with the outputs half a
step past the nodes, against the closed form in exponential integrals.

![Kernel 11: the result against the reference, and the error.](examples/example011_finite_hilbert.png)

## 12. Abel

$$
K(y, r) = \frac{2r}{\sqrt{r^2 - y^2}} \quad \text{for } r > y, \qquad 0 \quad \text{for } r < y
$$

`abel()` gives the integral of a radial function $f(r)$ in the plane along a line at distance $y$ from its center. It
has powers at $y$ and at $-y$, which meets $y$ at $y = 0$, and declares the zero of $2r$ at $r = 0$. It is homogeneous
of degree 0 and supports Log grids, and Atomic and Uniform grids from $r = 0$ and from half a step.
[example012](examples/example012.md) applies it to $e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1, against
$\sqrt{\pi}\, e^{-y^2}$.

![Kernel 12: the result against the reference, and the error.](examples/example012_abel.png)

## 13. Inverse Abel kernel

$$
K(y, r) = \frac{1}{\sqrt{r^2 - y^2}} \quad \text{for } r > y, \qquad 0 \quad \text{for } r < y
$$

`abel_inverse_kernel()` has the points of kernel 12. Applied to the derivative $F'(r)$ of a projection $F$, it gives
$-\pi$ times the radial function. It is homogeneous of degree $-1$ and supports the grids of kernel 12. On a grid from
$r = 0$ with the outputs on the nodes, its integral at $y = 0$ diverges unless the data vanish at $r = 0$, and the data
form declares that zero ([forms and chains](forms-and-chains.md)). [example013](examples/example013.md) applies it to
$e^{-r}$ on a Log grid from $10^{-3}$ to 41, against the Bessel function $K_0(y)$.

![Kernel 13: the result against the reference, and the error.](examples/example013_abel_inverse_kernel.png)

## 14. Cormack

$$
K(y, r) = \frac{2r\, T_n(y/r)}{\sqrt{r^2 - y^2}} \quad \text{for } r > y, \qquad 0 \quad \text{for } r < y
$$

`cormack(n)` gives the projections of the angular harmonics of order $n$ in the plane, so `cormack(0)` is kernel 12. It
has the points of kernel 12, and for $n \ge 2$ a pole of order $n - 1$ at $r = 0$, which it declares. It is homogeneous
of degree 0 and supports the grids of kernel 12. Data of order $n$ vanish like $r^n$ at $r = 0$, and on the grids from
$r = 0$ or half a step the data form declares that zero, such as `power(3, at=0)` for `cormack(3)`. Without it the order
of `cormack(3)` near the grid start drops from about 6.7 to between 4 and 5.3 at order 6.
[example014](examples/example014.md) applies it with $n = 3$ to $r^3 e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1,
against $\sqrt{\pi}\, y (y^2 - 3/2)\, e^{-y^2}$, a Hermite polynomial times a Gaussian.

![Kernel 14: the result against the reference, and the error.](examples/example014_cormack.png)

## 15. Erdélyi-Kober

$$
K(y, r) = \frac{2r\, (r^2 - y^2)^{\nu - 1}}{\Gamma(\nu)} \quad \text{for } r > y, \qquad 0 \quad \text{for } r < y
$$

`erdelyi_kober(nu)`, for $\nu > 0$, is the fractional integral of order $\nu$ in $r^2$, and $\nu = 1/2$ gives
$1/\sqrt{\pi}$ times kernel 12. It has powers at $y$ and $-y$, and declares the zero of $2r$ at $r = 0$. It is
homogeneous of degree $2\nu - 1$ and supports the grids of kernel 12. A first plan computes the moments of its exponent.
[example015](examples/example015.md) applies it with $\nu = 1/4$ to $e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1,
against $e^{-y^2}$.

![Kernel 15: the result against the reference, and the error.](examples/example015_erdelyi_kober.png)

## 16. Stieltjes

$$
K(y, r) = \frac{1}{y + r}
$$

`stieltjes()` has a pole at $r = -y$, which meets the grid start $r = 0$ at $y = 0$. It is homogeneous of degree $-1$
and supports Log grids, and Atomic grids from $r = 0$ and from half a step. On the Atomic grids the data form declares a
zero of the data at $r = 0$, such as `power(1, at=0)` for $r e^{-r}$. With data that is even or odd about $r = 0$ the
line holds the pole, and the plan raises. [example016](examples/example016.md) applies it to $r e^{-r}$ on a Log grid
from $10^{-3}$ to 41, against the closed form in exponential integrals.

![Kernel 16: the result against the reference, and the error.](examples/example016_stieltjes.png)

## 17. Kramers-Kronig

$$
K(y, r) = \frac{2}{\pi} \frac{r}{r^2 - y^2}
$$

`kramers_kronig()` gives the real part of a causal response from its imaginary part:

$$
\chi'(\omega) = \frac{2}{\pi}\, \mathrm{p.v.} \int_0^\infty \frac{\omega' \chi''(\omega')}{\omega'^2 - \omega^2}\, \mathrm{d}\omega'
$$

It has a principal value at $y$ and a pole at $-y$, and declares the zero of $r$ at $r = 0$. It is homogeneous of degree
$-1$ and supports Log grids, Uniform grids from $r = 0$, and Sinh grids from $r = 0$ and from half a step, all with
`output_shift=0.5`. With data that is even or odd about $r = 0$ the line holds its pole $-y$, and the plan raises.
[example017](examples/example017.md) applies it to $r e^{-r}$ on a Log grid from $10^{-3}$ to 41, with the outputs half
a step past the nodes, against the closed form in exponential integrals.

![Kernel 17: the result against the reference, and the error.](examples/example017_kramers_kronig.png)

## 18. Multipole

$$
K(y, r) = \frac{r_<^l}{r_>^{l + 1}}
$$

`multipole(l)` is the coefficient of $P_l(\cos \gamma)$ in the expansion of
$1 / \lvert \mathbf{x} - \mathbf{x}' \rvert$. For a charge density $\rho(r) P_l(\cos \theta)$ in space, the data
$r^2 \rho(r)$ give the potential $\frac{4\pi}{2l + 1}\, g(y)\, P_l(\cos \theta)$. It has a kink at $y$, and is declared
as two pieces with their own support: the piece for $r < y$ declares its zero $r^l$ at $r = 0$, and the piece for
$r > y$ its pole $r^{-(l + 1)}$. It is homogeneous of degree $-1$ and supports Log grids, and Atomic grids from $r = 0$
and from half a step. The steps need $l h \le 0.3$ in $t$, since $(r/y)^l$ changes by $e^{l h}$ from step to step.
[example018](examples/example018.md) applies it with $l = 2$ to $r^4 e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1, the
quadrupole potential of the density $r^2 e^{-r^2}$, against the closed form in the incomplete gamma function.

![Kernel 18: the result against the reference, and the error.](examples/example018_multipole.png)

## 19. Screened multipole

$$
K(y, r) = (2l + 1)\, \kappa\, i_l(\kappa r_<)\, k_l(\kappa r_>)
$$

`screened_multipole(l, kappa)` is the coefficient of $P_l(\cos \gamma)$ in the expansion of the Yukawa potential
$e^{-\kappa \lvert \mathbf{x} - \mathbf{x}' \rvert} / \lvert \mathbf{x} - \mathbf{x}' \rvert$, and tends to kernel 18 as
$\kappa \to 0$. It has a kink at $y$, and is declared as two pieces, with the zero and the pole at $r = 0$ of kernel 18.
It has no structure, and supports Log grids, and Atomic grids from $r = 0$ and from half a step. The steps need
$l h \le 0.3$ in $t$, as for kernel 18, and $\kappa \Delta r \le 1/2$ for the largest step $\Delta r$, as for kernel 4.
A first plan computes the moments of its powers at $r = 0$. [example019](examples/example019.md) applies it with $l = 0$
and $\kappa = 3$ to $r^2 e^{-r^2}$ on an Atomic grid from 0 to 5, the Yukawa potential of the density $e^{-r^2}$, with
the factor $r^2$ in the data form, against the closed form in erf.

![Kernel 19: the result against the reference, and the error.](examples/example019_screened_multipole.png)

## 20. Thin disc

$$
K(y, r) = \frac{4r}{r + y}\, K\Bigl(\frac{4ry}{(r + y)^2}\Bigr)
$$

`thin_disc()` gives the potential in its plane of a thin disc with the surface density $f(r)$. It has a log at $y$. It
is declared as the log times its coefficient in closed form, and a rest that is smooth at $y$. Its terms grow with
$\lvert \log r \rvert$ and cancel, so units in which the grid ends near $r = 1$ keep them small. It is homogeneous of
degree 0 and supports Log grids only: its coefficient behaves like $r \log r$ at $r = 0$, so a plan on a grid from
$r = 0$ raises. [example020](examples/example020.md) applies it to 1 on a Log grid from $10^{-3}$ to 2.98, the potential
of a uniform annulus, against the closed form in complete elliptic integrals.

![Kernel 20: the result against the reference, and the error.](examples/example020_thin_disc.png)
````

Create `docs/grids.md`:
````markdown
# Grids

A grid holds $n$ nodes $t_j = t_0 + j h$, uniform in a variable $t$, and their points $r_j = \varphi(t_j)$ under a map
$\varphi$. The data are the samples at `grid.r`. The corrections work in $t$, where the steps are uniform: the map moves
the singular points of the kernel and of the data to $t$, and keeps their type, so a power stays a power.

## The grids

| grid | nodes | use |
|---|---|---|
| `Uniform(h=0.01, n=1000, start=0.0)` | $r_j = \mathrm{start} + j h$ | difference kernels on an interval or a line |
| `Log(r0=1e-6, h=0.02, n=1500)` | $r_j = r_0 e^{j h}$ | homogeneous kernels, data over many decades |
| `Sinh(r0=0.01, h=0.02, n=800, t0=0.0)` | $r_j = r_0 \sinh(t_0 + j h)$ | steps of about $r_0 h$ near $r = 0$ and $r h$ far out, on a half line or a line |
| `Atomic(r0=0.01, h=0.02, n=800, t0=0.0)` | $r_j = r_0 (e^{t_0 + j h} - 1)$ | radial data from $r = 0$, with steps of about $r_0 h$ near it and $r h$ far out |
| `Mapped(phi, dphi, inverse, h=0.01, n=1000, t0=0.0)` | $r_j = \varphi(t_0 + j h)$ | a map of your own |

A grid exposes `t`, `r`, `h`, `n` and its map `grid.map`, with `phi`, `dphi` and `inverse`. Grids are frozen
dataclasses, and `n` runs from 2 to $10^{11}$.

- **Log grids** have no $r = 0$, so an integral that starts at 0 misses $[0, r_0]$. Choose $r_0$ where that part of the
  integral is below the accuracy you need. Each decade of $r$ costs about $2.3/h$ nodes.
- **Sinh and Atomic grids** reach $r = 0$: `t0=0` puts the first node at $r = 0$, and `t0=h / 2` half a step past it in
  $t$. A Sinh grid with a negative `t0` spans a line with $r = 0$ in its middle. For a Uniform grid `start` is $t_0$, so
  `start=0` and `start=h / 2` do the same.
- **Natural grids.** Each built-in kernel supports some of these grids and warns on the others, and the moments of its
  corrections ship with the package for its natural grid ([the kernel catalogue](kernels.md)).

## Outputs

`output_shift` $\theta$, from 0 to below 1, puts the outputs at $\varphi(t_0 + (i + \theta) h)$ for
$i = 0, \dots, n - 1$, a fixed fraction of a step past the nodes in $t$. On a Log grid that is a fixed ratio
$e^{\theta h}$. `conv.y` holds the outputs and `conv.output_grid` is their grid, `grid.shifted(theta)`. With
$\theta > 0$ the last output lies past the grid end, and the integral still runs over the range of the grid only.

The outputs move off the nodes where an output on a node would meet a point at which the integral diverges: a principal
value at a grid end, as for the Hilbert kernel, or a point of the kernel that meets a point of the data. The plan raises
in those cases, names the output, and suggests `output_shift=0.5`.

## Ends

The integral runs over the range of the grid, from $\varphi(t_0)$ to $\varphi(t_{n - 1})$, and the data outside it count
as zero. Both ends get their corrections automatically, so data that do not vanish at an end cost no accuracy, as long
as they are smooth there or their singular form there is declared ([forms and chains](forms-and-chains.md)). An end near
a point of the kernel, such as $r = y$ at the outputs next to it, gets corrections that hold the point.

## Data that is even or odd

`parity="even"` or `parity="odd"` declares the data even or odd about $r = 0$, $F(-r) = \pm F(r)$. The plan then
computes

$$
g(y) = \int_{-R}^{R} K(y, r)\, F(r)\, \mathrm{d}r
$$

from the samples on $r \ge 0$, with $R$ the far end of the grid. The Hilbert transform of the odd function $r e^{-r^2}$
on the whole line is $(2 y D(y) - 1)/\sqrt{\pi}$, with Dawson's function $D$:

```python
import numpy as np
from scipy.special import dawsn

import openconv as oc

grid = oc.grids.Uniform(h=1 / 16, n=129)  # from r = 0 to 8
hilbert = oc.Conv(oc.kernels.hilbert(), grid, output_shift=0.5, parity="odd")
g = hilbert.execute(grid.r * np.exp(-(grid.r**2)))

y = hilbert.y
reference = (2 * y * dawsn(y) - 1) / np.sqrt(np.pi)
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of $2.4 \times 10^{-16}$. The plan uses one of two methods:

- **The full line.** On Uniform grids with `start` 0 or $h/2$ and Sinh grids with `t0` 0 or $h/2$, the map is odd about
  $r = 0$, and the plan sums over the grid and its mirror image: $2n - 1$ nodes from $r = 0$, and $2n$ from half a step.
  The full line has no end at $r = 0$, so where the data are smooth on it the errors fall to rounding. It doubles the
  nodes, and `backend="auto"` counts them, so it takes the FMM from $n > 1000$ on.
- **The fold.** On Log, Atomic and Mapped grids the plan folds the kernel into $K(y, r) \pm K(y, -r)$ on the grid, and
  declares the mirror images of its points. So the Hilbert kernel with odd data becomes the Kramers-Kronig kernel, up to
  its sign. The fold keeps the nodes of the grid and has its end at $r = 0$, where it converges at the order of the
  plan: at $h = 1/64$ and order 6 the fold misses by $6.2 \times 10^{-11}$ where the full line misses by
  $6.6 \times 10^{-14}$. A Log grid leaves out $[-r_0, r_0]$.

Parity needs a grid that starts at $r = 0$ or half a step from it, or a Log grid. A kernel that is zero for $r < y$,
such as kernels 12 to 15, never reaches $r < 0$ from the outputs, and parity leaves it as it is. Near $r = 0$ the image
can cancel the kernel, as the odd fold of `exponential(1)` does at small $y$, and then the plan raises and points to the
full line. On the full line a data form must be even or odd too: a factor at $\sigma \ne 0$ needs an equal factor at
$-\sigma$. An odd factor at $r = 0$, such as `power(1, at=0, odd=True)`, flips the parity of the samples.
[example104](examples/example104.md) compares the full line, the fold and the half line.

## Maps of your own

`Mapped(phi, dphi, inverse, h, n, t0)` takes the map $\varphi$, its derivative and its inverse. All three must be
vectorized and analytic, and accept complex arguments, since the points of a kernel can be complex or map to complex
$t$. $\varphi$ must be increasing on the real axis, or the grid raises. `oc.grids.linear()`, `exponential(r0)`,
`hyperbolic(r0)` and `shifted_exponential(r0)` are the maps of the built-in grids.

The map $\varphi(t) = \tanh t$ puts the nodes close together near both ends of $(-1, 1)$, where the data
$1/\sqrt{1 - r^2}$ are steep, while $f(\varphi(t))\, \varphi'(t) = 1/\cosh t$ is smooth in $t$. A kernel of your own
gives the running integral, whose reference is $\arcsin y - \arcsin r_0$:

```python
running = oc.Kernel(oc.Term(1.0), support="r < y", difference=True)


def f(r):
    return 1 / np.sqrt(1 - r**2)


grid = oc.grids.Mapped(np.tanh, lambda t: 1 / np.cosh(t) ** 2, np.arctanh, h=1 / 16, n=97, t0=-3)
conv = oc.Conv(running, grid)
g = conv.execute(f(grid.r))
reference = np.arcsin(conv.y) - np.arcsin(grid.r[0])
print(f"largest error {np.abs(g - reference).max():.1e}")

uniform = oc.grids.Uniform(h=2 * grid.r[-1] / 96, n=97, start=grid.r[0])
plain = oc.Conv(running, uniform)
g = plain.execute(f(uniform.r))
reference = np.arcsin(plain.y) - np.arcsin(uniform.r[0])
print(f"largest error {np.abs(g - reference).max():.1e}")
```

Both grids span $-0.995$ to $0.995$ with 97 nodes. The mapped grid misses by $3.5 \times 10^{-10}$, and the Uniform grid
by $1.5 \times 10^{-2}$. No built-in kernel supports Mapped grids, so a built-in on one plans and warns that its
accuracy there is not known. A kernel of your own does not warn ([declaring kernels](declaring-kernels.md)).
````

- [ ] **Step 4: Write declaring kernels, forms and chains, and backends and accuracy**

Create `docs/declaring-kernels.md`:
````markdown
# Declaring kernels

A kernel that is not in [the catalogue](kernels.md) enters a plan in one of three ways:

- **`oc.Kernel`** declares it by its singular points: a sum of terms, each a smooth coefficient times power and log
  factors at points. The plan corrects every declared point to the order of the plan.
- **`oc.kernels.Fitted`** takes a smooth function of one variable, such as a function from SciPy, times declared
  factors, and fits it when the plan is made.
- **`oc.kernels.Sampled`** takes the values of a kernel at the offsets of one grid, such as the result of another plan.

## Terms and factors

A declared kernel is a sum of terms,

$$
K(y, r) = \sum_i c_i(y, r) \prod_j F_{ij}(y, r),
$$

with smooth coefficients $c_i$ and factors $F_{ij}$ that are singular at one point each:

- `oc.Term(coefficient, *factors, support=None)` is a term. The coefficient is a number or a vectorized callable
  `c(y, r)` that broadcasts its arguments.
- `oc.power(alpha, at, *, odd=False, logs=0)` is the factor $|r - \sigma|^\alpha \log^\ell |r - \sigma|$, with $\ell$
  the number `logs`. With `odd=True` it takes the sign of $r - \sigma$ too: $\alpha = -1$ then gives a principal value,
  and $\alpha = 0$ a jump.
- `oc.log(at)` is `oc.power(0, at, logs=1)`.
- The point `at` is a number, or a function $\sigma(y)$ of the output.

The Abel kernel $2r/\sqrt{r^2 - y^2}$ on $r > y$ is $2\, |r|\, |r - y|^{-1/2}\, |r + y|^{-1/2}$ there, one term with
three factors:

```python
import numpy as np

import openconv as oc

abel = oc.Kernel(
    oc.Term(2.0, oc.power(1, at=0), oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    support="r > y",
    homogeneous=0,
)
grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)
f = np.exp(-(grid.r**2))
g = oc.Conv(abel, grid).execute(f)
builtin = oc.Conv(oc.kernels.abel(), grid).execute(f)
print(f"largest difference {np.abs(g - builtin).max():.1e}")
```

It prints a largest difference of 0: `oc.kernels.abel()` is this declaration. The built-in kernels are all declarations
of this kind, which also know the grids they support.

A point can be complex. Then $|r - \sigma|^\alpha$ means $\left((r - \sigma)(r - \bar\sigma)\right)^{\alpha/2}$, which
is real on the real axis, so one factor declares the pair of points $\sigma$ and $\bar\sigma$. The log factor means
$\frac{1}{2} \log\left((r - \sigma)(r - \bar\sigma)\right)$, and an odd factor needs a real point. The Lorentzian
$\frac{a}{\pi} \frac{1}{(y - r)^2 + a^2}$ is the factor $|r - (y + ia)|^{-2}$, and its transform of $e^{-r^2}$ over the
line is the Voigt profile $\operatorname{Re} w(y + ia)$, with the Faddeeva function $w$:

```python
from scipy.special import wofz

a = 0.25
lorentzian = oc.Kernel(oc.Term(a / np.pi, oc.power(-2, at=lambda y: y + 1j * a)), difference=True)
grid = oc.grids.Uniform(h=1 / 32, n=385, start=-6.0)
conv = oc.Conv(lorentzian, grid)
g = conv.execute(np.exp(-(grid.r**2)))
reference = wofz(conv.y + 1j * a).real
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of $4.4 \times 10^{-16}$. The poles $y \pm ia$ lie 8 steps from the real axis. The plan takes
a few seconds, most of it for the weights at the complex points, whose moments depend on $a/h$.

## Support, value and flags

`oc.Kernel(*terms, value=None, support="all", difference=False, homogeneous=None)` takes the terms and four options:

- `support` is `"all"`, `"r > y"` or `"r < y"`, and cuts the kernel off at $r = y$. A term's own `support` overrides the
  kernel's for that term.
- `difference=True` declares $K(y, r) = \kappa(y - r)$, and `homogeneous=q` declares
  $K(\lambda y, \lambda r) = \lambda^q K(y, r)$. The plan checks both on sample points. A difference kernel has the same
  corrections at every output of a Uniform grid, and a homogeneous one on a Log grid, so the plan computes them once
  there, and the FMM shares its operators the same way.
- `value` is the whole kernel, a vectorized callable `value(y, r)`. The trapezoidal sum then takes `value`, and the
  corrections take the terms one by one at the sites that hold a point of the kernel, and `value` at the others. Pass it
  when the terms add up to the kernel only near their points, or when they cancel.

A kernel holds no grid, so one kernel serves any number of plans.

A kink, a jump in the first derivative, is a factor with $\alpha = 1$. The kernel $e^{-\kappa |y - r|}$ splits into two
smooth parts,

$$
e^{-\kappa |y - r|} = \cosh\left(\kappa (r - y)\right) - |r - y|\, \frac{\sinh\left(\kappa (r - y)\right)}{r - y},
$$

the second one times the kink $|r - y|$. The parts grow like $e^{\kappa |r - y|}$ and cancel, so the declaration passes
the kernel as `value` too:

```python
kappa = 2.0


def even(y, r):
    return np.cosh(kappa * (r - y))


def kink(y, r):
    x = kappa * (r - y)
    return -kappa * np.where(x == 0, 1.0, np.sinh(x) / np.where(x == 0, 1.0, x))


exponential = oc.Kernel(
    oc.Term(even),
    oc.Term(kink, oc.power(1, at=lambda y: y)),
    value=lambda y, r: np.exp(-kappa * np.abs(r - y)),
    difference=True,
)
grid = oc.grids.Uniform(h=1 / 32, n=257, start=-4.0)
f = np.exp(-(grid.r**2))
g = oc.Conv(exponential, grid).execute(f)
builtin = oc.Conv(oc.kernels.exponential(kappa), grid).execute(f)
print(f"largest difference {np.abs(g - builtin).max():.1e}")
```

It prints a largest difference of 0 against the built-in `exponential(2)`, which declares the kernel the same way.

## Rules

The plan corrects only what the declaration names. Five rules keep a declaration complete:

1. **Every nearby point.** Declare every point where the kernel is singular or has a kink and that can come within reach
   of the grid, including points outside the range of the data, such as Abel's $r = -y$.
2. **Zeros.** Declare a zero that meets a singular point. Abel's $2r$ is `power(1, at=0)`: at $y = 0$ the points $\pm y$
   merge into the pole $|r|^{-1}$, and the zero cancels it.
3. **Terms near the points.** The terms add up to the kernel near every declared point. When they hold only near the
   points, pass `value`: the planner checks that the terms add up to it where it corrects them one by one, and grid ends
   past the reach of a point, 163 steps at the default order and `eps`, take the kernel from `value`.
4. **Smooth coefficients.** A coefficient is smooth over the stencils of the sites where its term is corrected. The
   stencils reach a few nodes past the support boundary, so continue the coefficient smoothly past $r = y$. A
   coefficient with singular points of its own declares them as factors.
5. **Kinks.** Declare a kink as a factor with $\alpha = 1$, as above. Where the split puts singular points into the
   parts, declare pieces with their own support instead: $r_<^l / r_>^{l + 1}$ is the term $y^l r^{-l-1}$ on $r > y$
   plus the term $r^l y^{-l-1}$ on $r < y$, since both parts of a split would have a pole at $r = 0$. When the parts
   grow apart and cancel, as $\cosh$ and $\sinh$ do, pass `value` too.

The plan raises where it can tell that a declaration is wrong: a kernel that is not finite at a node away from its
declared points, points that meet where their exponents add up to a divergence, or a coefficient that is not finite past
the support. [example101](examples/example101.md) plans a declaration with each of these errors. A missed point that
leaves the kernel finite shows in the error estimate instead: $e^{-2 |y - r|}$ declared as one smooth term, without its
kink, gives the median order 2.0 in `estimate_error` on the grid above, where the declaration with the kink gives 8.0
([backends and accuracy](backends-and-accuracy.md)).

## Fitted kernels

`oc.kernels.Fitted(smooth, *factors, difference=False, homogeneous=None, support="all", tail=None, tol=1e-14)` takes the
kernel as a smooth function $s$ of one variable times declared factors $F_c$. A difference kernel, `difference=True`, is

$$
K(y, r) = s(y - r) \prod_c F_c(y, r),
$$

and a homogeneous one, `homogeneous=q`, with $\alpha_c$ the exponents of the factors, is

$$
K(y, r) = y^{q - \sum_c \alpha_c}\, s\left(\log \frac{r}{y}\right) \prod_c F_c(y, r).
$$

The plan fits $s$ when it is made, by piecewise Chebyshev polynomials over the offsets that the grid can reach, to the
relative tolerance `tol`, and never calls `smooth` again. Any vectorized callable works, such as a function from SciPy
or a NumPy Chebyshev series. The Airy function as a kernel, $K(y, r) = \operatorname{Ai}(y - r)$, takes $e^{-r^2}$ to
$\sqrt{\pi}\, e^{y/4 + 1/96} \operatorname{Ai}(y + 1/16)$:

```python
from scipy.special import airy

grid = oc.grids.Uniform(h=1 / 16, n=257, start=-8.0)
fitted = oc.kernels.Fitted(lambda x: airy(x)[0], difference=True)
conv = oc.Conv(fitted, grid)
g = conv.execute(np.exp(-(grid.r**2)))
y = conv.y
reference = np.sqrt(np.pi) * np.exp(y / 4 + 1 / 96) * airy(y + 1 / 16)[0]
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of $1.3 \times 10^{-15}$. The fit calls the function 8 times, at 2064 points in all, where a
dense plan of a declared kernel evaluates its coefficient at every pair of nodes. [example102](examples/example102.md)
plots this example.

- $s$ must be smooth across 0 on the scale of the steps. Declare its jumps and kinks as factors, or pass `tail=kappa`
  for $s(x) = G(x)\, e^{-\kappa |x|}$ with $G$ smooth across 0.
- A homogeneous Fitted kernel plans on Log grids only, and with data that is even or odd only when its support is
  `"r > y"`.
- The plan raises where the fit fails: a panel that does not converge at 1/1024 of the smallest step, values that are
  complex or not finite, or more than $10^6$ panels.

## Sampled kernels

`oc.kernels.Sampled(values, *, difference=None, homogeneous=None, parity=None, support="all", form=None)` takes the
kernel from its values at the offsets of one grid. A difference kernel, the default, plans on a Uniform grid, and a
homogeneous one, `homogeneous=q`, on a Log grid:

| kernel | grid | `values[m]` | $m$ |
|---|---|---|---|
| difference | Uniform | $\kappa\left((m - (n - 1) + \theta) h\right)$ | $0, \dots, 2n - 2$ |
| difference, `parity="even"` or `"odd"` | Uniform | $\kappa\left((m + \theta) h\right)$ | $0, \dots, n - 1$ |
| homogeneous | Log | $K\left(1, e^{(m - (n - 1) - \theta) h}\right)$ | $0, \dots, 2n - 2$ |

Here $\theta$ is the output shift, and the values cover every offset $y_i - r_j$, or every ratio $r_j / y_i$, of the
plan. `parity` declares $\kappa(-x) = \pm \kappa(x)$, which needs $\theta = 0$ or $1/2$. With data that is even or odd,
the nodes span the full line, and the values cover its offsets too. A wrong count raises a `ValueError` that names the
count and the offsets that the plan needs. A one-sided support, `"r > y"` or `"r < y"`, takes values that continue the
kernel smoothly past $r = y$. The values belong to one grid, so a Sampled kernel serves the plans on that grid only.

A singular kernel declares its singular structure with `form`, an `oc.Form` in the variable $x = y - r$ with its point
at 0, or $\rho = r / y$ with its point at 1 for a homogeneous kernel. The values then hold the kernel divided by the
factors of the form, which is smooth. The kernel $e^{-(y - r)^2} \log |y - r|$ from its samples:

```python
grid = oc.grids.Uniform(h=1 / 32, n=97)
x = (np.arange(2 * grid.n - 1) - (grid.n - 1)) * grid.h  # the offsets y - r, from -3 to 3
sampled = oc.kernels.Sampled(np.exp(-(x**2)), form=oc.Form(oc.log(at=0)))
declared = oc.Kernel(oc.Term(lambda y, r: np.exp(-((y - r) ** 2)), oc.log(at=lambda y: y)), difference=True)
f = np.exp(-(grid.r**2))
g = oc.Conv(sampled, grid).execute(f)
reference = oc.Conv(declared, grid).execute(f)
print(f"largest difference {np.abs(g - reference).max():.1e}")
```

It prints a largest difference of 0. The Hilbert kernel $1/(\pi x)$ in the same way takes `parity="odd"`, the form
`oc.Form(oc.power(-1, at=0, odd=True))` and the values $1/\pi$.

- **Extra families.** The result of another plan can carry terms such as $x^2 \log |x|$ at $x = 0$, which its samples
  cannot show. The form declares them as extra families, `oc.Form(extra=[oc.power(2, at=0, logs=1)])`. For a difference
  kernel with support `"all"` and no factors, the plan splits the values into $g + \sum_i c_i F_i$ and fits the
  coefficients $c_i$ to up to 16 samples on each side of $x = 0$. It raises when the fit holds over less than $k + 2$
  steps, with $k$ the order. The plan corrects the families at $r = y$ like the families of data instead where the data
  has factors, where the order is above 14, where the families have more than two terms such as $x^2 \log |x|$, where a
  side has too few samples for the fit, and for other Sampled kernels. [example201](examples/example201.md) convolves
  the projection of $e^{-r}$, the result of an Abel transform with the family $y^2 \log y$, this way.
- **Between the samples.** The FMM reads the kernel between the samples. It interpolates them with polynomials of degree
  16, of the values or of their logarithm, and where the polynomials miss `eps` it warns and sums those pairs directly,
  which takes more time and memory. Where the kernel is smooth, samples on a finer grid avoid that. Noise in the
  samples, float32 rounding or a kink keep the polynomials from holding them.
````

Create `docs/forms-and-chains.md`:
````markdown
# Forms and chains

A plan corrects the singular points of its kernel. Data and results with singular points of their own declare them with
a form, `oc.Form(*factors, extra=())`, which describes a function as

$$
f(r) = S(r) \Big[ f_0(r) + \sum_e R_e(r)\, f_e(r) \Big],
$$

with smooth $f_0$ and $f_e$. The factors $S$ are `power` and `log` factors at constant real or complex points, and the
extra families $R_e$ are single factors, listed in `extra`. A form holds no grid.

The plans on this page compute the moments of their corrections on their first run, for about half a minute each, and
keep them in [the cache](backends-and-accuracy.md#the-cache) for later runs.

## Data forms

With `data=form`, `execute` takes the samples of $f / S$. The plan adds $S$ to every term of the kernel, so it corrects
the points of $S$ where they meet the points of the kernel and the grid ends, as it corrects the kernel's own. The
samples hold an extra family only as one part of a sum, so the plan corrects it with weights of their own, which hold
the smooth part and the family at once, at sites near its point.

The running integral of $\sqrt{r}\, e^{-r}$ from 0 to $y$ is $\gamma(3/2, y)$, the lower incomplete gamma function. The
factor $r^{1/2}$ goes into the data form:

```python
import numpy as np
from scipy.special import gamma, gammainc

import openconv as oc

grid = oc.grids.Uniform(h=1 / 16, n=257)  # from r = 0 to 16
family = oc.Form(extra=[oc.power(1.5, at=0)])
first = oc.Conv(oc.kernels.running_integral(), grid, data=oc.Form(oc.power(0.5, at=0)), result=family)
g = first.execute(np.exp(-grid.r))  # the samples of f / S, with S = r^(1/2)

reference = gamma(1.5) * gammainc(1.5, first.y)
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of $7.3 \times 10^{-12}$. The same plan without the data form, on the samples of
$\sqrt{r}\, e^{-r}$, misses by $1.2 \times 10^{-3}$: the square root at the grid end drops the order of the corrections
there from 7 to 1.5. The result form `family` changes no number here. It declares the family $y^{3/2}$ that the result
carries at $y = 0$, for the next plan in [a chain](#chains).

## Result forms

With `result=form`, `execute` returns the samples of $g / R$, where $R$ is the product of the factors of the form. The
coefficient of each term gains the factor $1 / R(y)$, so a result form returns a result that is infinite or zero at a
point, or one that varies over many orders of magnitude, as smooth samples.

openAbel's modified forward transform, its mode $-2$, is the kernel $2y / \sqrt{r^2 - y^2}$ on $r > y$, with the data
form $r^{-2}$ and the result form $y^{-1}$. The factor $y$ of the kernel goes into the result form, so the plan takes
the kernel $2 / \sqrt{r^2 - y^2}$ and the result form $y^{-2}$. The field of a hydrogen atom in its ground state is
$h / r^2$, where $h = e^{-2r} (1 + 2r + 2r^2)$ is the charge within $r$: the nucleus and the part of the electron cloud
inside $r$. The plan takes $h$ and returns $H$, $y$ times the field across a straight line at the distance $y$ from the
nucleus, summed along it:

```python
from scipy.special import k0, k1

grid = oc.grids.Uniform(h=1 / 16, n=321)  # from r = 0 to 20
mode = oc.Conv(
    oc.Kernel(oc.Term(2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)), support="r > y"),
    grid,
    order=10,
    data=oc.Form(oc.power(-2, at=0)),  # execute takes h, where the field is h / r^2
    result=oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)]),  # it returns H, finite at y = 0
)
H = mode.execute(np.exp(-2 * grid.r) * (1 + 2 * grid.r + 2 * grid.r**2))

x = 2 * mode.y[1:]
reference = np.concatenate([[2.0], 2 * x * k1(x) + x**2 * k0(x)])  # with x = 2y, and H(0) = 2 h(0) = 2
print(f"largest error {np.abs(H - reference).max():.1e}, H(0) = {H[0]}")
```

It prints a largest error of $2.5 \times 10^{-11}$ and $H(0) = 2.0$. At $y = 0$ the result form is infinite, and the row
of that output is the limit of the rows as the output approaches 0, a limit row: it returns $H(0) = 2 h(0)$ exactly.
[example202](examples/example202.md) plots this plan against openAbel's mode $-2$.

The plan raises a `ValueError` where a result form cannot hold:

- where $R$ is zero at an output, since $g / R$ is infinite there unless the data vanish, with a hint to the output
  shift that moves the outputs off the point;
- where the result grows faster than $R$ toward one of its points;
- where $R$ is zero or not finite at an output away from its points;
- where a limit row reads a coefficient of the kernel that is not finite.

Log factors of $R$ at an output, and limit rows whose integrals are principal values or carry logs, raise
`NotImplementedError`. So does a limit row that interpolates the data at nodes near an extra family of the data form.

## Meeting points

Results turn singular where declared points meet as $y$ varies. Near such a point $y_*$,

$$
g(y) = g_0(y) + |y - y_*|^{\gamma} \left(\log |y - y_*|\right)^p g_1(y), \qquad \gamma = 1 + \sum_i \alpha_i,
$$

where the sum runs over the exponents of the factors that meet, $g_0$ and $g_1$ are smooth, and $p$ counts the logs of
the factors that meet, with one more where the exponent is a whole number. A complex point counts $\alpha / 2$, since
its declaration stands for the conjugate pair. For the samples $g / R$, the order of $1 / R$ at $y_*$ adds to $\gamma$.
Points meet in four ways: kernel points with data points, kernel points with each other, points with grid ends or the
support boundary, and complex points with the real axis.

`summary()` lists the meeting points within a step of the outputs, the points that meet at each, and the exponents $e$
of the terms $|y - y_*|^e$ that the result can carry there, with the families that the result form declares. For the
first plan above it prints

```text
meeting points (spec 8), where the result can carry the terms |y - y*|^e:
  y* = 0: data point 0, grid end 0, support r < y; e = 3/2, 5/2, 7/2, 9/2, 11/2, 13/2; declared 3/2
```

and for the mode $-2$ plan

```text
meeting points (spec 8), where the result can carry the terms |y - y*|^e:
  y* = 0: kernel points y and -y, data point 0, support r > y; e = 0, 1, 2 log, 3 log, 4 log, 5 log, 6 log, 7 log, 8 log, 9 log; declared 4 log
  y* = 20: kernel point y, grid end 20, support r > y; e = 1/2, 3/2, 5/2, 7/2, 9/2, 11/2, 13/2, 15/2, 17/2, 19/2; warning: no family declared
```

The list is a superset, since terms can cancel. In $H$ the terms $y^2 \log y$ cancel, and $y^4 \log y$ is the first
singular term at 0, so its result form declares that family only. A meeting point where the result form declares no
family is flagged with `warning: no family declared`, in the text of the summary and not as a `UserWarning`, since the
result is right either way. Only a next plan that takes the result as its data needs the family. A complex meeting point
$y_*$ stands for the conjugate pair, and its family is declared like a data factor there, with the exponent $2\gamma$:
the Abel transform of $1 / (1 + r^2)$ is $\pi / \sqrt{y^2 + 1} = \pi\, |y - i|^{-1}$, declared as `power(-1, at=1j)`.

## Chains

The samples that a plan returns are the samples that the next plan takes when the next plan's data form is the previous
plan's result form and its grid is the previous `output_grid`. The running integral of the first plan's result is
$y\, \gamma(3/2, y) - \gamma(5/2, y)$:

```python
second = oc.Conv(oc.kernels.running_integral(), first.output_grid, data=family)
g2 = second.execute(g)

y = second.y
reference = y * gamma(1.5) * gammainc(1.5, y) - gamma(2.5) * gammainc(2.5, y)
print(f"largest error {np.abs(g2 - reference).max():.1e}")
```

It prints a largest error of $1.1 \times 10^{-10}$. Without the family in the data form, the second plan misses by
$7.6 \times 10^{-6}$.

A plan returns samples and passes the families on as declarations. It does not split a result into its parts $g_0$ and
$g_1$: the split holds only near $y_*$, and a polynomial for $g_1$ from $k$ nodes, extended over $L$ nodes, multiplies
the rounding errors by about $(2L)^k$. [example201](examples/example201.md) chains four plans, with a Sampled kernel
between them, for the self-convolution of $e^{-r}$ in the plane.
````

Create `docs/backends-and-accuracy.md`:
````markdown
# Backends and accuracy

A plan computes $g = T f + C f$. $T$ is the trapezoidal sum over all pairs of nodes, and $C$ holds the corrections near
the singular points and the grid ends, a few entries per output. The backend applies $T$, and `scipy.sparse` applies
$C$. `execute` calls no kernel, so its cost is the cost of the two products.

## The backends

| backend | `"auto"` takes it | time per execute | memory |
|---|---|---|---|
| `"dense"` | up to $n = 2000$ | $n^2$ | $8 n^2$ bytes, 32 MB at $n = 2000$ |
| `"fmm"` | above $n = 2000$ | $n p$ | a few hundred bytes to a few kB per node |
| `"fft"` | never | $n \log n$ | $n$ |

On the full line of data that are even or odd, `"auto"` counts its $2n - 1$ or $2n$ nodes
([grids](grids.md#data-that-is-even-or-odd)).

- **dense** stores $T$ as a matrix and sums it with NumPy, so its error is the rounding of the sums. The tests take it
  as the reference.
- **fmm** is a fast multipole method with Chebyshev interpolation of $p$ nodes per box, $p = 19$ at the default `eps`.
  Where the kernel is a function of $y - r$ on a Uniform grid, or homogeneous on a Log grid, the boxes share their
  operators, and the FMM takes a few hundred bytes per node. Other kernels store an operator per pair of boxes, 15 to 30
  times $n p$ bytes, plus 0.5 to 2 kB per node near the diagonal. A narrow Gaussian on a grid that does not share
  operators takes the most, up to about 10 kB per node.
- **fft** is a comparison only. It applies to difference kernels on Uniform grids and homogeneous kernels on Log grids
  where the terms are the same at every output, and raises otherwise, as at the limit rows of a result form. `"auto"`
  never takes it. Its error scales with the largest output, not with each output. The convolution also sums outputs past
  the end of the grid. The FFT drops them, but their error spreads to every output, so it raises where these sums exceed
  10 times the largest output: at plan time for some homogeneous kernels of positive degree on Log grids, and at execute
  time for data that fall fast where the kernel grows.

The Gaussian $e^{-(y - r)^2 / (2 \sigma^2)}$ with $\sigma = 1/2$ applied to $e^{-r^2}$ on $[0, 8]$ shows the difference.
The result peaks near 0.58 and falls to $3 \times 10^{-19}$ at $y = 8$:

```python
import numpy as np
from scipy.special import erf

import openconv as oc

sigma = 0.5
grid = oc.grids.Uniform(h=1 / 512, n=4097)  # from r = 0 to 8
f = np.exp(-(grid.r**2))
y = grid.r
c, m = 1 + 1 / (2 * sigma**2), y / (1 + 2 * sigma**2)
reference = np.exp(-c * m * (y - m)) * np.sqrt(np.pi / c) / 2 * (erf(np.sqrt(c) * (8 - m)) + erf(np.sqrt(c) * m))
for backend in ["dense", "fmm", "fft"]:
    g = oc.Conv(oc.kernels.gaussian(sigma), grid, backend=backend).execute(f)
    print(f"{backend}: largest error divided by the result {np.max(np.abs(g - reference) / reference):.1e}")
```

It prints $6.4 \times 10^{-15}$ for the dense backend, $5.6 \times 10^{-15}$ for the FMM and 210 for the FFT. The FFT
misses each output by up to $4.4 \times 10^{-16}$, about the rounding of the largest output, so the outputs near $y = 8$
are off by up to 210 times their size. On the machine that built these pages the FMM planned in 0.6 s and executed in 3
ms, and the dense backend took 1.2 s and 8 ms. [example105](examples/example105.md) plots the times to plan and to
execute from 257 to 4097 nodes, and the error at every output.

## Order and eps

`order`, $k$ from 0 to 19, sets the corrections. Near a point with the exponent $\alpha$ the error falls like
$h^{k + 1 + \alpha}$, and like $h^{k + 1}$ at a grid end with smooth data, so a higher order gains digits fast on data
that are smooth on the scale of the steps. The Abel transform of [getting started](getting-started.md) on its Log grid
misses by

| `order` | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|
| largest error | $3.2 \times 10^{-5}$ | $1.1 \times 10^{-7}$ | $1.2 \times 10^{-9}$ | $2.1 \times 10^{-11}$ | $6.9 \times 10^{-13}$ |

A grid needs $n \ge k + 2$ nodes, and data with features on the scale of a few steps gain little from a higher order.
The default is 6.

`eps`, from the machine epsilon to $10^{-2}$, is the accuracy goal of each output: about
$\varepsilon \sum_j |K_{ij} f_j|$, plus the rounding of the points of the kernel. The default is $2.22 \times 10^{-15}$,
ten times the machine epsilon. The dense backend and the corrections meet it by construction. The FMM takes its $p$ from
it, 5 at $10^{-4}$, 10 at $10^{-8}$ and 19 at the default, and keeps every output within about ten times the goal, also
in the tails of kernels that decay exponentially. `eps` also sets how far the corrections at the grid ends look for the
points of the kernel: 163 steps at the default order and `eps`, 55 at order 10. The error of the corrections at order
$k$ usually decides the accuracy, so a larger `eps` gains little.

## The error estimate

`estimate_error(f)` runs the transform again on every second and every fourth node, with the same kernel and options,
and returns `Estimate(y, error, order)` at every fourth output, where the three grids share their outputs. With $g_1$,
$g_2$ and $g_4$ the results on the three grids, the order is $\log_2 \left(|g_2 - g_4| / |g_1 - g_2|\right)$, and the
error is $|g_1 - g_2| / (2^q - 1)$, with $q$ the order clipped to $[1, k + 2]$. The order is NaN where the differences
reach the floor $\varepsilon \max |g_1|$.

An order well below the order of the plan points to a singular point that the plan does not know of. The running
integral of $\sqrt{r}\, e^{-r}$ has the point $r^{1/2}$ at the grid end:

```python
grid = oc.grids.Uniform(h=1 / 16, n=257)  # from r = 0 to 16
r = grid.r
undeclared = oc.Conv(oc.kernels.running_integral(), grid)
declared = oc.Conv(oc.kernels.running_integral(), grid, data=oc.Form(oc.power(0.5, at=0)))
for name, conv, samples in [("undeclared", undeclared, np.sqrt(r) * np.exp(-r)), ("declared", declared, np.exp(-r))]:
    estimate = conv.estimate_error(samples)
    print(f"{name}: largest estimate {estimate.error.max():.1e}, median order {np.nanmedian(estimate.order):.1f}")
```

Undeclared, it prints the largest estimate $1.2 \times 10^{-3}$ and the median order 1.5, the order of the corrections
at the point $r^{1/2}$ that they treat as smooth. With the point declared in the data form ([forms and
chains](forms-and-chains.md)) it prints $5.4 \times 10^{-12}$ and 7.1. The true errors are $1.2 \times 10^{-3}$ and
$7.3 \times 10^{-12}$. The declared plan computes the moments of its corrections on its first run, for about half a
minute. [example106](examples/example106.md) plots the estimates against the errors.

How far the estimate holds:

- With the outputs on the nodes, `output_shift=0`, the estimate follows the error. Measured on the built-in kernels at
  order 6, the median of the estimate over the error lies between 1.0 and 1.8, and the largest estimate between 0.9 and
  5.4 times the largest error. One exception: where the largest error lies at a grid end, as for `multipole(2)`, the
  estimate can fall to a quarter of it.
- With the outputs half a step off the nodes, the outputs lie a half, a quarter and an eighth of a step off the nodes of
  the three grids, where the errors of the corrections differ. Then the estimate gives the order of magnitude: the
  median of the estimate over the error lies between 0.2 and 12 there.
- Within a few coarse steps of a grid end or a meeting point the order can fall to $k$ without a wrong declaration.
- Where the errors reach the rounding of the result, the estimate is its floor, ten times the machine epsilon times the
  largest output at the default `eps`.

It needs $n - 1$ divisible by 4. Otherwise it uses the largest leading part of the grid that is, and warns. It raises
below $4k + 5$ nodes, where every fourth node leaves fewer than $k + 2$. The plans on every second and every fourth node
are built on the first call and kept, and they repeat the warnings of the plan, since every fourth node can leave the
kernel short of steps where the grid itself resolves it. `summary()` lists them and their memory.

## The cache

The corrections come from the moments of the singular factors over the nodes near each site, computed with mpmath at 40
digits. The moments depend on the local problem in units of the step: the types of the points near a site and their
offsets from the nodes. So one set serves every grid with the same local problem, and every order up to 19.

- **Shipped.** The built-in kernels ship the moments for their natural grids, with the outputs on the nodes or half a
  step off them, so most of their plans compute none.
- **Cached.** Other moments are computed at first use and written to `.npy` files in `$OPENCONV_CACHE_DIR`, or in
  `platformdirs.user_cache_dir("openconv")` if it is not set. Files are written atomically, so parallel processes share
  the cache. Deleting the directory clears it.

`summary()` counts the local problems of the plan and where their moments came from, as in
`moments of 67 problems: 1 shipped, 0 cached, 66 computed` for the declared plan above, which computes them in about
half a minute. A later run reads them from the cache in milliseconds.

## Memory and threads

`summary()` gives the memory of $T$ and $C$ as the bytes of their arrays, the backend and its parameters, and the time
each part of the plan took. A plan holds no state that `execute` changes, so threads can share one plan.
`estimate_error` builds its plans once, under a lock, and `copy.deepcopy` copies a plan with them.
````

- [ ] **Step 5: Write the math page**

Create `docs/math.md`:
````markdown
# The math

A plan computes

$$
g(y) = \int_a^b K(y, r)\, f(r)\, \mathrm{d}r
$$

from the samples of $f$ with the trapezoidal rule, plus corrections near each point where the integrand is singular and
near the ends of the range. The corrections at a site come from one linear system, with the regularized moments of the
singular factors on its right side. The same system gives the weights of a single singular point, the weights where
points merge, the weights on mapped grids and the weights for data with singular points of their own. It also gives the
tables that openAbel and the 2020 openConv stored.

## The corrected trapezoidal rule

Near one end of the range, let $x \ge 0$ be the distance into it, and write the integrand as

$$
F(x) = x^{\alpha}\, u(x) \qquad \text{or} \qquad F(x) = x^{\alpha} \log x \; u(x), \qquad \alpha > -1,
$$

with $u$ smooth. A regular end has $\alpha = 0$, and the Abel kernels have $\alpha = -\tfrac12$ at $r = y$. The nodes
near the end are $x_j = (j + \theta) h$ with $0 \le \theta < 1$: $\theta = 0$ puts the end on a node, and
$\theta = \tfrac12$ half a step from it, as `output_shift=0.5` does with the points $r = y$ of the kernel.

The plain sum takes the nodes inside the range and leaves out a node on the end:

$$
T_h = h \sum_{x_j > 0} F(x_j) .
$$

Navot (1961) extended the Euler-Maclaurin formula to $F = x^{\alpha} u$. With the offset $\theta$, the Hurwitz zeta
function $\zeta(s, a)$ takes the place of $\zeta(s)$, and the error of the plain sum has the asymptotic expansion

$$
T_h - \int_0^{\infty} F(x)\, \mathrm{d}x \;\sim\; \sum_{\ell = 0}^{\infty} \frac{\zeta(-\alpha - \ell, a)}{\ell!}\, u^{(\ell)}(0)\, h^{\ell + \alpha + 1},
$$

with $a = 1$ for $\theta = 0$ and $a = \theta$ otherwise, the position of the first node inside in steps. The far end
adds terms of its own, which its own corrections remove.

**Weights.** A stencil $S$ of $k$ nodes near the end adds

$$
Q_h = T_h + h^{1 + \alpha} \sum_{j \in S} d_j\, u(x_j) .
$$

$Q_h$ is exact for $u(x) = x^m$, $m = 0, \dots, k - 1$, which removes the first $k$ terms of the expansion. That is a
$k \times k$ system:

$$
\sum_{j \in S} d_j\, (j + \theta)^m = -\zeta(-\alpha - m, a), \qquad m = 0, \dots, k - 1 .
$$

The weights depend only on $\alpha$, $\theta$ and $S$, and not on $h$, the kernel or the data. The error of $Q_h$ is
$O(h^{k + 1 + \alpha})$, and `order` sets $k$. The stencil is
$S_+ = \{-\lfloor (k - 1)/2 \rfloor, \dots, \lfloor k/2 \rfloor\}$ around the site, moved to stay inside the grid, so
that it is one-sided at a grid end. Kapur and Rokhlin (1997) tabulate such weights for $\lvert x \rvert^{\lambda}$ and
$\log \lvert x \rvert$, and Wu and Martinsson (2021) build them from zeta values, as here.

**Logs.** For $F = x^{\alpha} \log x \; u$, the derivative of the expansion in $\alpha$ gives

$$
Q_h = T_h + h^{1 + \alpha} \sum_{j \in S} \bigl( d_j \log h + e_j \bigr)\, u(x_j), \qquad \sum_{j \in S} e_j\, (j + \theta)^m = \zeta'(-\alpha - m, a),
$$

with $\zeta'$ the derivative in $s$ and $d_j$ the weights above. The error gains a factor $\log h$.

**Two known cases.** For $\alpha = 0$ and $m \ge 1$, $\zeta(-m) = -B_{m+1}/(m + 1)$ with the Bernoulli numbers $B$: the
end corrections of the 2020 openConv. For $\alpha = -\tfrac12$ the right side is $-\zeta(\tfrac12 - m)$: the corrections
of openAbel at $r = y$.

**Points inside the range.** A point such as $\lvert r - y \rvert^{\alpha}$ with data on both sides takes the rule on
each side, with the offset of that side and one stencil for both, and reaches the order $k + 1 + \alpha$.

## Sites with several points

The integral

$$
\int_y^{\infty} f(r)\, \frac{r}{\sqrt{r^2 - y^2}}\, \mathrm{d}r ,
$$

half of what `abel()` computes, has a kernel that is singular at $r = y$, the end of the range, and nearly singular from
the point $r = -y$ outside the range, $2y$ away. As $y \to 0$ the two points merge, and at $y = 0$ the kernel is 1. The
weights of $x^{-1/2}$ alone lose digits there, as the table below shows. The rule needs no split of the kernel into a
singular part and a nearly singular part: it keeps both in a weight $W$ and expands only the rest in the polynomial
basis. With $x = r - y$ the integral is

$$
\int_0^{\infty} W(x)\, u(x)\, \mathrm{d}x, \qquad W(x) = \frac{y + x}{\sqrt{x (x + 2y)}}, \qquad u(x) = f(y + x) .
$$

**The general rule.** A site is a declared point, a support boundary or a grid end. At a site, measure $t$ in steps,
$\xi = (t - t_*)/h$, with the nodes at $\xi_j = j + \theta$. $W$ is the product of the declared factors that the site
holds: its own, and those of the other sites and outside points within reach (below). $u$ is all the rest: the
coefficient, the far factors, the distortion of the grid, $\varphi'$ and the data. If the exponents in $W$ add up to
$p$, then $W = h^p\, w(\xi)$, and

$$
\int W u\, \mathrm{d}t \approx h \sum_{\xi_j \ne 0} W(\xi_j)\, u(\xi_j) + h^{1 + p} \sum_{j \in S} d_j\, u(\xi_j), \qquad \sum_{j \in S} d_j\, (j + \theta)^m = -Z_m ,
$$

with the regularized moments of $w$ over the sides of the site,

$$
Z_m = \operatorname{reg} \Bigl[ \sum_{\xi_j \ne 0} w(\xi_j)\, \xi_j^{\,m} - \int w(\xi)\, \xi^m\, \mathrm{d}\xi \Bigr] .
$$

"reg" leaves out the far ends, which have corrections of their own, and keeps the constant that belongs to the site. For
$w = \xi^{\alpha}$ on one unbounded side, $Z_m = \zeta(-\alpha - m, a)$, the rule of the last section. The weights
depend on $w$, the sides, $\theta$, $S$ and $k$, and not on $h$, the coefficient or the data.

For the Abel kernel, $w_n(\xi) = (n + \xi)/\sqrt{\xi (\xi + 2n)}$ with $n = y/h$, and $p = 0$. The weights depend on $n$
alone, so on a Uniform grid they form a table in $n$, as in openAbel. For $f = e^{-r^2}$, whose integral is
$\tfrac{\sqrt{\pi}}{2} e^{-y^2}$, at order 6 and $h = 1/64$ the errors at $y = n h$ are:

| $n$ | weights of $x^{-1/2}$ | weights of $Z_m(n)$ |
|---|---|---|
| 0 | not used: the kernel is 1 | $4.9 \times 10^{-14}$ |
| 1 | none: a node of the stencil lies on $r = -y$ | $8.6 \times 10^{-14}$ |
| 2 | $2.2 \times 10^{-6}$ | $1.1 \times 10^{-13}$ |
| 3 | $2.3 \times 10^{-7}$ | $1.3 \times 10^{-13}$ |
| 4 | $5.0 \times 10^{-8}$ | $1.5 \times 10^{-13}$ |
| 8 | $1.2 \times 10^{-9}$ | $1.9 \times 10^{-13}$ |
| 16 | $2.9 \times 10^{-11}$ | $1.9 \times 10^{-13}$ |
| 64 | $1.6 \times 10^{-12}$ | $9.1 \times 10^{-13}$ |

With the weights of $x^{-1/2}$, $u$ holds the factor $r / \sqrt{r + y}$, which is not smooth on the scale of the steps
where $r = -y$ is near.

**Ordered sites.** Sites within reach of each other are corrected in order: kernel points first, then data points, then
kinks, then grid ends and support boundaries. A later site holds the factors of the earlier ones in its $w$, and its
moments are what their corrections leave over, so the corrections of all sites add.

**Reach.** A site leaves the points beyond its reach in $u$ and takes the weights of the factors it holds. A pair of
complex points $\lambda$ steps from the axis changes the result by about $2 e^{-2\pi\lambda}$ in $u$, so on mapped
grids, where the pairs move with the output, a site leaves the pairs farther than $\ln(2/\varepsilon)/(2\pi)$ steps in
$u$, 5.5 at the default `eps`, and a range end holds more. A real point $\rho$ steps from a range end changes the result
in $u$ by at most $C_k (\rho - (k - 1)/2)^{-(k + 1)}$ of the sum of the magnitudes of the terms, the order of a regular
end, so a range end holds the points within 163 steps at the default order and `eps`, and within 55 at order 10.

## Computing the moments

The moments run in mpmath at 40 digits, the precision at which the rule gives the tables of openAbel to the bit up to
order 19, with more digits where sums over many steps cancel. The weights are rounded to double at the end. Five routes
compute $Z_m$.

**Closed forms.** The Hurwitz $\zeta$, $\zeta'$ and, for principal values, the digamma function give the moments of a
single factor with unbounded sides: the universal weights.

**Finite sums and integrals** over the nodes between a later site and the earlier sites, less the Beta integrals of the
factors.

**The large-$n$ series**, where every other point lies at least 30 steps away. For the Abel kernel, the Taylor series of
the factor that is smooth at $\xi = 0$, $(n + \xi)/\sqrt{\xi + 2n} = \sum_q c_q(n)\, \xi^q$, and the rule term by term
give

$$
Z_m(n) \sim \sum_{q = 0}^{\infty} c_q(n)\, \zeta\bigl(\tfrac12 - m - q\bigr) .
$$

The series is asymptotic. Cut at its smallest term, it misses by about $e^{-4\pi n} = e^{-2\pi d/h}$, with $d = 2y$ the
distance to the other point. The trapezoidal rule converges with the same factor for an integrand with a pole at the
distance $d$ from the real axis.

**The Euler-Maclaurin formula**, for unbounded sides with complex points: a direct sum up to a few steps past the
points, and the Euler-Maclaurin series of the Taylor expansion of $w$ beyond.

**The Abel-Plana formula**, for each unbounded side where $w$ is analytic for $\operatorname{Re} \xi \ge a$:

$$
Z_m = \tfrac12 F(a) - 2 \int_0^{\infty} \frac{\operatorname{Im} F(a + \mathrm{i} t)}{e^{2\pi t} - 1}\, \mathrm{d}t - \int_0^a F(\xi)\, \mathrm{d}\xi, \qquad F(\xi) = w(\xi)\, \xi^m .
$$

It needs $w$ only on $[0, a]$ and on the line $\operatorname{Re} \xi = a$, so it computes the moments of any analytic
$w$, merging points included, with no series to derive. The integral over $[0, a]$ holds the singular point at
$\xi = 0$, which a substitution such as $\xi = s^2$ makes smooth. At 40 digits it agrees with the large-$n$ series to
$10^{-39}$ up to $n = 128$, and it takes about 0.1 s per moment.

The moments depend only on the local problem in steps. So the package ships the moments of the built-in kernels on their
natural grids, and keeps the others in [the cache](backends-and-accuracy.md#the-cache).

## Grids

A grid has the nodes $r_j = \varphi(t_j)$ with uniform $t_j$, and the plan integrates in $t$:

$$
g(y) = \int K\bigl(y, \varphi(t)\bigr)\, f\bigl(\varphi(t)\bigr)\, \varphi'(t)\, \mathrm{d}t .
$$

**The type of a point survives the map.** A factor $\lvert r - \rho \rvert^{\alpha}$ with $\rho = \varphi(\sigma)$
becomes

$$
\lvert \varphi(t) - \varphi(\sigma) \rvert^{\alpha} = \lvert t - \sigma \rvert^{\alpha} \left\lvert \frac{\varphi(t) - \varphi(\sigma)}{t - \sigma} \right\rvert^{\alpha} .
$$

The second factor is smooth and goes into $u$ with $\varphi'$, so the weights above apply in $t$. A log factor
$\log \lvert r - \rho \rvert$ becomes $\log \lvert t - \sigma \rvert$ plus the log of the same smooth ratio.

**The location of a point does not.** Take the Abel kernel with $y = \varphi(s)$. The point $r = y$ stays at $t = s$,
but the point $r = -y$ moves with the map:

| grid | map | $r = -y$ lies at | weights |
|---|---|---|---|
| Uniform | $r = t$ | $t = -s$, $2n$ steps away | tables in $n$ |
| Sinh | $r = r_0 \sinh t$ | $t = -s$ | the same tables in $n$, with smooth factors in $u$ |
| Log | $r = r_0 e^t$ | $t = s + \mathrm{i}\pi$, $\pi/h$ steps off the axis | universal weights at every $y$ |
| Atomic | $r = r_0 (e^t - 1)$ | $t = \ln(1 - y/r_0)$: between nodes for $y < r_0$, off the axis for $y > r_0$ | per output for $y < r_0$, universal for $y > r_0$ |

On a Sinh grid $\sinh^2 t - \sinh^2 s = \sinh(t - s) \sinh(t + s)$, so with $t = h (n + \xi)$ and $s = h n$ the kernel
is $w_n(\xi)$ times a smooth factor:

$$
\frac{r}{\sqrt{r^2 - y^2}} = \frac{n + \xi}{\sqrt{\xi (\xi + 2n)}} \cdot \frac{\operatorname{sinhc}(t)}{\sqrt{\operatorname{sinhc}(h \xi)\, \operatorname{sinhc}\bigl(h (\xi + 2n)\bigr)}}, \qquad \operatorname{sinhc}(x) = \frac{\sinh x}{x} .
$$

On a Log grid the kernel is $(1 - e^{-2\tau})^{-1/2}$ with $\tau = t - s$, a function of $t - s$ alone. A real point
that a map sends off the axis stays in $u$: since $\varphi(\bar\tau) = \varphi(\tau)$, its factor has its exponent at
$\tau$ and at $\bar\tau$.

**Toeplitz forms.** Where $K\bigl(\varphi(s), \varphi(t)\bigr)\, \varphi'(t)$ is a function of $t - s$ times factors of
each output and each node, the matrix of $T$ is Toeplitz. That holds for difference kernels, functions of $y - r$, on
Uniform grids, and for homogeneous kernels of degree $q$, with $K(c y, c r) = c^q K(y, r)$, on Log grids, with the
factor $y^{q + 1}$ of each output. The FMM then shares its operators between boxes, and the FFT applies.

## The fast multipole method

$T$ is a dense matrix of $n^2$ entries. The FMM builds a binary tree of boxes in $t$, with the depth
$\lfloor \log_2 (n/p) \rfloor$. For a pair of boxes far enough apart, it interpolates the kernel in both variables on
$p$ Chebyshev nodes per box, after Fong and Darve (2009) and Tausch (2012), so that the block of the pair becomes a
product of rank $p$. The other pairs split down to the leaves and are summed directly. The order is
$p = \max(4, \lfloor 1 - 0.55 \ln(2\varepsilon) \rfloor)$, 19 at the default `eps`.

- **Exponential shift.** The FMM interpolates $\tilde K(s, t)\, e^{\lambda (t - s)}$, with one rate $\lambda$ per side,
  fitted to the samples of the kernel at plan time, and moves the factor $e^{-\lambda (t - s)}$ into the expansions. So
  kernels that decay or grow exponentially keep their accuracy relative to each output far out.
- **Far pairs.** A pair is far only where no declared point of the kernel, real or complex, comes near the source box,
  and where the shifted kernel at the $p \times p$ nodes is resolved relative to each target: its last two Chebyshev
  coefficients in each variable lie below the floor times its smallest row. The floor is the largest of $\varepsilon$,
  four times the unit roundoff and the rounding noise of the samples.
- **Shared operators.** On a Toeplitz form one operator serves every far pair of a level with the same offset and rate.
  Other kernels store an operator per pair.
- **Underflow.** A pair whose terms all lie below the smallest normal float drops out, which adds at most that float
  times $\sum_j \lvert f_j \rvert$ to an output.

## Singular data and results

A form writes a function as

$$
f(r) = S(r) \Big[ f_0(r) + \sum_e R_e(r)\, f_e(r) \Big],
$$

with declared factors $S$ and $R_e$ and smooth $f_0$ and $f_e$ ([forms and chains](forms-and-chains.md)).

- A factor $S$ of the data is one more declared factor in every term. It needs no new kind of weights, only new sites
  where its points meet the points of the kernel and the grid ends. A data point is a later site than the kernel points,
  so its moments hold their factors after their corrections, and where it lies on one of them the two are one site.
- A factor $R$ of the result makes the plan return $g/R$, so the coefficient of each term gains $1/R(y)$. At an output
  where $R$ is zero or infinite, the row is the limit of the local problem as the output approaches the point: a limit
  row.
- The extra families $R_e$ are corrected on the samples themselves.

**Extra families on samples.** Let the integrand near an end at $x = 0$ be $\Phi(x) = \sum_c x^{\gamma_c} u_c(x)$, known
only as samples $\Phi_j$, with $\gamma_0 = 0$ for the smooth part. The correction $h \sum_{j \in S} e_j \Phi_j$ corrects
every family at the same time if

$$
\sum_{j \in S} e_j\, (j + \theta)^{\gamma_c + m} = -\zeta(-\gamma_c - m, a), \qquad m < k - \gamma_c ,
$$

for every $c$, which corrects each family to the order $k + 1$ of the smooth part. Logs follow from the derivative in
$\gamma$, and near the points of the kernel the right side becomes $-Z^{(c)}_m$, the moments of $w$ times the factor of
the family. Families with $\gamma_c \ge k$ need no correction. The system has more conditions than the $k$ of the smooth
part, so it takes wider stencils and the weights of minimum norm, solved at 80 digits from moments of 40. The weights
grow, up to $4 \times 10^4$ at order 10, where those of smooth data are 7, and the error stays near the rounding: at
order 10 on 160 nodes, with noise of $10^{-16}$ on the samples, it is $1.0 \times 10^{-14}$ for the family $x^{1/2}$ and
$1.7 \times 10^{-15}$ for $x^2 \log x$.

**Meeting points.** Near a value $y_*$ where declared points meet as $y$ varies,

$$
g(y) = g_0(y) + \lvert y - y_* \rvert^{\gamma} \bigl( \log \lvert y - y_* \rvert \bigr)^{p} g_1(y), \qquad \gamma = 1 + \sum_i \alpha_i ,
$$

with the sum over the exponents of the factors that meet. A complex point counts $\alpha/2$, and for the samples $g/R$
the order of $1/R$ at $y_*$ adds to $\gamma$. A log appears where $\gamma + m$ equals a power in the series of $g_0$.
The rule gives the lowest exponent that can occur and a superset of the terms, and cancellations can remove some, as the
zeros of the Beta function below show:

| transform | data | result near the point |
|---|---|---|
| Abel, `abel()` | $e^{-r}$ | $2 y K_1(y) = 2 + y^2 \log(y/2) + O(y^2)$ |
| Abel | $r^{\beta + m}$ | $B\bigl(-\tfrac{\beta + 1 + m}{2}, \tfrac12\bigr)\, y^{\beta + 1 + m}$ plus the regular series; poles give logs, and the term is zero where $\beta + m$ is an even integer $\ge 0$ |
| openAbel's mode $-2$ | $h = r^m$ | $H = B\bigl(\tfrac{2 - m}{2}, \tfrac12\bigr)\, y^m$: $y^m \log y$ for even $m \ge 2$, zero for odd $m \ge 3$ |
| Abel | $1/(r^2 + c^2)$ | $\pi/\sqrt{y^2 + c^2} = \pi \lvert y - \mathrm{i} c \rvert^{-1}$ on real $y$, the family `power(-1, at=1j * c)` |
| Hilbert | a jump at $a$ | $\log \lvert y - a \rvert$ |

**Why a result is not split.** The split $g = g_0 + \lvert y - y_* \rvert^{\gamma} g_1$ is fixed only asymptotically at
$y_*$: the Taylor coefficients of $g_1$ are defined there, and $g_1$ away from $y_*$ is not. A local polynomial for
$g_1$ from $k$ nodes, extended over $L$ nodes, multiplies the rounding errors by about $(2L)^k$. So a plan returns the
samples of $g$, or of $g/R$, and passes the families on as declarations, and the next plan corrects them on the samples.

## The stored tables

The tests compute the stored tables of openAbel 0.7.0 and the 2020 openConv for the orders 1 to 19 again from the system
above, at 40 digits:

| table | $\alpha$ | $\theta$ | stencil | largest difference |
|---|---|---|---|---|
| openConv `coeffs_smooth_XX` | $0$ | $0$ | $S_+$, stored mirrored | $2 \times 10^{-17}$, absolute |
| openAbel `coeffs_inv_sqrt_sing_XX` | $-\tfrac12$ | $0$ | $S_-$, the mirror image of $S_+$ | $0$ |
| openAbel `coeffs_inv_sqrt_diff_sq*_sing_large_XX`, row 0 | $-\tfrac12$ | $0$ | $S_+$ | $0$ |

The tables of openAbel near $y = 0$ are the weights of $Z_m(n)$: for the kernel $r/\sqrt{r^2 - y^2}$ the rule gives
every row of `coeffs_inv_sqrt_diff_sq_lin_sing_small_XX`, from $n = 0$ to 128, to the bit. The 2020 openConv tables
store $c_j = d_{-j} - \tfrac12 \delta_{j0}$: the term $-\tfrac12 \delta_{j0}$ removes the end weight that the
trapezoidal rule carries, and the mirror image fits their use at the right end. So the large-$y$ weights of openAbel and
the smooth corrections of the 2020 openConv are one Vandermonde system with a zeta right side, for two values of
$\alpha$.

## References

- I. Navot, *An extension of the Euler-Maclaurin summation formula to functions with a branch singularity*, J. Math. and
  Phys. 40 (1961) 271-276. [doi:10.1002/sapm1961401271](https://onlinelibrary.wiley.com/doi/abs/10.1002/sapm1961401271).
  The expansion of the first section.
- S. Kapur, V. Rokhlin, *High-order corrected trapezoidal quadrature rules for singular functions*, SIAM J. Numer. Anal.
  34 (1997) 1331-1356. [doi:10.1137/S0036142995287847](https://dx.doi.org/10.1137/S0036142995287847). Weight tables for
  $\lvert x \rvert^{\lambda}$ and $\log \lvert x \rvert$.
- B. Wu, P.-G. Martinsson, *Zeta correction: a new approach to constructing corrected trapezoidal quadrature rules for
  singular integral operators*, Adv. Comput. Math. (2021).
  [doi:10.1007/s10444-021-09872-9](https://doi.org/10.1007/s10444-021-09872-9).
- B. Wu, *An extension of the Euler-Maclaurin summation formula to nearly singular functions*,
  [arXiv:2409.19192](https://arxiv.org/abs/2409.19192). Nearly singular factors kept exact, as $w_n$ is here, for poles
  near an interior point.
- W. Fong, E. Darve, *The black-box fast multipole method*, J. Comput. Phys. 228 (2009) 8712-8725. Chebyshev
  interpolation for any smooth kernel.
- J. Tausch, *Fast Nyström methods for parabolic boundary integral equations*, in: Fast Boundary Element Methods in
  Engineering and Industrial Applications, Lecture Notes in Applied and Computational Mechanics 63, Springer (2012)
  185-219. [doi:10.1007/978-3-642-25670-7_6](https://doi.org/10.1007/978-3-642-25670-7_6). The Chebyshev interpolation
  FMM that openAbel and the 2020 openConv adapted.
````

- [ ] **Step 6: Add the pages to the navigation and the check of anchors, and the docs test to the spec**

In `mkdocs.yml`, replace:
```
    omitted_files: warn
```
with:
```
    omitted_files: warn
  links:
    anchors: warn
```

In `mkdocs.yml`, replace:
```
  - Home: index.md
```
with:
```
  - Home: index.md
  - Getting started: getting-started.md
  - Guide:
      - The kernel catalogue: kernels.md
      - Grids: grids.md
      - Declaring kernels: declaring-kernels.md
      - Forms and chains: forms-and-chains.md
      - Backends and accuracy: backends-and-accuracy.md
      - The math: math.md
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Examples.** The default run executes every example with the Agg backend, and checks that it saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that a kernel example transforms the kernel it is named after, that every built-in has its example, and that the docs page of each embeds it. For chain example 1 they check criterion 6 (M5e): with exact data for each plan the chain stays within the largest of their errors, and on a Uniform grid from 0 to 16 with steps of $1/32$ the median order that `estimate_error` shows for plan 3 lies between 6 and 8 with both families declared, and between 1 and 3.5 without the family of the kernel or of the data. The wheel tests run without matplotlib and skip them, and an example that checks against openAbel skips where openAbel is missing, as the cross-check does (M5a). The source distribution carries the examples and their pages, so that its tests run them where matplotlib is installed.

**CI.** As in openAbel:
```
with:
```
**Examples.** The default run executes every example with the Agg backend, and checks that it saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that a kernel example transforms the kernel it is named after, that every built-in has its example, and that the docs page of each embeds it. For chain example 1 they check criterion 6 (M5e): with exact data for each plan the chain stays within the largest of their errors, and on a Uniform grid from 0 to 16 with steps of $1/32$ the median order that `estimate_error` shows for plan 3 lies between 6 and 8 with both families declared, and between 1 and 3.5 without the family of the kernel or of the data. The wheel tests run without matplotlib and skip them, and an example that checks against openAbel skips where openAbel is missing, as the cross-check does (M5a). The source distribution carries the examples and their pages, so that its tests run them where matplotlib is installed.

**Docs pages.** The default run executes the code blocks of the README and of each page of the docs in order, as one script, with a `UserWarning` as an error, and checks that it prints the errors that the page quotes. The pages on forms and chains and on backends and accuracy compute moments that the package does not ship, for about 40 and 30 s with an empty cache (M6c).

**CI.** As in openAbel:
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
`mkdocs.yml` excludes `superpowers/` with `exclude_docs`.
```
with:
```
`mkdocs.yml` excludes `superpowers/` with `exclude_docs`, and the strict build fails on a link to a missing heading too (M6c).
```

- [ ] **Step 7: Run the test of the pages**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --durations=3 tests/test_package.py`
Expected: the three slowest cases,
```
38.39s call     tests/test_package.py::test_page_code_runs_and_prints_its_results[forms-and-chains]
31.15s call     tests/test_package.py::test_page_code_runs_and_prints_its_results[backends-and-accuracy]
3.16s call     tests/test_package.py::test_page_code_runs_and_prints_its_results[declaring-kernels]
```
then `8 passed in 73.32s (0:01:13)`.

- [ ] **Step 8: Build the docs**

Run:
```bash
site=$(mktemp -d)
uv run mkdocs build --strict --site-dir "$site"
rm -rf "$site"
```
Expected: the notice of the Material for MkDocs team on MkDocs 2.0, then `INFO    -  Documentation built in 0.59 seconds`; no line starts with `WARNING`, which `--strict` turns into an error.

- [ ] **Step 9: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add docs/backends-and-accuracy.md docs/declaring-kernels.md docs/forms-and-chains.md docs/getting-started.md docs/grids.md docs/kernels.md docs/math.md docs/superpowers/specs/2026-09-28-openconv-core-design.md mkdocs.yml tests/test_package.py
git commit -q -m "docs: the guide pages, from getting started to the math, and a test that runs their code"
git log --oneline -1
git status --short
```
Expected: `129 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `docs: the guide pages, from getting started to the math, and a test that runs their code`; `git status --short` prints nothing.

- [ ] **Step 10: Break a link to a heading, to see the strict build catch it**

In `docs/kernels.md`, replace:
```
Data that is even or odd about $r = 0$ ([grids](grids.md#data-that-is-even-or-odd)) adds grids for kernels 5 and 10, and
```
with:
```
Data that is even or odd about $r = 0$ ([grids](grids.md#data-that-is-even)) adds grids for kernels 5 and 10, and
```

Run:
```bash
git diff --stat
site=$(mktemp -d)
uv run mkdocs build --strict --site-dir "$site" 2>&1 | grep -E "^WARNING|^Aborted"
rm -rf "$site"
git restore docs/kernels.md
git status --short
```
Expected: `docs/kernels.md | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then
```
WARNING -  Doc file 'kernels.md' contains a link 'grids.md#data-that-is-even', but the doc 'grids.md' does not contain an anchor '#data-that-is-even'.
Aborted with 1 warnings in strict mode!
```
After the restore, `git status --short` prints nothing.

- [ ] **Step 11: Rename `Conv.summary`, to see the test catch the page that calls it**

In `src/openconv/plan.py`, replace:
```python
    def summary(self) -> str:
```
with:
```python
    def report(self) -> str:
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_package.py 2>&1 | grep -E "^FAILED|passed|failed"
git restore src/openconv/plan.py
git status --short
```
Expected: `src/openconv/plan.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then
```
FAILED tests/test_package.py::test_page_code_runs_and_prints_its_results[getting-started]
1 failed, 7 passed in 72.73s (0:01:12)
```
Getting started is the only page whose code calls `conv.summary()`: with the method renamed, its block raises `AttributeError`, so its case fails, and the other seven tests pass. After the restore, `git status --short` prints nothing.

---

### Task 3: One pure Python wheel and the sdist

**Files:**
- Modify: `pyproject.toml` (the build requirements, the classifiers, the keywords, the group `dev` and the package data; the tables of cibuildwheel go)
- Delete: `setup.py`
- Create: `src/openconv/py.typed` (empty)
- Modify: `uv.lock` (by `uv lock`)
- Modify: `MANIFEST.in`
- Modify: `.gitignore`
- Modify: `.github/workflows/publish.yml` (one build job)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 14 and 16)

**Interfaces:**
- Consumes, from Task 2: `tests/test_package.py` with the test of the pages, which reads the README and the pages from the checkout. From M1 to M6b: `tests/weights/test_shipped.py`, whose default tests load the shipped moments `src/openconv/weights/shipped.npz` through the package; `tests/test_data.py` and `tests/weights/test_stored_tables.py`, which read the tables in `tests/data/`.
- Produces: a `pyproject.toml` from which `uv build` makes `openconv-0.1.0.dev0-py3-none-any.whl` and `openconv-0.1.0.dev0.tar.gz`; `src/openconv/py.typed`; the publish workflow with the jobs `test`, `build` and `publish`, which Task 4's changelog describes.

**Decisions.**
- One pure wheel (Spec changes for review, item 1). The `setup.py` of M1 cythonizes every `.pyx` under `src/openconv`, and v1 has none, so the wheel of Step 1 is `py3-none-any` already, with 34 files; but each build installs Cython and SciPy, and the publish workflow builds the wheels with cibuildwheel 4.3.0, which stops on a pure wheel (`NonPlatformWheelError`), so it cannot build the release. The build requires setuptools >= 77 alone, the first version that reads the license as an expression, and `setup.py` goes.
- The group `dev` drops cython and setuptools, since uv builds the project in an isolated environment from `build-system.requires`; `uv lock` removes both and nothing else.
- Type hints (scope growth). The package is typed and ty checks it in CI, so the wheel carries an empty `py.typed` and the classifier "Typing :: Typed"; a type checker of a user then reads the hints of the package.
- The sdist. `MANIFEST.in` takes the license, the README, the tests with their tables, the examples and every page in Markdown, and prunes `docs/superpowers`. The plots stay out, 1.8 MB, which the examples make again. `uv build` builds the wheel from the sdist, so the wheel also shows that the sdist holds the package.
- The publish workflow. One job `build` runs `uv build`, the tests of the package and of the shipped moments on the wheel installed alone, and the tests that read the tables from the unpacked sdist, on the wheel; then it uploads `dist/`, and `publish` takes it. The job `test` keeps its run of the slow test that computes the shipped moments afresh.
- The classifiers: "Development Status :: 3 - Alpha" for the first release with the whole API of v1, without "Programming Language :: Cython". The keywords drop "cython" and take "abel transform", "fractional integrals", "hilbert transform" and "numerical integration". In `.gitignore` the block of Cython products becomes "Build products", `build/` and `dist/`.
- The PyPI name. A GET of `https://pypi.org/pypi/openconv/json` returned 404 on 2026-10-20, and so did `openConv` and `open-conv`; Section 16 records it, and the author checks it again at release.
- No test of its own: the configuration has no code path to pin. Steps 4 to 6 build and check the wheel and the sdist as the publish workflow does, and Step 9 drops the tables from the sdist to see the check of Step 6 catch it. Each build removes `src/openconv.egg-info` first: setuptools adds the file list of an earlier build, `SOURCES.txt` there, to the next sdist, so a file that `MANIFEST.in` no longer names stays in it, and the fresh checkout of the publish workflow has no such list.

- [ ] **Step 1: Build the wheel and the sdist as they are**

Run:
```bash
rm -rf dist src/openconv.egg-info
uv build -q 2>&1 | tail -1
ls dist
unzip -l dist/*.whl | tail -1
unzip -l dist/*.whl | grep -c "py.typed"
rm -rf dist
```
Expected: `openconv-0.1.0.dev0-py3-none-any.whl` and `openconv-0.1.0.dev0.tar.gz`; then `957831                     34 files`, and `0`: the wheel is pure Python already, without `py.typed`.

- [ ] **Step 2: Write the build, the sdist and the workflow**

In `pyproject.toml`, replace:
```
requires = ["cython>=3.1", "scipy>=1.13", "setuptools>=77"]
```
with:
```
requires = ["setuptools>=77"]
```

In `pyproject.toml`, replace:
```
  "Development Status :: 2 - Pre-Alpha",
  "Intended Audience :: Science/Research",
  "Operating System :: MacOS",
  "Operating System :: POSIX :: Linux",
  "Programming Language :: Cython",
```
with:
```
  "Development Status :: 3 - Alpha",
  "Intended Audience :: Science/Research",
  "Operating System :: MacOS",
  "Operating System :: POSIX :: Linux",
```

In `pyproject.toml`, replace:
```
  "Topic :: Scientific/Engineering :: Physics",
```
with:
```
  "Topic :: Scientific/Engineering :: Physics",
  "Typing :: Typed",
```

In `pyproject.toml`, replace:
```
  "convolution",
  "cython",
  "end corrections",
  "fast multipole method",
  "integral transforms",
```
with:
```
  "abel transform",
  "convolution",
  "end corrections",
  "fast multipole method",
  "fractional integrals",
  "hilbert transform",
  "integral transforms",
  "numerical integration",
```

In `pyproject.toml`, replace:
```
dev = [
  "cython==3.3.0",
  "pre-commit==4.6.2",
  "pytest==9.1.1",
  "ruff==0.16.10",
  "setuptools==84.0.0",
  "ty==0.0.85",
]
```
with:
```
dev = ["pre-commit==4.6.2", "pytest==9.1.1", "ruff==0.16.10", "ty==0.0.85"]
```

In `pyproject.toml`, replace:
```
"openconv" = ["*.pxd"]
"openconv.weights" = ["*.npz"]

[tool.setuptools.exclude-package-data]
"*" = ["*.c", "*.html"]

[tool.cibuildwheel]
build = ["cp314-*"]
build-frontend = "build[uv]"
build-verbosity = 1
test-command = "python -m pytest {project}/tests"
test-requires = ["pytest"]

[tool.cibuildwheel.linux]
archs = ["x86_64"]

[tool.cibuildwheel.macos]
archs = ["arm64"]
```
with:
```
"openconv" = ["py.typed"]
"openconv.weights" = ["*.npz"]
```

In `MANIFEST.in`, replace:
```
recursive-include src/openconv *.pyx *.pxd *.npy *.npz
recursive-include tests *.py *.npy *.md
recursive-include examples *.py
recursive-include docs/examples *.md
global-exclude *.c
```
with:
```
recursive-include src/openconv *.npz py.typed
recursive-include tests *.py *.npy *.md
recursive-include examples *.py
recursive-include docs *.md
prune docs/superpowers
```

In `.gitignore`, replace:
```
# Cython build products (the .pyx/.pxd sources are what is tracked)
src/**/*.c
src/**/*.so
src/**/*.html
build/
dist/
wheelhouse/
```
with:
```
# Build products
build/
dist/
```

In `.github/workflows/publish.yml`, replace:
```
      # The moments of the archive, computed afresh before the wheels ship it.
      - run: uv run pytest -m slow tests/weights/test_shipped.py

  build_wheels:
    name: Wheels on ${{ matrix.os }}
    needs: test
    runs-on: ${{ matrix.os }}
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest, macos-latest]
```
with:
```
      # The moments of the archive, computed afresh before the wheel ships it.
      - run: uv run pytest -m slow tests/weights/test_shipped.py

  build:
    needs: test
    runs-on: ubuntu-latest
    env:
      UV_PYTHON: "3.14"
```

In `.github/workflows/publish.yml`, replace:
```
      - uses: pypa/cibuildwheel@v4.3.0
      - uses: actions/upload-artifact@v7
        with:
          name: wheels-${{ matrix.os }}
          path: ./wheelhouse/*.whl

  build_sdist:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          ref: ${{ github.event.inputs.version && format('v{0}', github.event.inputs.version) || github.ref }}
      - uses: astral-sh/setup-uv@v10.2.0
      - run: uv build --sdist
      - uses: actions/upload-artifact@v7
        with:
          name: sdist
          path: ./dist/*.tar.gz

  publish:
    needs: [build_wheels, build_sdist]
```
with:
```
      - run: uv python install 3.14
      # One pure Python wheel for every platform, and the sdist.
      - run: uv build
      # The tests of the package and of its shipped moments, on the wheel installed alone, without src/.
      - run: >-
          uv run --isolated --no-project --with dist/*.whl --with pytest==9.1.1
          python -m pytest tests/test_package.py tests/weights/test_shipped.py
      # The tests that read the tables in tests/data, run from the unpacked sdist on the wheel.
      - run: mkdir sdist && tar -xzf dist/*.tar.gz -C sdist --strip-components=1
      - working-directory: sdist
        run: >-
          uv run --isolated --no-project --with ../dist/*.whl --with pytest==9.1.1
          python -m pytest tests/test_data.py tests/weights/test_stored_tables.py
      - uses: actions/upload-artifact@v7
        with:
          name: dist
          path: ./dist/*

  publish:
    needs: build
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Examples.** The default run executes every example with the Agg backend, and checks that it saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that a kernel example transforms the kernel it is named after, that every built-in has its example, and that the docs page of each embeds it. For chain example 1 they check criterion 6 (M5e): with exact data for each plan the chain stays within the largest of their errors, and on a Uniform grid from 0 to 16 with steps of $1/32$ the median order that `estimate_error` shows for plan 3 lies between 6 and 8 with both families declared, and between 1 and 3.5 without the family of the kernel or of the data. The wheel tests run without matplotlib and skip them, and an example that checks against openAbel skips where openAbel is missing, as the cross-check does (M5a). The source distribution carries the examples and their pages, so that its tests run them where matplotlib is installed.
```
with:
```
**Examples.** The default run executes every example with the Agg backend, and checks that it saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that a kernel example transforms the kernel it is named after, that every built-in has its example, and that the docs page of each embeds it. For chain example 1 they check criterion 6 (M5e): with exact data for each plan the chain stays within the largest of their errors, and on a Uniform grid from 0 to 16 with steps of $1/32$ the median order that `estimate_error` shows for plan 3 lies between 6 and 8 with both families declared, and between 1 and 3.5 without the family of the kernel or of the data. The tests skip the examples where matplotlib is missing, and an example that checks against openAbel skips where openAbel is missing, as the cross-check does (M5a). The source distribution carries the tests, the examples and the docs pages, so that its tests run them where matplotlib is installed (M6d).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- in the publish workflow, the shipped moments computed afresh before the wheels are built.
```
with:
```
- in the publish workflow, the shipped moments computed afresh before the wheel is built, the tests of the package and of the shipped moments on the wheel installed alone, and the tests that read the tables in `tests/data`, run from the unpacked sdist on the wheel (M6d).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**Package.** It is `openconv` in `src/`, imported as `import openconv as oc`. The PyPI name is checked at release. The license stays GPL version 3, declared as `GPL-3.0-or-later` as in openAbel 0.7.0.
```
with:
```
**Package.** It is `openconv` in `src/`, imported as `import openconv as oc`. The PyPI name `openconv` is free: a GET of `https://pypi.org/pypi/openconv/json` returned 404 on 2026-10-20 (M6d), and the author checks it again at release. The license stays GPL version 3, declared as `GPL-3.0-or-later` as in openAbel 0.7.0.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- build: setuptools ($\ge 77$) and Cython ($\ge 3.1$), for modules that a benchmark moves to Cython (Section 5.2). v1 has none so far, so M6 settles the build requirements and whether the wheels need cibuildwheel;
- dependency groups, as in openAbel:
  - `dev`: cython, pre-commit, pytest, ruff, setuptools, ty;
```
with:
```
- build: setuptools ($\ge 77$), the first version that reads the license as an expression. v1 has no compiled modules, so it ships one pure Python wheel, `py3-none-any`, for every platform, built by `uv build` without cibuildwheel, which stops on a pure wheel (M6d). A module that a benchmark moves to Cython (Section 5.2) brings back Cython ($\ge 3.1$), a `setup.py` and cibuildwheel;
- dependency groups, as in openAbel:
  - `dev`: pre-commit, pytest, ruff, ty;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- a `setup.py` that cythonizes every `.pyx`;
- `pyproject.toml` for uv;
- the workflows `ci`, `docs`, `publish` (cibuildwheel), `tag` and `dependabot-automerge`, plus the manual slow workflow.
```
with:
```
- `pyproject.toml` for uv, without a `setup.py`, since v1 compiles nothing (M6d);
- the workflows `ci`, `docs`, `publish` (one pure wheel and the sdist, M6d), `tag` and `dependabot-automerge`, plus the manual slow workflow.
```

- [ ] **Step 3: Delete `setup.py`, mark the package typed, and lock**

Run:
```bash
git rm -q setup.py
touch src/openconv/py.typed
uv lock 2>&1
git status --short
```
Expected: `Resolved 56 packages in 318ms`, `Removed cython v3.3.0` and `Removed setuptools v84.0.0`; then `git status --short` lists `M .github/workflows/publish.yml`, `M .gitignore`, `M MANIFEST.in`, `M docs/superpowers/specs/2026-09-28-openconv-core-design.md`, `M pyproject.toml`, `D  setup.py` and `M uv.lock`, and `??` for `src/openconv/py.typed`.

- [ ] **Step 4: Build the wheel and the sdist, and look into them**

Run:
```bash
rm -rf dist src/openconv.egg-info
uv build -q 2>&1 | tail -1
ls dist
unzip -p dist/*.whl "*/WHEEL" | grep "^Tag"
unzip -l dist/*.whl | tail -1
unzip -l dist/*.whl | awk '/py.typed|shipped.npz/ {print $1, $4}'
tar -tzf dist/*.tar.gz | wc -l
tar -tzf dist/*.tar.gz | grep -cE "tests/data/.*[.]npy$"
tar -tzf dist/*.tar.gz | grep -cE "docs/superpowers|[.]png$|setup.py"
```
Expected: `openconv-0.1.0.dev0-py3-none-any.whl` and `openconv-0.1.0.dev0.tar.gz`; `Tag: py3-none-any`; `957952                     35 files`; the two lines
```
0 openconv/py.typed
549551 openconv/weights/shipped.npz
```
then `422` files in the sdist, of which `266` tables, and `0`: no design document, plot or `setup.py`. The last `grep -c` counts 0, so the command ends with exit status 1.

- [ ] **Step 5: Test the wheel installed alone, as the publish workflow does**

Run:
```bash
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run -q --isolated --no-project --with dist/*.whl --with pytest==9.1.1 python -c "import openconv; print(openconv.__file__)"
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run -q --isolated --no-project --with dist/*.whl --with pytest==9.1.1 python -m pytest -q tests/test_package.py tests/weights/test_shipped.py
```
Expected: a path in the cache of uv that ends in `site-packages/openconv/__init__.py`, not one in `src/`; then `23 passed, 1 deselected in 90.12s (0:01:30)`.

- [ ] **Step 6: Run the tests that read the tables from the unpacked sdist, against the wheel, as the publish workflow does**

Run:
```bash
wheel=$(realpath dist/*.whl)
sdist=$(mktemp -d)
tar -xzf dist/openconv-0.1.0.dev0.tar.gz -C "$sdist"
(cd "$sdist/openconv-0.1.0.dev0" && systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run -q --isolated --no-project --with "$wheel" --with pytest==9.1.1 python -m pytest -q tests/test_data.py tests/weights/test_stored_tables.py)
rm -rf "$sdist" dist
```
Expected: `303 passed, 8 deselected in 7.44s`.

- [ ] **Step 7: Sync the environment, and run the default suite**

Run: `uv sync 2>&1`
Expected: `Resolved 56 packages`, a rebuild of openconv, `Uninstalled 3 packages` and `Installed 1 package`, with the lines ` - cython==3.3.0`, ` ~ openconv==0.1.0.dev0 (from file:///home/ohaas/phd/openConv)` and ` - setuptools==84.0.0`: the environment drops Cython and setuptools.

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1716 passed, 379 deselected in 1660.70s (0:27:40)`, after about 28 minutes.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add .github/workflows/publish.yml .gitignore MANIFEST.in docs/superpowers/specs/2026-09-28-openconv-core-design.md pyproject.toml src/openconv/py.typed uv.lock
git commit -q -m "build: one pure Python wheel and the sdist, without Cython and cibuildwheel"
git log --oneline -1
git status --short
```
Expected: `128 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `build: one pure Python wheel and the sdist, without Cython and cibuildwheel`; `git status --short` prints nothing.

- [ ] **Step 9: Drop the tables from the sdist, to see the check of Step 6 catch it**

In `MANIFEST.in`, replace:
```
recursive-include tests *.py *.npy *.md
```
with:
```
recursive-include tests *.py *.md
```

Run:
```bash
git diff --stat
rm -rf dist src/openconv.egg-info
uv build -q 2>&1 | tail -1
wheel=$(realpath dist/*.whl)
sdist=$(mktemp -d)
tar -xzf dist/openconv-0.1.0.dev0.tar.gz -C "$sdist"
(cd "$sdist/openconv-0.1.0.dev0" && systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run -q --isolated --no-project --with "$wheel" --with pytest==9.1.1 python -m pytest -q tests/test_data.py tests/weights/test_stored_tables.py 2>&1 | tail -1)
rm -rf "$sdist" dist
git restore MANIFEST.in
git status --short
```
Expected: `MANIFEST.in | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `303 failed, 8 deselected in 10.43s`. With `*.npy` gone from `MANIFEST.in`, the sdist carries no table, so each of the 303 tests raises `FileNotFoundError` on the table that it reads: the check of Step 6 fails, and in the publish workflow the job `build` stops there, before `publish`. After the restore, `git status --short` prints nothing.

---

### Task 4: The API reference, the changelog of 0.1.0 and the README

**Files:**
- Create: `docs/reference/api.md`
- Modify: `mkdocs.yml` (the API reference in the navigation)
- Modify: `docs/getting-started.md` (a link to the API reference)
- Modify: `docs/reference/changelog.md` (the entry of the unreleased version)
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 15)

**Interfaces:**
- Consumes, from Task 1: `oc.grids.__all__`, whose 11 names the API reference lists, and the signatures that `inspect.signature` evaluates. From Task 2: `test_page_code_runs_and_prints_its_results`, which finds the README and `docs/reference/api.md` by glob, since each holds a `python` block, so both join it here without a change of the test; the headings `#the-error-estimate` and `#sampled-kernels` of the guide pages, which the API reference links. From Task 3: the pure wheel with `py.typed`, the sdist and the publish workflow, which the changelog describes. From M1 to M6b: the public API, its limits (`MAX_ORDER` 19, `MAX_EPS` $10^{-2}$, `MAX_NODES` $10^{11}$, `MAX_LOGS` 10, `MAX_FAMILIES` 8, `MAX_PANELS` $10^6$, `MAX_CORMACK` and `MAX_MULTIPOLE` 1000) and its warnings.
- Produces: the page `docs/reference/api.md` under "Reference" in the navigation; the changelog entry of 0.1.0 under the one header `## 0.1.0.dev0 (unreleased)`, which the release commit of the author renames; the README, which is the home page of the site and the description on PyPI.

**Decisions.**
- The API reference, by hand (Spec changes for review, item 2). It lists the plan and its four methods, the declarations, the grids and the kernels with their parameters, types, defaults and errors, then the limits and the warnings. Its 12 code blocks run in order, as one script, from the imports to a `Sampled` kernel, and print the largest error estimate of a plan, so that the docs test of Task 2 runs them.
- The changelog. The entry under the one unreleased header says what 0.1.0 brings, in the sections Plans and backends, Kernels, Grids, Forms and chains, Examples and documentation, and Packaging and tooling. Two lines of M1 never shipped and are wrong now, "The public API is empty until milestone M2" and "`setup.py` compiles every `.pyx`", so a replace block rewrites them; no entry of a release is deleted or reordered, since none exists. The release commit, which renames the header and sets the version, is the author's.
- The README. It is the home page through `--8<-- "README.md"` in `docs/index.md` and the description on PyPI, so its links are absolute addresses of the site and of the repository, which the strict build does not check, and its formulas show as TeX on PyPI (Review Focus, item 5). It says what the package computes, lists what it covers, and gives a quick start: `pip install openconv`, which works from the release on, and the Abel transform of $e^{-r^2}$ against its closed form. Its code joins the docs test. It has no PyPI badge until the release.
- Step 8 replaces the line of the README that prints the error by one that only computes it, to see the docs test catch a page whose code no longer prints the results that its text quotes.

- [ ] **Step 1: Write the API reference and link it**

Create `docs/reference/api.md`:
````markdown
# API reference

The public API of openConv is the plan `oc.Conv`, the declarations `oc.Kernel`, `oc.Term`, `oc.power`, `oc.log` and
`oc.Form`, and the modules `oc.grids` and `oc.kernels`. Other modules are internal. The code blocks run in order, as one
script.

```python
import numpy as np

import openconv as oc

oc.__version__  # "0.1.0.dev0"
oc.__all__  # ["Conv", "Form", "Kernel", "Term", "grids", "kernels", "log", "power"]
```

## `openconv.Conv`

```python
grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)
conv = oc.Conv(
    oc.kernels.abel(),
    grid,
    order=6,
    output_shift=0.0,
    eps=10 * np.finfo(float).eps,
    parity=None,
    backend="auto",
    data=None,
    result=None,
)
```

The plan of one transform on one grid,

$$
g(y_i) = \int_a^b K(y_i, r)\, f(r)\, \mathrm{d}r,
$$

on the range $[a, b]$ of the grid. Making the plan computes the corrections and sets up the backend, and `execute` then
applies them to any number of data sets. The parameters after `grid` are keyword-only, and the call above passes their
defaults.

| Parameter | Type | Description |
|---|---|---|
| `kernel` | `Kernel` | A built-in from `oc.kernels`, a declaration with `oc.Kernel`, or a `Fitted` or `Sampled` kernel. |
| `grid` | `Grid` | The grid of the data, from `oc.grids`. |
| `order` | `int` | The order $k$ of the corrections, from 0 to 19, default 6. The grid needs $n \ge k + 2$ nodes. |
| `output_shift` | `float` | $\theta$, from 0 to below 1, default 0: the outputs lie $\theta$ steps past the nodes in $t$. |
| `eps` | `float` | The accuracy goal of each output, from the machine epsilon to $10^{-2}$, default ten times the machine epsilon. It sets the interpolation order of the FMM and how far the corrections at the grid ends look for points of the kernel. |
| `parity` | `str` or `None` | `"even"` or `"odd"` declares the data even or odd about $r = 0$, and the integral runs over both halves of the line. Default `None`. |
| `backend` | `str` | `"auto"`, the default, takes `"dense"` up to $n = 2000$ and `"fmm"` above. `"fft"` is a comparison only, for difference kernels on Uniform grids and homogeneous kernels on Log grids. It raises `ValueError` where the sums that it drops past the end of the grid exceed 10 times the largest output. |
| `data` | `Form` or `None` | The singular form $S$ of the data: `execute` then takes the samples of $f / S$. |
| `result` | `Form` or `None` | The form $R$ of the result: `execute` then returns the samples of $g / R$. |

The plan raises `TypeError` for a `kernel`, `grid`, `data` or `result` of the wrong type. It raises `ValueError` for a
parameter out of its range, for a grid with fewer than $k + 2$ nodes, and for declarations that cannot hold: a kernel
that is not finite at a node away from its declared points, points that meet at an output where the integral diverges,
or a result form that is zero at an output. The message names the output or the node, and the remedy where there is one,
such as `output_shift=0.5`. `NotImplementedError` marks the cases that the plan does not treat, such as log factors of a
result form at an output. [Grids](../grids.md), [backends and accuracy](../backends-and-accuracy.md) and [forms and
chains](../forms-and-chains.md) give the details.

| Attribute | Type | Description |
|---|---|---|
| `y` | `numpy.ndarray` | The $n$ outputs $y_i = \varphi(t_0 + (i + \theta) h)$. |
| `output_grid` | `Grid` | The grid of the outputs, `grid.shifted(output_shift)`, for the next plan of a chain. |

A plan holds no state that `execute` changes, so threads can share one plan, and `copy.deepcopy` copies it.

### `Conv.execute`

```python
f = np.exp(-(grid.r**2))
g = conv.execute(f)
```

Returns $g = T f + C f$ at the outputs `conv.y`, as a new array of the shape of `f`. `f` holds the samples at `grid.r`,
of shape `(n,)`, or `(n, m)` for $m$ data sets at once, real or complex. `execute` copies `f` and never changes it. With
a data form, `f` holds the samples of $f / S$, and with a result form, `g` holds the samples of $g / R$. Raises
`ValueError` for a wrong shape, for a sample that is not finite on a node where the plan reads the smooth part of an
extra family of the data form, and, with `backend="fft"`, for data whose sums past the end of the grid exceed 10 times
the largest output.

### `Conv.estimate_error`

```python
estimate = conv.estimate_error(f)
print(f"largest estimate {estimate.error.max():.1e}, median order {np.nanmedian(estimate.order):.1f}")
```

It prints a largest estimate of $1.4 \times 10^{-9}$ and the median order 6.8. `estimate_error` returns
`Estimate(y, error, order)`, a named tuple of three arrays at every fourth output: the outputs, the estimated error and
the observed order, which is NaN where the differences reach the rounding of the result. The plans on every second and
every fourth node are built at the first call and kept. Raises `ValueError` below $4k + 5$ nodes, and warns where
$n - 1$ is not divisible by 4. [The error estimate](../backends-and-accuracy.md#the-error-estimate) gives the formulas
and how far the estimate holds.

### `Conv.summary`

```python
print(conv.summary())
```

For the plan above it prints

```text
abel() on Log(r0=0.001, h=0.03125, n=289): order 6, output_shift 0, eps 2.22e-15, parity None, backend 'auto'
T: dense, a 289 x 289 matrix, 668 kB
C: 3,423 entries, 57.6 kB
sites by weight class (spec 9.3):
  universal                            413
  table in n                           163
  per site                               0
  per site, Euler-Maclaurin              0
  folded                                 0
  mixed                                  0
moments of 67 problems: 67 shipped, 0 cached, 0 computed
meeting points (spec 8), where the result can carry the terms |y - y*|^e:
  y* = 8.10308: kernel point y, grid end 8.10308, support r > y; e = 1/2, 3/2, 5/2, 7/2, 9/2, 11/2; warning: no family declared
plan time 0.411 s: sites 0.135 s, weights and C 0.235 s, T 0.0406 s
estimate_error: plans on every second and every fourth node, 254 kB
```

`summary()` returns a text report of the plan: the kernel, the grid and the options, the backend, the memory of $T$ and
$C$, the sites of the corrections and where their moments came from, the time of each part of the plan, the meeting
points of the result, and the plans of `estimate_error` with their memory where they exist.

## Declarations

### `openconv.Kernel`

```python
abel = oc.Kernel(
    oc.Term(2.0, oc.power(1, at=0), oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    value=None,
    support="r > y",
    difference=False,
    homogeneous=0,
)
```

$K(y, r)$ as a sum of terms. The declaration above is the built-in `abel()`, $2r / \sqrt{r^2 - y^2}$ on $r > y$. A
kernel holds no grid, planning never changes it, and `kernel(y, r)` returns its values. Kernels are real, and data can
be complex.

| Parameter | Type | Description |
|---|---|---|
| `*terms` | `Term` | The terms, at least one. The kernel is their sum. |
| `value` | callable or `None` | The whole kernel as a vectorized `value(y, r)`, for kernels whose terms add up to it only near their points. The trapezoidal sum then takes `value`, and so do the corrections at the sites that hold no point of the kernel. |
| `support` | `str` | `"all"`, the default, `"r > y"` or `"r < y"`: the kernel is zero outside it. |
| `difference` | `bool` | `True` declares $K(y, r) = \kappa(y - r)$. |
| `homogeneous` | `float` or `None` | $q$ declares $K(\lambda y, \lambda r) = \lambda^q K(y, r)$ for $\lambda > 0$. |

The plan checks `difference` and `homogeneous` on sample points and raises where they do not hold. [Declaring
kernels](../declaring-kernels.md) gives the rules that keep a declaration complete.

### `openconv.Term`

```python
term = oc.Term(lambda y, r: np.exp(-((y - r) ** 2)), oc.log(at=lambda y: y), support=None)
```

| Parameter | Type | Description |
|---|---|---|
| `coefficient` | number or callable | A real number, or a vectorized `c(y, r)` that is smooth over the stencils of the sites where the term is corrected. |
| `*factors` | `Power` | The power and log factors of the term. |
| `support` | `str` or `None` | Overrides the support of the kernel for this term. |

### `openconv.power` and `openconv.log`

```python
factor = oc.power(-0.5, at=lambda y: y, odd=False, logs=0)
logarithm = oc.log(at=lambda y: y)
```

`power(alpha, at, *, odd=False, logs=0)` returns the factor $\lvert r - \sigma \rvert^\alpha$, and `log(at)` returns
$\log \lvert r - \sigma \rvert$, which is `power(0, at, logs=1)`. Both return an `oc.kernels.Power`, a frozen dataclass
with the fields `alpha`, `at`, `odd` and `logs`.

| Parameter | Type | Description |
|---|---|---|
| `alpha` | `float` | The exponent. |
| `at` | number or callable | The point $\sigma$: a real or complex number, or a vectorized callable of $y$ such as `lambda y: y`. A complex point stands for itself and its conjugate, the pair of points of a real kernel. |
| `odd` | `bool` | Multiplies the factor by $\operatorname{sign}(r - \sigma)$. It needs a real point. |
| `logs` | `int` | Multiplies the factor by $\log^p \lvert r - \sigma \rvert$ with $p$ = `logs`, from 0 to 10. |

Both raise `TypeError` for a point that is neither a number nor a callable, and `ValueError` for an exponent or a point
that is not finite.

### `openconv.Form`

```python
form = oc.Form(oc.power(0.5, at=0), extra=[oc.power(1.5, at=0)])
```

A function $S(r)$ or $R(y)$ as a product of factors, and the extra families $R_e$ that the function still carries:

$$
f(r) = S(r) \Big[ f_0(r) + \sum_e R_e(r)\, f_e(r) \Big].
$$

| Parameter | Type | Description |
|---|---|---|
| `*factors` | `Power` | The factors of $S$ or $R$, at constant real or complex points. |
| `extra` | iterable of `Power` | The extra families, each a single factor, up to 8. |

`Conv` takes a form as `data` or `result`, and `Sampled` takes one as `form`. A form holds no grid. [Forms and
chains](../forms-and-chains.md) gives the rules.

## `openconv.grids`

```python
uniform = oc.grids.Uniform(h=0.01, n=1000, start=0.0)
log_grid = oc.grids.Log(r0=1e-6, h=0.02, n=1500)
sinh = oc.grids.Sinh(r0=0.01, h=0.02, n=800, t0=0.0)
atomic = oc.grids.Atomic(r0=0.01, h=0.02, n=800, t0=0.0)
mapped = oc.grids.Mapped(np.tanh, lambda t: 1 / np.cosh(t) ** 2, np.arctanh, h=0.01, n=1000, t0=-5.0)
```

| Grid | Nodes |
|---|---|
| `Uniform(h=0.01, n=1000, start=0.0)` | $r_j = \mathrm{start} + j h$ |
| `Log(r0=1e-6, h=0.02, n=1500)` | $r_j = r_0 e^{j h}$ |
| `Sinh(r0=0.01, h=0.02, n=800, t0=0.0)` | $r_j = r_0 \sinh(t_0 + j h)$ |
| `Atomic(r0=0.01, h=0.02, n=800, t0=0.0)` | $r_j = r_0 (e^{t_0 + j h} - 1)$ |
| `Mapped(phi, dphi, inverse, h=0.01, n=1000, t0=0.0)` | $r_j = \varphi(t_0 + j h)$ |

Grids are frozen dataclasses with these attributes:

| Attribute | Type | Description |
|---|---|---|
| `t` | `numpy.ndarray` | The nodes $t_j = t_0 + j h$, read-only. |
| `r` | `numpy.ndarray` | The points $r_j = \varphi(t_j)$ of the samples, read-only. |
| `h`, `n`, `t0` | `float`, `int`, `float` | The step in $t$, the number of nodes and the first node in $t$. |
| `start` | `float` | The first point of a Uniform grid, its `t0`. |
| `map` | `Map` | The map $\varphi$, with the vectorized callables `phi`, `dphi` and `inverse`. |
| `shifted(theta)` | method | The grid of the outputs $\theta$ steps past the nodes in $t$. |

The grids raise `ValueError` for a step or an $r_0$ that is not positive, for $n$ outside 2 to $10^{11}$, and, for
`Mapped`, for a map that is not increasing and finite on the grid. `oc.grids.linear()`, `exponential(r0)`,
`hyperbolic(r0)` and `shifted_exponential(r0)` return the maps of the built-in grids. [Grids](../grids.md) gives the
uses of each grid and the conditions on a map of your own.

## `openconv.kernels`

The 20 built-in kernels of [the catalogue](../kernels.md):

| Constructor | Parameters |
|---|---|
| `gaussian(sigma)`, `lorentzian(a)`, `soft_coulomb(eps)`, `exponential(kappa)`, `causal_exponential(tau)` | positive numbers |
| `riesz(alpha)` | $0 < \alpha < 1$ |
| `riemann_liouville(nu)`, `erdelyi_kober(nu)` | $\nu > 0$ |
| `cormack(n)`, `multipole(l)` | integers from 0 to 1000 |
| `screened_multipole(l, kappa)` | an integer from 0 to 1000 and $\kappa > 0$ |
| `running_integral()`, `logarithmic()`, `hilbert()`, `finite_hilbert()`, `abel()`, `abel_inverse_kernel()`, `stieltjes()`, `kramers_kronig()`, `thin_disc()` | none |

A built-in is a `Kernel` with its points declared, and it warns on a grid that its accuracy tests do not cover.

### `Fitted`

```python
from scipy.special import airy

fitted = oc.kernels.Fitted(lambda x: airy(x)[0], difference=True, homogeneous=None, support="all", tail=None, tol=1e-14)
```

A smooth function $s$ of one variable times declared factors $F_c$, fitted when the plan is made.

| Parameter | Type | Description |
|---|---|---|
| `smooth` | callable | The function $s$, vectorized. The plan calls it at plan time only. |
| `*factors` | `Power` | The declared factors $F_c$. |
| `difference` | `bool` | `True` gives $K(y, r) = s(y - r) \prod_c F_c(y, r)$. |
| `homogeneous` | `float` or `None` | $q$ gives $K(y, r) = y^{q - \sum_c \alpha_c}\, s(\log(r / y)) \prod_c F_c(y, r)$, on Log grids only. |
| `support` | `str` | As for `Kernel`, default `"all"`. |
| `tail` | `float` or `None` | $\kappa$ declares $s(x) = G(x)\, e^{-\kappa \lvert x \rvert}$ with $G$ smooth across 0. |
| `tol` | `float` | The relative tolerance of the fit, from the machine epsilon to $10^{-2}$, default $10^{-14}$. |

A Fitted kernel takes either `difference=True` or `homogeneous`, not both. The plan raises where the fit fails: values
that are complex or not finite, or more than $10^6$ panels.

### `Sampled`

```python
x = (np.arange(2 * 97 - 1) - 96) / 32  # the offsets y - r of Uniform(h=1 / 32, n=97)
sampled = oc.kernels.Sampled(np.exp(-(x**2)), difference=None, homogeneous=None, parity=None, support="all", form=None)
```

A kernel from its values at the offsets of one grid.

| Parameter | Type | Description |
|---|---|---|
| `values` | `numpy.ndarray` | The values at the offsets $y_i - r_j$ of a Uniform grid, or at the ratios $r_j / y_i$ of a Log grid, as in [the table](../declaring-kernels.md#sampled-kernels). |
| `difference` | `bool` or `None` | A difference kernel on a Uniform grid, the default where neither flag is given. |
| `homogeneous` | `float` or `None` | $q$ gives a homogeneous kernel on a Log grid. |
| `parity` | `str` or `None` | `"even"` or `"odd"` declares $\kappa(-x) = \pm \kappa(x)$, and the values cover $x \ge 0$ only. |
| `support` | `str` | As for `Kernel`, default `"all"`. |
| `form` | `Form` or `None` | The singular structure of the kernel in $x = y - r$, or in $\rho = r / y$, with up to 8 extra families. |

A wrong count of values raises a `ValueError` that names the count and the offsets that the plan needs.

## Limits

Every count and size has an upper limit, and a value past it raises a `ValueError` that names the limit:

| Quantity | Limit |
|---|---|
| `order` | 19 |
| `eps`, and `tol` of `Fitted` | $10^{-2}$ |
| nodes of a grid | $10^{11}$ |
| `logs` of a factor | 10 |
| extra families of a data form or of the form of a Sampled kernel | 8 |
| panels of the fit of a `Fitted` kernel | $10^6$ |
| `n` of `cormack`, `l` of `multipole` and `screened_multipole` | 1000 |

## Warnings

All warnings are `UserWarning`s, and the messages name the cause and the remedy:

- a built-in kernel on a grid that its accuracy tests do not cover;
- a built-in or `Fitted` kernel that changes faster than the steps of the grid resolve;
- mixed weights that lose digits to the noise of the samples of a `Sampled` kernel;
- a `Sampled` kernel that the FMM cannot interpolate between its samples, so the FMM sums those pairs directly;
- `estimate_error` on the leading nodes only, and the warnings of its plans on every fourth node;
- a cache file that cannot be read, or a cache folder that is not writable.

`warnings.simplefilter("error", UserWarning)` turns them into errors.
````

In `mkdocs.yml`, replace:
```
  - Reference:
```
with:
```
  - Reference:
      - API reference: reference/api.md
```

In `docs/getting-started.md`, replace:
```
- [The examples](examples/index.md) show each kernel and each of these tasks in a script with its plot.
```
with:
```
- [The examples](examples/index.md) show each kernel and each of these tasks in a script with its plot.
- [The API reference](reference/api.md) lists the signatures, the defaults and the errors.
```

- [ ] **Step 2: Write the changelog entry of 0.1.0**

In `docs/reference/changelog.md`, replace:
```
### Packaging and tooling

- New package `openconv` in a `src/` layout. It replaces the 2020 code, which stays in the git history at commit
  0d44c57. The public API is empty until milestone M2 of the design spec.
- Python 3.14; `pyproject.toml` for uv; `setup.py` compiles every `.pyx` under `src/openconv`.
- pytest (tests marked `slow` are skipped by default), ruff, ty and pre-commit; GitHub Actions CI on Linux and macOS,
  and a workflow started by hand for the slow tests.
```
with:
```
### Plans and backends

- `oc.Conv(kernel, grid, ...)` plans one transform on one grid, and `execute` applies it to samples of shape `(n,)` or
  `(n, m)`, real or complex. The plan corrects the trapezoidal sum near the singular points of the kernel and of the
  data and at the grid ends, at orders 0 to 19, with weights from regularized moments that mpmath computes at 40 digits.
- Three backends: a dense matrix up to 2000 nodes, a fast multipole method with Chebyshev interpolation above, and an
  FFT for difference kernels on Uniform grids and homogeneous kernels on Log grids, as an opt-in comparison only.
- `estimate_error` estimates the error and its order from the transform on every second and every fourth node, and
  `summary` reports the backend, the memory, the sites of the corrections, the meeting points and the plan times.
- The moments of the built-in kernels on their natural grids ship with the package, and other moments go to a cache on
  disk, in `$OPENCONV_CACHE_DIR` or the user cache folder.

### Kernels

- 20 built-in kernels, from the Gaussian to the thin disc, each with its points declared and its natural grid.
- `oc.Kernel`, `oc.Term`, `oc.power` and `oc.log` declare a kernel by its singular points: real and complex points,
  powers with logs, kinks and jumps, one-sided supports, difference and homogeneous kernels, and the whole kernel as
  `value` where the terms hold only near their points.
- `oc.kernels.Fitted` takes a smooth function of one variable times declared factors, and fits it by piecewise Chebyshev
  polynomials when the plan is made.
- `oc.kernels.Sampled` takes a kernel from its values at the offsets of one grid, with its singular form and its extra
  families.

### Grids

- Uniform, Log, Sinh, Atomic and Mapped grids, outputs a fixed fraction of a step past the nodes, and data that are even
  or odd about $r = 0$, on the full line or folded onto the grid.

### Forms and chains

- Data forms and result forms declare the singular factors and the extra families of the data and of the result, so that
  the result of one plan is the data of the next. Limit rows give the outputs where a result form is infinite, and
  `summary` lists the meeting points of the result.

### Examples and documentation

- 28 example scripts with their plots: one for each built-in kernel, six how-to examples and two chain examples. The
  tests run each one against its closed form.
- The documentation: getting started, the kernel catalogue, grids, declaring kernels, forms and chains, backends and
  accuracy, the math, the examples and the API reference. The tests run the code of each page.

### Packaging and tooling

- New package `openconv` in a `src/` layout. It replaces the 2020 code, which stays in the git history at commit
  0d44c57.
- Pure Python 3.14 on NumPy, SciPy, mpmath and platformdirs, built with setuptools as one wheel for every platform and
  an sdist that carries the tests, the examples and the documentation pages. The wheel ships the type hints of the
  package for type checkers (`py.typed`).
- pytest (tests marked `slow` are skipped by default), ruff, ty and pre-commit; GitHub Actions CI on Linux and macOS, a
  workflow started by hand for the slow tests, and workflows that tag a release, publish it to PyPI and deploy the
  documentation with mike.
```

Run: `grep -n '^## ' docs/reference/changelog.md`
Expected: `3:## 0.1.0.dev0 (unreleased)`, the one header.

- [ ] **Step 3: Write the README**

In `README.md`, replace:
````
## Status

openConv is being rewritten. This version holds the package skeleton and the tooling only and has no public API yet.
The design is in the
[core design spec](https://github.com/oliverhaas/openConv/blob/master/docs/superpowers/specs/2026-09-28-openconv-core-design.md).
The 2020 code is in the git history at [commit 0d44c57](https://github.com/oliverhaas/openConv/tree/0d44c57).
````
with:
````
openConv computes

$$
g(y) = \int_a^b K(y, r)\, f(r)\, \mathrm{d}r
$$

from the samples of $f$ on a grid, for kernels with singular points, kinks, jumps or principal values at known points. A
plan corrects the trapezoidal sum near each singular point of the kernel and of the data and at the grid ends, at an
order up to 19, and a fast multipole method applies the sum in $O(n)$ time.

- **20 built-in kernels**: among them the Gaussian, the Lorentzian, the Hilbert, Abel and Stieltjes transforms, the
  Riesz and Riemann-Liouville fractional integrals, the Kramers-Kronig relations, multipole kernels and the thin disc.
  The moments of their corrections for their natural grids ship with the package.
- **Kernels of your own**: declared by their singular points, fitted from a smooth function such as one from SciPy, or
  taken from their samples.
- **Grids**: Uniform, Log, Sinh and Atomic grids and maps of your own, outputs between the nodes, and data that are even
  or odd about $r = 0$.
- **Singular data and results**: declared forms, so that the result of one plan is the data of the next.
- **Accuracy**: a dense backend, a fast multipole method that keeps each output within about ten times its accuracy
  goal, and an error estimate from the same transform on coarser grids.

## Quick start

openConv needs Python 3.14 on Linux or macOS. pip installs NumPy, SciPy, mpmath and platformdirs with it.

```bash
pip install openconv
```

The Abel transform of $e^{-r^2}$ is $\sqrt{\pi}\, e^{-y^2}$:

```python
import numpy as np

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)  # from r = 0.001 to 8.1
abel = oc.Conv(oc.kernels.abel(), grid)
g = abel.execute(np.exp(-(grid.r**2)))

reference = np.sqrt(np.pi) * np.exp(-(abel.y**2))
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of about $10^{-9}$. The [documentation](https://oliverhaas.github.io/openConv/) starts with
[getting started](https://oliverhaas.github.io/openConv/latest/getting-started/) and has a script with its plot for each
kernel and each task in the [examples](https://oliverhaas.github.io/openConv/latest/examples/).

## Development

```bash
git clone https://github.com/oliverhaas/openConv
cd openConv
uv sync
uv run pytest              # the tests marked slow are skipped, uv run pytest -m "" runs them too
uv run pre-commit install  # ruff and the other hooks on commit, ty on push
uv run mkdocs serve        # the documentation at http://127.0.0.1:8000
```

The design is in the [core design
spec](https://github.com/oliverhaas/openConv/blob/master/docs/superpowers/specs/2026-09-28-openconv-core-design.md). The
2020 code is in the git history at [commit 0d44c57](https://github.com/oliverhaas/openConv/tree/0d44c57).
````

- [ ] **Step 4: Add the home page and the API reference to the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
`mkdocs.yml` excludes `superpowers/` with `exclude_docs`, and the strict build fails on a link to a missing heading too (M6c).
```
with:
```
The home page is the README. The API reference is written by hand: the plan, the declarations, the grids and the kernels, with their parameters, defaults, errors, limits and warnings (M6c). `mkdocs.yml` excludes `superpowers/` with `exclude_docs`, and the strict build fails on a link to a missing heading too (M6c).
```

Run: `git diff --stat`
Expected:
```
 README.md                                          | 66 ++++++++++++++++++++--
 docs/getting-started.md                            |  1 +
 docs/reference/changelog.md                        | 52 +++++++++++++++--
 .../specs/2026-09-28-openconv-core-design.md       |  2 +-
 mkdocs.yml                                         |  1 +
 5 files changed, 112 insertions(+), 10 deletions(-)
```
`docs/reference/api.md` is new, so the stat leaves it out until Step 8 adds it.

- [ ] **Step 5: Run the test of the pages**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --durations=3 tests/test_package.py`
Expected: the three slowest cases,
```
38.56s call     tests/test_package.py::test_page_code_runs_and_prints_its_results[forms-and-chains]
34.90s call     tests/test_package.py::test_page_code_runs_and_prints_its_results[backends-and-accuracy]
3.12s call     tests/test_package.py::test_page_code_runs_and_prints_its_results[declaring-kernels]
```
then `10 passed in 77.73s (0:01:17)`: the cases of the README and of the API reference join the eight tests of Task 2.

- [ ] **Step 6: Build the docs**

Run:
```bash
site=$(mktemp -d)
uv run mkdocs build --strict --site-dir "$site"
rm -rf "$site"
```
Expected: the notice of the Material for MkDocs team on MkDocs 2.0, then `INFO    -  Documentation built in 0.76 seconds`; no line starts with `WARNING`.

- [ ] **Step 7: Run every test**

Run: `systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `2097 passed in 3868.53s (1:04:28)`.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add README.md docs/getting-started.md docs/reference/api.md docs/reference/changelog.md docs/superpowers/specs/2026-09-28-openconv-core-design.md mkdocs.yml
git commit -q -m "docs: the API reference, the changelog of 0.1.0 and the README"
git log --oneline -1
git status --short
```
Expected: `129 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `docs: the API reference, the changelog of 0.1.0 and the README`; `git status --short` prints nothing.

- [ ] **Step 9: Stop the README from printing its error, to see the docs test catch it**

In `README.md`, replace:
```
print(f"largest error {np.abs(g - reference).max():.1e}")
```
with:
```
error = np.abs(g - reference).max()
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_package.py 2>&1 | grep -E "^FAILED|^E  |passed|failed"
git restore README.md
git status --short
```
Expected: `README.md | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then
```
E       AssertionError: assert 'largest' in ''
E        +  where '' = CaptureResult(out='', err='').out
E        +    where CaptureResult(out='', err='') = readouterr()
E        +      where readouterr = <_pytest.capture.CaptureFixture object at 0x7bfb78480d70>.readouterr
FAILED tests/test_package.py::test_page_code_runs_and_prints_its_results[README]
1 failed, 9 passed in 73.59s (0:01:13)
```
Without its print, the code of the README prints nothing, so its case fails at the assertion of the test, `'largest' in ''`, and the other nine tests pass; the address of the capture fixture differs from run to run. After the restore, `git status --short` prints nothing.
