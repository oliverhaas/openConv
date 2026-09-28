# M1: Skeleton and Tooling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the 2020 openConv code with an empty `openconv` package in a `src/` layout. It gets the tooling of openAbel 0.7.0 (uv, pytest, ruff, ty, pre-commit, mkdocs-material, the GitHub workflows) and keeps the reference tables in `tests/data/`.

**Architecture:** The package has no public API yet (`__all__ == []`); milestone M2 fills it. `setup.py` cythonizes every `.pyx` under `src/openconv`. There are none yet, so the wheel is pure Python until M3 adds the FMM. The tag workflow skips development versions, so nothing is tagged or published before a release version. The 2020 tables and the openAbel tables become test data, and a test checks that they are complete.

**Tech Stack:** Python 3.12 to 3.14 (3.14 locally, from `.python-version`), uv, setuptools with Cython, pytest, ruff, ty, pre-commit with taplo, mkdocs-material with mike, GitHub Actions with cibuildwheel.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 14 to 17. Read Section 16 before starting.

**Paths.** The repository is `/home/ohaas/phd/openConv`; every command runs there. openAbel is at `/home/ohaas/phd/openAbel`. Its commit `8c0b104` is release 0.7.0, and commit `38ce15f` still has the `coeffs_inv_sqrt_sing` tables that 0.7.0 dropped. The templates in this plan were adapted from openAbel 0.7.0 and tried out in a scratch copy: tests on 3.12, 3.14 and 3.14t, ruff, ty, `mkdocs build --strict`, `uv build` and all pre-commit hooks passed.

## Global Constraints

- Package: "It is `openconv` in `src/`, imported as `import openconv as oc`."
- License: "The license stays GPL version 3, declared as `GPL-3.0-or-later` as in openAbel 0.7.0."
- Runtime dependencies: "NumPy ($\ge 2.0$), SciPy ($\ge 1.13$), mpmath and platformdirs".
- Build dependencies: "setuptools ($\ge 77$), Cython ($\ge 3.1$) and SciPy ($\ge 1.13$), whose Cython BLAS the FMM uses, as openAbel's does".
- Dependency groups: "`dev`: cython, pre-commit, pytest, ruff, setuptools, ty; `docs`: mike, mkdocs, mkdocs-material; `examples`: matplotlib."
- Tooling: "the src layout; a `setup.py` that cythonizes every `.pyx`; `pyproject.toml` for uv; the workflows `ci`, `docs`, `publish` (cibuildwheel), `tag` and `dependabot-automerge`, plus the manual slow workflow."
- CI: "a lint job: `ruff check --no-fix`, `ruff format --check`, `ty check src tests`, `mkdocs build --strict`; tests on Python 3.12, 3.13, 3.14 and 3.14t on Ubuntu, and 3.14 on macOS; a separate workflow, started by hand, for the slow jobs."
- Docs: "`mkdocs.yml` excludes `superpowers/` with `exclude_docs`."
- 2020 code: "They stay in the git history." "`add/` stays."
- Tables: "The 2020 coefficient tables, including the halfShift ones, move to `tests/data/` as references for the table tests (Section 9.6)." "The openAbel tables that those tests use are copied to `tests/data/` too, so the table tests run without openAbel."
- Notes: "`notes/` stays local working material. Nothing in the package imports it".
- Design documents: "`docs/superpowers/` holds this spec and the implementation plans."
- Done when: "the lint job and a placeholder test pass on the CI matrix".
- Git: all work on the branch `m1-skeleton`, one commit per task, no attribution lines in commit messages. Push and open the pull request only after the user says so (Task 7).
- Prose in new files: no en or em dashes.

## Review Focus

1. **A development version on master.** Version `0.1.0.dev0` must never be tagged or published. The tag workflow skips versions that contain `dev`, so that no dev version is published and cibuildwheel never runs on a pure-Python wheel, which it refuses. Pinned in Task 6, Steps 1 and 3.
2. **Working documents leaking.** `notes/` and `docs/superpowers/` must stay out of lint, the sdist and the docs site. ruff 0.16 also formats the Python blocks inside Markdown files, so the spec and plans would fail `ruff format --check`. Pinned in Task 3, Step 8 (sdist), Task 4, Step 4 (site) and Task 5, Step 1 (ruff).
3. **Wheel and sdist contents.** The wheel holds only `openconv/__init__.py`; the sdist holds the tests and all 266 tables plus `tests/data/README.md`, and no generated C. Pinned in Task 3, Step 8.
4. **README links in the docs site.** `docs/index.md` includes `README.md`, so a relative link in the README breaks `mkdocs build --strict`. Every README link is absolute. Pinned in Task 4, Step 4.
5. **Test selection.** A slow test must not run in the default CI job, and a misspelled marker must be an error, not a silently unselected test. Pinned in Task 2, Step 7.

---

### Task 1: Branch and design documents

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md:4`
- Add to git: `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, `docs/superpowers/plans/2026-09-28-m1-skeleton-and-tooling.md`, `docs/superpowers/plans/2026-09-28-m0-math-checks.md`

**Interfaces:**
- Consumes: nothing.
- Produces: the branch `m1-skeleton`, which the M0 plan branches from.

- [ ] **Step 1: Check the starting state**

Run:
```bash
cd /home/ohaas/phd/openConv
git status --short --branch
git log --oneline -1
```
Expected: `## master...origin/master`, then `?? docs/superpowers/`, `?? notes/` and `?? openConv/__pycache__/`, and the last commit `0d44c57 Python 3 ready version. Small doc changes.` If anything else shows up, stop and ask the user.

- [ ] **Step 2: Create the branch**

Run: `git switch -c m1-skeleton`
Expected: `Switched to a new branch 'm1-skeleton'`

- [ ] **Step 3: Mark the spec as approved**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace line 4:

```markdown
- **Status:** written spec, for review. The design was approved section by section on 2026-09-27 (architecture, kernels, grids, weight engine, planner and backends, errors and tests, and the revised backends after the FFT correction) and on 2026-09-28 (singular data and results; the v2 direction of Section 19 and the interfaces v1 keeps open for it).
```

with:

```markdown
- **Status:** approved on 2026-09-28. The design was approved section by section on 2026-09-27 (architecture, kernels, grids, weight engine, planner and backends, errors and tests, and the revised backends after the FFT correction) and on 2026-09-28 (singular data and results; the v2 direction of Section 19 and the interfaces v1 keeps open for it). Milestone M0 updates this spec where its checks require it (Section 17).
```

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers
git commit -m "docs: add the core design spec and the M0 and M1 plans"
```

### Task 2: Package skeleton

**Files:**
- Delete: `setup.py` (the 2020 one), `.travis.yml`, `tests/test_input.py`, `README.rst`
- Create: `pyproject.toml`, `setup.py`, `MANIFEST.in`, `.python-version`, `.gitignore`, `README.md`, `src/openconv/__init__.py`, `tests/test_package.py`, `tests/test_markers.py`, `uv.lock`

**Interfaces:**
- Consumes: nothing.
- Produces: `openconv.__version__` (`str`, `"0.1.0.dev0"`), `openconv.__all__` (`list[str]`, empty); the pytest marker `slow`, deselected by default and selected with `-m slow` or `-m ""`.

- [ ] **Step 1: Remove the 2020 build files and README**

Run: `git rm -q setup.py .travis.yml tests/test_input.py README.rst`
Expected: no output; `git status --short` lists the four files as `D`.

- [ ] **Step 2: Write the failing tests**

Create `tests/test_package.py`:

```python
import re

import openconv


def test_version_is_a_release_or_dev_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", openconv.__version__)


def test_public_api_is_empty_until_m2():
    assert openconv.__all__ == []
```

Create `tests/test_markers.py`:

```python
import pytest


@pytest.mark.slow
def test_slow_job_placeholder():
    """Runs only in the slow job, until M2 adds the table regression tests."""
```

- [ ] **Step 3: Write the package stub and the build files**

Create `src/openconv/__init__.py` with the docstring only:

```python
"""openConv: one-dimensional integral transforms with singular kernels."""
```

Create `pyproject.toml`. Its keys and arrays are sorted as taplo sorts them (Task 5 checks this):

```toml
[build-system]
build-backend = "setuptools.build_meta"
requires = ["cython>=3.1", "scipy>=1.13", "setuptools>=77"]

[project]
authors = [{ email = "ohaas@e1plus.de", name = "Oliver Haas" }]
classifiers = [
  "Development Status :: 2 - Pre-Alpha",
  "Intended Audience :: Science/Research",
  "Operating System :: MacOS",
  "Operating System :: POSIX :: Linux",
  "Programming Language :: Cython",
  "Programming Language :: Python :: 3 :: Only",
  "Programming Language :: Python :: 3.12",
  "Programming Language :: Python :: 3.13",
  "Programming Language :: Python :: 3.14",
  "Topic :: Scientific/Engineering :: Mathematics",
  "Topic :: Scientific/Engineering :: Physics",
]
dependencies = ["mpmath", "numpy>=2.0", "platformdirs", "scipy>=1.13"]
description = "One-dimensional integral transforms of sampled data with singular kernels: trapezoidal sums with end corrections of arbitrary order"
keywords = [
  "convolution",
  "cython",
  "end corrections",
  "fast multipole method",
  "integral transforms",
  "singular kernels",
]
license = "GPL-3.0-or-later"
license-files = ["LICENSE"]
name = "openconv"
readme = "README.md"
requires-python = ">=3.12"
version = "0.1.0.dev0"

[project.urls]
Changelog = "https://github.com/oliverhaas/openConv/blob/master/docs/reference/changelog.md"
Documentation = "https://oliverhaas.github.io/openConv/"
Homepage = "https://github.com/oliverhaas/openConv"
Issues = "https://github.com/oliverhaas/openConv/issues"
Repository = "https://github.com/oliverhaas/openConv"

[dependency-groups]
dev = [
  "cython==3.3.0",
  "pre-commit==4.6.2",
  "pytest==9.1.1",
  "ruff==0.16.8",
  "setuptools==84.0.0",
  "ty==0.0.83",
]
docs = ["mike==2.2.0", "mkdocs==1.6.1", "mkdocs-material==9.7.7"]
# Not installed by default: only the example scripts need it.
examples = ["matplotlib==3.11.2"]

[tool.uv]
default-groups = ["dev", "docs"]

[tool.setuptools]
include-package-data = false

[tool.setuptools.packages.find]
namespaces = false
where = ["src"]

[tool.setuptools.package-data]
"openconv" = ["*.pxd"]

[tool.setuptools.exclude-package-data]
"*" = ["*.c", "*.html"]

[tool.cibuildwheel]
build = ["cp312-*", "cp313-*", "cp314-*", "cp314t-*"]
build-frontend = "build[uv]"
build-verbosity = 1
test-command = "python -m pytest {project}/tests"
test-requires = ["pytest"]

[tool.cibuildwheel.linux]
archs = ["x86_64"]

[tool.cibuildwheel.macos]
archs = ["arm64"]

[tool.pytest.ini_options]
addopts = "-m 'not slow' --strict-markers"
markers = ["slow: long regression runs; select with -m slow or -m ''"]
testpaths = ["tests"]
xfail_strict = true

[tool.ruff]
extend-exclude = ["add", "docs/superpowers", "notes"]
fix = true
line-length = 120
target-version = "py312"

[tool.ruff.lint]
ignore = ["COM812", "CPY", "D", "E501", "EM", "TRY003"]
select = ["ALL"]

[tool.ruff.lint.per-file-ignores]
"examples/**" = [
  "ANN",
  "ARG001",
  "B007",
  "ERA001",
  "F841",
  "FBT003",
  "ICN001",
  "INP001",
  "NPY002",
  "PLR2004",
  "PTH",
  "T201",
]
"tests/**" = ["ANN", "INP001", "PLR2004", "PT011", "S101"]

[tool.ty.environment]
python-version = "3.12"

[tool.ty.src]
include = ["src", "tests"]
```

`extend-exclude` lists `docs/superpowers` because ruff 0.16 formats the Python blocks inside Markdown files, and the code in the spec and the plans is not meant to be formatted.

Create `setup.py`:

```python
"""Build the Cython extension modules; everything else lives in pyproject.toml."""

from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup

SRC = Path("src")
COMPILER_DIRECTIVES = {
    "binding": True,
    "boundscheck": False,
    "cdivision": True,
    "cpow": True,  # keep the Cython 0.29 semantics of `2 ** int` (integer result), which openAbel's fmm.pyx relies on
    "freethreading_compatible": True,
    "language_level": "3",
    "nonecheck": False,
    "wraparound": False,
}

extensions = [
    Extension(
        pyx.relative_to(SRC).with_suffix("").as_posix().replace("/", "."),
        [str(pyx)],
        extra_compile_args=["-O3"],
    )
    for pyx in sorted((SRC / "openconv").rglob("*.pyx"))
]

setup(ext_modules=cythonize(extensions, compiler_directives=COMPILER_DIRECTIVES))
```

Create `MANIFEST.in`:

```text
include LICENSE README.md
recursive-include src/openconv *.pyx *.pxd *.npy
recursive-include tests *.py *.npy *.md
global-exclude *.c
```

Create `.python-version`:

```text
3.14
```

Create `.gitignore`:

```text
# Python
__pycache__/
*.py[cod]
*.egg-info/
.venv/
.pytest_cache/
.ruff_cache/

# Cython build products (the .pyx/.pxd sources are what is tracked)
src/**/*.c
src/**/*.so
src/**/*.html
build/
dist/
wheelhouse/

# Docs
site/

# Local tooling state
.claude/worktrees/

# Editors and OS
.idea/
.vscode/
*.swp
.DS_Store
.env

# Local working notes (spec Section 16)
notes/
```

Create `README.md`. Every link is absolute, because the docs site includes this file (Task 4):

```markdown
# openConv

[![CI](https://github.com/oliverhaas/openConv/actions/workflows/ci.yml/badge.svg)](https://github.com/oliverhaas/openConv/actions/workflows/ci.yml)

One-dimensional integral transforms of sampled data with singular kernels: trapezoidal sums with end corrections of
arbitrary order.

## Status

openConv is being rewritten. This version holds the package skeleton and the tooling only and has no public API yet.
The design is in the
[core design spec](https://github.com/oliverhaas/openConv/blob/master/docs/superpowers/specs/2026-09-28-openconv-core-design.md).
The 2020 code is in the git history at [commit 0d44c57](https://github.com/oliverhaas/openConv/tree/0d44c57).

## Copyright and license

Copyright 2016-2026 Oliver Sebastian Haas.

openConv is published under the GNU GPL version 3 or later
([LICENSE](https://github.com/oliverhaas/openConv/blob/master/LICENSE)).
```

- [ ] **Step 4: Lock, install and run the tests to see them fail**

Run:
```bash
uv lock
uv sync
uv run pytest -v
```
Expected: `uv sync` installs Python 3.14 packages into `.venv` and builds `openconv` in editable mode. pytest reports `2 failed, 1 deselected`, both with `AttributeError: module 'openconv' has no attribute ...` (`__version__` and `__all__`).

- [ ] **Step 5: Complete the package**

Replace `src/openconv/__init__.py` with:

```python
"""openConv: one-dimensional integral transforms with singular kernels."""

from importlib.metadata import version

__all__: list[str] = []
__version__ = version("openconv")
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `uv run pytest -v`
Expected: `2 passed, 1 deselected`.

- [ ] **Step 7: Check the test selection**

Run:
```bash
uv run pytest -q -m ""
uv run pytest -q -m slow
printf 'import pytest\n\n\n@pytest.mark.slwo\ndef test_typo():\n    pass\n' > tests/test_typo.py
uv run pytest -q tests/test_typo.py; rm tests/test_typo.py
```
Expected: `3 passed`; then `1 passed, 2 deselected`; then an error containing `'slwo' not found in \`markers\` configuration option`, which is what `--strict-markers` is for.

- [ ] **Step 8: Commit**

```bash
git add .gitignore .python-version MANIFEST.in README.md pyproject.toml setup.py src tests uv.lock
git commit -m "build: add the openconv package skeleton with pyproject.toml and setup.py"
```

### Task 3: Reference tables; remove the 2020 package

**Files:**
- Move: `openConv/coeffsData/` to `tests/data/openconv_2020/` (38 files)
- Create: `tests/data/openabel/` (228 files), `tests/data/README.md`, `tests/test_data.py`
- Delete: `openConv/` (the 2020 package), `examples/example000_exponential.py`

**Interfaces:**
- Consumes: the pytest setup of Task 2.
- Produces: the tables that M0's `notes/checks.py` and M2's table tests read, at `tests/data/openconv_2020/coeffs_smooth_{k:02d}.npy`, `tests/data/openconv_2020/coeffs_smooth_halfShift{k:02d}.npy` and `tests/data/openabel/<family>_{k:02d}.npy`, with the 12 openAbel families listed in `tests/test_data.py`, for k = 1 to 19.

- [ ] **Step 1: Write the failing test**

Create `tests/test_data.py`:

```python
"""The reference tables in tests/data are complete, finite float64 arrays of the documented shapes."""

from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data"
ORDERS = range(1, 20)

# Each family: its directory, its file name pattern and its number of rows (None for tables of shape (k,)).
FAMILIES = [
    ("openconv_2020", "coeffs_smooth_{k:02d}.npy", None),
    ("openconv_2020", "coeffs_smooth_halfShift{k:02d}.npy", None),
    ("openabel", "coeffs_inv_sqrt_sing_{k:02d}.npy", None),
    ("openabel", "coeffs_inv_sqrt_nonsing_small_{k:02d}.npy", 127),
    ("openabel", "coeffs_inv_sqrt_nonsing_large_{k:02d}.npy", 257),
    ("openabel", "coeffs_inv_sqrt_diff_sq_sing_small_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_sing_small_half_shift_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_sing_large_{k:02d}.npy", 257),
    ("openabel", "coeffs_inv_sqrt_diff_sq_lin_sing_small_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_lin_sing_small_half_shift_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_lin_sing_large_{k:02d}.npy", 257),
    ("openabel", "coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_small_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_small_half_shift_{k:02d}.npy", 129),
    ("openabel", "coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_large_{k:02d}.npy", 257),
]


@pytest.mark.parametrize("k", ORDERS)
@pytest.mark.parametrize(("directory", "pattern", "rows"), FAMILIES)
def test_table_is_finite_float64_of_documented_shape(directory, pattern, rows, k):
    table = np.load(DATA / directory / pattern.format(k=k))
    assert table.dtype == np.float64
    assert table.shape == ((k,) if rows is None else (rows, k))
    assert np.isfinite(table).all()


@pytest.mark.parametrize("directory", ["openconv_2020", "openabel"])
def test_directory_holds_only_the_listed_tables(directory):
    expected = {pattern.format(k=k) for d, pattern, _ in FAMILIES if d == directory for k in ORDERS}
    assert {path.name for path in (DATA / directory).iterdir()} == expected


@pytest.mark.parametrize("k", ORDERS)
def test_2020_half_shift_tables_are_copies_of_the_smooth_tables(k):
    smooth = np.load(DATA / "openconv_2020" / f"coeffs_smooth_{k:02d}.npy")
    half_shift = np.load(DATA / "openconv_2020" / f"coeffs_smooth_halfShift{k:02d}.npy")
    assert np.array_equal(half_shift, smooth)
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run pytest -q tests/test_data.py`
Expected: `287 failed`, with `FileNotFoundError` for the tables and for the directories.

- [ ] **Step 3: Move the 2020 tables**

Run:
```bash
mkdir -p tests/data
git mv openConv/coeffsData tests/data/openconv_2020
ls tests/data/openconv_2020 | wc -l
```
Expected: `38`.

- [ ] **Step 4: Copy the openAbel tables**

Run:
```bash
A=/home/ohaas/phd/openAbel
D=src/openabel/abel/coeffs_data
mkdir -p tests/data/openabel
for f in $(git -C $A ls-tree --name-only 8c0b104 $D/ | xargs -n1 basename | grep -v '^coeffs_deriv_smooth'); do
  git -C $A show 8c0b104:$D/$f > tests/data/openabel/$f
done
for f in $(git -C $A ls-tree --name-only 38ce15f $D/ | xargs -n1 basename | grep '^coeffs_inv_sqrt_sing_'); do
  git -C $A show 38ce15f:$D/$f > tests/data/openabel/$f
done
ls tests/data/openabel | wc -l
du -sb tests/data/openabel
```
Expected: `228`, and about 2.96 MB. `coeffs_deriv_smooth` is left out because no test uses it.

- [ ] **Step 5: Document the tables**

Create `tests/data/README.md`:

```markdown
# Reference tables

End-correction weight tables from earlier code. The table tests compare the weight engine against them (design spec
Section 9.6). Nothing in the package reads them. `NN` is the order k, from 01 to 19; every table is a float64 array
whose last axis has length k.

| Directory | Copied from | Files |
| --- | --- | --- |
| `openconv_2020/` | openConv commit 0d44c57, `openConv/coeffsData/` | `coeffs_smooth_NN.npy`, `coeffs_smooth_halfShiftNN.npy` |
| `openabel/` | openAbel commit 8c0b104 (0.7.0), `src/openabel/abel/coeffs_data/` | the 11 families below other than `coeffs_inv_sqrt_sing` |
| `openabel/` | openAbel commit 38ce15f, `src/openabel/abel/coeffs_data/` | `coeffs_inv_sqrt_sing_NN.npy`, which 0.7.0 dropped as unused |

| Family | Shape | Kernel |
| --- | --- | --- |
| `coeffs_smooth` | (k,) | smooth data at a grid end |
| `coeffs_smooth_halfShift` | (k,) | byte copies of `coeffs_smooth` |
| `coeffs_inv_sqrt_sing` | (k,) | r^(-1/2) at a grid end |
| `coeffs_inv_sqrt_nonsing_small` | (127, k) | a grid end N = 1 to 127 steps from the point of r^(-1/2) |
| `coeffs_inv_sqrt_nonsing_large` | (257, k) | the same at N = 32512/i in row i; row 0 is the limit N to infinity |
| `coeffs_inv_sqrt_diff_sq_sing_small` | (129, k) | forward Abel, 1/sqrt(r^2 - y^2), outputs at node n = 0 to 128 |
| `coeffs_inv_sqrt_diff_sq_lin_sing_small` | (129, k) | forward Abel, r/sqrt(r^2 - y^2) |
| `coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_small` | (129, k) | forward Abel, y^2/(r^2 sqrt(r^2 - y^2)) |
| `*_sing_small_half_shift` | (129, k) | the three Abel families on the grid r = (i + 1/2) h, outputs at y = (n + 1/2) h |
| `*_sing_large` | (257, k) | the three Abel families at n = 32768/i in row i; row 0 is the limit n to infinity |
```

- [ ] **Step 6: Run the table tests to see them pass**

Run: `uv run pytest -q`
Expected: `289 passed, 1 deselected`.

- [ ] **Step 7: Remove the 2020 package and example**

Run:
```bash
git rm -r -q openConv examples
rm -rf openConv
ls
```
Expected: no `openConv` (the `rm -rf` removes the untracked `__pycache__` left in it) and no `examples`; `add`, `docs`, `notes`, `src` and `tests` are still there. `add/` stays (spec Section 16).

- [ ] **Step 8: Build and check the sdist and the wheel**

Run:
```bash
rm -rf dist
uv build
tar tzf dist/openconv-0.1.0.dev0.tar.gz | grep -c '\.npy$'
tar tzf dist/openconv-0.1.0.dev0.tar.gz | grep -E 'README|notes|superpowers|\.github|\.c$|add/'
uv run python -m zipfile -l dist/openconv-0.1.0.dev0-py3-none-any.whl | awk '{print $1}'
```
Expected: `266`; then only `openconv-0.1.0.dev0/README.md` and `openconv-0.1.0.dev0/tests/data/README.md`; then the wheel lists `openconv/__init__.py` and the `openconv-0.1.0.dev0.dist-info/` files (`licenses/LICENSE`, `METADATA`, `WHEEL`, `top_level.txt`, `RECORD`) and nothing else.

- [ ] **Step 9: Commit**

```bash
git add tests
git commit -m "test: move the 2020 tables and copy openAbel's tables to tests/data; remove the 2020 package"
```

Check with `git status --short` that nothing is left unstaged; the `git rm` of Step 7 is part of this commit.

### Task 4: Docs site

**Files:**
- Delete: `docs/conf.py`, `docs/Makefile`, `docs/convolutionMethods.rst`, `docs/examples.rst`, `docs/index.rst`, `docs/readmeLink.rst`, `docs/examples/example000.rst`, `docs/examples/example000_exponential.png`
- Create: `mkdocs.yml`, `docs/index.md`, `docs/reference/changelog.md`, `docs/javascripts/mathjax.js`

**Interfaces:**
- Consumes: `README.md` from Task 2.
- Produces: the site skeleton that M6 fills (nav `Home` and `Reference: Changelog`).

- [ ] **Step 1: Run the docs build to see it fail**

Run: `uv run mkdocs build --strict`
Expected: an error that the config file `mkdocs.yml` does not exist.

- [ ] **Step 2: Remove the Sphinx docs**

Run:
```bash
git rm -q docs/conf.py docs/Makefile docs/convolutionMethods.rst docs/examples.rst docs/index.rst docs/readmeLink.rst docs/examples/example000.rst docs/examples/example000_exponential.png
ls docs
```
Expected: `superpowers` only.

- [ ] **Step 3: Write the mkdocs files**

Create `mkdocs.yml`:

```yaml
site_name: openConv
site_description: One-dimensional integral transforms of sampled data with singular kernels
site_url: https://oliverhaas.github.io/openConv/
repo_url: https://github.com/oliverhaas/openConv
repo_name: oliverhaas/openConv
edit_uri: edit/master/docs/
# The spec and the implementation plans are working documents, not part of the site.
exclude_docs: |
  superpowers/

theme:
  name: material
  palette:
    - media: "(prefers-color-scheme: light)"
      scheme: default
      primary: red
      accent: red
      toggle:
        icon: material/brightness-7
        name: Switch to dark mode
    - media: "(prefers-color-scheme: dark)"
      scheme: slate
      primary: red
      accent: red
      toggle:
        icon: material/brightness-4
        name: Switch to light mode
  features:
    - navigation.instant
    - navigation.instant.progress
    - navigation.tracking
    - navigation.sections
    - navigation.expand
    - content.code.copy
    - content.code.annotate

markdown_extensions:
  - admonition
  - attr_list
  - md_in_html
  - pymdownx.arithmatex:
      generic: true
  - pymdownx.details
  - pymdownx.highlight:
      anchor_linenums: true
      line_spans: __span
      pygments_lang_class: true
  - pymdownx.inlinehilite
  - pymdownx.snippets:
      base_path: [".", "docs"]
      check_paths: true
  - pymdownx.superfences
  - toc:
      permalink: true

extra_javascript:
  - javascripts/mathjax.js
  - https://unpkg.com/mathjax@3/es5/tex-mml-chtml.js

extra:
  version:
    provider: mike

nav:
  - Home: index.md
  - Reference:
      - Changelog: reference/changelog.md
```

Create `docs/index.md`:

```markdown
--8<-- "README.md"
```

Create `docs/reference/changelog.md`:

```markdown
# Changelog

## 0.1.0.dev0 (unreleased)

### Packaging and tooling

- New package `openconv` in a `src/` layout. It replaces the 2020 code, which stays in the git history at commit
  0d44c57. The public API is empty until milestone M2 of the design spec.
- Python >= 3.12; `pyproject.toml` for uv; `setup.py` compiles every `.pyx` under `src/openconv`.
- pytest (tests marked `slow` are skipped by default), ruff, ty and pre-commit; GitHub Actions CI on Linux (3.12 to
  3.14t) and macOS (3.14), and a workflow started by hand for the slow tests.
- Documentation with mkdocs-material. The design documents in `docs/superpowers/` are not part of the site.
- The 2020 coefficient tables and the openAbel tables that the table tests use are in `tests/data/`.
```

Create `docs/javascripts/mathjax.js`, a copy of openAbel's, which M6's math page needs:

```javascript
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};

document$.subscribe(() => {
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});
```

- [ ] **Step 4: Build the site**

Run:
```bash
uv run mkdocs build --strict
test ! -e site/superpowers && echo "superpowers excluded"
grep -c "openConv is being rewritten" site/index.html
```
Expected: the build ends with `Documentation built in ...` and no warning (mkdocs-material prints a notice about MkDocs 2.0 first; it is not a warning). Then `superpowers excluded` and `1`.

- [ ] **Step 5: Commit**

```bash
git add mkdocs.yml docs
git commit -m "docs: replace the Sphinx docs with mkdocs-material"
```

### Task 5: Lint and pre-commit

**Files:**
- Create: `.pre-commit-config.yaml`

**Interfaces:**
- Consumes: the ruff and ty settings in `pyproject.toml` (Task 2).
- Produces: the pre-commit and pre-push hooks that every later commit runs.

- [ ] **Step 1: Run the lint commands of the CI lint job**

Run:
```bash
uv run ruff check --no-fix
uv run ruff format --check
uv run ty check src tests
```
Expected: `All checks passed!`, then `N files already formatted` with no file to reformat, then `All checks passed!`. If `ruff format --check` lists a file under `docs/superpowers/`, the `extend-exclude` of Task 2 is missing.

- [ ] **Step 2: Write the pre-commit configuration**

Create `.pre-commit-config.yaml`, the same as openAbel's:

```yaml
default_stages: [pre-commit]
default_install_hook_types:
  - pre-commit
  - pre-push
fail_fast: false
# Mathematica notebooks, kept as exported.
exclude: ^add/

default_language_version:
  python: python3.14

repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v6.0.0
    hooks:
      - id: check-ast
      - id: check-case-conflict
      - id: check-json
      - id: check-merge-conflict
      - id: check-symlinks
      - id: check-toml
      - id: check-yaml
      - id: debug-statements
      - id: detect-private-key
      - id: end-of-file-fixer
        stages: [pre-commit]
      - id: mixed-line-ending
        args: ["--fix=lf"]

  - repo: https://github.com/ComPWA/taplo-pre-commit
    rev: v0.9.3
    hooks:
      - id: taplo-format
        args: ["--", "--indent-string", "  ", "--reorder-arrays", "--reorder-keys"]

  - repo: https://github.com/asottile/add-trailing-comma
    rev: v4.0.0
    hooks:
      - id: add-trailing-comma

  - repo: local
    hooks:
      - id: uv-sync-check
        name: uv-sync-check
        language: system
        entry: uv sync
        pass_filenames: false

      - id: ruff-check
        name: ruff-check
        entry: uv run ruff check --fix
        language: system
        pass_filenames: false

      - id: ruff-format
        name: ruff-format
        entry: uv run ruff format
        language: system
        pass_filenames: false

  - repo: local
    hooks:
      - id: ty
        name: ty
        language: system
        entry: uv run ty check src tests
        pass_filenames: false
        always_run: true
        stages: [pre-push]
```

- [ ] **Step 3: Run every hook on every file**

Run:
```bash
git add .pre-commit-config.yaml
uv run pre-commit run --all-files
git status --short
```
Expected: every hook `Passed` or `(no files to check)Skipped`, and `git status --short` shows only `A  .pre-commit-config.yaml`: no hook changed a file. If taplo changed `pyproject.toml`, keep its order and rerun.

- [ ] **Step 4: Install the hooks**

Run: `uv run pre-commit install`
Expected: `pre-commit installed at .git/hooks/pre-commit` and `pre-commit installed at .git/hooks/pre-push`.

- [ ] **Step 5: Commit**

```bash
git commit -m "build: add pre-commit with ruff, ty and taplo"
```

Expected: the hooks run and pass before the commit is made.

### Task 6: GitHub workflows

**Files:**
- Create: `.github/dependabot.yml`, `.github/workflows/ci.yml`, `.github/workflows/docs.yml`, `.github/workflows/publish.yml`, `.github/workflows/tag.yml`, `.github/workflows/dependabot-automerge.yml`, `.github/workflows/slow.yml`

**Interfaces:**
- Consumes: the uv project, the lint commands and the `slow` marker of Tasks 2 to 5.
- Produces: the CI job names `lint` and `test` that the branch protection of Task 7 requires.

The workflows are openAbel's with `main` changed to `master` and `openabel` to `openconv`, plus the dev-version guard in `tag.yml` and the new `slow.yml`.

- [ ] **Step 1: Write the check of the tag guard and see it fail**

The check is not committed; it is a shell command. It runs the "Check version" step of `tag.yml` in bash for a dev version and a release version. Shell functions stand in for `uv` (it reports the version), `curl` (PyPI answers 404) and `git` (the tag does not exist yet), so the check needs no network. It also checks that both steps that tag and publish test `dev == 'false'`.

Run:
```bash
uv run python - <<'EOF'
import pathlib
import subprocess
import tempfile

import yaml

steps = yaml.safe_load(pathlib.Path(".github/workflows/tag.yml").read_text())["jobs"]["tag"]["steps"]
script = next(step for step in steps if step.get("id") == "version")["run"]
# Stubs: uv reports the version, PyPI answers 404, the tag does not exist yet.
stubs = 'uv() {{ echo {version}; }}\ncurl() {{ echo 404; }}\ngit() {{ [ "$1" = fetch ]; }}\n'
expected = {
    "0.1.0.dev0": {"version": "0.1.0.dev0", "dev": "true"},
    "0.1.0": {"version": "0.1.0", "dev": "false", "on_pypi": "false", "tag_exists": "false"},
}
with tempfile.TemporaryDirectory() as tmp:
    for version, want in expected.items():
        out = pathlib.Path(tmp) / "github_output"
        out.write_text("")
        env = {"GITHUB_OUTPUT": str(out), "PATH": "/usr/bin:/bin"}
        subprocess.run(["bash", "-e", "-c", stubs.format(version=version) + script], check=True, env=env)
        got = dict(line.split("=", 1) for line in out.read_text().splitlines())
        print(version, got)
        assert got == want, got
gates = [step["if"] for step in steps if step.get("name") in {"Create and push tag", "Trigger publish and docs"}]
assert len(gates) == 2 and all("steps.version.outputs.dev == 'false'" in gate for gate in gates), gates
print("tag guard OK")
EOF
```
Expected: FAIL with `FileNotFoundError` for `.github/workflows/tag.yml`. (Tried on a copy of `tag.yml` without the `case` block: the check fails with `AssertionError: {'version': '0.1.0.dev0', 'dev': 'false', ...}`, so it catches a lost guard.)

- [ ] **Step 2: Write the workflows**

Create `.github/dependabot.yml`:

```yaml
version: 2
updates:
  - package-ecosystem: "uv"
    directory: "/"
    schedule:
      interval: "weekly"
    groups:
      dev-dependencies:
        dependency-type: "development"
      production-dependencies:
        dependency-type: "production"
  - package-ecosystem: "github-actions"
    directory: "/"
    schedule:
      interval: "weekly"
    groups:
      actions:
        patterns: ["*"]
```

Create `.github/workflows/ci.yml`:

```yaml
name: CI

on:
  workflow_dispatch:
  pull_request:
    branches: [master]
  push:
    branches: [master]

jobs:
  lint:
    runs-on: ubuntu-latest
    env:
      UV_PYTHON: "3.14"
    steps:
      - uses: actions/checkout@v7
      - uses: astral-sh/setup-uv@v10.2.0
      - run: uv python install 3.14
      - run: uv sync --locked
      - run: uv run ruff check --no-fix
      - run: uv run ruff format --check
      - run: uv run ty check src tests
      - run: uv run mkdocs build --strict

  test:
    runs-on: ${{ matrix.os }}
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest]
        python-version: ["3.12", "3.13", "3.14", "3.14t"]
        include:
          - os: macos-latest
            python-version: "3.14"
    env:
      UV_PYTHON: ${{ matrix.python-version }}
    steps:
      - uses: actions/checkout@v7
      - uses: astral-sh/setup-uv@v10.2.0
      - run: uv python install ${{ matrix.python-version }}
      - run: uv sync --locked
      - run: uv run pytest
```

Create `.github/workflows/docs.yml`:

```yaml
name: Docs

on:
  push:
    branches: [master]
    tags: ["v*"]
  workflow_dispatch:

permissions:
  contents: write

jobs:
  deploy:
    runs-on: ubuntu-latest
    env:
      UV_PYTHON: "3.14"
    steps:
      - uses: actions/checkout@v7
        with:
          fetch-depth: 0
      - name: Configure Git
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "github-actions[bot]@users.noreply.github.com"
      - uses: astral-sh/setup-uv@v10.2.0
      - run: uv python install 3.14
      - run: uv sync --locked
      - name: Deploy docs (version tag)
        if: startsWith(github.ref, 'refs/tags/v')
        run: |
          VERSION=${GITHUB_REF#refs/tags/v}
          uv run mike deploy --push --update-aliases "$VERSION" latest
          uv run mike set-default --push latest
      - name: Deploy docs (master branch)
        if: github.ref == 'refs/heads/master'
        run: uv run mike deploy --push master
```

Create `.github/workflows/publish.yml`:

```yaml
# Publishes the tagged version to PyPI through trusted publishing (project openconv, environment pypi). tag.yml
# dispatches it after a green CI run on master; the manual dispatch takes an existing tag. setup-uv publishes no major
# tags since v8, hence the exact pin here and in the other workflows.
name: Publish

on:
  push:
    tags: ["v*"]
  workflow_dispatch:
    inputs:
      version:
        description: "Version to publish (without the v prefix)"
        required: true
        type: string

jobs:
  test:
    runs-on: ubuntu-latest
    env:
      UV_PYTHON: "3.14"
    steps:
      - uses: actions/checkout@v7
        with:
          ref: ${{ github.event.inputs.version && format('v{0}', github.event.inputs.version) || github.ref }}
      - uses: astral-sh/setup-uv@v10.2.0
      - run: uv python install 3.14
      - run: uv sync --locked
      - run: uv run ruff check --no-fix
      - run: uv run ruff format --check
      - run: uv run ty check src tests
      - run: uv run pytest

  build_wheels:
    name: Wheels on ${{ matrix.os }}
    needs: test
    runs-on: ${{ matrix.os }}
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest, macos-latest]
    steps:
      - uses: actions/checkout@v7
        with:
          ref: ${{ github.event.inputs.version && format('v{0}', github.event.inputs.version) || github.ref }}
      - uses: astral-sh/setup-uv@v10.2.0
      - uses: pypa/cibuildwheel@v4.2.1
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
    runs-on: ubuntu-latest
    environment:
      name: pypi
      url: https://pypi.org/project/openconv/
    permissions:
      id-token: write
    steps:
      - uses: actions/download-artifact@v8
        with:
          path: dist
          pattern: "*"
          merge-multiple: true
      - uses: pypa/gh-action-pypi-publish@release/v1
```

Create `.github/workflows/tag.yml`:

```yaml
# After a green CI run on master: if pyproject.toml's version is a release, not a development version such as
# 0.1.0.dev0, and it is neither on PyPI nor tagged yet, tag it and dispatch the publish and docs workflows. Tag-exists
# is treated as "do nothing"; a broken tag must be deleted manually before a re-release. GITHUB_TOKEN-pushed tags
# don't trigger downstream workflows, hence the explicit dispatch.
name: Tag release

on:
  workflow_run:
    workflows: ["CI"]
    types: [completed]
    branches: [master]

permissions:
  contents: write
  actions: write

jobs:
  tag:
    if: github.event.workflow_run.conclusion == 'success' && github.event.workflow_run.event == 'push'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          fetch-depth: 2
      - uses: astral-sh/setup-uv@v10.2.0

      - name: Check version
        id: version
        run: |
          CURRENT_VERSION=$(uv version --short)
          echo "version=$CURRENT_VERSION" >> "$GITHUB_OUTPUT"
          case "$CURRENT_VERSION" in
            *dev*)
              echo "dev=true" >> "$GITHUB_OUTPUT"
              exit 0
              ;;
          esac
          echo "dev=false" >> "$GITHUB_OUTPUT"
          HTTP_CODE=$(curl -s -o /dev/null -w '%{http_code}' "https://pypi.org/pypi/openconv/$CURRENT_VERSION/json")
          if [ "$HTTP_CODE" = "200" ]; then
            echo "on_pypi=true" >> "$GITHUB_OUTPUT"
          elif [ "$HTTP_CODE" = "404" ]; then
            echo "on_pypi=false" >> "$GITHUB_OUTPUT"
          else
            echo "PyPI returned HTTP $HTTP_CODE for version $CURRENT_VERSION" >&2
            exit 1
          fi
          git fetch --tags
          if git rev-parse "v$CURRENT_VERSION" > /dev/null 2>&1; then
            echo "tag_exists=true" >> "$GITHUB_OUTPUT"
          else
            echo "tag_exists=false" >> "$GITHUB_OUTPUT"
          fi

      - name: Create and push tag
        if: >-
          steps.version.outputs.dev == 'false' && steps.version.outputs.on_pypi == 'false' &&
          steps.version.outputs.tag_exists == 'false'
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "github-actions[bot]@users.noreply.github.com"
          git tag "v${{ steps.version.outputs.version }}"
          git push origin "v${{ steps.version.outputs.version }}"

      - name: Trigger publish and docs
        if: >-
          steps.version.outputs.dev == 'false' && steps.version.outputs.on_pypi == 'false' &&
          steps.version.outputs.tag_exists == 'false'
        env:
          GH_TOKEN: ${{ github.token }}
        run: |
          gh workflow run publish.yml -f version="${{ steps.version.outputs.version }}" -R ${{ github.repository }}
          gh workflow run docs.yml --ref "v${{ steps.version.outputs.version }}" -R ${{ github.repository }}
```

Create `.github/workflows/dependabot-automerge.yml`:

```yaml
# Needs "Allow auto-merge" in the repository settings and the CI jobs as required status checks on master; otherwise
# the merge happens before CI finishes.
name: Dependabot auto-merge

on: pull_request

permissions:
  contents: write
  pull-requests: write

jobs:
  automerge:
    runs-on: ubuntu-latest
    if: github.actor == 'dependabot[bot]'
    steps:
      - run: gh pr merge --auto --squash "$PR_URL"
        env:
          PR_URL: ${{ github.event.pull_request.html_url }}
          GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
```

Create `.github/workflows/slow.yml`:

```yaml
# The whole test suite, including the tests marked slow that the CI run skips. Started by hand.
name: Slow tests

on:
  workflow_dispatch:

jobs:
  test:
    runs-on: ubuntu-latest
    env:
      UV_PYTHON: "3.14"
    steps:
      - uses: actions/checkout@v7
      - uses: astral-sh/setup-uv@v10.2.0
      - run: uv python install 3.14
      - run: uv sync --locked
      - run: uv run pytest -m ""
```

- [ ] **Step 3: Run the check of the tag guard again**

Run the command of Step 1 again.
Expected:
```text
0.1.0.dev0 {'version': '0.1.0.dev0', 'dev': 'true'}
0.1.0 {'version': '0.1.0', 'dev': 'false', 'on_pypi': 'false', 'tag_exists': 'false'}
tag guard OK
```

- [ ] **Step 4: Check the YAML and the other hooks**

Run:
```bash
git add .github
uv run pre-commit run --all-files
grep -rn "main\|openabel" .github || echo "no main or openabel left"
```
Expected: all hooks pass, and `no main or openabel left`.

- [ ] **Step 5: Commit**

```bash
git commit -m "ci: add the CI, docs, publish, tag, slow and Dependabot workflows"
```

### Task 7: Verification and hand-off

**Files:** none changed.

**Interfaces:**
- Consumes: everything above.
- Produces: the pushed branch and the pull request, once the user agrees.

- [ ] **Step 1: Run the whole CI locally**

Run:
```bash
uv sync --locked
uv run ruff check --no-fix && uv run ruff format --check && uv run ty check src tests && uv run mkdocs build --strict
uv run pytest -q
uv run pytest -q -m ""
UV_PYTHON=3.12 uv run --isolated pytest -q
UV_PYTHON=3.14t uv run --isolated pytest -q
UV_PYTHON=3.14t uv run --isolated python -c "import sys; print(sys._is_gil_enabled())"
```
Expected: the lint commands pass; `289 passed, 1 deselected`; `290 passed`; `289 passed, 1 deselected` on 3.12 and on 3.14t; and `False`, so the 3.14t run was free-threaded. `uv run --isolated` uses a temporary environment, so `.venv` stays on 3.14.

- [ ] **Step 2: Check the branch**

Run:
```bash
git status --short
git log --oneline master..m1-skeleton
```
Expected: no output from `git status` (`notes/` is ignored), and six commits, from Task 1 to Task 6.

- [ ] **Step 3: Ask the user before pushing**

Tell the user that M1 is done locally, with the six commits and the results of Step 1, and ask whether to push `m1-skeleton` and open a pull request against `master`. Do not push until the user says so.

- [ ] **Step 4: Push, open the pull request and watch CI (after the user agrees)**

Run:
```bash
git push -u origin m1-skeleton
gh pr create --base master --head m1-skeleton --title "M1: skeleton and tooling" --body "Milestone M1 of docs/superpowers/specs/2026-09-28-openconv-core-design.md: the openconv package skeleton with the tooling of openAbel 0.7.0, the reference tables in tests/data, and the 2020 code removed (it stays in the history at 0d44c57). Plan: docs/superpowers/plans/2026-09-28-m1-skeleton-and-tooling.md."
gh pr checks --watch
```
Expected: the `lint` job and the five `test` jobs (3.12, 3.13, 3.14 and 3.14t on Ubuntu, 3.14 on macOS) pass. This is the M1 "done when".

- [ ] **Step 5: Tell the user the settings that only GitHub and PyPI can make**

These are needed before the first docs deploy, Dependabot merge or release, not for M1 itself:

- Settings, Pages: deploy from the branch `gh-pages`, which the docs workflow creates on its first run on master.
- Settings, General: allow auto-merge.
- Settings, Branches: protect `master` and require the `lint` and `test` checks.
- Settings, Environments: an environment `pypi`; on PyPI, a trusted publisher for the project `openconv` with the workflow `publish.yml` and the environment `pypi`. The PyPI name is checked at release (spec Section 16).
