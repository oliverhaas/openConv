# M7a: Compiled Local Problems Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The local problems of the planner, `Factor`, `Earlier`, `Problem`, `merge` and the three checks of `weights/problem.py`, as Cython extension types on C rationals, with the same API, the same hashes and the same cache keys, in wheels for Python 3.14 and 3.14t. This is the first part of milestone M7 (spec Section 17).

**Architecture:** Task 1 stores the digests of eight plans from the Python planner of master, and adds a pytest plugin that hashes each plan of a test run, so that this milestone and the next ones compare against them. Task 2 brings back the Cython build and compiles `Factor` and `merge` in `weights/_problem.pyx`: each exact number keeps an int64 ratio beside its Fraction, sums go through 128-bit integers, and the Fraction decides where a ratio leaves int64. `problem.py` stays as the reference, which `OPENCONV_PURE=1` selects. Task 3 compiles `Earlier`, `Problem` and the checks, with lazy caches that free-threaded Python reads safely. Task 4 builds the wheels with cibuildwheel and adds the CI steps. Task 5 runs the default suite in both modes with plan hashes, times a warm plan in both, and writes the times into the spec.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0 (the build requires at least 3.1, the first with critical sections), setuptools (>= 77), cibuildwheel 4.3.4, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 5.2, 9.1, 9.5, 11, 14, 16 and 17. The reference of the port is `src/openconv/weights/problem.py` at `bafd0d4`; its line numbers below are those of `bafd0d4`.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. What ran before this plan:
- Task 1 ran as written in a scratch clone of `bafd0d4` (its commit `1f67bb6` there), with Python 3.14.2, NumPy 2.5.4, SciPy 1.18.1, mpmath 1.4.1 and uv 0.12.23; its Expected lines come from that run, except those marked (estimate).
- For Task 2, a spike compiled `Factor` and `merge` close to Step 5, without the changes listed under its Decisions (the INT64_MIN guard, int shifts, the atomic hash, the type checks and the rebuild function). Built by cibuildwheel 4.3.4 as `cp314` and `cp314t` manylinux wheels (1.1 MB, 2 and 3 min), it passed `tests/weights/test_problem.py`, `tests/weights/test_shipped.py` and `tests/test_package.py` on each: 108 passed, 1 deselected, in 101 s and 135 s. The build files of Steps 3 and 6 ran in the scratch clone, and ruff and ty passed on them. The code of Step 5 with those changes has not been compiled, so the Expected lines of Task 2 after Step 2 are estimates.
- Task 3 is not prototyped, except its lazy cache and its type errors, which a probe compiled and ran on 3.14 and on 3.14t with the GIL off. Its Expected lines are estimates.
- The tests of Step 1 of Tasks 2 and 3 ran on the reference classes in the scratch clone (pure mode): 111 and 138 passed, and ruff and ty passed on them.
- Task 4's wheels are those of the spike; the workflow files have not run, since GitHub Actions has refused to run for billing since 2026-10-09.
- Task 5's Expected lines are estimates.

Tests and scripts run throttled and in a memory cap, because the machine is shared (31 GB, other sessions) and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-10-25-m7a-compiled-problems
mkdir -p "$WS"
```

`P2` is for probes and single test files, `P4` for the default suite, `P6` for `-m ""`. `WS` is the plan's workspace, which git ignores. The timings in the Expected lines are throttled and can differ by a factor of 2 or 3. Each test session starts with an empty cache folder of its own (`tests/conftest.py`). `uv sync` and `uv run` rebuild the extension where a `.pyx` or `.pxd` file changed (Step 3 of Task 2), which takes about a minute. Task 4 needs the network (cibuildwheel, Docker images, `uv build`).

**Terms.**
- Pure mode: `OPENCONV_PURE=1` in the environment when `openconv` is imported. `problem.py` then keeps its own classes; by default it replaces them with the compiled ones.
- Shadow: the int64 ratio `q_t {n, d}` that a compiled factor keeps beside each of its Fraction fields, in lowest terms with `d > 0`. `d = 0` marks a value past int64 (or `-2**63`), where the Fraction decides.
- Plan digests: `tests/data/plan_digests.npz`, the sha256 of the problem keys and the parts of the rule of eight plans, from the Python planner of `bafd0d4`.
- Plan hashes: the plugin `tests/plan_hashes.py`, which writes the sha256 of each plan that a test run makes, by test, and each moment key that the cache resolves, so that two runs compare.
- Break: a change of one line that a person could make by mistake, which a test catches. The task makes it after its commit, runs the test, and restores the file with `git restore`.

## Global Constraints

- Python (Section 16): the project supports Python 3.14 only (`requires-python = ">=3.14"`). This plan adds the free-threaded build 3.14t to the wheels and to CI, without the free-threading classifier, which waits for M7d.
- Cache keys (Section 9.5): moments are stored under `Problem.key`, the sha256 of `repr((RULE, FORMAT, *canon()))` with `RULE = "trapezoid"` and `FORMAT = 3`. Every key stays as it is, so the cache folders of users and the shipped archive stay valid. The plan digests check this.
- Hashes: sets of factors and problems iterate in hash order, and some plans depend on that order, so a compiled object hashes as the dataclass does: the hash of the tuple of its fields.
- Upper limits: every count has a `MAX_` with a clear `ValueError`. The compiled code takes `MAX_LOGS` and `TIE` from `problem.py`.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error. Commits run the pre-commit hooks of M1, among them taplo (which sorts keys and arrays in TOML), add-trailing-comma, ruff, `uv sync` and check-yaml. Ruff does not read `.pyx` files.
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, docstrings of more than 3 non-blank lines, comments in test files other than `# noqa`, a list of vague words in prose, and en or em dashes; its message names the line.
- Git: the branch `m7a-compiled-problems` from an up-to-date master, commits as the tasks say, no attribution lines in commit messages. No task pushes or starts a workflow.

## Review Focus

1. **int64 edges** (Task 2). Positions and exponents at `2**63 - 1` and `-2**63`, and sums whose numerator or common denominator leaves int64, take the Fraction and give the values of `problem.py`. `test_moved_keeps_exact_positions_past_int64` and `test_merged_exponents_tie_to_integers_within_1e_9` cover them, and Step 10 of Task 2 removes the INT64_MIN guard to see the first fail.
2. **Ties within 1e-9** (Task 2). A sum of exponents within `TIE` of an integer becomes that integer on the C path exactly where `tied()` of `problem.py` makes it so: a double quotient of a ratio below `2**53` is correctly rounded, as `float(Fraction)` is, and `nearbyint` rounds half to even, as `round` does. The tie test covers the C path, the `float` path and the Fraction path.
3. **First reads from many threads** (Tasks 3 and 4). Under 3.14t with the GIL off, threads that read `whole`, `product`, `logged` and `key` of a new problem at the same time get the values of one thread, and the same objects. `test_first_reads_from_threads_agree_with_one_thread` runs in the default suite, and in the 3.14t environment of Task 4 and the 3.14t CI job.
4. **Wrong types never crash** (Tasks 2 and 3). A typed Cython attribute accepts `None`, and a C field read through `None` crashes the interpreter, so every place where a `Factor`, an `Earlier` or a `Problem` enters checks its type: `None`, a Fraction or a string raises `TypeError` or `AttributeError`, as the reference raises one of them. Two parametrized tests cover each entry point.
5. **Pickle, deep copies and `copy.replace`** (Tasks 2 and 3). The cache sends problems to the processes of its pool (`cache.py:143`, `shipped.py:81`), so they pickle; the copies compare equal, hash equal and give the same canon and key, and `copy.replace` runs the checks of `__init__` again, as `dataclasses.replace` did.

## Spec changes for review

The tasks put these changes into the spec. The first is your decision of 2026-10-25; I recommend accepting the others, and each names the alternative.

1. **Planning in Cython, and the M7 split** (Tasks 1 and 2). Section 5.2 says planning is Python; the analysis of the sites is 95 % of a warm plan, so M7 moves it to Cython on C data, in five parts: M7a, the local problems compiled, with the build, the wheels and the plan digests; M7b, the output path of real points on Uniform grids, with the Python path kept for the other outputs; M7c, complex points, the other families and mapped grids, after which the Python analysis goes; M7d, the outputs of a plan in parallel under free threading; M7e, a disk cache of C. Sections 5.2, 11 and 17.
2. **Wheel platforms** (Task 4). Wheels for CPython 3.14 and 3.14t on manylinux x86_64 and macOS arm64 only; other platforms build from the sdist. The alternative adds musllinux, Linux aarch64 and macOS x86_64, each one more matrix entry, aarch64 under emulation.
3. **No Windows** (Task 4). The C rationals use `__int128`, which GCC and Clang have and MSVC lacks; the classifiers name Linux and macOS already. The alternative writes the 128-bit products with compiler intrinsics for MSVC.
4. **CI** (Task 4). The test job runs the tests of the local problems and the plan digests a second time in pure mode, so the reference stays tested; a new job runs the default suite on 3.14t on Ubuntu with the `dev` group alone, so that it needs no 3.14t wheel beyond NumPy and SciPy. The alternative runs the whole suite in pure mode too, which doubles the test job.
5. **Descriptive changes**: the module layout in Section 5.2, the CI and publish bullets in Section 14, the build and tooling bullets in Section 16, the changelog, the README and the getting started page.

---

### Task 1: Plan digests and plan hashes

**Files:**
- Add to git: `docs/superpowers/plans/2026-10-25-m7a-compiled-problems.md`
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 17: M7)
- Create: `tests/test_plan_digests.py`
- Create: `tests/data/plan_digests.npz` (written by the test module)
- Modify: `tests/data/README.md` (a section on the digests)
- Create: `tests/plan_hashes.py`

**Interfaces:**
- Consumes: `openconv.trapezoid.Sites(kernel, grid, *, order, theta=..., data=...)`, its `problems()` (the local problems, each with `.key`) and its `rule()`, whose result has `corrections` (a CSR matrix), `void`, `zeros` and `points` (`targets`, `sources`, `weights`, `left_out`, `scale`); `openconv.weights.cache.remember(key, strings, origin)`.
- Produces: `tests/test_plan_digests.py` with `CASES` (eight plans by name), `keys(sites) -> str`, `parts(rule) -> dict[str, np.ndarray]` and `write()`, run as a script; its tests `test_problem_keys_match_the_stored_digest` and `test_corrections_and_points_match_the_stored_ones`, which Tasks 2 to 5 run in both modes. `tests/plan_hashes.py`, a plugin loaded with `PYTHONPATH=tests` and `-p plan_hashes` that writes into the folder `PLAN_HASHES`, and `compare(first, second) -> list[str]`, run as `python tests/plan_hashes.py A B`, which Task 5 uses.

**Decisions.**
- Eight plans cover what the local problems hold: the Abel transform on a shifted grid (order 6) and with `theta = 0.5` (order 10), the Riemann-Liouville integral (one-sided sites), the Hilbert transform (odd factors), the Lorentzian (complex points), the logarithmic kernel (logs), a data factor at a grid end, and an extra family of the data inside the range (mixed weights). Two of them take about 15 s each and are marked slow.
- The integer parts compare bit for bit; the floats within `1e-12`, relative and absolute of the largest, since a compiled planner that adds in another order can move the last bits.
- The plugin hashes every plan of a run by test and number, so the default suite in both modes compares plan by plan (Task 5). It patches `Sites.rule` and `cache.remember` with a `MonkeyPatch` that it undoes at the end. It is a test helper, so it lives in `tests/` and no test imports it.
- The master counts, before this branch: 1931 tests in the default run of 2320 collected (389 deselected). The ledger keeps them for Task 5.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
uv run --no-sync pytest --collect-only -q | tail -1
```
Expected: `Already on 'master'`, `Your branch is up to date with 'origin/master'.` and `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-25-m7a-compiled-problems.md` only; then `bafd0d4 Merge branch 'perf-sites'` or a later Dependabot merge; then `1931/2320 tests collected (389 deselected)`. If anything else shows up, stop and ask the user. Write the counts into the ledger.

Run: `git switch -c m7a-compiled-problems`
Expected: `Switched to a new branch 'm7a-compiled-problems'`

- [ ] **Step 2: Put M7 into Section 17 of the spec, and commit it with the plan**

In the spec, replace:
```markdown
M6d, the wheels and the sdist, ready for the release, which the author publishes. M1 comes first
```
with:
```markdown
M6d, the wheels and the sdist, ready for the release, which the author publishes. M7 moves planning to Cython on C data (Section 5.2): M7a, the local problems compiled, with the Cython build, wheels for 3.14 and 3.14t and the plan digests; M7b, the output path of real points on Uniform grids compiled, with the Python path kept for the other outputs; M7c, complex points, the other families and mapped grids, after which the Python analysis of the sites goes; M7d, the outputs of a plan in parallel under free-threaded Python; M7e, a disk cache of C. M1 comes first
```

In the spec, replace:
```markdown
| M6 | Docs and release | how-to examples, the FFT comparison backend and its example, the docs site, the changelog, wheels, the release | criterion 8, and the release published |
```
with:
```markdown
| M6 | Docs and release | how-to examples, the FFT comparison backend and its example, the docs site, the changelog, wheels, the release | criterion 8, and the release published |
| M7 | Compiled planning | the local problems, the analysis of the sites and the output path in Cython on C data, wheels for 3.14 and 3.14t, the outputs of a plan in parallel under free threading, a disk cache of C | the plan digests pass and the plan hashes of the default suite agree with pure mode at each part; a warm plan of the Abel transform of order 6 at $n = 10^4$ faster than at `bafd0d4` |
```

Run:
```bash
git add docs/superpowers/plans/2026-10-25-m7a-compiled-problems.md docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs: add the M7a plan, and M7 to the milestones of the spec"
git log --oneline -1
```
Expected: the hooks pass or skip, and the new commit `docs: add the M7a plan, and M7 to the milestones of the spec`.

- [ ] **Step 3: Write the digest tests**

Create `tests/test_plan_digests.py`:
```python
"""The problem keys and the corrections of eight plans against the digests stored from the Python planner of M6."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

import openconv as oc
from openconv.trapezoid import Sites

K, U, F, P = oc.kernels, oc.grids.Uniform, oc.Form, oc.power
LINE = U(h=0.05, n=21)
CASES = {
    "abel": lambda: Sites(K.abel(), U(h=1 / 48, n=48, start=0.5 / 48), order=6),
    "abel-10-theta": lambda: Sites(K.abel(), U(h=1 / 40, n=40), order=10, theta=0.5),
    "riemann-liouville": lambda: Sites(K.riemann_liouville(0.5), U(h=0.05, n=40), order=6),
    "hilbert": lambda: Sites(K.hilbert(), U(h=0.05, n=41, start=-1), order=6, theta=0.5),
    "lorentzian": lambda: Sites(K.lorentzian(0.1), U(h=0.05, n=41, start=-1), order=6),
    "logarithmic": lambda: Sites(K.logarithmic(), U(h=0.05, n=41, start=-1), order=6),
    "abel-data": lambda: Sites(K.abel(), U(h=1 / 16, n=16, start=0.5 / 16), order=4, data=F(P(1, at=0))),
    "running-family": lambda: Sites(K.running_integral(), LINE, order=6, data=F(extra=[P(-0.5, at=float(LINE.r[7]))])),
}
SLOW = {"riemann-liouville", "abel-data"}
EXACT = {"indices", "indptr", "shape", "void", "zeros", "rows", "cols"}
STORE = Path(__file__).parent / "data" / "plan_digests.npz"


def keys(found):
    return hashlib.sha256("\n".join(p.key for p in found.problems()).encode()).hexdigest()


def parts(rule):
    c, p = rule.corrections, rule.points
    rows, cols = p.left_out
    return {
        "data": c.data,
        "indices": c.indices,
        "indptr": c.indptr,
        "shape": np.array(c.shape),
        "void": np.array(rule.void, int),
        "zeros": np.array(rule.zeros, int),
        "rows": rows,
        "cols": cols,
        "targets": p.targets,
        "sources": p.sources,
        "weights": p.weights,
        "scale": np.zeros(0) if p.scale is None else p.scale,
    }


@pytest.mark.parametrize("name", CASES)
def test_problem_keys_match_the_stored_digest(name):
    with np.load(STORE) as stored:
        assert keys(CASES[name]()) == str(stored[f"{name}/keys"])


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.slow) if n in SLOW else n for n in CASES])
def test_corrections_and_points_match_the_stored_ones(name):
    found = parts(CASES[name]().rule())
    with np.load(STORE) as stored:
        held = {k.removeprefix(f"{name}/") for k in stored if k.startswith(f"{name}/")}
        assert held == {*found, "keys"}
        for part, value in found.items():
            want = stored[f"{name}/{part}"]
            if part in EXACT:
                np.testing.assert_array_equal(value, want, err_msg=part)
            else:
                atol = 1e-12 * np.abs(want).max(initial=0)
                np.testing.assert_allclose(value, want, rtol=1e-12, atol=atol, err_msg=part)


def write():
    """Store the digests of every case, from the planner of this tree."""
    out: dict[str, np.ndarray] = {}
    for name, case in CASES.items():
        found = case()
        out[f"{name}/keys"] = np.array(keys(found))
        out |= {f"{name}/{part}": value for part, value in parts(found.rule()).items()}
    np.savez_compressed(STORE, allow_pickle=False, **out)


if __name__ == "__main__":
    write()
```

- [ ] **Step 4: Run them without the store to see them fail**

Run: `$P2 uv run pytest tests/test_plan_digests.py -q 2>&1 | tail -2`
Expected (estimate): `14 failed, 2 deselected`, each with `FileNotFoundError` for `tests/data/plan_digests.npz`.

- [ ] **Step 5: Write the store from the Python planner of this tree**

Run:
```bash
OPENCONV_CACHE_DIR=$(mktemp -d -p "$WS") $P2 uv run python tests/test_plan_digests.py
uv run --no-sync python -c "import numpy as np; s = np.load('tests/data/plan_digests.npz'); print(len(s.files), str(s['abel/keys'])[:12])"
```
Expected: the first command takes about 41 s and prints nothing; then `104 7a33493f48f6`.

- [ ] **Step 6: Run the digest tests, default and slow**

Run:
```bash
$P2 uv run pytest tests/test_plan_digests.py -q 2>&1 | tail -1
$P2 uv run pytest tests/test_plan_digests.py -q -m "" 2>&1 | tail -1
```
Expected: `14 passed, 2 deselected` in about 8 s; `16 passed` in about 42 s.

- [ ] **Step 7: Describe the store in `tests/data/README.md`**

At the end of `tests/data/README.md`, add:
```markdown

## Plan digests

`plan_digests.npz` holds, for the eight plans of `tests/test_plan_digests.py`, the sha256 of their problem keys and the
parts of their rule: the corrections as a CSR matrix, the void and zero rows, and the points of T. It was written from
the Python planner at commit bafd0d4 with `uv run python tests/test_plan_digests.py`. The test compares the integer parts
bit for bit and the others within 1e-12. The compiled planner of M7 reproduces it; a change that alters plans on purpose
writes it again and says so in its commit.
```

- [ ] **Step 8: Write the plan hash plugin**

Create `tests/plan_hashes.py`:
```python
"""Plan hashes: PYTHONPATH=tests PLAN_HASHES=<dir> uv run pytest -p plan_hashes writes the sha256 of each plan, by test,
and each moment key the cache resolves; uv run python tests/plan_hashes.py <dir> <dir> compares two runs."""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openconv import trapezoid
from openconv.weights import cache

state = SimpleNamespace(id="collect", n=0)
patch = pytest.MonkeyPatch()


def digest(rule):
    h = hashlib.sha256()
    c, p = rule.corrections, rule.points
    parts = [c.data, c.indices, c.indptr, np.array(c.shape), np.array(rule.void, int), np.array(rule.zeros, int)]
    parts += [p.targets, p.sources, p.weights, *p.left_out, np.zeros(0) if p.scale is None else p.scale]
    for a in parts:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def pytest_configure():
    folder = Path(os.environ["PLAN_HASHES"])
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / os.environ.get("PYTEST_XDIST_WORKER", "main")
    rule, remember = trapezoid.Sites.rule, cache.remember

    def hashed(self):
        out = rule(self)
        with base.with_suffix(".jsonl").open("a") as f:
            f.write(json.dumps({"id": state.id, "n": state.n, "h": digest(out)}) + "\n")
        state.n += 1
        return out

    def logged(key, strings, origin):
        with base.with_suffix(".keys").open("a") as f:
            f.write(f"{key} {origin}\n")
        remember(key, strings, origin)

    patch.setattr(trapezoid.Sites, "rule", hashed)
    patch.setattr(cache, "remember", logged)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    state.id, state.n = item.nodeid, 0


def pytest_unconfigure():
    patch.undo()


def plans(folder):
    out = {}
    for path in Path(folder).glob("*.jsonl"):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            out[r["id"], r["n"]] = r["h"]
    return out


def keys(folder):
    found = {}
    for path in Path(folder).glob("*.keys"):
        for line in path.read_text().splitlines():
            key, origin = line.split()
            found.setdefault(key, set()).add(origin)
    return found


def compare(first, second):
    """The lines that compare two runs: plans by test and number, tests with other plan counts, and moment keys."""
    a, b = plans(first), plans(second)
    common = a.keys() & b.keys()
    differ = sorted(k for k in common if a[k] != b[k])
    lines = [f"plans: {len(a)} and {len(b)}, {len(common)} compared, {len(differ)} differ"]
    lines += [f"  differ: {test} plan {n}" for test, n in differ[:20]]
    count_a, count_b = ({t for t, _ in x} for x in (a, b))
    uneven = sorted(t for t in count_a & count_b if sum(k[0] == t for k in a) != sum(k[0] == t for k in b))
    lines.append(f"tests: {len(count_a)} and {len(count_b)}, {len(uneven)} with other plan counts")
    lines += [f"  count: {t}" for t in uneven[:10]]
    ka, kb = keys(first), keys(second)
    first_only, second_only = len(ka.keys() - kb), len(kb.keys() - ka)
    lines.append(f"moment keys: {len(ka)} and {len(kb)}, only first {first_only}, only second {second_only}")
    return lines


if __name__ == "__main__":
    sys.stdout.write("\n".join(compare(*sys.argv[1:3])) + "\n")
```

- [ ] **Step 9: Run the plugin twice on the digest tests and compare**

Run:
```bash
for run in a b; do
  rm -rf "$WS/hashes-$run"
  PYTHONPATH=tests PLAN_HASHES="$WS/hashes-$run" $P2 uv run pytest -q -p plan_hashes tests/test_plan_digests.py 2>&1 | tail -1
done
uv run --no-sync python tests/plan_hashes.py "$WS/hashes-a" "$WS/hashes-b"
```
Expected: `14 passed, 2 deselected` twice, then:
```text
plans: 6 and 6, 6 compared, 0 differ
tests: 6 and 6, 0 with other plan counts
moment keys: 568 and 568, only first 0, only second 0
```

- [ ] **Step 10: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add tests/test_plan_digests.py tests/plan_hashes.py tests/data/plan_digests.npz tests/data/README.md
git commit -q -m "test: store the plan digests of the Python planner"
git log --oneline -1
```
Expected: `All checks passed!` from ruff and ty, the hooks pass or skip, and the commit `test: store the plan digests of the Python planner`.

- [ ] **Step 11: Break the cache keys to see the digests catch it**

In `src/openconv/weights/problem.py`, change `FORMAT = 3` to `FORMAT = 4`.

Run: `$P2 uv run pytest tests/test_plan_digests.py -q -k problem_keys 2>&1 | tail -1`
Expected (estimate): `8 failed, 8 deselected`.

Run: `git restore src/openconv/weights/problem.py && git status --short`
Expected: no output.

---

### Task 2: The Cython build, and `Factor` and `merge` compiled

**Files:**
- Create: `setup.py`
- Create: `src/openconv/weights/_problem.pxd`
- Create: `src/openconv/weights/_problem.pyx`
- Modify: `pyproject.toml` (build requirements, uv cache keys)
- Modify: `.gitignore`, `MANIFEST.in`
- Modify: `src/openconv/weights/problem.py` (the switch to the compiled classes)
- Modify: `src/openconv/trapezoid.py`, `src/openconv/weights/kinds.py`, `src/openconv/weights/routes.py`, `src/openconv/weights/solve.py`, `src/openconv/weights/tables.py` (`copy.replace`)
- Modify: `tests/weights/test_problem.py` (28 tests), `tests/test_package.py` (1 test)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 5.2)

**Interfaces:**
- Consumes: Task 1's digest tests, `uv run pytest tests/test_plan_digests.py`; from `problem.py`: `exact(x) -> Fraction`, `tied(alpha) -> Fraction`, `MAX_LOGS = 10`, `TIE = 1e-9`; `openconv.checks.count(name, value, low, high) -> int`.
- Produces: the module `openconv.weights._problem` with `cdef class Factor` (attributes `alpha`, `at`, `unit`, `lift` as Fractions, `logs` as int, `odd` as bool; `Factor.of`, `moved`, `merged`, `canon`; the properties `trivial`, `singular`, `point`), `cpdef tuple merge(factors)` and `rebuild_factor(alpha, at, logs, odd, unit, lift) -> Factor`, all with the behavior of `problem.py:66-150` and `problem.py:304-311`. The pxd declares `q_t`, `q_add`, `q_neg`, `q_cmp`, `h_load`, `h_store` and the `Factor` struct for Task 3 and for M7b. The cdef helpers of the pyx that Task 3 uses: `shadow`, `compare`, `equal`, `text`, `fraction`, `as_factor`, `is_trivial`, `lifted`, `product_of`, `of_parts`. In `problem.py`, the switch at its end, which Task 3 extends.

**Decisions.**
- One module, `weights/_problem.pyx`, with a pxd, so that the compiled output path of M7b cimports the classes and the C rationals.
- Shadows: each Fraction field keeps a `q_t` in lowest terms. Sums and comparisons run in `__int128` and reduce by the gcd; a sum whose numerator or denominator leaves int64 gets `d = 0`, and the Fraction computes it. `shadow()` takes a Fraction or an int (not a bool) and gives `d = 0` for anything else and for `-2**63`, so that negation stays in range.
- `tied` on the C path: a double quotient where numerator and denominator lie below `2**53`, which is correctly rounded, as `float(Fraction)` is; else `float(x)`. `nearbyint` rounds half to even, as `round` does. `TIE` and `MAX_LOGS` come from `problem.py`.
- The hash is that of the tuple of fields, cached in a `Py_hash_t` read and written with relaxed atomics, 0 meaning not computed yet: a hash of 0 is computed again each time, which is correct.
- Types: `def` methods type their `Factor` arguments with `not None`; `merge` is `cpdef`, where `not None` is not allowed, so it checks each item with `as_factor`, which raises `TypeError("expected a Factor, got str")`. Errors of the reference that are `AttributeError` can become `TypeError`.
- Pickle through `__reduce__` and `rebuild_factor`, which calls the constructor; `copy.replace` through `__replace__`, which calls the constructor with the fields and the changes, so that the checks run again, as `dataclasses.replace` did. The five modules that called `dataclasses.replace` on factors and problems call `copy.replace`, which works on their dataclasses too.
- No fallback when the extension is missing: the import fails. Pure mode is only `OPENCONV_PURE=1`.
- No `__dict__` on the compiled classes: `diagnostics.held` and `tests/test_fmm.py` walk `__dict__` for arrays, and problems hold none.
- Import order: `_problem` imports from `problem.py`, whose last statement imports `_problem`; every name it takes is defined by then. Import `_problem` only through `problem.py`.
- ty reads the classes of `problem.py`, since the switch sits under `not TYPE_CHECKING`.
- The tests of Step 1 pass on the reference but one: they pin what the port keeps. The failing one says that the compiled classes are in use.

- [ ] **Step 1: Write the tests**

In `tests/test_package.py`, replace:
```python
import inspect
import re
import sys
from pathlib import Path

import pytest

import openconv
```
with:
```python
import inspect
import os
import re
import sys
from pathlib import Path

import pytest

import openconv
from openconv.weights import problem
```

In `tests/test_package.py`, replace:
```python
def test_help_prints_the_default_eps_as_a_number():
```
with:
```python
def test_local_problems_are_compiled_unless_pure():
    module = "openconv.weights.problem" if os.environ.get("OPENCONV_PURE") == "1" else "openconv.weights._problem"
    assert {problem.Factor.__module__, problem.merge.__module__} == {module}


def test_help_prints_the_default_eps_as_a_number():
```

In `tests/weights/test_problem.py`, replace:
```python
from fractions import Fraction

import numpy as np
import pytest

from openconv.weights import Earlier, Factor, Problem, weights
```
with:
```python
import copy
import pickle
from fractions import Fraction

import numpy as np
import pytest

from openconv.weights import Earlier, Factor, Problem, weights
from openconv.weights.problem import merge
```

In `tests/weights/test_problem.py`, replace:
```python
STORED = Earlier.of(Problem(Factor(-HALF)), Fraction(-3), [0], 1)  # an earlier site with its own problem
```
with:
```python
STORED = Earlier.of(Problem(Factor(-HALF)), Fraction(-3), [0], 1)  # an earlier site with its own problem
WIDE = Fraction(1, 3 * 2**62)
COPIES = [
    pytest.param(lambda x: pickle.loads(pickle.dumps(x)), id="pickle"),  # noqa: S301
    pytest.param(copy.deepcopy, id="deepcopy"),
    pytest.param(copy.replace, id="replace"),
]
```

At the end of `tests/weights/test_problem.py`, add:
```python


@pytest.mark.parametrize(
    ("at", "shift", "want"),
    [
        (2**63 - 1, -1, 2**63),
        (-(2**63), 1, -(2**63) - 1),
        (-(2**63) + 1, 1, -(2**63)),
        (0, -(2**63), 2**63),
        (Fraction(1, 2**62), Fraction(1, 5), Fraction(1, 2**62) - Fraction(1, 5)),
    ],
)
def test_moved_keeps_exact_positions_past_int64(at, shift, want):
    moved = Factor(-HALF, at).moved(shift)
    assert moved == Factor(-HALF, want)
    assert hash(moved) == hash(Factor(-HALF, want))
    assert moved.canon() == Factor(-HALF, want).canon()


@pytest.mark.parametrize(
    ("a", "b", "want"),
    [
        (HALF + Fraction(1, 2**60), HALF, Fraction(1)),
        (HALF + Fraction(1, 2**40), HALF, Fraction(1)),
        (-0.3, -0.7, Fraction(-1)),
        (HALF + WIDE, HALF, Fraction(1)),
        (Fraction(1, 3) + WIDE, Fraction(1, 3), Fraction(3074457345618258603, 2**62)),
        (Fraction(1, 3), Fraction(1, 3), Fraction(2, 3)),
    ],
)
def test_merged_exponents_tie_to_integers_within_1e_9(a, b, want):
    assert Factor(a).merged(Factor(b)).alpha == want


@pytest.mark.parametrize("factor", [Factor(-HALF, Fraction(-13, 5), 2, unit=3), Factor(-HALF, 2**70, lift=WIDE)])
def test_factor_hash_is_that_of_its_fields(factor):
    assert hash(factor) == hash((factor.alpha, factor.at, factor.logs, factor.odd, factor.unit, factor.lift))


@pytest.mark.parametrize("field", ["alpha", "at", "logs", "odd", "unit", "lift"])
def test_factor_is_read_only(field):
    with pytest.raises(AttributeError):
        setattr(Factor(0), field, Fraction(1))


def test_factors_compare_by_value():
    assert Factor(0.5, 2) == Factor(HALF, Fraction(2))
    assert Factor(HALF, 2) != Factor(HALF, 3)
    assert Factor(HALF) != HALF
    assert Factor(-HALF, WIDE) == Factor(-HALF, 2 * WIDE / 2)
    assert Factor(-HALF, WIDE) != Factor(-HALF, WIDE + Fraction(1, 2**63))


@pytest.mark.parametrize("copied", COPIES)
def test_factor_survives_pickle_copy_and_replace(copied):
    factor = Factor(-HALF, WIDE, 2, unit=3)
    found = copied(factor)
    assert found == factor
    assert hash(found) == hash(factor)
    assert found.canon() == factor.canon()


def test_replace_checks_the_new_fields():
    factor = Factor(-HALF, 1, 2, unit=3)
    with pytest.raises(ValueError, match="the unit of a log must be positive"):
        copy.replace(factor, unit=Fraction(0))
    assert copy.replace(factor, logs=0).unit == 1


@pytest.mark.parametrize("bad", [None, HALF, "0"])
def test_merge_and_merged_reject_what_is_not_a_factor(bad):
    with pytest.raises((TypeError, AttributeError)):
        merge([Factor(0), bad])
    with pytest.raises((TypeError, AttributeError)):
        merge([bad])
    with pytest.raises((TypeError, AttributeError)):
        Factor(0).merged(bad)


def test_factor_repr_names_its_fields():
    assert repr(Factor(-HALF, 1, 2, unit=3)) == (
        "Factor(alpha=Fraction(-1, 2), at=Fraction(1, 1), logs=2, odd=False, unit=Fraction(3, 1), lift=Fraction(0, 1))"
    )
```

- [ ] **Step 2: Run them to see the one that fails**

Run: `$P2 uv run pytest tests/weights/test_problem.py tests/test_package.py::test_local_problems_are_compiled_unless_pure -q 2>&1 | tail -3`
Expected: `1 failed, 110 passed`; the failure is `test_local_problems_are_compiled_unless_pure`, with `{'openconv.weights.problem'} == {'openconv.weights._problem'}`.

- [ ] **Step 3: Bring back the Cython build**

Create `setup.py`:
```python
"""Build the Cython extension modules; everything else lives in pyproject.toml."""

from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup

SRC = Path("src")
COMPILER_DIRECTIVES = {"binding": True, "freethreading_compatible": True, "language_level": "3"}

extensions = [
    Extension(pyx.relative_to(SRC).with_suffix("").as_posix().replace("/", "."), [str(pyx)], extra_compile_args=["-O3"])
    for pyx in sorted((SRC / "openconv").rglob("*.pyx"))
]

setup(ext_modules=cythonize(extensions, compiler_directives=COMPILER_DIRECTIVES))
```

In `pyproject.toml`, replace:
```toml
requires = ["setuptools>=77"]
```
with:
```toml
requires = ["cython>=3.1", "setuptools>=77"]
```

In `pyproject.toml`, replace:
```toml
[tool.uv]
default-groups = ["crosscheck", "dev", "docs", "examples"]
```
with:
```toml
[tool.uv]
cache-keys = [{ file = "pyproject.toml" }, { file = "setup.py" }, { file = "src/**/*.pxd" }, { file = "src/**/*.pyx" }]
default-groups = ["crosscheck", "dev", "docs", "examples"]
```

In `.gitignore`, replace:
```text
dist/
```
with:
```text
dist/
src/openconv/**/*.c
src/openconv/**/*.so
```

In `MANIFEST.in`, replace:
```text
recursive-include src/openconv *.npz py.typed
recursive-include tests *.py *.npy *.md
```
with:
```text
recursive-include src/openconv *.npz *.pxd *.pyx py.typed
recursive-include tests *.py *.npy *.npz *.md
```

- [ ] **Step 4: Write the pxd**

Create `src/openconv/weights/_problem.pxd`:
```cython
from libc.stdint cimport int64_t

cdef extern from *:
    """
    #include <stdint.h>
    /* n/d in lowest terms with d > 0; d == 0 marks a value past int64, which the Fraction holds. */
    typedef struct { int64_t n; int64_t d; } q_t;
    #define Q_MAX ((__int128)INT64_MAX)
    static inline __int128 q_gcd(__int128 a, __int128 b) {
        if (a < 0) a = -a;
        while (b) { __int128 t = a % b; a = b; b = t; }
        return a;
    }
    static inline q_t q_norm(__int128 n, __int128 d) {  /* d > 0 */
        q_t out = {0, 0};
        __int128 g = q_gcd(n, d);
        if (g > 1) { n /= g; d /= g; }
        if (n > Q_MAX || n < -Q_MAX || d > Q_MAX) return out;
        out.n = (int64_t)n; out.d = (int64_t)d;
        return out;
    }
    static inline q_t q_add(q_t a, q_t b) {
        q_t bad = {0, 0};
        if (!a.d || !b.d) return bad;
        if (a.d == b.d) return q_norm((__int128)a.n + b.n, a.d);
        return q_norm((__int128)a.n * b.d + (__int128)b.n * a.d, (__int128)a.d * b.d);
    }
    static inline q_t q_neg(q_t a) { a.n = -a.n; return a; }  /* n is never INT64_MIN */
    static inline int q_cmp(q_t a, q_t b) {  /* a.d and b.d nonzero */
        __int128 l = (__int128)a.n * b.d, r = (__int128)b.n * a.d;
        return (l > r) - (l < r);
    }
    static inline Py_hash_t h_load(Py_hash_t *p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
    static inline void h_store(Py_hash_t *p, Py_hash_t h) { __atomic_store_n(p, h, __ATOMIC_RELAXED); }
    """
    ctypedef struct q_t:
        int64_t n
        int64_t d
    q_t q_add(q_t a, q_t b) noexcept nogil
    q_t q_neg(q_t a) noexcept nogil
    int q_cmp(q_t a, q_t b) noexcept nogil
    Py_hash_t h_load(Py_hash_t *p) noexcept nogil
    void h_store(Py_hash_t *p, Py_hash_t h) noexcept nogil


cdef class Factor:
    cdef readonly object alpha, at, unit, lift
    cdef readonly int logs
    cdef readonly bint odd
    cdef q_t qa, qat, qu, ql
    cdef Py_hash_t hashed  # 0 until hashed
```

- [ ] **Step 5: Write `Factor` and `merge` in the pyx**

Create `src/openconv/weights/_problem.pyx`. Each member does what the member of the same name in `problem.py` does (lines 66 to 150 and 304 to 311), on the shadows where both are there. The helpers and the arithmetic, which the tests do not determine:
```cython
"""The local problems of problem.py as extension types: each exact number keeps an int64 ratio beside its Fraction."""

from cpython.long cimport PyLong_AsLongLongAndOverflow
from libc.math cimport fabs, nearbyint
from libc.stdint cimport INT64_MIN

from fractions import Fraction

from openconv.checks import count
from openconv.weights.problem import MAX_LOGS, TIE, exact, tied

cdef int max_logs = MAX_LOGS
cdef double tie = TIE
cdef long long EXACT = 9007199254740992  # 2**53: a double holds every integer below it
cdef object from_coprime = getattr(Fraction, "_from_coprime_ints", None)
cdef object ONE = Fraction(1)
cdef q_t Q_ONE = q_t(1, 1)
cdef q_t Q_BAD = q_t(0, 0)


cdef inline object fraction(q_t q):
    return from_coprime(q.n, q.d) if from_coprime is not None else Fraction(q.n, q.d)


cdef inline q_t shadow(object x):
    """The ratio of a Fraction or an int; d = 0 past int64, at INT64_MIN and for other types."""
    cdef int over = 0
    cdef long long n, d = 1
    if type(x) is Fraction:
        n = PyLong_AsLongLongAndOverflow(x._numerator, &over)
        if not over:
            d = PyLong_AsLongLongAndOverflow(x._denominator, &over)
    elif type(x) is int:
        n = PyLong_AsLongLongAndOverflow(x, &over)
    else:
        return Q_BAD
    if over or n == INT64_MIN:
        return Q_BAD
    return q_t(n, d)


cdef inline int compare(q_t a, object ao, q_t b, object bo) except? -2:
    if a.d and b.d:
        return q_cmp(a, b)
    return (ao > bo) - (ao < bo)


cdef inline bint equal(q_t a, object ao, q_t b, object bo) except -1:
    if a.d and b.d:
        return a.n == b.n and a.d == b.d
    return ao == bo


cdef object tied_q(q_t q, object x):
    """tied() of problem.py on the sum x, whose ratio is q."""
    cdef double v, r
    if q.d == 1:
        return x
    if q.d and -EXACT < q.n < EXACT and q.d < EXACT:
        v = <double>q.n / <double>q.d
    elif x.denominator == 1:
        return x
    else:
        v = float(x)
    r = nearbyint(v)
    return Fraction(int(r)) if fabs(v - r) <= tie else x


cdef inline str text(q_t q, object x):
    """str() of the Fraction x, from its ratio where it has one."""
    if not q.d:
        return str(x)
    return str(q.n) if q.d == 1 else f"{q.n}/{q.d}"


cdef inline Factor as_factor(object x):
    if type(x) is not Factor:
        raise TypeError(f"expected a Factor, got {type(x).__name__}")
    return <Factor>x


cdef inline bint is_trivial(Factor f) except -1:
    return f.logs == 0 and not f.odd and (f.qa.n == 0 if f.qa.d else f.alpha == 0)


cdef inline bint lifted(Factor f) except -1:
    return f.ql.n != 0 if f.ql.d else bool(f.lift)


cdef int fill(Factor f, object alpha, object at, int logs, bint odd, object unit, object lift) except -1:
    f.alpha, f.at, f.unit, f.lift, f.logs, f.odd = alpha, at, unit, lift, logs, odd
    f.qa, f.qat, f.ql = shadow(alpha), shadow(at), shadow(lift)
    f.qu = Q_ONE if unit is ONE else shadow(unit)
    return 0


cdef Factor of_parts(object alpha, object at, object logs, bint odd, object unit, object lift):
    """Factor.of: the fields as given, through __init__ where they fail its checks."""
    if not 0 <= logs <= max_logs or (odd and lift):
        return Factor(alpha, at, logs, odd=odd, unit=unit, lift=lift)
    cdef Factor f = Factor.__new__(Factor)
    fill(f, alpha, at, logs, odd, unit if logs else ONE, lift)
    return f


cdef Factor product_of(Factor a, Factor b):
    """Factor.merged of problem.py."""
    if a.logs and b.logs and not equal(a.qu, a.unit, b.qu, b.unit):
        raise ValueError(f"logs with the units {a.unit} and {b.unit} at one point do not merge")
    cdef q_t q = q_add(a.qa, b.qa)
    alpha = tied_q(q, fraction(q) if q.d else a.alpha + b.alpha)
    return of_parts(alpha, a.at, a.logs + b.logs, a.odd != b.odd, a.unit if a.logs else b.unit, a.lift)


cdef inline int point_cmp(Factor a, Factor b) except? -2:
    cdef int c = compare(a.qat, a.at, b.qat, b.at)
    return c if c else compare(a.ql, a.lift, b.ql, b.lift)


def rebuild_factor(alpha, at, logs, odd, unit, lift):
    return Factor(alpha, at, logs, odd=odd, unit=unit, lift=lift)
```

Then `cdef class Factor` with these members, each as in `problem.py`:
- `__init__(self, alpha, at=0, logs=0, *, odd=False, unit=1, lift=0)`: the conversions and the two `ValueError`s of `problem.py:90-100`, in that order, then `fill(self, alpha, at, logs, bool(odd), unit if logs else ONE, lift)`; `logs` through `count("logs", logs, 0, max_logs)`.
- `of(cls, alpha, at, logs, *, odd, unit, lift)` as a classmethod: `return of_parts(alpha, at, logs, odd, unit, lift)`; `logs` stays untyped, so `10**400` reaches the `ValueError` of `count`.
- `__hash__`: `h_load(&self.hashed)`; where 0, the hash of `(alpha, at, logs, odd, unit, lift)`, stored with `h_store`.
- `__eq__(self, other)`: `NotImplemented` unless `type(other) is Factor`, else `logs` and `odd` equal and `equal()` on the four shadows with their fields.
- `__repr__`: `f"Factor(alpha={self.alpha!r}, at={self.at!r}, logs={self.logs!r}, odd={self.odd!r}, unit={self.unit!r}, lift={self.lift!r})"`.
- `__reduce__`: `(rebuild_factor, (self.alpha, self.at, self.logs, self.odd, self.unit, self.lift))`.
- `__replace__(self, **changes)`: `Factor(**({"alpha": self.alpha, "at": self.at, "logs": self.logs, "odd": self.odd, "unit": self.unit, "lift": self.lift} | changes))`.
- The properties `trivial` (`is_trivial(self)`), `singular` (`not lifted(self)` and the rest of `problem.py:128` with `compare(self.qa, self.alpha, ...)` against zero) and `point` (`(self.at, self.lift)`).
- `moved(self, shift)`: `q = q_add(self.qat, q_neg(shadow(shift)))` where `shadow(shift).d` is not 0; `at = fraction(q)` where `q.d`, else `exact(self.at - shift)`; a new `Factor.__new__(Factor)` with the other fields and shadows copied and `qat` set to `q` or `shadow(at)`.
- `merged(self, Factor other not None)`: `return product_of(self, other)`.
- `canon(self)`: `problem.py:146-150` with `text()` for each `str()`; the unit goes in where `not (self.qu.d == 1 and self.qu.n == 1)`, the lift where `lifted(self)`.

And `cpdef tuple merge(factors)`: `fs = [as_factor(x) for x in factors]`; with at most one item, the items that are not trivial; else group by `point_cmp(g, f) == 0` in order of first appearance, multiplying with `product_of`, sort the groups by `point_cmp` (insertion sort: they are few), and drop the trivial ones. Use another name than a typed local for the variable of a comprehension.

- [ ] **Step 6: Switch `problem.py` to the compiled classes, and the replace calls to `copy.replace`**

In `src/openconv/weights/problem.py`, replace:
```python
import operator
from dataclasses import dataclass
```
with:
```python
import operator
import os
from dataclasses import dataclass
```

At the end of `src/openconv/weights/problem.py`, after `put_logs`, add:
```python


if not TYPE_CHECKING and os.environ.get("OPENCONV_PURE") != "1":  # the compiled classes; those above are the reference
    from openconv.weights._problem import Factor, merge
```

In `src/openconv/trapezoid.py` and `src/openconv/weights/solve.py`, replace:
```python
from dataclasses import dataclass, replace
```
with:
```python
from copy import replace
from dataclasses import dataclass
```

In `src/openconv/weights/kinds.py`, `src/openconv/weights/routes.py` and `src/openconv/weights/tables.py`, replace:
```python
from dataclasses import replace
```
with:
```python
from copy import replace
```

- [ ] **Step 7: Build, and look at the warnings of Cython**

Run:
```bash
uv sync 2>&1 | tail -1
ls src/openconv/weights/*.so
uv run --no-sync --with cython==3.3.0 cython -X binding=True -X freethreading_compatible=True -X language_level=3 -o "$WS/_problem.c" src/openconv/weights/_problem.pyx
```
Expected (estimate): ` ~ openconv==0.1.0.dev0 (from file:///home/ohaas/phd/openConv)`; `src/openconv/weights/_problem.cpython-314-x86_64-linux-gnu.so`; no output from `cython`. A warning there is a finding to fix before Step 8.

- [ ] **Step 8: Run the tests in both modes**

Run:
```bash
$P2 uv run pytest tests/weights/test_problem.py tests/test_package.py::test_local_problems_are_compiled_unless_pure -q 2>&1 | tail -1
OPENCONV_PURE=1 $P2 uv run pytest tests/weights/test_problem.py tests/test_package.py::test_local_problems_are_compiled_unless_pure -q 2>&1 | tail -1
```
Expected (estimate): `111 passed` twice.

- [ ] **Step 9: Run the plan digests in both modes**

Run:
```bash
$P2 uv run pytest tests/test_plan_digests.py -q -m "" 2>&1 | tail -1
OPENCONV_PURE=1 $P2 uv run pytest tests/test_plan_digests.py -q -m "" 2>&1 | tail -1
```
Expected (estimate): `16 passed` twice, in about 40 s each.

- [ ] **Step 10: Write the module layout and the planning paragraph into Section 5.2 of the spec**

In the spec, replace:
```text
  weights/         linear solves, moments (routes), mixed families, cache, shipped tables
```
with:
```text
  weights/         local problems (problem.py, compiled in _problem.pyx), linear solves, moments (routes),
                   mixed families, cache, shipped tables
```

In the spec, replace:
```markdown
Planning is Python. Kernels are vectorized callables evaluated on whole arrays, and only at plan time, so a NumPy kernel stays within a small factor of a Cython one. The FMM is NumPy too (Section 11). Built-in kernels and the FMM move to Cython only where a benchmark shows it matters, most likely in the FMM setup.
```
with:
```markdown
Planning was Python up to M6. Kernels are vectorized callables evaluated on whole arrays, and only at plan time, so a NumPy kernel stays within a small factor of a Cython one. The analysis of the sites, which turns the factors of a grid into the local problems of its sites (Section 9.1), is 95 % of a plan whose moments are cached: 0.58 s at $n = 2000$ and 2.96 s at $n = 10^4$ for the Abel transform of order 6 on a Uniform grid, at `bafd0d4`. M7 moves it to Cython on C data: exact numbers as int64 ratios with 128-bit sums, and the Fraction where a ratio leaves int64. M7a compiles the local problems in `weights/_problem.pyx` with the API, hashes and cache keys of M6; `problem.py` stays as the reference, which `OPENCONV_PURE=1` selects, and the digests of eight plans in `tests/data/plan_digests.npz` gate each part of M7. The FMM is NumPy (Section 11). Built-in kernels and the FMM move to Cython only where a benchmark shows it matters, most likely in the FMM setup.
```

- [ ] **Step 11: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add setup.py pyproject.toml .gitignore MANIFEST.in src/openconv/weights/_problem.pxd src/openconv/weights/_problem.pyx src/openconv/weights/problem.py src/openconv/trapezoid.py src/openconv/weights/kinds.py src/openconv/weights/routes.py src/openconv/weights/solve.py src/openconv/weights/tables.py tests/weights/test_problem.py tests/test_package.py docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "build: bring back Cython, and compile Factor and merge on int64 ratios"
git log --oneline -1
git status --short
```
Expected: `All checks passed!` from ruff and ty, the hooks pass (taplo leaves `pyproject.toml` as written), the commit, and no output from `git status`.

- [ ] **Step 12: Two breaks**

In `src/openconv/weights/_problem.pyx`, change `if over or n == INT64_MIN:` to `if over:`.

Run: `$P2 uv run pytest tests/weights/test_problem.py -q -k past_int64 2>&1 | tail -1`
Expected (estimate): `1 failed, 4 passed`, the case `0--9223372036854775808-9223372036854775808`. Run `git restore src/openconv/weights/_problem.pyx`.

In `src/openconv/weights/_problem.pyx`, in `tied_q`, change `if q.d == 1:` to `if q.d == 1 or not q.d:`.

Run: `$P2 uv run pytest tests/weights/test_problem.py -q -k tie_to_integers 2>&1 | tail -1`
Expected (estimate): `1 failed, 5 passed`, the case with `HALF + WIDE`. Run `git restore src/openconv/weights/_problem.pyx && git status --short`; expect no output, then `uv sync 2>&1 | tail -1` to build the committed module again.

---

### Task 3: `Earlier`, `Problem` and the checks compiled

**Files:**
- Modify: `src/openconv/weights/_problem.pxd`, `src/openconv/weights/_problem.pyx`
- Modify: `src/openconv/weights/problem.py` (the switch)
- Modify: `tests/weights/test_problem.py` (27 tests), `tests/test_package.py` (the compiled names)

**Interfaces:**
- Consumes: Task 2's `Factor`, `merge`, `as_factor`, `is_trivial`, `lifted`, `product_of`, `compare`, `shadow`; from `problem.py`: `RULE`, `FORMAT`, `exact`, `canonical_sides`, `sign`, `summed`, `quotient`, `put_logs`, which stay Python and reach the compiled classes through the globals of `problem.py`.
- Produces: `cdef class Earlier` and `cdef class Problem` with the fields, methods and properties of `problem.py:160-274` and `problem.py:327-501`; `cpdef check_convergent(factor, sides)`, `cpdef tuple check_families(factors)` and `cpdef tuple check_lifted(factors)` as in `problem.py:153-157` and `277-288`; `rebuild_earlier(...)` and `rebuild_problem(...)` for pickle. The switch of `problem.py` imports all seven names.

**Decisions.**
- The pxd declares the fields as typed attributes, so the output path of M7b reads them as C fields. `k` and `extra` are `Py_ssize_t`: a `k` that is not an integer raises `TypeError` where the reference stored it (no caller passes one).
- `kind` is computed in `__init__`, as the reference computes it there, and stored. `whole`, `product`, `logged` and `key` are lazy: a getter reads the cache in a critical section; where it is `None` it computes outside the section, stores in a second section where the cache is still `None`, and returns the stored object. So threads that read first get the same object, and no section nests, since the computation reads other caches.
- Every argument where a `Factor`, an `Earlier` or a `Problem` goes is checked: `Factor factor not None` and `Problem problem=None` in `def` signatures, `as_factor` in `cpdef` functions and for `Problem`'s optional `factor`, and `type(e) is Earlier` for each earlier site, else `TypeError(f"expected an Earlier, got {type(e).__name__}")`.
- `__eq__` compares the tuples of fields and returns `NotImplemented` for another type; `__hash__` is the hash of that tuple, not cached, as the dataclasses hash. The reprs are those of the dataclasses. `__reduce__` passes the fields to `rebuild_earlier` and `rebuild_problem`, which call the constructors; the constructors give the same object again from its own fields. `__replace__` calls the constructor with the fields and the changes, so the checks run again.
- No `@cython.final`: the `type() is` checks reject subclasses, and nothing subclasses these classes.
- Inside `Problem`, `range` is a property; methods that loop use `enumerate` or `for x in`, so no name in a method body reads like the builtin `range`.

- [ ] **Step 1: Write the tests**

In `tests/test_package.py`, replace:
```python
    assert {problem.Factor.__module__, problem.merge.__module__} == {module}
```
with:
```python
    names = ("Earlier", "Factor", "Problem", "check_convergent", "check_families", "check_lifted", "merge")
    assert {getattr(problem, name).__module__ for name in names} == {module}
```

In `tests/weights/test_problem.py`, replace:
```python
import copy
import pickle
from fractions import Fraction
```
with:
```python
import copy
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
```
and replace:
```python
from openconv.weights.problem import merge
```
with:
```python
from openconv.weights.problem import check_convergent, check_families, check_lifted, merge
```

At the end of `tests/weights/test_problem.py`, add:
```python


def fresh():
    return [
        Problem(Factor(HALF), 0, (1, -1), earlier=EARLIER, lifted=LIFTED),
        Problem(Factor(0), 0, (-1,), earlier=GUARD, outside=GUARD[0].outside),
        Problem(Factor(0), 0, (-1,), earlier=(STORED,)),
    ]


@pytest.mark.parametrize("copied", COPIES)
@pytest.mark.parametrize("item", [STORED, GUARD[0], *fresh()[:2]], ids=["stored", "guard", "later", "boundary"])
def test_problems_survive_pickle_copy_and_replace(item, copied):
    found = copied(item)
    assert found == item
    assert hash(found) == hash(item)
    assert found.canon() == item.canon()


@pytest.mark.parametrize(
    ("item", "changes", "message"),
    [
        (Problem(Factor(-HALF)), {"theta": Fraction(1)}, "theta must lie in"),
        (STORED, {"carried": True}, "a carried earlier site takes neither"),
    ],
)
def test_replace_runs_the_checks_again(item, changes, message):
    with pytest.raises(ValueError, match=message):
        copy.replace(item, **changes)


@pytest.mark.parametrize(
    ("build", "bad"),
    [
        pytest.param(Problem, "0", id="problem-factor"),
        pytest.param(lambda bad: Problem(earlier=[bad]), None, id="problem-earlier"),
        pytest.param(lambda bad: Problem(outside=[bad]), None, id="problem-outside"),
        pytest.param(lambda bad: Problem(lifted=[bad]), None, id="problem-lifted"),
        pytest.param(lambda bad: Problem(Factor(-HALF), family=bad), HALF, id="problem-family"),
        pytest.param(lambda bad: Earlier(bad, (1,), [0]), None, id="earlier-factor"),
        pytest.param(lambda bad: Earlier(Factor(0, -3), (1,), [0], outside=[bad]), None, id="earlier-outside"),
        pytest.param(lambda bad: Earlier(Factor(0, -3), (1,), [0], problem=bad), Factor(0), id="earlier-problem"),
        pytest.param(lambda bad: check_convergent(bad, (1,)), None, id="check-convergent"),
        pytest.param(lambda bad: check_families([bad]), None, id="check-families"),
        pytest.param(lambda bad: check_lifted([bad]), "0", id="check-lifted"),
    ],
)
def test_wrong_types_raise_and_never_crash(build, bad):
    with pytest.raises((TypeError, AttributeError)):
        build(bad)


def test_earlier_and_problem_reprs_name_their_fields():
    e, p = Earlier(Factor(0, -3), (1,), [0]), Problem(Factor(-HALF))
    assert repr(e) == (
        f"Earlier(factor={e.factor!r}, sides=(1,), stencil=(0,), k=1, lifted=(), outside=(), families=(), "
        "settled=(), extra=0, problem=None, carried=False)"
    )
    assert repr(p) == (
        f"Problem(factor={p.factor!r}, theta=Fraction(0, 1), sides=(1, -1), earlier=(), outside=(), lifted=(), "
        "family=None)"
    )


def read_all(problems, barrier):
    barrier.wait()
    return [(p.key, p.whole, p.product, p.logged) for p in problems]


def test_first_reads_from_threads_agree_with_one_thread():
    want = read_all(fresh(), threading.Barrier(1))
    with ThreadPoolExecutor(8) as pool:
        for _ in range(20):
            problems, barrier = fresh(), threading.Barrier(8)
            found = [f.result() for f in [pool.submit(read_all, problems, barrier) for _ in range(8)]]
            assert found == [want] * 8
            assert all(reads[i][1] is p.whole for reads in found for i, p in enumerate(problems))
```

- [ ] **Step 2: Run them to see the one that fails**

Run: `$P2 uv run pytest tests/weights/test_problem.py tests/test_package.py::test_local_problems_are_compiled_unless_pure -q 2>&1 | tail -3`
Expected (estimate): `1 failed, 137 passed`; the failure is the compiled-module test, whose set holds both module names. In pure mode all 138 pass (checked on the reference before this plan).

- [ ] **Step 3: Declare the classes in the pxd**

At the end of `src/openconv/weights/_problem.pxd`, add:
```cython


cdef class Problem


cdef class Earlier:
    cdef readonly Factor factor
    cdef readonly tuple sides, stencil, lifted, outside, families, settled
    cdef readonly Py_ssize_t k, extra
    cdef readonly Problem problem
    cdef readonly bint carried


cdef class Problem:
    cdef readonly Factor factor, family
    cdef readonly object theta
    cdef readonly tuple sides, earlier, outside, lifted
    cdef readonly str kind
    cdef tuple whole_, product_, logged_
    cdef str key_
    cdef tuple whole_get(self)
    cdef tuple product_get(self)
    cdef tuple logged_get(self)
    cdef str key_get(self)


cpdef check_convergent(factor, sides)
cpdef tuple check_families(factors)
cpdef tuple check_lifted(factors)
cpdef tuple merge(factors)
```

- [ ] **Step 4: Write the checks, `Earlier` and `Problem` in the pyx**

Add `cimport cython` and `import functools`, `import hashlib`, `import operator` to the pyx, and take `FORMAT`, `RULE`, `canonical_sides`, `put_logs`, `quotient`, `sign` and `summed` from `problem.py` beside the names of Task 2.

The checks, as in `problem.py`:
- `cpdef check_convergent(factor, sides)`: `f = as_factor(factor)`; returns where `lifted(f)`, where `compare(f.qa, f.alpha, Q_MINUS_ONE, MINUS_ONE) > 0`, or where it is 0 and `f.odd` and `len(sides) == 2`; else the `ValueError` of `problem.py:157`. Add the module constants `MINUS_ONE = Fraction(-1)` and `Q_MINUS_ONE = q_t(-1, 1)`.
- `cpdef tuple check_families(factors)` and `cpdef tuple check_lifted(factors)`: `as_factor` on each item, then `problem.py:279-281` and `286-288`.

`Earlier`, from `problem.py:160-274`:
- `def __init__(self, Factor factor not None, sides, stencil, k=0, *, lifted=(), outside=(), families=(), settled=(), extra=0, Problem problem=None, carried=False)`: the checks and assignments of `problem.py:193-218` in their order.
- `of` (a classmethod with `Problem problem not None`), `moved` and `canon` as in `problem.py:220-274`.
- `__eq__`, `__hash__`, `__repr__`, `__reduce__` and `__replace__` over the fields `factor, sides, stencil, k, lifted, outside, families, settled, extra, problem, carried`, in this order; `rebuild_earlier(factor, sides, stencil, k, lifted, outside, families, settled, extra, problem, carried)` calls the constructor with keywords.

`Problem`, from `problem.py:327-501`:
- `def __init__(self, factor=None, theta=0, sides=(1, -1), earlier=(), outside=(), *, lifted=(), Factor family=None)`: `own = Factor(0) if factor is None else as_factor(factor)`, then `problem.py:353-381` in order, with the type check of each earlier site where `tuple(earlier)` was, `product_of` where `merged` was, and `self.kind = self.compute_kind()` right before `if self.kind == "later"`. `compute_kind` is a `cdef str` method with the body of `problem.py:477-486`.
- `check_nodes`, `check_positions`, `families`, `with_family`, `range`, `rest`, `reduced` and `canon` as in `problem.py:383-497`; `whole`, `product`, `logged` and `key` as properties that return `self.whole_get()` and the others.
- `__eq__`, `__hash__`, `__repr__`, `__reduce__` and `__replace__` over the fields `factor, theta, sides, earlier, outside, lifted, family`, in this order; `rebuild_problem(factor, theta, sides, earlier, outside, lifted, family)` calls the constructor.

Each lazy getter follows this pattern, here for `whole` (`problem.py:441`); `product_get`, `logged_get` and `key_get` compute `problem.py:455`, `460-465` and `501`:
```cython
    cdef tuple whole_get(self):
        cdef tuple out
        with cython.critical_section(self):
            out = self.whole_
        if out is None:
            out = merge([self.factor, *self.lifted, *self.product_get()])
            with cython.critical_section(self):
                if self.whole_ is None:
                    self.whole_ = out
                out = self.whole_
        return out
```

In `src/openconv/weights/problem.py`, replace:
```python
    from openconv.weights._problem import Factor, merge
```
with:
```python
    from openconv.weights._problem import Earlier, Factor, Problem, check_convergent, check_families, check_lifted, merge
```

- [ ] **Step 5: Build, and look at the warnings of Cython**

Run:
```bash
uv sync 2>&1 | tail -1
uv run --no-sync --with cython==3.3.0 cython -X binding=True -X freethreading_compatible=True -X language_level=3 -o "$WS/_problem.c" src/openconv/weights/_problem.pyx
```
Expected (estimate): ` ~ openconv==0.1.0.dev0 (from file:///home/ohaas/phd/openConv)` and no output from `cython`: a warning such as "Python attribute access is not usefully protected" means a section that reads more than the cache.

- [ ] **Step 6: Run the tests and the digests in both modes**

Run:
```bash
for pure in 0 1; do
  OPENCONV_PURE=$pure $P2 uv run pytest tests/weights/test_problem.py tests/test_package.py::test_local_problems_are_compiled_unless_pure -q 2>&1 | tail -1
  OPENCONV_PURE=$pure $P2 uv run pytest tests/test_plan_digests.py -q -m "" 2>&1 | tail -1
done
```
Expected (estimate): `138 passed` and `16 passed`, twice.

- [ ] **Step 7: Run the default suite once on the compiled classes**

Run:
```bash
$P4 uv run pytest -n 3 -q > "$WS/suite-task3.txt" 2>&1; tail -1 "$WS/suite-task3.txt"
```
Expected (estimate): no failure, about 27 min; passed and skipped add up to 2001 (master's 1931, 14 digests, 55 in `test_problem.py`, 1 in `test_package.py`), and `391 deselected`. Write the counts into the ledger for Task 5. A failure here is a difference from the reference: find it with the reference beside the port, and do not change the test.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add src/openconv/weights/_problem.pxd src/openconv/weights/_problem.pyx src/openconv/weights/problem.py tests/weights/test_problem.py tests/test_package.py
git commit -q -m "perf(weights): compile Earlier, Problem and their checks"
git log --oneline -1
```
Expected: `All checks passed!` from ruff and ty, the hooks pass, and the commit.

- [ ] **Step 9: Break the canon**

In `Problem.canon` of `src/openconv/weights/_problem.pyx`, drop the line that appends the canons of `self.lifted`.

Run:
```bash
$P2 uv run pytest tests/weights/test_problem.py -q -k complex_points_merge 2>&1 | tail -1
$P2 uv run pytest tests/test_plan_digests.py -q -k "problem_keys and lorentzian" 2>&1 | tail -1
```
Expected (estimate): `1 failed` twice. Run `git restore src/openconv/weights/_problem.pyx && git status --short`; expect no output, then `uv sync 2>&1 | tail -1`.

---

### Task 4: Wheels for 3.14 and 3.14t, and CI

**Files:**
- Modify: `pyproject.toml` (`[tool.cibuildwheel]`)
- Modify: `tests/test_package.py` (the GIL test)
- Modify: `.github/workflows/ci.yml`, `.github/workflows/publish.yml`
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 11, 14 and 16)
- Modify: `docs/reference/changelog.md`, `README.md`, `docs/getting-started.md`

**Interfaces:**
- Consumes: the extension of Tasks 2 and 3; `tests/test_plan_digests.py`.
- Produces: the cibuildwheel configuration that the publish workflow runs; the CI jobs that Task 5 describes in the spec.

**Decisions.**
- cibuildwheel builds `cp314` and `cp314t` on manylinux x86_64 and macOS arm64 and tests each wheel installed alone with the tests of the package, the plan digests, the shipped moments and the local problems, the four files that need no data folder beyond `docs/` and the README.
- The free-threaded CI job installs the `dev` group alone and runs with `--no-sync`, since `uv run` would install the default groups.
- The publish workflow splits its build into a job per wheel platform and an sdist job. The sdist job tests a wheel that `uv build` makes from the sdist, as before, and uploads the sdist alone: that wheel is tagged `linux_x86_64`, which PyPI refuses.
- The GIL test runs on a free-threaded build only, so that an import that turns the GIL back on fails it.

- [ ] **Step 1: Write the GIL test**

In `tests/test_package.py`, replace:
```python
import re
import sys
from pathlib import Path
```
with:
```python
import re
import sys
import sysconfig
from pathlib import Path
```
and replace:
```python
def test_help_prints_the_default_eps_as_a_number():
```
with:
```python
@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="a build with the GIL")
def test_free_threaded_builds_keep_the_gil_off():
    assert not sys._is_gil_enabled()  # noqa: SLF001


def test_help_prints_the_default_eps_as_a_number():
```

- [ ] **Step 2: Run the new test and the local problems on 3.14t**

Run:
```bash
UV_PROJECT_ENVIRONMENT="$WS/venv314t" $P4 uv sync --locked --no-default-groups --group dev -p 3.14t 2>&1 | tail -1
UV_PROJECT_ENVIRONMENT="$WS/venv314t" $P4 uv run --no-sync python -c "import sys, sysconfig; print(sysconfig.get_config_var('Py_GIL_DISABLED'))"
UV_PROJECT_ENVIRONMENT="$WS/venv314t" $P4 uv run --no-sync pytest -n 4 -q tests/weights/test_problem.py tests/test_plan_digests.py tests/test_package.py 2>&1 | tail -1
$P2 uv run pytest -q tests/test_package.py -k gil 2>&1 | tail -1
```
Expected (estimate): ` ~ openconv==0.1.0.dev0 (from file:///home/ohaas/phd/openConv)`; `1`; `164 passed, 2 deselected` in a few minutes (137, 14 and 13); then `1 skipped, 12 deselected` on 3.14.

- [ ] **Step 3: Configure cibuildwheel**

In `pyproject.toml`, after the table `[tool.setuptools.package-data]`, add:
```toml

[tool.cibuildwheel]
build = ["cp314-*", "cp314t-*"]
skip = ["*-musllinux_*"]
test-command = "python -m pytest -q -p no:cacheprovider {project}/tests/test_package.py {project}/tests/test_plan_digests.py {project}/tests/weights/test_shipped.py {project}/tests/weights/test_problem.py"
test-requires = ["pytest==9.1.1"]

[tool.cibuildwheel.linux]
archs = ["x86_64"]

[tool.cibuildwheel.macos]
archs = ["arm64"]
```

Run: `uvx cibuildwheel==4.3.4 --print-build-identifiers --platform linux`
Expected:
```text
cp314-manylinux_x86_64
cp314t-manylinux_x86_64
```

- [ ] **Step 4: Build and test the Linux wheels in Docker**

Run `free -h` first: the containers take up to 6 GB. Then:
```bash
rm -rf "$WS/wheelhouse"
CIBW_CONTAINER_ENGINE="docker; create_args: --memory=6g --memory-swap=6g --cpuset-cpus=8-15,24-31" \
  timeout 3600 nice --adjustment=19 uvx cibuildwheel==4.3.4 --platform linux --output-dir "$WS/wheelhouse" > "$WS/cibw.txt" 2>&1
grep -E "passed|failed" "$WS/cibw.txt"; ls "$WS/wheelhouse"
```
Expected (estimate): about 10 min; `178 passed, 1 skipped, 3 deselected` for `cp314` and `179 passed, 3 deselected` for `cp314t`; the wheels `openconv-0.1.0.dev0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` and its `cp314t` twin, about 1.1 MB each (the tags can name other manylinux versions, as the spike's did).

- [ ] **Step 5: Build the sdist, and test a wheel made from it as the publish workflow does**

Run:
```bash
rm -rf dist sdist
uv build 2>&1 | tail -2
tar -tzf dist/openconv-0.1.0.dev0.tar.gz | grep -cE "/setup.py$|_problem\.pyx$|_problem\.pxd$|/plan_digests\.npz$|/plan_hashes\.py$"
uv run --isolated --no-project --with dist/*.whl --with pytest==9.1.1 python -m pytest -q tests/test_package.py tests/weights/test_shipped.py 2>&1 | tail -1
mkdir sdist && tar -xzf dist/*.tar.gz -C sdist --strip-components=1
(cd sdist && uv run --isolated --no-project --with ../dist/*.whl --with pytest==9.1.1 python -m pytest -q tests/test_data.py tests/weights/test_stored_tables.py 2>&1 | tail -1)
rm -rf dist sdist
```
Expected (estimate): `Successfully built dist/openconv-0.1.0.dev0.tar.gz` and `Successfully built dist/openconv-0.1.0.dev0-cp314-cp314-linux_x86_64.whl`; `5`; `27 passed, 1 skipped, 1 deselected`; then the counts of these two files on master.

- [ ] **Step 6: The CI workflow**

In `.github/workflows/ci.yml`, replace:
```yaml
      - run: uv sync --locked
      - run: uv run pytest -n auto
```
with:
```yaml
      - run: uv sync --locked
      - run: uv run pytest -n auto
      # The reference classes of problem.py against the plan digests, as the compiled ones above.
      - env:
          OPENCONV_PURE: "1"
        run: >-
          uv run pytest tests/weights/test_problem.py tests/test_plan_digests.py
          tests/test_package.py::test_local_problems_are_compiled_unless_pure

  test-free-threaded:
    runs-on: ubuntu-latest
    env:
      UV_PYTHON: "3.14t"
    steps:
      - uses: actions/checkout@v7
      - uses: astral-sh/setup-uv@v10.3.2
      - run: uv python install 3.14t
      # The dev group alone, so the job needs no 3.14t wheel beyond NumPy and SciPy; the cross-checks and examples skip.
      - run: uv sync --locked --no-default-groups --group dev
      - run: uv run --no-sync pytest -n auto
```

- [ ] **Step 7: The publish workflow**

In `.github/workflows/publish.yml`, replace the job `build` (from `  build:` to the end of its `upload-artifact` step) with:
```yaml
  wheels:
    needs: test
    runs-on: ${{ matrix.os }}
    strategy:
      matrix:
        os: [ubuntu-latest, macos-latest]
    steps:
      - uses: actions/checkout@v7
        with:
          ref: ${{ github.event.inputs.version && format('v{0}', github.event.inputs.version) || github.ref }}
      # Wheels for CPython 3.14 and 3.14t (pyproject.toml), each tested installed alone.
      - uses: pypa/cibuildwheel@v4.3.4
      - uses: actions/upload-artifact@v7
        with:
          name: wheels-${{ matrix.os }}
          path: ./wheelhouse/*.whl

  sdist:
    needs: test
    runs-on: ubuntu-latest
    env:
      UV_PYTHON: "3.14"
    steps:
      - uses: actions/checkout@v7
        with:
          ref: ${{ github.event.inputs.version && format('v{0}', github.event.inputs.version) || github.ref }}
      - uses: astral-sh/setup-uv@v10.3.2
      - run: uv python install 3.14
      # The sdist, and a wheel built from it for the tests below; only the sdist ships.
      - run: uv build
      - run: >-
          uv run --isolated --no-project --with dist/*.whl --with pytest==9.1.1
          python -m pytest tests/test_package.py tests/weights/test_shipped.py
      # The tests that read the tables in tests/data, run from the unpacked sdist on that wheel.
      - run: mkdir sdist && tar -xzf dist/*.tar.gz -C sdist --strip-components=1
      - working-directory: sdist
        run: >-
          uv run --isolated --no-project --with ../dist/*.whl --with pytest==9.1.1
          python -m pytest tests/test_data.py tests/weights/test_stored_tables.py
      - uses: actions/upload-artifact@v7
        with:
          name: sdist
          path: ./dist/*.tar.gz
```
and replace:
```yaml
  publish:
    needs: build
```
with:
```yaml
  publish:
    needs: [wheels, sdist]
```

Run: `uv run --no-sync pre-commit run check-yaml --files .github/workflows/ci.yml .github/workflows/publish.yml`
Expected: `check yaml...Passed`.

- [ ] **Step 8: Sections 11, 14 and 16 of the spec**

In the spec, replace:
```markdown
Cython can follow where a benchmark shows it matters, and so can a build for free-threaded Python (3.14t).
```
with:
```markdown
Cython can follow where a benchmark shows it matters. Since M7a the package builds for free-threaded Python (3.14t) too, and M7d plans the outputs of a plan in parallel there.
```

In the spec, replace:
```markdown
- tests on Python 3.14, the only version supported, on Ubuntu and macOS;
```
with:
```markdown
- tests on Python 3.14, the only version supported, on Ubuntu and macOS, with the tests of the local problems and the plan digests run again in pure mode (`OPENCONV_PURE=1`); and on the free-threaded build 3.14t on Ubuntu, with the `dev` group alone (M7a);
```

In the spec, replace:
```markdown
- in the publish workflow, the shipped moments computed afresh before the wheel is built, the tests of the package and of the shipped moments on the wheel installed alone, and the tests that read the tables in `tests/data`, run from the unpacked sdist on the wheel (M6d).
```
with:
```markdown
- in the publish workflow, the shipped moments computed afresh before the wheels are built; wheels for CPython 3.14 and 3.14t on Linux x86_64 and macOS arm64, built by cibuildwheel, which tests each one installed alone; and the sdist, with the tests of the package and of the shipped moments on a wheel built from it, and the tests that read the tables in `tests/data`, run from the unpacked sdist on that wheel (M6d, M7a).
```

In the spec, replace:
```markdown
- build: setuptools ($\ge 77$), the first version that reads the license as an expression. v1 has no compiled modules, so it ships one pure Python wheel, `py3-none-any`, for every platform, built by `uv build` without cibuildwheel, which stops on a pure wheel (M6d). A module that a benchmark moves to Cython (Section 5.2) brings back Cython ($\ge 3.1$), a `setup.py` and cibuildwheel;
```
with:
```markdown
- build: setuptools ($\ge 77$), the first version that reads the license as an expression, and Cython ($\ge 3.1$, the first with critical sections for free-threaded Python), through a `setup.py` that lists the extension modules (M7a). cibuildwheel builds the wheels for CPython 3.14 and 3.14t on manylinux x86_64 and macOS arm64; other platforms build from the sdist, which needs GCC or Clang for the 128-bit integers of the C rationals. MSVC lacks them, so Windows is not supported;
```

In the spec, replace:
```markdown
- `pyproject.toml` for uv, without a `setup.py`, since v1 compiles nothing (M6d);
- the workflows `ci`, `docs`, `publish` (one pure wheel and the sdist, M6d), `tag` and `dependabot-automerge`, plus the manual slow workflow.
```
with:
```markdown
- `pyproject.toml` for uv, with a `setup.py` for the extension modules only (M7a);
- the workflows `ci`, `docs`, `publish` (the wheels by cibuildwheel and the sdist, M7a), `tag` and `dependabot-automerge`, plus the manual slow workflow.
```

- [ ] **Step 9: The changelog, the README and the getting started page**

In `docs/reference/changelog.md`, replace:
```markdown
- Pure Python 3.14 on NumPy, SciPy, mpmath and platformdirs, built with setuptools as one wheel for every platform and
  an sdist that carries the tests, the examples and the documentation pages. The wheel ships the type hints of the
  package for type checkers (`py.typed`).
- pytest with pytest-xdist (tests marked `slow` are skipped by default; `-n 4` runs on 4 cores), ruff, ty and pre-
  commit; GitHub Actions CI on Linux and macOS, a workflow started by hand for the slow tests, and workflows that tag a
  release, publish it to PyPI and deploy the documentation with mike.
```
with:
```markdown
- Python 3.14 on NumPy, SciPy, mpmath and platformdirs, with the local problems of the planner compiled with Cython.
  Wheels for Python 3.14 and the free-threaded 3.14t on Linux x86_64 and macOS arm64, and an sdist that builds with
  GCC or Clang and carries the tests, the examples and the documentation pages. The wheels ship the type hints of the
  package for type checkers (`py.typed`).
- pytest with pytest-xdist (tests marked `slow` are skipped by default; `-n 4` runs on 4 cores), ruff, ty and pre-
  commit; GitHub Actions CI on Linux and macOS, with the free-threaded build on Linux, a workflow started by hand for
  the slow tests, and workflows that tag a release, build the wheels with cibuildwheel, publish them to PyPI and deploy
  the documentation with mike.
```

In `README.md` and in `docs/getting-started.md`, replace:
```markdown
openConv needs Python 3.14 on Linux or macOS. pip installs NumPy, SciPy, mpmath and platformdirs with it.
```
with:
```markdown
openConv needs Python 3.14 on Linux or macOS; the free-threaded build 3.14t works too. pip installs a wheel on Linux
x86_64 and macOS arm64, and elsewhere builds the package from the sdist, which needs GCC or Clang. It installs NumPy,
SciPy, mpmath and platformdirs with it.
```

Run:
```bash
grep -n '^## ' docs/reference/changelog.md
uv run mkdocs build --strict 2>&1 | tail -1
```
Expected: one `## Unreleased` header at most and no version twice, as before this step; `INFO    -  Documentation built in` and a time.

- [ ] **Step 10: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add pyproject.toml tests/test_package.py .github/workflows/ci.yml .github/workflows/publish.yml docs/superpowers/specs/2026-09-28-openconv-core-design.md docs/reference/changelog.md README.md docs/getting-started.md
git commit -q -m "ci: build wheels for Python 3.14 and 3.14t with cibuildwheel, and test the free-threaded build"
git log --oneline -1
```
Expected: `All checks passed!` from ruff and ty, the hooks pass (taplo leaves `[tool.cibuildwheel]` as written), and the commit.

---

### Task 5: The suite in both modes, plan hashes and times

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 5.2: the times of M7a)

**Interfaces:**
- Consumes: `tests/plan_hashes.py` of Task 1; the counts of master in the ledger (Task 1, Step 1).
- Produces: the record that M7a changes no plan of the default suite, and the times of M7a in the spec.

**Decisions.**
- Both suite runs set `PYTHONHASHSEED=0`, so that string hashes, and with them the order of sets of strings, agree between the runs; the workers of pytest-xdist inherit it.
- A test whose plan count differs between the runs comes from a module-scoped fixture, which the worker that first needs it plans: the comparison lists them, and each is checked by name.
- Times interleave pure and compiled runs on the same tree, three rounds, best of 3 warm plans in each process, with no suite running. If the compiled plan is more than 5 % slower than the pure one at either size, stop and ask the user: M7a exists for M7b, but it does not slow plans down.

- [ ] **Step 1: The default suite on the compiled classes, with plan hashes**

Run:
```bash
rm -rf "$WS/hashes-compiled"
PYTHONHASHSEED=0 PYTHONPATH=tests PLAN_HASHES="$WS/hashes-compiled" $P4 uv run pytest -n 3 -q -p plan_hashes > "$WS/suite-compiled.txt" 2>&1
tail -1 "$WS/suite-compiled.txt"
```
Expected (estimate): about 27 min, no failure: the passed count of Task 3, Step 7, its skipped count and one more (the GIL test), so 2002 in all, and `391 deselected`.

- [ ] **Step 2: The default suite in pure mode, with plan hashes**

Run:
```bash
rm -rf "$WS/hashes-pure"
OPENCONV_PURE=1 PYTHONHASHSEED=0 PYTHONPATH=tests PLAN_HASHES="$WS/hashes-pure" $P4 uv run pytest -n 3 -q -p plan_hashes > "$WS/suite-pure.txt" 2>&1
tail -1 "$WS/suite-pure.txt"
```
Expected (estimate): the counts of Step 1, in about 28 min.

- [ ] **Step 3: Compare the plan hashes**

Run: `uv run --no-sync python tests/plan_hashes.py "$WS/hashes-pure" "$WS/hashes-compiled"`
Expected (estimate): `plans: N and N, N compared, 0 differ`; `tests: T and T, x with other plan counts`, each listed test using a module-scoped fixture (check each by name in its test file); `moment keys: K and K, only first 0, only second 0`. A plan that differs is a difference of the port: find it with the reference beside the port before going on.

- [ ] **Step 4: Time a warm plan in both modes**

Write `$WS/sites_time.py`:
```python
"""Best of 3 warm plans of the Abel transform of order 6 on a Uniform grid, and of their site analysis."""

import sys
import time

import openconv as oc
from openconv import trapezoid

spent = []
original = trapezoid.Sites.__init__


def timed(self, *args, **kwargs):
    t = time.perf_counter()
    original(self, *args, **kwargs)
    spent.append(time.perf_counter() - t)


trapezoid.Sites.__init__ = timed
n = int(sys.argv[1])
h = 3.0 / (n - 0.5)
grid = oc.grids.Uniform(h=h, n=n, start=0.5 * h)
oc.Conv(oc.kernels.abel(), grid, order=6)
total = []
for _ in range(3):
    spent.clear()
    t = time.perf_counter()
    oc.Conv(oc.kernels.abel(), grid, order=6)
    total.append((time.perf_counter() - t, sum(spent)))
best = min(total)
print(f"n = {n}: warm best {best[0]:.3f} s (sites {best[1]:.3f})")
```

Check that the machine is quiet: `uptime` (load under about 4) and no pytest of this or another session in `pgrep -af pytest`. Then run:
```bash
for round in 1 2 3; do
  for n in 2000 10000; do
    for pure in 1 0; do
      printf 'round %s pure %s ' "$round" "$pure"
      OPENCONV_PURE=$pure OPENCONV_CACHE_DIR=$(mktemp -d -p "$WS") $P2 uv run --no-sync python "$WS/sites_time.py" "$n"
    done
  done
done | tee "$WS/times.txt"
```
Expected (estimate): 12 lines; at each size the best compiled time within 5 % of the best pure time or below it, about 0.58 s and 2.96 s pure, as at `bafd0d4`. Otherwise stop and ask the user.

- [ ] **Step 5: Write the times into Section 5.2 of the spec, and commit**

In the spec, replace:
```markdown
and the digests of eight plans in `tests/data/plan_digests.npz` gate each part of M7.
```
with (the times from Step 4, best of the three rounds, warm plans):
```markdown
and the digests of eight plans in `tests/data/plan_digests.npz` gate each part of M7. With M7a a warm plan takes A s at $n = 2000$ and B s at $n = 10^4$, against C and D s in pure mode on the same tree.
```

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): the plan times of M7a in both modes"
git log --oneline -1
git status --short
```
Expected: the hooks pass, the commit, and no output from `git status`.
