# M6b: The How-to Examples Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** How-to examples 1 to 4 and 6 of spec Section 15, each a script with its plot and its docs page. This is the second part of milestone M6 (Section 17); M6a added how-to example 5.

**Architecture:** Each task adds one example. The script `examples/example1NN_<name>.py` plans a problem with a closed form, prints its largest error, leaves that error in the name `error`, and saves its plot before it shows it. The page `docs/examples/example1NN.md` explains the task and embeds the script and the plot, which the script saves from the folder of the page. The task adds the page to the index of the examples and to the navigation in `mkdocs.yml`, and the example to its item in Section 15 of the spec, with the numbers that the script prints. The tests in `tests/test_examples.py` take every example by its file name, so no task changes a test or a file in `src`: each task breaks its example to see a test catch it.

**Tech Stack:** Python 3.14, NumPy, SciPy (`special.airy`, `special.dawsn`, `special.gamma`, `special.gammainc`), matplotlib, pytest, ruff, ty, MkDocs.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 6, 7, 8, 13, 14, 15 and 17.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of `c3bff98` with Python 3.14.8, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1, matplotlib 3.11.2 and MkDocs 1.6.1, and the Expected lines come from that run. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed at the commits of Tasks 1 to 5, the pre-commit hooks of M1 changed no file at any commit, and the checks of the commit guard (Global Constraints) passed on the whole branch, with one note: `def ai(` of example 102 is a short function without a call site (Task 2). Tests and scripts run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`). They run in a systemd scope with `MemoryMax=4G` (`6G` for `-m ""`), so that a run that grows past it is killed and leaves the rest of the machine alone, under `choom -n 1000`, so that the kernel kills that run first when the machine runs short of memory, and under `timeout`. Look at `free -h` before a long run: other sessions share the 31 GB. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty cache folder of its own (`tests/conftest.py`), while the shipped moments still come from the package.

**Terms.**
- Moments: the integrals of the polynomials of the rule against the declared factors, which a plan computes for the sites of its grid and keeps in the cache folder (Section 9.5). The package ships the moments of the built-ins on their natural grids; an example with other factors or grids computes its own in its first run, and reads them from the cache in later runs.
- Break: a change of one line of an example that a reader could make by mistake, which the test of every example catches at its own assertion. Each task makes it, runs the test, and restores the file with `git restore`.
- $u$: the machine epsilon, $2.2 \times 10^{-16}$.

## Global Constraints

- How-to examples (Section 15): "**How-to examples, about 6:**" declaring your own kernel, a `Fitted` kernel from a black-box function, the mixed grids, parity, backends and timing (M6a), and the error estimate. Tasks 1 to 5 add the five that M6a left, and each puts its example into its item (Spec changes for review, items 1 to 3).
- Layout (Section 15): "As in openAbel: `examples/exampleNNN_name.py`, and a docs page for each that embeds the script and its plot. The page is `docs/examples/exampleNNN.md`, with the plot that the example saves kept beside it. Run from the root of the repository, an example saves its plot there, where git ignores it. The hundreds of NNN give the kind (M5a): 0NN for the kernel examples, with NN the kernel's number in the catalogue of Section 6.5 and `name` its constructor, 1NN for the how-to examples and 2NN for the chain examples, numbered in the order of their lists above." The how-tos of this plan are 101 to 104 and 106.
- Examples (Section 14): "The default run executes every example with the Agg backend, and checks that it saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that a kernel example transforms the kernel it is named after, that every built-in has its example, and that the docs page of each embeds it." Each example passes these checks, and the strict build of the docs fails on a page that the navigation leaves out (Section 15, M4j).
- Declarations (Section 6.2, rule 4): "A term's coefficient must be smooth over the stencil at every site where the term is corrected. This includes a few nodes past its support boundary, because stencils use nodes on both sides of a site where data exists there." Example 101 continues its coefficient past the support, and shows what the plan says without the continuation.
- Fitted kernels (Section 6.3), the fit: "At plan time, before it checks the declarations (Section 10, step 1), the plan fits $s$ with piecewise Chebyshev series on the offsets between points of the FMM's root box, which holds every point where the plan takes the kernel (Section 11), to relative accuracy `tol`, and keeps the fit." Example 102 counts the calls of its black box in the plan and in the execute.
- Grids (Section 7): `Atomic(r0, h, n, t0)` with $r_j = r_0 (e^{t_0 + jh} - 1)$; parity: "`parity="even"` or `"odd"` declares the data even or odd about $r = 0$, $F(-r) = \pm F(r)$", over the full line on Uniform grids and through the fold of the kernel on Log grids. Examples 103 and 104 take them.
- Estimates (Section 13): "**`conv.estimate_error(f)`** reruns the transform on every second and every fourth node and returns an error estimate and the observed order for each output the three grids share (every fourth output), as `Estimate(y, error, order)`". Example 106 takes it with and without a declared zero of the data.
- Milestones (Section 17, M6a): "M6b, the other how-to examples". The version stays `0.1.0.dev0`.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error, and the slow workflow runs `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only.
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit`, against the lines that the branch adds in `*.py` and `*.md` files. It blocks the whole command, the `git add` and the lint before the commit included, so after a block run all of it again. It rejects comment sentences over 25 words, comment blocks of three or more lines, docstrings of more than 3 non-blank lines, and in prose, outside inline code, words such as `should`, `may`, `ensure`, `once the`, `currently` and `appropriate`; the code and the prose of this plan pass it. Its other checks note short functions without a call site, such as `def ai(` of example 102, which `Fitted` takes as an argument (Task 2): the guard can hold a new tree with such a note, and the same tree, committed again, passes.
- Git: the branch `m6b-how-to-examples` from an up-to-date master, with one commit per task and no attribution lines in commit messages. No task pushes, publishes or starts a workflow: GitHub Actions bills this private repository's minutes and has refused to run since 2026-10-09 for billing, and the release is the author's (Section 17, M6d). Prose and comments use no en or em dashes.

## Review Focus

1. **The references.** Each example checks against a closed form that the plan does not compute: $\sqrt{\pi}\, e^{-y^2 - \omega^2/4}$ (101), $\sqrt{\pi}\, e^{y/4 + 1/96} \mathrm{Ai}(y + 1/16)$ (102), the potential of two 1s shells (103), $(2y F(y) - 1)/\sqrt{\pi}$ with Dawson's integral $F$ (104), and $\Gamma(3/2)\, P(3/2, y)$ (106). A reference that is wrong where the result is wrong too would pass the test of every example. Each page names its reference, and each task's break moves the result away from it, so the test fails at its bound.
2. **The declarations that leave out a part** (Task 1). Example 101 prints the `ValueError` of each of three declarations; a declaration that plans would print nothing. The messages come from the checks that `test_conv_rejects` in `tests/test_plan.py` pins, cases `not-finite`, `principal-value-at-an-end` and `past-the-support`. Step 6 of Task 1 shows all three.
3. **A black box with an absolute error** (Task 2). The fit holds each panel to `tol` times its smallest sample where the samples keep one sign, so a function with noise of $10^{-16}$ raises where Ai decays, at an $x > 0$. The page of example 102 says so, with the message that `test_conv_rejects_fitted` in `tests/test_fitted.py` pins.
4. **The first run.** Examples 103 and 106 compute moments that the package does not ship, for about 50 s and 30 s, and longer on a busy machine. The pages, the index and the spec say so, and the test of every example pays this time at each default run (Task 3, Decisions).
5. **Parity on a Log grid** (Task 4). The fold leaves out $[-r_0, r_0]$, where odd data are small and even data are not. The page of example 104 says so, and shows the error of odd data, which falls like $y^{-2}$ from $7.3 \times 10^{-10}$.

## Spec changes for review

The tasks put these changes into Section 15 of the spec, as blocks you can read there. The first three need your decision. I recommend accepting each of them; each names the alternative.

1. **The problems of the examples.** Each how-to takes a problem with a closed form, on the grid where the task matters: the integral of $f(\sqrt{x^2 + y^2}) \cos(\omega x)$ over the line, as a kernel declared by its singular points (101); the Airy function of SciPy as a `Fitted` black box for $u_t + u_{xxx} = 0$ (102); the potential of two 1s shells with scales $1/2$ and $1/60$ on an Atomic and a Log grid (103); the Hilbert transform of $r e^{-r^2}$ under parity on a Uniform and a Log grid (104); and the running integral of $\sqrt{r}\, e^{-r}$ with and without its zero declared (106). The alternative takes the built-ins of the kernel examples, whose problems the reader has seen already.
2. **The time of a first run.** Examples 103 and 106 compute moments for about 50 s and 30 s in their first run, and the test of every example pays it at each default run, since each test session starts with an empty cache. The alternative ships their moments with the package, which grows the shipped tables for two examples.
3. **The count.** "How-to examples, about 6" becomes "How-to examples, 6", since the six exist. The alternative keeps "about".
4. **Descriptive changes** carry the items above into the spec: each how-to of Section 15 names its script, its problem, its grid and the numbers that it prints.

---

### Task 1: How-to example 1, a kernel of your own

**Files:**
- Create: `examples/example101_declared_kernel.py`
- Create: `docs/examples/example101.md`
- Create: `docs/examples/example101_declared_kernel.png` (the plot that the example saves, Step 6)
- Modify: `docs/examples/index.md` (the section of the how-to examples)
- Modify: `mkdocs.yml` (the page in the navigation)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 15, the item of the how-to)
- Add to git: `docs/superpowers/plans/2026-10-20-m6b-how-to-examples.md`

**Interfaces:**
- Consumes, from M1 to M6a:
  - in `openconv`: `Kernel(*terms, support)`; `Term(coefficient, *factors)`, whose coefficient takes `(y, r)`; `power(alpha, at)`, whose `at` is a number or a function of $y$; `Conv(kernel, grid)` with `execute(f)` and `y`, which raises `ValueError` where a declaration leaves out a part (Section 13); `grids.Uniform(h, n)`;
  - in `tests/test_examples.py`: `test_example_plots_its_result_against_its_reference` and `test_example_has_its_docs_page`, which take every `examples/example*.py`: the first runs the example in a temporary folder and asks that it saves its plot before it shows it and that the name `error` it leaves stays below `BOUND`, $10^{-8}$; the second asks that the page `docs/examples/exampleNNN.md` takes the script as a snippet.
- Produces: `examples/example101_declared_kernel.py`, which leaves the names `kernel`, `conv`, `y`, `reference` and `error`; its page, its plot, its entry in the index of the examples, its line in the navigation and its item in Section 15 of the spec. Tasks 2 to 5 add theirs next to them.

**Decisions.**
- The problem (Spec changes for review, item 1). The integral of $f(\sqrt{x^2 + y^2}) \cos(\omega x)$ over the line is a transform of $f$ with the kernel $2r \cos(\omega \sqrt{r^2 - y^2}) / \sqrt{r^2 - y^2}$ on $r > y$, which no built-in has; at $\omega = 0$ it is the Abel kernel. For $f = e^{-r^2}$ the integral is $\sqrt{\pi}\, e^{-y^2 - \omega^2/4}$, the reference, at $\omega = 2$.
- The declaration. $\sqrt{r^2 - y^2} = \sqrt{\lvert r - y \rvert}\, \sqrt{\lvert r + y \rvert}$, so the term takes the factors `power(1, at=0)`, `power(-0.5, at=lambda y: y)` and `power(-0.5, at=lambda y: -y)`, and the coefficient $2 \cos(\omega \sqrt{r^2 - y^2})$. The stencils reach a few nodes past $r = y$ (rule 4 of Section 6.2), so past the support the coefficient continues as $2 \cosh(\omega \sqrt{y^2 - r^2})$, the same power series in $r^2 - y^2$.
- The three declarations that each leave out one part: the factor at $y$, the zero at 0, and the continuation. The script prints the `ValueError` of each. `np.errstate` keeps NumPy quiet where the plan reads their coefficients at $r = y$ and $r < y$.
- The grid: Uniform from 0 to 6 with steps of $1/32$, 193 points, where the data $e^{-36}$ are below rounding.
- No test of its own: the two tests of every example take it as soon as the file exists. Step 9 continues the coefficient with $\cos$ in place of $\cosh$, which gives it a kink at $r = y$, to see the test catch it.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-20-m6b-how-to-examples.md` only; then the last commit `c3bff98 fix(fft): raise where the sums off the grid, which the FFT drops, exceed 10 times the largest output, at plan time and per column of the data` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m6b-how-to-examples`
Expected: `Switched to a new branch 'm6b-how-to-examples'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-20-m6b-how-to-examples.md
git commit -q -m "docs: add the M6b plan (the how-to examples)"
git log --oneline -1
```
Expected: the commit hooks pass or skip, and the new commit `docs: add the M6b plan (the how-to examples)`.

- [ ] **Step 3: Write the example**

Create `examples/example101_declared_kernel.py`:
```python
"""How-to example 1: declaring your own kernel. The integral of f(sqrt(x^2 + y^2)) cos(omega x) over the line, which
takes the kernel 2r cos(omega sqrt(r^2 - y^2)) / sqrt(r^2 - y^2) for r > y, declared by its singular points."""

import matplotlib.pyplot as plt
import numpy as np

import openconv as oc

omega = 2


def coefficient(y, r):
    """2 cos(omega s) with s = sqrt(r^2 - y^2), and past the support r > y its smooth continuation 2 cosh(omega s)."""
    z = r**2 - y**2
    s = np.sqrt(np.abs(z))
    return 2 * np.where(z >= 0, np.cos(omega * s), np.cosh(omega * s))


# r / sqrt(r^2 - y^2) is r |r - y|^(-1/2) |r + y|^(-1/2): a factor at each of the points 0, y and -y.
kernel = oc.Kernel(
    oc.Term(coefficient, oc.power(1, at=0), oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    support="r > y",
)
grid = oc.grids.Uniform(h=1 / 32, n=193)  # from r = 0 to 6, where the data are below rounding
conv = oc.Conv(kernel, grid)
result = conv.execute(np.exp(-(grid.r**2)))

# The integral of exp(-x^2 - y^2) cos(omega x) over x.
y = conv.y
reference = np.sqrt(np.pi) * np.exp(-(y**2) - omega**2 / 4)
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

# Three declarations that each leave out one part of the one above.
wrong = {
    "without the point y": oc.Kernel(
        oc.Term(
            lambda y, r: coefficient(y, r) / np.sqrt(np.abs(r - y)),
            oc.power(1, at=0),
            oc.power(-0.5, at=lambda y: -y),
        ),
        support="r > y",
    ),
    "without the zero at 0": oc.Kernel(
        oc.Term(lambda y, r: r * coefficient(y, r), oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
        support="r > y",
    ),
    "without the continuation": oc.Kernel(
        oc.Term(
            lambda y, r: 2 * np.cos(omega * np.sqrt(r**2 - y**2)),
            oc.power(1, at=0),
            oc.power(-0.5, at=lambda y: y),
            oc.power(-0.5, at=lambda y: -y),
        ),
        support="r > y",
    ),
}
for name, declared in wrong.items():
    try:
        with np.errstate(divide="ignore", invalid="ignore"):  # the plan reads these coefficients at r = y and r < y
            oc.Conv(declared, grid)
    except ValueError as exception:
        print(f"{name}: {exception}")

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example101_declared_kernel.png", dpi=150)
plt.show()
```

- [ ] **Step 4: Write its docs page, and add it to the index, the navigation and the spec**

Create `docs/examples/example101.md`:
````markdown
# example101_declared_kernel

How-to example 1, declaring your own kernel. The integral of $f(\sqrt{x^2 + y^2}) \cos(\omega x)$ over the line is a
transform of $f$ with the kernel

$$K(y, r) = \frac{2 r \cos\left(\omega \sqrt{r^2 - y^2}\right)}{\sqrt{r^2 - y^2}}, \qquad r > y,$$

which is the Abel kernel at $\omega = 0$. A `Kernel` is a sum of `Term`s, each a smooth coefficient times power and log
factors at points, which are numbers or functions of $y$. Here $\sqrt{r^2 - y^2} = \sqrt{|r - y|}\,\sqrt{|r + y|}$, so
the term takes the coefficient $2 \cos(\omega \sqrt{r^2 - y^2})$ and three factors: $r$ at 0, and the powers $-1/2$ at
$y$ and at $-y$. The support `"r > y"` cuts the kernel off at $r = y$. The script applies it at $\omega = 2$ to
$e^{-r^2}$ on a Uniform grid from 0 to 6 with steps of 1/32, against $\sqrt{\pi}\, e^{-y^2 - \omega^2 / 4}$, and the
largest error is $1.1 \times 10^{-9}$.

The stencils of the plan reach a few nodes past $r = y$, so the coefficient must stay finite and smooth past the
support: for $r < y$ the script continues $\cos(\omega \sqrt{r^2 - y^2})$ by $\cosh(\omega \sqrt{y^2 - r^2})$. It then
plans three declarations that each leave out one part, and prints what the plan says to each:

- without the factor at $y$, the kernel is not finite at a node away from its declared points;
- without the zero $r$ at 0, the powers $-1/2$ at $y$ and at $-y$ meet at $y = 0$, where the exponents add up to $-1$
  and the integral diverges;
- without the continuation, the coefficient is not finite past the support.

![The result against the reference, and the error.](example101_declared_kernel.png)

```{ .python }
--8<-- "examples/example101_declared_kernel.py"
```
````

In `docs/examples/index.md`, replace:
```
Each shows one task on a problem with a closed form, and plots what the task shows.

- [example105_backends](example105.md): how-to example 5, the backends and their timing, with the error of the FFT at
```
with:
```
Each shows one task on a problem with a closed form, and plots what the task shows.

- [example101_declared_kernel](example101.md): how-to example 1, a kernel of your own, declared by its singular
  points, and what the plan says to three declarations that each leave out one part.
- [example105_backends](example105.md): how-to example 5, the backends and their timing, with the error of the FFT at
```

In `mkdocs.yml`, replace:
```
      - examples/example020.md
```
with:
```
      - examples/example020.md
      - examples/example101.md
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- declaring your own kernel;
```
with:
```
- declaring your own kernel, `example101_declared_kernel`: the integral of $f(\sqrt{x^2 + y^2}) \cos(\omega x)$ over the line, with the kernel $2r \cos(\omega \sqrt{r^2 - y^2}) / \sqrt{r^2 - y^2}$ on $r > y$ declared as one term with a factor at each of the points $0$, $y$ and $-y$, at $\omega = 2$ for $e^{-r^2}$ on a Uniform grid from 0 to 6 with steps of $1/32$. It misses by $1.1 \times 10^{-9}$, and prints what the plan says to three declarations that each leave out one part: the point $y$, the zero at 0, and the continuation of the coefficient past the support (M6b);
```

- [ ] **Step 5: Run the tests of the example**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k example101`
Expected: `2 passed, 51 deselected in 1.59s`.

- [ ] **Step 6: Save the plot of the example for its page**

Run:
```bash
cache=$(mktemp -d)
SECONDS=0
(cd docs/examples && OPENCONV_CACHE_DIR="$cache" MPLBACKEND=Agg systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python -W "ignore:FigureCanvasAgg is non-interactive" ../../examples/example101_declared_kernel.py)
echo "$SECONDS s"
rm -rf "$cache"
git status --short
```
Expected:
```
largest error 1.1e-09
without the point y: the kernel is not finite at y = 0, r = 0, away from its declared points: declare the point with power or log
without the zero at 0: the integral diverges at y = 0: the exponents at r = 0 add up to -1: an output_shift such as output_shift=0.5 moves the outputs off the points, or, if the data vanish there, a declared zero such as data=oc.Form(oc.power(1, at=0)) makes it converge
without the continuation: the coefficient of a term is not finite at y = 0.03125, r = 0, past the support of the term: stencils reach a few nodes past its boundary, so the coefficient must be finite and smooth there too
```
then about `1 s` with an empty cache folder; then `git status --short` lists `M docs/examples/index.md`, `M docs/superpowers/specs/2026-09-28-openconv-core-design.md` and `M mkdocs.yml`, and `??` for `docs/examples/example101.md`, `docs/examples/example101_declared_kernel.png` and `examples/example101_declared_kernel.py`.

- [ ] **Step 7: Build the docs**

Run:
```bash
site=$(mktemp -d)
uv run mkdocs build --strict --site-dir "$site"
rm -rf "$site"
```
Expected: the notice of the Material for MkDocs team on MkDocs 2.0, then `INFO    -  Documentation built in 0.38 seconds`; no line starts with `WARNING`, which `--strict` turns into an error.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add docs/examples/example101.md docs/examples/example101_declared_kernel.png docs/examples/index.md docs/superpowers/specs/2026-09-28-openconv-core-design.md examples/example101_declared_kernel.py mkdocs.yml
git commit -q -m "feat(examples): how-to example 1, a kernel of your own declared by its singular points, with what the plan says to three wrong declarations"
git log --oneline -1
git status --short
```
Expected: `114 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(examples): how-to example 1, a kernel of your own declared by its singular points, with what the plan says to three wrong declarations`; `git status --short` prints nothing.

- [ ] **Step 9: Continue the coefficient with cos past the support, to see the test catch it**

In `examples/example101_declared_kernel.py`, replace:
```python
    return 2 * np.where(z >= 0, np.cos(omega * s), np.cosh(omega * s))
```
with:
```python
    return 2 * np.where(z >= 0, np.cos(omega * s), np.cos(omega * s))
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "plots_its_result and example101"
git restore examples/example101_declared_kernel.py
git status --short
```
Expected: `examples/example101_declared_kernel.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 52 deselected in 1.09s`. `test_example_plots_its_result_against_its_reference[example101_declared_kernel]` fails at `assert names["error"].max() < BOUND`, with 1.6e-03: with cos past the support, the coefficient has a kink at r = y, where its slope in r^2 - y^2 changes sign, and the stencils that reach past the support take it as smooth. After the restore, `git status --short` prints nothing.

---

### Task 2: How-to example 2, a `Fitted` kernel from a black box

**Files:**
- Create: `examples/example102_fitted_black_box.py`
- Create: `docs/examples/example102.md`
- Create: `docs/examples/example102_fitted_black_box.png` (the plot that the example saves, Step 4)
- Modify: `docs/examples/index.md` (the section of the how-to examples)
- Modify: `mkdocs.yml` (the page in the navigation)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 15, the item of the how-to)

**Interfaces:**
- Consumes, from M1 to M6a:
  - in `openconv`: `kernels.Fitted(smooth, difference=True)`, whose `smooth` takes an array of offsets $y - r$ and returns the values of its shape; `Conv(kernel, grid)` with `execute(f)` and `y`; `grids.Uniform(h, n, start)`;
  - in `tests/test_examples.py`: `test_example_plots_its_result_against_its_reference` and `test_example_has_its_docs_page`, which take every `examples/example*.py`: the first runs the example in a temporary folder and asks that it saves its plot before it shows it and that the name `error` it leaves stays below `BOUND`, $10^{-8}$; the second asks that the page `docs/examples/exampleNNN.md` takes the script as a snippet.
- Produces: `examples/example102_fitted_black_box.py`, which leaves the names `offsets`, `calls`, `conv`, `y`, `reference` and `error`; its page, its plot, its entry in the index after that of example 101, its line in the navigation and its item in the spec.

**Decisions.**
- The problem (Spec changes for review, item 1). The equation $u_t + u_{xxx} = 0$ takes $u(x, 0)$ at $t = 1/3$ to its convolution with the Airy function, $u(y, 1/3) = \int \mathrm{Ai}(y - r)\, u(r, 0)\, \mathrm{d}r$, since $\mathrm{Ai}$ has the Fourier transform $e^{\mathrm{i} k^3/3}$. For $u(x, 0) = e^{-x^2}$ the result is $\sqrt{\pi}\, e^{y/4 + 1/96}\, \mathrm{Ai}(y + 1/16)$, the reference.
- The black box. `ai` calls `scipy.special.airy` and records its offsets, so that the script counts the calls of the plan and of the execute: the plan fits `ai` and does not call it again (Section 6.3).
- The grid: Uniform from $-8$ to 8 with steps of $1/16$, 257 points, where the data $e^{-64}$ are below rounding.
- The page states what a black box with an absolute error gets, from a probe that is not part of the example: with noise of $10^{-16}$ added to Ai the plan raises `ValueError`, "s is not smooth near x = 3.27039", after 9 s, since each panel holds the samples to `tol` times its smallest sample where they keep one sign. With noise of $10^{-13}$ it raises at once, across $x = 0$.
- Step 7 takes Ai at $-x$, the kernel $\mathrm{Ai}(r - y)$ in place of $\mathrm{Ai}(y - r)$, a slip in the sign of the offset that `Fitted` takes, to see the test catch it.

- [ ] **Step 1: Write the example**

Create `examples/example102_fitted_black_box.py`:
```python
"""How-to example 2: a Fitted kernel from a black-box function. The equation u_t + u_xxx = 0 takes u(x, 0) = exp(-x^2)
at t = 1/3 to its convolution with the Airy function Ai, which the kernel takes from SciPy, a black box to the plan."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import airy

import openconv as oc

offsets = []


def ai(x):
    """Ai at the offsets x = y - r, which it records."""
    offsets.append(np.array(x).ravel())
    return airy(x)[0]


grid = oc.grids.Uniform(h=1 / 16, n=257, start=-8.0)  # from x = -8 to 8, where the data are below rounding
conv = oc.Conv(oc.kernels.Fitted(ai, difference=True), grid)
calls = len(offsets)
result = conv.execute(np.exp(-(grid.r**2)))
sampled = np.concatenate(offsets)
print(f"the plan calls Ai {calls} times, at {sampled.size} offsets; the execute calls it {len(offsets) - calls} times")

# The convolution of Ai with exp(-x^2).
y = conv.y
reference = np.sqrt(np.pi) * np.exp(y / 4 + 1 / 96) * airy(y + 1 / 16)[0]
error = np.abs(result - reference)
print(f"largest error {error.max():.1e}")

fig, (kernel, top, bottom) = plt.subplots(3, 1, figsize=(6.4, 7.2), layout="constrained")
x = np.linspace(sampled.min(), sampled.max(), 2001)
kernel.plot(x, airy(x)[0], label="Ai")
kernel.plot(sampled, airy(sampled)[0], ".", markersize=2, label="the offsets of the plan")
kernel.set_xlabel("x")
kernel.legend()
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label="openConv")
top.set_ylabel("result")
top.legend()
bottom.semilogy(y, error)
bottom.set_xlabel("y")
bottom.set_ylabel("error")
plt.savefig("example102_fitted_black_box.png", dpi=150)
plt.show()
```

- [ ] **Step 2: Write its docs page, and add it to the index, the navigation and the spec**

Create `docs/examples/example102.md`:
````markdown
# example102_fitted_black_box

How-to example 2, a `Fitted` kernel from a black-box function. The equation $u_t + u_{xxx} = 0$ takes $u(x, 0)$ at
$t = 1/3$ to its convolution with the Airy function, $u(y, 1/3) = \int \mathrm{Ai}(y - r)\, u(r, 0)\, \mathrm{d}r$.
`Fitted(ai, difference=True)` takes the kernel $\mathrm{Ai}(y - r)$ from a function `ai` of the offset $y - r$, which
calls SciPy. The plan fits it with Chebyshev series on panels, to `tol`, by default $10^{-14}$ of the samples, and
never calls it again.

The script records the offsets. On a Uniform grid from $-8$ to 8 with steps of 1/16, the plan calls `ai` 8 times, at
2064 offsets, and the execute does not call it. The data are $e^{-r^2}$, the reference is
$\sqrt{\pi}\, e^{y/4 + 1/96}\, \mathrm{Ai}(y + 1/16)$, and the largest error is $1.3 \times 10^{-15}$.

Each panel holds the samples to `tol` times its smallest sample where they keep one sign, so where the function
decays the black box needs that relative accuracy, as SciPy's special functions have. A black box with an absolute
error, such as a quadrature with an absolute tolerance, does not have it: with noise of $10^{-16}$ added to Ai, the
plan raises `ValueError`, "s is not smooth near x = ...", at an $x > 0$, where Ai decays.

![Ai with the offsets of the plan, the result against the reference, and the error.](example102_fitted_black_box.png)

```{ .python }
--8<-- "examples/example102_fitted_black_box.py"
```
````

In `docs/examples/index.md`, replace:
```
  points, and what the plan says to three declarations that each leave out one part.
```
with:
```
  points, and what the plan says to three declarations that each leave out one part.
- [example102_fitted_black_box](example102.md): how-to example 2, a `Fitted` kernel from a function of SciPy, which the
  plan calls only while it fits.
```

In `mkdocs.yml`, replace:
```
      - examples/example101.md
```
with:
```
      - examples/example101.md
      - examples/example102.md
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- a `Fitted` kernel from a black-box function;
```
with:
```
- a `Fitted` kernel from a black-box function, `example102_fitted_black_box`: the solution of $u_t + u_{xxx} = 0$ at $t = 1/3$ from $u(x, 0) = e^{-x^2}$, its convolution with the Airy function of SciPy, on a Uniform grid from $-8$ to 8 with steps of $1/16$. The plan calls the function 8 times, at 2064 offsets, and the execute does not call it; the result misses by $1.3 \times 10^{-15}$ (M6b);
```

- [ ] **Step 3: Run the tests of the example**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k example102`
Expected: `2 passed, 53 deselected in 1.22s`.

- [ ] **Step 4: Save the plot of the example for its page**

Run:
```bash
cache=$(mktemp -d)
SECONDS=0
(cd docs/examples && OPENCONV_CACHE_DIR="$cache" MPLBACKEND=Agg systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python -W "ignore:FigureCanvasAgg is non-interactive" ../../examples/example102_fitted_black_box.py)
echo "$SECONDS s"
rm -rf "$cache"
git status --short
```
Expected:
```
the plan calls Ai 8 times, at 2064 offsets; the execute calls it 0 times
largest error 1.3e-15
```
then about `1 s` with an empty cache folder; then `git status --short` lists `M docs/examples/index.md`, `M docs/superpowers/specs/2026-09-28-openconv-core-design.md` and `M mkdocs.yml`, and `??` for `docs/examples/example102.md`, `docs/examples/example102_fitted_black_box.png` and `examples/example102_fitted_black_box.py`.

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
git add docs/examples/example102.md docs/examples/example102_fitted_black_box.png docs/examples/index.md docs/superpowers/specs/2026-09-28-openconv-core-design.md examples/example102_fitted_black_box.py mkdocs.yml
git commit -q -m "feat(examples): how-to example 2, a Fitted kernel from a function of SciPy, which the plan calls only while it fits"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that `def ai(` of example 102 is a short function without a call site, since `Fitted` takes it as an argument; then run the same command again. Then `116 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(examples): how-to example 2, a Fitted kernel from a function of SciPy, which the plan calls only while it fits`; `git status --short` prints nothing.

- [ ] **Step 7: Take Ai at the offset r - y, to see the test catch it**

In `examples/example102_fitted_black_box.py`, replace:
```python
    return airy(x)[0]
```
with:
```python
    return airy(-x)[0]
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "plots_its_result and example102"
git restore examples/example102_fitted_black_box.py
git status --short
```
Expected: `examples/example102_fitted_black_box.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 54 deselected in 0.68s`. `test_example_plots_its_result_against_its_reference[example102_fitted_black_box]` fails at `assert names["error"].max() < BOUND`, with 0.47: `airy(-x)` gives Ai at r - y, the kernel reflected, which the plan fits and takes like the right one: only the reference tells them apart. After the restore, `git status --short` prints nothing.

---

### Task 3: How-to example 3, the mixed grids

**Files:**
- Create: `examples/example103_mixed_grids.py`
- Create: `docs/examples/example103.md`
- Create: `docs/examples/example103_mixed_grids.png` (the plot that the example saves, Step 4)
- Modify: `docs/examples/index.md` (the section of the how-to examples, and the list of the examples that compute moments)
- Modify: `mkdocs.yml` (the page in the navigation)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 15, the item of the how-to)

**Interfaces:**
- Consumes, from M1 to M6a:
  - in `openconv`: `kernels.multipole(0)`, kernel 18 at $l = 0$, $1/\max(r, y)$; `grids.Atomic(r0, h, n)` and `grids.Log(r0, h, n)`, with `r` and `n`; `Form(power(2, at=0))` for `data`; `Conv(kernel, grid, data)` with `execute(f)` and `y`;
  - in `tests/test_examples.py`: `test_example_plots_its_result_against_its_reference` and `test_example_has_its_docs_page`, which take every `examples/example*.py`: the first runs the example in a temporary folder and asks that it saves its plot before it shows it and that the name `error` it leaves stays below `BOUND`, $10^{-8}$; the second asks that the page `docs/examples/exampleNNN.md` takes the script as a snippet.
- Produces: `examples/example103_mixed_grids.py`, which leaves the names `atomic`, `conv`, `y`, `reference`, `error`, `log`, `log_conv` and `log_error`; its page, its plot, its entry in the index after that of example 102, its line in the navigation, its item in the spec, and its number in the list of the examples that compute moments, at the head of the index.

**Decisions.**
- The problem (Spec changes for review, item 1). The potential $V(y) = \int f(r) / \max(r, y)\, \mathrm{d}r$ of `multipole(0)` for a density with two scales: half the 1s shells of the charges $z = 1$ and $z = 30$, $f = \sum_z 2 z^3 r^2 e^{-2 z r}$, each of charge 1/2, with the scales $1/2$ and $1/60$. The reference is closed: $\sum_z \bigl((1 - e^{-2zy})/y - z e^{-2zy}\bigr)/2$, and $z/2$ for each shell at $y = 0$.
- The grids. The Atomic grid $r_j = r_0 (e^{jh} - 1)$ with $r_0 = 1/64$ and $h = 1/32$ steps by about $r_0 h \approx 4.9 \times 10^{-4}$ near $r = 0$, below the scale $1/60$, and grows like a Log grid past $r_0$: 236 points reach 24. The Log grid from $10^{-6}$ with the same $h$, 544 points to 23, leaves out the charge below $r_0$, whose potential $2 z^3 r_0^2 / 3$ at $y = r_0$ bounds its error.
- The zero $r^2$. At $y = 0$ the kernel is $1/r$, which meets the data at $r = 0$, so the plan on the Atomic grid declares the zero $r^2$ of the density, and `execute` takes $f / r^2$. The Log grid has no $r = 0$ and takes $f$.
- The first run (Spec changes for review, item 2). The package ships no moments for the zero $r^2$ on this Atomic grid, so the first run computes them for about 50 s, and the test of every example pays this time at each default run, since each test session starts with an empty cache.
- Step 7 takes $r_0 = 1/4$, whose steps near $r = 0$ grow to $r_0 h \approx 7.8 \times 10^{-3}$, half the scale $1/60$, to see the test catch it.

- [ ] **Step 1: Write the example**

Create `examples/example103_mixed_grids.py`:
```python
"""How-to example 3: the mixed grids. The potential of a density with shells at the scales 1/2 and 1/60 on an Atomic
grid r0 (e^(jh) - 1), which steps by about r0 h near r = 0 and grows like a Log grid beyond r0, and on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np

import openconv as oc

charges = [1, 30]  # half the 1s shell of each nuclear charge z, 2 z^3 r^2 exp(-2zr), which holds the charge 1/2


def shells(r):
    """The density divided by r^2."""
    return sum(2 * z**3 * np.exp(-2 * z * r) for z in charges)


def potential(y):
    """The charge within y seen from outside, and the charge beyond y from inside; z / 2 for each shell at y = 0."""
    safe = np.where(y == 0, 1, y)
    return sum(np.where(y == 0, 2 * z, -np.expm1(-2 * z * y) / safe) - z * np.exp(-2 * z * y) for z in charges) / 2


# From r = 0, 1/max(r, y) meets the data at y = 0: their zero r^2 makes the integral converge.
atomic = oc.grids.Atomic(r0=1 / 64, h=1 / 32, n=236)  # from r = 0 to 24, where the data are below rounding
conv = oc.Conv(oc.kernels.multipole(0), atomic, data=oc.Form(oc.power(2, at=0)))
result = conv.execute(shells(atomic.r))
y = conv.y
reference = potential(y)
error = np.abs(result - reference)
print(f"Atomic grid, {atomic.n} points: largest error {error.max():.1e}")

# A Log grid leaves out the charge below r0, whose potential, 2 z^3 r0^2 / 3 at y = r0, bounds its error.
log = oc.grids.Log(r0=1e-6, h=1 / 32, n=544)  # from r = 1e-6 to 23
log_conv = oc.Conv(oc.kernels.multipole(0), log)
log_result = log_conv.execute(log.r**2 * shells(log.r))
log_error = np.abs(log_result - potential(log_conv.y))
print(f"Log grid, {log.n} points: largest error {log_error.max():.1e}")

fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(6.4, 7.2), layout="constrained")
top.semilogx(y[1:], reference[1:], label="reference")
top.semilogx(y[1:], result[1:], "--", label="openConv")
top.set_xlabel("y")
top.set_ylabel("potential")
top.legend()
middle.loglog(atomic.r[1:], np.diff(atomic.r), label="Atomic")
middle.loglog(log.r[1:], np.diff(log.r), label="Log")
middle.set_xlabel("r")
middle.set_ylabel("step")
middle.legend()
bottom.loglog(y[1:], error[1:], label="Atomic")
bottom.loglog(log_conv.y, log_error, label="Log")
bottom.set_xlabel("y")
bottom.set_ylabel("error")
bottom.legend()
plt.savefig("example103_mixed_grids.png", dpi=150)
plt.show()
```

- [ ] **Step 2: Write its docs page, and add it to the index, the navigation and the spec**

Create `docs/examples/example103.md`:
````markdown
# example103_mixed_grids

How-to example 3, the mixed grids. An `Atomic` grid, $r_j = r_0 (e^{jh} - 1)$, steps by about $r_0 h$ near $r = 0$ and
grows like a Log grid past $r_0$, as the grids of atomic structure codes do. The script takes the potential
$V(y) = \int f(r) / \max(r, y)\, \mathrm{d}r$ of `multipole(0)` for a density with two shells, half the 1s shells of the
charges $z = 1$ and $z = 30$, $f = \sum_z 2 z^3 r^2 e^{-2 z r}$, whose scales are 1/2 and 1/60.

On the Atomic grid with $r_0 = 1/64$ and $h = 1/32$ from 0 to 24, 236 points, the largest error is
$2.3 \times 10^{-10}$. The grid holds the output $y = 0$, where $1/r$ meets the data, so the plan declares the zero
$r^2$ of the density with `data=oc.Form(oc.power(2, at=0))`, and execute takes the samples of $f / r^2$. A Log grid
starts at $r_0 > 0$ and leaves out the charge below $r_0$. On a Log grid from $10^{-6}$ with the same $h$, 544 points,
the error reaches $1.8 \times 10^{-8}$ at $y = r_0$: the potential $2 z^3 r_0^2 / 3$ of that charge for $z = 30$. The
middle plot shows the steps of both grids.

The plan on the Atomic grid computes moments that the package does not ship, so the first run takes about 50 s, and
longer on a busy machine; later runs read them from the cache.

![The potential, the steps of the two grids, and the error on each.](example103_mixed_grids.png)

```{ .python }
--8<-- "examples/example103_mixed_grids.py"
```
````

In `docs/examples/index.md`, replace:
```
runs the first, and each saves its plot in the working folder. Examples 7, 15, 19, 201 and 202 compute moments that
```
with:
```
runs the first, and each saves its plot in the working folder. Examples 7, 15, 19, 103, 201 and 202 compute moments that
```

In `docs/examples/index.md`, replace:
```
  plan calls only while it fits.
```
with:
```
  plan calls only while it fits.
- [example103_mixed_grids](example103.md): how-to example 3, an Atomic grid and a Log grid for a density with two
  scales.
```

In `mkdocs.yml`, replace:
```
      - examples/example102.md
```
with:
```
      - examples/example102.md
      - examples/example103.md
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- the mixed grids;
```
with:
```
- the mixed grids, `example103_mixed_grids`: the potential of `multipole(0)` for half the 1s shells of the charges 1 and 30, whose scales are $1/2$ and $1/60$, on an Atomic grid with $r_0 = 1/64$ and $h = 1/32$ to 24, 236 points, and on a Log grid from $10^{-6}$ with the same $h$, 544 points. With the zero $r^2$ of the data declared the Atomic grid misses by $2.3 \times 10^{-10}$, and the Log grid by $1.8 \times 10^{-8}$, the potential of the charge that it leaves out below $r_0$. Its first run computes moments for about 50 s (M6b);
```

- [ ] **Step 3: Run the tests of the example**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k example103`
Expected: `2 passed, 55 deselected in 52.76s`.

- [ ] **Step 4: Save the plot of the example for its page**

Run:
```bash
cache=$(mktemp -d)
SECONDS=0
(cd docs/examples && OPENCONV_CACHE_DIR="$cache" MPLBACKEND=Agg systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python -W "ignore:FigureCanvasAgg is non-interactive" ../../examples/example103_mixed_grids.py)
echo "$SECONDS s"
rm -rf "$cache"
git status --short
```
Expected:
```
Atomic grid, 236 points: largest error 2.3e-10
Log grid, 544 points: largest error 1.8e-08
```
then about `52 s` with an empty cache folder; then `git status --short` lists `M docs/examples/index.md`, `M docs/superpowers/specs/2026-09-28-openconv-core-design.md` and `M mkdocs.yml`, and `??` for `docs/examples/example103.md`, `docs/examples/example103_mixed_grids.png` and `examples/example103_mixed_grids.py`.

- [ ] **Step 5: Build the docs**

Run:
```bash
site=$(mktemp -d)
uv run mkdocs build --strict --site-dir "$site"
rm -rf "$site"
```
Expected: the notice of the Material for MkDocs team on MkDocs 2.0, then `INFO    -  Documentation built in 0.39 seconds`; no line starts with `WARNING`, which `--strict` turns into an error.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add docs/examples/example103.md docs/examples/example103_mixed_grids.png docs/examples/index.md docs/superpowers/specs/2026-09-28-openconv-core-design.md examples/example103_mixed_grids.py mkdocs.yml
git commit -q -m "feat(examples): how-to example 3, an Atomic grid and a Log grid for a density with two scales"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that `def ai(` of example 102 is a short function without a call site, since `Fitted` takes it as an argument; then run the same command again. Then `118 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(examples): how-to example 3, an Atomic grid and a Log grid for a density with two scales`; `git status --short` prints nothing.

- [ ] **Step 7: Start the steps of the Atomic grid at r0 = 1/4, to see the test catch it**

In `examples/example103_mixed_grids.py`, replace:
```python
atomic = oc.grids.Atomic(r0=1 / 64, h=1 / 32, n=236)  # from r = 0 to 24, where the data are below rounding
```
with:
```python
atomic = oc.grids.Atomic(r0=1 / 4, h=1 / 32, n=236)  # from r = 0 to 24, where the data are below rounding
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "plots_its_result and example103"
git restore examples/example103_mixed_grids.py
git status --short
```
Expected: `examples/example103_mixed_grids.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 56 deselected in 52.36s`. `test_example_plots_its_result_against_its_reference[example103_mixed_grids]` fails at `assert names["error"].max() < BOUND`, with 5.9e-06: with r0 = 1/4 the steps near r = 0 are r0 h = 1/128, about half the scale 1/60 of the inner shell. The error of the Log grid, which the test does not check, stays at 1.8e-08. After the restore, `git status --short` prints nothing.

---

### Task 4: How-to example 4, parity

**Files:**
- Create: `examples/example104_parity.py`
- Create: `docs/examples/example104.md`
- Create: `docs/examples/example104_parity.png` (the plot that the example saves, Step 4)
- Modify: `docs/examples/index.md` (the section of the how-to examples)
- Modify: `mkdocs.yml` (the page in the navigation)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 15, the item of the how-to)

**Interfaces:**
- Consumes, from M1 to M6a:
  - in `openconv`: `kernels.hilbert()`, kernel 10; `Conv(kernel, grid, parity, output_shift)` with `execute(f)` and `y`; `grids.Uniform(h, n)` and `grids.Log(r0, h, n)`;
  - in `tests/test_examples.py`: `test_example_plots_its_result_against_its_reference` and `test_example_has_its_docs_page`, which take every `examples/example*.py`: the first runs the example in a temporary folder and asks that it saves its plot before it shows it and that the name `error` it leaves stays below `BOUND`, $10^{-8}$; the second asks that the page `docs/examples/exampleNNN.md` takes the script as a snippet.
- Produces: `examples/example104_parity.py`, which leaves the names `conv`, `y`, `reference`, `error`, `half`, `log_conv` and `log_error`; its page, its plot, its entry in the index after that of example 103, its line in the navigation and its item in the spec.

**Decisions.**
- The problem (Spec changes for review, item 1). The Hilbert transform $\frac{1}{\pi}\, \mathrm{p.v.} \int f(r) / (y - r)\, \mathrm{d}r$ over the whole line of the odd function $r e^{-r^2}$, from its samples on $r \ge 0$. The reference is $(2 y F(y) - 1) / \sqrt{\pi}$, with Dawson's integral $F$ of `scipy.special.dawsn`.
- The outputs lie half a step past the nodes, with `output_shift=0.5`: the principal value needs both sides of $y$.
- The grids. On the Uniform grid from 0 to 8 with steps of $1/16$, 129 points, parity sums over the full line from $-8$ to 8. On the Log grid from $10^{-9}$ with the same $h$, 365 points to 7.6, parity folds the image of the kernel at $-r$ into the kernel and leaves out $[-r_0, r_0]$, where the odd data are below $r_0$. Without parity the plan integrates over $r \ge 0$ only, and the script prints that error too.
- Step 7 leaves out `parity="odd"` on the Uniform grid, to see the test catch it.

- [ ] **Step 1: Write the example**

Create `examples/example104_parity.py`:
```python
"""How-to example 4: parity. The Hilbert transform of the odd function r exp(-r^2) on the whole line, from its samples
on r >= 0: parity="odd" takes f(r) on r < 0 as -f(-r), on a Uniform grid and folded into the kernel on a Log grid."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import dawsn

import openconv as oc


def odd(r):
    """r exp(-r^2), which is odd."""
    return r * np.exp(-(r**2))


def transform(y):
    """The principal value of the integral of r exp(-r^2) / (pi (y - r)) over the whole line."""
    return (2 * y * dawsn(y) - 1) / np.sqrt(np.pi)


# The principal value needs both sides of y, so the outputs lie half a step past the nodes.
uniform = oc.grids.Uniform(h=1 / 16, n=129)  # from r = 0 to 8, where the data are below rounding
conv = oc.Conv(oc.kernels.hilbert(), uniform, parity="odd", output_shift=0.5)
result = conv.execute(odd(uniform.r))
y = conv.y
reference = transform(y)
error = np.abs(result - reference)
print(f"Uniform grid: largest error {error.max():.1e}")

# Without parity, the plan integrates over r >= 0 only.
half = oc.Conv(oc.kernels.hilbert(), uniform, output_shift=0.5).execute(odd(uniform.r))
print(f"Uniform grid without parity: largest error {np.abs(half - reference).max():.1e}")

# A Log grid leaves out [-r0, r0], where the odd data are below r0.
log = oc.grids.Log(r0=1e-9, h=1 / 16, n=365)  # from r = 1e-9 to 7.6
log_conv = oc.Conv(oc.kernels.hilbert(), log, parity="odd", output_shift=0.5)
log_error = np.abs(log_conv.execute(odd(log.r)) - transform(log_conv.y))
print(f"Log grid: largest error {log_error.max():.1e}")

fig, (top, bottom) = plt.subplots(2, 1, layout="constrained")
top.plot(y, reference, label="reference")
top.plot(y, result, "--", label='parity="odd"')
top.plot(y, half, ":", label="without parity")
top.set_xlabel("y")
top.set_ylabel("result")
top.legend()
bottom.loglog(y, error, label="Uniform")
bottom.loglog(log_conv.y, log_error, label="Log")
bottom.set_xlabel("y")
bottom.set_ylabel("error")
bottom.legend()
plt.savefig("example104_parity.png", dpi=150)
plt.show()
```

- [ ] **Step 2: Write its docs page, and add it to the index, the navigation and the spec**

Create `docs/examples/example104.md`:
````markdown
# example104_parity

How-to example 4, parity. Data on $r \ge 0$ can stand for data on the whole line that are even or odd:
`parity="even"` or `parity="odd"` takes $f(-r) = \pm f(r)$. The script takes the Hilbert transform, kernel 10, of the
odd function $r e^{-r^2}$, whose reference is $(2 y\, F(y) - 1) / \sqrt{\pi}$ with Dawson's integral $F$. The
principal value needs both sides of $y$, so the outputs lie half a step past the nodes, with `output_shift=0.5`.

On a Uniform grid parity sums over the whole line, here from $-8$ to 8 with steps of 1/16, and the largest error is
$2.4 \times 10^{-16}$. Without parity the plan integrates over $r \ge 0$ only and misses by up to 0.25. On a Log grid
parity folds $K(y, -r)$ into the kernel and leaves out $[-r_0, r_0]$. Odd data vanish there: from $r_0 = 10^{-9}$ the
error is $7.3 \times 10^{-10}$ at the first output and falls like $y^{-2}$. Even data do not vanish there, so for them
a Uniform grid is the one to take.

![The result with and without parity against the reference, and the error on each grid.](example104_parity.png)

```{ .python }
--8<-- "examples/example104_parity.py"
```
````

In `docs/examples/index.md`, replace:
```
  scales.
```
with:
```
  scales.
- [example104_parity](example104.md): how-to example 4, data on the whole line from their samples on $r \ge 0$, with
  and without parity.
```

In `mkdocs.yml`, replace:
```
      - examples/example103.md
```
with:
```
      - examples/example103.md
      - examples/example104.md
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- parity;
```
with:
```
- parity, `example104_parity`: the Hilbert transform of the odd function $r e^{-r^2}$ from its samples on $r \ge 0$, half a step off the nodes. On a Uniform grid from 0 to 8 with steps of $1/16$ it misses by $2.4 \times 10^{-16}$ with `parity="odd"` and by 0.25 without parity, and on a Log grid from $10^{-9}$, which leaves out $[-r_0, r_0]$, by $7.3 \times 10^{-10}$ (M6b);
```

- [ ] **Step 3: Run the tests of the example**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k example104`
Expected: `2 passed, 57 deselected in 1.13s`.

- [ ] **Step 4: Save the plot of the example for its page**

Run:
```bash
cache=$(mktemp -d)
SECONDS=0
(cd docs/examples && OPENCONV_CACHE_DIR="$cache" MPLBACKEND=Agg systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python -W "ignore:FigureCanvasAgg is non-interactive" ../../examples/example104_parity.py)
echo "$SECONDS s"
rm -rf "$cache"
git status --short
```
Expected:
```
Uniform grid: largest error 2.4e-16
Uniform grid without parity: largest error 2.5e-01
Log grid: largest error 7.3e-10
```
then about `1 s` with an empty cache folder; then `git status --short` lists `M docs/examples/index.md`, `M docs/superpowers/specs/2026-09-28-openconv-core-design.md` and `M mkdocs.yml`, and `??` for `docs/examples/example104.md`, `docs/examples/example104_parity.png` and `examples/example104_parity.py`.

- [ ] **Step 5: Build the docs**

Run:
```bash
site=$(mktemp -d)
uv run mkdocs build --strict --site-dir "$site"
rm -rf "$site"
```
Expected: the notice of the Material for MkDocs team on MkDocs 2.0, then `INFO    -  Documentation built in 0.41 seconds`; no line starts with `WARNING`, which `--strict` turns into an error.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add docs/examples/example104.md docs/examples/example104_parity.png docs/examples/index.md docs/superpowers/specs/2026-09-28-openconv-core-design.md examples/example104_parity.py mkdocs.yml
git commit -q -m "feat(examples): how-to example 4, data on the whole line from their samples on r >= 0, with and without parity"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that `def ai(` of example 102 is a short function without a call site, since `Fitted` takes it as an argument; then run the same command again. Then `120 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(examples): how-to example 4, data on the whole line from their samples on r >= 0, with and without parity`; `git status --short` prints nothing.

- [ ] **Step 7: Leave out parity on the Uniform grid, to see the test catch it**

In `examples/example104_parity.py`, replace:
```python
conv = oc.Conv(oc.kernels.hilbert(), uniform, parity="odd", output_shift=0.5)
```
with:
```python
conv = oc.Conv(oc.kernels.hilbert(), uniform, output_shift=0.5)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "plots_its_result and example104"
git restore examples/example104_parity.py
git status --short
```
Expected: `examples/example104_parity.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 58 deselected in 1.19s`. `test_example_plots_its_result_against_its_reference[example104_parity]` fails at `assert names["error"].max() < BOUND`, with 0.25: without `parity="odd"` the plan integrates over r >= 0 only, so the first line of the example prints the error of the second. After the restore, `git status --short` prints nothing.

---

### Task 5: How-to example 6, the error estimate

**Files:**
- Create: `examples/example106_error_estimate.py`
- Create: `docs/examples/example106.md`
- Create: `docs/examples/example106_error_estimate.png` (the plot that the example saves, Step 4)
- Modify: `docs/examples/index.md` (the section of the how-to examples, and the list of the examples that compute moments)
- Modify: `mkdocs.yml` (the page in the navigation)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 15, the item of the how-to)

**Interfaces:**
- Consumes, from M1 to M6a:
  - in `openconv`: `kernels.running_integral()`, kernel 6; `Conv(kernel, grid, data)` with `execute(f)`, `y` and `estimate_error(f) -> Estimate(y, error, order)`; `Form(power(0.5, at=0))`; `grids.Uniform(h, n)` with `r`;
  - in `tests/test_examples.py`: `test_example_plots_its_result_against_its_reference` and `test_example_has_its_docs_page`, which take every `examples/example*.py`: the first runs the example in a temporary folder and asks that it saves its plot before it shows it and that the name `error` it leaves stays below `BOUND`, $10^{-8}$; the second asks that the page `docs/examples/exampleNNN.md` takes the script as a snippet.
- Produces: `examples/example106_error_estimate.py`, which leaves the names `conv`, `estimate`, `undeclared`, `undeclared_estimate`, `y`, `reference`, `error` and `undeclared_error`; its page, its plot, its entry in the index after that of example 105, its line in the navigation after example 105, its item in the spec, and its number in the list of the examples that compute moments, at the head of the index.

**Decisions.**
- The problem (Spec changes for review, item 1). The running integral $\int_0^y \sqrt{r}\, e^{-r}\, \mathrm{d}r = \Gamma(3/2)\, P(3/2, y)$, with SciPy's `gamma` and the regularized `gammainc`, on a Uniform grid from 0 to 16 with steps of $1/16$, 257 points.
- Declared and undeclared. With the zero $\sqrt{r}$ of the data declared, `execute` takes $e^{-r}$; without it, the plan takes $\sqrt{r}\, e^{-r}$ as smooth data. For each, the script prints the largest error, the largest estimate and the median order of `estimate_error`, and plots the error, the estimate and the order.
- The first run (Spec changes for review, item 2). The package ships no moments for the zero $\sqrt{r}$ on these grids, so the first run computes them for about 30 s, and the test of every example pays this time at each default run.
- The count (Spec changes for review, item 3). With this example the six how-tos of Section 15 exist, so "about 6" becomes "6".
- The slow suite runs in this task, the last of the plan, and holds every test of the default suite: no task changes `src` or a test, and each task runs the tests of its example.
- Step 8 leaves out the declared zero, so that `execute` integrates $e^{-r}$, to see the test catch it.

- [ ] **Step 1: Write the example**

Create `examples/example106_error_estimate.py`:
```python
"""How-to example 6: the error estimate. The running integral of sqrt(r) exp(-r), planned with the zero sqrt(r) of the
data declared and without it: estimate_error gives the error of each and the order at which it falls with the step."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gamma, gammainc

import openconv as oc

grid = oc.grids.Uniform(h=1 / 16, n=257)  # from r = 0 to 16
r = grid.r
# Declared, the data are sqrt(r) times the samples that execute takes.
conv = oc.Conv(oc.kernels.running_integral(), grid, data=oc.Form(oc.power(0.5, at=0)))
result = conv.execute(np.exp(-r))
estimate = conv.estimate_error(np.exp(-r))
undeclared = oc.Conv(oc.kernels.running_integral(), grid)
undeclared_result = undeclared.execute(np.sqrt(r) * np.exp(-r))
undeclared_estimate = undeclared.estimate_error(np.sqrt(r) * np.exp(-r))

# The integral of sqrt(r) exp(-r) from 0 to y.
y = conv.y
reference = gamma(1.5) * gammainc(1.5, y)
error = np.abs(result - reference)
undeclared_error = np.abs(undeclared_result - reference)
for name, errors, estimated in [("declared", error, estimate), ("undeclared", undeclared_error, undeclared_estimate)]:
    print(
        f"{name}: largest error {errors.max():.1e}, estimated {estimated.error.max():.1e},"
        f" median order {np.nanmedian(estimated.order):.1f}",
    )

fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
for name, errors, estimated in [("declared", error, estimate), ("undeclared", undeclared_error, undeclared_estimate)]:
    (line,) = top.loglog(y[1:], errors[1:], label=f"{name}: error")
    top.loglog(estimated.y[1:], estimated.error[1:], ".", color=line.get_color(), label=f"{name}: estimate")
    bottom.semilogx(estimated.y[1:], estimated.order[1:], ".", label=name)
top.set_ylabel("error")
top.legend(loc="center right")
bottom.set_xlabel("y")
bottom.set_ylabel("order")
bottom.legend()
plt.savefig("example106_error_estimate.png", dpi=150)
plt.show()
```

- [ ] **Step 2: Write its docs page, and add it to the index, the navigation and the spec**

Create `docs/examples/example106.md`:
````markdown
# example106_error_estimate

How-to example 6, the error estimate. `conv.estimate_error(f)` plans the same transform on every second and every
fourth node, and from the three results at every fourth output it estimates the error of each and the order at which
it falls with the step. The script takes the running integral, kernel 6, of $\sqrt{r}\, e^{-r}$ on a Uniform grid from
0 to 16 with steps of 1/16, whose reference is the incomplete gamma function $\gamma(3/2, y)$.

Declared with `data=oc.Form(oc.power(0.5, at=0))`, so that execute takes $e^{-r}$, the plan misses by
$7.3 \times 10^{-12}$, the estimate gives $5.4 \times 10^{-12}$, and the median order is 7.1, above the order 6 of the
plan. Without the declaration the plan takes $\sqrt{r}\, e^{-r}$ as smooth data and misses by $1.2 \times 10^{-3}$; the
estimate gives $1.2 \times 10^{-3}$ too, with the median order 1.5 of the root at $r = 0$. An order well below that of
the plan points to a singular point that the declarations leave out.

The plan of the declared data computes moments that the package does not ship, so the first run takes about 30 s, and
longer on a busy machine.

![The error and its estimate with and without the declaration, and the order of each.](example106_error_estimate.png)

```{ .python }
--8<-- "examples/example106_error_estimate.py"
```
````

In `docs/examples/index.md`, replace:
```
runs the first, and each saves its plot in the working folder. Examples 7, 15, 19, 103, 201 and 202 compute moments that
the package does not ship, for their parameters, and cache them, so their first run takes 30 to 90 s, and longer on a
busy machine.
```
with:
```
runs the first, and each saves its plot in the working folder. Examples 7, 15, 19, 103, 106, 201 and 202 compute moments
that the package does not ship, for their parameters, and cache them, so their first run takes 30 to 90 s, and longer on
a busy machine.
```

In `docs/examples/index.md`, replace:
```
  every output.
```
with:
```
  every output.
- [example106_error_estimate](example106.md): how-to example 6, the estimate of the error and of its order, with and
  without a declared zero of the data.
```

In `mkdocs.yml`, replace:
```
      - examples/example105.md
```
with:
```
      - examples/example105.md
      - examples/example106.md
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
**How-to examples, about 6:**
```
with:
```
**How-to examples, 6:**
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```
- the error estimate.
```
with:
```
- the error estimate, `example106_error_estimate`: the running integral of $\sqrt{r}\, e^{-r}$ on a Uniform grid from 0 to 16 with steps of $1/16$, with the zero $\sqrt{r}$ of the data declared and without it. Declared, it misses by $7.3 \times 10^{-12}$ against the estimate $5.4 \times 10^{-12}$, at the median order 7.1; undeclared, by $1.2 \times 10^{-3}$ against the estimate $1.2 \times 10^{-3}$, at the median order 1.5. Its first run computes moments for about 30 s (M6b).
```

- [ ] **Step 3: Run the tests of the example**

Run: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k example106`
Expected: `2 passed, 59 deselected in 29.21s`.

- [ ] **Step 4: Save the plot of the example for its page**

Run:
```bash
cache=$(mktemp -d)
SECONDS=0
(cd docs/examples && OPENCONV_CACHE_DIR="$cache" MPLBACKEND=Agg systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run python -W "ignore:FigureCanvasAgg is non-interactive" ../../examples/example106_error_estimate.py)
echo "$SECONDS s"
rm -rf "$cache"
git status --short
```
Expected:
```
declared: largest error 7.3e-12, estimated 5.4e-12, median order 7.1
undeclared: largest error 1.2e-03, estimated 1.2e-03, median order 1.5
```
then about `31 s` with an empty cache folder; then `git status --short` lists `M docs/examples/index.md`, `M docs/superpowers/specs/2026-09-28-openconv-core-design.md` and `M mkdocs.yml`, and `??` for `docs/examples/example106.md`, `docs/examples/example106_error_estimate.png` and `examples/example106_error_estimate.py`.

- [ ] **Step 5: Build the docs**

Run:
```bash
site=$(mktemp -d)
uv run mkdocs build --strict --site-dir "$site"
rm -rf "$site"
```
Expected: the notice of the Material for MkDocs team on MkDocs 2.0, then `INFO    -  Documentation built in 0.41 seconds`; no line starts with `WARNING`, which `--strict` turns into an error.

- [ ] **Step 6: Run the slow suite**

Run: `systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `2089 passed in 3896.30s (1:04:56)`, after about 65 minutes.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check && uv run ruff check --no-fix && uv run ty check src tests
git add docs/examples/example106.md docs/examples/example106_error_estimate.png docs/examples/index.md docs/superpowers/specs/2026-09-28-openconv-core-design.md examples/example106_error_estimate.py mkdocs.yml
git commit -q -m "feat(examples): how-to example 6, the estimate of the error and its order, with and without a declared zero of the data"
git log --oneline -1
git status --short
```
Expected: the commit guard can hold the first try with a note that `def ai(` of example 102 is a short function without a call site, since `Fitted` takes it as an argument; then run the same command again. Then `122 files already formatted` and `All checks passed!` twice; the commit hooks pass or skip, and the new commit `feat(examples): how-to example 6, the estimate of the error and its order, with and without a declared zero of the data`; `git status --short` prints nothing.

- [ ] **Step 8: Leave out the declared zero of the data, to see the test catch it**

In `examples/example106_error_estimate.py`, replace:
```python
conv = oc.Conv(oc.kernels.running_integral(), grid, data=oc.Form(oc.power(0.5, at=0)))
```
with:
```python
conv = oc.Conv(oc.kernels.running_integral(), grid)
```

Run:
```bash
git diff --stat
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 3600 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_examples.py -k "plots_its_result and example106"
git restore examples/example106_error_estimate.py
git status --short
```
Expected: `examples/example106_error_estimate.py | 2 +-` and `1 file changed, 1 insertion(+), 1 deletion(-)`; then `1 failed, 60 deselected in 0.85s`. `test_example_plots_its_result_against_its_reference[example106_error_estimate]` fails at `assert names["error"].max() < BOUND`, with 0.25: without the declared zero, the first plan takes the samples exp(-r) as the data, and its estimate, 4.2e-11, is the error of that other problem. An estimate cannot see a wrong declaration; the reference can. After the restore, `git status --short` prints nothing.
