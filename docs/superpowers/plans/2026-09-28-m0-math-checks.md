# M0: Math Checks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give math items 1 to 6 and 8 to 10 of spec Section 18 a verdict from a numerical check, check the stored tables that checks A and E leave out, record the numbers in the notes, and update the spec where the verdicts require it.

**Architecture:** The checks live in `notes/`, which is local working material and not tracked in git. `notes/mlib.py` holds what they share: the rule, closed-form and Abel-Plana moments, the order verdicts and a process pool. Each check is one module, `notes/check_j.py` to `notes/check_s.py`, whose `run()` prints the numbers quoted in the notes, and `notes/checks.py` runs any check by its letter. The numbers go into a new notes Section 12. `notes/numbers_in_outputs.py` confirms that each of them appears in the saved outputs `notes/out_*.txt`, and `notes/compare_outputs.py` compares a final rerun of every check with those outputs. The spec edits that follow from the verdicts are the only commits.

**Tech Stack:** the system `python3` (3.12) with mpmath 1.2.1, NumPy 1.26, SciPy 1.11 and SymPy 1.12, as for checks A to I; not the package's uv environment. Node 22 for `notes/tools/mdmathcheck.mjs`.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`. Read Sections 4, 6 to 10, 13, 17 and 18 before starting, and notes Sections 2, 3, 6, 7 and 10 (`notes/end-corrections.md`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Commands run in `/home/ohaas/phd/openConv/notes` unless a step says otherwise. The checks read the reference tables in `tests/data/openabel/` and `tests/data/openconv_2020/`, which M1 creates (M1 plan, Task 3), so M0 starts after M1. That departs from spec Section 17, which says that M0 and M1 do not depend on each other; Task 12 rewords it.

**Expected outputs.** Every check in this plan was drafted and run once while the plan was written, with the library versions above. mpmath gives the same digits at the same precision, so each run must reproduce the expected output digit for digit, except the run times that some checks print. If a number differs, stop and report it. Do not put different numbers into the notes, and do not change a verdict.

## Global Constraints

- Notes: "`notes/` stays local working material. Nothing in the package imports it, and its math becomes the docs' math page in M6." (spec Section 16). M1 lists `notes/` in `.gitignore`, so nothing in `notes/` is committed.
- M0: "Items 1 to 6 and 8 to 10 of Section 18 as checks in `notes/checks.py`, with their numbers in the notes; the halfShift tables". Done when "every item has a verdict, and this spec is updated where the last column of Section 18 applies" (spec Section 17).
- Verdicts: "Each item of Section 18 is first a check in the notes, then a test. If a check fails, the last column of Section 18 says what changes. No case ships with lower accuracy than its check shows." (spec Section 14)
- Errors: "Errors are measured per output, relative to the output, or to $\sum_j \lvert K_{ij} f_j \rvert$ where the integrand changes sign." (spec Section 14). The checks use $\lvert Q - g \rvert / \max(\lvert g \rvert, h \sum_j \lvert K_{ij} f_j \rvert)$.
- Order: "the observed order between $h$ and $h/2$ is within $0.3$ of the order the rule predicts for the least regular site ($k + 1 + \alpha$, with the error divided by $\lvert \log h \rvert^{p}$ at sites with $p$ log factors), until the data resolution or rounding limits it." (spec Section 3, criterion 2)
- Uniform accuracy: "Near merging points, grid ends and declared points the error is at most 10 times the error at outputs far from them." (spec Section 3, criterion 3). Check M shows that this ratio grows as $h \to 0$, so Task 5 replaces it with an order criterion, which the checks after it use: the largest error over the outputs within a fixed distance of a meeting has an observed order of at least $k - 0.3$ between $h$ and $h/2$. Task 8 adds the exception of the Lorentzian, whose order is $k - 1$ with the output on a node and a fixed $a < h$.
- Precision: "All routes run in mpmath at 40 digits" (spec Section 9.2).
- References: "Every closed-form reference agrees with mpmath quadrature at $y = 0.3$ and $1.7$." (spec Section 6.5)
- Machine: every run of a check goes through `nice --adjustment=19 taskset -c 8-15,24-31`, and `checks.py` lowers its own priority as well (`mlib.throttle`), so cores 0 to 7 and 16 to 23 stay free for the user. A local hook blocks `nice -n 19`; use the long option.
- Git: the branch `m0-math-checks`, from `m1-skeleton` (or from `master` if the user has merged M1). Commit only `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, once per task that changes it, with no attribution lines. Push only when the user says so.
- Prose in the notes and the spec: no en or em dashes, no marketing words. Every formula must render in `notes/tools/mdmathcheck.mjs`.

## Review Focus

1. **A reference wrong in the same way as the rule.** A closed form that shares an error with the weights would hide it. Every check first compares its closed-form references with mpmath quadrature that does not use the rule, with the power substitution at endpoint singularities (`mlib.quad_power`), and the difference must be below $10^{-30}$. Pinned in the first output lines of each check, Tasks 3 to 11.
2. **Orders read in the rounding or resolution regime.** An order computed from errors near $10^{-40}$, or on a grid that does not resolve the data, means nothing. `mlib.order_cell` prints the last two orders and the error, and `mlib.verdict` says `rounding` below $10^{-34}$. Pinned in Task 1, Step 2 (the self-test of the verdicts).
3. **Abel-Plana where $w$ is not analytic.** The formula gives wrong moments, without any sign, when a singular point of $w$ lies right of the first node. `mlib.plana` asserts that every declared singular point lies left of $\operatorname{Re} \xi = a$. Pinned in Task 1, Step 2.
4. **40 digits not enough.** Cancellation in the moments or in the solve could use up the precision. Pinned in Task 1, Step 2: the Abel moments at $n = 64$, $m < 19$, agree with an 80-digit run to $10^{-35}$.
5. **Old checks regressing, or the notes disagreeing with the output.** The table paths change in Task 1, and the notes quote numbers by hand. Checks A to I must print their old numbers (Task 1, Step 7), every number in notes Section 12 is copied from the saved output files `notes/out_j.txt` to `notes/out_s.txt`, `notes/numbers_in_outputs.py` confirms each one after every task (from Task 2, Step 5), and Task 12 reruns every check and compares the outputs.

---

### Task 1: Branch, shared helpers and the command line

**Files:**
- Create: `notes/selftest_mlib.py`, `notes/mlib.py`
- Modify: `notes/checks.py` (docstring, imports and table paths at lines 1 to 13; the openAbel table names at lines 74 to 85 and 236; the command line at lines 416 to 425)
- Create: `notes/out_a_to_i.txt` (the output of checks A to I, which Task 12 compares against)
- Modify: `notes/end-corrections.md` (the openAbel table names in Section 3 and in check E)

**Interfaces:**
- Consumes: the tables of M1 Task 3 in `tests/data/openabel/` (openAbel 0.7.0 names, for example `coeffs_inv_sqrt_diff_sq_lin_sing_small_06.npy`) and `tests/data/openconv_2020/` (`coeffs_smooth_06.npy`, `coeffs_smooth_halfShift06.npy`).
- Produces, in `notes/mlib.py`, for every later task:
  - `HERE`, `ABEL`, `CONV`: the notes directory and the two table directories, as `str`;
  - `throttle() -> None`; `pmap(f, items) -> list`, where `f` is a module-level function;
  - `s_plus(k) -> list[int]`, `s_minus(k) -> list[int]`, `first_node(theta, side) -> mpf`;
  - `hurwitz(s, a, derivative=0) -> mpf`;
  - `point_moments(alpha, theta, k, sides=(1, -1), odd=False, log=False) -> list[mpf]`;
  - `plana(F, a, sing=(), alpha=0) -> mpf` and `moments(w, theta, k, sides=(1, -1), sing=(), alpha=0, node0=0) -> list[mpf]`;
  - `quad_power(g, alpha) -> mpf`;
  - `solve(stencil, rhs, theta=0) -> list[mpf]` and `weights(Z, stencil, theta=0) -> list[mpf]`;
  - `order(errs, hs) -> float`, `verdict(errs, hs, expected, tol=0.3, floor=1e-34) -> str`, `order_cell(errs, hs, expected) -> str`;
  - `f64(x) -> mpf`, `dot64(a, b) -> float`, `fmt(x) -> str`.
- Produces, in `notes/checks.py`: `python3 checks.py [letters]` runs checks A to I by letter (all of them without letters) and any other letter `X` as `check_x.run()`.

- [ ] **Step 1: Create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git status --short --branch
git switch -c m0-math-checks m1-skeleton
```
Expected: the first line names `m1-skeleton` and nothing else is listed (`notes/` is ignored), then `Switched to a new branch 'm0-math-checks'`. If the user has merged M1 already, branch from `master` instead.

- [ ] **Step 2: Write the self-test of the helpers**

Create `notes/selftest_mlib.py`:

```python
"""Self-test of mlib: known values, the Abel-Plana guard, 40 against 80 digits, the solver and the verdicts."""
import mpmath as mp
from mlib import (pmap, s_plus, s_minus, first_node, hurwitz, point_moments, plana, moments, quad_power, solve,
                  weights, order, verdict, f64)

HALF = mp.mpf(1)/2
TINY = mp.mpf(10)**-36


def close(a, b, tol=TINY):
    return all(abs(x - y) <= tol*max(1, abs(y)) for x, y in zip(a, b))


def abel_lin(nu):
    return lambda x: (nu + x)/mp.sqrt(x*(x + 2*nu))


assert pmap(abs, [-1, 2]) == [1, 2]
assert s_plus(4) == [-1, 0, 1, 2] and s_minus(4) == [-2, -1, 0, 1] and s_plus(5) == s_minus(5) == [-2, -1, 0, 1, 2]
assert first_node(0, 1) == first_node(0, -1) == 1 and first_node(0.25, 1) == 0.25 and first_node(0.25, -1) == 0.75

# The smooth end: Z_m = zeta(-m, 1), and k = 2 gives Gregory's end weights 5/12, 1/12 on the nodes 0, 1.
assert close(point_moments(0, 0, 3, sides=(1,)), [-HALF, -mp.mpf(1)/12, 0])
assert close(weights(point_moments(0, 0, 2, sides=(1,)), [0, 1]), [mp.mpf(5)/12, mp.mpf(1)/12])

# The principal value: zeta(1, a) is read as -digamma(a), and at theta = 1/2 every moment of 1/xi vanishes.
assert hurwitz(1, HALF) == -mp.digamma(HALF)
assert max(abs(z) for z in point_moments(-1, HALF, 8, odd=True)) < TINY

# Abel-Plana reproduces the closed form for xi^(-1/2) on one side and refuses a singular point right of a.
assert close(moments(lambda x: x**-HALF, 0, 6, sides=(1,), sing=(0,), alpha=-0.5),
             point_moments(-0.5, 0, 6, sides=(1,)))
try:
    plana(lambda x: 1/(x - 3*HALF), 1, sing=(3*HALF,))
    raise SystemExit('plana accepted a singular point right of the first node')
except AssertionError:
    pass

# Near a complex point Abel-Plana needs its breakpoints, in the head close to the axis and in the tail far from
# it: w = 1/((xi - d)^2 + lam^2) against the lattice sum (pi/lam) (sinh(2 pi lam)/(cosh(2 pi lam) - cos(2 pi d)) - 1).
d = mp.mpf(37)/100
for lam in (mp.mpf(10)**-4, 6):
    Z0 = moments(lambda x: 1/((x - d)**2 + lam**2), 0, 1, sing=(d + 1j*lam, d - 1j*lam), node0=1/(d**2 + lam**2))
    exact = mp.pi/lam*(mp.sinh(2*mp.pi*lam)/(mp.cosh(2*mp.pi*lam) - mp.cos(2*mp.pi*d)) - 1)
    assert abs(Z0[0] - exact) < mp.mpf(10)**-38*max(1, abs(exact)), 'Abel-Plana lost digits at a complex point'

# 40 digits suffice: the Abel moments at n = 64, m < 19, agree with an 80-digit run.
Z40 = moments(abel_lin(64), 0, 19, sides=(1,), sing=(0, -64, -128), alpha=-0.5)
with mp.workdps(80):
    Z80 = moments(abel_lin(mp.mpf(64)), 0, 19, sides=(1,), sing=(0, -64, -128), alpha=-0.5)
assert close(Z40, Z80, mp.mpf(10)**-35)

# Square and minimum-norm solves, and the power substitution of quad_power.
assert close(solve([0, 1], [1, 0]), [1, 0])
assert close(solve([0, 1, 2], [1, 1]), [mp.mpf(1)/3]*3)
assert abs(quad_power(lambda s: mp.exp(-s), -0.5) - mp.sqrt(mp.pi)) < TINY

# Orders and verdicts: 'ok' within 0.3 of the expected order, 'rounding' at the floor.
hs = [mp.mpf(1)/2**i for i in range(5, 9)]
errs = [3*h**4 for h in hs]
assert abs(order(errs, hs) - 4) < 1e-12 and verdict(errs, hs, 4) == 'ok' and verdict(errs, hs, 4.5) == 'LOW'
assert verdict([mp.mpf(10)**-30, mp.mpf(10)**-40], hs[:2], 12) == 'rounding'
assert f64(mp.mpf(1)/3) == mp.mpf(float(mp.mpf(1)/3))
print('mlib self-test passed')
```

- [ ] **Step 3: Run it to see it fail**

Run: `python3 selftest_mlib.py`
Expected: `ModuleNotFoundError: No module named 'mlib'`.

- [ ] **Step 4: Write the helpers**

Create `notes/mlib.py`:

```python
"""Shared helpers for the M0 checks J to S; conventions in end-corrections.md Section 12."""
import os
import multiprocessing
import numpy as np
import mpmath as mp

mp.mp.dps = 40
HERE = os.path.dirname(os.path.abspath(__file__))
ABEL = os.path.join(HERE, '..', 'tests', 'data', 'openabel')
CONV = os.path.join(HERE, '..', 'tests', 'data', 'openconv_2020')
CORES = set(range(8, 16)) | set(range(24, 32))   # the cores set aside for long runs on this machine


def throttle():
    """Lowest priority, and only the cores set aside for long runs if this machine has them."""
    os.nice(19 - os.nice(0))
    cores = CORES & os.sched_getaffinity(0)
    if cores:
        os.sched_setaffinity(0, cores)


def pmap(f, items):
    """[f(x) for x in items] in forked processes, one per allowed core. f must be a module-level function."""
    with multiprocessing.get_context('fork').Pool(len(os.sched_getaffinity(0))) as pool:
        return pool.map(f, items, chunksize=1)


def s_plus(k):
    return list(range(-((k - 1)//2), k//2 + 1))


def s_minus(k):
    return list(range(-(k//2), (k - 1)//2 + 1))


def first_node(theta, side):
    """Distance in steps from the site to the first node of a side (+1 right, -1 left)."""
    theta = mp.mpf(theta)
    if side > 0:
        return theta if theta > 0 else mp.mpf(1)
    return 1 - theta


def hurwitz(s, a, derivative=0):
    """Hurwitz zeta(s, a) or its s-derivative. At the pole s = 1: the finite parts -digamma(a) and -stieltjes(1, a)."""
    if s == 1:
        return -mp.digamma(a) if derivative == 0 else -mp.stieltjes(1, a)
    return mp.zeta(s, a, derivative)


def point_moments(alpha, theta, k, sides=(1, -1), odd=False, log=False):
    """Z_m, m < k, of w = |xi|^alpha over the given sides; sign(xi)|xi|^alpha if odd; times log|xi| if log.
    Closed forms: sum_{i >= 0} (i + a)^(alpha + m) = zeta(-alpha - m, a), and the log moment is -zeta'."""
    alpha = mp.mpf(alpha)
    Z = []
    for m in range(k):
        z = mp.mpf(0)
        for side in sides:
            a = first_node(theta, side)
            sg = 1 if side > 0 else (-1)**m*(-1 if odd else 1)
            z += sg*(-hurwitz(-alpha - m, a, 1) if log else hurwitz(-alpha - m, a))
        Z.append(z)
    return Z


def plana(F, a, sing=(), alpha=0):
    """reg[ sum_{i >= 0} F(a + i) - int_0^inf F ] by the Abel-Plana formula.

    F is real on the real axis and analytic for Re >= a; sing lists its singular points, which must lie left
    of Re = a. F ~ x^alpha near 0: the head integral substitutes x = v^q, q = 1/(1 + alpha), because
    tanh-sinh keeps only about 22 of 40 digits on x^(-1/2) and 4 on x^(-0.9). Complex points add breakpoints;
    real points add none.
    """
    a, q = mp.mpf(a), 1/(1 + mp.mpf(alpha))
    assert all(mp.re(p) < a for p in sing), 'Abel-Plana needs F analytic for Re >= a'
    # without breakpoints near a complex p both integrals lose digits: the head near Re p, the tail near |Im p|
    hp, tp = set(), set()
    for p in sing:
        x, y = mp.re(p), abs(mp.im(p))
        if y:
            hp.update([x] + [x + s*y*mp.mpf(10)**i for s in (-1, 1) for i in range(12)])
            tp.update(y + c*(a - x) for c in (-4, -2, -1, 0, 1, 2, 4))
    hp = [mp.mpf(0)] + sorted(v**(1/q) for v in hp if 0 < v < a) + [a**(1/q)]
    tp = [mp.mpf(0)] + sorted(t for t in tp if t > 0) + [mp.inf]
    head = mp.quad(lambda v: F(v**q)*q*v**(q - 1), hp)
    tail = mp.quad(lambda t: mp.im(F(a + 1j*t))/mp.expm1(2*mp.pi*t), tp)
    return F(a)/2 - 2*tail - head


def moments(w, theta, k, sides=(1, -1), sing=(), alpha=0, node0=0):
    """Z_m, m < k, of a callable w(xi), real on the real axis, by Abel-Plana on each side.

    sing: the singular points of w in xi. alpha: w ~ |xi|^alpha at 0. node0: w(0) if T keeps a node on the
    site (theta = 0), else 0.
    """
    Z = []
    for m in range(k):
        z = mp.mpf(0)
        for side in sides:
            F = lambda x, s=side: w(s*x)*(s*x)**m
            z += plana(F, first_node(theta, side), [side*p for p in sing], alpha)
        if m == 0 and theta == 0:
            z += node0
        Z.append(z)
    return Z


def quad_power(g, alpha):
    """int_0^inf s^alpha g(s) ds for alpha > -1, with s = v^q, q = 1/(1 + alpha), so tanh-sinh keeps its digits."""
    q = 1/(1 + mp.mpf(alpha))
    return q*mp.quad(lambda v: g(v**q), [0, 1, mp.inf])


def solve(stencil, rhs, theta=0):
    """d on the nodes j + theta, j in stencil, with sum_j d_j (j + theta)^m = rhs[m]. Square system, or the
    minimum-norm solution when the stencil has more nodes than conditions."""
    theta = mp.mpf(theta)
    A = mp.matrix(len(rhs), len(stencil))
    for m in range(len(rhs)):
        for c, j in enumerate(stencil):
            A[m, c] = (j + theta)**m if m > 0 else 1
    b = mp.matrix(list(rhs))
    d = mp.lu_solve(A, b) if len(rhs) == len(stencil) else A.T*mp.lu_solve(A*A.T, b)
    return [d[i] for i in range(len(stencil))]


def weights(Z, stencil, theta=0):
    """Correction weights from the moments: sum_j d_j (j + theta)^m = -Z_m."""
    return solve(stencil, [-z for z in Z[:len(stencil)]], theta)


def order(errs, hs):
    """Observed order from the last two step sizes."""
    return float(mp.log(errs[-2]/errs[-1])/mp.log(mp.mpf(hs[-2])/hs[-1]))


def verdict(errs, hs, expected, tol=0.3, floor=1e-34):
    """'ok' if the last observed order is at least expected - tol, 'rounding' if the error is at the floor."""
    if errs[-1] < floor:
        return 'rounding'
    return 'ok' if order(errs, hs) >= expected - tol else 'LOW'


def order_cell(errs, hs, expected):
    """The last two observed orders, the last error and the verdict, for the check reports."""
    o = [order(errs[:i], hs[:i]) for i in (len(hs) - 1, len(hs))]
    return '%s: %5.2f %5.2f (%.0e) %s' % (mp.nstr(expected, 3), o[0], o[1], errs[-1], verdict(errs, hs, expected))


def f64(x):
    """Round to double and back, to emulate what a float64 plan stores."""
    return mp.mpf(float(x))


def dot64(a, b):
    """Dot product in float64, as the backends compute it."""
    return float(np.dot(np.array([float(x) for x in a]), np.array([float(x) for x in b])))


def fmt(x):
    return '%.1e' % float(x)
```

- [ ] **Step 5: Run the self-test to see it pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 selftest_mlib.py`
Expected: `mlib self-test passed`, in about 5 seconds.

- [ ] **Step 6: Point `checks.py` at the new tables and add the command line**

In `notes/checks.py`, replace the head of the file, from the docstring to the line before `mp.mp.dps = 40`:

```python
"""Numerical checks for the claims in end-corrections.md.

Run: python3 checks.py        (needs numpy and mpmath; a few minutes)
Each check prints what it verifies and the numbers quoted in the notes.
"""
import os
import numpy as np
import mpmath as mp

```

with:

```python
"""Numerical checks for the claims in end-corrections.md; each prints the numbers quoted in the notes.

Run: python3 checks.py [letters]. Without letters: A to I, a few minutes. J to S: check_j.py to check_s.py.
"""
import importlib
import os
import sys
import numpy as np
import mpmath as mp
from mlib import ABEL, CONV, throttle

```

Delete the three path lines after `mp.mp.dps = 40`:

```python
HERE = os.path.dirname(os.path.abspath(__file__))
ABEL = os.path.join(HERE, '..', '..', 'openAbel', 'openAbel', 'abel', 'coeffsData')
CONV = os.path.join(HERE, '..', 'openConv', 'coeffsData')
```

In `check_tables`, replace:

```python
    for name, st in [('coeffs_invSqrt_sing', lambda k: list(range(-(k//2), (k - 1)//2 + 1))),
                     ('coeffs_invSqrtDiffSq_sing_large', centered),
                     ('coeffs_invSqrtDiffSqLin_sing_large', centered),
                     ('coeffs_invSqrtDiffSqY2OR2_sing_large', centered)]:
```

with:

```python
    for name, st in [('coeffs_inv_sqrt_sing', lambda k: list(range(-(k//2), (k - 1)//2 + 1))),
                     ('coeffs_inv_sqrt_diff_sq_sing_large', centered),
                     ('coeffs_inv_sqrt_diff_sq_lin_sing_large', centered),
                     ('coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_large', centered)]:
```

and in its last line `print('   openAbel %-36s (alpha=-1/2): ...` change `%-36s` to `%-48s`. In `check_abel_small_y`, replace `'coeffs_invSqrtDiffSqLin_sing_small_%02d.npy'` with `'coeffs_inv_sqrt_diff_sq_lin_sing_small_%02d.npy'`.

Replace the block at the end of the file:

```python
if __name__ == '__main__':
    check_tables()
    check_orders()
    check_mapped()
    check_second_singularity()
    check_abel_small_y()
    check_abel_uniform()
    check_grids()
    check_abel_plana()
    check_mixed_families()
```

with:

```python
CHECKS = {'A': check_tables, 'B': check_orders, 'C': check_mapped, 'D': check_second_singularity,
          'E': check_abel_small_y, 'F': check_abel_uniform, 'G': check_grids, 'H': check_abel_plana,
          'I': check_mixed_families}

if __name__ == '__main__':
    throttle()
    for letter in [a.upper() for a in sys.argv[1:]] or list(CHECKS):
        if letter in CHECKS:
            CHECKS[letter]()
        else:
            importlib.import_module('check_' + letter.lower()).run()
```

- [ ] **Step 7: Run checks A to I on the new tables**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py > out_a_to_i.txt 2>&1; cat out_a_to_i.txt`
Expected, in about 2 minutes, the numbers quoted in notes Sections 3 to 7 and 10. Only the four openAbel table names in check A differ from the output before this task:

```text
A. Stored tables recomputed from the zeta rule
   openConv coeffs_smooth_01..19        (alpha=0):    max abs diff 2.1e-17
   openAbel coeffs_inv_sqrt_sing                             (alpha=-1/2): max rel diff 0.0e+00
   openAbel coeffs_inv_sqrt_diff_sq_sing_large[0]            (alpha=-1/2): max rel diff 0.0e+00
   openAbel coeffs_inv_sqrt_diff_sq_lin_sing_large[0]        (alpha=-1/2): max rel diff 0.0e+00
   openAbel coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_large[0] (alpha=-1/2): max rel diff 0.0e+00
B. Order of the corrected rule, int_0^inf x^alpha (log x)^p e^-x cos(x/2) dx, k = 6
   alpha= -0.5 theta=   0 log=0: err(h=1/32) plain 2.6e-01, corrected 1.0e-12; observed order 6.48, expected 6.5
   alpha= -0.5 theta= 0.5 log=0: err(h=1/32) plain 1.1e-01, corrected 1.5e-12; observed order 6.46, expected 6.5
   alpha=-0.333 theta=   0 log=0: err(h=1/32) plain 9.6e-02, corrected 4.5e-13; observed order 6.64, expected 6.67
   alpha=  0.5 theta=0.333 log=0: err(h=1/32) plain 5.1e-04, corrected 7.0e-15; observed order 7.46, expected 7.5
   alpha=    0 theta=   0 log=1: err(h=1/32) plain 8.2e-02, corrected 4.2e-13; observed order 6.77, expected 7
   alpha= -0.5 theta=   0 log=1: err(h=1/32) plain 1.6e+00, corrected 5.2e-12; observed order 6.26, expected 6.5
C. Mapped grid r = r0 (e^t - 1), t_j = j h:  int_y^inf e^-r (r-y)^(-1/2) dr = sqrt(pi) e^-y
   k=0: rel err h=1/10,1/20,1/40: 2.7e-01, 1.9e-01, 1.4e-01; observed order 0.50 (expected 0.5)
   k=4: rel err h=1/10,1/20,1/40: 1.2e-06, 5.1e-08, 2.2e-09; observed order 4.52 (expected 4.5)
   k=8: rel err h=1/10,1/20,1/40: 1.3e-10, 4.5e-13, 1.3e-15; observed order 8.40 (expected 8.5)
D. Abel kernel (r^2-y^2)^(-1/2) = (r-y)^(-1/2) (r+y)^(-1/2), uniform grid h, y = n h, k = 6,
   universal alpha=-1/2 weights with u = f/(r+y)^(1/2), f = exp(-r^2):  rel err vs n
   n =   1  (distance to r=-y:   2 h):  undefined: a stencil node sits on r = -y
   n =   2  (distance to r=-y:   4 h):  rel err 1.4e-05
   n =   4  (distance to r=-y:   8 h):  rel err 1.9e-07
   n =   8  (distance to r=-y:  16 h):  rel err 2.9e-09
   n =  16  (distance to r=-y:  32 h):  rel err 4.5e-11
   n =  32  (distance to r=-y:  64 h):  rel err 1.1e-12
   n =  64  (distance to r=-y: 128 h):  rel err 7.0e-13
E. openAbel small-y table for the forward Abel kernel r/sqrt(r^2-y^2), recomputed from Z_m(n)
   k= 1, n = 0..128: max rel diff 0.0e+00
   k= 2, n = 0..128: max rel diff 0.0e+00
   k= 5, n = 0..128: max rel diff 0.0e+00
   k= 6, n = 0..128: max rel diff 0.0e+00
   k=10, n = 0..128: max rel diff 0.0e+00
   k=13, n = 0..128: max rel diff 0.0e+00
   k=16, n = 0..128: max rel diff 0.0e+00
   k=19, n = 0..128: max rel diff 0.0e+00
   Error of the asymptotic series (smallest term) vs n, m = 0 and m = 5:
   n=1: 6e-07, 2e-05   (exp(-4 pi n) = 3e-06)
   n=2: 2e-12, 2e-09   (exp(-4 pi n) = 1e-11)
   n=3: 7e-18, 6e-14   (exp(-4 pi n) = 4e-17)
   n=4: 2e-23, 8e-19   (exp(-4 pi n) = 1e-22)
   n=6: 3e-34, 7e-29   (exp(-4 pi n) = 2e-33)
F. Forward Abel transform int_y^inf e^(-r^2) r/sqrt(r^2-y^2) dr = (sqrt(pi)/2) e^(-y^2), k = 6, h = 1/64
   rel err: universal weights (alpha=-1/2, u = f r/sqrt(r+y))  vs  weights from Z_m(n) (u = f)
   n =  0:  n/a (kernel is 1 at y = 0)            4.9e-14
   n =  1:  undefined (stencil node on r = -y)    8.6e-14
   n =  2:  2.2e-06                               1.1e-13
   n =  3:  2.3e-07                               1.3e-13
   n =  4:  5.0e-08                               1.5e-13
   n =  8:  1.2e-09                               1.9e-13
   n = 16:  2.9e-11                               1.9e-13
   n = 64:  1.6e-12                               9.1e-13
G. Forward Abel of e^(-r^2) on mapped grids, k = 6. rel err: universal weights / weights from Z_m
   Log grid r = e^t, t_j = j h, y = nearest node:
   h = 1/10   y=0.001: 3e-12 / 9e-13,  y=0.1: 1e-09 / 6e-10,  y=1: 6e-07 / 7e-07,  y=2: 5e-05 / 3e-05
   h = 1/20   y=0.001: 3e-14 / 1e-14,  y=0.1: 1e-11 / 6e-12,  y=1: 5e-09 / 7e-09,  y=2: 7e-07 / 5e-07
   h = 1/40   y=0.001: 4e-16 / 1e-16,  y=0.1: 1e-13 / 6e-14,  y=1: 4e-11 / 7e-11,  y=2: 9e-09 / 7e-09
   Sinh grid r = r0 sinh t, r0 = 1/20, t_j = j h, y = r0 sinh(n h), Z_m(n) of the uniform grid:
   h = 1/10   n=0: n/a / 5e-12,  n=1: undef / 8e-12,  n=2: 7e-07 / 9e-12,  n=3: 8e-08 / 8e-12,  n=4: 2e-08 / 4e-12,  n=8: 7e-10 / 5e-11,  n=16: 2e-09 / 1e-09,  n=32: 2e-07 / 2e-07
   h = 1/20   n=0: n/a / 4e-14,  n=1: undef / 7e-14,  n=2: 4e-07 / 8e-14,  n=3: 4e-08 / 1e-13,  n=4: 8e-09 / 1e-13,  n=8: 2e-10 / 6e-14,  n=16: 8e-12 / 5e-13,  n=32: 2e-11 / 1e-11
H. Z_m(n) from the Abel-Plana formula, against the direct route and the zeta series
   n= 1 m= 0: rel diff to direct 1e-42, to series 5e-07
   n= 1 m= 5: rel diff to direct 5e-40, to series 6e-03
   n= 1 m=10: rel diff to direct 4e-39, to series 3e+00
   n= 2 m= 0: rel diff to direct 2e-41, to series 2e-14
   n= 2 m= 5: rel diff to direct 1e-39, to series 8e-09
   n= 2 m=10: rel diff to direct 2e-39, to series 8e-06
   n= 5 m= 0: rel diff to direct 5e-35, to series 4e-29
   n= 5 m= 5: rel diff to direct 9e-33, to series 2e-21
   n= 5 m=10: rel diff to direct 2e-33, to series 1e-16
   n=20 m= 0: rel diff to direct 2e-26, to series 6e-41
   n=20 m= 5: rel diff to direct 4e-20, to series 1e-39
   n=20 m=10: rel diff to direct 4e-16, to series 7e-40
   theta=0 n= 64 m= 0: rel diff to series 2e-41
   theta=0 n= 64 m=10: rel diff to series 1e-40
   theta=0 n= 64 m=18: rel diff to series 4e-41
   theta=0 n=128 m= 0: rel diff to series 0e+00
   theta=0 n=128 m=10: rel diff to series 4e-40
   theta=0 n=128 m=18: rel diff to series 3e-41
   theta=0.5 n= 20 m= 0: rel diff to series 2e-41
   theta=0.5 n= 20 m=10: rel diff to series 7e-41
   theta=0.5 n= 20 m=18: rel diff to series 1e-40
I. Data u0 + x^g (log x)^p u1 given only as samples, one end at 0: mixed weights, 1e-16 noise on samples
   x^(1/2)    k= 6 stencil 12  max|e| 4e+04   N=20 9.1e-08,  N=40 2.1e-09,  N=80 2.6e-12
   x^(1/2)    k= 6 stencil 24  max|e| 2e+02   N=20 3.9e-07,  N=40 1.5e-08,  N=80 1.6e-10
   x^(1/2)    k=10 stencil 20  max|e| 3e+09   N=20 8.0e-09,  N=40 9.2e-09,  N=80 1.8e-09
   x^(1/2)    k=10 stencil 40  max|e| 2e+05   N=20 2.2e-08,  N=40 1.3e-10,  N=80 6.3e-13
   x^2 log x  k= 6 stencil 10  max|e| 2e+02   N=20 2.2e-08,  N=40 5.7e-10,  N=80 1.0e-11
   x^2 log x  k= 6 stencil 20  max|e| 4e+00   N=20 3.1e-07,  N=40 6.5e-10,  N=80 7.6e-11
   x^2 log x  k=10 stencil 18  max|e| 7e+06   N=20 2.0e-10,  N=40 1.6e-11,  N=80 2.6e-12
   x^2 log x  k=10 stencil 36  max|e| 2e+03   N=20 6.3e-09,  N=40 2.4e-11,  N=80 1.4e-14
   smooth data only, k= 6: max|e| 7e-01
   smooth data only, k=10: max|e| 7e+00
```

- [ ] **Step 8: Use the new table names in the notes**

In `notes/end-corrections.md`, Section 3, after the sentence "Check A recomputes the stored tables for orders $k = 1, \dots, 19$ from the system in Section 2, in 40-digit arithmetic.", add the sentence:

```markdown
The names are those of openAbel 0.7.0, and `checks.py` reads the tables from `tests/data/` (spec Section 16).
```

In the same section's table, replace `` `coeffs_invSqrt_sing_XX` `` with `` `coeffs_inv_sqrt_sing_XX` `` and `` `coeffs_invSqrtDiffSq*_sing_large_XX` `` with `` `coeffs_inv_sqrt_diff_sq*_sing_large_XX` ``. In Section 6, in the paragraph "**Check E: your small-$y$ table is this rule.**", replace `` `coeffs_invSqrtDiffSqLin_sing_small_XX` `` with `` `coeffs_inv_sqrt_diff_sq_lin_sing_small_XX` ``.

Nothing is committed in this task: `notes/` is not tracked.

### Task 2: Stored tables (check J)

**Files:**
- Create: `notes/check_j.py`, `notes/out_j.txt`, `notes/numbers_in_outputs.py`
- Modify: `notes/end-corrections.md` (Section 6 "Not yet checked", Section 8, new Section 12 with 12.1)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 3 criterion 1, Section 4.1, Section 9.6, Section 14)

**Interfaces:**
- Consumes: from `mlib`: `ABEL`, `CONV`, `pmap`, `s_plus`, `s_minus`, `moments`, `point_moments`, `weights`.
- Produces: `check_j.run()`, and for checks O and Q (Tasks 7 and 9):
  - `K = 19`, the number of moments;
  - `ABEL_W`, a dict from `'lin'`, `'plain'` and `'y2_over_r2'` to a function of the gap $\nu$ that returns $w(\xi)$;
  - `abel_moments((fam, nu2)) -> list[mpf]`: $Z_m$, $m < 19$, of family `fam` at the gap `nu2 / 2`, $\theta = 0$, right side;
  - `series_coeffs(fam, n, Q=200) -> list[mpf]` and `z_series(c, m) -> mpf`: the same moments at large gaps, from the series;
  - `z_end(m, N) -> mpf`: $Z_m$ at a grid end with the point of $x^{-1/2}$ $N$ steps inside, after the point's own correction, from finite sums;
  - `z_end_series(m, N) -> mpf`: $\sqrt{N}\, Z_m$ at a regular grid end with $(N + \xi)^{-1/2}$ in $w$, from the Euler-Maclaurin series.

- [ ] **Step 1: Run the check before it exists**

Run: `python3 checks.py J`
Expected: `ModuleNotFoundError: No module named 'check_j'`.

- [ ] **Step 2: Write the check**

Create `notes/check_j.py`:

```python
"""Check J: the stored tables that checks A and E do not cover, recomputed from the rule."""
import os
import numpy as np
import mpmath as mp
from mlib import ABEL, CONV, pmap, s_plus, s_minus, moments, point_moments, weights

K = 19   # moments m < 19 serve every order k = 1..19
ABEL_W = {   # w(xi) of the three forward Abel families at gap nu = y/h
    'lin': lambda nu: (lambda x: (nu + x)/mp.sqrt(x*(x + 2*nu))),
    'plain': lambda nu: (lambda x: 1/mp.sqrt(x*(x + 2*nu))),
    'y2_over_r2': lambda nu: (lambda x: nu**2/((nu + x)**2*mp.sqrt(x*(x + 2*nu)))),
}
TABLE = {'lin': 'coeffs_inv_sqrt_diff_sq_lin_sing', 'plain': 'coeffs_inv_sqrt_diff_sq_sing',
         'y2_over_r2': 'coeffs_inv_sqrt_diff_sq_y2_over_r2_sing'}


def load(name, k):
    return np.load(os.path.join(ABEL, '%s_%02d.npy' % (name, k)))


def rel(d, row):
    """Largest difference relative to the largest entry of the stored row, absolute for a zero row."""
    d = np.array([float(x) for x in d])
    return np.max(np.abs(d - row))/(np.max(np.abs(row)) or 1)


def abel_moments(args):
    """Z_m, m < 19, of an Abel family at gap nu = nu2/2, theta = 0, right side only."""
    fam, nu2 = args
    nu = mp.mpf(nu2)/2
    return moments(ABEL_W[fam](nu), 0, K, sides=(1,), sing=(0, -nu, -2*nu), alpha=-0.5)


def min_norm_row(n, Zq, k):
    """The notebook's rows for n <= k//2: minimum norm in the basis (n + xi)^i, i = 1..k-1."""
    if k == 1:   # no conditions, so the minimum-norm weight is 0
        return [mp.mpf(0)]
    if n == 0:   # (n + xi)^i w = xi^(i - 1)
        Zi = [mp.zeta(1 - i) for i in range(1, k)]
    else:
        Zi = [mp.fsum(mp.binomial(i, q)*mp.mpf(n)**(i - q)*Zq[q] for q in range(i + 1)) for i in range(1, k)]
    st = s_plus(k)
    A = mp.matrix(k - 1, k)
    for r, i in enumerate(range(1, k)):
        for c, j in enumerate(st):
            A[r, c] = mp.mpf(n + j)**i
    d = A.T*mp.lu_solve(A*A.T, mp.matrix([-z for z in Zi]))
    return [d[i] for i in range(k)]


def z_end(m, N):
    """Z_m at a grid end with the point x^(-1/2) N steps inside, xi measured outward from the end, after the
    point's own universal correction (nonsing tables)."""
    with mp.workdps(40 + int((m + 1)*mp.log10(N + 1)) + 20):
        N = mp.mpf(N)
        s = mp.fsum(mp.mpf(j)**(-0.5)*(j - N)**m for j in range(1, int(N)))
        integral = (-1)**m*N**(m + mp.mpf(1)/2)*mp.beta(mp.mpf(1)/2, m + 1)
        point = mp.fsum(mp.binomial(m, l)*(-N)**(m - l)*mp.zeta(mp.mpf(1)/2 - l) for l in range(m + 1))
        return +(s - integral - point)


def nonsing_rows(N):
    """Largest rel diff over k of row N - 1 of coeffs_inv_sqrt_nonsing_small, sqrt(N) d - delta/2 with S-."""
    worst = (0., ())
    with mp.workdps(120):
        Z = [z_end(m, N) for m in range(K)]
        for k in range(1, K + 1):
            st = s_minus(k)
            c = [mp.sqrt(N)*x for x in weights(Z, st)]
            c[st.index(0)] -= mp.mpf(1)/2
            worst = max(worst, (rel(c, load('coeffs_inv_sqrt_nonsing_small', k)[N - 1]), (k, N)))
    return worst


def series_coeffs(fam, n, Q=200):
    """Taylor coefficients c_q of w(xi) xi^(1/2) at xi = 0, exact products of binomial series."""
    b = [(2*n)**(-mp.mpf(1)/2)*mp.binomial(-mp.mpf(1)/2, p)*(2*n)**(-p) for p in range(Q)]
    if fam == 'plain':
        return b
    if fam == 'lin':
        return [n*b[q] + (b[q - 1] if q else 0) for q in range(Q)]
    return [mp.fsum((-1)**p*(p + 1)*n**(-p)*b[q - p] for p in range(q + 1)) for q in range(Q)]


_ZH = {}


def z_series(c, m):
    """Z_m = sum_q c_q zeta(1/2 - m - q), cut at the smallest term or at full precision."""
    total, best = mp.mpf(0), None
    for q, cq in enumerate(c):
        if m + q not in _ZH:
            _ZH[m + q] = mp.zeta(mp.mpf(1)/2 - m - q)
        t = cq*_ZH[m + q]
        if best is not None and q > m + 2 and (abs(t) > best or abs(t) < mp.eps*abs(total)):
            break
        best = abs(t) if best is None else min(best, abs(t))
        total += t
    return total


def large_rows(fam):
    """Rows i = 1..256 of a *_sing_large table: n = 32768/i; lin stores d sqrt(2/n), the others d sqrt(2n)."""
    worst = (0., ())
    for i in range(1, 257):
        n = mp.mpf(32768)/i
        c = series_coeffs(fam, n)
        Z = [z_series(c, m) for m in range(K)]
        scale = mp.sqrt(2/n) if fam == 'lin' else mp.sqrt(2*n)
        for k in range(1, K + 1):
            d = [scale*x for x in weights(Z, s_plus(k))]
            r = rel(d, load(TABLE[fam] + '_large', k)[i])
            worst = max(worst, (r, (k, i)))
    return worst


_ZN = {}


def z_end_series(m, N):
    """sqrt(N) Z_m at a regular grid end with the point N steps away, w = (N + xi)^(-1/2) on the nodes xi < 0,
    from the Euler-Maclaurin series sum_q binom(-1/2, q) N^(-q) (-1)^(m + q) zeta(-m - q), cut as in z_series."""
    total, best = mp.mpf(0), None
    for q in range(400):
        if m + q not in _ZN:
            _ZN[m + q] = mp.zeta(-m - q)
        t = mp.binomial(-mp.mpf(1)/2, q)*mp.mpf(N)**(-q)*(-1)**(m + q)*_ZN[m + q]
        if t == 0:
            continue
        if best is not None and q > m + 2 and (abs(t) > best or abs(t) < mp.eps*abs(total)):
            break
        best = abs(t) if best is None else min(best, abs(t))
        total += t
    return total


def nonsing_large_rows(i):
    """Largest rel diff over k of row i of coeffs_inv_sqrt_nonsing_large, N = 32512/i, sqrt(N) d - delta/2 with S-."""
    worst = (0., ())
    N = mp.mpf(32512)/i
    Z = [z_end_series(m, N) for m in range(K)]
    for k in range(1, K + 1):
        st = s_minus(k)
        c = weights(Z, st)
        c[st.index(0)] -= mp.mpf(1)/2
        worst = max(worst, (rel(c, load('coeffs_inv_sqrt_nonsing_large', k)[i]), (k, i)))
    return worst


def run():
    print('J. Stored tables that checks A and E do not cover')
    same = all(np.array_equal(np.load(os.path.join(CONV, 'coeffs_smooth_halfShift%02d.npy' % k)),
                              np.load(os.path.join(CONV, 'coeffs_smooth_%02d.npy' % k))) for k in range(1, K + 1))
    print('   J1 openConv coeffs_smooth_halfShift01..19 equal coeffs_smooth: %s' % same)
    jobs = [(f, 2*n + 1) for f in ABEL_W for n in range(129)] + [(f, 2*n) for f in ('plain', 'y2_over_r2')
                                                                  for n in range(1, 129)]
    Z = dict(zip(jobs, pmap(abel_moments, jobs)))
    print('   J2 openAbel *_sing_small_half_shift: nu = n + 1/2, theta = 0, S+, n = 0..128, k = 1..19')
    for fam in ABEL_W:
        worst = max((rel(weights(Z[(fam, 2*n + 1)], s_plus(k)), load(TABLE[fam] + '_small_half_shift', k)[n]),
                     (k, n)) for k in range(1, K + 1) for n in range(129))
        print('      %-10s max rel diff %.1e (at k, n = %s)' % (fam, worst[0], worst[1]))
    print('   J3 plain family, theta = 0: rule for n > k//2, notebook minimum norm for n <= k//2')
    worst_rule = max((rel(weights(Z[('plain', 2*n)], s_plus(k)), load(TABLE['plain'] + '_small', k)[n]), (k, n))
                     for k in range(1, K + 1) for n in range(k//2 + 1, 129))
    worst_ls = max((rel(min_norm_row(n, None if n == 0 else Z[('plain', 2*n)], k),
                        load(TABLE['plain'] + '_small', k)[n]), (k, n))
                   for k in range(1, K + 1) for n in range(k//2 + 1))
    print('      rule, n > k//2: max rel diff %.1e (at k, n = %s)' % worst_rule)
    print('      minimum norm, n <= k//2: max rel diff %.1e (at k, n = %s)' % worst_ls)
    print('   J4 y2_over_r2 family, theta = 0: rule for n >= 1, row 0 is the limit row')
    worst = max((rel(weights(Z[('y2_over_r2', 2*n)], s_plus(k)), load(TABLE['y2_over_r2'] + '_small', k)[n]),
                 (k, n)) for k in range(1, K + 1) for n in range(1, 129))
    print('      rule, n >= 1: max rel diff %.1e (at k, n = %s)' % worst)
    off = 0.
    for k in range(1, K + 1):
        row = load(TABLE['y2_over_r2'] + '_small', k)[0].copy()
        assert row[s_plus(k).index(0)] == 1.0
        row[s_plus(k).index(0)] = 0
        off = max(off, np.max(np.abs(row)))
    print('      row 0: weight 1 at the node on y = 0 for every k, largest other entry %.0e' % off)
    print('   J5 openAbel coeffs_inv_sqrt_nonsing_small: row N-1 = sqrt(N) d - delta/2 at the end, S-, N = 1..127')
    print('      max rel diff %.1e (at k, N = %s)' % max(pmap(nonsing_rows, range(1, 128))))
    print('   J6 *_sing_large rows 1..256 at n = 32768/i from the series with exact coefficients')
    for fam, (r, at) in zip(ABEL_W, pmap(large_rows, list(ABEL_W))):
        print('      %-10s max rel diff %.1e (at k, i = %s)' % (fam, r, at))
    print('   J7 openAbel coeffs_inv_sqrt_nonsing_large rows 1..256 at N = 32512/i from the end series')
    print('      max rel diff %.1e (at k, i = %s)' % max(pmap(nonsing_large_rows, range(1, 257))))
    tab = [load('coeffs_inv_sqrt_nonsing_large', k) for k in range(1, K + 1)]
    small = [load('coeffs_inv_sqrt_nonsing_small', k) for k in range(1, K + 1)]
    row0 = max(rel([x - (mp.mpf(1)/2 if j == 0 else 0) for x, j in
                    zip(weights(point_moments(0, 0, k, sides=(-1,)), s_minus(k)), s_minus(k))], tab[k - 1][0])
               for k in range(1, K + 1))
    row256 = max(np.max(np.abs(tab[k - 1][256] - small[k - 1][126])) for k in range(1, K + 1))
    print('      row 0 against the regular end (N -> inf) minus delta/2: %.1e; row 256 against nonsing_small row 126: %.1e'
          % (row0, row256))
```

- [ ] **Step 3: Run it**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py J > out_j.txt 2>&1; cat out_j.txt`
Expected, in about 3 minutes:

```text
J. Stored tables that checks A and E do not cover
   J1 openConv coeffs_smooth_halfShift01..19 equal coeffs_smooth: True
   J2 openAbel *_sing_small_half_shift: nu = n + 1/2, theta = 0, S+, n = 0..128, k = 1..19
      lin        max rel diff 0.0e+00 (at k, n = (19, 128))
      plain      max rel diff 0.0e+00 (at k, n = (19, 128))
      y2_over_r2 max rel diff 0.0e+00 (at k, n = (19, 128))
   J3 plain family, theta = 0: rule for n > k//2, notebook minimum norm for n <= k//2
      rule, n > k//2: max rel diff 0.0e+00 (at k, n = (19, 128))
      minimum norm, n <= k//2: max rel diff 2.3e-16 (at k, n = (19, 9))
   J4 y2_over_r2 family, theta = 0: rule for n >= 1, row 0 is the limit row
      rule, n >= 1: max rel diff 0.0e+00 (at k, n = (19, 128))
      row 0: weight 1 at the node on y = 0 for every k, largest other entry 3e-151
   J5 openAbel coeffs_inv_sqrt_nonsing_small: row N-1 = sqrt(N) d - delta/2 at the end, S-, N = 1..127
      max rel diff 0.0e+00 (at k, N = (19, 127))
   J6 *_sing_large rows 1..256 at n = 32768/i from the series with exact coefficients
      lin        max rel diff 0.0e+00 (at k, i = (19, 256))
      plain      max rel diff 0.0e+00 (at k, i = (19, 256))
      y2_over_r2 max rel diff 0.0e+00 (at k, i = (19, 256))
   J7 openAbel coeffs_inv_sqrt_nonsing_large rows 1..256 at N = 32512/i from the end series
      max rel diff 0.0e+00 (at k, i = (19, 256))
      row 0 against the regular end (N -> inf) minus delta/2: 1.4e-43; row 256 against nonsing_small row 126: 0.0e+00
```

- [ ] **Step 4: Record the numbers in the notes**

In `notes/end-corrections.md`, Section 6, replace the block from `**Not yet checked.**` to the end of its second bullet (the one about `invSqrtDiffSq` and `invSqrtDiffSqY2OR2`) with:

```markdown
**Checked since** (Section 12.1). The half-shift tables and the small tables of the other two kernels are the rule as well. Two parts are other constructions: for $n \le \lfloor k/2 \rfloor$ the rows of the plain kernel are the notebook's minimum-norm weights, and row 0 of the $y^2/r^2$ kernel is a limit row.
```

In Section 8, replace the bullet that starts with `- Regression tests regenerate every stored table the rule reproduces (checks A to E).` with:

```markdown
- Regression tests regenerate every stored table (checks A, E and J, Section 12.1). Two parts are other constructions, which the tests reproduce as they are: the minimum-norm rows of `coeffs_inv_sqrt_diff_sq_sing_small` for $n \le \lfloor k/2 \rfloor$, and the limit row 0 of `coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_small`.
```

Insert before `## References`:

```markdown
## 12. Checks of the spec's math items (M0)

Checks J to S recompute the stored tables that checks A and E leave out and give a verdict on the math items of spec Section 18, all except item 7. Each check is a module, `check_j.py` to `check_s.py`, with shared helpers in `mlib.py`. `python3 checks.py J` runs one. The outputs are saved in `out_j.txt` to `out_s.txt`, and the numbers below are copied from there.

- Arithmetic: mpmath at 40 digits. The moments come from closed forms (Section 2) or from the Abel-Plana formula (check H).
- Error at an output: $\lvert Q - g \rvert / \max(\lvert g \rvert, h \sum_j \lvert K_{ij} f_j \rvert)$, divided by $\lvert \log h \rvert^{p}$ at sites with $p$ log factors (spec Section 3).
- Orders: from the last two step sizes. A row says `ok` if the order is at most $0.3$ below the rule's prediction, and `rounding` if the error is below $10^{-34}$, where no order can be read.
- References: every closed form is first compared with mpmath quadrature. Quadrature over an endpoint factor $s^{\alpha}$ substitutes $s = v^{1/(1 + \alpha)}$; without it tanh-sinh keeps only about 22 of 40 digits for $s^{-1/2}$ and 4 for $s^{-0.9}$. The head integral of the Abel-Plana formula uses the same substitution.

### 12.1 The other stored tables (check J)

Checks A and E cover openConv's `coeffs_smooth`, openAbel's `coeffs_inv_sqrt_sing`, row 0 of the three `*_sing_large` tables and `coeffs_inv_sqrt_diff_sq_lin_sing_small` (Sections 3 and 6). Check J recomputes the rest for $k = 1, \dots, 19$. The three Abel kernels in grid units are $w_\nu(\xi) = (\nu + \xi)\, (\xi (\xi + 2\nu))^{-1/2}$ (`lin`), $(\xi (\xi + 2\nu))^{-1/2}$ (plain) and $\nu^2 (\nu + \xi)^{-2} (\xi (\xi + 2\nu))^{-1/2}$ (`y2_over_r2`), with the gap $\nu = y/h$. Their moments come from the Abel-Plana formula for $\nu \le 128.5$ and from series at larger $\nu$.

| stored table | construction | largest relative difference |
|---|---|---|
| openConv `coeffs_smooth_halfShiftXX` | byte copies of `coeffs_smooth_XX` | identical |
| `*_sing_small_half_shift_XX`, three kernels | the rule at $\nu = n + \tfrac12$, $\theta = 0$, $S_+$, $n = 0, \dots, 128$ | $0$ |
| `coeffs_inv_sqrt_diff_sq_sing_small_XX`, $n > \lfloor k/2 \rfloor$ | the rule | $0$ |
| the same, $n \le \lfloor k/2 \rfloor$ | the notebook's minimum-norm weights for the basis $(n + \xi)^i$, $i = 1, \dots, k - 1$ (Section 6) | $2.3 \times 10^{-16}$ |
| `coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_small_XX`, $n \ge 1$ | the rule | $0$ |
| the same, row 0 | a limit row: weight $1$ on the node at $y = 0$ | other entries below $3 \times 10^{-151}$ |
| `coeffs_inv_sqrt_nonsing_small_XX`, row $N - 1$ | a grid end $N$ steps from the point of $x^{-1/2}$, after the point's own correction; stored as $\sqrt{N}\, d - \tfrac12 \delta_{j0}$ on $S_-$; moments from finite sums, $N = 1, \dots, 127$ | $0$ |
| `*_sing_large_XX`, rows $i = 1, \dots, 256$, three kernels | the rule at $\nu = 32768/i$, moments from the series with exact coefficients; `lin` stores $d \sqrt{2/\nu}$, the others $d \sqrt{2\nu}$ | $0$ |
| `coeffs_inv_sqrt_nonsing_large_XX`, rows $i = 1, \dots, 256$ | $N = 32512/i$, moments from the series $\sum_q \binom{-1/2}{q} N^{-q} (-1)^{m + q} \zeta(-m - q)$ | $0$ |
| the same, row 0 | the regular end ($N \to \infty$) minus $\tfrac12 \delta_{j0}$ | $1.4 \times 10^{-43}$, at an entry that is $0$ in exact arithmetic |
| the same, row 256 | row 126 of `coeffs_inv_sqrt_nonsing_small` | identical |

The series are cut at their smallest term or at full precision. So every stored table is the rule, except two parts that the notebook built otherwise: the minimum-norm rows and the limit row. The tests rebuild both as they are. The limit row is of the kind math item 8 is about (Section 12.8).
```

- [ ] **Step 5: Check the quoted numbers against the output**

Create `notes/numbers_in_outputs.py`:

```python
"""Lists the numbers in notes Section 12 that no saved check output prints: a x 10^b, and orders like 3.99."""
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
notes = open(os.path.join(HERE, 'end-corrections.md')).read()
section = notes[notes.index('\n## 12.'):notes.index('\n## References')]
printed = ''.join(open(p).read() for p in sorted(glob.glob(os.path.join(HERE, 'out_*.txt'))))
quoted = ['%se%s%02d' % (a, '-' if b.startswith('-') else '+', abs(int(b)))
          for a, b in re.findall(r'(\d+(?:\.\d+)?) \\times 10\^\{(-?\d+)\}', section)]
quoted += re.findall(r'\$(\d+\.\d\d)\$', section)
missing = [q for q in quoted if q not in printed]
print('%d numbers in Section 12; not in any output: %s' % (len(quoted), ', '.join(missing) or 'none'))
```

Run: `python3 numbers_in_outputs.py`
Expected: `3 numbers in Section 12; not in any output: none`. If a number is listed, the notes quote it wrongly: copy it again from the output file.

- [ ] **Step 6: Update the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Section 3, replace criterion 1:

```markdown
1. **Tables.** The weight engine regenerates the stored tables of checks A and E, for $k = 1$ to $19$:
   - openConv `coeffs_smooth` within $2 \times 10^{-17}$ (absolute);
   - openAbel `coeffs_inv_sqrt_sing` and row 0 of the three `*_sing_large` tables, exactly;
   - openAbel `coeffs_inv_sqrt_diff_sq_lin_sing_small` for $n = 0$ to $128$, exactly.
```

with:

```markdown
1. **Tables.** The weight engine regenerates every stored table for $k = 1$ to $19$ (checks A, E and J), apart from two parts that the notebook built otherwise and the tests rebuild as they are (Section 9.6). The rounded weights equal the stored doubles, with three exceptions:
   - openConv `coeffs_smooth`, and its copy `coeffs_smooth_halfShift`, within $2 \times 10^{-17}$ (absolute);
   - the minimum-norm rows of openAbel's `coeffs_inv_sqrt_diff_sq_sing_small`, within $3 \times 10^{-16}$ of the row's largest entry;
   - entries that are zero in exact arithmetic, which the tables store as $0$ or below $10^{-150}$ and the weights give below $10^{-40}$.
```

The paragraph after it ("openAbel's tables are named as in 0.7.0. ...") stays.

In Section 4.1, replace the bullet:

```markdown
- It reproduces the stored openConv and openAbel tables (checks A and E).
```

with:

```markdown
- It reproduces every stored openConv and openAbel table (checks A, E and J).
```

Replace Section 9.6, from its first line after the heading to the line before `## 10. Planner`:

```markdown
The tests regenerate every stored table the rule reproduces (checks A to E).

Two groups of tables are not matched yet:

- The $\theta = \tfrac12$ tables: openAbel's `*_sing_small_half_shift` and openConv's `coeffs_smooth_halfShift`. They are not checked yet; M0 checks them.
- openAbel's `coeffs_inv_sqrt_diff_sq_sing_small` and `coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_small` for $n \le \lfloor k/2 \rfloor$. The notebook computed them by least squares in a different basis.

Where a table is not matched, the tests compare accuracy against closed forms instead.
```

with:

```markdown
The tests regenerate every stored table (checks A, E and J; criterion 1):

- openConv's `coeffs_smooth`, and its byte copy `coeffs_smooth_halfShift`: the smooth end with $S_+$, stored mirrored and without the endpoint's $\tfrac12$;
- openAbel's `coeffs_inv_sqrt_sing`: the end of $x^{-1/2}$ with $S_-$;
- openAbel's `coeffs_inv_sqrt_nonsing_small` and `coeffs_inv_sqrt_nonsing_large`: a grid end $N$ steps from the point of $x^{-1/2}$, after the point's own universal correction, stored as $\sqrt{N}\, d - \tfrac12 \delta_{j0}$ with $S_-$. The moments come from finite sums for $N \le 127$ and from the Euler-Maclaurin series of $(N + \xi)^{-1/2}$ at $N = 32512/i$; row 0 is the regular end;
- the three Abel families: `*_sing_small` at gaps $n = 0, \dots, 128$, `*_sing_small_half_shift` at gaps $n + \tfrac12$, and `*_sing_large` at $n = 32768/i$ from the large-$n$ series, with row 0 the limit $n \to \infty$.

Two parts of these tables come from other constructions, which the tests reproduce as they are:

- `coeffs_inv_sqrt_diff_sq_sing_small` for $n \le \lfloor k/2 \rfloor$: the notebook's minimum-norm weights for the basis $(r/h)^i$, $i = 1, \dots, k - 1$;
- row 0 of `coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_small`: the limit row at $y = 0$, weight $1$ on the node at $y$ (Section 8, math item 8).
```

In Section 14, replace the bullet:

```markdown
  - checks A to E as regression tests, with a sample in the default run and the full set in the slow job;
```

with:

```markdown
  - checks A to E and J as regression tests, with a sample in the default run and the full set in the slow job;
```

- [ ] **Step 7: Commit**

```bash
cd /home/ohaas/phd/openConv
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): every stored table is the rule (check J)"
```

### Task 3: Two-sided points inside the interval (check K, math item 1)

**Files:**
- Create: `notes/check_k.py`, `notes/out_k.txt`
- Modify: `notes/end-corrections.md` (Section 2, the note on interior points; new Section 12.2)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 6.5, the declarations note)

**Interfaces:**
- Consumes: from `mlib`: `pmap`, `s_plus`, `point_moments`, `weights`, `order_cell`, `quad_power`.
- Produces: `check_k.run()`.

- [ ] **Step 1: Run the check before it exists**

Run: `python3 checks.py K`
Expected: `ModuleNotFoundError: No module named 'check_k'`.

- [ ] **Step 2: Write the check**

Each kernel is written in the offset $\tau$ from the output ($r = y + \tau$ on Uniform, $r = y e^{\tau}$ on Log) as `Kt(y, tau)` with the data factor `F(y, tau)`, which includes $\varphi'$. A term is `(c, alpha, odd, log, sides)`: a smooth coefficient $c(y, \tau)$ times the declared factor $\lvert \tau \rvert^{\alpha}$ at $\tau = 0$ on the given sides. `R0` is the smooth rest of the kernel at $\tau = 0$, which the correction adds at a node on the point.

Create `notes/check_k.py`:

```python
"""Check K (math item 1): two-sided points inside the interval, one local problem with both sides."""
import mpmath as mp
from mlib import pmap, s_plus, point_moments, weights, order_cell, quad_power

KS = (2, 6, 10)
THETAS = (mp.mpf(0), mp.mpf(1)/2)
YS = (mp.mpf(3)/10, mp.mpf(17)/10)
KAPPA = mp.mpf(1)
R0_ATOMIC = mp.mpf(1)/10
H_UNIFORM = tuple(mp.mpf(1)/2**i for i in range(5, 9))   # 1/32 .. 1/256: k = 10 at theta = 1/2 needs them
H_MAPPED = H_UNIFORM


def gauss(y, tau):
    return mp.exp(-(y + tau)**2)


def on_log(f):
    """Data times phi' on a Log grid around y: F(tau) = f(y e^tau) y e^tau."""
    return lambda y, tau: f(y*mp.exp(tau))*y*mp.exp(tau)


def ellipk_log_part(tau):   # K(m) with m = sech^2(tau/2) is pi/(2 agm(1, tanh|tau/2|)), stable at tau -> 0
    """c(tau) with K_thin(tau) = c(tau) log|tau| + smooth: the log|m1| part of K(m), m1 = tanh^2(tau/2)."""
    return -8*mp.exp(tau)/(mp.pi*(1 + mp.exp(tau)))*mp.ellipk(mp.tanh(tau/2)**2)


def kuzmin(r):
    return 1/(2*mp.pi)*(r**2 + 1)**(-mp.mpf(3)/2)


def riesz(al):
    return dict(Kt=lambda y, t: abs(t)**(-al), F=gauss, terms=[(lambda y, t: 1, -al, False, False, (1, -1))],
                R0=lambda y: 0, dom=lambda y: (-10 - y, 10 - y), hs=H_UNIFORM, expect=1 - al, logs=0,
                ref=lambda y: mp.gamma((1 - al)/2)*mp.hyp1f1(al/2, mp.mpf(1)/2, -y**2),
                quad=lambda y: quad_power(lambda s: mp.exp(-(y - s)**2) + mp.exp(-(y + s)**2), -al))


# Each kernel in the offset tau from the output (r = y + tau, or r = y e^tau on Log): g(y) = int Kt F dtau.
# terms: (coefficient c(y, tau), alpha, odd, log, sides) of the declared factor |tau|^alpha at tau = 0.
# R0: the smooth rest of the kernel at tau = 0, which C adds at a node on the point (theta = 0).
KERNELS = {
    '4 kink': dict(
        Kt=lambda y, t: mp.exp(-KAPPA*abs(t)), F=gauss,
        terms=[(lambda y, t: -mp.sinh(KAPPA*t)/t if t else -KAPPA, 1, False, False, (1, -1))],
        R0=lambda y: 1, dom=lambda y: (-10 - y, 10 - y), hs=H_UNIFORM, expect=2, logs=0,
        ref=lambda y: mp.sqrt(mp.pi)/2*mp.exp(KAPPA**2/4)*(mp.exp(-KAPPA*y)*mp.erfc(KAPPA/2 - y)
                                                          + mp.exp(KAPPA*y)*mp.erfc(KAPPA/2 + y)),
        quad=lambda y: mp.quad(lambda r: mp.exp(-KAPPA*abs(y - r) - r**2), [-mp.inf, y, mp.inf])),
    '4 pieces': dict(
        Kt=lambda y, t: mp.exp(-KAPPA*abs(t)), F=gauss,
        terms=[(lambda y, t: mp.exp(KAPPA*t), 0, False, False, (-1,)),
               (lambda y, t: mp.exp(-KAPPA*t), 0, False, False, (1,))],
        R0=lambda y: 0, dom=lambda y: (-10 - y, 10 - y), hs=H_UNIFORM, expect=1, logs=0,
        ref=lambda y: mp.sqrt(mp.pi)/2*mp.exp(KAPPA**2/4)*(mp.exp(-KAPPA*y)*mp.erfc(KAPPA/2 - y)
                                                          + mp.exp(KAPPA*y)*mp.erfc(KAPPA/2 + y)),
        quad=lambda y: mp.quad(lambda r: mp.exp(-KAPPA*abs(y - r) - r**2), [-mp.inf, y, mp.inf])),
    '7 riesz 1/2': riesz(mp.mpf(1)/2),
    '7 riesz 0.9': riesz(mp.mpf(9)/10),
    '9 log': dict(
        Kt=lambda y, t: mp.log(abs(t)), F=gauss, terms=[(lambda y, t: 1, 0, False, True, (1, -1))],
        R0=lambda y: 0, dom=lambda y: (-10 - y, 10 - y), hs=H_UNIFORM, expect=1, logs=1,
        ref=lambda y: mp.diff(lambda b: mp.gamma((1 + b)/2)*mp.hyp1f1(-b/2, mp.mpf(1)/2, -y**2), 0),
        quad=lambda y: mp.quad(lambda r: mp.log(abs(y - r))*mp.exp(-r**2), [-mp.inf, y, mp.inf])),
    '10 hilbert': dict(
        Kt=lambda y, t: -1/(mp.pi*t), F=gauss, terms=[(lambda y, t: -1/mp.pi, -1, True, False, (1, -1))],
        R0=lambda y: 0, dom=lambda y: (-10 - y, 10 - y), hs=H_UNIFORM, expect=0, logs=0,
        ref=lambda y: mp.exp(-y**2)*mp.erfi(y),
        quad=lambda y: mp.quad(lambda s: (mp.exp(-(y - s)**2) - mp.exp(-(y + s)**2))/s, [0, mp.inf])/mp.pi),
    '17 kramers-kronig, Log': dict(
        Kt=lambda y, t: 1/(mp.pi*y*mp.sinh(t)), F=on_log(lambda r: r*mp.exp(-r**2)),
        terms=[(lambda y, t: t/(mp.pi*y*mp.sinh(t)) if t else 1/(mp.pi*y), -1, True, False, (1, -1))],
        R0=lambda y: 0, dom=lambda y: (mp.log(mp.mpf(10)**-12/y), mp.log(10/y)), hs=H_MAPPED, expect=0, logs=0,
        ref=lambda y: 1/mp.sqrt(mp.pi) - y*mp.exp(-y**2)*mp.erfi(y),
        quad=lambda y: _pv_kk(y)),
    '18 pieces, Log': dict(
        Kt=lambda y, t: (1 if t < 0 else mp.exp(-t))/y, F=on_log(lambda r: r**2*mp.exp(-r**2)),
        terms=[(lambda y, t: 1/y, 0, False, False, (-1,)), (lambda y, t: mp.exp(-t)/y, 0, False, False, (1,))],
        R0=lambda y: 0, dom=lambda y: (mp.log(mp.mpf(10)**-12/y), mp.log(10/y)), hs=H_MAPPED, expect=1, logs=0,
        ref=lambda y: mp.sqrt(mp.pi)*mp.erf(y)/(4*y),
        quad=lambda y: mp.quad(lambda r: r**2*mp.exp(-r**2)/max(r, y), [0, y, mp.inf])),
    '20 thin disc, Log': dict(
        Kt=lambda y, t: 2*mp.pi*mp.exp(t)/((1 + mp.exp(t))*mp.agm(1, mp.tanh(abs(t)/2))), F=on_log(kuzmin),
        terms=[(lambda y, t: ellipk_log_part(t), 0, False, True, (1, -1))],
        R0=lambda y: 6*mp.log(2), dom=lambda y: (mp.log(mp.mpf(10)**-18/y), mp.log(mp.mpf(10)**18/y)),
        hs=H_MAPPED, expect=1, logs=1, ref=lambda y: 1/mp.sqrt(y**2 + 1),
        quad=lambda y: mp.quad(lambda t: KERNELS['20 thin disc, Log']['Kt'](y, t)*on_log(kuzmin)(y, t),
                               [mp.log(mp.mpf(10)**-18/y), 0, mp.log(mp.mpf(10)**18/y)])),
    '19 pieces, Atomic': dict(expect=1, logs=0, hs=H_MAPPED, ref=None,
                              quad=lambda y: mp.quad(lambda r: _screened(y, r)*r**2*mp.exp(-r**2), [0, y, mp.inf])),
}


def _pv_kk(y):
    G = lambda r: 2/mp.pi*r*r*mp.exp(-r**2)/(r + y)
    return (mp.quad(lambda r: (G(r) - G(y))/(r - y), [0, y, 2*y])
            + mp.quad(lambda r: G(r)/(r - y), [2*y, mp.inf]))


def _screened(y, r):
    """Kernel 19 with l = 0: sinh(kappa r_<) e^(-kappa r_>)/(kappa r y)."""
    lo, hi = min(r, y), max(r, y)
    return mp.sinh(KAPPA*lo)*mp.exp(-KAPPA*hi)/(KAPPA*r*y) if r else mp.exp(-KAPPA*y)/y


def corrections(terms, y, theta, h, F, k):
    """Sum over the terms of h^(1 + alpha) sum_{j in S} (d_j [log h] + e_j) c(tau_j) F_j."""
    st, C = s_plus(k), 0
    for c, alpha, odd, log, sides in terms:
        u = [c(y, (j + theta)*h)*F[j] for j in st]
        d = weights(point_moments(alpha, theta, k, sides, odd), st, theta)
        s = mp.fsum(a*b for a, b in zip(d, u))*(mp.log(h) if log else 1)
        if log:
            e = weights(point_moments(alpha, theta, k, sides, odd, log=True), st, theta)
            s += mp.fsum(a*b for a, b in zip(e, u))
        C += h**(1 + alpha)*s
    return C


def rule(name, y, theta, h):
    """{k: (corrected sum, h sum |Kt F|)} at one output, nodes tau_j = (j + theta) h."""
    K = KERNELS[name]
    lo, hi = K['dom'](y)
    js = range(int(mp.ceil(lo/h - theta)), int(mp.floor(hi/h - theta)) + 1)
    F = {j: K['F'](y, (j + theta)*h) for j in js}
    KF = [K['Kt'](y, (j + theta)*h)*F[j] for j in js if j + theta != 0]
    base = h*mp.fsum(KF) + (h*K['R0'](y)*F[0] if theta == 0 else 0)
    scale = h*mp.fsum(abs(v) for v in KF)
    return {k: (base + corrections(K['terms'], y, theta, h, F, k), scale) for k in KS}


def rule_atomic(y, theta, h):
    """Kernel 19 on r = r0 (e^t - 1), t_j = j h: the pieces at the output s = (n - theta) h near y, and the
    alpha = 0 end at t = 0 with the inside stencil 0..k-1. Also returns the output y = r(s) under 'y'."""
    r = lambda t: R0_ATOMIC*mp.expm1(t)
    n = int(mp.nint(mp.log(1 + y/R0_ATOMIC)/h + theta))
    s = (n - theta)*h
    y = r(s)
    J = int(mp.log(1 + 10/R0_ATOMIC)/h) + 1
    F = {j: r(j*h)**2*mp.exp(-r(j*h)**2)*R0_ATOMIC*mp.exp(j*h) for j in range(J + 1)}
    KF = [_screened(y, r(j*h))*F[j] for j in range(1, J + 1) if j*h != s]
    base = h*mp.fsum(KF)
    cL = lambda yy, tau: mp.sinh(KAPPA*r(s + tau))*mp.exp(-KAPPA*y)/(KAPPA*r(s + tau)*y)   # both pieces continued
    cR = lambda yy, tau: mp.sinh(KAPPA*y)*mp.exp(-KAPPA*r(s + tau))/(KAPPA*r(s + tau)*y)   # across the site
    terms = [(cL, 0, False, False, (-1,)), (cR, 0, False, False, (1,))]
    out = {}
    for k in KS:
        Fs = {j: F[n + j] for j in s_plus(k)}   # stencil nodes n + j sit at tau = (j + theta) h
        C = corrections(terms, y, theta, h, Fs, k)
        end = weights(point_moments(0, 0, k, sides=(1,)), list(range(k)))
        C += h*mp.fsum(end[j]*_screened(y, r(j*h))*F[j] for j in range(k))
        out[k] = (base + C, h*mp.fsum(abs(v) for v in KF))
    out['y'] = y
    return out


def job(args):
    name, y, theta = args
    errs = {k: [] for k in KS}
    K = KERNELS[name]
    for h in K['hs']:
        res = rule_atomic(y, theta, h) if name.endswith('Atomic') else rule(name, y, theta, h)
        yy = res.pop('y', y)
        ref = K['ref'](yy) if K['ref'] else K['quad'](yy)
        for k in KS:
            Q, scale = res[k]
            errs[k].append(abs(Q - ref)/max(abs(ref), scale)/abs(mp.log(h))**K['logs'])
    return errs


def run():
    print('K. Item 1: two-sided points inside the interval; observed orders from h = 1/32 to 1/256')
    print('   closed-form references against quadrature at y = 0.3 and 1.7:')
    for name, K in KERNELS.items():
        if K['ref']:
            diff = max(abs(K['ref'](y) - K['quad'](y))/abs(K['ref'](y)) for y in YS)
            print('      %-24s max rel diff %.0e' % (name, diff))
    jobs = [(name, y, th) for name in KERNELS for y in YS for th in THETAS]
    res = dict(zip(jobs, pmap(job, jobs)))
    print('   kernel                    theta     y   k  expected: last two observed orders (err at h = 1/256)')
    for name, K in KERNELS.items():
        for th in THETAS:
            for y in YS:
                e = res[(name, y, th)]
                for k in KS:
                    print('   %-24s %4s %5s  %2d  %s' % (name, mp.nstr(th, 2), mp.nstr(y, 2), k,
                                                         order_cell(e[k], K['hs'], k + K['expect'])))
```

- [ ] **Step 3: Run it**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py K > out_k.txt 2>&1; cat out_k.txt`
Expected, in a few seconds:

```text
K. Item 1: two-sided points inside the interval; observed orders from h = 1/32 to 1/256
   closed-form references against quadrature at y = 0.3 and 1.7:
      4 kink                   max rel diff 3e-41
      4 pieces                 max rel diff 3e-41
      7 riesz 1/2              max rel diff 1e-41
      7 riesz 0.9              max rel diff 2e-41
      9 log                    max rel diff 0e+00
      10 hilbert               max rel diff 3e-41
      17 kramers-kronig, Log   max rel diff 6e-41
      18 pieces, Log           max rel diff 0e+00
      20 thin disc, Log        max rel diff 2e-36
   kernel                    theta     y   k  expected: last two observed orders (err at h = 1/256)
   4 kink                    0.0   0.3   2  4:  4.00  4.00 (2e-12) ok
   4 kink                    0.0   0.3   6  8:  8.00  8.00 (2e-22) ok
   4 kink                    0.0   0.3  10  12: 11.99 12.00 (1e-32) ok
   4 kink                    0.0   1.7   2  4:  4.00  4.00 (3e-12) ok
   4 kink                    0.0   1.7   6  8:  8.00  8.00 (5e-22) ok
   4 kink                    0.0   1.7  10  12: 12.00 12.00 (4e-31) ok
   4 kink                    0.5   0.3   2  4:  3.98  3.99 (6e-12) ok
   4 kink                    0.5   0.3   6  8:  7.90  7.95 (1e-21) ok
   4 kink                    0.5   0.3  10  12: 12.64 12.48 (2e-31) ok
   4 kink                    0.5   1.7   2  4:  3.98  3.99 (7e-12) ok
   4 kink                    0.5   1.7   6  8:  7.98  7.99 (3e-21) ok
   4 kink                    0.5   1.7  10  12: 12.03 12.02 (4e-30) ok
   4 pieces                  0.0   0.3   2  3:  3.01  3.01 (5e-09) ok
   4 pieces                  0.0   0.3   6  7:  7.01  7.00 (5e-18) ok
   4 pieces                  0.0   0.3  10  11: 11.00 11.00 (1e-26) ok
   4 pieces                  0.0   1.7   2  3:  2.98  2.99 (5e-09) ok
   4 pieces                  0.0   1.7   6  7:  6.96  6.98 (2e-18) ok
   4 pieces                  0.0   1.7  10  11: 10.99 10.99 (1e-26) ok
   4 pieces                  0.5   0.3   2  3:  3.02  3.01 (5e-09) ok
   4 pieces                  0.5   0.3   6  7:  7.01  7.00 (1e-18) ok
   4 pieces                  0.5   0.3  10  11: 11.00 11.00 (2e-27) ok
   4 pieces                  0.5   1.7   2  3:  2.97  2.99 (5e-09) ok
   4 pieces                  0.5   1.7   6  7:  6.94  6.97 (5e-19) ok
   4 pieces                  0.5   1.7  10  11: 10.98 10.99 (2e-27) ok
   7 riesz 1/2               0.0   0.3   2  2.5:  2.50  2.50 (1e-08) ok
   7 riesz 1/2               0.0   0.3   6  6.5:  6.50  6.50 (1e-18) ok
   7 riesz 1/2               0.0   0.3  10  10.5: 10.50 10.50 (9e-28) ok
   7 riesz 1/2               0.0   1.7   2  2.5:  2.50  2.50 (8e-09) ok
   7 riesz 1/2               0.0   1.7   6  6.5:  6.50  6.50 (1e-18) ok
   7 riesz 1/2               0.0   1.7  10  10.5: 10.50 10.50 (6e-28) ok
   7 riesz 1/2               0.5   0.3   2  2.5:  2.48  2.49 (2e-07) ok
   7 riesz 1/2               0.5   0.3   6  6.5:  6.42  6.46 (3e-17) ok
   7 riesz 1/2               0.5   0.3  10  10.5: 10.18 10.36 (3e-26) ok
   7 riesz 1/2               0.5   1.7   2  2.5:  2.48  2.49 (1e-07) ok
   7 riesz 1/2               0.5   1.7   6  6.5:  6.49  6.50 (4e-17) ok
   7 riesz 1/2               0.5   1.7  10  10.5: 10.27 10.39 (2e-26) ok
   7 riesz 0.9               0.0   0.3   2  2.1:  2.10  2.10 (5e-08) ok
   7 riesz 0.9               0.0   0.3   6  6.1:  6.10  6.10 (5e-18) ok
   7 riesz 0.9               0.0   0.3  10  10.1: 10.10 10.10 (4e-27) ok
   7 riesz 0.9               0.0   1.7   2  2.1:  2.10  2.10 (1e-07) ok
   7 riesz 0.9               0.0   1.7   6  6.1:  6.10  6.10 (2e-17) ok
   7 riesz 0.9               0.0   1.7  10  10.1: 10.10 10.10 (1e-26) ok
   7 riesz 0.9               0.5   0.3   2  2.1:  2.08  2.09 (4e-06) ok
   7 riesz 0.9               0.5   0.3   6  6.1:  6.03  6.06 (7e-16) ok
   7 riesz 0.9               0.5   0.3  10  10.1:  9.78  9.96 (7e-25) ok
   7 riesz 0.9               0.5   1.7   2  2.1:  2.08  2.09 (1e-05) ok
   7 riesz 0.9               0.5   1.7   6  6.1:  6.09  6.10 (3e-15) ok
   7 riesz 0.9               0.5   1.7  10  10.1:  9.87  9.99 (2e-24) ok
   9 log                     0.0   0.3   2  3:  3.25  3.21 (3e-10) ok
   9 log                     0.0   0.3   6  7:  7.25  7.21 (4e-20) ok
   9 log                     0.0   0.3  10  11: 11.25 11.21 (3e-29) ok
   9 log                     0.0   1.7   2  3:  3.23  3.19 (2e-10) ok
   9 log                     0.0   1.7   6  7:  7.23  7.19 (3e-20) ok
   9 log                     0.0   1.7  10  11: 11.23 11.20 (1e-29) ok
   9 log                     0.5   0.3   2  3:  3.21  3.19 (2e-09) ok
   9 log                     0.5   0.3   6  7:  7.15  7.16 (5e-19) ok
   9 log                     0.5   0.3  10  11: 10.90 11.06 (5e-28) ok
   9 log                     0.5   1.7   2  3:  3.21  3.18 (1e-09) ok
   9 log                     0.5   1.7   6  7:  7.22  7.19 (4e-19) ok
   9 log                     0.5   1.7  10  11: 10.99 11.09 (3e-28) ok
   10 hilbert                0.0   0.3   2  2:  2.20  2.18 (1e-06) ok
   10 hilbert                0.0   0.3   6  6:  6.17  6.16 (3e-16) ok
   10 hilbert                0.0   0.3  10  10: 10.07 10.12 (3e-25) ok
   10 hilbert                0.0   1.7   2  2:  2.06  2.06 (2e-06) ok
   10 hilbert                0.0   1.7   6  6:  6.06  6.06 (9e-16) ok
   10 hilbert                0.0   1.7  10  10:  9.96 10.01 (6e-25) ok
   10 hilbert                0.5   0.3   2  2:  0.16  0.14 (1e-42) rounding
   10 hilbert                0.5   0.3   6  6:  0.16  0.14 (1e-42) rounding
   10 hilbert                0.5   0.3  10  10:  0.16  0.14 (1e-42) rounding
   10 hilbert                0.5   1.7   2  2: -0.94  0.06 (2e-41) rounding
   10 hilbert                0.5   1.7   6  6: -0.94  0.06 (2e-41) rounding
   10 hilbert                0.5   1.7  10  10: -0.94  0.06 (2e-41) rounding
   17 kramers-kronig, Log    0.0   0.3   2  2:  2.16  2.14 (1e-06) ok
   17 kramers-kronig, Log    0.0   0.3   6  6:  6.16  6.14 (5e-16) ok
   17 kramers-kronig, Log    0.0   0.3  10  10: 10.17 10.15 (2e-24) ok
   17 kramers-kronig, Log    0.0   1.7   2  2:  2.27  2.21 (1e-06) ok
   17 kramers-kronig, Log    0.0   1.7   6  6:  6.79  6.59 (3e-15) ok
   17 kramers-kronig, Log    0.0   1.7  10  10: 10.15 10.15 (5e-21) ok
   17 kramers-kronig, Log    0.5   0.3   2  2:  0.16  0.10 (2e-36) rounding
   17 kramers-kronig, Log    0.5   0.3   6  6:  0.16  0.10 (2e-36) rounding
   17 kramers-kronig, Log    0.5   0.3  10  10:  0.16  0.10 (2e-36) rounding
   17 kramers-kronig, Log    0.5   1.7   2  2:  0.18  0.12 (2e-37) rounding
   17 kramers-kronig, Log    0.5   1.7   6  6:  0.18  0.12 (2e-37) rounding
   17 kramers-kronig, Log    0.5   1.7  10  10:  0.18  0.12 (2e-37) rounding
   18 pieces, Log            0.0   0.3   2  3:  3.01  3.01 (2e-09) ok
   18 pieces, Log            0.0   0.3   6  7:  7.07  7.03 (5e-19) ok
   18 pieces, Log            0.0   0.3  10  11: 10.96 10.99 (4e-27) ok
   18 pieces, Log            0.0   1.7   2  3:  3.00  3.00 (1e-08) ok
   18 pieces, Log            0.0   1.7   6  7:  7.01  7.01 (2e-16) ok
   18 pieces, Log            0.0   1.7  10  11: 11.16 11.08 (6e-24) ok
   18 pieces, Log            0.5   0.3   2  3:  3.02  3.01 (2e-09) ok
   18 pieces, Log            0.5   0.3   6  7:  7.10  7.05 (1e-19) ok
   18 pieces, Log            0.5   0.3  10  11: 10.95 10.98 (5e-28) ok
   18 pieces, Log            0.5   1.7   2  3:  3.00  3.00 (1e-08) ok
   18 pieces, Log            0.5   1.7   6  7:  7.02  7.01 (4e-17) ok
   18 pieces, Log            0.5   1.7  10  11: 11.22 11.12 (9e-25) ok
   20 thin disc, Log         0.0   0.3   2  3:  3.22  3.19 (3e-11) ok
   20 thin disc, Log         0.0   0.3   6  7:  7.31  7.22 (2e-23) ok
   20 thin disc, Log         0.0   0.3  10  11: 11.23 11.19 (1e-29) ok
   20 thin disc, Log         0.0   1.7   2  3:  3.22  3.19 (3e-11) ok
   20 thin disc, Log         0.0   1.7   6  7:  7.22  7.19 (1e-20) ok
   20 thin disc, Log         0.0   1.7  10  11: 11.22 11.19 (1e-28) ok
   20 thin disc, Log         0.5   0.3   2  3:  3.21  3.19 (2e-10) ok
   20 thin disc, Log         0.5   0.3   6  7:  8.15  8.01 (1e-21) ok
   20 thin disc, Log         0.5   0.3  10  11: 11.33 11.25 (2e-28) ok
   20 thin disc, Log         0.5   1.7   2  3:  3.18  3.17 (3e-10) ok
   20 thin disc, Log         0.5   1.7   6  7:  7.25  7.21 (2e-19) ok
   20 thin disc, Log         0.5   1.7  10  11: 11.15 11.16 (2e-27) ok
   19 pieces, Atomic         0.0   0.3   2  3:  3.03  3.00 (9e-09) ok
   19 pieces, Atomic         0.0   0.3   6  7:  7.10  6.99 (7e-18) ok
   19 pieces, Atomic         0.0   0.3  10  11: 11.56 10.96 (1e-26) ok
   19 pieces, Atomic         0.0   1.7   2  3:  3.00  3.00 (6e-08) ok
   19 pieces, Atomic         0.0   1.7   6  7:  7.00  7.00 (8e-16) ok
   19 pieces, Atomic         0.0   1.7  10  11: 11.07 11.04 (5e-23) ok
   19 pieces, Atomic         0.5   0.3   2  3:  3.01  3.02 (9e-09) ok
   19 pieces, Atomic         0.5   0.3   6  7:  6.89  7.08 (5e-19) ok
   19 pieces, Atomic         0.5   0.3  10  11: 10.58 10.94 (4e-27) ok
   19 pieces, Atomic         0.5   1.7   2  3:  2.99  2.99 (6e-08) ok
   19 pieces, Atomic         0.5   1.7   6  7:  6.99  6.99 (2e-16) ok
   19 pieces, Atomic         0.5   1.7  10  11: 11.02 11.01 (7e-24) ok
```

Every row ends in `ok` or `rounding`. The `rounding` rows are kernels 10 and 17 at $\theta = \tfrac12$: there every moment of the principal value vanishes, the corrections are zero, and the plain sum is exact to rounding.

- [ ] **Step 4: Record the numbers in the notes**

In `notes/end-corrections.md`, Section 2, replace the note:

```markdown
**Not yet checked.** A singularity at an interior point, such as $|r - y|^{\alpha}$ with data on both sides, should get one correction per side with a shared stencil.
```

with:

```markdown
**Checked since** (Section 12.2). A singularity at an interior point, such as $|r - y|^{\alpha}$ with data on both sides, gets one correction per side with a shared stencil, and reaches the predicted order.
```

Append to notes Section 12, after Section 12.1:

```markdown
### 12.2 Two-sided points inside the interval (check K, math item 1)

**Question.** Does one local problem with both sides and a shared stencil give the predicted order at a declared point inside the interval, for each kernel of math item 1? And which declaration does each kernel need?

**Setup.** Outputs at $y = 0.3$ and $1.7$, on a node ($\theta = 0$) and halfway between nodes ($\theta = \tfrac12$); $k = 2, 6, 10$; $h = 1/32$ to $1/256$. The difference kernels run on Uniform with $f = e^{-r^2}$ on $[-10, 10]$. Kernels 17, 18 and 20 run on Log with $f = r e^{-r^2}$, $r^2 e^{-r^2}$ and the Kuzmin disc $\Sigma = (2\pi)^{-1} (1 + r^2)^{-3/2}$; the grid covers $r$ from $10^{-12}$ to $10$, and from $10^{-18}$ to $10^{18}$ for the disc. Kernel 19 ($l = 0$, $\kappa = 1$) runs on Atomic with $r_0 = 0.1$ and $f = r^2 e^{-r^2}$; the regular end at $r = 0$ gets its own correction, and the reference is quadrature. The closed forms of the other kernels agree with quadrature to $6 \times 10^{-41}$, the disc to $2 \times 10^{-36}$.

The observed order is the last one, from $h = 1/128$ to $1/256$, as the smallest and largest value over $y$ and $\theta$:

| kernel | declaration at $y$ | predicted | observed, $k = 2$ | $k = 6$ | $k = 10$ | error at $h = 1/256$, $k = 10$ |
|---|---|---|---|---|---|---|
| 4 | kink: $-\sinh(\kappa \tau)/\tau$ times $\lvert \tau \rvert$, smooth rest $1$ | $k + 2$ | $3.99$ to $4.00$ | $7.95$ to $8.00$ | $12.00$ to $12.48$ | $1 \times 10^{-32}$ to $4 \times 10^{-30}$ |
| 4 | two pieces: $e^{\kappa \tau}$ left, $e^{-\kappa \tau}$ right | $k + 1$ | $2.99$ to $3.01$ | $6.97$ to $7.00$ | $10.99$ to $11.00$ | $2 \times 10^{-27}$ to $1 \times 10^{-26}$ |
| 7, $\alpha = \tfrac12$ | $\lvert \tau \rvert^{-1/2}$ | $k + \tfrac12$ | $2.49$ to $2.50$ | $6.46$ to $6.50$ | $10.36$ to $10.50$ | $6 \times 10^{-28}$ to $3 \times 10^{-26}$ |
| 7, $\alpha = 0.9$ | $\lvert \tau \rvert^{-0.9}$ | $k + 0.1$ | $2.09$ to $2.10$ | $6.06$ to $6.10$ | $9.96$ to $10.10$ | $4 \times 10^{-27}$ to $2 \times 10^{-24}$ |
| 9 | $\log \lvert \tau \rvert$ | $k + 1$ | $3.18$ to $3.21$ | $7.16$ to $7.21$ | $11.06$ to $11.21$ | $1 \times 10^{-29}$ to $5 \times 10^{-28}$ |
| 10, $\theta = 0$ | $1/\tau$, principal value | $k$ | $2.06$ to $2.18$ | $6.06$ to $6.16$ | $10.01$ to $10.12$ | $3 \times 10^{-25}$ to $6 \times 10^{-25}$ |
| 17 on Log, $\theta = 0$ | $1/\tau$, principal value | $k$ | $2.14$ to $2.21$ | $6.14$ to $6.59$ | $10.15$ | $2 \times 10^{-24}$ to $5 \times 10^{-21}$ |
| 18 on Log | two pieces | $k + 1$ | $3.00$ to $3.01$ | $7.01$ to $7.05$ | $10.98$ to $11.12$ | $5 \times 10^{-28}$ to $6 \times 10^{-24}$ |
| 19 on Atomic | two pieces | $k + 1$ | $2.99$ to $3.02$ | $6.99$ to $7.08$ | $10.94$ to $11.04$ | $4 \times 10^{-27}$ to $5 \times 10^{-23}$ |
| 20 on Log | $\log \lvert \tau \rvert$ times a coefficient from $K$, smooth rest $6 \log 2$ | $k + 1$ | $3.17$ to $3.19$ | $7.19$ to $8.01$ | $11.16$ to $11.25$ | $1 \times 10^{-29}$ to $2 \times 10^{-27}$ |

Here $\tau$ is the offset from the output in the grid coordinate: $r - y$ on Uniform, $\log(r/y)$ on Log, $t - s$ on Atomic. On Log and Atomic the factor $\mathrm{d}r/\mathrm{d}t$ goes with the data. The errors of 9 and 20 are divided by $\lvert \log h \rvert$.

- At $\theta = \tfrac12$ every moment of $1/\tau$ vanishes, so kernels 10 and 17 need no correction there, and the plain sum is exact to rounding: $10^{-42}$ to $2 \times 10^{-36}$.
- Kernel 4 is $\cosh(\kappa \tau) - \sinh(\kappa \lvert \tau \rvert)$, and $\sinh(\kappa \lvert \tau \rvert) = (\sinh(\kappa \tau)/\tau) \lvert \tau \rvert$. Declared this way the kink is a factor $\lvert \tau \rvert$ with $\alpha = 1$, which gains one order over two pieces.
- Kernel 20 on Log is $2\pi e^{\tau} / \bigl((1 + e^{\tau})\, \mathrm{agm}(1, \tanh \lvert \tau/2 \rvert)\bigr)$, since $m = \operatorname{sech}^2(\tau/2)$ and $K(m) = \pi / (2\, \mathrm{agm}(1, \sqrt{1 - m}))$, which stays accurate as $m \to 1$. The coefficient of $\log \lvert \tau \rvert$ is $-8 e^{\tau} K(\tanh^2(\tau/2)) / (\pi (1 + e^{\tau}))$, which is $-2$ at $\tau = 0$; the smooth rest there is $6 \log 2$.
- On Log the point $-y$ of kernels 17 and 20 lies at $\tau = \mathrm{i}\pi$, so it needs no correction.

**Verdict.** Math item 1 passes: every kernel reaches its predicted order for $k$ up to $10$, at both $\theta$ and both $y$. No kernel leaves v1. The declarations are those of the table.
```

- [ ] **Step 5: Check the quoted numbers against the output**

Run: `python3 numbers_in_outputs.py`
Expected: `85 numbers in Section 12; not in any output: none`.

- [ ] **Step 6: Update the spec**

In Section 6.5, replace the note:

```markdown
- **Declarations.** Kernels 18 and 19 are declared as two pieces with their own support (rule 5). For the kernels of math item 1 (4, 7, 9, 10 and 17 to 20), that check fixes the declaration.
```

with:

```markdown
- **Declarations.** Check K (math item 1) fixed them. Kernel 4 is declared as a kink (rule 5): `value` gives the kernel, and the term $-\sinh(\kappa (r - y))/(r - y)$ times `power(1, at=y)` carries the kink, which gives order $k + 2$; as two pieces it would give $k + 1$. Kernels 18 and 19 are declared as two pieces with their own support. Kernels 7, 9, 10, 17 and 20 are declared by their factor at $y$; kernel 20 takes the coefficient of $\log \lvert r - y \rvert$ from $K(m)$ and the rest from `value`. On a Log grid the point $-y$ of kernels 17 and 20 lies at $t = s + \mathrm{i}\pi$, far from the axis.
```

- [ ] **Step 7: Commit**

```bash
cd /home/ohaas/phd/openConv
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): declarations of the item 1 kernels (check K)"
```

### Task 4: Complex points near the axis (check L, math item 2)

**Files:**
- Create: `notes/check_l.py`, `notes/out_l.txt`
- Modify: `notes/end-corrections.md` (Section 6, the relation to Wu (2024); new Section 12.3)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 10, step 7; Section 13, the warnings; Section 14, the planner tests and the accuracy matrix)

**Interfaces:**
- Consumes: from `mlib`: `pmap`, `s_plus`, `first_node`, `solve`, `weights`, `order_cell`, `dot64`.
- Produces: `check_l.run()`, and for check P (Task 8): `plana_bp(F, a, head=(), tail=())`, Abel-Plana with breakpoints in both integrals; `pair_points(delta, lam, a)`, the breakpoints for a pair of complex points at $\delta \pm \mathrm{i}\lambda$, returned as `(head, tail)`; `lorentz_side(a, lam, n)`, the moments $Z_m$, $m < n$, of $1/(\xi^2 + \lambda^2)$ on the nodes $a + i$, $i \ge 0$; `guard(lam)`, the guard digits for `lorentz_side`.

- [ ] **Step 1: Run the check before it exists**

Run: `python3 checks.py L`
Expected: `ModuleNotFoundError: No module named 'check_l'`.

- [ ] **Step 2: Write the check**

Math item 2 asks whether the weights of the Lorentzian (kernel 2) and the soft Coulomb kernel (kernel 3) agree with Wu's digamma coefficients, and whether their accuracy stays uniform as their complex points approach the axis. On a Uniform grid the points $y \pm \mathrm{i} a$ and $y \pm \mathrm{i} \varepsilon$ lie $\lambda = a/h$ or $\varepsilon/h$ steps from it. In grid units the kernels are $(\lambda/\pi)\, w$ with $w = 1/(\xi^2 + \lambda^2)$, and $w = (\xi^2 + \lambda^2)^{-1/2}$. The check runs $\lambda = 10$ down to $10^{-4}$:

- `l1_job` computes the one-sided moments of the Lorentzian from digamma and Hurwitz $\zeta$ (`lorentz_side`) and compares them with Abel-Plana with breakpoints near the poles (`plana_bp`, `pair_points`), both at $40 + G$ digits with $G$ from `guard`. It also measures what the moments lose at 40 digits without $G$, and how much that changes $C$. `wu_p` gives Wu's $p_{m,s}$ (eq. 35 of arXiv:2409.19192v2), which `run_l1` compares with the two-sided moments.
- `evaluate` applies the weights of both kernels to $f = e^{-r^2}$ on $[-9, 9]$ at $y = 0.3$ and $1.7$, for $k = 2, 6, 10$ and $\theta = 0, \tfrac12$, against the Voigt function (`voigt`) and quadrature (`soft_quad`). The moments leave out a node on the site. At $\theta = 0$ the check rounds the result to double in two ways: `naive64` keeps that node in $T$, and `merged64` leaves it out, with $C$ carrying its kernel value. `status` labels the errors over $\lambda$ `uniform` (within 10 times the error at $\lambda = 1$), `bounded` (not, but growing less than 1.5 times over the last decade) or `GROWS`. `interpolation_limit` gives the error of interpolating $f$ at $y$ from the $k$ stencil nodes, the limit at $\theta = \tfrac12$.
- `orders_job` holds $a$ or $\varepsilon$ at $10^{-4}$, $0.01$ and $0.04$ and runs $h = 1/16$ to $1/128$. The Lorentzian's factor $\lambda = a/h$ lowers its expected order to $k - 1$.

Create `notes/check_l.py`:

```python
"""Check L (math item 2): complex points near the axis, kernels 2 and 3 on Uniform, uniform as lambda -> 0."""
import time
import mpmath as mp
from mlib import pmap, s_plus, first_node, solve, weights, order_cell, dot64

M = 19   # moments m < 19 serve every order k = 1..19
KS = (2, 6, 10)
THETAS = (mp.mpf(0), mp.mpf(1)/2)
YS = (mp.mpf(3)/10, mp.mpf(17)/10)
LAMS = tuple(mp.mpf(10)**(1 - i) for i in range(6))   # 10, 1, 0.1, 0.01, 1e-3, 1e-4
H_FIX = mp.mpf(1)/32
H_ORDER = tuple(mp.mpf(1)/2**i for i in range(4, 8))   # 1/16 .. 1/128
CS = (mp.mpf(10)**-4, mp.mpf(10)**-2, mp.mpf(4)/100)   # a or eps held fixed for the orders
R_DATA = 9   # exp(-r^2) < 7e-36 beyond


def plana_bp(F, a, head=(), tail=()):
    """mlib.plana (alpha = 0) with breakpoints: head at near-singular points in (0, a), tail near the heights
    of singular points close to the line Re x = a."""
    a = mp.mpf(a)
    hp = [mp.mpf(0)] + sorted(x for x in head if 0 < x < a) + [a]
    tp = [mp.mpf(0)] + sorted(t for t in tail if t > 0) + [mp.inf]
    head_int = mp.quad(F, hp)
    tail_int = mp.quad(lambda t: mp.im(F(a + 1j*t))/mp.expm1(2*mp.pi*t), tp)
    return F(a)/2 - 2*tail_int - head_int


def pair_points(delta, lam, a):
    """Breakpoints for Abel-Plana on the nodes a + i when w is singular at delta +- i lam, with delta < a."""
    head = [delta + s*lam*mp.mpf(10)**i for s in (-1, 1) for i in range(12)] + [delta]
    tail = [lam + c*(a - delta) for c in (-4, -2, -1, 0, 1, 2, 4)]
    return head, tail


def lorentz_side(a, lam, n):
    """Z_m, m < n, of w = 1/(xi^2 + lam^2) on the nodes a + i, i >= 0: digamma and Hurwitz zeta."""
    p = mp.digamma(a + 1j*lam)
    Z = [mp.im(p)/lam - mp.pi/(2*lam), mp.log(lam) - mp.re(p)]
    for m in range(2, n):   # xi^m w = xi^(m - 2) - lam^2 xi^(m - 2) w
        Z.append(mp.zeta(2 - m, a) - lam**2*Z[m - 2])
    return Z[:n]


def soft_side(a, lam, n):
    """Z_m, m < n, of w = (xi^2 + lam^2)^(-1/2) on the nodes a + i, i >= 0, by Abel-Plana."""
    head, tail = pair_points(0, lam, a)
    return [plana_bp(lambda x: x**m/mp.sqrt(x**2 + lam**2), a, head, tail) for m in range(n)]


def two_sided(side, theta, lam, n):
    """Z_m, m < n, of an even w over both sides of a site at xi = 0, without a node on the site."""
    right, left = side(first_node(theta, 1), lam, n), side(first_node(theta, -1), lam, n)
    return [right[m] + (-1)**m*left[m] for m in range(n)]


def guard(lam):
    """Digits the smallest one-sided moment m < 19 loses to cancellation, plus 10: e^(-2 pi lam) and lam^2 per
    recursion step for large lam, lam^(m - 2) for small lam."""
    lost = 2*mp.pi*lam/mp.log(10) + M*mp.log10(lam) if lam > 1 else (M - 2)*mp.log10(1/lam)
    return int(lost) + 10


def wu_p(s, lam):
    """Wu (2024) eq. 35: p_(k,s), k < 19, the moments of 1/((xi - s)^2 + lam^2) about xi = s on the nodes j != 0."""
    s = mp.mpf(s)
    q1, q2 = mp.digamma(1 - s - 1j*lam), mp.digamma(1 + s - 1j*lam)
    p = [-mp.im(q1 + q2)/lam, -mp.re(q1 - q2)]
    for k in range(2, M):
        p.append(-(-s)**(k - 2) - lam**2*p[k - 2])
    return p


def l1_job(args):
    """Closed forms against Abel-Plana at 40 + guard digits, the 40-digit loss without guard, and timings."""
    lam, a = args
    F = lambda m: (lambda x: x**m/(x**2 + lam**2))
    with mp.workdps(40 + guard(lam)):
        cf = lorentz_side(a, lam, M)
        head, tail = pair_points(0, lam, a)
        pl = [plana_bp(F(m), a, head, tail) for m in range(M)]
        diff = max(abs(x - y)/abs(x) for x, y in zip(cf, pl))
    t = time.time()
    cf40 = lorentz_side(a, lam, M)
    t_cf = time.time() - t
    loss = max(abs(x - y)/abs(y) for x, y in zip(cf40, cf))
    t = time.time()
    [plana_bp(F(m), a, head, tail) for m in range(M)]
    return diff, loss, t_cf, time.time() - t


def weights_loss(lam):
    """(lam/pi) max_j |d_j(40 digits) - d_j(guarded)|, k = 10, both theta: what the 40-digit loss does to C."""
    worst = 0
    for theta in THETAS:
        with mp.workdps(40 + guard(lam)):
            dg = weights(two_sided(lorentz_side, theta, lam, 10), s_plus(10), theta)
        d40 = weights(two_sided(lorentz_side, theta, lam, 10), s_plus(10), theta)
        worst = max(worst, lam/mp.pi*max(abs(x - y) for x, y in zip(d40, dg)))
    return worst


def data(r):
    return mp.exp(-r**2)


def voigt(y, a):
    """int (a/pi)/((y - r)^2 + a^2) exp(-r^2) dr = Re w(y + ia), w(z) = exp(-z^2) erfc(-iz)."""
    z = y + 1j*a
    return mp.re(mp.exp(-z**2)*mp.erfc(-1j*z))


def quad_pts(y, c):
    return [-mp.inf] + sorted([y + s*c*mp.mpf(10)**i for s in (-1, 1) for i in range(12) if c*10**i < 20]
                              + [y]) + [mp.inf]


def lorentz_quad(y, a):
    return mp.quad(lambda r: a/mp.pi/((y - r)**2 + a**2)*data(r), quad_pts(y, a))


def soft_quad(y, eps):
    return mp.quad(lambda r: data(r)/mp.sqrt((y - r)**2 + eps**2), quad_pts(y, eps))


def soft_sinh(y, eps):
    """The same integral with r = y + eps sinh(v), which makes the integrand smooth: int f(y + eps sinh v) dv."""
    vs = [s*mp.asinh(D/eps) for s in (-1, 1) for D in (mp.mpf(1)/2, 1, 2, 4, 8, 12)] + [0]
    return mp.quad(lambda v: data(y + eps*mp.sinh(v)), sorted(vs))


# In steps from the output: h K = coef w(xi), xi = (r - y)/h, lam = a/h or eps/h; C adds coef sum_S d_j f_j.
KERNELS = {
    '2 Lorentzian': dict(side=lorentz_side, w=lambda x, lam: 1/(x**2 + lam**2), coef=lambda lam: lam/mp.pi,
                         ref=voigt, quad=lorentz_quad, expect=-1),
    '3 soft Coulomb': dict(side=soft_side, w=lambda x, lam: 1/mp.sqrt(x**2 + lam**2), coef=lambda lam: 1,
                           ref=soft_quad, quad=soft_sinh, expect=0),
}


def moments_job(args):
    """Z_m, m < 10, punctured, for one kernel, lambda and theta; the recursion runs with guard digits."""
    name, lam, theta = args
    with mp.workdps(40 + (guard(lam) if name.startswith('2') else 0)):
        return two_sided(KERNELS[name]['side'], theta, lam, max(KS))


def evaluate(name, lam, theta, y, h, Z, ref):
    """{k: {variant: error}} at one output, nodes y + (j + theta) h: the mpmath error against the reference, and
    the rounding error of the float64 variants against the mpmath result."""
    K = KERNELS[name]
    coef = K['coef'](lam)
    js = range(int(mp.ceil((-R_DATA - y)/h - theta)), int(mp.floor((R_DATA - y)/h - theta)) + 1)
    w = {j: K['w'](j + theta, lam) for j in js}
    f = {j: data(y + (j + theta)*h) for j in js}
    keep = [j for j in js if j + theta != 0]
    T = coef*mp.fsum(w[j]*f[j] for j in keep)
    scale = max(abs(ref), coef*mp.fsum(abs(w[j]*f[j]) for j in keep))   # without the node on y: it would hide
    T64 = {'naive64': dot64([coef*w[j] for j in js], [f[j] for j in js]),   # the error of naive64
           'merged64': dot64([coef*w[j] for j in keep], [f[j] for j in keep])}
    w0 = K['w'](0, lam) if theta == 0 else 0
    out = {}
    for k in KS:
        st = s_plus(k)
        d = {'naive64': weights([Z[0] + w0] + Z[1:k], st, theta)}   # T keeps the node on y: node0 = w(0)
        d['merged64'] = [x + (w0 if j == 0 else 0) for x, j in zip(d['naive64'], st)]   # T leaves it out
        fs = [f[j] for j in st]
        Q = T + coef*mp.fsum(x*v for x, v in zip(d['merged64'], fs))
        out[k] = {'mpmath': abs(Q - ref)/scale}
        for v in T64:
            out[k][v] = abs(T64[v] + dot64([coef*x for x in d[v]], fs) - Q)/scale
    return out


def fixed_h_job(args):
    name, lam, theta, y, Z = args
    return evaluate(name, lam, theta, y, H_FIX, Z, KERNELS[name]['ref'](y, lam*H_FIX))


def orders_job(args):
    name, c, theta, y, Zs = args
    ref = KERNELS[name]['ref'](y, c)
    errs = {k: [] for k in KS}
    for h, Z in zip(H_ORDER, Zs):
        e = evaluate(name, c/h, theta, y, h, Z, ref)
        for k in KS:
            errs[k].append(e[k]['mpmath'])
    return errs


def ref_check(args):
    """The reference against the other form at 10 more digits: mpmath's quad rounds from 20 bits above the working
    precision, so two converged rules at the same precision agree to the last bit."""
    name, y, c = args
    K = KERNELS[name]
    with mp.workdps(mp.mp.dps + 10):
        other = K['quad'](y, c)
    return abs(K['ref'](y, c) - other)/abs(other)


def run_l1():
    print('   L1 one-sided Lorentzian moments Z_m(a), m < 19, closed forms against Abel-Plana; both at 40 + G digits,')
    print('      G = 10 + the digits the smallest moment loses to cancellation; Abel-Plana with breakpoints')
    jobs = [(lam, a) for lam in LAMS for a in (mp.mpf(1), mp.mpf(1)/2)]
    res = pmap(l1_job, jobs)
    print('      lambda    G  a = 1 (theta = 0)  a = 1/2 (theta = 1/2)  at 40 digits without guard  change of C')
    for i, lam in enumerate(LAMS):
        r1, r2 = res[2*i], res[2*i + 1]
        print('      %-7s %4d  %.0e              %.0e                  %.0e                       %.0e'
              % (mp.nstr(lam, 2), guard(lam), r1[0], r2[0], max(r1[1], r2[1]), weights_loss(lam)))
    print('      (change of C: (lambda/pi) max_j |d_j(40 digits) - d_j(guarded)|, k = 10, both theta)')
    print('      time for m < 19 on one side at 40 digits: closed forms %.1f ms, Abel-Plana %.1f s'
          % (1e3*max(r[2] for r in res), max(r[3] for r in res)))
    worst = 0
    for lam in LAMS:
        for s in THETAS:
            with mp.workdps(40 + guard(lam)):
                Z = two_sided(lorentz_side, s, lam, M)
                p = wu_p(s, lam)
                for m in range(M):
                    analytic = mp.pi/lam*(-lam**2)**(m//2) if m % 2 == 0 else 0
                    mine = Z[m] + analytic - ((-s)**m/(s**2 + lam**2) if s else 0)
                    if p[m] != 0 or mine != 0:
                        worst = max(worst, abs(p[m] - mine)/max(abs(p[m]), abs(analytic)))
    print('      Wu (2024, arXiv:2409.19192v2) eq. 35, p_(m,s) at s = 0 and 1/2, against these moments plus his')
    print('      analytic part (pi/lambda)(-lambda^2)^(m/2) for even m, less his left-out node at xi = -s:'
          ' max rel diff %.0e' % worst)


def interpolation_limit(k, y):
    """Relative error of k-point interpolation of f at y from the nodes of S+ at theta = 1/2, h = 1/32: the limit
    lambda -> 0 of the relative error of both rules there."""
    th = THETAS[1]
    ell = solve(s_plus(k), [1] + [0]*(k - 1), th)
    return abs(mp.fsum(x*data(y + (j + th)*H_FIX) for x, j in zip(ell, s_plus(k))) - data(y))/data(y)


def status(e):
    """uniform: within 10 times the error at lambda = 1; bounded: not, but growing less than 1.5 times over the
    last decade of lambda."""
    if max(e[2:]) <= 10*e[1]:
        return 'uniform'
    return 'bounded' if e[-1] <= 1.5*e[-2] else 'GROWS'


def run():
    print('L. Item 2: complex points near the axis (kernels 2 and 3 on Uniform), lambda = distance/h')
    names = list(KERNELS)
    cs_check = (LAMS[-1]*H_FIX, LAMS[0]*H_FIX)
    rjobs = [(n, y, c) for n in names for y in YS for c in cs_check]
    rdiff = dict(zip(rjobs, pmap(ref_check, rjobs)))
    print('   references against quadrature at 50 digits, y = 0.3 and 1.7, lambda = 1e-4 and 10 at h = 1/32:')
    forms = ('Voigt Re w(y + ia) against quadrature', 'quadrature against r = y + eps sinh v')
    for name, form in zip(names, forms):
        diff = max(rdiff[(name, y, c)] for y in YS for c in cs_check)
        print('      %-15s %-38s max rel diff %.0e' % (name, form, diff))
    run_l1()
    mjobs = [(n, lam, th) for n in names for lam in LAMS for th in THETAS]
    mjobs += [(n, c/h, th) for n in names for c in CS for h in H_ORDER for th in THETAS]
    Zc = dict(zip(mjobs, pmap(moments_job, mjobs)))
    fjobs = [(n, lam, th, y, Zc[(n, lam, th)]) for n in names for lam in LAMS for th in THETAS for y in YS]
    fres = dict(zip([j[:4] for j in fjobs], pmap(fixed_h_job, fjobs)))
    ojobs = [(n, c, th, y, [Zc[(n, c/h, th)] for h in H_ORDER]) for n in names for c in CS for th in THETAS
             for y in YS]
    ores = dict(zip([j[:4] for j in ojobs], pmap(orders_job, ojobs)))
    lam0 = LAMS[-1]
    for part, name in zip(('L2', 'L3'), names):
        K = KERNELS[name]
        lorentz = name.startswith('2')
        c_name = 'a' if lorentz else 'eps'
        print('   %s kernel %s, f = exp(-r^2) on [-9, 9], y = 0.3 and 1.7' % (part, name))
        Z0 = Zc[(name, lam0, THETAS[0])]
        w0 = K['w'](0, lam0)
        dn = weights([Z0[0] + w0] + Z0[1:], s_plus(10))
        dm = [x + (w0 if j == 0 else 0) for x, j in zip(dn, s_plus(10))]
        dp = weights(Z0, s_plus(10))
        print('      merged weights d(naive) + w(0) e_0 against d from the punctured moments, lambda = 1e-4, k = 10:'
              ' max rel diff %.0e' % (max(abs(x - y) for x, y in zip(dm, dp))/max(abs(x) for x in dp)))
        print('      h = 1/32, largest over y. mpmath: error against the reference. naive64 (T keeps the node on y)')
        print('      and merged64 (T leaves it out, C carries it): rounding error, float64 result against mpmath')
        print('      theta  k  variant   ' + ''.join('%-9s' % mp.nstr(lam, 2) for lam in LAMS)
              + 'max(lambda < 1)/(lambda = 1)')
        for th in THETAS:
            for k in KS:
                for v in ('mpmath', 'naive64', 'merged64') if th == 0 else ('mpmath', 'merged64'):
                    e = [max(fres[(name, lam, th, y)][k][v] for y in YS) for lam in LAMS]
                    label = 'float64' if th != 0 and v == 'merged64' else v
                    print('      %-5s %2d  %-9s ' % (mp.nstr(th, 2), k, label)
                          + ''.join('%-9s' % ('%.1e' % x) for x in e) + '%-8.2g %s' % (max(e[2:])/e[1], status(e)))
        limit = {k: max(interpolation_limit(k, y) for y in YS) for k in KS}
        worst = {k: max(fres[(name, lam, THETAS[1], y)][k]['mpmath'] for lam in LAMS for y in YS) for k in KS}
        if lorentz:
            print('      theta = 1/2, lambda -> 0: the kernel tends to a delta function between two nodes, and the')
        else:   # K = 2 log(2/eps) delta(r - y) + a part with a finite limit
            print('      theta = 1/2, lambda -> 0: the part 2 log(1/lambda) delta(r - y) of the kernel takes over,'
                  ' slowly, and the')
        print('      relative error tends to that of k-point interpolation of f at y from S+. This limit, largest over')
        print('      y, and the largest mpmath error over lambda:')
        print('      ' + ', '.join('k = %d: %.1e, %.1e' % (k, limit[k], worst[k]) for k in KS))
        for v in ('naive64', 'merged64'):
            worst = max(fres[(name, lam0, th, y)][k][v] for y in YS for th in THETAS for k in KS)
            print('      %-8s rounding at lambda = 1e-4: %.1e; as C/lambda, C = %.0e: below 1e-14 for lambda >= %.0e'
                  % (v, worst, worst*lam0, worst*lam0*mp.mpf(10)**14))
        print('      orders at fixed %s, mpmath, h = 1/16 .. 1/128 (lambda = %s/h), largest error over y'
              % (c_name, c_name))
        print('      %-6s theta  k  expected: last two observed orders (err at h = 1/128)' % c_name)
        for c in CS:
            for th in THETAS:
                for k in KS:
                    e = [max(ores[(name, c, th, y)][k][i] for y in YS) for i in range(len(H_ORDER))]
                    print('      %-6s %-5s %2d  %s' % (mp.nstr(c, 2), mp.nstr(th, 2), k,
                                                     order_cell(e, H_ORDER, k + K['expect'])))
```

- [ ] **Step 3: Run it**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py L > out_l.txt 2>&1; cat out_l.txt`
Expected, in about half a minute:

```text
L. Item 2: complex points near the axis (kernels 2 and 3 on Uniform), lambda = distance/h
   references against quadrature at 50 digits, y = 0.3 and 1.7, lambda = 1e-4 and 10 at h = 1/32:
      2 Lorentzian    Voigt Re w(y + ia) against quadrature  max rel diff 3e-41
      3 soft Coulomb  quadrature against r = y + eps sinh v  max rel diff 7e-42
   L1 one-sided Lorentzian moments Z_m(a), m < 19, closed forms against Abel-Plana; both at 40 + G digits,
      G = 10 + the digits the smallest moment loses to cancellation; Abel-Plana with breakpoints
      lambda    G  a = 1 (theta = 0)  a = 1/2 (theta = 1/2)  at 40 digits without guard  change of C
      10.0      56  2e-71              1e-70                  3e-15                       1e-36
      1.0       10  1e-49              3e-49                  1e-39                       1e-41
      0.1       27  5e-53              4e-55                  7e-41                       1e-42
      0.01      44  1e-53              2e-55                  3e-41                       4e-42
      0.001     61  1e-55              2e-55                  5e-41                       8e-42
      0.0001    78  3e-56              2e-55                  6e-41                       4e-42
      (change of C: (lambda/pi) max_j |d_j(40 digits) - d_j(guarded)|, k = 10, both theta)
      time for m < 19 on one side at 40 digits: closed forms 2.7 ms, Abel-Plana 2.5 s
      Wu (2024, arXiv:2409.19192v2) eq. 35, p_(m,s) at s = 0 and 1/2, against these moments plus his
      analytic part (pi/lambda)(-lambda^2)^(m/2) for even m, less his left-out node at xi = -s: max rel diff 4e-47
   L2 kernel 2 Lorentzian, f = exp(-r^2) on [-9, 9], y = 0.3 and 1.7
      merged weights d(naive) + w(0) e_0 against d from the punctured moments, lambda = 1e-4, k = 10: max rel diff 9e-39
      h = 1/32, largest over y. mpmath: error against the reference. naive64 (T keeps the node on y)
      and merged64 (T leaves it out, C carries it): rounding error, float64 result against mpmath
      theta  k  variant   10.0     1.0      0.1      0.01     0.001    0.0001   max(lambda < 1)/(lambda = 1)
      0.0    2  mpmath    2.1e-28  1.5e-05  1.0e-04  1.4e-05  1.5e-06  1.5e-07  7        uniform
      0.0    2  naive64   1.1e-15  2.1e-16  2.2e-15  7.2e-15  1.7e-13  3.1e-12  1.4e+04  GROWS
      0.0    2  merged64  1.1e-15  6.2e-16  8.2e-17  3.6e-17  6.8e-17  9.2e-17  0.15     uniform
      0.0    6  mpmath    3.2e-31  2.1e-11  5.9e-11  8.0e-12  8.3e-13  8.3e-14  2.8      uniform
      0.0    6  naive64   1.1e-15  2.9e-16  2.6e-15  8.8e-15  2.1e-13  2.6e-12  9e+03    GROWS
      0.0    6  merged64  1.1e-15  5.1e-16  1.0e-16  1.5e-16  2.1e-16  4.7e-17  0.42     uniform
      0.0   10  mpmath    4.6e-35  4.3e-17  1.0e-16  1.4e-17  1.4e-18  1.4e-19  2.4      uniform
      0.0   10  naive64   1.1e-15  1.9e-16  2.4e-15  9.5e-15  1.8e-13  3.1e-12  1.6e+04  GROWS
      0.0   10  merged64  1.1e-15  6.2e-16  1.6e-16  2.8e-16  2.0e-16  9.9e-17  0.46     uniform
      0.5    2  mpmath    2.1e-28  4.2e-06  2.3e-03  3.2e-03  3.3e-03  3.4e-03  8e+02    bounded
      0.5    2  float64   1.8e-15  4.8e-16  2.6e-16  2.1e-16  1.8e-16  2.1e-16  0.54     uniform
      0.5    6  mpmath    2.8e-31  6.4e-11  2.3e-09  3.1e-09  3.1e-09  3.2e-09  49       bounded
      0.5    6  float64   1.8e-15  4.0e-16  2.7e-16  3.3e-16  4.1e-16  3.2e-16  1        uniform
      0.5   10  mpmath    3.7e-35  1.1e-16  2.9e-15  4.0e-15  4.1e-15  4.1e-15  38       bounded
      0.5   10  float64   1.8e-15  3.7e-16  4.6e-16  1.2e-16  2.2e-16  4.0e-16  1.3      uniform
      theta = 1/2, lambda -> 0: the kernel tends to a delta function between two nodes, and the
      relative error tends to that of k-point interpolation of f at y from S+. This limit, largest over
      y, and the largest mpmath error over lambda:
      k = 2: 3.4e-03, 3.4e-03, k = 6: 3.2e-09, 3.2e-09, k = 10: 4.1e-15, 4.1e-15
      naive64  rounding at lambda = 1e-4: 3.1e-12; as C/lambda, C = 3e-16: below 1e-14 for lambda >= 3e-02
      merged64 rounding at lambda = 1e-4: 4.0e-16; as C/lambda, C = 4e-20: below 1e-14 for lambda >= 4e-06
      orders at fixed a, mpmath, h = 1/16 .. 1/128 (lambda = a/h), largest error over y
      a      theta  k  expected: last two observed orders (err at h = 1/128)
      0.0001 0.0    2  1:  1.01  1.03 (1e-06) ok
      0.0001 0.0    6  5:  5.01  5.03 (2e-15) ok
      0.0001 0.0   10  9:  9.02  9.03 (2e-23) ok
      0.0001 0.5    2  1:  1.98  2.02 (2e-04) ok
      0.0001 0.5    6  5:  6.00  6.02 (7e-13) ok
      0.0001 0.5   10  9:  9.44  9.80 (7e-21) ok
      0.01   0.0    2  1:  3.08  5.83 (3e-07) ok
      0.01   0.0    6  5:  6.62  8.57 (2e-15) ok
      0.01   0.0   10  9: 10.56 12.29 (2e-23) ok
      0.01   0.5    2  1:  5.67  6.31 (2e-07) ok
      0.01   0.5    6  5:  7.70  9.94 (5e-15) ok
      0.01   0.5   10  9: 11.00 13.18 (7e-23) ok
      0.04   0.0    2  1: 11.60 23.21 (1e-16) ok
      0.04   0.0    6  5: 13.18 23.84 (6e-23) ok
      0.04   0.0   10  9: 16.29 25.76 (4e-30) ok
      0.04   0.5    2  1: 10.94 23.08 (1e-16) ok
      0.04   0.5    6  5: 16.28 22.52 (4e-23) ok
      0.04   0.5   10  9: 17.29 28.48 (6e-31) ok
   L3 kernel 3 soft Coulomb, f = exp(-r^2) on [-9, 9], y = 0.3 and 1.7
      merged weights d(naive) + w(0) e_0 against d from the punctured moments, lambda = 1e-4, k = 10: max rel diff 4e-39
      h = 1/32, largest over y. mpmath: error against the reference. naive64 (T keeps the node on y)
      and merged64 (T leaves it out, C carries it): rounding error, float64 result against mpmath
      theta  k  variant   10.0     1.0      0.1      0.01     0.001    0.0001   max(lambda < 1)/(lambda = 1)
      0.0    2  mpmath    8.0e-30  7.1e-07  2.1e-05  2.1e-05  1.8e-05  1.7e-05  29       bounded
      0.0    2  naive64   3.1e-16  3.5e-16  1.4e-15  3.4e-15  3.5e-14  5.2e-13  1.5e+03  GROWS
      0.0    2  merged64  3.1e-16  3.9e-16  1.2e-16  4.3e-16  2.2e-16  5.9e-16  1.5      uniform
      0.0    6  mpmath    1.0e-32  1.2e-12  1.4e-11  1.3e-11  1.2e-11  1.1e-11  12       bounded
      0.0    6  naive64   3.1e-16  3.7e-16  1.4e-15  2.5e-15  3.5e-14  5.6e-13  1.5e+03  GROWS
      0.0    6  merged64  3.1e-16  3.7e-16  1.5e-16  5.3e-16  1.6e-16  4.2e-16  1.4      uniform
      0.0   10  mpmath    2.0e-36  2.5e-18  2.4e-17  2.3e-17  2.1e-17  1.9e-17  9.6      uniform
      0.0   10  naive64   3.1e-16  4.1e-16  1.4e-15  3.8e-15  2.8e-14  6.3e-13  1.5e+03  GROWS
      0.0   10  merged64  3.1e-16  4.1e-16  1.6e-16  3.3e-16  2.0e-16  5.7e-16  1.4      uniform
      0.5    2  mpmath    7.9e-30  2.7e-07  2.1e-04  5.9e-04  8.9e-04  1.1e-03  4.1e+03  bounded
      0.5    2  float64   2.1e-16  2.9e-16  2.3e-16  2.5e-16  1.9e-16  2.8e-16  0.95     uniform
      0.5    6  mpmath    9.4e-33  3.1e-12  2.4e-10  5.9e-10  8.7e-10  1.1e-09  3.6e+02  bounded
      0.5    6  float64   2.1e-16  4.0e-16  1.5e-16  1.2e-16  5.3e-17  2.0e-16  0.51     uniform
      0.5   10  mpmath    1.8e-36  5.5e-18  3.2e-16  7.7e-16  1.1e-15  1.4e-15  2.6e+02  bounded
      0.5   10  float64   2.1e-16  2.7e-16  1.7e-16  2.5e-16  2.3e-16  3.7e-16  1.4      uniform
      theta = 1/2, lambda -> 0: the part 2 log(1/lambda) delta(r - y) of the kernel takes over, slowly, and the
      relative error tends to that of k-point interpolation of f at y from S+. This limit, largest over
      y, and the largest mpmath error over lambda:
      k = 2: 3.4e-03, 1.1e-03, k = 6: 3.2e-09, 1.1e-09, k = 10: 4.1e-15, 1.4e-15
      naive64  rounding at lambda = 1e-4: 6.3e-13; as C/lambda, C = 6e-17: below 1e-14 for lambda >= 6e-03
      merged64 rounding at lambda = 1e-4: 5.9e-16; as C/lambda, C = 6e-20: below 1e-14 for lambda >= 6e-06
      orders at fixed eps, mpmath, h = 1/16 .. 1/128 (lambda = eps/h), largest error over y
      eps    theta  k  expected: last two observed orders (err at h = 1/128)
      0.0001 0.0    2  2:  2.00  2.00 (1e-06) ok
      0.0001 0.0    6  6:  6.00  6.00 (3e-15) ok
      0.0001 0.0   10  10: 10.01 10.01 (2e-23) ok
      0.0001 0.5    2  2:  2.22  2.28 (3e-05) ok
      0.0001 0.5    6  6:  6.22  6.27 (1e-13) ok
      0.0001 0.5   10  10:  9.65 10.04 (1e-21) ok
      0.01   0.0    2  2:  3.80  6.47 (1e-08) ok
      0.01   0.0    6  6:  7.32  9.24 (9e-17) ok
      0.01   0.0   10  10: 11.25 12.94 (9e-25) ok
      0.01   0.5    2  2:  6.64  5.86 (6e-09) ok
      0.01   0.5    6  6:  8.21 10.52 (2e-16) ok
      0.01   0.5   10  10: 11.48 13.72 (3e-24) ok
      0.04   0.0    2  2: 12.18 23.75 (3e-18) ok
      0.04   0.0    6  6: 13.83 24.45 (1e-24) ok
      0.04   0.0   10  10: 16.92 26.39 (9e-32) ok
      0.04   0.5    2  2: 11.63 23.62 (3e-18) ok
      0.04   0.5    6  6: 17.20 22.61 (8e-25) ok
      0.04   0.5   10  10: 17.89 28.71 (2e-32) ok
```

Every order row ends in `ok`. The `naive64` rows read `GROWS`, the `merged64` and `float64` rows `uniform`, and the `mpmath` rows `uniform` or `bounded`. The times in the line that starts with `time for m < 19` vary from run to run; every other line must match.

- [ ] **Step 4: Record the numbers in the notes**

In `notes/end-corrections.md`, Section 6, replace `I have not tested that case.` with `Check L tests that case (Section 12.3).`

Append to notes Section 12, after Section 12.2:

```markdown
### 12.3 Complex points near the axis (check L, math item 2)

**Question.** The Lorentzian $\frac{a}{\pi ((y - r)^2 + a^2)}$ (kernel 2) has poles at $y \pm \mathrm{i} a$, and the soft Coulomb kernel $((y - r)^2 + \varepsilon^2)^{-1/2}$ (kernel 3) has branch points at $y \pm \mathrm{i} \varepsilon$. On a Uniform grid they lie $\lambda = a/h$ or $\varepsilon/h$ steps from the axis. Do the weights agree with Wu's digamma coefficients (Wu 2024), and does the accuracy stay uniform as $\lambda \to 0$? If not, math item 2 limits the kernels to distances above a stated bound.

**Setup.** In grid units, $\xi = (r - y)/h$, the kernels are $h K = (\lambda/\pi)\, w$ with $w = 1/(\xi^2 + \lambda^2)$, and $h K = w$ with $w = (\xi^2 + \lambda^2)^{-1/2}$. The site is $y$, the nodes lie at $\xi = j + \theta$, and the moments leave out a node on the site. For $\lambda = 10, 1, 0.1, \dots, 10^{-4}$:

- **L1** computes the one-sided moments of the Lorentzian, $m < 19$, from digamma and Hurwitz $\zeta$, and compares them with Abel-Plana with breakpoints near the poles, both at $40 + G$ digits, where $G$ is 10 plus the digits that the smallest moment loses to cancellation. It compares the two-sided moments with Wu's $p_{m,s}$ (eq. 35 of arXiv:2409.19192v2) at $s = 0$ and $\tfrac12$.
- **L2** and **L3** apply the weights of kernels 2 and 3 to $f = e^{-r^2}$ on $[-9, 9]$ at the outputs $y = 0.3$ and $1.7$, for $k = 2, 6, 10$ and $\theta = 0, \tfrac12$: first at $h = 1/32$ for each $\lambda$, then for $h = 1/16$ to $1/128$ at a fixed $a$ or $\varepsilon$ of $10^{-4}$, $0.01$ and $0.04$. Kernel 2 takes the closed forms of L1, kernel 3 Abel-Plana with breakpoints.

The references are the Voigt function $\operatorname{Re} w(y + \mathrm{i} a)$ for kernel 2 and quadrature for kernel 3. At 50 digits the first agrees with quadrature to $3 \times 10^{-41}$, the second with quadrature after $r = y + \varepsilon \sinh v$ to $7 \times 10^{-42}$. At $\theta = 0$ a node lies on the site, and the check rounds the result to double in two ways: `naive64` keeps that node in $T$ and its kernel value in the moments; `merged64` leaves it out of $T$, and $C$ carries it.

The error at $h = 1/32$, largest over $y$, at $\lambda = 1$ and, after the semicolon, the largest for $\lambda = 0.1$ to $10^{-4}$:

| kernel, $\theta$ | $k = 2$ | $k = 6$ | $k = 10$ |
|---|---|---|---|
| 2, $\theta = 0$ | $1.5 \times 10^{-5}$; $1.0 \times 10^{-4}$ | $2.1 \times 10^{-11}$; $5.9 \times 10^{-11}$ | $4.3 \times 10^{-17}$; $1.0 \times 10^{-16}$ |
| 3, $\theta = 0$ | $7.1 \times 10^{-7}$; $2.1 \times 10^{-5}$ | $1.2 \times 10^{-12}$; $1.4 \times 10^{-11}$ | $2.5 \times 10^{-18}$; $2.4 \times 10^{-17}$ |
| 2, $\theta = \tfrac12$ | $4.2 \times 10^{-6}$; $3.4 \times 10^{-3}$ | $6.4 \times 10^{-11}$; $3.2 \times 10^{-9}$ | $1.1 \times 10^{-16}$; $4.1 \times 10^{-15}$ |
| 3, $\theta = \tfrac12$ | $2.7 \times 10^{-7}$; $1.1 \times 10^{-3}$ | $3.1 \times 10^{-12}$; $1.1 \times 10^{-9}$ | $5.5 \times 10^{-18}$; $1.4 \times 10^{-15}$ |

- **The moments agree with Wu's.** His $p_{m,s}$ are the moments of $1/((\xi - s)^2 + \lambda^2)$ about the site on the nodes $j \ne 0$. With his analytic part $(\pi/\lambda)(-\lambda^2)^{m/2}$ for even $m$, and less his left-out node, they agree with the two-sided moments of L1 to $4 \times 10^{-47}$ for $m < 19$, both $s$ and every $\lambda$. The moments fix the weights. The closed forms agree with Abel-Plana to $3 \times 10^{-49}$ or better, and take milliseconds per side against seconds.
- **At $\theta = 0$ the error stays bounded.** For kernel 2 the error for $\lambda < 1$ stays within 7, 2.8 and 2.4 times the error at $\lambda = 1$ ($k = 2, 6, 10$), which the check prints as `uniform` (within 10 times), and from $\lambda = 0.1$ on it falls like $\lambda$. For kernel 3 it stays within 29, 12 and 9.6 times; the first two print as `bounded` (above 10 times, but growing less than 1.5 times over the last decade of $\lambda$), and the error falls slowly. Since $h K = (\lambda/\pi)\, w$, the error of kernel 2 carries the factor $\lambda = a/h$, so at a fixed $a$ below $h$ its order is $k - 1$: $1.01$ to $1.03$, $5.01$ to $5.03$ and $9.02$ to $9.03$ at $a = 10^{-4}$. Kernel 3 has order $k$ at $\varepsilon = 10^{-4}$: $2.00$, $6.00$ and $10.01$.
- **At $\theta = \tfrac12$ the error tends to that of interpolation.** As $\lambda \to 0$ the Lorentzian tends to a delta function at $y$, midway between two nodes, and the rule can do no better than interpolate $f$ at $y$ from its $k$ stencil nodes. That error is $3.4 \times 10^{-3}$, $3.2 \times 10^{-9}$ and $4.1 \times 10^{-15}$ for $k = 2, 6, 10$. Kernel 2 reaches it. Kernel 3, whose part $2 \log(1/\lambda)\, \delta(r - y)$ takes over only slowly, is at $1.1 \times 10^{-3}$, $1.1 \times 10^{-9}$ and $1.4 \times 10^{-15}$ at $\lambda = 10^{-4}$. The limit is of order $h^k$: at $a$ or $\varepsilon = 10^{-4}$ the orders are $1.98$ to $2.02$, $6.00$ to $6.02$ and $9.44$ to $9.80$ for kernel 2, and $2.22$ to $2.28$, $6.22$ to $6.27$ and $9.65$ to $10.04$ for kernel 3. It exceeds the error at $\lambda = 1$ by up to $8 \times 10^{2}$ (kernel 2) and $4.1 \times 10^{3}$ (kernel 3), both at $k = 2$.
- **The node on the site belongs in $C$.** Its kernel value $w(0)$ is $\lambda^{-2}$ for kernel 2 and $\lambda^{-1}$ for kernel 3. In `naive64`, $C$ cancels most of it, and the rounding error grows like $1/\lambda$, to $3.1 \times 10^{-12}$ and $6.3 \times 10^{-13}$ at $\lambda = 10^{-4}$; it stays below $10^{-14}$ only for $\lambda \ge 3 \times 10^{-2}$ and $6 \times 10^{-3}$. In `merged64` the rounding stays at most $1.1 \times 10^{-15}$ and $5.9 \times 10^{-16}$ for every $\lambda$. The merged weights are the naive ones with $w(0)$ added to $d_0$, to $9 \times 10^{-39}$ and $4 \times 10^{-39}$. This is the convention of spec Section 10, step 7, for nodes on real sites.
- **Guard digits are optional.** At $\lambda = 10$ the recursion of the closed forms cancels: at 40 digits the moments keep only about 15 digits ($3 \times 10^{-15}$), but $C$ changes by $1 \times 10^{-36}$, and for $\lambda \le 1$ by at most $1 \times 10^{-41}$. So the engine can run the closed forms at 40 digits.
- **Orders at a fixed $a$ or $\varepsilon$** reach the expected ones in all 36 rows. At $0.01$ and $0.04$, where $\lambda$ grows past 1 as $h$ falls, they rise far above $k$, up to $28.71$, because the error falls like $e^{-2\pi\lambda}$ there (Section 12.6).

**Verdict.** Math item 2 passes for kernels 2 and 3 with no bound on the distance from the axis. The weights agree with Wu's coefficients. As $\lambda \to 0$ the error at $\theta = 0$ stays within 29 times the error at $\lambda = 1$, and at $\theta = \tfrac12$ it tends to the error of interpolating $f$ at $y$, which is of order $h^k$. The Lorentzian's moments come from closed forms at 40 digits. The float64 result needs the node on the site left out of $T$ and carried by $C$, as at real sites.
```

- [ ] **Step 5: Check the quoted numbers against the output**

Run: `python3 numbers_in_outputs.py`
Expected: `158 numbers in Section 12; not in any output: none`.

- [ ] **Step 6: Update the spec**

In Section 10, replace:

```markdown
7. **Nodes on sites.** For output $i$, $T$ leaves out every node that lies on one of its sites (within $10^{-12} h$): on a declared point, a support boundary or a grid end. $C$ carries the full weight there:
   - at one-sided sites, the weights include the node's share, as the $\tfrac12$ of the trapezoidal end weight;
   - at two-sided sites, $C$ adds $h$ times the terms without a factor at that point.
```

with:

```markdown
7. **Nodes on sites.** For output $i$, $T$ leaves out every node that lies on one of its sites (within $10^{-12} h$), on a declared point, a support boundary or a grid end, and the node of each of its complex sites. $C$ carries the full weight there:
   - at one-sided sites, the weights include the node's share, as the $\tfrac12$ of the trapezoidal end weight;
   - at two-sided sites, $C$ adds $h$ times the terms without a factor at that point;
   - at complex sites, the moments leave out the site's node, so $d_0$ carries its kernel value. With that node in $T$, the float64 rounding grows like $1/\lambda$, to $3 \times 10^{-12}$ at $\lambda = 10^{-4}$ steps from the axis (check L).
```

In Section 13, replace `The Lorentzian and the soft Coulomb kernel warn only if math item 2 sets a bound on the distance of their points from the axis.` with `The Lorentzian and the soft Coulomb kernel do not warn: math item 2 sets no bound on the distance of their points from the axis (check L).`

In Section 14, replace `- planner: small cases against mpmath quadrature;` with `- planner: small cases against mpmath quadrature, including a complex site $10^{-4}$ steps from the axis, whose float64 rounding stays near machine precision (check L);`

and after the sentence "The full matrix is marked slow.", add the sentence:

```markdown
Complex points are tested from $10^{-4}$ to $10$ steps from the axis. With the output on a node, the Lorentzian's error is proportional to $\lambda = a/h$ for $\lambda < 1$, so at a fixed $a$ below $h$ its order is $k - 1$ (check L).
```

- [ ] **Step 7: Commit**

```bash
cd /home/ohaas/phd/openConv
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): complex points near the axis (check L)"
```

### Task 5: Points that meet a fixed end (check M, math item 3)

**Files:**
- Create: `notes/check_m.py`, `notes/out_m.txt`
- Modify: `notes/end-corrections.md` (Section 8, the weight-engine bullets on the input and the routes; Section 10, the bullet on data factors; new Section 12.4)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 3, criterion 3; Section 4.1; Section 6.5, row 8; Section 7, the ends; Section 8, the bullet on $S$; Sections 9.1, 9.2, 9.3, 9.5 and 9.6; Section 10, steps 5 and 6 and the note on divergence; Section 13, `estimate_error`; Section 14, the accuracy matrix)

**Interfaces:**
- Consumes: from `mlib`: `pmap`, `s_plus`, `first_node`, `hurwitz`, `point_moments`, `plana`, `moments`, `weights`, `order`, `verdict`, `quad_power`.
- Produces: `check_m.run()`.

- [ ] **Step 1: Run the check before it exists**

Run: `python3 checks.py M`
Expected: `ModuleNotFoundError: No module named 'check_m'`.

- [ ] **Step 2: Write the check**

Math item 3 asks whether the accuracy stays uniform when a kernel point comes within $n$ steps of a grid end, or a data point within $n$ steps of a kernel point. The check has four cases, each at $k = 2, 6, 10$ and $\theta = 0, \tfrac12$:

- 3a, kernel 8, $(y - r)^{\nu - 1}/\Gamma(\nu)$ on $[0, y]$ for $\nu = \tfrac12, 0.3, \tfrac32$, whose point $y = (n + \theta) h$ meets the grid start;
- 3b, kernel 11 on $[-1, 1]$ at $y = -1 + (n + \theta) h$;
- 3c, kernel 16, $1/(y + r)$ on $[0, \infty)$ at $y = (n + \theta) h$, whose pole at $-y$ lies outside the range;
- 3d, a data factor $\lvert r - c \rvert^{\beta}$ with $\beta = \pm\tfrac12$ and the Riesz kernel $\lvert y - r \rvert^{-1/2}$, at $y = c - gh$, for all four pairs of offsets $(\theta_y, \theta_c)$.

It compares three rules:

- `A` (`A'` for data points, `end` in 3c) corrects the sites in order. The kernel point gets universal weights on $S_+$, shifted to stay inside the grid. The later site gets its own stencil, and its moments hold the kernel point's factor after that point's correction (`end_moments`, `stieltjes_moments`, `c_moments`).
- `B` (`merged` for data points) is spec Section 9.1 as written: one local problem with one stencil around the point (`near_moments`, `merged_moments`).
- `sep` gives each site universal weights and puts the other factor into $u$.

For each rule the check prints the error at $n$ steps, the largest error over $nh \le 1$ with its order, and the order at the fixed distance $\tfrac12$. The jobs run at 60 digits. The finite sums and shifts of moments that hold a factor $n$ steps away cancel about $k \log_{10} n$ digits, so `extra_digits` adds $k \log_{10}(n + 1) + 20$. Before the tables, the check compares every set of moments with a second route (`moment_check`) and every reference with quadrature (`ref_check`). Last, `timing` measures the moments that the engine would compute, at 40 digits for $m < 20$.

Create `notes/check_m.py`:

```python
"""Check M (math item 3): points that meet a fixed end, and data points that meet kernel points."""
import time
import mpmath as mp
from mlib import pmap, s_plus, first_node, hurwitz, point_moments, plana, moments, weights, order, verdict, quad_power

KS = (2, 6, 10)
THETAS = (mp.mpf(0), mp.mpf(1)/2)
NUS = (mp.mpf(1)/2, mp.mpf(3)/10, mp.mpf(3)/2)
BETAS = (mp.mpf(1)/2, -mp.mpf(1)/2)
PAIRS = tuple((a, b) for a in THETAS for b in THETAS)   # 3d: (theta_y, theta_c)
ALPHA_D, C_D = mp.mpf(1)/2, mp.mpf(1)/2                 # 3d: the kernel exponent and the data point
DPS, FLOOR = 60, mp.mpf(10)**-45   # the jobs run at 60 digits, so k = 10 stays clear of rounding at h = 1/1024
R_MAX, R_D = 140, 12   # the data is below 1e-60 beyond the 3c grid end R_MAX and outside the 3d nodes [-R_D, R_D]
H_SUP = (mp.mpf(1)/64, mp.mpf(1)/128)             # the largest error over n h <= 1 at both h, the tables at the first
HS = tuple(mp.mpf(1)/2**i for i in range(5, 11))   # the orders at the fixed distance Y0, h = 1/32 .. 1/1024
Y0 = mp.mpf(1)/2
SHOW = (0, 1, 2, 4, 8, 16, 32, 64)


def fp_int(e, N):
    """Finite part of int_0^N s^e ds."""
    return mp.log(N) if e == -1 else N**(e + 1)/(e + 1)


def between(N):
    """Distances from a point N steps inside a grid end to the nodes strictly between them."""
    return [N - g for g in range(1, int(mp.ceil(N)))]


def extra_digits(k, N):
    """Precision for moments that hold a factor N steps away: their sums and shifts cancel about k log10 N digits."""
    return mp.workdps(mp.mp.dps + int(k*mp.log10(N + 1)) + 20)


def end_moments(alpha, sign, N, k):
    """A: Z_m, m < k, at a grid end, x = 0, 1, ... inward, of w = sign s^alpha, s = N - x, from a point N steps
    inside: the sum between minus the (finite-part) integral, minus the point's universal moments moved to x."""
    with extra_digits(k, N):
        N = mp.mpf(N)
        a = N + 1 - mp.ceil(N)
        Z = []
        for m in range(k):
            s = mp.fsum(d**alpha*(N - d)**m for d in between(N))
            if alpha == -1:
                integral = N**m*(mp.log(N) - mp.harmonic(m))
            else:
                integral = N**(alpha + m + 1)*mp.beta(alpha + 1, m + 1)
            point = mp.fsum(mp.binomial(m, l)*N**(m - l)*(-1)**l*hurwitz(-alpha - l, a) for l in range(m + 1))
            Z.append(sign*(s - integral - point))
    return Z


def end_moments_plana(alpha, sign, N, k):
    """The same moments as minus the regularized sum and integral of the point's side beyond the end."""
    N = mp.mpf(N)
    Z = []
    for m in range(k):
        F = lambda z: sign*(N + z)**alpha*(-z)**m
        Z.append(-F(mp.mpf(0)) - plana(F, 1, sing=(-N,)))
    return Z


def near_moments(alpha, sign, N, k):
    """B: Z_m, m < k, in the point frame, of w = sign |xi|^alpha on a side that ends at a grid end N steps away."""
    with extra_digits(k, N):
        N = mp.mpf(N)
        return [sign*(-1)**m*(mp.fsum(d**(alpha + m) for d in between(N)) - fp_int(alpha + m, N)) for m in range(k)]


def stieltjes_moments(nu, a, k):
    """Z_m, m < k, of w = 1/(x + nu) at a grid end with first node a, by Z_m = zeta(1 - m, a) - nu Z_(m-1)."""
    with extra_digits(k, nu):
        Z = [mp.log(nu) - mp.digamma(a + nu)]
        for m in range(1, k):
            Z.append(mp.zeta(1 - m, a) - nu*Z[-1])
    return Z


def merged_moments(beta, theta_y, theta_c, gap, k):
    """Z_m, m < k, in y's frame, of w = |xi|^(-alpha) |xi - gap|^beta with the nodes on y and c left out:
    Abel-Plana left of y and right of c, the sum minus the Beta integral between them."""
    with extra_digits(k, gap):
        al, beta, gap = ALPHA_D, mp.mpf(beta), mp.mpf(gap)
        eL, eR = (-al, beta) if gap else (beta - al, beta - al)
        mid = [j + theta_y for j in range(int(gap) + 1) if 0 < j + theta_y < gap]
        Z = []
        for m in range(k):
            G = lambda z: z**(-al)*(z + gap)**beta*(-z)**m
            F = lambda s: (s + gap)**(-al)*s**beta*(s + gap)**m
            inside = mp.fsum(x**(-al)*(gap - x)**beta*x**m for x in mid)
            if gap:
                inside -= gap**(1 - al + beta + m)*mp.beta(1 - al + m, 1 + beta)
            Z.append(plana(G, first_node(theta_y, -1), (0, -gap), eL) + inside
                     + plana(F, first_node(theta_c, 1), (0, -gap), eR))
    return Z


def c_moments(Z, beta, theta_y, gap, sty):
    """A': Z_m, m < k, of c in its own frame: the merged moments moved to c, plus y's universal correction on the
    stencil sty applied to |xi - gap|^beta (xi - gap)^m, so that the whole rule stays exact for polynomial u."""
    with extra_digits(len(sty), gap):
        dy = weights(point_moments(-ALPHA_D, theta_y, len(sty)), sty, theta_y)
        xs = [j + theta_y for j in sty]
        return [mp.fsum(mp.binomial(m, l)*(-gap)**(m - l)*Z[l] for l in range(m + 1))
                + mp.fsum(d*abs(x - gap)**beta*(x - gap)**m for d, x in zip(dy, xs)) for m in range(len(sty))]


def y_stencil(k, theta_y, gap, beta):
    """S+ around y; for beta < 0 a node on c, where u_y is infinite, gives way to the next node away from c."""
    st = s_plus(k)
    if beta < 0 and gap - theta_y in st:
        st = sorted(set(st) - {int(gap - theta_y)} | {st[0] - 1})
    return st


def rl_ref(nu, y):
    return mp.exp(y)*mp.gammainc(nu, 0, y, regularized=True)


def rl_quad(nu, y):
    """int_0^y (y - r)^(nu - 1) e^r dr / Gamma(nu) with y - r = v^(1/nu)."""
    q = 1/nu
    return q*mp.quad(lambda v: mp.exp(y - v**q), [0, y**nu])/mp.gamma(nu)


def hilbert_ref(y):
    return mp.exp(y)*(mp.ei(-1 - y) - mp.ei(1 - y))/mp.pi


def hilbert_quad(y):
    """The subtraction form: int (f(r) - f(y))/(y - r) dr + f(y) log((1 + y)/(1 - y)), over pi."""
    return (mp.quad(lambda r: (mp.exp(r) - mp.exp(y))/(y - r), [-1, y, 1]) + mp.exp(y)*mp.log((1 + y)/(1 - y)))/mp.pi


def stieltjes_ref(y):
    return mp.exp(y)*mp.e1(y)


def stieltjes_quad(y):
    return mp.quad(lambda r: mp.exp(-r)/(y + r), [0, y, 1, mp.inf])


def quad_finite(g, e, L):
    """int_0^L s^e g(s) ds with s = v^q, q = 1/(1 + e)."""
    q = 1/(1 + mp.mpf(e))
    return q*mp.quad(lambda v: g(v**q), [0, L**(1/q)])


def riesz_data_ref(y, c, beta):
    """int |y - r|^(-alpha) |r - c|^beta e^(-r^2) dr: pieces at the two points and their midpoint, each with the
    power substitution at its singular end."""
    if y == c:
        return quad_power(lambda s: mp.exp(-(y - s)**2) + mp.exp(-(y + s)**2), beta - ALPHA_D)
    lo, hi = min(y, c), max(y, c)
    elo, ehi = (-ALPHA_D, beta) if y < c else (beta, -ALPHA_D)
    D = hi - lo
    return (quad_power(lambda s: (D + s)**ehi*mp.exp(-(lo - s)**2), elo)
            + quad_finite(lambda s: (D - s)**ehi*mp.exp(-(lo + s)**2), elo, D/2)
            + quad_finite(lambda s: (D - s)**elo*mp.exp(-(hi - s)**2), ehi, D/2)
            + quad_power(lambda s: (D + s)**elo*mp.exp(-(hi + s)**2), ehi))


def riesz_data_quad(y, c, beta):
    """The same by plain tanh-sinh at twice the digits, since it keeps about half of them at the points."""
    with mp.workdps(2*mp.mp.dps):
        lo, hi = min(y, c), max(y, c)
        return mp.quad(lambda r: abs(y - r)**(-ALPHA_D)*abs(r - c)**beta*mp.exp(-r**2),
                       [-mp.inf, lo, (lo + hi)/2, hi, mp.inf])


def shifted(g0, k, top):
    """S+ in the site frame, shifted so that the nodes g0 + j stay within 0..top."""
    st = s_plus(k)
    s = max(0, -(g0 + st[0])) - max(0, g0 + st[-1] - top)
    return [j + s for j in st]


def errors(Qs, ref, scale):
    """{rule: relative error}, None where the rule is undefined."""
    return {r: None if Q is None else abs(Q - ref)/scale for r, Q in Qs.items()}


def rl_job(nu, theta, n, h):
    """3a: errors of A, B and sep for the Riemann-Liouville integral at y = (n + theta) h, all k."""
    N = n + theta
    if N == 0:
        return None
    al, c, y, g0 = nu - 1, 1/mp.gamma(nu), N*h, n + int(2*theta)   # g0: the node at j = 0 in the point frame
    f = lambda g: mp.exp(g*h)
    K = lambda g: c*((N - g)*h)**al if g < N else 0
    T, ref = h*mp.fsum(K(g)*f(g) for g in range(1, int(mp.ceil(N)))), rl_ref(nu, y)
    scale = max(ref, T)
    Zp, ZA, ZB = point_moments(al, theta, 10, sides=(-1,)), end_moments(al, 1, N, 10), near_moments(al, 1, N, 10)
    out = {}
    for k in KS:
        st, ends = shifted(g0, k, 10**6), list(range(k))
        at_point = lambda d: h**(1 + al)*c*mp.fsum(x*f(g0 + j) for x, j in zip(d, st))
        pt = at_point(weights(Zp, st, theta))
        end = h**(1 + al)*c*mp.fsum(x*f(g) for g, x in enumerate(weights(ZA, ends)))
        sep = None
        if not (al < 0 and theta == 0 and n < k):   # else a node of the end stencil sits on y, where K is infinite
            d0 = weights(point_moments(0, 0, k, sides=(1,)), ends)
            sep = T + pt + h*mp.fsum(x*K(g)*f(g) for g, x in enumerate(d0))
        out[k] = errors({'A': T + pt + end, 'B': T + at_point(weights(ZB, st, theta)), 'sep': sep}, ref, scale)
    return out


def hilbert_job(theta, n, h):
    """3b: errors of A, B and sep at the near end for the finite Hilbert transform at y = -1 + (n + theta) h."""
    NL = n + theta
    if NL == 0:
        return None
    M, g0, c = int(2/h), n + int(2*theta), -1/mp.pi
    f = [mp.exp(-1 + g*h) for g in range(M + 1)]
    KF = [f[g]/(mp.pi*(NL - g)*h) for g in range(1, M) if g != NL]
    T, ref = h*mp.fsum(KF), hilbert_ref(-1 + NL*h)
    scale = max(abs(ref), h*mp.fsum(abs(v) for v in KF))
    Zp = point_moments(-1, theta, 10, odd=True)
    ZA, ZR = end_moments(-1, -1, NL, 10), end_moments(-1, 1, M - NL, 10)
    ZB = [a + b for a, b in zip(near_moments(-1, -1, NL, 10), point_moments(-1, theta, 10, sides=(1,), odd=True))]
    out = {}
    for k in KS:
        st, ends = shifted(g0, k, M), list(range(k))
        at_point = lambda d: c*mp.fsum(x*f[g0 + j] for x, j in zip(d, st))
        pt = at_point(weights(Zp, st, theta))
        far = c*mp.fsum(x*f[M - i] for i, x in enumerate(weights(ZR, ends)))
        near = c*mp.fsum(x*f[i] for i, x in enumerate(weights(ZA, ends)))
        sep = None
        if not (theta == 0 and n < k):
            d0 = weights(point_moments(0, 0, k, sides=(1,)), ends)
            sep = T + pt + far + h*mp.fsum(x*f[i]/(mp.pi*(NL - i)*h) for i, x in enumerate(d0))
        out[k] = errors({'A': T + pt + near + far, 'B': T + at_point(weights(ZB, st, theta)) + far, 'sep': sep},
                        ref, scale)
    return out


def stieltjes_job(theta, n, h):
    """3c: errors of end (its moments hold 1/(x + nu)) and sep (K in u) for the Stieltjes transform at y = nu h."""
    nu = n + theta
    if nu == 0:
        return None
    y = nu*h
    f = [mp.exp(-g*h) for g in range(int(R_MAX/h) + 1)]
    KF = [f[g]/(y + g*h) for g in range(1, len(f))]
    T, ref = h*mp.fsum(KF), stieltjes_ref(y)
    scale = max(ref, T)
    Z = stieltjes_moments(nu, 1, 10)
    out = {}
    for k in KS:
        ends = list(range(k))
        end = mp.fsum(x*f[g] for g, x in enumerate(weights(Z, ends)))
        sep = h*mp.fsum(x*f[g]/(y + g*h) for g, x in enumerate(weights(point_moments(0, 0, k, sides=(1,)), ends)))
        out[k] = errors({'end': T + end, 'sep': T + sep}, ref, scale)
    return out


def riesz_data_job(beta, theta_y, theta_c, gap, hs):
    """3d: {h: {k: errors of A', merged and sep}} at y = c - gap h, with the merged moments computed once."""
    if gap == 0 and beta - ALPHA_D <= -1:
        return None
    Z = merged_moments(beta, theta_y, theta_c, gap, 10)
    return {h: riesz_data_errors(Z, beta, theta_y, theta_c, gap, h) for h in hs}


def riesz_data_errors(Z, beta, theta_y, theta_c, gap, h):
    """3d at one h: |y - r|^(-1/2) |r - c|^beta e^(-r^2), with c = 1/2 + theta_c h and nodes at y + (j + theta_y) h."""
    al, p = ALPHA_D, 1 - ALPHA_D + beta
    c = C_D + theta_c*h
    y = c - gap*h
    u = lambda x: mp.exp(-(y + x*h)**2)
    xs = [j + theta_y for j in range(int(mp.ceil((-R_D - y)/h - theta_y)), int(mp.floor((R_D - y)/h - theta_y)) + 1)]
    T = h**p*mp.fsum(abs(x)**(-al)*abs(x - gap)**beta*u(x) for x in xs if x != 0 and x != gap)
    ref = riesz_data_ref(y, c, beta)
    scale = max(ref, T)
    ycorr = lambda st: mp.fsum(d*abs(j + theta_y - gap)**beta*u(j + theta_y)
                               for d, j in zip(weights(point_moments(-al, theta_y, len(st)), st, theta_y), st))
    out = {}
    for k in KS:
        st = s_plus(k)
        sc = [j + theta_c for j in st]   # c's stencil in its frame
        merged = mp.fsum(d*u(j + theta_y) for d, j in zip(weights(Z, st, theta_y), st))
        sep, a1 = None, merged           # at gap 0 the two points are one site, and A' is the merged rule
        if gap and not (beta < 0 and gap - theta_y in st) and -gap not in sc:   # else u_y or u_c is infinite there
            dc = weights(point_moments(beta, theta_c, k), st, theta_c)
            sep = ycorr(st) + mp.fsum(d*abs(z + gap)**(-al)*u(z + gap) for d, z in zip(dc, sc))
        if gap:
            sty = y_stencil(k, theta_y, gap, beta)
            dc = weights(c_moments(Z, beta, theta_y, gap, sty), st, theta_c)
            a1 = ycorr(sty) + mp.fsum(d*u(z + gap) for d, z in zip(dc, sc))
        out[k] = errors({"A'": T + h**p*a1, 'merged': T + h**p*merged, 'sep': None if sep is None else T + h**p*sep},
                        ref, scale)
    return out


def rel_diff(a, b):
    """Largest difference relative to each entry of b, absolute where the entry is zero."""
    return max(abs(x - y)/(abs(y) or 1) for x, y in zip(a, b))


def moment_check(kind, *args):
    """Largest relative difference of one set of moments against a second route."""
    if kind == 'end':
        return rel_diff(end_moments(*args, 10), end_moments_plana(*args, 10))
    if kind == 'stieltjes':
        nu, theta = args
        return rel_diff(stieltjes_moments(nu, first_node(theta, 1), 10),
                        moments(lambda x: 1/(x + nu), theta, 10, sides=(1,), sing=(-nu,)))
    if kind == 'merged':
        theta, = args
        return rel_diff(merged_moments(BETAS[0], theta, theta, 0, 10), point_moments(BETAS[0] - ALPHA_D, theta, 10))
    if kind == 'beta0':   # c's factor is 1, and T leaves out the node on c if there is one
        theta_y, theta_c, n = args
        gap = n + (theta_c - theta_y) % 1
        node = [gap**(m - ALPHA_D) if theta_c == 0 else 0 for m in range(10)]
        return rel_diff(merged_moments(0, theta_y, theta_c, gap, 10),
                        [z - x for z, x in zip(point_moments(-ALPHA_D, theta_y, 10), node)])
    theta, n = args   # beta = -alpha: w is even about gap/2, and so are the nodes
    Z = merged_moments(-ALPHA_D, theta, theta, n, 10)
    with extra_digits(10, n):
        mirror = [mp.fsum(mp.binomial(m, l)*n**(m - l)*(-1)**l*Z[l] for l in range(m + 1)) for m in range(10)]
    return rel_diff(mirror, Z)


REFS = {'3a': (rl_ref, rl_quad), '3b': (hilbert_ref, hilbert_quad), '3c': (stieltjes_ref, stieltjes_quad),
        '3d': (riesz_data_ref, riesz_data_quad)}


def ref_check(case, *args):
    """Relative difference of the reference of a case against quadrature."""
    ref, quad = REFS[case]
    r = ref(*args)
    return abs(r - quad(*args))/abs(r)


JOBS = {'3a': rl_job, '3b': hilbert_job, '3c': stieltjes_job, '3d': riesz_data_job, 'check': moment_check,
        'ref': ref_check}


def job(args):
    with mp.workdps(DPS):
        return JOBS[args[0]](*args[1:])


END_CHECKS = ((-mp.mpf(1)/2, 1), (-mp.mpf(7)/10, 1), (mp.mpf(1)/2, 1), (-1, -1), (-1, 1))   # (alpha, sign)
END_NS = (mp.mpf(1)/2, 1, mp.mpf(7)/2, 64)
STIELTJES_NUS = (mp.mpf(1)/2, 1, mp.mpf(5)/2, 64)
GAP_CHECKS = (1, 7, 64)
REF_POINTS = {'3a': (mp.mpf(1)/128, 1), '3b': (-1 + mp.mpf(1)/128, 0), '3c': (mp.mpf(1)/128, 1),
              '3d': ((C_D - mp.mpf(1)/32, C_D), (-C_D + mp.mpf(1)/64, C_D + mp.mpf(1)/64))}


def check_jobs():
    """The cross-checks of the moments and of the references."""
    jobs = [('check', 'end', a, s, N) for a, s in END_CHECKS for N in END_NS]
    jobs += [('check', 'stieltjes', nu, th) for nu in STIELTJES_NUS for th in THETAS]
    jobs += [('check', 'merged', th) for th in THETAS]
    jobs += [('check', 'beta0', ty, tc, n) for ty, tc in PAIRS for n in GAP_CHECKS]
    jobs += [('check', 'mirror', th, n) for th in THETAS for n in GAP_CHECKS]
    jobs += [('ref', '3a', nu, y) for nu in NUS for y in REF_POINTS['3a']]
    jobs += [('ref', case, y) for case in ('3b', '3c') for y in REF_POINTS[case]]
    return jobs + [('ref', '3d', y, c, b) for b in BETAS for y, c in REF_POINTS['3d']]


def distances():
    """(n, h): every n up to 1/h at both h of H_SUP, and the distance Y0 at every h of HS."""
    return [(n, h) for h in H_SUP for n in range(int(1/h) + 1)] + [(int(Y0/h), h) for h in HS]


def end_jobs():
    """3a to 3c: one job per n and h."""
    return ([('3a', nu, th, n, h) for nu in NUS for th in THETAS for n, h in distances()]
            + [(case, th, n, h) for case in ('3b', '3c') for th in THETAS for n, h in distances()])


def data_jobs():
    """3d: one job per gap, with every h at which that gap is used."""
    hs = {}
    for n, h in distances():
        hs.setdefault(n, set()).add(h)
    return [('3d', b, ty, tc, n + (tc - ty) % 1, tuple(sorted(hs[n]))) for b in BETAS for ty, tc in PAIRS
            for n in sorted(hs)]


def print_checks(res):
    print('   references against quadrature at two points each:')
    for nu in NUS:
        diff = max(res[('ref', '3a', nu, y)] for y in REF_POINTS['3a'])
        print('      %-34s max rel diff %.0e' % ('3a nu = %s' % mp.nstr(nu, 2), diff))
    for case in ('3b', '3c'):
        print('      %-34s max rel diff %.0e' % (case, max(res[('ref', case, y)] for y in REF_POINTS[case])))
    for b in BETAS:
        diff = max(res[('ref', '3d', y, c, b)] for y, c in REF_POINTS['3d'])
        print('      %-34s max rel diff %.0e' % ('3d beta = %s' % mp.nstr(b, 2), diff))
    with mp.workdps(DPS):
        diff = abs(riesz_data_ref(C_D, C_D, BETAS[0])/mp.sqrt(mp.pi) - 1)
    print('      %-34s rel diff %.0e' % ('3d y = c, beta = 1/2: sqrt(pi)', diff))
    print('   moments against a second route:')
    line = '      %-34s max rel diff %.0e  %s'
    for a, s in END_CHECKS:
        diff = max(res[('check', 'end', a, s, N)] for N in END_NS)
        name = 'A end, alpha %s, sign %+d' % (mp.nstr(a, 2), s)
        print(line % (name, diff, 'Abel-Plana beyond the end, N = 1/2 .. 64'))
    diff = max(res[('check', 'stieltjes', nu, th)] for nu in STIELTJES_NUS for th in THETAS)
    print(line % ('3c end, nu = 1/2 .. 64', diff, 'Abel-Plana (mlib.moments)'))
    diff = max(res[('check', 'merged', th)] for th in THETAS)
    print(line % ('3d merged, beta 1/2, gap 0', diff, 'one site with the exponent beta - 1/2'))
    diff = max(res[('check', 'beta0', ty, tc, n)] for ty, tc in PAIRS for n in GAP_CHECKS)
    print(line % ('3d merged, beta 0, gap 1 .. 64', diff, "y's universal moments, less the node on c"))
    diff = max(res[('check', 'mirror', th, n)] for th in THETAS for n in GAP_CHECKS)
    print(line % ('3d merged, beta -1/2, gap 1 .. 64', diff, 'their mirror image about gap/2'))


def is_num(e):
    return isinstance(e, mp.mpf)


def cell(e):
    return e if e == '-' else 'undef' if e is None else '%.0e' % e


def err(res, key, k, rule):
    """The error of a rule, '-' where the job has no output, None where the rule is undefined."""
    return '-' if res[key] is None else res[key][k][rule]


def order_verdict(errs, hs, expected):
    """The observed order from the last two h and the verdict, or undef."""
    if not all(is_num(e) for e in errs[-2:]):
        return 'undef'
    return '%5.2f %s' % (order(errs, hs), verdict(errs, hs, expected, floor=FLOOR))


def row(label, e1, e2, ef, expected):
    """One row: the errors at the n of SHOW, the largest error over n with its order, and the order at Y0."""
    sup = [max((e for e in es if is_num(e)), default=None) for es in (e1, e2)]
    fixed = order_verdict(ef, HS, expected[1])
    if fixed != 'undef':
        fixed += ' (%.0e)' % ef[-1]
    return '%s%s %6s %-10s %s' % (label, ''.join('%6s' % cell(e1[n]) for n in SHOW), cell(sup[0]),
                                   order_verdict(sup, H_SUP, expected[0]), fixed)


def close(e, base, n):
    return is_num(e[n]) and e[n] <= 10*base[n]


def up_to(e, base):
    """The largest n up to which e stays within 10 times base."""
    last = '-'
    for n in [n for n in range(len(e)) if e[n] != '-']:
        if not close(e, base, n):
            break
        last = n
    return last


def from_n(e, base):
    """The smallest n from which e stays within 10 times base."""
    first = '-'
    for n in reversed([n for n in range(len(e)) if e[n] != '-']):
        if not close(e, base, n):
            break
        first = n
    return first


def table(res, c):
    """One case: a row per parameters, k and rule, then how far the other rules stay within 10 times the first."""
    print(c['title'])
    print('      expected orders: ' + c['expected_text'])
    for line in c['notes']:
        print('      ' + line)
    print('      %-15s k rule  ' % '' + ''.join('%6d' % n for n in SHOW) + '    sup order      at Y0: order')
    base, up, down = c['rules'][0], c['up'], c['rules'][-1]
    reach = []
    for p in c['params']:
        text = []
        for k in KS:
            e1 = {}
            for rule in c['rules']:
                e = [[err(res, (c['case'],) + p + (n, h), k, rule) for n in range(int(1/h) + 1)] for h in H_SUP]
                ef = [err(res, (c['case'],) + p + (int(Y0/h), h), k, rule) for h in HS]
                print(row('      %-15s%2d %-6s' % (c['label'](p), k, rule), e[0], e[1], ef, c['expected'](p, k)))
                e1[rule] = e[0]
            text.append('k = %d: %s%s %s' % (k, '' if up is None else '%s %s, ' % (up, up_to(e1[up], e1[base])),
                                             down, from_n(e1[down], e1[base])))
        reach.append('      %-15s%s' % (c['label'](p), '   '.join(text)))
    ups = '' if up is None else up + ' up to n, '
    print('      within 10 times %s at h = 1/%d: %s%s from n' % (base, 1/H_SUP[0], ups, down))
    for line in reach:
        print(line)


HALF = mp.mpf(1)/2
CASES = [
    dict(case='3a', rules=('A', 'B', 'sep'), up='B', params=[(nu, th) for nu in NUS for th in THETAS],
         label=lambda p: 'nu %s th %s' % (mp.nstr(p[0], 2), mp.nstr(p[1], 2)),
         expected=lambda p, k: (k, k + min(p[0], 1)), expected_text='sup k, at Y0 k + min(nu, 1)',
         title='   3a Riemann-Liouville (y - r)^(nu - 1)/Gamma(nu) on [0, y], f = e^r, y = (n + theta) h', notes=[]),
    dict(case='3b', rules=('A', 'B', 'sep'), up='B', params=[(th,) for th in THETAS],
         label=lambda p: 'th %s' % mp.nstr(p[0], 2), expected=lambda p, k: (k, k), expected_text='sup k, at Y0 k',
         title='   3b finite Hilbert 1/(pi (y - r)) on [-1, 1], f = e^r, y = -1 + (n + theta) h',
         notes=['the far end gets A in all three rules']),
    dict(case='3c', rules=('end', 'sep'), up=None, params=[(th,) for th in THETAS],
         label=lambda p: 'th %s' % mp.nstr(p[0], 2), expected=lambda p, k: (k, k + 1),
         expected_text='sup k, at Y0 k + 1',
         title='   3c Stieltjes 1/(y + r) on [0, inf), f = e^(-r), y = (n + theta) h',
         notes=['end: the end moments hold 1/(x + n + theta); sep: a regular end with K in u']),
    dict(case='3d', rules=("A'", 'merged', 'sep'), up='merged', params=[(b, ty, tc) for b in BETAS for ty, tc in PAIRS],
         label=lambda p: 'b %4s %s %s' % tuple(mp.nstr(x, 2) for x in p),
         expected=lambda p, k: (k + min(HALF, p[0] + HALF), k + HALF),
         expected_text='sup k + min(1/2, beta + 1/2), at Y0 k + 1/2',
         title='   3d Riesz |y - r|^(-1/2) and data |r - c|^beta, f = e^(-r^2), c = 1/2 + theta_c h, y = c - gap h',
         notes=['gap = n + (theta_c - theta_y) mod 1; rows by beta, theta_y, theta_c',
                "A': y universal, c's moments hold y's factor after y's correction; for beta < 0 a node of y's",
                "stencil on c gives way to the next node out; at gap 0 A' is the merged rule",
                'merged: one local problem with S+ around y (spec 9.1); sep: both universal, the other factor in u']),
]


def timing():
    """Seconds on one core at 40 digits for the moments m < 20: a data point per gap, a grid end per n."""
    data, end = [], []
    with mp.workdps(40):
        for n in (1, 16, 64, 128):
            t = time.time()
            merged_moments(BETAS[0], THETAS[0], THETAS[0], n, 20)
            data.append(time.time() - t)
            t = time.time()
            end_moments(-HALF, 1, n, 20)
            end.append(time.time() - t)
    return data, end


def run():
    print('M. Item 3: points that meet a fixed end')
    jobs = list(dict.fromkeys(data_jobs() + end_jobs() + check_jobs()))
    res = dict(zip(jobs, pmap(job, jobs)))
    for j in [j for j in jobs if j[0] == '3d']:   # one entry per gap and h
        for h in j[5]:
            res[j[:4] + (int(j[4]), h)] = None if res[j] is None else res[j][h]
    print_checks(res)
    h1, h2 = [int(1/h) for h in H_SUP]
    print('   Rules at an end (3a, 3b): A, the point universal and the end moments hold its factor after its')
    print('   correction; B, one local problem with the stencil around the point (spec 9.1); sep, the point universal')
    print('   and a regular end with K in u. Columns: the error at n at h = 1/%d; sup, the largest error over' % h1)
    print('   n h <= 1 at h = 1/%d and its order to 1/%d; at Y0, the order at the distance %s from the end or from c'
          % (h1, h2, mp.nstr(Y0, 3)))
    print('   (plus the fraction of h that theta fixes) from h = 1/%d to 1/%d, and the error at 1/%d. The jobs run'
          % (1/HS[-2], 1/HS[-1], 1/HS[-1]))
    print('   at %d digits, moments that hold a factor n steps away at k log10(n + 1) + 20 more.' % DPS)
    print('   Last lines: how far the second rule (up to n) and the third (from n) stay within 10 times the first.')
    for c in CASES:
        table(res, c)
    data, end = timing()
    print('   time of the moments m < 20 at 40 digits on one core, n = 1, 16, 64, 128: a data point %.0f to %.0f s per'
          ' gap, a grid end %.1f to %.1f s per n' % (min(data), max(data), min(end), max(end)))
```

- [ ] **Step 3: Run it**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py M > out_m.txt 2>&1; cat out_m.txt`
Expected, in about 10 minutes:

```text
M. Item 3: points that meet a fixed end
   references against quadrature at two points each:
      3a nu = 0.5                        max rel diff 1e-61
      3a nu = 0.3                        max rel diff 1e-61
      3a nu = 1.5                        max rel diff 0e+00
      3b                                 max rel diff 1e-61
      3c                                 max rel diff 0e+00
      3d beta = 0.5                      max rel diff 1e-61
      3d beta = -0.5                     max rel diff 9e-62
      3d y = c, beta = 1/2: sqrt(pi)     rel diff 0e+00
   moments against a second route:
      A end, alpha -0.5, sign +1         max rel diff 5e-58  Abel-Plana beyond the end, N = 1/2 .. 64
      A end, alpha -0.7, sign +1         max rel diff 3e-58  Abel-Plana beyond the end, N = 1/2 .. 64
      A end, alpha 0.5, sign +1          max rel diff 1e-57  Abel-Plana beyond the end, N = 1/2 .. 64
      A end, alpha -1, sign -1           max rel diff 5e-58  Abel-Plana beyond the end, N = 1/2 .. 64
      A end, alpha -1, sign +1           max rel diff 5e-58  Abel-Plana beyond the end, N = 1/2 .. 64
      3c end, nu = 1/2 .. 64             max rel diff 4e-57  Abel-Plana (mlib.moments)
      3d merged, beta 1/2, gap 0         max rel diff 2e-81  one site with the exponent beta - 1/2
      3d merged, beta 0, gap 1 .. 64     max rel diff 1e-61  y's universal moments, less the node on c
      3d merged, beta -1/2, gap 1 .. 64  max rel diff 2e-81  their mirror image about gap/2
   Rules at an end (3a, 3b): A, the point universal and the end moments hold its factor after its
   correction; B, one local problem with the stencil around the point (spec 9.1); sep, the point universal
   and a regular end with K in u. Columns: the error at n at h = 1/64; sup, the largest error over
   n h <= 1 at h = 1/64 and its order to 1/128; at Y0, the order at the distance 0.5 from the end or from c
   (plus the fraction of h that theta fixes) from h = 1/512 to 1/1024, and the error at 1/1024. The jobs run
   at 60 digits, moments that hold a factor n steps away at k log10(n + 1) + 20 more.
   Last lines: how far the second rule (up to n) and the third (from n) stay within 10 times the first.
   3a Riemann-Liouville (y - r)^(nu - 1)/Gamma(nu) on [0, y], f = e^r, y = (n + theta) h
      expected orders: sup k, at Y0 k + min(nu, 1)
                      k rule       0     1     2     4     8    16    32    64    sup order      at Y0: order
      nu 0.5 th 0.0   2 A          - 9e-06 8e-06 6e-06 5e-06 4e-06 3e-06 2e-06  9e-06  2.01 ok    2.49 ok (3e-09)
      nu 0.5 th 0.0   2 B          - 7e-05 9e-05 2e-04 3e-04 5e-04 1e-03 2e-03  2e-03  1.01 LOW   1.00 LOW (6e-05)
      nu 0.5 th 0.0   2 sep        - undef 4e-03 3e-04 3e-05 9e-07 2e-06 2e-06  4e-03  0.01 LOW   2.46 ok (3e-09)
      nu 0.5 th 0.0   6 A          - 2e-13 2e-14 7e-15 4e-16 3e-15 4e-15 4e-15  2e-13  6.02 ok    6.45 ok (8e-23)
      nu 0.5 th 0.0   6 B          - 2e-13 2e-14 5e-12 2e-10 6e-09 2e-07 7e-06  7e-06  1.03 LOW   1.01 LOW (1e-08)
      nu 0.5 th 0.0   6 sep        - undef undef undef 5e-06 1e-08 5e-11 4e-13  2e-04  0.03 LOW   7.04 ok (1e-19)
      nu 0.5 th 0.0  10 A          - 4e-21 1e-21 6e-22 3e-22 1e-22 4e-23 8e-24  4e-21 10.04 ok   11.55 ok (4e-37)
      nu 0.5 th 0.0  10 B          - 4e-21 1e-21 6e-22 6e-18 5e-15 3e-12 1e-09  1e-09  1.03 LOW   1.01 LOW (1e-13)
      nu 0.5 th 0.0  10 sep        - undef undef undef undef 4e-09 3e-13 7e-17  3e-05  0.04 LOW  11.12 ok (4e-27)
      nu 0.5 th 0.5   2 A      2e-05 1e-05 1e-05 8e-06 6e-06 5e-06 4e-06 3e-06  2e-05  2.02 ok    2.50 ok (4e-09)
      nu 0.5 th 0.5   2 B      1e-04 1e-04 2e-04 2e-04 3e-04 6e-04 1e-03 2e-03  2e-03  1.03 LOW   1.01 LOW (6e-05)
      nu 0.5 th 0.5   2 sep    2e-01 1e-02 2e-03 2e-04 2e-05 8e-07 3e-06 3e-06  2e-01  0.00 LOW   2.47 ok (4e-09)
      nu 0.5 th 0.5   6 A      3e-13 3e-14 1e-14 4e-15 2e-15 4e-15 5e-15 5e-15  3e-13  6.02 ok    6.45 ok (9e-23)
      nu 0.5 th 0.5   6 B      3e-13 3e-14 1e-12 2e-11 4e-10 9e-09 2e-07 7e-06  7e-06  1.09 LOW   1.02 LOW (1e-08)
      nu 0.5 th 0.5   6 sep    3e-01 2e-01 1e-01 1e-02 3e-06 8e-09 5e-11 4e-13  3e-01 -0.00 LOW   7.03 ok (1e-19)
      nu 0.5 th 0.5  10 A      9e-21 2e-21 1e-21 6e-22 3e-22 1e-22 4e-23 7e-24  9e-21 10.04 ok   10.60 ok (7e-37)
      nu 0.5 th 0.5  10 B      9e-21 2e-21 1e-21 3e-20 2e-17 8e-15 3e-12 2e-09  2e-09  1.14 LOW   1.04 LOW (2e-13)
      nu 0.5 th 0.5  10 sep    3e-01 3e-01 4e-01 4e-01 5e-03 2e-09 2e-13 7e-17  5e-01  0.01 LOW  11.11 ok (4e-27)
      nu 0.3 th 0.0   2 A          - 9e-06 9e-06 8e-06 6e-06 6e-06 5e-06 4e-06  9e-06  2.01 ok    2.30 ok (8e-09)
      nu 0.3 th 0.0   2 B          - 4e-05 6e-05 1e-04 2e-04 3e-04 6e-04 1e-03  1e-03  1.02 LOW   1.00 LOW (3e-05)
      nu 0.3 th 0.0   2 sep        - undef 4e-03 3e-04 3e-05 1e-06 4e-06 4e-06  4e-03  0.01 LOW   2.29 ok (8e-09)
      nu 0.3 th 0.0   6 A          - 1e-13 8e-15 3e-15 7e-15 8e-15 8e-15 8e-15  1e-13  6.02 ok    6.29 ok (2e-22)
      nu 0.3 th 0.0   6 B          - 1e-13 8e-15 3e-12 1e-10 4e-09 1e-07 4e-06  4e-06  1.03 LOW   1.01 LOW (7e-09)
      nu 0.3 th 0.0   6 sep        - undef undef undef 6e-06 1e-08 6e-11 4e-13  2e-04  0.02 LOW   7.04 ok (1e-19)
      nu 0.3 th 0.0  10 A          - 3e-21 7e-22 4e-22 2e-22 6e-23 9e-24 1e-23  3e-21 10.04 ok   10.08 ok (8e-36)
      nu 0.3 th 0.0  10 B          - 3e-21 7e-22 4e-22 4e-18 3e-15 1e-12 8e-10  8e-10  1.03 LOW   1.01 LOW (8e-14)
      nu 0.3 th 0.0  10 sep        - undef undef undef undef 5e-09 4e-13 9e-17  5e-05  0.03 LOW  11.13 ok (5e-27)
      nu 0.3 th 0.5   2 A      5e-05 4e-05 3e-05 3e-05 2e-05 2e-05 2e-05 2e-05  5e-05  2.01 ok    2.30 ok (3e-08)
      nu 0.3 th 0.5   2 B      1e-04 1e-04 1e-04 1e-04 2e-04 3e-04 6e-04 1e-03  1e-03  1.04 LOW   1.01 LOW (3e-05)
      nu 0.3 th 0.5   2 sep    1e-01 1e-02 2e-03 2e-04 5e-06 2e-05 2e-05 1e-05  1e-01  0.00 LOW   2.30 ok (3e-08)
      nu 0.3 th 0.5   6 A      3e-13 1e-14 2e-14 2e-14 2e-14 2e-14 2e-14 2e-14  3e-13  6.02 ok    6.29 ok (5e-22)
      nu 0.3 th 0.5   6 B      3e-13 1e-14 6e-13 1e-11 2e-10 5e-09 1e-07 4e-06  4e-06  1.09 LOW   1.02 LOW (7e-09)
      nu 0.3 th 0.5   6 sep    2e-01 1e-01 1e-01 1e-02 3e-06 9e-09 5e-11 4e-13  2e-01 -0.00 LOW   7.03 ok (1e-19)
      nu 0.3 th 0.5  10 A      9e-21 5e-22 9e-22 3e-22 1e-22 2e-23 2e-23 4e-23  9e-21 10.04 ok   10.21 ok (2e-35)
      nu 0.3 th 0.5  10 B      9e-21 5e-22 9e-22 2e-20 1e-17 5e-15 2e-12 9e-10  9e-10  1.14 LOW   1.04 LOW (9e-14)
      nu 0.3 th 0.5  10 sep    2e-01 2e-01 4e-01 4e-01 7e-03 3e-09 3e-13 8e-17  5e-01  0.01 LOW  11.11 ok (5e-27)
      nu 1.5 th 0.0   2 A          - 1e-05 6e-06 3e-06 2e-06 8e-07 4e-07 1e-07  1e-05  2.00 ok    2.99 ok (9e-11)
      nu 1.5 th 0.0   2 B          - 1e-04 2e-04 4e-04 8e-04 2e-03 3e-03 8e-03  8e-03  1.01 LOW   1.00 LOW (2e-04)
      nu 1.5 th 0.0   2 sep        - 6e-02 3e-03 3e-04 4e-05 6e-06 8e-07 5e-08  6e-02  0.02 LOW   3.01 ok (2e-10)
      nu 1.5 th 0.0   6 A          - 2e-13 1e-13 6e-14 3e-14 1e-14 6e-15 3e-15  2e-13  6.02 ok    7.00 ok (2e-23)
      nu 1.5 th 0.0   6 B          - 2e-13 1e-13 1e-11 6e-10 2e-08 7e-07 3e-05  3e-05  1.02 LOW   1.01 LOW (4e-08)
      nu 1.5 th 0.0   6 sep        - 2e-01 9e-02 9e-03 1e-06 3e-09 2e-11 2e-13  2e-01  0.00 LOW   7.03 ok (5e-20)
      nu 1.5 th 0.0  10 A          - 7e-21 4e-21 2e-21 1e-21 5e-22 2e-22 8e-23  7e-21 10.04 ok   11.01 ok (1e-35)
      nu 1.5 th 0.0  10 B          - 7e-21 4e-21 2e-21 2e-17 1e-14 9e-12 5e-09  5e-09  1.03 LOW   1.01 LOW (5e-13)
      nu 1.5 th 0.0  10 sep        - 3e-01 2e-01 2e-01 2e-03 5e-10 5e-14 2e-17  3e-01  0.00 LOW  11.11 ok (7e-28)
      nu 1.5 th 0.5   2 A      7e-05 2e-05 9e-06 5e-06 2e-06 1e-06 5e-07 2e-07  7e-05  2.01 ok    3.03 ok (1e-10)
      nu 1.5 th 0.5   2 B      2e-04 3e-04 4e-04 6e-04 1e-03 2e-03 4e-03 8e-03  8e-03  1.03 LOW   1.01 LOW (2e-04)
      nu 1.5 th 0.5   2 sep    1e-02 8e-03 1e-03 2e-04 4e-05 5e-06 7e-07 7e-09  1e-02  0.25 LOW   2.98 ok (2e-10)
      nu 1.5 th 0.5   6 A      3e-13 2e-13 1e-13 6e-14 3e-14 1e-14 6e-15 3e-15  3e-13  6.02 ok    7.00 ok (2e-23)
      nu 1.5 th 0.5   6 B      3e-13 2e-13 3e-12 6e-11 1e-09 3e-08 8e-07 3e-05  3e-05  1.09 LOW   1.02 LOW (4e-08)
      nu 1.5 th 0.5   6 sep    3e-01 7e-02 2e-02 5e-04 5e-07 2e-09 2e-11 2e-13  3e-01  0.01 LOW   7.02 ok (4e-20)
      nu 1.5 th 0.5  10 A      8e-21 5e-21 3e-21 2e-21 9e-22 4e-22 2e-22 8e-23  8e-21 10.04 ok   11.00 ok (1e-35)
      nu 1.5 th 0.5  10 B      8e-21 5e-21 3e-21 8e-20 7e-17 3e-14 1e-11 6e-09  6e-09  1.14 LOW   1.04 LOW (5e-13)
      nu 1.5 th 0.5  10 sep    4e-01 2e-01 1e-01 6e-02 1e-04 3e-10 4e-14 1e-17  4e-01  0.00 LOW  11.10 ok (7e-28)
      within 10 times A at h = 1/64: B up to n, sep from n
      nu 0.5 th 0.0  k = 2: B 1, sep 8   k = 6: B 2, sep -   k = 10: B 4, sep -
      nu 0.5 th 0.5  k = 2: B 0, sep 6   k = 6: B 1, sep -   k = 10: B 3, sep -
      nu 0.3 th 0.0  k = 2: B 3, sep 7   k = 6: B 2, sep -   k = 10: B 4, sep -
      nu 0.3 th 0.5  k = 2: B 8, sep 4   k = 6: B 1, sep -   k = 10: B 3, sep -
      nu 1.5 th 0.0  k = 2: B -, sep 14   k = 6: B 2, sep -   k = 10: B 4, sep -
      nu 1.5 th 0.5  k = 2: B 0, sep 11   k = 6: B 1, sep -   k = 10: B 3, sep -
   3b finite Hilbert 1/(pi (y - r)) on [-1, 1], f = e^r, y = -1 + (n + theta) h
      expected orders: sup k, at Y0 k
      the far end gets A in all three rules
                      k rule       0     1     2     4     8    16    32    64    sup order      at Y0: order
      th 0.0          2 A          - 1e-05 1e-05 1e-05 1e-05 1e-05 1e-05 1e-05  1e-05  2.12 ok    2.13 ok (3e-08)
      th 0.0          2 B          - 3e-05 3e-05 4e-05 6e-05 1e-04 2e-04 3e-04  3e-04  1.23 LOW   1.14 LOW (6e-06)
      th 0.0          2 sep        - undef 2e-03 2e-04 6e-06 9e-06 1e-05 1e-05  2e-03  0.10 LOW   2.12 ok (3e-08)
      th 0.0          6 A          - 8e-14 2e-14 2e-14 2e-14 2e-14 2e-14 3e-14  8e-14  6.12 ok    6.13 ok (9e-22)
      th 0.0          6 B          - 8e-14 2e-14 1e-12 3e-11 1e-09 3e-08 1e-06  1e-06  1.22 LOW   1.13 LOW (1e-09)
      th 0.0          6 sep        - undef undef undef 5e-06 8e-09 4e-11 2e-13  2e-04  0.12 LOW   7.18 ok (5e-20)
      th 0.0         10 A          - 2e-21 2e-23 4e-23 3e-23 6e-23 7e-23 9e-23  2e-21 10.14 ok   10.14 ok (4e-35)
      th 0.0         10 B          - 2e-21 2e-23 4e-23 1e-18 8e-16 4e-13 2e-10  2e-10  1.22 LOW   1.14 LOW (2e-14)
      th 0.0         10 sep        - undef undef undef undef 4e-09 3e-13 6e-17  5e-05  0.13 LOW  11.26 ok (2e-27)
      th 0.5          2 A      2e-06 5e-07 3e-07 1e-07 4e-08 3e-09 2e-08 3e-08  2e-06  2.07 ok    3.11 ok (4e-12)
      th 0.5          2 B      3e-05 2e-05 2e-05 3e-05 4e-05 7e-05 1e-04 2e-04  2e-04  1.18 LOW   1.11 LOW (5e-06)
      th 0.5          2 sep    6e-02 6e-03 7e-04 9e-05 1e-05 1e-06 1e-07 1e-08  6e-02  0.10 LOW   3.11 ok (3e-11)
      th 0.5          6 A      4e-14 9e-15 5e-15 2e-15 7e-16 5e-18 3e-16 5e-16  4e-14  6.10 ok    7.10 ok (9e-25)
      th 0.5          6 B      4e-14 9e-15 2e-13 3e-12 5e-11 1e-09 3e-08 8e-07  8e-07  1.24 LOW   1.13 LOW (1e-09)
      th 0.5          6 sep    1e-01 1e-01 8e-02 1e-02 2e-06 5e-09 3e-11 2e-13  1e-01  0.10 LOW   7.14 ok (5e-20)
      th 0.5         10 A      1e-21 3e-22 2e-22 7e-23 2e-23 1e-24 9e-24 1e-23  1e-21 10.12 ok   11.09 ok (4e-37)
      th 0.5         10 B      1e-21 3e-22 2e-22 4e-21 3e-18 1e-15 4e-13 2e-10  2e-10  1.30 LOW   1.14 LOW (1e-14)
      th 0.5         10 sep    2e-01 2e-01 4e-01 4e-01 6e-03 2e-09 2e-13 4e-17  5e-01  0.09 LOW  11.22 ok (2e-27)
      within 10 times A at h = 1/64: B up to n, sep from n
      th 0.0         k = 2: B 18, sep 5   k = 6: B 3, sep 63   k = 10: B 4, sep -
      th 0.5         k = 2: B -, sep 30   k = 6: B 1, sep -   k = 10: B 3, sep -
   3c Stieltjes 1/(y + r) on [0, inf), f = e^(-r), y = (n + theta) h
      expected orders: sup k, at Y0 k + 1
      end: the end moments hold 1/(x + n + theta); sep: a regular end with K in u
                      k rule       0     1     2     4     8    16    32    64    sup order      at Y0: order
      th 0.0          2 end        - 2e-06 2e-06 1e-06 7e-07 5e-07 3e-07 3e-07  2e-06  2.24 ok    3.00 ok (8e-11)
      th 0.0          2 sep        - 1e-02 2e-03 4e-04 9e-05 2e-05 4e-06 1e-06  1e-02  0.25 LOW   3.00 ok (1e-09)
      th 0.0          6 end        - 3e-14 2e-14 2e-14 1e-14 7e-15 5e-15 4e-15  3e-14  6.22 ok    7.00 ok (2e-23)
      th 0.0          6 sep        - 2e-03 2e-04 1e-05 5e-07 1e-08 3e-10 7e-12  2e-03  0.25 LOW   6.96 ok (2e-18)
      th 0.0         10 end        - 1e-21 7e-22 5e-22 3e-22 2e-22 2e-22 1e-22  1e-21 10.19 ok   10.99 ok (1e-35)
      th 0.0         10 sep        - 1e-03 8e-05 2e-06 2e-08 1e-10 3e-13 7e-16  1e-03  0.25 LOW  10.87 ok (6e-26)
      th 0.5          2 end    3e-06 2e-06 1e-06 9e-07 7e-07 5e-07 3e-07 3e-07  3e-06  2.21 ok    3.00 ok (8e-11)
      th 0.5          2 sep    4e-02 4e-03 1e-03 3e-04 8e-05 2e-05 4e-06 1e-06  4e-02  0.22 LOW   2.99 ok (1e-09)
      th 0.5          6 end    5e-14 3e-14 2e-14 1e-14 1e-14 7e-15 5e-15 4e-15  5e-14  6.19 ok    7.00 ok (2e-23)
      th 0.5          6 sep    2e-02 7e-04 1e-04 8e-06 4e-07 1e-08 2e-10 6e-12  2e-02  0.22 LOW   6.95 ok (2e-18)
      th 0.5         10 end    1e-21 8e-22 6e-22 4e-22 3e-22 2e-22 2e-22 1e-22  1e-21 10.16 ok   10.99 ok (1e-35)
      th 0.5         10 sep    1e-02 3e-04 3e-05 1e-06 1e-08 8e-11 3e-13 6e-16  1e-02  0.22 LOW  10.86 ok (5e-26)
      within 10 times end at h = 1/64: sep from n
      th 0.0         k = 2: sep 38   k = 6: sep -   k = 10: sep -
      th 0.5         k = 2: sep 38   k = 6: sep -   k = 10: sep -
   3d Riesz |y - r|^(-1/2) and data |r - c|^beta, f = e^(-r^2), c = 1/2 + theta_c h, y = c - gap h
      expected orders: sup k + min(1/2, beta + 1/2), at Y0 k + 1/2
      gap = n + (theta_c - theta_y) mod 1; rows by beta, theta_y, theta_c
      A': y universal, c's moments hold y's factor after y's correction; for beta < 0 a node of y's
      stencil on c gives way to the next node out; at gap 0 A' is the merged rule
      merged: one local problem with S+ around y (spec 9.1); sep: both universal, the other factor in u
                      k rule       0     1     2     4     8    16    32    64    sup order      at Y0: order
      b  0.5 0.0 0.0  2 A'     9e-62 8e-08 1e-07 2e-07 3e-07 5e-07 7e-07 6e-07  8e-07  2.50 ok    2.50 ok (7e-10)
      b  0.5 0.0 0.0  2 merged 9e-62 6e-08 6e-07 2e-06 9e-06 3e-05 9e-05 2e-04  2e-04  1.49 LOW   1.50 LOW (2e-06)
      b  0.5 0.0 0.0  2 sep    undef 8e-05 2e-05 6e-06 2e-06 6e-07 6e-07 5e-07  8e-05  0.98 LOW   2.50 ok (6e-10)
      b  0.5 0.0 0.0  6 A'     9e-62 2e-15 3e-15 2e-15 3e-15 2e-14 5e-14 2e-14  5e-14  6.50 ok    6.50 ok (7e-22)
      b  0.5 0.0 0.0  6 merged 9e-62 2e-15 2e-15 2e-13 5e-11 1e-08 1e-06 1e-05  1e-05  1.49 LOW   1.49 LOW (2e-08)
      b  0.5 0.0 0.0  6 sep    undef undef undef 5e-08 6e-10 9e-12 2e-13 1e-14  3e-07  0.98 LOW   6.51 ok (2e-21)
      b  0.5 0.0 0.0 10 A'     9e-62 4e-21 6e-21 8e-21 6e-21 2e-21 2e-20 2e-21  2e-20 10.50 ok   10.50 ok (5e-33)
      b  0.5 0.0 0.0 10 merged 9e-62 5e-21 5e-21 2e-20 4e-16 9e-13 3e-09 5e-07  5e-07  1.35 LOW   1.48 LOW (5e-11)
      b  0.5 0.0 0.0 10 sep    undef undef undef undef 2e-11 1e-14 1e-17 9e-21  6e-09  0.97 LOW  10.53 ok (2e-30)
      b  0.5 0.0 0.5  2 A'     3e-08 8e-08 1e-07 2e-07 3e-07 5e-07 7e-07 6e-07  7e-07  2.50 ok    2.50 ok (7e-10)
      b  0.5 0.0 0.5  2 merged 1e-07 2e-08 2e-07 7e-07 2e-06 8e-06 3e-05 7e-05  7e-05  1.50 LOW   1.50 LOW (4e-07)
      b  0.5 0.0 0.5  2 sep    2e-04 5e-05 2e-05 7e-06 2e-06 7e-07 6e-07 5e-07  2e-04  0.98 LOW   2.50 ok (6e-10)
      b  0.5 0.0 0.5  6 A'     2e-15 8e-16 1e-15 7e-16 4e-15 2e-14 5e-14 2e-14  5e-14  6.50 ok    6.50 ok (7e-22)
      b  0.5 0.0 0.5  6 merged 7e-15 8e-16 6e-15 1e-13 2e-11 4e-09 3e-07 4e-06  4e-06  1.53 LOW   1.50 LOW (5e-09)
      b  0.5 0.0 0.5  6 sep    undef undef 2e-06 4e-08 1e-09 2e-11 3e-13 2e-14  2e-06  0.98 LOW   6.61 ok (2e-21)
      b  0.5 0.0 0.5 10 A'     5e-21 2e-21 4e-21 5e-21 5e-21 3e-21 2e-20 3e-21  2e-20 10.51 ok   10.50 ok (5e-33)
      b  0.5 0.0 0.5 10 merged 1e-20 2e-21 1e-20 5e-20 2e-16 4e-13 9e-10 2e-07  2e-07  1.39 LOW   1.50 LOW (2e-11)
      b  0.5 0.0 0.5 10 sep    undef undef undef 4e-08 3e-11 3e-14 3e-17 2e-20  4e-08  0.98 LOW  10.77 ok (2e-30)
      b  0.5 0.5 0.0  2 A'     4e-07 2e-06 2e-06 3e-06 5e-06 8e-06 1e-05 1e-05  1e-05  2.50 ok    2.50 ok (1e-08)
      b  0.5 0.5 0.0  2 merged 4e-07 9e-07 2e-06 4e-06 1e-05 3e-05 1e-04 2e-04  2e-04  1.50 LOW   1.50 LOW (2e-06)
      b  0.5 0.5 0.0  2 sep    1e-02 2e-03 3e-04 8e-05 2e-05 1e-05 1e-05 9e-06  1e-02  0.99 LOW   2.50 ok (1e-08)
      b  0.5 0.5 0.0  6 A'     2e-14 9e-14 9e-14 7e-14 7e-14 5e-13 1e-12 6e-13  1e-12  6.50 ok    6.50 ok (2e-20)
      b  0.5 0.5 0.0  6 merged 2e-14 3e-14 3e-14 1e-13 5e-11 1e-08 9e-07 1e-05  1e-05  1.49 LOW   1.49 LOW (2e-08)
      b  0.5 0.5 0.0  6 sep    4e-03 2e-03 5e-04 1e-06 1e-08 2e-10 4e-12 4e-13  4e-03  0.99 LOW   6.50 ok (5e-20)
      b  0.5 0.5 0.0 10 A'     4e-20 2e-19 3e-19 3e-19 3e-19 6e-20 8e-19 1e-19  9e-19 10.49 ok   10.50 ok (2e-31)
      b  0.5 0.5 0.0 10 merged 4e-20 6e-20 7e-20 9e-20 4e-16 9e-13 3e-09 5e-07  5e-07  1.35 LOW   1.48 LOW (5e-11)
      b  0.5 0.5 0.0 10 sep    4e-03 2e-03 6e-04 3e-05 7e-10 4e-13 3e-16 3e-19  4e-03  0.99 LOW  10.51 ok (7e-29)
      b  0.5 0.5 0.5  2 A'     0e+00 1e-06 2e-06 3e-06 5e-06 8e-06 1e-05 1e-05  1e-05  2.50 ok    2.50 ok (1e-08)
      b  0.5 0.5 0.5  2 merged 0e+00 7e-07 1e-06 1e-06 7e-07 3e-06 2e-05 6e-05  6e-05  1.44 LOW   1.47 LOW (4e-07)
      b  0.5 0.5 0.5  2 sep    undef 2e-03 5e-04 1e-04 3e-05 1e-05 1e-05 9e-06  2e-03  0.99 LOW   2.50 ok (1e-08)
      b  0.5 0.5 0.5  6 A'     0e+00 1e-13 1e-13 1e-13 1e-14 4e-13 1e-12 6e-13  1e-12  6.49 ok    6.50 ok (2e-20)
      b  0.5 0.5 0.5  6 merged 0e+00 3e-14 3e-14 9e-15 6e-12 2e-09 2e-07 4e-06  4e-06  1.53 LOW   1.48 LOW (5e-09)
      b  0.5 0.5 0.5  6 sep    undef 7e-04 4e-04 4e-06 2e-08 2e-10 4e-12 4e-13  7e-04  0.99 LOW   6.51 ok (5e-20)
      b  0.5 0.5 0.5 10 A'     0e+00 2e-19 3e-19 3e-19 3e-19 9e-21 7e-19 1e-19  9e-19 10.48 ok   10.49 ok (2e-31)
      b  0.5 0.5 0.5 10 merged 0e+00 6e-20 7e-20 7e-20 6e-17 1e-13 7e-10 1e-07  1e-07  1.06 LOW   1.47 LOW (2e-11)
      b  0.5 0.5 0.5 10 sep    undef 6e-04 3e-04 3e-05 1e-09 6e-13 4e-16 4e-19  6e-04  0.99 LOW  10.53 ok (7e-29)
      b -0.5 0.0 0.0  2 A'         - 7e-07 6e-07 4e-07 4e-07 3e-07 3e-07 1e-07  7e-07  2.15 ok    2.50 ok (3e-10)
      b -0.5 0.0 0.0  2 merged     - 4e-07 4e-05 2e-04 9e-04 4e-03 2e-02 6e-02  6e-02  0.49 LOW   0.50 LOW (5e-03)
      b -0.5 0.0 0.0  2 sep        - undef 5e-04 1e-04 2e-05 4e-06 7e-07 2e-07  5e-04  0.15 LOW   2.50 ok (7e-10)
      b -0.5 0.0 0.0  6 A'         - 3e-14 2e-14 8e-15 3e-15 1e-15 3e-15 1e-14  3e-14  5.94 ok    6.49 ok (4e-23)
      b -0.5 0.0 0.0  6 merged     - 8e-15 3e-14 2e-11 6e-09 2e-06 2e-04 3e-03  3e-03  0.50 LOW   0.49 LOW (5e-05)
      b -0.5 0.0 0.0  6 sep        - undef undef 2e-06 2e-08 2e-10 3e-12 5e-14  2e-06  0.17 LOW   6.50 ok (4e-20)
      b -0.5 0.0 0.0 10 A'         - 6e-20 3e-20 2e-20 8e-21 4e-21 2e-21 9e-21  6e-20 10.04 ok   10.52 ok (5e-34)
      b -0.5 0.0 0.0 10 merged     - 4e-20 3e-20 6e-19 5e-14 1e-10 5e-07 1e-04  1e-04  0.35 LOW   0.48 LOW (2e-07)
      b -0.5 0.0 0.0 10 sep        - undef undef undef 7e-10 4e-13 3e-16 2e-19  2e-08  0.18 LOW  10.50 ok (7e-29)
      b -0.5 0.0 0.5  2 A'     9e-06 6e-06 5e-06 4e-06 3e-06 3e-06 2e-06 2e-06  9e-06  2.05 ok    2.49 ok (2e-09)
      b -0.5 0.0 0.5  2 merged 3e-06 7e-06 3e-05 1e-04 4e-04 2e-03 7e-03 3e-02  3e-02  0.51 LOW   0.50 LOW (2e-03)
      b -0.5 0.0 0.5  2 sep    2e-02 4e-03 2e-03 6e-04 2e-04 4e-05 9e-06 2e-06  2e-02  0.13 LOW   2.49 ok (9e-09)
      b -0.5 0.0 0.5  6 A'     5e-13 3e-13 3e-13 2e-13 2e-13 1e-13 1e-13 1e-13  5e-13  6.30 ok    6.53 ok (1e-21)
      b -0.5 0.0 0.5  6 merged 3e-13 2e-13 4e-13 2e-11 3e-09 8e-07 8e-05 1e-03  2e-03  0.54 LOW   0.50 LOW (2e-05)
      b -0.5 0.0 0.5  6 sep    undef undef 1e-04 4e-06 9e-08 2e-09 3e-11 6e-13  1e-04  0.16 LOW   6.48 ok (6e-19)
      b -0.5 0.0 0.5 10 A'     8e-19 5e-19 4e-19 4e-19 3e-19 2e-19 2e-19 2e-19  8e-19 10.19 ok   10.51 ok (4e-32)
      b -0.5 0.0 0.5 10 merged 6e-19 5e-19 7e-19 7e-18 4e-14 7e-11 3e-07 6e-05  6e-05  0.40 LOW   0.50 LOW (7e-08)
      b -0.5 0.0 0.5 10 sep    undef undef undef 3e-06 3e-09 4e-12 4e-15 4e-18  3e-06  0.19 LOW  10.46 ok (1e-27)
      b -0.5 0.5 0.0  2 A'     3e-06 4e-07 3e-06 3e-06 3e-06 3e-06 3e-06 4e-07  3e-06  2.15 ok    2.50 ok (3e-09)
      b -0.5 0.5 0.0  2 merged 1e-05 7e-06 5e-05 2e-04 9e-04 4e-03 2e-02 6e-02  6e-02  0.49 LOW   0.50 LOW (5e-03)
      b -0.5 0.5 0.0  2 sep    undef undef 7e-03 1e-03 2e-04 3e-05 4e-06 2e-06  7e-03  0.14 LOW   2.50 ok (3e-09)
      b -0.5 0.5 0.0  6 A'     4e-13 5e-15 2e-14 2e-14 8e-14 2e-13 2e-13 2e-13  4e-13  6.06 ok    6.50 ok (2e-21)
      b -0.5 0.5 0.0  6 merged 4e-13 2e-13 1e-13 2e-11 6e-09 2e-06 2e-04 3e-03  3e-03  0.50 LOW   0.49 LOW (5e-05)
      b -0.5 0.5 0.0  6 sep    undef undef undef 7e-05 3e-07 3e-09 3e-11 6e-13  7e-05  0.15 LOW   6.51 ok (5e-19)
      b -0.5 0.5 0.0 10 A'     1e-18 1e-19 6e-20 3e-21 1e-20 8e-20 1e-19 2e-19  1e-18 10.10 ok   10.50 ok (2e-32)
      b -0.5 0.5 0.0 10 merged 8e-19 5e-19 3e-19 4e-19 5e-14 1e-10 5e-07 1e-04  1e-04  0.35 LOW   0.48 LOW (2e-07)
      b -0.5 0.5 0.0 10 sep    undef undef undef undef 3e-08 1e-11 6e-15 5e-18  2e-06  0.15 LOW  10.51 ok (1e-27)
      b -0.5 0.5 0.5  2 A'         - 2e-06 8e-06 7e-06 6e-06 6e-06 5e-06 2e-06  8e-06  2.13 ok    2.50 ok (5e-09)
      b -0.5 0.5 0.5  2 merged     - 5e-06 1e-05 7e-05 3e-04 2e-03 7e-03 2e-02  2e-02  0.49 LOW   0.49 LOW (2e-03)
      b -0.5 0.5 0.5  2 sep        - 3e-02 2e-02 2e-03 4e-04 7e-05 1e-05 3e-06  3e-02  0.14 LOW   2.50 ok (1e-08)
      b -0.5 0.5 0.5  6 A'         - 2e-13 4e-13 2e-13 1e-13 8e-15 5e-14 3e-13  4e-13  6.25 ok    6.48 ok (1e-21)
      b -0.5 0.5 0.5  6 merged     - 8e-14 4e-13 2e-12 9e-10 5e-07 7e-05 1e-03  2e-03  0.54 LOW   0.48 LOW (2e-05)
      b -0.5 0.5 0.5  6 sep        - 2e-02 8e-03 3e-04 6e-07 6e-09 7e-11 1e-12  2e-02  0.14 LOW   6.50 ok (1e-18)
      b -0.5 0.5 0.5 10 A'         - 3e-19 7e-19 4e-19 3e-19 2e-19 9e-20 3e-19  7e-19 10.18 ok   10.51 ok (2e-32)
      b -0.5 0.5 0.5 10 merged     - 1e-19 8e-19 2e-18 1e-14 3e-11 2e-07 4e-05  4e-05  0.07 LOW   0.47 LOW (7e-08)
      b -0.5 0.5 0.5 10 sep        - 2e-02 8e-03 1e-03 8e-08 2e-11 1e-14 9e-18  2e-02  0.14 LOW  10.50 ok (3e-27)
      within 10 times A' at h = 1/64: merged up to n, sep from n
      b  0.5 0.0 0.0 k = 2: merged 3, sep 7   k = 6: merged 3, sep 27   k = 10: merged 4, sep 48
      b  0.5 0.0 0.5 k = 2: merged 9, sep 7   k = 6: merged 3, sep 30   k = 10: merged 4, sep 54
      b  0.5 0.5 0.0 k = 2: merged 38, sep 6   k = 6: merged 5, sep 27   k = 10: merged 5, sep 47
      b  0.5 0.5 0.5 k = 2: merged 64, sep 7   k = 6: merged 6, sep 28   k = 10: merged 6, sep 48
      b -0.5 0.0 0.0 k = 2: merged 1, sep 18   k = 6: merged 2, sep 57   k = 10: merged 3, sep -
      b -0.5 0.0 0.5 k = 2: merged 2, sep 20   k = 6: merged 2, sep 56   k = 10: merged 3, sep -
      b -0.5 0.5 0.0 k = 2: merged 0, sep 63   k = 6: merged 0, sep 56   k = 10: merged 2, sep -
      b -0.5 0.5 0.5 k = 2: merged 3, sep 18   k = 6: merged 3, sep 57   k = 10: merged 4, sep -
   time of the moments m < 20 at 40 digits on one core, n = 1, 16, 64, 128: a data point 6 to 12 s per gap, a grid end 0.1 to 0.3 s per n
```

Every row of `A`, `A'` and `end` ends in `ok` in both order columns. `B` and `merged` read `LOW` in both, and `sep` reads `LOW` in the sup column and `ok` at the fixed distance. In the error columns, `-` marks an output that does not exist (the point on the grid end, or a data point on the kernel point where the exponents add up to $-1$), and `undef` marks a `sep` rule that would need $u$ at a node where it is infinite. In the last lines of each case, `-` means never. The times in the last line vary from run to run; every other line must match.

- [ ] **Step 4: Record the numbers in the notes**

In `notes/end-corrections.md`, Section 8, replace the bullet that starts with `- Input: a local problem in grid units` with:

```markdown
- Input: a local problem in grid units, that is $W$ (the site's own factor, and those of earlier sites and of points outside the summed range near it), the earlier sites' offsets and stencils, the sides (each absent or unbounded), $\theta$, the stencil and $k$. Output: $d_j$, and $e_j$ for logs. Sites near each other are corrected in order, each with its own stencil: kernel points, then data points, then grid ends, and a later site's moments hold the earlier sites' factors after their corrections (check M, Section 12.4). Points and ends beyond reach get their own corrections; the reach comes from an error estimate still to check (openAbel stops at $n = 128$).
```

In the next bullet, `- Routes for $Z_m$`, replace `direct finite sums and integrals when a grid end is within reach` with `finite sums and integrals between a later site and the earlier ones`, and replace `mpmath at 40 digits, weights rounded to double.` with `mpmath at 40 digits, and more for moments that hold a factor $n$ steps away (Section 12.4); weights rounded to double.`

In Section 10, after the sentence "It needs no new weights, only new sites where its point meets kernel points and grid ends (math item 3).", add the sentence:

```markdown
The data point is a later site than the kernel points, so its moments hold their factors after their corrections, and where it coincides with one of them the two are one site (Section 12.4).
```

Append to notes Section 12, after Section 12.3:

```markdown
### 12.4 Points that meet a fixed end (check M, math item 3)

**Question.** Is the accuracy uniform in $n$ when a kernel point comes within $n$ steps of a grid end, or a data point within $n$ steps of a kernel point? And is the spec's rule the right one: Section 9.1 merges sites within reach into one local problem with one stencil?

**Setup.** Four cases, each at $k = 2, 6, 10$ and $\theta = 0, \tfrac12$:

- 3a, kernel 8: $(y - r)^{\nu - 1} / \Gamma(\nu)$ on $[0, y]$ with $f = e^r$ and $\nu = \tfrac12, 0.3, \tfrac32$. The point $y = (n + \theta) h$ meets the grid start.
- 3b, kernel 11: $1 / (\pi (y - r))$ on $[-1, 1]$ with $f = e^r$, at $y = -1 + (n + \theta) h$. The far end gets its own correction.
- 3c, kernel 16: $1/(y + r)$ on $[0, \infty)$ with $f = e^{-r}$, at $y = (n + \theta) h$. The pole at $-y$ lies outside the range, $n + \theta$ steps from the end.
- 3d, a data point: the factor $\lvert r - c \rvert^{\beta}$, $\beta = \pm\tfrac12$, at $c = \tfrac12 + \theta_c h$, with the Riesz kernel $\lvert y - r \rvert^{-1/2}$ and $f = e^{-r^2}$, at $y = c - gh$ with the gap $g = n + (\theta_c - \theta_y) \bmod 1$. All four pairs $(\theta_y, \theta_c)$.

Three rules:

- **A**, ordered sites: the kernel point gets universal weights on its own stencil $S_+$, shifted to stay inside the grid. The later site, the grid end or the data point, gets its own stencil, and its moments hold the earlier site's factor after the earlier site's correction. In 3c, where the pole needs no stencil, the end's moments hold $1/(x + n + \theta)$. At $g = 0$ the two points of 3d are one site with the exponent $\beta - \tfrac12$.
- **B**, the spec as written: one local problem with $S_+$ around the point, whose side ends at the grid end, or which holds both factors in 3d.
- **sep**: each site universal, with the other factor in $u$.

The largest error over $nh \le 1$ at $h = 1/64$ and $1/128$ gives the sup and its order. The error at the fixed distance $\tfrac12$ from the end, or from $c$, gives the order there, from $h = 1/512$ to $1/1024$. The jobs run at 60 digits. Moments that hold a factor $n$ steps away get $k \log_{10}(n + 1) + 20$ more, because their finite sums and shifts cancel about $k \log_{10} n$ digits. The references agree with quadrature to $10^{-61}$. Every set of moments agrees with a second route to $4 \times 10^{-57}$: Abel-Plana beyond the end, Abel-Plana on the side of 3c, and for 3d the single site at $g = 0$, the universal moments less the node on $c$ at $\beta = 0$, and the mirror image at $\beta = -\tfrac12$.

Orders of rule A, as the smallest and largest value over $\nu$, $\theta$ and the pairs:

| case | expected: sup; at $\tfrac12$ | sup, $k = 2$ | $k = 6$ | $k = 10$ | at $\tfrac12$, $k = 2$ | $k = 6$ | $k = 10$ |
|---|---|---|---|---|---|---|---|
| 3a, kernel 8 | $k$; $k + \min(\nu, 1)$ | $2.00$ to $2.02$ | $6.02$ | $10.04$ | $2.30$ to $3.03$ | $6.29$ to $7.00$ | $10.08$ to $11.55$ |
| 3b, kernel 11 | $k$; $k$, and $k + 1$ at $\theta = \tfrac12$ | $2.07$ to $2.12$ | $6.10$ to $6.12$ | $10.12$ to $10.14$ | $2.13$, $3.11$ | $6.13$, $7.10$ | $10.14$, $11.09$ |
| 3c, kernel 16 | $k$; $k + 1$ | $2.21$ to $2.24$ | $6.19$ to $6.22$ | $10.16$ to $10.19$ | $3.00$ | $7.00$ | $10.99$ |
| 3d, $\beta = \tfrac12$ | $k + \tfrac12$; $k + \tfrac12$ | $2.50$ | $6.49$ to $6.50$ | $10.48$ to $10.51$ | $2.50$ | $6.50$ | $10.49$ to $10.50$ |
| 3d, $\beta = -\tfrac12$ | $k$; $k + \tfrac12$ | $2.05$ to $2.15$ | $5.94$ to $6.30$ | $10.04$ to $10.19$ | $2.49$ to $2.50$ | $6.48$ to $6.53$ | $10.50$ to $10.52$ |

- **B fails.** Its sup order is $1.01$ to $1.14$ in 3a and $1.18$ to $1.30$ in 3b, and its order at the distance $\tfrac12$ is $1.00$ to $1.14$. In 3d the merged rule reaches $1.06$ to $1.53$ for $\beta = \tfrac12$ and $0.07$ to $0.54$ for $\beta = -\tfrac12$. One stencil is exact only while the sites fit in it, so B equals A for the first few $n$ and then its error grows like $(nh)^k$: in 3a with $\nu = \tfrac12$, $\theta = 0$ and $k = 10$ it is $6 \times 10^{-18}$, $5 \times 10^{-15}$, $3 \times 10^{-12}$ and $1 \times 10^{-9}$ at $n = 8, 16, 32, 64$.
- **sep fails near the end.** In 3a to 3c its error depends almost only on $n$, so its sup order is $-0.00$ to $0.25$; in 3d it is $0.13$ to $0.99$. At the distance $\tfrac12$ it is fine.
- **Switching from B to sep does not help.** At $h = 1/64$ B stays within 10 times of A at most up to $n = 18$ at $k = 2$, $n = 3$ at $k = 6$ and $n = 4$ at $k = 10$. sep gets there from $n = 4$ to $38$ at $k = 2$, and at $k = 6$ and $10$ only once, from $n = 63$ (3b, $k = 6$). For data points, sep is within 10 times of A′ from $n = 27$ to $30$ at $k = 6$ and $47$ to $54$ at $k = 10$ for $\beta = \tfrac12$, from $n = 56$ to $57$ at $k = 6$ for $\beta = -\tfrac12$, and not up to $64$ at $k = 10$. So a later site's moments hold the earlier factor out to the reach (Section 12.6).
- **The sup order is $k$**, not the order at a fixed distance. Near the end the output is as small as the local integral, so the error relative to it is $O(h^k)$. The ratio to the error far away grows as $h \to 0$: in 3a with $\nu = \tfrac12$, $\theta = 0$ and $k = 10$ at $h = 1/64$, A has $4 \times 10^{-21}$ at $n = 1$ and $8 \times 10^{-24}$ at $n = 64$. So spec criterion 3, "at most 10 times the error at outputs far from them", cannot hold near a grid end in this measure.
- **3b at $\theta = \tfrac12$** needs no point correction: the universal moments of the odd $1/x$ vanish at half-integer offsets, so the order at the distance $\tfrac12$ is $k + 1$.
- **openAbel's `coeffs_inv_sqrt_nonsing` tables are rule A** for the point of $x^{-1/2}$ and a grid end $N$ steps away (Section 12.1). Points outside the summed range, such as the pole of 3c and Abel's $-y$, need no stencil, so their factors can join $w$ at any site within reach, as in check E.
- **Ordered moments depend on the earlier stencils.** For a data point, the earlier correction acts on the later factor in $u$, so the later moments include the earlier weights applied to $\lvert \xi - g \rvert^{\beta} (\xi - g)^m$, and the cache key includes the earlier stencils. For $\beta < 0$, a node of the earlier stencil that lies on $c$, where $u$ is infinite, gives way to the next node on the far side.
- **Cost.** At the engine's 40 digits, for $m < 20$ on one core, the moments of a grid end near a point take 0.1 to 0.3 s per $n$, and those of a data point near a kernel point 6 to 12 s per gap (the last line of the output). A table for $n \le 128$ then takes about 20 min per pair of $\theta$ for a data point, more than the few minutes of spec Section 9.3, unless its gaps run in parallel.

**Verdict.** Math item 3 passes with ordered sites (rule A) for kernels 8, 11 and 16 and for data points: the first site gets universal weights, and each later site gets its own stencil, with moments that hold the earlier sites' factors after their corrections. Points that coincide are one site. No case leaves v1. The merged local problem of spec Section 9.1 fails at every $k$, so Sections 9.1, 9.2 and 10 change, and criterion 3 is restated as the order of the largest error near a meeting.
```

- [ ] **Step 5: Check the quoted numbers against the output**

Run: `python3 numbers_in_outputs.py`
Expected: `230 numbers in Section 12; not in any output: none`.

- [ ] **Step 6: Update the spec**

In Section 3, replace:

```markdown
3. **Uniform accuracy.** Near merging points, grid ends and declared points the error is at most 10 times the error at outputs far from them. Check F has $10^{-13}$ at every $n$ for the Abel kernel with $k = 6$ and $h = 1/64$.
```

with:

```markdown
3. **Uniform accuracy.** Near merging points, grid ends and declared points the accuracy is uniform in the number of steps $n$ to the meeting: the largest error over the outputs within a fixed distance of it has an observed order of at least $k - 0.3$ between $h$ and $h/2$ (check M). It can exceed the error far away, where the order is higher, by a factor that grows as $h \to 0$: for kernel 8 with $\nu = \tfrac12$, $\theta = 0$, $k = 10$ and $h = 1/64$ it is $4 \times 10^{-21}$ at $n = 1$ and $8 \times 10^{-24}$ at $n = 64$. For the Abel kernel with $k = 6$ and $h = 1/64$ it is $10^{-13}$ at every $n$ (check F).
```

In Section 4.1, replace:

```markdown
- $W$, the product of the declared factors within reach of the site;
```

with:

```markdown
- $W$, the product of the declared factors that the site's local problem holds (Section 9.1): its own, and those of earlier sites and of points outside the summed range within reach;
```

replace:

```markdown
The weights depend only on $w$, the sides, $\theta$, the stencil $S$ and $k$. They do not depend on $h$, the coefficient or the data.
```

with:

```markdown
The weights depend only on $w$, the sides, $\theta$, the stencil $S$ and $k$, and at a later site (Section 9.1) on the offsets and stencils of the earlier ones. They do not depend on $h$, the coefficient or the data.
```

and replace:

```markdown
- finite sums and integrals when a grid end is within reach;
```

with:

```markdown
- finite sums and integrals between a site and the earlier sites within reach (Section 9.1);
```

In Section 6.5, row 8, replace `one-sided power at $y$ |` with `one-sided power at $y$, meets the grid start |`.

In Section 7, after the sentence "Both ends of every grid get end corrections automatically.", add the sentence:

```markdown
An end within reach of a point is a later site, whose moments hold the point's factor after its correction (Section 9.1).
```

In Section 8, after the sentence "It needs no new kind of weight, only new sites where its point meets kernel points and grid ends (math item 3).", add the sentence:

```markdown
The data point is a later site than the kernel points (Section 9.1), and one site with a kernel point where they coincide (check M).
```

In Section 9.1, replace:

```markdown
The planner hands the engine a local problem in grid units. It never sees the data, the coefficients or $h$. The problem names its rule, in v1 always the corrected trapezoidal rule, and has four parts:

- **$w$:** the declared factors within reach of the site, with their types, exponents, log powers and positions. Positions can be real or complex.
- **Sides:** left and right. Each is absent, unbounded, or ends at a grid end $n$ steps away.
```

with:

```markdown
The planner hands the engine a local problem in grid units. It never sees the data, the coefficients or $h$. The problem names its rule, in v1 always the corrected trapezoidal rule, and has five parts:

- **$w$:** the site's own factor, the factors of the earlier sites within reach (see Ordered sites below) and the factors of points outside the summed range within reach, with their types, exponents, log powers and positions. Positions can be real or complex.
- **Earlier sites:** the offset $\theta$ and the stencil of each earlier site within reach, from which the engine recomputes its weights.
- **Sides:** left and right, each absent or unbounded. A grid end is a site of its own.
```

replace:

```markdown
**Stencils.** $S$ is $k$ consecutive nodes, $S_+ = \{-\lfloor (k - 1)/2 \rfloor, \dots, \lfloor k/2 \rfloor\}$ around the site. Where data does not exist on one side it is shifted to stay inside the grid, one-sided at a grid end. Mirrored nodes count as data when parity applies. The tests also use $S_-$, to reproduce openAbel's `coeffs_inv_sqrt_sing`. Extra families use wider stencils (Section 9.4).
```

with:

```markdown
**Stencils.** $S$ is $k$ consecutive nodes, $S_+ = \{-\lfloor (k - 1)/2 \rfloor, \dots, \lfloor k/2 \rfloor\}$ around the site. Where data does not exist on one side it is shifted to stay inside the grid, one-sided at a grid end. Mirrored nodes count as data when parity applies. The tests also use $S_-$, to reproduce openAbel's `coeffs_inv_sqrt_sing`. Extra families use wider stencils (Section 9.4). Each site has its own stencil, and the weights of all sites add. A node of an earlier site's stencil that lies on a later site where the later factor is infinite gives way to the next node past the other end of the stencil.

**Ordered sites.** Sites within reach of each other are corrected in order: kernel points first, then data points, then grid ends and support boundaries. Points that coincide are one site, with their exponents added.

- The first site gets the weights of its own factor, joined by the factors of the points outside the summed range within reach; with none of those, they are its universal weights.
- A later site's moments are those of the product of its own factor and the earlier sites' factors, plus the earlier sites' weights applied to its factor times $\xi^m$, with $\xi$ measured from the later site. At a grid end, whose factor is $1$, that second part is minus the earlier sites' moments, moved to the end. With the sign of Section 4.1, all corrections together are then exact for polynomial $u$ of degree below $k$.
- Points outside the summed range, such as Abel's $-y$ and the pole of kernel 16, need no stencil. Their factors join $w$ at every site within reach.

openAbel's `coeffs_inv_sqrt_nonsing` tables are ordered sites: the point of $x^{-1/2}$ first, the grid end $N$ steps away second (checks J and M). One stencil for several sites is exact only while all of them fit in it. Beyond that its error grows like $(nh)^k$, and its largest error near the meeting converges at order $1.53$ or less (check M).
```

and replace:

```markdown
**Reach.** Points and grid ends within reach $R$ of a site join its local problem. Beyond $R$, the site uses universal weights and the far points go into $u$. $R$ depends on $k$ and `eps` and comes from an error estimate (math item 5). openAbel's tables stop at $n = 128$ and interpolate in $1/n$ beyond.
```

with:

```markdown
**Reach.** A site's local problem holds the earlier sites and the outside points within reach $R$ of it. Beyond $R$, the site uses universal weights and the far points go into $u$. $R$ depends on $k$ and `eps` and comes from an error estimate (math item 5). openAbel's tables stop at $n = 128$ and interpolate in $1/n$ beyond.
```

In Section 9.2, replace:

```markdown
All routes run in mpmath at 40 digits, the precision at which the rule reproduced openAbel's tables bit for bit up to $k = 19$. The weights are rounded to double at the end.

- **Closed forms:** Hurwitz $\zeta$, $\zeta'$ and digamma (for principal values), for a single factor with unbounded sides. These give the universal weights.
- **Finite sums and integrals:** used directly when a grid end is within reach.
```

with:

```markdown
All routes run in mpmath at 40 digits, the precision at which the rule reproduced openAbel's tables bit for bit up to $k = 19$. Moments that hold a factor $n$ steps away are the exception: their finite sums and shifts cancel about $m \log_{10} n$ digits of $Z_m$, so they run at $20 \log_{10}(n + 1) + 20$ more digits, enough for every $m < 20$ (checks J and M). The weights are rounded to double at the end.

- **Closed forms:** Hurwitz $\zeta$, $\zeta'$ and digamma (for principal values), for a single factor with unbounded sides. These give the universal weights.
- **Finite sums and integrals:** for a later site, over the nodes between it and the earlier sites, less the (finite-part) Beta integrals; at a grid end, less the earlier sites' moments moved to it as well (Section 9.1).
```

and after the sentence "That holds when the other points lie outside the summed range, as they do for all 20 built-ins.", add the sentence:

```markdown
A point inside the range, such as a data point, is a site of its own: a later site's moments then take Abel-Plana beyond the outermost site on each side and finite sums between the sites (check M).
```

In Section 9.3, after the sentence "A first use of a few minutes is acceptable.", add the sentence:

```markdown
Tables in $n$ for ordered sites (Section 9.1) cost, for $m < 20$ at 40 digits on one core, 0.1 to 0.3 s per $n$ at a grid end and 6 to 12 s per gap at a data point. That is about 20 min for $n \le 128$ per pair of $\theta$ at a data point, so the engine computes those gaps in parallel (check M).
```

In Section 9.5, after the sentence "One set serves every $k \le 19$ and every stencil.", add the sentence:

```markdown
At a data point the set holds the earlier sites' weights, so their stencils are part of the local problem and of the key (Section 9.1).
```

In Section 9.6, replace `after the point's own universal correction,` with `after the point's own universal correction (ordered sites, Section 9.1),`.

In Section 10, step 5, replace:

```markdown
   Sites within reach of each other merge into one local problem.
```

with:

```markdown
   Sites within reach of each other are corrected in order, each with its own local problem and stencil (Section 9.1). Points that coincide are one site.
```

in step 6, replace:

```markdown
   - Split the factors into $W$ and $u$. The coefficient, the far factors, the distortion and $\varphi'$ go into $u$.
```

with:

```markdown
   - Split the factors into $W$ and $u$. $W$ holds the site's own factor, those of the earlier sites within reach and those of the outside points within reach. The later sites' factors, the coefficient, the far factors, the distortion and $\varphi'$ go into $u$.
```

and in the note on divergence, replace `when the merged exponents at an output node add up to` with `when the exponents of points that coincide at an output add up to`.

In Section 13, after the sentence "A wrong or missing declaration shows up as an order below the expected one.", add the sentence:

```markdown
Within a few coarse steps of a grid end or a meeting point the observed order can be as low as $k$ without a wrong declaration (criterion 3).
```

In Section 14, after the sentence "The full matrix is marked slow.", add the sentence:

```markdown
Uniform accuracy (criterion 3) is tested as the largest error over the outputs within a fixed distance of each meeting point, at two step sizes.
```

- [ ] **Step 7: Commit**

```bash
cd /home/ohaas/phd/openConv
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): ordered sites where points meet ends (check M)"
```

### Task 6: Non-integer gaps on Atomic grids (check N, math item 4)

**Files:**
- Create: `notes/check_n.py`, `notes/out_n.txt`
- Modify: `notes/end-corrections.md` (Section 7, the atomic row of the table on where $r = -y$ lies; new Section 12.5)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 4.2, the Atomic bullet; Section 6.5, row 14 and the notes on grids and declarations; Section 7, the Atomic row; Section 9.3, the per-site row and its cost)

**Interfaces:**
- Consumes: from `mlib`: `pmap`, `s_plus`, `first_node`, `point_moments`, `moments`, `weights`, `order`, `verdict`, `quad_power`.
- Produces: `check_n.run()`.

- [ ] **Step 1: Run the check before it exists**

Run: `python3 checks.py N`
Expected: `ModuleNotFoundError: No module named 'check_n'`.

- [ ] **Step 2: Write the check**

Math item 4 asks whether kernels with a point at $-y$ keep their order on Atomic grids, $r = r_0 (e^t - 1)$, and what per-site weights cost. With the output at $t = s$, that point lies at $t^* = \ln(2 - e^s)$: between nodes for $y < r_0$, at the gap $g = (s - t^*)/h$, which is not a whole number of steps, and at $\operatorname{Im} t = \pi$ for $y > r_0$. The check runs kernels 12 to 16 at $k = 2, 6, 10$, $\theta = 0, \tfrac12$, $r_0 = 1, 0.1$ and $h = 1/16, 1/32, 1/64$, with $f = e^{-r^2}$ ($e^{-r}$ for 16), against closed-form references that it first compares with quadrature:

- `abel_block` compares five weights for kernel 12, with $\nu = s/h$: per site at the actual gap, in the `lin` form $w = (\nu + \xi)\, (\xi (\xi + g))^{-1/2}$, which holds the zero of $2r$ at $r = 0$, and in the plain form $(\xi (\xi + g))^{-1/2}$; the same two at the Uniform gap $2\nu$ (`table`); and universal weights with the point $-y$ in $u$.
- `family_block` runs kernels 13 and 15 with per-site weights, and `fixed13` runs kernel 13 at the fixed output $s = \tfrac14$ down to $h = 1/256$.
- `cormack_block` runs kernel 14 with $n = 2$, with its pole at $r = 0$ left in $u$ (`as 12`) or declared in $w$ (`declared`).
- `stieltjes_block` runs kernel 16, whose grid start holds the pole $-t^*/h$ steps away; `stieltjes_moments` gives those end moments in closed form, at $19 \log_{10}(\mu + 1) + 10$ more digits for its recursion.
- `site_moments` computes the per-site moments by Abel-Plana and times them. `plain_series` is the series in $1/g$, and `row` and `rows_job` interpolate rows of the plain family in $x = 2/g$, which continue kernel 13's table in $n$ beyond $n = 128$.

Create `notes/check_n.py`:

```python
"""Check N (math item 4): non-integer gaps on Atomic grids r = r0 (e^t - 1), kernels 12 to 16."""
import time
import mpmath as mp
from mlib import pmap, s_plus, first_node, point_moments, moments, weights, order, verdict, quad_power

KS = (2, 6, 10)
THETAS = (mp.mpf(0), mp.mpf(1)/2)
HS = tuple(mp.mpf(1)/2**i for i in (4, 5, 6))   # 1/16, 1/32, 1/64
HF = tuple(mp.mpf(1)/2**i for i in range(4, 9))  # 1/16 to 1/256 for kernel 13 at fixed y, which changes sign at first
R0S = (mp.mpf(1), mp.mpf(1)/10)
YS = (mp.mpf(3)/10, mp.mpf(17)/10)
KM = 20                                          # plain moments m < 20 give the lin moments m < 19
FAR = (mp.mpf(3)/4, mp.mpf(1), mp.mpf(3)/2)      # sites beyond s = ln 2, where y > r0
CHOICES = ('site lin', 'site plain', 'table lin', 'table plain', 'universal')
SHOW = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 44)   # outputs n with y < r0 shown at h = 1/64
S14 = mp.mpf(1)/4                                # kernel 14 at the outputs s <= 1/4, r0 = 1, theta = 0
NU15 = mp.mpf(1)/3                               # kernel 15 at nu = 1/3: the power nu - 1 = -2/3 at y and -y
STEP = 1024                                      # rows of the plain family at x = 2/g = i/STEP, as in check O
GROW = 64                                        # sites with g >= GROW take their moments from the rows


def sites(h, theta):
    """Outputs s = (n - theta) h of one grid: those with y < r0 (s < ln 2) and a few beyond."""
    window = [n for n in range(1, int(mp.log(2)/h) + 2) if (n - theta)*h < mp.log(2)]
    return window, [int(s/h) + 1 for s in FAR]


def t_minus_y(s):
    """t* with r(t*) = -r(s): ln(2 - e^s), independent of r0; complex (imaginary part pi) for s > ln 2."""
    return mp.log(2 - mp.exp(s))


def grid(r0, h, rmax, f):
    """Nodes t_j = j h up to r = rmax: t, r, r' f, and E = expm1(t)/t, so that 2r = 2 r0 t E(t)."""
    t = [j*h for j in range(int(mp.log(1 + rmax/r0)/h) + 2)]
    r = [r0*mp.expm1(x) for x in t]
    return t, r, [r0*mp.exp(x)*f(v) for x, v in zip(t, r)], [mp.expm1(x)/x if x else mp.mpf(1) for x in t]


def D1(r0, s, t):
    """(r - y)/(t - s), smooth."""
    return r0*mp.exp(s)*(mp.expm1(t - s)/(t - s) if t != s else 1)


def w_site(g, nu):
    """(xi (xi + g))^(-1/2), times 1/(xi + nu) (the pole of kernel 14 at r = 0) if nu is given."""
    if nu is None:
        return lambda x: 1/mp.sqrt(x*(x + g))
    return lambda x: 1/((x + nu)*mp.sqrt(x*(x + g)))


_ZS = {}


def plain_series(g, theta):
    """Moments m < 20 of (xi (xi + g))^(-1/2) from the large-g series sum_p binom(-1/2, p) g^(-1/2 - p)
    zeta(1/2 - m - p, a), cut at the smallest term or at full precision."""
    a = first_node(theta, 1)
    Z = []
    for m in range(KM):
        total, best = mp.mpf(0), None
        for p in range(400):
            if (m + p, a) not in _ZS:
                _ZS[(m + p, a)] = mp.zeta(mp.mpf(1)/2 - m - p, a)
            t = mp.binomial(-mp.mpf(1)/2, p)*g**(-mp.mpf(1)/2 - p)*_ZS[(m + p, a)]
            if best is not None and p > m + 2 and (abs(t) > best or abs(t) < mp.eps*abs(total)):
                break
            best = abs(t) if best is None else min(best, abs(t))
            total += t
        Z.append(total)
    return Z


def site_moments(args):
    """Moments m < 20 of w_site by Abel-Plana, the seconds they took, and for the plain family at g >= 8 the
    largest rel diff of the series in 1/g and its seconds."""
    g, nu, theta = args
    t = time.time()
    Z = moments(w_site(g, nu), theta, KM, sides=(1,), sing=(0, -g) if nu is None else (0, -nu, -g), alpha=-0.5)
    dt = time.time() - t
    if nu is not None or g < 8:
        return Z, dt, None, None
    t = time.time()
    S = plain_series(g, theta)
    return Z, dt, max(abs(a - b)/abs(b) for a, b in zip(S, Z)), time.time() - t


def row(args):
    """Scaled moments sqrt(g) Z_m of (xi (xi + g))^(-1/2) at x = 2/g = i/STEP; those of xi^(-1/2) at x = 0."""
    i, theta = args
    if i == 0:
        return point_moments(-0.5, theta, KM, sides=(1,))
    g = mp.mpf(2*STEP)/i
    return [z*mp.sqrt(g) for z in plain_series(g, theta)]


def rows_job(args):
    """At one site with g >= GROW: max rel diff over m < 20 of the moments from the rows (degree 5 in x) against the
    series, and of the weights of their lin moments, k = 1..19, relative to the largest weight."""
    rows, g, nu, theta = args
    Z, x = plain_series(g, theta), 2*STEP/g
    nodes = range(max(int(x) - 2, 0), max(int(x) - 2, 0) + 6)     # centered where the row x = 0 allows
    L = [mp.fprod((x - b)/(a - b) for b in nodes if b != a) for a in nodes]
    Zi = [mp.fsum(l*rows[a][m] for l, a in zip(L, nodes))/mp.sqrt(g) for m in range(KM)]
    dd = 0
    for k in range(1, KM):
        de = weights(lin(Z, nu), s_plus(k), theta)
        di = weights(lin(Zi, nu), s_plus(k), theta)
        dd = max(dd, max(abs(a - b) for a, b in zip(di, de))/max(abs(b) for b in de))
    return max(abs(a - b)/abs(b) for a, b in zip(Zi, Z)), dd


def ek_moments(args):
    """Moments m < 20 of (xi (xi + g))^(nu - 1), the factor of kernel 15 at y and -y, by Abel-Plana."""
    g, theta = args
    return moments(lambda x: (x*(x + g))**(NU15 - 1), theta, KM, sides=(1,), sing=(0, -g), alpha=NU15 - 1)


def lin(Z, nu):
    """Moments of (xi + nu) w from those of w: Z_m(lin) = nu Z_m + Z_(m+1)."""
    return [nu*Z[m] + Z[m + 1] for m in range(KM - 1)]


def correction(Z, st, theta, u):
    return mp.fsum(d*x for d, x in zip(weights(Z, st, theta), u))


def abel_block(args):
    """{n: (y, {choice: {k: err}})} of kernel 12 on r = r0 (e^t - 1), f = e^(-r^2), at the outputs of one
    (r0, h, theta). Zd maps ('site', n) and ('table', n) to the moments of (xi (xi + g))^(-1/2) at the actual
    g = (s - t*)/h and at the Uniform g = 2 nu, nu = s/h."""
    r0, h, theta, Zd = args
    t, r, rf, E = grid(r0, h, 10, lambda v: mp.exp(-v**2))
    ZU = point_moments(-0.5, theta, KM - 1, sides=(1,))
    window, far = sites(h, theta)
    out = {}
    for n in window + far:
        s = (n - theta)*h
        y, nu = r0*mp.expm1(s), n - theta
        KF = [2*r[j]*rf[j]/mp.sqrt(r0*mp.exp(s)*mp.expm1(t[j] - s)*(r[j] + y)) for j in range(n, len(t)) if t[j] > s]
        T, scale, ref = h*mp.fsum(KF), h*mp.fsum(abs(v) for v in KF), mp.sqrt(mp.pi)*mp.exp(-y**2)
        errs = {c: {} for c in CHOICES}
        for k in KS:
            j0 = max(-((k - 1)//2), -n)       # S+ shifted to stay inside the grid
            st = list(range(j0, j0 + k))
            nodes = [n + j for j in st]
            uU = [2*r[i]*rf[i]/mp.sqrt(D1(r0, s, t[i])*(r[i] + y)) for i in nodes]
            Q = {'universal': T + mp.sqrt(h)*correction(ZU, st, theta, uU)}
            if n in window:
                ts = t_minus_y(s)
                # r + y = (t - t*) D2, smooth; the table takes t* = -s as on a Uniform grid
                for name, Zp, D2 in (('site', Zd[('site', n)], lambda i: (r[i] + y)/(t[i] - ts)),
                                     ('table', Zd[('table', n)], lambda i: (r[i] + y)/(t[i] + s))):
                    root = [mp.sqrt(D1(r0, s, t[i])*D2(i)) for i in nodes]
                    Q[name + ' plain'] = T + correction(Zp, st, theta, [2*r[i]*rf[i]/root[c]
                                                                          for c, i in enumerate(nodes)])
                    Q[name + ' lin'] = T + h*correction(lin(Zp, nu), st, theta, [2*r0*E[i]*rf[i]/root[c]
                                                                                   for c, i in enumerate(nodes)])
            for c in Q:
                errs[c][k] = abs(Q[c] - ref)/max(abs(ref), scale)
        out[n] = (y, errs)
    return out


def cormack_block(args):
    """{n: {variant: {k: err}}} of kernel 14 with n = 2, (4y^2/r - 2r)/sqrt(r^2 - y^2), f = e^(-r^2), r0 = 1,
    theta = 0. 'as 12' keeps T_2(y/r) in u with the weights of 12, on a stencil that avoids r = 0 where u is
    infinite; 'declared' puts the pole of 4y^2/r at r = 0 (xi = -nu) into w."""
    h, Zd = args
    r0, theta = R0S[0], THETAS[0]
    t, r, rf, E = grid(r0, h, 10, lambda v: mp.exp(-v**2))
    out = {}
    for n in range(1, int(S14/h) + 1):
        s = n*h
        y, nu, ts, Es = r0*mp.expm1(s), mp.mpf(n), t_minus_y(s), mp.expm1(s)/s
        KF = [(4*y**2/r[j] - 2*r[j])*rf[j]/mp.sqrt(r0*mp.exp(s)*mp.expm1(t[j] - s)*(r[j] + y))
              for j in range(n + 1, len(t))]
        T, scale = h*mp.fsum(KF), h*mp.fsum(abs(v) for v in KF)
        ref = 2*mp.pi*y*mp.erfc(y) - mp.sqrt(mp.pi)*mp.exp(-y**2)
        errs = {'as 12': {}, 'declared': {}}
        for k in KS:
            for v in errs:
                j0 = max(-((k - 1)//2), 1 - n if v == 'as 12' else -n)
                st = list(range(j0, j0 + k))
                nodes = [n + j for j in st]
                root = [mp.sqrt(D1(r0, s, t[i])*(r[i] + y)/(t[i] - ts)) for i in nodes]
                ulin = [2*r0*E[i]*rf[i]/root[c] for c, i in enumerate(nodes)]
                Zlin = lin(Zd[('site', n)], nu)
                if v == 'as 12':
                    C = h*correction(Zlin, st, theta, [u*(2*(y/r[i])**2 - 1) for u, i in zip(ulin, nodes)])
                else:   # 4y^2/r = 4 r0 h nu^2 E(s)^2/((nu + xi) E(t))
                    uc = [4*r0*nu**2*Es**2*rf[i]/(E[i]*root[c]) for c, i in enumerate(nodes)]
                    C = h*correction(Zd[('pole', n)], st, theta, uc) - h*correction(Zlin, st, theta, ulin)
                errs[v][k] = abs(T + C - ref)/max(abs(ref), scale)
        out[n] = errs
    return out


def family_block(args):
    """{n: ({k: err of 13}, {k: err of 15})} at the outputs n of Z13 (15 where Z15 has n too) of one (r0, h,
    theta), f = e^(-r^2), with per-site weights: 13, 1/sqrt(r^2 - y^2), from the moments of (xi (xi + g))^(-1/2);
    15, 2r (r^2 - y^2)^(nu - 1) / Gamma(nu), from those of (xi + nu) (xi (xi + g))^(nu - 1), the zero of 2r in w
    as in 12."""
    r0, h, theta, Z13, Z15 = args
    a = NU15 - 1
    t, r, rf, E = grid(r0, h, 10, lambda v: mp.exp(-v**2))
    out = {}
    for n in Z13:
        s = (n - theta)*h
        y, nu, ts = r0*mp.expm1(s), n - theta, t_minus_y(s)
        prod = {j: r0*mp.exp(s)*mp.expm1(t[j] - s)*(r[j] + y) for j in range(n, len(t)) if t[j] > s}   # r^2 - y^2
        K13 = [rf[j]/mp.sqrt(v) for j, v in prod.items()]
        K15 = [2*r[j]*rf[j]*v**a/mp.gamma(NU15) for j, v in prod.items()]
        ref13, ref15 = mp.exp(-y**2/2)*mp.besselk(0, y**2/2)/2, mp.exp(-y**2)
        e13, e15 = {}, {}
        for k in KS:
            j0 = max(-((k - 1)//2), -n)
            st = list(range(j0, j0 + k))
            nodes = [n + j for j in st]
            D = [D1(r0, s, t[i])*(r[i] + y)/(t[i] - ts) for i in nodes]   # (r^2 - y^2)/(xi (xi + g) h^2)
            Q13 = h*mp.fsum(K13) + correction(Z13[n], st, theta, [rf[i]/mp.sqrt(v) for i, v in zip(nodes, D)])
            e13[k] = abs(Q13 - ref13)/max(abs(ref13), h*mp.fsum(abs(v) for v in K13))
            if n in Z15:
                u15 = [2*r0*E[i]*rf[i]*v**a/mp.gamma(NU15) for i, v in zip(nodes, D)]
                Q15 = h*mp.fsum(K15) + h**(2 + 2*a)*correction(lin(Z15[n], nu), st, theta, u15)
                e15[k] = abs(Q15 - ref15)/max(abs(ref15), h*mp.fsum(abs(v) for v in K15))
        out[n] = (e13, e15)
    return out


def fixed13(args):
    """{k: err} of kernel 13 at the output s = 1/4 (1/4 + h/2 at theta = 1/2) of one (r0, h, theta)."""
    r0, h, theta = args
    n = int(1/(4*h)) + (1 if theta else 0)
    s = (n - theta)*h
    g = (s - t_minus_y(s))/h
    Z = moments(w_site(g, None), theta, KM, sides=(1,), sing=(0, -g), alpha=-0.5)
    return family_block((r0, h, theta, {n: Z}, {}))[n][0]


def stieltjes_moments(nu):
    """Z_m, m < 19, of w = 1/(xi + nu) at a grid end, nodes xi = 1, 2, ..., the end node's 1/2 included:
    Z_0 = log nu - psi(1 + nu), Z_m = zeta(1 - m) - nu Z_(m-1). The recursion cancels about m log10(nu)
    digits, hence the extra precision."""
    with mp.workdps(mp.mp.dps + int(19*mp.log10(nu + 1)) + 10):
        Z = [mp.log(nu) - mp.digamma(1 + nu)]
        for m in range(1, KM - 1):
            Z.append(mp.zeta(1 - m) - nu*Z[-1])
    return [+z for z in Z]


def stieltjes_block(args):
    """{n: (y, {choice: {k: err}})} of kernel 16, 1/(y + r), f = e^(-r), on r = r0 (e^t - 1) at the outputs of one
    (r0, h, theta). The local problem is the grid end t = 0 with the pole at t* = -nu h: per site at nu = -t*/h,
    table at nu = s/h (t* = -s, as on a Uniform grid), universal with the kernel in u."""
    r0, h, theta = args
    t, r, rf, E = grid(r0, h, 100, lambda v: mp.exp(-v))
    ZU = point_moments(0, 0, KM - 1, sides=(1,))
    window, far = sites(h, theta)
    out = {}
    for n in window + far:
        s = (n - theta)*h
        y = r0*mp.expm1(s)
        T, ref = h*mp.fsum(rf[j]/(r[j] + y) for j in range(1, len(t))), mp.exp(y)*mp.e1(y)
        Z = {'universal': ZU}
        if n in window:
            Z['site'], Z['table'] = stieltjes_moments(-t_minus_y(s)/h), stieltjes_moments(s/h)
        errs = {c: {} for c in Z}
        for k in KS:
            st = list(range(k))
            for c in Z:
                if c == 'universal':
                    C = h*correction(Z[c], st, 0, [rf[j]/(r[j] + y) for j in st])
                else:   # r + y = (t - t*) D2: u = r' f/D2
                    tp = t_minus_y(s) if c == 'site' else -s
                    C = correction(Z[c], st, 0, [rf[j]*(t[j] - tp)/(r[j] + y) for j in st])
                errs[c][k] = abs(T + C - ref)/abs(ref)
        out[n] = (y, errs)
    return out


def cell(errs, expected, hs=HS):
    """Error at the finest h, the last observed order and the verdict."""
    return '%.0e %5.2f %-4s' % (errs[-1], order(errs, hs), verdict(errs, hs, expected))


def run():
    print('N. Item 4: non-integer gaps on Atomic grids r = r0 (e^t - 1), kernels 12 to 16; h = 1/16, 1/32, 1/64')
    print('   closed-form references against quadrature at y = 0.3 and 1.7:')
    refs = (('12 abel, f = e^(-r^2): sqrt(pi) e^(-y^2)', lambda y: mp.sqrt(mp.pi)*mp.exp(-y**2),
             lambda y: quad_power(lambda x: 2*(y + x)*mp.exp(-(y + x)**2)/mp.sqrt(x + 2*y), -0.5)),
            ('13 abel_inverse_kernel: e^(-y^2/2) K_0(y^2/2)/2', lambda y: mp.exp(-y**2/2)*mp.besselk(0, y**2/2)/2,
             lambda y: quad_power(lambda x: mp.exp(-(y + x)**2)/mp.sqrt(x + 2*y), -0.5)),
            ('14 cormack n = 2: 2 pi y erfc(y) - sqrt(pi) e^(-y^2)',
             lambda y: 2*mp.pi*y*mp.erfc(y) - mp.sqrt(mp.pi)*mp.exp(-y**2),
             lambda y: quad_power(lambda x: (4*y**2/(y + x) - 2*(y + x))*mp.exp(-(y + x)**2)/mp.sqrt(x + 2*y), -0.5)),
            ('15 erdelyi_kober nu = 1/3: e^(-y^2)', lambda y: mp.exp(-y**2),
             lambda y: quad_power(lambda x: 2*(y + x)*(x + 2*y)**(NU15 - 1)*mp.exp(-(y + x)**2)/mp.gamma(NU15),
                                  NU15 - 1)),
            ('16 stieltjes, f = e^(-r): e^y E_1(y)', lambda y: mp.exp(y)*mp.e1(y),
             lambda y: mp.quad(lambda r: mp.exp(-r)/(y + r), [0, 1, mp.inf])))
    for name, ref, quad in refs:
        print('      %-52s max rel diff %.0e' % (name, max(abs(ref(y) - quad(y))/abs(ref(y)) for y in YS)))
    nus = (mp.mpf(3)/10, mp.mpf(17)/10, mp.mpf(25)/2)
    d = max(abs(a - b)/abs(b) for nu in nus for a, b in
            zip(stieltjes_moments(nu), moments(lambda x: 1/(x + nu), 0, KM - 1, sides=(1,), sing=(-nu,))))
    print('   16 end moments of 1/(xi + nu), m < 19, closed forms against Abel-Plana at nu = 0.3, 1.7, 12.5: '
          'max rel diff %.0e' % d)

    keys, jobs = [], []
    for th in THETAS:
        for h in HS:
            for n in sites(h, th)[0]:
                s = (n - th)*h
                g = (s - t_minus_y(s))/h
                keys += [('site', h, th, n), ('table', th, n)]
                jobs += [(g, None, th), (2*(n - th), None, th)]
                if th == 0 and s <= S14:
                    keys.append(('pole', h, th, n))
                    jobs.append((g, n - th, th))
    uniq = sorted(set(jobs), key=lambda x: (x[0], x[1] or 0, x[2]))
    t0 = time.time()
    res = dict(zip(uniq, pmap(site_moments, uniq)))
    wall = time.time() - t0
    Zd = {key: res[job][0] for key, job in zip(keys, jobs)}
    per = sorted(res[job][1] for key, job in zip(keys, jobs) if key[0] == 'site')
    print('   12 per-site moments m < 20 of (xi (xi + g))^(-1/2), g = (s - t*)/h, by Abel-Plana, %d sites, one core'
          ' each:' % len(per))
    print('      median %.2f s, max %.2f s per site (%d moment sets in %.0f s wall on the pool)'
          % (per[len(per)//2], per[-1], len(uniq), wall))
    ser = [(job[0], res[job][2], res[job][3]) for job in uniq if res[job][2] is not None]
    for lo, hi in ((8, 15), (15, 22), (22, mp.inf)):
        sel = sorted([x for x in ser if lo <= x[0] < hi], key=lambda x: x[2])
        print('      the series in 1/g against Abel-Plana, %2d <= g < %-4s: max rel diff over m < 20 %.0e, median'
              ' %.2f s' % (lo, mp.nstr(hi, 3), max(x[1] for x in sel), sel[len(sel)//2][2]))
    big = [(((n - th)*h - t_minus_y((n - th)*h))/h, n - th, th) for h in (HS[-1], HS[-1]/4) for th in THETAS
           for n in sites(h, th)[0]]
    big = [x for x in big if x[0] >= GROW]
    top = max(int(2*STEP/x[0]) for x in big) + 3
    rows = {th: pmap(row, [(i, th) for i in range(top + 1)]) for th in THETAS}
    fr = pmap(rows_job, [(rows[th], g, nu, th) for g, nu, th in big])
    print('      from rows of the plain family in x = 2/g, step 1/1024, degree 5 (kernel 13\'s table in n, continued')
    print('      as in check O), at the %d sites with g >= %d of h = 1/64 and 1/256: max rel diff over m < 20 %.0e;'
          % (len(big), GROW, max(x[0] for x in fr)))
    print('      weights of the lin moments, k = 1..19, relative to the largest weight %.0e' % max(x[1] for x in fr))
    ek = [(h, th, n) for th in THETAS for h in HS for n in sites(h, th)[0]]
    t0 = time.time()
    Z15 = dict(zip(ek, pmap(ek_moments, [(((n - th)*h - t_minus_y((n - th)*h))/h, th) for h, th, n in ek])))
    print('   15 per-site moments m < 20 of (xi (xi + g))^(-2/3) by Abel-Plana: %d sites in %.0f s wall on the pool'
          % (len(ek), time.time() - t0))

    blocks = [(r0, h, th) for r0 in R0S for th in THETAS for h in HS]
    sub = lambda h, th: {(key[0], key[-1]): Zd[key] for key in Zd if key[1:-1] in ((h, th), (th,))}
    ab = dict(zip(blocks, pmap(abel_block, [(r0, h, th, sub(h, th)) for r0, h, th in blocks])))
    cm = dict(zip(HS, pmap(cormack_block, [(h, sub(h, THETAS[0])) for h in HS])))
    fb = dict(zip(blocks, pmap(family_block, [(r0, h, th, {n: Zd[('site', h, th, n)] for n in sites(h, th)[0]},
                                                {n: Z15[(h, th, n)] for n in sites(h, th)[0]})
                                               for r0, h, th in blocks])))
    fixed = [(r0, h, th) for r0 in R0S for th in THETAS for h in HF]
    f13 = dict(zip(fixed, pmap(fixed13, fixed)))
    st = dict(zip(blocks, pmap(stieltjes_block, blocks)))
    for th in THETAS:
        print('   12 abel, r0 = 1, theta = %s, k = 6, h = 1/64: error against the output (y < r0 up to n = %d)'
              % (mp.nstr(th, 2), sites(HS[-1], th)[0][-1]))
        print('       n    s/h       y        g    ' + '  '.join('%-11s' % c for c in CHOICES))
        blk = ab[(R0S[0], HS[-1], th)]
        for n in [n for n in SHOW if n in sites(HS[-1], th)[0]] + sites(HS[-1], th)[1]:
            y, e = blk[n]
            s = (n - th)*HS[-1]
            g = '%.3f' % ((s - t_minus_y(s))/HS[-1]) if s < mp.log(2) else 'complex'
            print('   %5d %6s %7.4f %8s    ' % (n, mp.nstr(n - th, 4), y, g)
                  + '  '.join('%-11s' % ('%.1e' % e[c][6] if e[c] else '-') for c in CHOICES))
    print('   12 abel: largest error over the outputs with y < r0 at each h; expected order k + 1/2; each cell: error')
    print('      at h = 1/64, last observed order, verdict; far: smallest universal error at y > r0 (s = 0.75..1.5)')
    print('      r0 theta   k  far     ' + ''.join('%-20s' % c for c in CHOICES))
    for r0 in R0S:
        for th in THETAS:
            for k in KS:
                win = {c: [max(v[1][c][k] for n, v in ab[(r0, h, th)].items() if n in sites(h, th)[0])
                           for h in HS] for c in CHOICES}
                far = min(v[1]['universal'][k] for n, v in ab[(r0, HS[-1], th)].items()
                          if n not in sites(HS[-1], th)[0])
                print('    %4s %5s %3d  %.0e   ' % (mp.nstr(r0, 2), mp.nstr(th, 2), k, far)
                      + ''.join('%-20s' % cell(win[c], k + mp.mpf(1)/2) for c in CHOICES))
    print('   13 abel_inverse_kernel and 15 erdelyi_kober(1/3): largest error over the outputs with y < r0 at each h,')
    print('      per-site weights; expected order k for 13 (W = h^p w, p = -1: h^(k + 1 + p) at the first outputs) and')
    print('      k + 1/3 for 15; cells as above. 13 at fixed y, s = 1/4 (1/4 + h/2 at theta = 1/2), h = 1/16 to 1/256')
    print('      (error at h = 1/256): k + 1/2')
    print('      r0 theta   k  %-20s%-20s%s' % ('13', '15', '13 at fixed y'))
    for r0 in R0S:
        for th in THETAS:
            for k in KS:
                win = [[max(e[i][k] for e in fb[(r0, h, th)].values()) for h in HS] for i in (0, 1)]
                print('    %4s %5s %3d  %-20s%-20s%s' % (mp.nstr(r0, 2), mp.nstr(th, 2), k, cell(win[0], k),
                                                        cell(win[1], k + NU15),
                                                        cell([f13[(r0, h, th)][k] for h in HF], k + mp.mpf(1)/2, HF)))
    print('   14 cormack n = 2, r0 = 1, theta = 0: largest error over the outputs s <= 1/4; expected order k + 1/2;')
    print('      as 12: T_2(y/r) in u; declared: the pole at r = 0 in w. Cells as above, then the first output s = h')
    for k in KS:
        cells = []
        for v in ('as 12', 'declared'):
            win = [max(e[v][k] for e in cm[h].values()) for h in HS]
            first = [cm[h][1][v][k] for h in HS]
            cells.append('%-9s %s first %s' % (v, cell(win, k + mp.mpf(1)/2), ' '.join('%.0e' % x for x in first)))
        print('      k = %2d  %s' % (k, '   '.join(cells)))
    print('   16 stieltjes: largest error over the outputs with y < r0 at each h; expected order k (window, the pole')
    print('      meets the end), k + 1 at fixed y; cells as above; fixed y: s = 1/4, and s = 1/4 + h/2 at theta = 1/2')
    print('      r0 theta   k  far     %-20s%-20s%-20s fixed y, site' % ('site', 'table', 'universal'))
    for r0 in R0S:
        for th in THETAS:
            for k in KS:
                win = {c: [max(v[1][c][k] for n, v in st[(r0, h, th)].items() if n in sites(h, th)[0])
                           for h in HS] for c in ('site', 'table', 'universal')}
                far = min(v[1]['universal'][k] for n, v in st[(r0, HS[-1], th)].items()
                          if n not in sites(HS[-1], th)[0])
                fixed = [st[(r0, h, th)][int(1/(4*h)) + (1 if th else 0)][1]['site'][k] for h in HS]
                print('    %4s %5s %3d  %.0e   ' % (mp.nstr(r0, 2), mp.nstr(th, 2), k, far)
                      + ''.join('%-20s' % cell(win[c], k) for c in ('site', 'table', 'universal'))
                      + cell(fixed, k + 1))
```

- [ ] **Step 3: Run it**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py N > out_n.txt 2>&1; cat out_n.txt`
Expected, in about 2 minutes:

```text
N. Item 4: non-integer gaps on Atomic grids r = r0 (e^t - 1), kernels 12 to 16; h = 1/16, 1/32, 1/64
   closed-form references against quadrature at y = 0.3 and 1.7:
      12 abel, f = e^(-r^2): sqrt(pi) e^(-y^2)             max rel diff 1e-41
      13 abel_inverse_kernel: e^(-y^2/2) K_0(y^2/2)/2      max rel diff 1e-41
      14 cormack n = 2: 2 pi y erfc(y) - sqrt(pi) e^(-y^2) max rel diff 6e-41
      15 erdelyi_kober nu = 1/3: e^(-y^2)                  max rel diff 3e-41
      16 stieltjes, f = e^(-r): e^y E_1(y)                 max rel diff 1e-41
   16 end moments of 1/(xi + nu), m < 19, closed forms against Abel-Plana at nu = 0.3, 1.7, 12.5: max rel diff 7e-39
   12 per-site moments m < 20 of (xi (xi + g))^(-1/2), g = (s - t*)/h, by Abel-Plana, 154 sites, one core each:
      median 2.01 s, max 2.78 s per site (270 moment sets in 37 s wall on the pool)
      the series in 1/g against Abel-Plana,  8 <= g < 15  : max rel diff over m < 20 4e-07, median 0.24 s
      the series in 1/g against Abel-Plana, 15 <= g < 22  : max rel diff over m < 20 3e-21, median 0.23 s
      the series in 1/g against Abel-Plana, 22 <= g < +inf: max rel diff over m < 20 2e-37, median 0.06 s
      from rows of the plain family in x = 2/g, step 1/1024, degree 5 (kernel 13's table in n, continued
      as in check O), at the 334 sites with g >= 64 of h = 1/64 and 1/256: max rel diff over m < 20 3e-17;
      weights of the lin moments, k = 1..19, relative to the largest weight 5e-22
   15 per-site moments m < 20 of (xi (xi + g))^(-2/3) by Abel-Plana: 154 sites in 25 s wall on the pool
   12 abel, r0 = 1, theta = 0.0, k = 6, h = 1/64: error against the output (y < r0 up to n = 44)
       n    s/h       y        g    site lin     site plain   table lin    table plain  universal  
       1    1.0  0.0157    2.016    1.6e-12      1.9e-11      3.0e-07      2.4e-07      2.0e-05    
       2    2.0  0.0317    4.065    1.2e-12      8.6e-12      6.4e-08      6.0e-08      1.9e-06    
       3    3.0  0.0480    6.148    1.6e-12      1.0e-11      9.4e-09      9.2e-09      2.0e-07    
       4    4.0  0.0645    8.267    2.0e-12      1.2e-11      2.5e-09      2.5e-09      3.9e-08    
       6    6.0  0.0983   12.621    2.8e-12      1.6e-11      3.9e-10      4.2e-10      3.9e-09    
       8    8.0  0.1331   17.145    3.6e-12      2.0e-11      9.7e-11      1.3e-10      7.2e-10    
      12   12.0  0.2062   26.782    5.3e-12      2.9e-11      8.2e-12      4.6e-11      4.2e-11    
      16   16.0  0.2840   37.383    6.4e-12      3.7e-11      3.8e-12      4.3e-11      1.5e-11    
      24   24.0  0.4550   62.845    1.4e-12      4.1e-11      1.9e-12      4.6e-11      2.4e-11    
      32   32.0  0.6487   98.955    2.7e-11      3.8e-12      2.8e-11      2.3e-12      1.8e-11    
      40   40.0  0.8682  169.716    8.2e-11      1.3e-10      9.0e-11      1.3e-10      1.3e-10    
      44   44.0  0.9887  331.122    9.0e-11      2.1e-10      1.1e-10      2.3e-10      2.0e-10    
      49   49.0  1.1503  complex    -            -            -            -            2.2e-10    
      65   65.0  1.7611  complex    -            -            -            -            2.2e-09    
      97   97.0  3.5523  complex    -            -            -            -            2.6e-06    
   12 abel, r0 = 1, theta = 0.5, k = 6, h = 1/64: error against the output (y < r0 up to n = 44)
       n    s/h       y        g    site lin     site plain   table lin    table plain  universal  
       1    0.5  0.0078    1.004    2.5e-12      7.3e-11      1.2e-06      1.2e-06      2.3e-04    
       2    1.5  0.0237    3.036    1.3e-12      1.4e-11      1.5e-07      1.5e-07      7.0e-06    
       3    2.5  0.0398    5.102    1.9e-12      1.7e-11      1.8e-08      1.9e-08      5.0e-07    
       4    3.5  0.0562    7.203    2.5e-12      1.9e-11      4.5e-09      4.8e-09      8.8e-08    
       6    5.5  0.0897   11.517    3.7e-12      2.5e-11      6.5e-10      7.4e-10      7.7e-09    
       8    7.5  0.1243   15.997    5.0e-12      3.1e-11      1.6e-10      2.1e-10      1.3e-09    
      12   11.5  0.1968   25.529    7.5e-12      4.3e-11      1.4e-11      7.0e-11      7.9e-11    
      16   15.5  0.2740   35.996    9.2e-12      5.5e-11      4.8e-12      6.4e-11      2.0e-11    
      24   23.5  0.4437   61.029    2.2e-12      6.0e-11      2.9e-12      6.7e-11      3.5e-11    
      32   31.5  0.6359   96.159    3.8e-11      3.9e-12      3.9e-11      4.9e-12      2.5e-11    
      40   39.5  0.8537  162.517    1.2e-10      1.9e-10      1.3e-10      1.9e-10      1.9e-10    
      44   43.5  0.9733  275.284    1.3e-10      3.0e-10      1.6e-10      3.3e-10      2.9e-10    
      49   48.5  1.1336  complex    -            -            -            -            3.2e-10    
      65   64.5  1.7396  complex    -            -            -            -            3.0e-09    
      97   96.5  3.5168  complex    -            -            -            -            3.0e-06    
   12 abel: largest error over the outputs with y < r0 at each h; expected order k + 1/2; each cell: error
      at h = 1/64, last observed order, verdict; far: smallest universal error at y > r0 (s = 0.75..1.5)
      r0 theta   k  far     site lin            site plain          table lin           table plain         universal           
     1.0   0.0   2  3e-05   2e-05  2.47 ok      4e-05  2.48 ok      2e-05  2.47 ok      4e-05  2.47 ok      2e-04  0.90 LOW     
     1.0   0.0   6  2e-10   9e-11  6.44 ok      2e-10  6.50 ok      3e-07  1.95 LOW     2e-07  1.97 LOW     2e-05  0.93 LOW     
     1.0   0.0  10  1e-14   3e-15 10.60 ok      5e-15 10.94 ok      8e-08  1.94 LOW     7e-08  1.96 LOW     5e-06  0.92 LOW     
     1.0   0.5   2  8e-05   5e-05  2.45 ok      1e-04  2.00 LOW     5e-05  2.44 ok      2e-04  2.07 LOW     1e-03  0.93 LOW     
     1.0   0.5   6  3e-10   1e-10  6.39 ok      3e-10  6.47 ok      1e-06  1.98 LOW     1e-06  1.99 LOW     2e-04  0.97 LOW     
     1.0   0.5  10  2e-14   4e-15 10.53 ok      3e-14 10.94 ok      7e-07  1.98 LOW     7e-07  1.99 LOW     1e-04  0.97 LOW     
     0.1   0.0   2  6e-07   2e-07  2.51 ok      3e-06  2.04 LOW     3e-07  2.51 ok      4e-06  2.04 LOW     2e-05  0.86 LOW     
     0.1   0.0   6  2e-14   1e-14  6.53 ok      5e-14  6.53 ok      3e-08  1.95 LOW     2e-08  1.97 LOW     2e-06  0.93 LOW     
     0.1   0.0  10  2e-20   5e-21 10.57 ok      2e-19 10.16 LOW     8e-09  1.94 LOW     7e-09  1.96 LOW     5e-07  0.92 LOW     
     0.1   0.5   2  2e-06   7e-07  2.50 ok      2e-05  2.04 LOW     9e-07  2.49 ok      2e-05  2.04 LOW     1e-04  0.91 LOW     
     0.1   0.5   6  3e-14   2e-14  6.53 ok      2e-13  6.31 ok      1e-07  1.98 LOW     1e-07  1.99 LOW     2e-05  0.97 LOW     
     0.1   0.5  10  3e-20   6e-21 10.56 ok      1e-18 10.16 LOW     7e-08  1.98 LOW     7e-08  1.99 LOW     1e-05  0.97 LOW     
   13 abel_inverse_kernel and 15 erdelyi_kober(1/3): largest error over the outputs with y < r0 at each h,
      per-site weights; expected order k for 13 (W = h^p w, p = -1: h^(k + 1 + p) at the first outputs) and
      k + 1/3 for 15; cells as above. 13 at fixed y, s = 1/4 (1/4 + h/2 at theta = 1/2), h = 1/16 to 1/256
      (error at h = 1/256): k + 1/2
      r0 theta   k  13                  15                  13 at fixed y
     1.0   0.0   2  1e-05  2.48 ok      2e-05  2.31 ok      3e-07  2.50 ok  
     1.0   0.0   6  7e-11  6.44 ok      1e-10  6.28 ok      6e-16  6.47 ok  
     1.0   0.0  10  4e-15 10.51 ok      5e-15 10.40 ok      2e-23 10.57 ok  
     1.0   0.5   2  4e-05  2.46 ok      1e-04  2.29 ok      9e-07  2.51 ok  
     1.0   0.5   6  1e-10  6.42 ok      3e-10  6.25 ok      8e-16  6.42 ok  
     1.0   0.5  10  5e-15 10.46 ok      9e-15 10.34 ok      3e-23 10.68 ok  
     0.1   0.0   2  3e-07  2.13 ok      4e-07  2.34 ok      3e-09  2.50 ok  
     0.1   0.0   6  2e-14  6.26 ok      2e-14  6.36 ok      7e-19  6.50 ok  
     0.1   0.0  10  1e-20 10.73 ok      1e-20 10.39 ok      6e-28 10.51 ok  
     0.1   0.5   2  1e-06  2.12 ok      2e-06  2.33 ok      1e-08  2.48 ok  
     0.1   0.5   6  6e-14  6.24 ok      5e-14  6.36 ok      1e-18  6.51 ok  
     0.1   0.5  10  6e-20 10.71 ok      2e-20 10.40 ok      8e-28 10.54 ok  
   14 cormack n = 2, r0 = 1, theta = 0: largest error over the outputs s <= 1/4; expected order k + 1/2;
      as 12: T_2(y/r) in u; declared: the pole at r = 0 in w. Cells as above, then the first output s = h
      k =  2  as 12     5e-03  1.09 LOW  first 3e-02 1e-02 5e-03   declared  8e-06  2.48 ok   first 4e-05 5e-06 6e-07
      k =  6  as 12     2e-03  1.08 LOW  first 9e-03 4e-03 2e-03   declared  1e-11  6.67 ok   first 3e-08 1e-10 5e-13
      k = 10  as 12     1e-03  1.08 LOW  first 5e-03 2e-03 1e-03   declared  2e-16 10.58 ok   first 6e-10 3e-13 8e-17
   16 stieltjes: largest error over the outputs with y < r0 at each h; expected order k (window, the pole
      meets the end), k + 1 at fixed y; cells as above; fixed y: s = 1/4, and s = 1/4 + h/2 at theta = 1/2
      r0 theta   k  far     site                table               universal            fixed y, site
     1.0   0.0   2  9e-08   2e-06  2.27 ok      1e-04  1.30 LOW     1e-02  0.25 LOW     4e-07  2.99 ok  
     1.0   0.0   6  4e-14   5e-13  6.44 ok      3e-05  1.25 LOW     2e-03  0.23 LOW     1e-13  7.13 ok  
     1.0   0.0  10  4e-20   2e-18 10.21 ok      1e-05  1.24 LOW     1e-03  0.22 LOW     5e-19 10.89 ok  
     1.0   0.5   2  8e-08   3e-06  2.23 ok      2e-04  1.26 LOW     4e-02  0.23 LOW     3e-07  2.96 ok  
     1.0   0.5   6  4e-14   7e-13  6.40 ok      8e-05  1.24 LOW     1e-02  0.22 LOW     1e-13  7.11 ok  
     1.0   0.5  10  4e-20   3e-18 10.18 ok      5e-05  1.23 LOW     1e-02  0.22 LOW     5e-19 10.86 ok  
     0.1   0.0   2  3e-09   4e-08  2.31 ok      8e-05  1.15 LOW     6e-03  0.13 LOW     8e-09  3.04 ok  
     0.1   0.0   6  3e-16   5e-15  6.38 ok      2e-05  1.13 LOW     1e-03  0.11 LOW     6e-16  7.17 ok  
     0.1   0.0  10  4e-23   8e-23 13.67 ok      9e-06  1.12 LOW     7e-04  0.10 LOW     3e-23 13.35 ok  
     0.1   0.5   2  3e-09   6e-08  2.28 ok      1e-04  1.15 LOW     2e-02  0.14 LOW     8e-09  3.03 ok  
     0.1   0.5   6  3e-16   7e-15  6.37 ok      5e-05  1.14 LOW     1e-02  0.13 LOW     6e-16  7.14 ok  
     0.1   0.5  10  1e-22   1e-22 13.48 ok      3e-05  1.14 LOW     6e-03  0.13 LOW     3e-23 13.26 ok  
```

Site lin, 13, 15, `declared` and the site columns of 16 read `ok` in every row. The tables, the universal weights and `as 12` read `LOW` at $k = 6$ and $10$, and site plain reads `LOW` in five rows. In the tables of single outputs, `-` marks weights that do not exist for $y > r_0$, where $g$ is complex. The times (the lines with `median` or `wall`) vary from run to run; every other line must match.

- [ ] **Step 4: Record the numbers in the notes**

In `notes/end-corrections.md`, Section 7, replace `weights depend on a non-integer gap; not checked` with `per-site weights if $y < r_0$, universal weights if $y > r_0$ (check N, Section 12.5)`.

Append to notes Section 12, after Section 12.4:

```markdown
### 12.5 Non-integer gaps on Atomic grids (check N, math item 4)

**Question.** On an Atomic grid, $r = r_0 (e^t - 1)$, the point $r = -y$ of kernels 12 to 16 lies between nodes for $y < r_0$, at a gap from the output that is not a whole number of steps and changes with $y$ and $h$ (Section 7). Do weights computed per site give the predicted order there, and what do they cost? Would the tables in $n$ of Uniform grids, or universal weights, do as well?

**Setup.** Nodes $t_j = jh$ from $r = 0$, with $r_0 = 1$ and $0.1$ and $h = 1/16, 1/32, 1/64$. Outputs at $s = (n - \theta) h$ with $\theta = 0, \tfrac12$, so $y = r_0 (e^s - 1)$, and $\nu = s/h$. The point $-y$ lies at $t^* = \ln(2 - e^s)$ for every $r_0$: on the real axis for $y < r_0$, where $s < \ln 2$, and at $\operatorname{Im} t = \pi$ for $y > r_0$. In grid units, $\xi = (t - s)/h$, the gap is $g = (s - t^*)/h = 2\nu + \nu^2 h + O(\nu^3 h^2)$ rather than the Uniform $2\nu$. With $r^2 - y^2 = h^2 \xi (\xi + g)$ times a smooth factor, and $2r = 2 r_0 h (\nu + \xi)\, E(t)$ with $E(t) = (e^t - 1)/t$, kernel 12 gets five choices of weights:

- **site lin**: $w = (\nu + \xi)\, (\xi (\xi + g))^{-1/2}$, which puts the zero of $2r$ at the grid start into $w$, as the hand-made Abel kernel of spec Section 5.3 does;
- **site plain**: $w = (\xi (\xi + g))^{-1/2}$, with $2r$ in $u$;
- **table lin** and **table plain**: the same at the Uniform gap $g = 2\nu$, which is what tables in $n$ would give;
- **universal**: $w = \xi^{-1/2}$, with the factor at $-y$ in $u$.

The other kernels, all with $f = e^{-r^2}$ except 16:

- 13, $1/\sqrt{r^2 - y^2}$, takes the site plain form;
- 15, `erdelyi_kober(1/3)`, takes the site lin form with the exponent $-\tfrac23$ at both points;
- 14, `cormack(2)`, is $(4y^2/r - 2r)/\sqrt{r^2 - y^2}$. As 12 it takes the site lin weights with $T_2(y/r)$ in $u$, on a stencil that avoids the node at $r = 0$, where that $u$ is infinite. Declared, its term $4y^2/r$ has $w = (\nu + \xi)^{-1} (\xi (\xi + g))^{-1/2}$ and its term $-2r$ the site lin form;
- 16, $1/(y + r)$ on $[0, \infty)$ with $f = e^{-r}$, has its pole $\mu = -t^*/h$ steps beyond the grid start, whose moments hold the pole as in check M. Per site they are $Z_0 = \log \mu - \psi(1 + \mu)$ and $Z_m = \zeta(1 - m) - \mu Z_{m - 1}$; the recursion cancels about $m \log_{10} \mu$ digits, so it runs at $19 \log_{10}(\mu + 1) + 10$ more. The table takes $\mu = \nu$, the Uniform position; universal weights leave the kernel in $u$.

Stencils are $S_+$, shifted to stay inside the grid. The references agree with quadrature to $6 \times 10^{-41}$ at $y = 0.3$ and $1.7$, and the end moments of 16 with Abel-Plana to $7 \times 10^{-39}$. The orders are read from $h = 1/32$ to $1/64$, for the largest error over the outputs with $y < r_0$ at each $h$, and for 14 over the outputs with $s \le \tfrac14$ at $r_0 = 1$ and $\theta = 0$. At the fixed $s = \tfrac14$ ($\tfrac14 + h/2$ at $\theta = \tfrac12$), 16 uses the same step sizes and 13 goes on to $h = 1/256$, its order read from $h = 1/128$ to $1/256$.

Orders, as the smallest and largest value over $r_0$ and $\theta$:

| kernel, weights | expected | $k = 2$ | $k = 6$ | $k = 10$ |
|---|---|---|---|---|
| 12, site lin | $k + \tfrac12$ | $2.45$ to $2.51$ | $6.39$ to $6.53$ | $10.53$ to $10.60$ |
| 12, site plain | $k + \tfrac12$ | $2.00$ to $2.48$ | $6.31$ to $6.53$ | $10.16$ to $10.94$ |
| 12, table lin | $k + \tfrac12$ | $2.44$ to $2.51$ | $1.95$ to $1.98$ | $1.94$ to $1.98$ |
| 12, table plain | $k + \tfrac12$ | $2.04$ to $2.47$ | $1.97$ to $1.99$ | $1.96$ to $1.99$ |
| 12, universal | $k + \tfrac12$ | $0.86$ to $0.93$ | $0.93$ to $0.97$ | $0.92$ to $0.97$ |
| 13, site | $k$ | $2.12$ to $2.48$ | $6.24$ to $6.44$ | $10.46$ to $10.73$ |
| 13, site, at $s = \tfrac14$ | $k + \tfrac12$ | $2.48$ to $2.51$ | $6.42$ to $6.51$ | $10.51$ to $10.68$ |
| 14, as 12 | $k + \tfrac12$ | $1.09$ | $1.08$ | $1.08$ |
| 14, declared | $k + \tfrac12$ | $2.48$ | $6.67$ | $10.58$ |
| 15, site | $k + \tfrac13$ | $2.29$ to $2.34$ | $6.25$ to $6.36$ | $10.34$ to $10.40$ |
| 16, site | $k$ | $2.23$ to $2.31$ | $6.37$ to $6.44$ | $10.18$ to $13.67$ |
| 16, table | $k$ | $1.15$ to $1.30$ | $1.13$ to $1.25$ | $1.12$ to $1.24$ |
| 16, universal | $k$ | $0.13$ to $0.25$ | $0.11$ to $0.23$ | $0.10$ to $0.22$ |
| 16, site, at $s = \tfrac14$ | $k + 1$ | $2.96$ to $3.04$ | $7.11$ to $7.17$ | $10.86$ to $13.35$ |

The $W$ of 13 carries a factor $h^{-1}$ that the $W$ of 12 does not, so its error at the first outputs is of order $h^k$ rather than $h^{k + 1}$, and its expected order over the outputs is $k$. Kernel 16 has order $k$ where its pole meets the end, as in check M, and $k + 1$ at a fixed distance.

- **Per-site weights reach the predicted order** for 12 in the site lin form, 13, 15 and 16, and for 14 once its pole is declared. Near the axis they are as accurate as universal weights far from it: for 12 with $r_0 = 1$, $\theta = 0$ and $h = 1/64$, the largest error at $y < r_0$ is $2 \times 10^{-5}$, $9 \times 10^{-11}$ and $3 \times 10^{-15}$ at $k = 2, 6, 10$, against $3 \times 10^{-5}$, $2 \times 10^{-10}$ and $1 \times 10^{-14}$, the smallest error at $y > r_0$.
- **The zero of $2r$ belongs in $w$.** In the site plain form the order of 12 drops to $2.00$ to $2.04$ at $k = 2$ in three of the four rows, and to $10.16$ at $k = 10$ with $r_0 = 0.1$, where the error is $2 \times 10^{-19}$ against $5 \times 10^{-21}$ in the site lin form.
- **Tables in $n$ do not serve.** Their gap $2\nu$ misses $g$ by about $\nu^2 h$, so their order stays near 2 at $k = 6$ and $10$: $1.94$ to $1.99$. With $k = 10$, $r_0 = 1$ and $\theta = 0$, table lin has $8 \times 10^{-8}$ at $h = 1/64$.
- **Universal weights fail near the axis and serve beyond $r_0$.** With the factor at $-y$ in $u$, the order of 12 is $0.86$ to $0.97$ and that of 16 is $0.10$ to $0.25$. For $y > r_0$ the point is $\pi/h$ steps off the axis, beyond the reach of complex points (Section 12.6) for $h$ below $0.5$. In the tables of single outputs the error grows beyond $y = 1$, to $2.6 \times 10^{-6}$ at $y = 3.55$: there the step $r_0 e^s h$ grows while $e^{-r^2}$ narrows.
- **Kernel 14 needs its pole at $r = 0$ declared.** Left in $u$, the pole of $4y^2/r$ at the grid start, $\nu$ steps from the output, holds the order at $1.08$ to $1.09$, and the error at the first output only falls from $3 \times 10^{-2}$ to $5 \times 10^{-3}$ between $h = 1/16$ and $1/64$ at $k = 2$. Declared, it falls from $4 \times 10^{-5}$ to $6 \times 10^{-7}$. For $n \ge 2$ the kernel `cormack(n)` has a pole of order $n - 1$ at $r = 0$; only `cormack(2)` ran. The pole sits at the grid start of Uniform and Sinh grids as well; on Log grids it is out of reach.
- **Cost.** The moments of 12 and 13 at one site, $m < 20$ on one core, take about 2 s by Abel-Plana (median of 154 sites). The series $\sum_p \binom{-1/2}{p} g^{-1/2 - p} \zeta(\tfrac12 - m - p, a)$, with $a$ the first node, agrees with Abel-Plana to $4 \times 10^{-7}$ for $8 \le g < 15$, $3 \times 10^{-21}$ for $15 \le g < 22$ and $2 \times 10^{-37}$ from $g = 22$ on, in under 0.1 s. Since $g > 2\nu$, Abel-Plana is needed at no more than 11 outputs per grid and $\theta$. From $g = 64$ on, the moments are rows of the plain family in $x = 2/g$, which continue kernel 13's table in $n$ as in check O (Section 12.6). At step $1/1024$ and degree 5 they agree to $3 \times 10^{-17}$ at the 334 sites with $g \ge 64$ of $h = 1/64$ and $1/256$, and the weights of their lin moments agree to $5 \times 10^{-22}$ of the largest weight. The rows depend on neither $h$ nor $r_0$. Kernel 15's free exponent takes Abel-Plana at every site: 154 sites in about half a minute on 16 cores. The times vary with the load.
- **Grids with `t0 = h/2`** give local problems of the same kind, with $\nu = n + \tfrac12$ and $\theta = 0$. They were not run.

**Verdict.** Math item 4 passes for kernels 12 to 16. On Atomic grids they take per-site weights for $y < r_0$ and universal weights for $y > r_0$, with the zero of $2r$ at $r = 0$ in $w$ for 12 and 15, and for `cormack(n)` with $n \ge 2$ its pole there. Tables in $n$ and universal weights fail near the axis. Per-site moments cost about 2 s at no more than 11 outputs per grid and $\theta$, and far less beyond. Kernels 17 and 20 were not run, so by the fallback of math item 4 they do not support Atomic grids in v1.
```

- [ ] **Step 5: Check the quoted numbers against the output**

Run: `python3 numbers_in_outputs.py`
Expected: `340 numbers in Section 12; not in any output: none`.

- [ ] **Step 6: Update the spec**

In Section 4.2, replace:

```markdown
- on an Atomic grid it lies between nodes, so the weights are computed per site (math item 4).
```

with:

```markdown
- on an Atomic grid it lies at $t = \ln(1 - y/r_0)$: between nodes for $y < r_0$, where the weights are computed per site, and $\pi/h$ steps off the axis for $y > r_0$, where universal weights serve (check N).
```

In Section 6.5, row 14, replace `$r > y$ | as 12 | homogeneous, $q = 0$` with `$r > y$ | as 12, and a pole of order $n - 1$ at $r = 0$ for $n \ge 2$ | homogeneous, $q = 0$`.

In the conventions after the table, after the sentence "The natural grid is the grid of its default test and its example.", add the sentence:

```markdown
Kernels 12 to 16 support Atomic grids (check N); kernels 17 and 20 do not in v1 (math item 4).
```

and after the sentence "On a Log grid the point $-y$ of kernels 17 and 20 lies at $t = s + \mathrm{i}\pi$, far from the axis.", add the sentences:

```markdown
Kernels 12 and 15 declare the zero of $2r$ at $r = 0$, as the hand-made Abel kernel of Section 5.3 does, and kernel 14 declares its pole there for $n \ge 2$. Left in $u$, the zero costs kernel 12 up to half an order near the axis of an Atomic grid, and the pole drops kernel 14's order there to about 1 (check N).
```

In Section 7, replace:

```markdown
| Atomic | $t = \ln(1 - y/r_0)$, between nodes for $y < r_0$ | per site near $r = 0$ (math item 4) |
```

with:

```markdown
| Atomic | $t = \ln(1 - y/r_0)$: between nodes for $y < r_0$, $\pi/h$ steps off the axis for $y > r_0$ | per site for $y < r_0$, one set for $y > r_0$ (check N) |
```

In Section 9.3, replace:

```markdown
| per site | non-integer gaps at a few sites (Atomic near $r = 0$) | about 2 s per site |
```

with:

```markdown
| per site | non-integer gaps (Atomic, $y < r_0$) | about 2 s per site where the gap is below 22 steps, under 0.1 s beyond (check N) |
```

and after the sentence "That is about 20 min for $n \le 128$ per pair of $\theta$ at a data point, so the engine computes those gaps in parallel (check M).", add the sentences:

```markdown
Per-site moments on Atomic grids are computed at first use. Abel-Plana is needed only where the gap $g$ from the output to $-y$ is below 22 steps, at no more than 11 outputs per grid and $\theta$. From $g = 22$ on the series in $1/g$ serves, and from $g = 64$ on the rows of kernel 13's table in $n$, interpolated in $2/g$, which do not depend on the grid. A free exponent (kernel 15) takes Abel-Plana at every site (check N).
```

- [ ] **Step 7: Commit**

```bash
cd /home/ohaas/phd/openConv
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): Atomic grids for kernels 12 to 16 (check N)"
```

### Task 7: Reach, routes and table sizes (check O, math item 5)

**Files:**
- Create: `notes/check_o.py`, `notes/out_o.txt`
- Modify: `notes/end-corrections.md` (Section 8, the weight-engine bullets on the input, the routes, the classes and the shipped tables; new Section 12.6)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 4.1, the routes; Section 6.5, the note on shipped tables; Section 9.1, the reach; Section 9.2, the routes; Section 9.3, the row of tables in $n$ and the costs; Section 9.5, the shipped tables; Section 10, step 5; Section 14, the weight-engine tests)

**Interfaces:**
- Consumes: from `mlib`: `pmap`, `s_plus`, `first_node`, `hurwitz`, `point_moments`, `moments`, `weights`, `quad_power`; from `check_j` (Task 2): `K`, `ABEL_W`, `abel_moments`, `series_coeffs`, `z_series`, `z_end`, `z_end_series`.
- Produces: `check_o.run()`.

- [ ] **Step 1: Run the check before it exists**

Run: `python3 checks.py O`
Expected: `ModuleNotFoundError: No module named 'check_o'`.

- [ ] **Step 2: Write the check**

Math item 5 asks how far from a site other points and grid ends still change its weights: the error of universal weights and of the large-$n$ series against distance, per $k$. The answer sets the reach of spec Section 9.1, the size of the tables in $n$, and whether to interpolate in $1/n$ beyond them, as openAbel does from $n = 128$ on. The check runs at 40 digits and $\theta = 0$, except in O4:

- O1 compares the large-$n$ series of check J (`series_coeffs`, `z_series`) with Abel-Plana (`abel_moments`) for openAbel's three families $K(r)\, (r^2 - y^2)^{-1/2}$, $r > y$: lin ($K = r$), plain ($K = 1$) and y2_over_r2 ($K = y^2/r^2$). At the gap $n = y/h$ the point $-y$ lies $2n$ steps from the site. `table_moments` takes the series from `NSERIES` on.
- O2 (`gap_job`) measures the change $E$ in the result when $-y$ goes into $u$, so that the site takes the universal weights of $\xi^{-1/2}$ (`universal`) instead of the family's weights at gap $n$. It uses $f = e^{-r^2}$ and $h = y/n$ with $y = 1$ and $3$, for $n \le 512$ and $k = 1$ to $19$, and compares $E$ with the family's own error (`trapezoid`, `correction`). `reach` gives the gap beyond which $E$ stays below `eps`, extrapolated beyond $n = 512$ where needed.
- O3 (`end_job`) measures the same change at a grid end $N$ steps from the site of $x^{-1/2}$. Its end moments come from check J: exact below $N = 64$ (`z_end`), and from the end series from there on (`z_end_series`).
- O4 takes the pole pair of kernel 2 (`lorentz_moments`) and compares the plain trapezoid, which leaves the pair in $u$, with the exact moments (`lorentz_error`). It also compares the closed forms with Abel-Plana, with breakpoints at the poles (`lorentz_plana`, through `mlib.moments`) and without them (`plana_bare`).
- O5 (`o5`, `row_job`, `interp_job`) interpolates the moments and weights of the three families and of the grid end in $x = 1/n$, with Lagrange polynomials of degree 3 to 9 at steps from $1/32768$ to $1/64$. They are scaled as in openAbel's large tables, so that the row $x = 0$ holds the universal weights.

Create `notes/check_o.py`:

```python
"""Check O (math item 5): reach, the error of universal weights and of the large-n series against distance."""
import mpmath as mp
from mlib import pmap, s_plus, first_node, hurwitz, point_moments, moments, weights, quad_power
from check_j import ABEL_W, K, abel_moments, series_coeffs, z_series, z_end, z_end_series

NMAX = 512
NSERIES = {'lin': 16, 'plain': 16, 'y2_over_r2': 24}   # Abel-Plana below, the large-n series from here on (O1)
O1_NS = list(range(1, 16)) + [16, 20, 24, 32, 40]
NEND = 64                                       # O3: the exact end moments below, the end series from here on
SER_NS = (4, 8, 12, 16, 24, 32, 64, 128)        # O3: the end series error shown at these N
YS = (mp.mpf(1), mp.mpf(3))
EPS = (mp.mpf(10)**-8, mp.mpf(10)**-12, mp.mpf(10)**-16)
SHOWN = (8, 16, 32, 64, 128, 256, 512)
FLOOR = mp.mpf(10)**-38                         # the 40-digit floor of the differences
X = 65536                                       # O5 rows at x = 1/n = i/X; openAbel's large tables: even i <= 512
IA, IB = 512, 2048                              # O5 test points: x <= IA/X (n >= 128), IA/X < x <= IB/X (32 <= n < 128)
IEND = 2560                                     # O5 grid end rows: x <= IEND/X, where the end series holds (N >= 23)
# w = xi^(-1/2) c(xi) at gap n = y/h; the kernel K(r) (r^2 - y^2)^(-1/2) in r is h^p w
SMOOTH = {'lin': lambda n: (lambda x: (n + x)/mp.sqrt(x + 2*n)),
          'plain': lambda n: (lambda x: 1/mp.sqrt(x + 2*n)),
          'y2_over_r2': lambda n: (lambda x: n**2/((n + x)**2*mp.sqrt(x + 2*n)))}
P = {'lin': 0, 'plain': -1, 'y2_over_r2': -1}
SCALE = {'lin': lambda n: mp.sqrt(2/n), 'plain': lambda n: mp.sqrt(2*n), 'y2_over_r2': lambda n: mp.sqrt(2*n)}
KERNEL = {'lin': lambda y, r: r, 'plain': lambda y, r: 1, 'y2_over_r2': lambda y, r: y**2/r**2}
NAME = {'lin': 'r', 'plain': '1', 'y2_over_r2': 'y^2/r^2'}
RESULT = {'lin': lambda y: mp.sqrt(mp.pi)/2*mp.exp(-y**2),     # of f = e^(-r^2)
          'plain': lambda y: mp.exp(-y**2/2)*mp.besselk(0, y**2/2)/2,
          'y2_over_r2': lambda y: y**2*mp.exp(-y**2)*mp.quad(lambda u: mp.exp(-u**2)/(y**2 + u**2)**1.5, [0, mp.inf])}
_RES, _DU, _ROWS = {}, {}, {}


def result(fam, y):
    if (fam, y) not in _RES:
        _RES[(fam, y)] = RESULT[fam](y)
    return _RES[(fam, y)]


def universal(k, side):
    """Universal weights, one-sided: xi^(-1/2) on the right with S+ (the Abel site), or the regular grid end on the
    left with the stencil 1 - k..0."""
    if (k, side) not in _DU:
        if side > 0:
            _DU[(k, side)] = weights(point_moments(-0.5, 0, k, sides=(1,)), s_plus(k))
        else:
            _DU[(k, side)] = weights(point_moments(0, 0, k, sides=(-1,)), list(range(1 - k, 1)))
    return _DU[(k, side)]


def table_moments(fam, n):
    """Z_m, m < 19, of an Abel family at gap n (the point -y 2n steps from the site), theta = 0."""
    if n < NSERIES[fam]:
        return abel_moments((fam, 2*n))
    c = series_coeffs(fam, mp.mpf(n))
    return [z_series(c, m) for m in range(K)]


def correction(fam, d, st, y, n):
    """h^(1 + p) sum_j d_j f(y + j h), h = y/n, f = e^(-r^2)."""
    h = y/n
    return h**(1 + P[fam])*mp.fsum(a*mp.exp(-(y + j*h)**2) for a, j in zip(d, st))


def trapezoid(fam, y, n):
    """h sum_{j >= 1} K(r_j) f(r_j) (r_j^2 - y^2)^(-1/2), h = y/n, r_j = y + j h up to 12."""
    h = y/n
    r = [y + j*h for j in range(1, int((12 - y)/h) + 1)]
    return h*mp.fsum(KERNEL[fam](y, x)*mp.exp(-x**2)/mp.sqrt(x**2 - y**2) for x in r)


def gap_job(args):
    """({k: [E at each y]}, {k: [the table rule's own error at each y]} at the shown n) of an Abel family at gap n."""
    fam, n, Z = args
    Z, c = Z or table_moments(fam, n), SMOOTH[fam](mp.mpf(n))
    T = [trapezoid(fam, y, n) for y in YS] if n in SHOWN else None
    E, own = {}, {}
    for k in range(1, K + 1):
        st = s_plus(k)
        if -st[0] >= n:   # the stencil would leave r > 0
            continue
        d = weights(Z, st)
        # universal weights with c in u against the table weights: the results differ by h^(1 + p) sum_j e_j f(r_j)
        e = [a*c(j) - b for a, b, j in zip(universal(k, 1), d, st)]
        E[k] = [abs(correction(fam, e, st, y, n))/result(fam, y) for y in YS]
        if T is not None:
            own[k] = [abs(t + correction(fam, d, st, y, n) - result(fam, y))/result(fam, y) for t, y in zip(T, YS)]
    return E, own


def end_result():
    """int_1^2 (r - 1)^(-1/2) e^(-(r - 1)^2) dr = gamma(1/4, 1)/2."""
    return mp.gammainc(mp.mpf(1)/4, 0, 1)/2


def end_job(N):
    """{k: E} at a grid end N steps from the site of x^(-1/2): the end weights of w = (N + xi)^(-1/2) (xi outward
    from the end, one-sided stencil 1 - k..0) against the regular end weights with w in u. Site y = 1, end r = 2,
    h = 1/N, f = e^(-(r - 1)^2); E = h^(1/2) |sum_j e_j f_j| relative to the integral over [1, 2]."""
    Z = [z_end(m, N) for m in range(K)] if N < NEND else [z_end_series(m, N)/mp.sqrt(N) for m in range(K)]
    h = 1/mp.mpf(N)
    out = {}
    for k in range(1, min(N, K) + 1):
        st = list(range(1 - k, 1))
        e = [a/mp.sqrt(N + j) - b for a, b, j in zip(universal(k, -1), weights(Z, st), st)]
        out[k] = abs(mp.sqrt(h)*mp.fsum(a*mp.exp(-(1 + j*h)**2) for a, j in zip(e, st)))/end_result()
    return out


def lorentz_moments(lam, theta):
    """Z_m, m < 19, of w = 1/(xi^2 + lam^2) on both sides: Zp_0(a) = Im psi(a + i lam)/lam - pi/(2 lam),
    Zp_1(a) = log lam - Re psi(a + i lam), Zp_m = zeta(2 - m, a) - lam^2 Zp_(m-2); Z_m = Zp_m(a+) + (-1)^m Zp_m(a-),
    plus w(0) = 1/lam^2 at m = 0 when a node sits on the site (theta = 0)."""
    with mp.workdps(90):   # the two sides cancel to about e^(-2 pi lam) lam^m
        lam = mp.mpf(lam)
        Z = [mp.mpf(0)]*K
        for side in (1, -1):
            a = first_node(theta, side)
            psi = mp.digamma(a + 1j*lam)
            Zp = [mp.im(psi)/lam - mp.pi/(2*lam), mp.log(lam) - mp.re(psi)]
            for m in range(2, K):
                Zp.append(hurwitz(2 - m, a) - lam**2*Zp[m - 2])
            Z = [z + side**m*zp for m, (z, zp) in enumerate(zip(Z, Zp))]
        if theta == 0:
            Z[0] += 1/lam**2
    return Z


def plana_bare(F, a):
    """mlib.plana for alpha = 0 without its breakpoints, to show what they bring near complex poles."""
    a = mp.mpf(a)
    tail = mp.quad(lambda t: mp.im(F(a + 1j*t))/mp.expm1(2*mp.pi*t), [0, mp.inf])
    return F(a)/2 - 2*tail - mp.quad(F, [0, a])


def lorentz_plana(args):
    """Z_m of the Lorentzian by Abel-Plana: mlib.moments, with breakpoints at the poles, or without them."""
    lam, theta, bp = args
    if bp:
        return moments(lambda x: 1/(x**2 + lam**2), theta, K, sing=(1j*lam, -1j*lam),
                       node0=1/lam**2 if theta == 0 else 0)
    Z = [sum(plana_bare(lambda x, s=side: (s*x)**m/((s*x)**2 + lam**2), first_node(theta, side))
             for side in (1, -1)) for m in range(K)]
    if theta == 0:
        Z[0] += 1/lam**2
    return Z


def lorentz_error(lam, theta):
    """Relative error of the plain trapezoid on constant data: |Z_0| lam/pi."""
    return abs(lorentz_moments(lam, theta)[0])*lam/mp.pi


def row_job(args):
    """Scaled moments and weights (k = 1..19) at x = 1/n = i/X, as in openAbel's large tables: an Abel family at gap
    n, lin times sqrt(2/n) and the others times sqrt(2n), or the grid end of O3 at N = n, times sqrt(N). All of them
    are the universal ones at x = 0."""
    fam, i = args
    end = fam == 'end'
    if i == 0:
        Z = point_moments(0, 0, K, sides=(-1,)) if end else point_moments(-0.5, 0, K, sides=(1,))
    elif end:
        Z = [z_end_series(m, mp.mpf(X)/i) for m in range(K)]
    else:
        n = mp.mpf(X)/i
        Z = [z*SCALE[fam](n) for z in table_moments(fam, n)]
    return Z, {k: weights(Z, list(range(1 - k, 1)) if end else s_plus(k)) for k in range(1, K + 1)}


def interp_job(args):
    """Largest rel diff of the moments over m, and per k of the weights relative to the largest weight, interpolated
    in x with degree p from the rows at the multiples of D (p + 1 rows, centered) to the other rows lo < i <= hi."""
    D, p, lo, hi = args
    top = 0
    while D*(top + 1) in _ROWS:
        top += 1
    dz, dd = mp.mpf(0), [mp.mpf(0)]*K
    for i in sorted(_ROWS):
        if not lo < i <= hi or i % D == 0:
            continue
        start = min(max(i//D - (p - 1)//2, 0), top - p)
        nodes = [D*(start + l) for l in range(p + 1)]
        L = [mp.fprod(mp.mpf(i - b)/(a - b) for b in nodes if b != a) for a in nodes]
        Z, W = _ROWS[i]
        dz = max([dz] + [abs(mp.fsum(l*_ROWS[a][0][m] for l, a in zip(L, nodes)) - Z[m])/abs(Z[m]) for m in range(K)])
        for k in range(1, K + 1):
            err = max(abs(mp.fsum(l*_ROWS[a][1][k][j] for l, a in zip(L, nodes)) - W[k][j]) for j in range(k))
            dd[k - 1] = max(dd[k - 1], err/max(abs(w) for w in W[k]))
    return dz, dd


def reach(E, eps, extrapolate=True):
    """The smallest computed n with E < eps at every computed n' >= n; beyond the last n, extrapolated with the slope
    of the last octave (marked ~)."""
    ns = sorted(E)
    bad = [n for n in ns if E[n] >= eps]
    if not bad:
        return '%d' % ns[0]
    if bad[-1] < ns[-1]:
        return '%d' % ns[ns.index(bad[-1]) + 1]
    q = mp.log(E[ns[-1]//2]/E[ns[-1]])/mp.log(2) if extrapolate else 0
    return '~%.0e' % (ns[-1]*(E[ns[-1]]/eps)**(1/q)) if q > 0 else '>%d' % ns[-1]


def fmt(x):
    return '%.0e' % x if x >= FLOOR else '<1e-38'


def run():
    print('O. Item 5: reach, universal weights against exact ones as the distance grows, per k; theta = 0')
    print('   references against quadrature at y = 1 and 3, f = e^(-r^2), kernel K(r) (r^2 - y^2)^(-1/2):')
    for fam in ABEL_W:
        d = max(abs(result(fam, y) - quad_power(lambda x: KERNEL[fam](y, y + x)*mp.exp(-(y + x)**2)/mp.sqrt(x + 2*y),
                                                -0.5))/result(fam, y) for y in YS)
        print('      %-10s K = %-8s max rel diff %.0e' % (fam, NAME[fam], d))
    d = abs(end_result() - quad_power(lambda x: mp.exp(-x**2) if x < 1 else 0, -0.5))/end_result()
    print('      grid end test: int_1^2 (r - 1)^(-1/2) e^(-(r - 1)^2) dr = gamma(1/4, 1)/2, rel diff %.0e' % d)

    small = [(fam, n) for fam in ABEL_W for n in O1_NS]
    plana = dict(zip(small, pmap(abel_moments, [(fam, 2*n) for fam, n in small])))
    print('   O1 the large-n series (check J) against Abel-Plana at gap n (the point -y 2n steps from the site):')
    print('      max rel diff over m < 19 (at m), and at m = 0; e^(-4 pi n) for comparison')
    print('       n   ' + ''.join('%-24s' % fam for fam in ABEL_W) + 'e^(-4 pi n)')
    worst = {fam: {} for fam in ABEL_W}
    for n in O1_NS:
        cells = []
        for fam in ABEL_W:
            c = series_coeffs(fam, mp.mpf(n))
            d = [abs(z_series(c, m) - z)/abs(z) for m, z in enumerate(plana[(fam, n)])]
            m = max(range(K), key=lambda i: d[i])
            worst[fam][n] = d[m]
            cells.append('%.0e (%2d) %.0e' % (d[m], m, d[0]))
        print('      %2d   %s%.0e' % (n, ''.join('%-24s' % x for x in cells), mp.exp(-4*mp.pi*n)))
    print('      every m < 19 below 1e-16 from n = %s, below 1e-38 from n = %s (lin, plain, y2_over_r2)'
          % (', '.join(reach(worst[f], EPS[-1], False) for f in ABEL_W),
             ', '.join(reach(worst[f], FLOOR, False) for f in ABEL_W)))

    keys = [(fam, n) for fam in ABEL_W for n in range(1, NMAX + 1)]
    out = dict(zip(keys, pmap(gap_job, [(fam, n, plana.get((fam, n)) if n < NSERIES[fam] else None)
                                        for fam, n in keys])))
    print('   O2 Abel families at gap n = y/h, S+: E = |result with universal weights - result with the table weights|')
    print('      / result, f = e^(-r^2), h = y/n. E is the change a user sees when the point -y goes into u (a bound')
    print('      on the monomials overstates it, since xi^m enters with h^m); own: the table rule\'s own error')
    print('      lin, E at y = 1, n = ' + ' '.join('%-6d' % n for n in SHOWN) + ' slope  E/own at n = 64    512')
    print('                                                                                     y = 1, 3   1, 3')
    for k in range(1, K + 1):
        E = {n: out[('lin', n)][0][k][0] for n in range(1, NMAX + 1) if k in out[('lin', n)][0]}
        slope = '%.2f' % (mp.log(E[256]/E[512])/mp.log(2)) if E[512] > FLOOR else '-'
        ratio = ['%.2g' % (out[('lin', n)][0][k][i]/out[('lin', n)][1][k][i]) if out[('lin', n)][1][k][i] > FLOOR
                 else '-' for n in (64, 512) for i in range(len(YS))]
        print('      k = %2d               %s  %5s  %-4s %-5s %-4s %s'
              % (k, ' '.join('%-6s' % (fmt(E[n]) if n in E else '-') for n in SHOWN), slope, *ratio))
    print('      R(eps): the gap beyond which E < eps (~: extrapolated with the slope over n = 256..512)')
    print('               lin, y = 1           y = 3    plain, y = 1, 3      y2_over_r2, y = 1, 3')
    print('               1e-8  1e-12  1e-16   1e-16    1e-16                1e-16')
    for k in range(1, K + 1):
        E = {fam: [{n: out[(fam, n)][0][k][i] for n in range(1, NMAX + 1) if k in out[(fam, n)][0]}
                   for i in range(len(YS))] for fam in ABEL_W}
        R = [reach(E['lin'][0], eps) for eps in EPS] + [reach(E['lin'][1], EPS[-1])] + \
            [reach(E[fam][i], EPS[-1]) for fam in ('plain', 'y2_over_r2') for i in range(len(YS))]
        print('      k = %2d   %-5s %-6s %-7s %-8s %-6s %-13s %-6s %s' % (k, *R))

    E_end = dict(zip(range(2, NMAX + 1), pmap(end_job, range(2, NMAX + 1))))
    ser = {N: max(abs(z_end(m, N) - z_end_series(m, N)/mp.sqrt(N))/abs(z_end(m, N)) for m in range(K))
           for N in list(range(2, NEND + 1)) + [128]}
    print('   O3 grid end N steps from the site of x^(-1/2): E = |result with the end weights of (N + xi)^(-1/2)')
    print('      - result with the regular end weights and (N + xi)^(-1/2) in u| / result, f = e^(-(r - 1)^2), site')
    print('      r = 1, end r = 2, h = 1/N, one-sided stencils, k <= N; exact end moments below N = %d, the end'
          % NEND)
    print('      series (check J) from there on. The series against the exact moments, max rel diff over m < 19:')
    print('      at N = %s: %s' % (', '.join('%d' % N for N in SER_NS), ', '.join('%.0e' % ser[N] for N in SER_NS)))
    print('      below 1e-16 from N = %s, below 1e-38 from N = %s'
          % (reach(ser, EPS[-1], False), reach(ser, FLOOR, False)))
    print('               E at N = ' + ' '.join('%-6d' % n for n in SHOWN) + ' slope  R: 1e-8  1e-12  1e-16')
    for k in range(1, K + 1):
        E = {N: E_end[N][k] for N in E_end if k in E_end[N]}
        slope = '%.2f' % (mp.log(E[256]/E[512])/mp.log(2)) if E[512] > FLOOR else '-'
        print('      k = %2d          %s  %5s     %-5s %-6s %s'
              % (k, ' '.join('%-6s' % (fmt(E[n]) if n in E else '-') for n in SHOWN), slope,
                 *[reach(E, eps) for eps in EPS]))

    lams = [mp.mpf(1)/2, 1, 2, 3, 4, 5]
    cases = [(mp.mpf(lam), th, bp) for bp in (True, False) for lam in lams for th in (0, mp.mpf(1)/2)]
    diff = {}
    for (lam, th, bp), Zp in zip(cases, pmap(lorentz_plana, cases)):
        d = max(abs(a - b)/max(1, abs(b)) for a, b in zip(lorentz_moments(lam, th), Zp))
        diff[(lam, bp)] = max(diff.get((lam, bp), 0), d)
    ident = max(abs(Z[m] - ((-lam**2)**(m//2)*Z[0] if m % 2 == 0 else 0))/(lam**m*abs(Z[0]))
                for lam in range(1, 9) for th in (0, mp.mpf(1)/2) for Z in [lorentz_moments(lam, th)] for m in range(K))
    print('   O4 Lorentzian pair 1/(xi^2 + lam^2), poles lam steps off the axis, both sides: the plain trapezoid')
    print('      (universal: no correction, the kernel in u) against the exact moments. Closed forms against')
    print('      Abel-Plana, max diff over m < 19 and theta = 0, 1/2 (relative where |Z_m| > 1), lam = %s:'
          % ', '.join(mp.nstr(lam, 1) for lam in lams))
    for bp, name in ((True, 'mlib.moments'), (False, 'without breakpoints')):
        print('         %-22s %s' % (name, ' '.join('%.0e' % diff[(mp.mpf(lam), bp)] for lam in lams)))
    print('      Z_m = (-lam^2)^(m/2) Z_0 for even m and 0 for odd m (rel diff %.0e, lam = 1..8), so the error' % ident)
    print('      on data u analytic in |xi| <= lam is Z_0 Re u(i lam); relative error on constant data |Z_0| lam/pi:')
    print('      lam   theta = 0   theta = 1/2   2 e^(-2 pi lam)')
    for lam in range(1, 9):
        print('      %3d   %.2e    %.2e      %.2e' % (lam, lorentz_error(lam, 0), lorentz_error(lam, mp.mpf(1)/2),
                                                     2*mp.exp(-2*mp.pi*lam)))
    for th in (0, mp.mpf(1)/2):
        R = [mp.findroot(lambda l: mp.log(lorentz_error(l, th)/eps), mp.log(2/eps)/(2*mp.pi)) for eps in EPS]
        print('      R at theta = %-3s for 1e-8, 1e-12, 1e-16: lam = %.2f, %.2f, %.2f' % (mp.nstr(th, 1), *R))

    o5()


def o5(fams=('lin', 'plain', 'y2_over_r2', 'end')):
    """O5: interpolation of the scaled moments and weights in x = 1/n."""
    idx = sorted(set(range(0, 2*IA + 1, 2)) | set(range(1, IA, 2)) | set(range(2*IA + 16, IB + 513, 16)) |
                 set(range(2*IA + 8, IB, 16)) | set(range(0, IB + 5*256 + 1, 256)) | set(range(0, 9*1024 + 1, 1024)))
    print('   O5 interpolation in x = 1/n of the scaled moments and weights (lin d sqrt(2/n), plain and y2_over_r2')
    print('      d sqrt(2n), the grid end of O3 d sqrt(N), as in openAbel\'s large tables; the row x = 0 holds the')
    print('      universal ones): Lagrange of degree p on p + 1 centered rows with step 1/32768 (openAbel) to 1/64, at')
    print('      the points between rows; %d rows, from the series for n >= 16 (24 for y2_over_r2) and from Abel-Plana'
          % len(idx))
    print('      below, and for the grid end the %d rows with N >= %.1f, from the end series. Each cell: max rel diff'
          % (len([i for i in idx if i <= IEND]), mp.mpf(X)/IEND))
    print('      of the moments over m < 19, of the weights over k = 1..19 relative to the largest weight, and the k')
    print('      where the latter is largest. The weights are linear in the moments with coefficients that do not')
    print('      depend on x, so weights solved from interpolated moments have the same error')
    for fam in fams:
        rows = [i for i in idx if fam != 'end' or i <= IEND]
        _ROWS.clear()
        _ROWS.update(zip(rows, pmap(row_job, [(fam, i) for i in rows])))
        jobs = [(D, p, lo, hi) for D in (2, 16, 64, 256, 1024) for lo, hi in ((0, IA), (IA, IB))
                for p in (3, 5, 7, 9) if (D > 2 or lo == 0) and (fam != 'end' or D <= 64)]
        res = dict(zip(jobs, pmap(interp_job, jobs)))
        print(('      %-6s step     n            ' % fam + ''.join('p = %-17d' % p for p in (3, 5, 7, 9))).rstrip())
        for D, lo, hi in sorted(set(j[:1] + j[2:] for j in jobs)):
            cells = []
            for p in (3, 5, 7, 9):
                dz, dd = res[(D, p, lo, hi)]
                k = max(range(K), key=lambda i: dd[i])
                cells.append('%.0e %.0e (%2d)    ' % (dz, dd[k], k + 1))
            n = '>= %d' % (X//IA) if lo == 0 else '%d..%d' % (X//IB, X//IA - 1)
            print(('             1/%-6d %-12s %s' % (X//D, n, ''.join(cells))).rstrip())
```

- [ ] **Step 3: Run it**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py O > out_o.txt 2>&1; cat out_o.txt`
Expected, in about 3 minutes:

```text
O. Item 5: reach, universal weights against exact ones as the distance grows, per k; theta = 0
   references against quadrature at y = 1 and 3, f = e^(-r^2), kernel K(r) (r^2 - y^2)^(-1/2):
      lin        K = r        max rel diff 1e-41
      plain      K = 1        max rel diff 0e+00
      y2_over_r2 K = y^2/r^2  max rel diff 0e+00
      grid end test: int_1^2 (r - 1)^(-1/2) e^(-(r - 1)^2) dr = gamma(1/4, 1)/2, rel diff 0e+00
   O1 the large-n series (check J) against Abel-Plana at gap n (the point -y 2n steps from the site):
      max rel diff over m < 19 (at m), and at m = 0; e^(-4 pi n) for comparison
       n   lin                     plain                   y2_over_r2              e^(-4 pi n)
       1   4e+06 (18) 5e-07        4e+05 (18) 5e-07        3e+15 (18) 2e-02        3e-06
       2   5e-01 (18) 2e-14        1e-01 (18) 2e-14        1e+09 (18) 2e-06        1e-11
       3   5e-04 (18) 1e-20        2e-04 (18) 2e-20        5e+04 (18) 3e-09        4e-17
       4   2e-07 (18) 1e-23        9e-08 (18) 1e-23        6e+01 (18) 3e-12        1e-22
       5   2e-13 (18) 4e-29        1e-12 (16) 4e-29        3e-01 (18) 2e-15        5e-28
       6   6e-18 (18) 4e-37        4e-18 (18) 5e-37        2e-03 (18) 2e-15        2e-33
       7   1e-19 (18) 2e-41        6e-20 (18) 0e+00        7e-05 (13) 5e-18        6e-39
       8   3e-24 (18) 2e-41        2e-24 (18) 5e-41        3e-04 (17) 1e-20        2e-44
       9   3e-31 (18) 1e-40        2e-31 (18) 0e+00        2e-06 (17) 2e-25        8e-50
      10   2e-36 (18) 3e-41        1e-36 (18) 4e-41        2e-08 (17) 2e-28        3e-55
      11   3e-38 (18) 5e-41        3e-38 (18) 4e-41        7e-13 (17) 3e-31        9e-61
      12   2e-39 ( 7) 1e-41        1e-39 ( 7) 2e-41        3e-15 (18) 1e-34        3e-66
      13   2e-39 ( 9) 0e+00        1e-39 ( 8) 6e-41        7e-18 (18) 4e-34        1e-71
      14   2e-39 ( 9) 5e-41        9e-40 ( 9) 0e+00        8e-17 (18) 8e-37        4e-77
      15   4e-39 ( 7) 0e+00        3e-39 ( 5) 0e+00        6e-19 (18) 2e-39        1e-82
      16   1e-39 ( 6) 4e-41        1e-39 ( 6) 9e-41        4e-21 (18) 2e-41        5e-88
      20   1e-39 ( 8) 4e-41        1e-39 ( 5) 4e-41        9e-31 (17) 5e-41        7e-110
      24   1e-39 ( 6) 2e-41        1e-39 ( 4) 0e+00        2e-39 ( 7) 3e-41        1e-131
      32   2e-39 ( 6) 2e-41        2e-39 ( 5) 0e+00        2e-39 ( 6) 2e-41        2e-175
      40   2e-39 ( 7) 4e-41        2e-39 ( 6) 0e+00        1e-39 ( 6) 0e+00        5e-219
      every m < 19 below 1e-16 from n = 6, 6, 13, below 1e-38 from n = 12, 12, 24 (lin, plain, y2_over_r2)
   O2 Abel families at gap n = y/h, S+: E = |result with universal weights - result with the table weights|
      / result, f = e^(-r^2), h = y/n. E is the change a user sees when the point -y goes into u (a bound
      on the monomials overstates it, since xi^m enters with h^m); own: the table rule's own error
      lin, E at y = 1, n = 8      16     32     64     128    256    512    slope  E/own at n = 64    512
                                                                                     y = 1, 3   1, 3
      k =  1               5e-03  2e-03  7e-04  2e-04  9e-05  3e-05  1e-05    1.50  0.37 0.042 0.37 0.042
      k =  2               1e-03  2e-04  4e-05  7e-06  1e-06  2e-07  4e-08    2.50  1.6  0.086 1.7  0.089
      k =  3               1e-04  1e-05  1e-06  9e-08  8e-09  7e-10  6e-11    3.50  1.7  0.15  1.7  0.15
      k =  4               2e-06  2e-07  9e-09  5e-10  2e-11  1e-12  4e-14    4.48  0.23 0.21  0.25 0.21
      k =  5               5e-06  1e-07  2e-09  5e-11  1e-12  2e-14  5e-16    5.50  9.2  0.31  9.3  0.3
      k =  6               5e-07  6e-09  6e-11  6e-13  7e-15  8e-17  8e-19    6.51  0.71 0.43  0.68 0.44
      k =  7               1e-07  8e-10  5e-12  3e-14  1e-16  8e-19  4e-21    7.50  1.5  0.72  1.5  0.72
      k =  8               4e-08  1e-10  4e-13  1e-15  3e-18  7e-21  2e-23    8.50  2.3  2.1   2.2  2.5
      k =  9               3e-09  4e-12  5e-15  7e-18  1e-20  1e-23  2e-26    9.50  0.35 0.35  0.35 0.36
      k = 10               3e-09  2e-12  2e-15  1e-18  8e-22  5e-25  4e-28   10.50  12   0.25  9.7  0.28
      k = 11               2e-10  8e-14  3e-17  1e-20  3e-24  1e-27  4e-31   11.50  0.39 0.89  0.39 0.87
      k = 12               2e-10  4e-14  7e-18  1e-21  2e-25  4e-29  7e-33   12.49  5    42    5.7  8.2
      k = 13               4e-11  5e-15  4e-19  4e-23  3e-27  3e-31  2e-35   13.50  1.2  0.056 1.2  0.078
      k = 14               9e-12  6e-16  3e-20  1e-24  6e-29  3e-33  1e-37   14.49  1.6  0.55  1.7  0.59
      k = 15               6e-12  2e-16  4e-21  8e-26  2e-30  4e-35  <1e-38      -  2.2  5.9   -    4.8
      k = 16               2e-13  6e-18  9e-23  1e-27  1e-32  1e-37  <1e-38      -  0.56 0.46  -    0.38
      k = 17               -      6e-18  3e-23  2e-28  1e-33  <1e-38 <1e-38      -  4.9  0.54  -    0.51
      k = 18               -      3e-19  6e-25  1e-30  3e-36  <1e-38 <1e-38      -  0.32 2.9   -    3.7
      k = 19               -      2e-19  2e-25  3e-31  5e-37  <1e-38 <1e-38      -  26   0.39  -    0.46
      R(eps): the gap beyond which E < eps (~: extrapolated with the slope over n = 256..512)
               lin, y = 1           y = 3    plain, y = 1, 3      y2_over_r2, y = 1, 3
               1e-8  1e-12  1e-16   1e-16    1e-16                1e-16
      k =  1   ~5e+04 ~2e+07 ~1e+10  ~2e+10   ~6e+09 ~1e+10        ~3e+10 ~5e+10
      k =  2   ~9e+02 ~4e+04 ~1e+06  ~6e+06   ~1e+06 ~4e+06        ~3e+06 ~9e+06
      k =  3   121   ~2e+03 ~2e+04  ~1e+05   ~2e+04 ~9e+04        ~5e+04 ~2e+05
      k =  4   32    255    ~2e+03  ~2e+04   ~1e+03 ~1e+04        ~6e+03 ~2e+04
      k =  5   25    131    ~7e+02  ~4e+03   ~6e+02 ~3e+03        ~1e+03 ~5e+03
      k =  6   15    60     246     ~1e+03   226    ~1e+03        ~6e+02 ~2e+03
      k =  7   12    40     134     ~7e+02   112    ~6e+02        287    ~9e+02
      k =  8   10    29     84      393      76     353           175    ~5e+02
      k =  9   8     19     49      228      42     211           120    326
      k = 10   8     18     42      166      38     147           89     220
      k = 11   6     13     29      135      29     124           71     154
      k = 12   6     13     26      106      24     98            58     106
      k = 13   7     11     22      73       21     73            50     86
      k = 14   7     10     19      73       16     67            43     69
      k = 15   8     10     17      64       16     61            39     70
      k = 16   8     8      14      54       13     52            36     63
      k = 17   9     9      14      50       13     47            33     56
      k = 18   9     9      12      46       12     44            31     49
      k = 19   10    10     12      40       10     39            30     44
   O3 grid end N steps from the site of x^(-1/2): E = |result with the end weights of (N + xi)^(-1/2)
      - result with the regular end weights and (N + xi)^(-1/2) in u| / result, f = e^(-(r - 1)^2), site
      r = 1, end r = 2, h = 1/N, one-sided stencils, k <= N; exact end moments below N = 64, the end
      series (check J) from there on. The series against the exact moments, max rel diff over m < 19:
      at N = 4, 8, 12, 16, 24, 32, 64, 128: 2e+00, 5e-07, 1e-14, 3e-23, 7e-41, 9e-41, 5e-41, 7e-41
      below 1e-16 from N = 13, below 1e-38 from N = 23
               E at N = 8      16     32     64     128    256    512    slope  R: 1e-8  1e-12  1e-16
      k =  1          1e-04  4e-05  9e-06  2e-06  6e-07  1e-07  3e-08    2.00     ~1e+03 ~1e+05 ~1e+07
      k =  2          6e-05  7e-06  8e-07  1e-07  1e-08  1e-09  2e-10    3.00     137   ~3e+03 ~6e+04
      k =  3          2e-05  9e-07  5e-08  3e-09  2e-10  1e-11  8e-13    4.01     49    483    ~5e+03
      k =  4          5e-06  1e-07  3e-09  9e-11  3e-12  8e-14  3e-15    5.01     26    157    ~1e+03
      k =  5          3e-06  2e-08  2e-10  3e-12  4e-14  6e-16  9e-18    6.03     18    76     345
      k =  6          6e-06  1e-08  4e-11  2e-13  2e-15  1e-17  9e-20    7.06     17    53     190
      k =  7          1e-05  6e-09  1e-11  3e-14  1e-16  3e-19  1e-21    8.06     16    43     128
      k =  8          8e-05  4e-09  3e-12  3e-15  5e-18  9e-21  2e-23    9.07     15    36     94
      k =  9          -      4e-09  8e-13  4e-16  3e-19  3e-22  2e-25   10.10     15    32     74
      k = 10          -      4e-09  3e-13  6e-17  2e-20  8e-24  4e-27   11.13     16    29     62
      k = 11          -      6e-09  1e-13  1e-17  2e-21  3e-25  7e-29   12.15     16    28     54
      k = 12          -      1e-08  6e-14  2e-18  1e-22  1e-26  1e-30   13.18     17    27     49
      k = 13          -      3e-08  3e-14  4e-19  1e-23  6e-28  3e-32   14.22     17    27     46
      k = 14          -      1e-07  2e-14  1e-19  1e-24  3e-29  8e-34   15.26     18    27     43
      k = 15          -      8e-07  1e-14  3e-20  2e-25  2e-30  2e-35   16.30     19    27     42
      k = 16          -      1e-05  1e-14  8e-21  2e-26  1e-31  6e-37   17.34     20    27     40
      k = 17          -      -      1e-14  3e-21  3e-27  6e-33  2e-38   18.39     20    27     40
      k = 18          -      -      1e-14  9e-22  4e-28  4e-34  <1e-38      -     21    28     39
      k = 19          -      -      1e-14  3e-22  7e-29  3e-35  <1e-38      -     22    28     39
   O4 Lorentzian pair 1/(xi^2 + lam^2), poles lam steps off the axis, both sides: the plain trapezoid
      (universal: no correction, the kernel in u) against the exact moments. Closed forms against
      Abel-Plana, max diff over m < 19 and theta = 0, 1/2 (relative where |Z_m| > 1), lam = 0.5, 1, 2, 3, 4, 5:
         mlib.moments           2e-39 2e-42 2e-39 5e-40 9e-42 2e-42
         without breakpoints    2e-39 2e-42 2e-42 5e-35 1e-26 4e-21
      Z_m = (-lam^2)^(m/2) Z_0 for even m and 0 for odd m (rel diff 1e-41, lam = 1..8), so the error
      on data u analytic in |xi| <= lam is Z_0 Re u(i lam); relative error on constant data |Z_0| lam/pi:
      lam   theta = 0   theta = 1/2   2 e^(-2 pi lam)
        1   3.74e-03    3.73e-03      3.73e-03
        2   6.97e-06    6.97e-06      6.97e-06
        3   1.30e-08    1.30e-08      1.30e-08
        4   2.43e-11    2.43e-11      2.43e-11
        5   4.54e-14    4.54e-14      4.54e-14
        6   8.48e-17    8.48e-17      8.48e-17
        7   1.58e-19    1.58e-19      1.58e-19
        8   2.96e-22    2.96e-22      2.96e-22
      R at theta = 0   for 1e-8, 1e-12, 1e-16: lam = 3.04, 4.51, 5.97
      R at theta = 0.5 for 1e-8, 1e-12, 1e-16: lam = 3.04, 4.51, 5.97
   O5 interpolation in x = 1/n of the scaled moments and weights (lin d sqrt(2/n), plain and y2_over_r2
      d sqrt(2n), the grid end of O3 d sqrt(N), as in openAbel's large tables; the row x = 0 holds the
      universal ones): Lagrange of degree p on p + 1 centered rows with step 1/32768 (openAbel) to 1/64, at
      the points between rows; 938 rows, from the series for n >= 16 (24 for y2_over_r2) and from Abel-Plana
      below, and for the grid end the 929 rows with N >= 25.6, from the end series. Each cell: max rel diff
      of the moments over m < 19, of the weights over k = 1..19 relative to the largest weight, and the k
      where the latter is largest. The weights are linear in the moments with coefficients that do not
      depend on x, so weights solved from interpolated moments have the same error
      lin    step     n            p = 3                p = 5                p = 7                p = 9
             1/32768  >= 128       2e-18 2e-22 (18)    7e-26 6e-31 (18)    7e-33 1e-38 (18)    2e-39 7e-40 (16)
             1/4096   >= 128       8e-15 7e-19 (18)    2e-20 2e-25 (18)    2e-25 3e-31 (18)    3e-30 1e-36 (18)
             1/4096   32..127      6e-15 4e-19 (18)    6e-21 4e-26 (18)    1e-26 2e-32 (18)    7e-32 3e-38 (18)
             1/1024   >= 128       2e-12 2e-16 (18)    9e-17 8e-22 (18)    1e-20 2e-26 (18)    3e-24 1e-30 (18)
             1/1024   32..127      1e-12 1e-16 (18)    2e-17 2e-22 (18)    1e-21 1e-27 (18)    8e-26 3e-32 (18)
             1/256    >= 128       5e-10 5e-14 (18)    4e-13 3e-18 (18)    8e-16 1e-21 (18)    3e-18 1e-24 (18)
             1/256    32..127      4e-10 3e-14 (18)    1e-13 7e-19 (18)    7e-17 1e-22 (18)    2e-19 6e-26 (18)
             1/64     >= 128       2e-07 1e-11 (18)    2e-09 1e-14 (18)    6e-11 8e-17 (18)    3e-12 1e-18 (19)
             1/64     32..127      1e-07 1e-11 (18)    2e-09 1e-14 (18)    5e-11 7e-17 (18)    2e-12 1e-18 (19)
      plain  step     n            p = 3                p = 5                p = 7                p = 9
             1/32768  >= 128       1e-18 1e-22 (18)    6e-26 5e-31 (18)    7e-33 1e-38 (18)    1e-39 9e-40 (16)
             1/4096   >= 128       6e-15 6e-19 (18)    2e-20 2e-25 (18)    1e-25 2e-31 (18)    2e-30 1e-36 (18)
             1/4096   32..127      4e-15 3e-19 (18)    5e-21 4e-26 (18)    1e-26 2e-32 (18)    6e-32 2e-38 (18)
             1/1024   >= 128       2e-12 1e-16 (18)    7e-17 7e-22 (18)    9e-21 2e-26 (18)    3e-24 1e-30 (18)
             1/1024   32..127      1e-12 8e-17 (18)    2e-17 1e-22 (18)    8e-22 1e-27 (18)    6e-26 2e-32 (18)
             1/256    >= 128       4e-10 4e-14 (18)    3e-13 3e-18 (18)    7e-16 1e-21 (18)    3e-18 1e-24 (18)
             1/256    32..127      3e-10 2e-14 (18)    8e-14 6e-19 (18)    6e-17 9e-23 (18)    1e-19 6e-26 (18)
             1/64     >= 128       1e-07 1e-11 (18)    2e-09 1e-14 (18)    5e-11 7e-17 (18)    2e-12 1e-18 (19)
             1/64     32..127      1e-07 9e-12 (18)    1e-09 1e-14 (18)    4e-11 6e-17 (18)    2e-12 1e-18 (19)
      y2_over_r2 step     n            p = 3                p = 5                p = 7                p = 9
             1/32768  >= 128       5e-16 5e-20 (18)    2e-22 1e-27 (18)    1e-28 2e-34 (18)    1e-34 7e-40 (18)
             1/4096   >= 128       2e-12 2e-16 (18)    5e-17 4e-22 (18)    2e-21 4e-27 (18)    2e-25 9e-32 (18)
             1/4096   32..127      2e-12 1e-16 (18)    1e-17 1e-22 (18)    2e-22 3e-28 (19)    5e-27 2e-33 (19)
             1/1024   >= 128       6e-10 5e-14 (18)    2e-13 2e-18 (18)    2e-16 2e-22 (18)    2e-19 1e-25 (18)
             1/1024   32..127      4e-10 3e-14 (18)    5e-14 4e-19 (18)    1e-17 2e-23 (19)    5e-21 2e-27 (19)
             1/256    >= 128       2e-07 1e-11 (18)    9e-10 7e-15 (18)    1e-11 2e-17 (18)    3e-13 1e-19 (18)
             1/256    32..127      1e-07 9e-12 (18)    2e-10 2e-15 (18)    1e-12 2e-18 (18)    1e-14 5e-21 (19)
             1/64     >= 128       5e-05 4e-09 (18)    4e-06 3e-11 (18)    4e-07 1e-12 (19)    9e-08 5e-14 (19)
             1/64     32..127      4e-05 4e-09 (18)    3e-06 3e-11 (18)    3e-07 8e-13 (19)    7e-08 4e-14 (19)
      end    step     n            p = 3                p = 5                p = 7                p = 9
             1/32768  >= 128       7e-16 2e-20 (15)    3e-22 3e-28 (10)    3e-28 2e-35 ( 8)    5e-34 1e-40 ( 4)
             1/4096   >= 128       8e-12 8e-17 (15)    3e-16 1e-22 (10)    2e-20 5e-28 ( 8)    3e-24 6e-33 (19)
             1/4096   32..127      7e-13 4e-17 (17)    4e-18 2e-23 (12)    7e-23 4e-29 (10)    2e-27 2e-34 (10)
             1/1024   >= 128       2e-09 2e-14 (16)    1e-12 4e-19 (10)    2e-15 3e-23 ( 9)    3e-18 7e-27 (19)
             1/1024   32..127      2e-10 1e-14 (17)    2e-14 9e-20 (12)    4e-18 2e-24 (10)    2e-21 2e-28 (10)
```

`<1e-38` marks a value below the 40-digit floor, and `~` a gap extrapolated beyond $n = 512$. In O2 and O3, `-` marks a stencil that does not fit ($k > N$, or nodes left of $r = 0$), or a slope or ratio that the floor hides. The output holds no times, so every line must match.

- [ ] **Step 4: Record the numbers in the notes**

In `notes/end-corrections.md`, Section 8, replace `Points and ends beyond reach get their own corrections; the reach comes from an error estimate still to check (openAbel stops at $n = 128$).` with `Real points outside the summed range and grid ends are within reach at every distance, through tables in $n$ below 32 and rows in $1/n$ beyond; complex points are within reach while they lie within $\ln(2/\varepsilon)/(2\pi)$ steps of the axis (check O, Section 12.6).`

In the next bullet, replace `The series stays a cross-check.` with `The large-$n$ series is a route as well, for the rows in $1/n$ (Section 12.6).`

In the bullet after it, replace `tables in $n$ for integer gaps (up to about 4 min for $n \le 128$ per $\theta$)` with `tables in $n$ for integer gaps (about 1 min per $\theta$ for $n < 32$, rows in $1/n$ beyond)`.

In the next bullet, replace `ship tables for $\theta = 0, \tfrac12$, generated` with `ship tables for $\theta = 0, \tfrac12$ ($n < 32$ and 35 rows in $1/n$), generated`.

Append to notes Section 12, after Section 12.5:

```markdown
### 12.6 Reach, routes and table sizes (check O, math item 5)

**Question.** How far from a site do other points and grid ends still change its weights? Math item 5 asks for the error of universal weights and of the large-$n$ series against distance, per $k$. The answer sets the reach $R$ of spec Section 9.1, the size of the tables in $n$, and whether to interpolate in $1/n$ beyond them, as openAbel does from $n = 128$ on.

**Setup.** At 40 digits and $\theta = 0$, except in O4:

- **O1** compares the large-$n$ series of check J with Abel-Plana for openAbel's three families $K(r)\, (r^2 - y^2)^{-1/2}$, $r > y$: lin ($K = r$, kernel 12 up to the factor 2), plain ($K = 1$, kernel 13) and y2_over_r2 ($K = y^2/r^2$), for $m < 19$. At the gap $n = y/h$ the point $-y$ lies $2n$ steps from the site.
- **O2** measures, for the same families, the change $E$ in the result when $-y$ goes into $u$, so that the site takes the universal weights of $\xi^{-1/2}$ instead of the family's weights at gap $n$. It uses $f = e^{-r^2}$, $h = y/n$ with $y = 1$ and $3$, $n$ up to 512, $S_+$ and $k = 1$ to $19$. $E$ is relative to the result, and "own" is the error of the family's weights.
- **O3** measures the same change at a grid end $N$ steps from the site of $x^{-1/2}$: the end's weights hold $(N + \xi)^{-1/2}$, or leave it in $u$. The integral is $\int_1^2 (r - 1)^{-1/2} e^{-(r - 1)^2}\, \mathrm{d}r$, with $h = 1/N$ and one-sided stencils. The end moments are exact below $N = 64$ and come from the end series of check J from there on.
- **O4** takes the pole pair $1/(\xi^2 + \lambda^2)$ of kernel 2, $\lambda$ steps off the axis, and compares the plain trapezoid, which leaves the kernel in $u$, with the exact moments, at $\theta = 0$ and $\tfrac12$. It also compares the closed-form moments with Abel-Plana, with and without breakpoints at the poles.
- **O5** interpolates the moments and weights of the three families and of the grid end of O3 in $x = 1/n$, with Lagrange polynomials of degree $p$ on $p + 1$ centered rows. The steps run from openAbel's $1/32768$ to $1/64$ ($1/1024$ at the grid end), and the test points lie between the rows. As in openAbel's large tables, lin is scaled by $\sqrt{2/n}$, plain and y2_over_r2 by $\sqrt{2n}$ and the end by $\sqrt{N}$, so that the row $x = 0$ holds the universal weights. The rows come from the series for $n \ge 16$ (24 for y2_over_r2) and from Abel-Plana below. At the grid end they come from the end series, for $N \ge 25.6$.

The references agree with quadrature to $1 \times 10^{-41}$ or better.

The gap beyond which $E$ stays below $\varepsilon$, as $n$ for the point $-y$ (which lies $2n$ steps away) and as $N$ for the grid end. The columns lin, $y = 1$ and grid end give it for $\varepsilon = 10^{-8}$, $10^{-12}$ and $10^{-16}$, the others for $10^{-16}$; $\approx$ marks values extrapolated with the slope over $n = 256$ to $512$:

| $k$ | lin, $y = 1$ | lin, $y = 3$ | plain, $y = 1$; $3$ | y2_over_r2, $y = 1$; $3$ | grid end |
|---|---|---|---|---|---|
| 2 | $\approx 9 \times 10^{2}$, $\approx 4 \times 10^{4}$, $\approx 1 \times 10^{6}$ | $\approx 6 \times 10^{6}$ | $\approx 1 \times 10^{6}$; $\approx 4 \times 10^{6}$ | $\approx 3 \times 10^{6}$; $\approx 9 \times 10^{6}$ | 137, $\approx 3 \times 10^{3}$, $\approx 6 \times 10^{4}$ |
| 6 | 15, 60, 246 | $\approx 1 \times 10^{3}$ | 226; $\approx 1 \times 10^{3}$ | $\approx 6 \times 10^{2}$; $\approx 2 \times 10^{3}$ | 17, 53, 190 |
| 10 | 8, 18, 42 | 166 | 38; 147 | 89; 220 | 16, 29, 62 |
| 19 | 10, 10, 12 | 40 | 10; 39 | 30; 44 | 22, 28, 39 |

- **Complex points have a short reach.** The moments of the pole pair are $Z_m = (-\lambda^2)^{m/2} Z_0$ for even $m$ and $0$ for odd $m$, to $1 \times 10^{-41}$. So on data $u$ analytic in $\lvert \xi \rvert \le \lambda$, leaving the pair in $u$ costs $Z_0 \operatorname{Re} u(\mathrm{i} \lambda)$, and the reach does not depend on $k$. On constant data that is a relative error of $\lvert Z_0 \rvert \lambda / \pi$, at $\theta = 0$ from $3.74 \times 10^{-3}$ at $\lambda = 1$ down to $2.96 \times 10^{-22}$ at $\lambda = 8$. This equals $2 e^{-2\pi\lambda}$ to three digits from $\lambda = 2$ on, and at $\theta = \tfrac12$ from $\lambda = 1$. The reach is therefore $R = \ln(2/\varepsilon)/(2\pi)$: $3.04$, $4.51$ and $5.97$ steps for $\varepsilon = 10^{-8}$, $10^{-12}$ and $10^{-16}$, at both $\theta$. Other point types, such as the branch points of kernel 3, change the factor in front of $e^{-2\pi\lambda}$ but not the rate. They were not run.
- **Real points and grid ends stay within reach.** $E$ falls like a power of the gap, not exponentially. For $-y$ the slope is $k + \tfrac12$: $1.50$ at $k = 1$ to $14.49$ at $k = 14$ (lin, $y = 1$); beyond $k = 14$, $E$ reaches the 40-digit floor by $n = 512$. That is the order of the site's own error, so the change never becomes small against it: $E$/own lies between 0.042 and 42 at $n = 64$, and between 0.042 and 9.7 at $n = 512$, at $y = 1$ and $3$. At the grid end the slope is $k + 1$ to $k + 1.4$ ($2.00$ at $k = 1$, $18.39$ at $k = 17$), half an order faster than the site's own error, so a reach would be possible there. But a reach in steps would depend on $k$, $\varepsilon$ and the data: at $k = 10$ and $10^{-16}$ the lin gap is 42 at $y = 1$ and 166 at $y = 3$, and at $k = 2$ it is about $1 \times 10^{6}$. Rows in $1/n$ cost no more than universal weights. So real points outside the summed range and grid ends are within reach at every distance, as in openAbel, whose tables go on in $1/n$ up to the universal row.
- **The series is a route.** Against Abel-Plana, every $m < 19$ of the series is below $10^{-16}$ from $n = 6$, $6$ and $13$, and below $10^{-38}$ from $n = 12$, $12$ and $24$ (lin, plain, y2_over_r2). For lin the difference is $2 \times 10^{-7}$ at $n = 4$ and $3 \times 10^{-24}$ at $n = 8$. The end series is below $10^{-16}$ from $N = 13$ and below $10^{-38}$ from $N = 23$. A site's moments take under 0.1 s by the series against about 2 s by Abel-Plana (check N, Section 12.5). So the rows beyond the tables come from the series, and Abel-Plana is needed only inside the tables.
- **Abel-Plana needs breakpoints at complex points.** With breakpoints at the poles (`mlib.moments`), Abel-Plana matches the closed forms to $2 \times 10^{-39}$ or better for $\lambda = 0.5$ to $5$ at both $\theta$. Without them the error grows to $5 \times 10^{-35}$, $1 \times 10^{-26}$ and $4 \times 10^{-21}$ at $\lambda = 3$, $4$ and $5$. On the line $\operatorname{Re} \xi = a$ the integrand peaks near $\operatorname{Im} \xi = \lambda$, and without a breakpoint there the quadrature misses the peak.
- **Rows in $1/n$ interpolate well.** At step $1/1024$ and degree 5 the interpolated weights agree with the direct ones to $8 \times 10^{-22}$ (lin), $7 \times 10^{-22}$ (plain), $2 \times 10^{-18}$ (y2_over_r2) and $4 \times 10^{-19}$ (grid end) of the largest weight for $n \ge 128$. For $32 \le n < 128$ they agree to $2 \times 10^{-22}$, $1 \times 10^{-22}$, $4 \times 10^{-19}$ and $9 \times 10^{-20}$. Degree 7 brings y2_over_r2 to $2 \times 10^{-22}$ and the end to $3 \times 10^{-23}$. The weights are linear in the moments, with coefficients that do not depend on $x$. So the engine can interpolate its cached moments and solve for the weights, with the same error. The moments themselves agree to $9 \times 10^{-17}$, $7 \times 10^{-17}$, $2 \times 10^{-13}$ and $1 \times 10^{-12}$ in relative terms, which overstate moments near zero. The even moments of the regular end, for example, vanish at $x = 0$ from $m = 2$ on. At openAbel's step of $1/32768$, degree 3 already gives $2 \times 10^{-22}$ for lin.
- **Table sizes.** Tables in $n$ therefore run up to $n = 31$. Beyond, 35 rows at $x = i/1024$, $i = 0, \dots, 34$, cover every $n \ge 32$ with degree 5; the last three rows serve the centered stencils near $x = 1/32$. All 35 rows lie at $n \ge 30$, where the series has converged in all four cases. That is 67 entries per family and $\theta$, against openAbel's 129 entries in $n$ and 257 rows. O ran $\theta = 0$; the rows at $\theta = \tfrac12$ were not run.
- **Data points were not run.** The series of O1 needs the other point outside the summed range. A data point's moments hold the kernel point's factor, which lies inside the summed range, between the two sites. Only their unbounded sides have the other point outside, so the series could serve there, with finite sums between the sites. That route was not run. By the argument above, data points too are within reach at every distance. Until a large-gap route is checked, each gap costs 6 to 12 s (check M, Section 12.4), and a Uniform grid has one gap per output.
- **Sites with two far points were not run.** The far end of Abel's kernel on a Uniform grid lies $N$ steps from $y$ and $N + 2n$ steps from $-y$. The two gaps change independently, so a table would need two parameters. openAbel's far end holds only the factor of $y$ and leaves $-y$ in $u$. O3 suggests what that costs: a factor left in $u$ at a grid end changes the error at order $k + 1$, the order of a regular end.

**Verdict.** Math item 5 sets the reach and the tables. A complex point is within reach while it lies within $\ln(2/\varepsilon)/(2\pi)$ steps of the axis, about 6 steps at $10^{-16}$, for every $k$. Real points outside the summed range and grid ends are within reach at every distance. Their weights come from tables in $n$ below 32 and, beyond, from 35 rows in $x = 1/n$ at step $1/1024$, interpolated with degree 5, whose row $x = 0$ holds the universal weights. The large-gap series is a route of its own, and Abel-Plana needs breakpoints at complex points near its path. Data points at large gaps and sites with two far points were not run.
```

- [ ] **Step 5: Check the quoted numbers against the output**

Run: `python3 numbers_in_outputs.py`
Expected: `387 numbers in Section 12; not in any output: none`.

- [ ] **Step 6: Update the spec**

In Section 4.1, replace `Three routes compute $Z_m$ (notes Section 6):` with `Four routes compute $Z_m$ (notes Section 6):`

and replace:

```markdown
- finite sums and integrals between a site and the earlier sites within reach (Section 9.1);
- otherwise, for each unbounded side, the Abel-Plana formula
```

with:

```markdown
- finite sums and integrals between a site and the earlier sites within reach (Section 9.1);
- the large-$n$ series, when the other points lie tens of steps away (checks J and O);
- otherwise, for each unbounded side, the Abel-Plana formula
```

In Section 6.5, in the note on shipped tables, replace `of their universal weights and of their tables in $n$, for $\theta = 0$ and $\tfrac12$ (Section 9.5).` with `of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ (Section 9.5).`

In Section 9.1, replace:

```markdown
**Reach.** A site's local problem holds the earlier sites and the outside points within reach $R$ of it. Beyond $R$, the site uses universal weights and the far points go into $u$. $R$ depends on $k$ and `eps` and comes from an error estimate (math item 5). openAbel's tables stop at $n = 128$ and interpolate in $1/n$ beyond.
```

with:

```markdown
**Reach.** A site's local problem holds the earlier sites and the outside points within reach of it. Beyond reach, the site uses universal weights and the far points go into $u$. Check O sets the reach:

- **Complex points** are within reach while they lie less than $R = \ln(2/\varepsilon)/(2\pi)$ steps from the axis, with $\varepsilon$ = `eps`: $3.04$, $4.51$ and $5.97$ steps for $10^{-8}$, $10^{-12}$ and $10^{-16}$, for every $k$. Leaving a pair $\lambda$ steps from the axis in $u$ costs about $2 e^{-2\pi\lambda}$ of the result.
- **Real points and grid ends** are within reach at every distance. For Abel's kernels, leaving the point $-y$ in $u$ changes the result by 0.042 to 42 times the site's own error at $n = 64$, and by 0.042 to 9.7 times at $n = 512$. At a grid end the change falls half an order faster, but a reach in steps would still depend on $k$, `eps` and the data. Their weights come from tables in $n$ below 32 and rows in $1/n$ beyond (Section 9.3), as openAbel's do from $n = 128$ on; data points have no rows in $1/n$ yet.
- **A grid end with an earlier site and an outside point**, such as the far end of Abel's kernel on a Uniform grid, $N$ steps from $y$ and $N + 2n$ from $-y$, holds only the earlier site's factor, and the outside point goes into $u$, as in openAbel. Otherwise its moments would depend on two gaps. By check O, a factor left in $u$ at a grid end changes the error at order $k + 1$, the order of a regular end; this case itself was not run.
```

In Section 9.2, replace:

```markdown
- **Abel-Plana:** for unbounded sides with other points within reach, which covers merging pairs and complex points near the axis. It needs $w$ analytic from the first node of each side on. That holds when the other points lie outside the summed range, as they do for all 20 built-ins. A point inside the range, such as a data point, is a site of its own: a later site's moments then take Abel-Plana beyond the outermost site on each side and finite sums between the sites (check M).

The large-$n$ zeta series stays a cross-check in the tests.
```

with:

```markdown
- **Abel-Plana:** for unbounded sides with other points within reach, which covers merging pairs and complex points near the axis. It needs $w$ analytic from the first node of each side on. That holds when the other points lie outside the summed range, as they do for all 20 built-ins. A point inside the range, such as a data point, is a site of its own: a later site's moments then take Abel-Plana beyond the outermost site on each side and finite sums between the sites (check M).
- **Large-$n$ series:** the series in $1/n$ of check J, for the rows of tables in $n$ beyond $n = 31$ (Section 9.3). At 40 digits it agrees with Abel-Plana to $10^{-38}$ from $n = 12$ for kernels 12 and 13 and from $n = 24$ for the $y^2/r^2$ family, where the point $-y$ lies $2n$ steps from the site, and from $N = 23$ at a grid end $N$ steps from the point of $x^{-1/2}$ (check O). It takes under $0.1$ s per site, against about 2 s by Abel-Plana (check N).

The tests check the series and Abel-Plana against each other (check O).
```

In Section 9.3, replace:

```markdown
| table in $n$ | gaps that change by whole steps from output to output (Uniform, Sinh) | up to about 4 min for $n \le 128$, per $\theta$ |
```

with:

```markdown
| table in $n$ | gaps that change by whole steps from output to output (Uniform, Sinh) | about 1 min per $\theta$: Abel-Plana for $n < 32$, the series for 35 rows in $1/n$ (check O) |
```

In Section 9.3, after the sentence "A first use of a few minutes is acceptable.", add the sentences:

```markdown
Tables in $n$ run up to $n = 31$. Beyond, 35 rows of moments at $x = 1/n = i/1024$, $i = 0, \dots, 34$, come from the large-$n$ series and are interpolated in $x$ with degree 5. They are scaled as in openAbel's large tables, so that the row $x = 0$ holds the moments of the universal weights. The weights solved from them agree with the direct ones to $2 \times 10^{-18}$ of the largest weight or better in the four cases of check O.
```

In the same paragraph, replace `That is about 20 min for $n \le 128$ per pair of $\theta$` with `That is up to about 6 min for $n < 32$ per pair of $\theta$`.

In Section 9.3, after the sentence "That is up to about 6 min for $n < 32$ per pair of $\theta$ at a data point, so the engine computes those gaps in parallel (check M).", add the sentences:

```markdown
Data points have no rows in $1/n$ yet. Until a large-gap route for them is checked, each gap beyond 31 steps costs 6 to 12 s as well, one gap per output on a Uniform grid. The series of check O could serve on their unbounded sides, with finite sums between the sites; that route was not run.
```

In Section 9.5, replace `Built-in kernels ship the moments of their universal weights and tables in $n$ for $\theta = 0$ and $\tfrac12$ as package data (Section 6.5).` with `Built-in kernels ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$, as package data (Section 6.5).`

In Section 10, step 5, replace:

```markdown
   - a declared point within reach of the grid's real range, where a complex point counts by its distance from the axis;
```

with:

```markdown
   - a declared point in the grid's real range, or a complex point within reach of it (Section 9.1);
```

In Section 14, replace:

```markdown
  - check H as a cross-check of the routes;
```

with:

```markdown
  - checks H and O as cross-checks of the routes: Abel-Plana, the large-$n$ series and the closed forms against each other;
```

- [ ] **Step 7: Commit**

```bash
cd /home/ohaas/phd/openConv
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): reach, routes and table sizes (check O)"
```

### Task 8: Complex points on mapped grids (check P, math item 6)

**Files:**
- Create: `notes/check_p.py`, `notes/out_p.txt`
- Modify: `notes/end-corrections.md` (Section 8, the weight classes; Section 11, the caching of panel weights; new Section 12.7)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 3, criterion 3; Section 4.1, the routes and the Abel-Plana formula; Section 4.2; Section 6.5, the note on shipped tables; Section 9.2, the routes; Section 9.3, the Chebyshev row; Section 9.5, the moments; Section 10, steps 5 and 6; Section 14, the weight-engine tests; Section 17, M4; Section 19, the near field)

**Interfaces:**
- Consumes: from `mlib`: `pmap`, `s_plus`, `weights`, `order_cell`, `dot64`, `f64`; from `check_l` (Task 4): `plana_bp`, `pair_points`, `lorentz_side`, `guard`.
- Produces: `check_p.run()`.

- [ ] **Step 1: Run the check before it exists**

Run: `python3 checks.py P`
Expected: `ModuleNotFoundError: No module named 'check_p'`.

- [ ] **Step 2: Write the check**

Math item 6 asks whether the moments of the complex points of kernels 2 and 3 on Log, Sinh and Atomic grids can come from Chebyshev interpolation in two parameters, one table per factor structure. There the points $y \pm \mathrm{i} a$ land at $\tau = \varphi^{-1}(y + \mathrm{i} a)$, $\lambda = \lvert \operatorname{Im} \tau \rvert / h$ steps from the axis and at an offset $\delta$ from the nearest node. The check also asks whether a table is needed at all, against moments computed per site from closed forms. At 40 digits:

- P1 (`run_p1`) maps the points with each grid's $\varphi^{-1}$ (`grid`, `locate`) at $h = 0.02$, finds the outputs whose points need weights (`reach_from`), and checks that $u = K \varphi' / \lvert t - \tau \rvert^{\alpha}$ is smooth near the site (`cheb_coeffs`, `tail`).
- P2 (`run_p2`, `site_job`) computes the moments per site: for kernel 2 from the one-sided digamma forms of check L, shifted by $\delta$ (`lorentz_offset`), and for kernel 3 from the nodes $1 \le \lvert j \rvert < J$ and a Legendre series with Hurwitz constants (`soft_series`, `far_const`, `int_side`). It compares them with Abel-Plana with breakpoints (`direct`), measures what Abel-Plana loses without them (`fewer_job`), and times both routes.
- P3 (`run_p3`) interpolates the part $A_m$ of kernel 3's moments that is analytic in $\delta$ and $\lambda^2$ (`analytic_part`, which takes out `near` and `log_part`) with Chebyshev polynomials in $\lambda$, in $\delta$ and on tensor grids (`cheb`, `bary`, `from_table`). It compares the result with the series of P2 (`series_job`, `errs`) and with Abel-Plana.
- P4 (`run_refs`, `run_p4`, `log_job`) runs both kernels end to end on Log grids $r = y e^{(j + \theta) h}$, with $f = r^2 e^{-r^2}$ (`data`), against quadrature references (`quad_ref`, `lorentz_ref`, `soft_ref`, `ref_job`). `reach_job` measures the reach: the trapezoidal rule alone with the point $\lambda$ steps from the axis, against $2 e^{-2\pi\lambda}$.

Create `notes/check_p.py`:

```python
"""Check P (math item 6): complex points on mapped grids, per-site moments and Chebyshev tables in (delta, lambda)."""
import time
import random
import mpmath as mp
from mlib import pmap, s_plus, weights, order_cell, dot64, f64
from check_l import plana_bp, pair_points, lorentz_side, guard

M = 19   # moments m < 19 serve every order k = 1..19
H_MAP = mp.mpf(2)/100   # the step of the spec's mapped grids
MAPPED = (('Log', mp.mpf(10)**-6), ('Sinh', mp.mpf(1)/100), ('Atomic', mp.mpf(1)/100))   # the spec's r0, t0 = 0
LAM_MAX = 6   # e^(-2 pi 6) = 4e-17: a complex point further from the axis needs no site weights
DELTAS = tuple(mp.mpf(x) for x in ('0', '0.1', '0.37', '0.5', '-0.44'))
LAMS = tuple(mp.mpf(x) for x in ('1e-4', '0.01', '0.3', '1', '3', '6'))
J_TAB = 4   # the tables leave the near nodes 1 <= |j| < J_TAB to the site
J_LAM = (2, 3, 4, 5)
NS_LAM = (24, 32, 40, 48)
NS_DELTA = (8, 10, 12, 14, 16)
TENSORS = ((12, 32), (16, 40), (20, 48))   # n_delta x n_lambda
LAM_TESTS = tuple(mp.mpf(x) for x in ('1e-4', '0.01', '0.2', '0.9', '1.9', '2.6', '3.3', '4.1', '4.7', '5.2', '5.6',
                                      '5.95'))
DELTA_TESTS = tuple(mp.mpf(x) for x in ('0', '0.013', '0.1', '0.21', '0.33', '0.41', '0.47', '0.5'))
N_RANDOM = 24
R_MIN, R_MAX = mp.mpf(10)**-12, 9   # P4: f phi' = r^3 exp(-r^2) < 1e-33 outside
H_ORDER = tuple(mp.mpf(1)/2**i for i in range(4, 8))   # 1/16 .. 1/128
KS = (2, 6, 10)
THETAS = (mp.mpf(0), mp.mpf(1)/2)
YS = (mp.mpf(3)/10, mp.mpf(17)/10)
CS = (mp.mpf(10)**-4, mp.mpf(10)**-2)   # a or eps
H_REACH = mp.mpf(1)/32
REACH_LAMS = (2, 3, 4, 5, 6, 7)


def grid(name, r0):
    """phi, phi' and phi^-1 of a mapped grid with t0 = 0, complex-capable."""
    if name == 'Log':
        return (lambda t: r0*mp.exp(t)), (lambda t: r0*mp.exp(t)), (lambda r: mp.log(r/r0))
    if name == 'Sinh':
        return (lambda t: r0*mp.sinh(t)), (lambda t: r0*mp.cosh(t)), (lambda r: mp.asinh(r/r0))
    return (lambda t: r0*mp.expm1(t)), (lambda t: r0*mp.exp(t)), (lambda r: mp.log1p(r/r0))


def locate(inv, sigma, h):
    """The node s nearest Re t*, t* = phi^-1(sigma), and delta = Re t*/h - s, lambda = |Im t*|/h."""
    ts = inv(sigma)
    s = int(mp.nint(mp.re(ts)/h))
    return s, mp.re(ts)/h - s, abs(mp.im(ts))/h


def reach_from(name, r0, a, h):
    """The y above which lambda < 6 for the point y + ia: Im t* = 6h."""
    c = LAM_MAX*h
    if name == 'Log':
        return a/mp.tan(c)
    if name == 'Atomic':
        return max(a/mp.tan(c) - r0, 0)
    q = (a/mp.sin(c))**2 - r0**2   # r0 sinh(x + ic) = y + ia
    return mp.cos(c)*mp.sqrt(q) if q > 0 else mp.mpf(0)


def cheb_coeffs(F, lo, hi, n):
    """Chebyshev coefficients of F on [lo, hi] from its values at n first-kind nodes."""
    v = [(2*i + 1)*mp.pi/(2*n) for i in range(n)]
    fv = [F((lo + hi)/2 + (hi - lo)/2*mp.cos(x)) for x in v]
    return [2*mp.fsum(f*mp.cos(j*x) for f, x in zip(fv, v))/n for j in range(n)]


def tail(c):
    """The largest of the last four coefficients against the largest one."""
    return max(abs(x) for x in c[-4:])/max(abs(x) for x in c)


def lorentz_offset(delta, lam, n=M):
    """Punctured Z_m, m < n, of 1/((xi - delta)^2 + lambda^2): the one-sided digamma forms, shifted by delta."""
    with mp.workdps(mp.mp.dps + guard(lam)):
        delta, lam = mp.mpf(delta), mp.mpf(lam)
        R, L = lorentz_side(1 - delta, lam, n), lorentz_side(1 + delta, lam, n)
        # the nodes xi = 1, 2, .. and -1, -2, .. are delta + x with x = 1 - delta + i and x = -(1 + delta + i)
        Z = [mp.fsum(mp.binomial(m, l)*delta**(m - l)*(R[l] + (-1)**l*L[l]) for l in range(m + 1)) for m in range(n)]
    return [+z for z in Z]


_B = {}


def far_const(s, J):
    """reg[sum_(i >= 0) (J + i)^s - int_J^inf x^s dx], cached."""
    key = (s, J, mp.mp.dps)
    if key not in _B:
        _B[key] = mp.log(J) - mp.digamma(J) if s == -1 else mp.zeta(-s, J) + mp.mpf(J)**(s + 1)/(s + 1)
    return _B[key]


def int_side(c, lam, n):
    """int_0^c x^l (x^2 + lambda^2)^(-1/2) dx, l < n, by the recursion in l."""
    sq = mp.sqrt(c**2 + lam**2)
    v = [mp.asinh(c/lam), sq - lam]
    for l in range(2, n):
        v.append((c**(l - 1)*sq - (l - 1)*lam**2*v[l - 2])/l)
    return v


def soft_series(delta, lam, n=M):
    """Punctured Z_m, m < n, of ((xi - delta)^2 + lambda^2)^(-1/2): the nodes 1 <= |j| < J directly, the rest from
    w(x) = sum_q L_q x^(-q - 1), L_q = rho^q P_q(delta/rho), with Hurwitz constants, less int_(-J)^J x^m w dx."""
    rho = mp.sqrt(mp.mpf(delta)**2 + mp.mpf(lam)**2)
    J = max(2, int(mp.ceil(2*rho)))   # the series in rho/x converges at least like 2^-q from x = J on
    with mp.workdps(mp.mp.dps + int(n*mp.log10(J)) + 10):   # the parts grow like J^m
        delta, lam = mp.mpf(delta), mp.mpf(lam)
        rho2 = delta**2 + lam**2
        qmax = int((mp.mp.dps + 5)/mp.log10(J/max(mp.sqrt(rho2), mp.mpf(10)**-6))) + n + 2
        Lq = [mp.mpf(1), delta]
        for q in range(2, qmax):
            Lq.append(((2*q - 1)*delta*Lq[q - 1] - (q - 1)*rho2*Lq[q - 2])/q)
        w = lambda x: 1/mp.sqrt((x - delta)**2 + lam**2)
        near_nodes = [mp.fsum(mp.mpf(j)**m*w(j) + mp.mpf(-j)**m*w(-j) for j in range(1, J)) for m in range(n)]
        # j >= J and j <= -J together keep the q of the parity of m
        far = [2*mp.fsum(Lq[q]*far_const(m - q - 1, J) for q in range(m % 2, qmax, 2)) for m in range(n)]
        R, L = int_side(J - delta, lam, n), int_side(J + delta, lam, n)
        Z = [near_nodes[m] + far[m] - mp.fsum(mp.binomial(m, l)*delta**(m - l)*(R[l] + (-1)**l*L[l])
                                              for l in range(m + 1)) for m in range(n)]
    return [+z for z in Z]


def direct(alpha, delta, lam, points=pair_points):
    """Punctured Z_m, m < 19, of ((xi - delta)^2 + lambda^2)^(alpha/2) by Abel-Plana on both sides."""
    out = []
    for m in range(M):
        R = lambda x: x**m*((x - delta)**2 + lam**2)**(mp.mpf(alpha)/2)
        L = lambda x: x**m*((x + delta)**2 + lam**2)**(mp.mpf(alpha)/2)
        out.append(plana_bp(R, 1, *points(delta, lam, 1)) + (-1)**m*plana_bp(L, 1, *points(-delta, lam, 1)))
    return out


def fewer_job(args):
    """The moment error of direct() without breakpoints, and with the tail split at t = lambda only."""
    (alpha, delta, lam), Z = args
    rules = (lambda d, l, a: ((), ()), lambda d, l, a: ((), (l,)))
    return [max(abs(b - a)/max(abs(a), 1) for a, b in zip(Z, direct(alpha, delta, lam, rule))) for rule in rules]


def site_job(args):
    """Z_m at one site from the closed forms (alpha = -2) or the series (alpha = -1) and by Abel-Plana, with times."""
    alpha, delta, lam = args
    t = time.time()
    Z = lorentz_offset(delta, lam) if alpha == -2 else soft_series(delta, lam)
    t_fast = time.time() - t
    t = time.time()
    Zd = direct(alpha, delta, lam)
    return Z, Zd, t_fast, time.time() - t


def series_job(args):
    delta, lam = args
    t = time.time()
    Z = soft_series(delta, lam)
    return Z, time.time() - t


def errs(args):
    """max_m |dZ_m|/max(|Z_m|, 1), and max|dd|/max|d| over k <= 10 and over k <= 19 (dd = weights of dZ)."""
    Z, dZ = args
    em = max(abs(x)/max(abs(z), 1) for x, z in zip(dZ, Z))
    ew = [0, 0]
    for k in range(1, M + 1):
        i = 0 if k <= 10 else 1
        ew[i] = max(ew[i], max(abs(x) for x in weights(dZ, s_plus(k)))/max(abs(x) for x in weights(Z, s_plus(k))))
    return em, ew[0], max(ew)


def log_part(delta, lam, n=M):
    """E_m, the log(lambda) part of the soft Coulomb Z_m: 2 log(lambda) times the mean of (delta + i lambda cos v)^m."""
    return [2*mp.log(lam)*mp.fsum(mp.binomial(m, 2*p)*delta**(m - 2*p)*(-lam**2)**p*mp.binomial(2*p, p)/4**p
                                  for p in range(m//2 + 1)) for m in range(n)]


def near(delta, lam, J, n=M):
    """N_m: the soft Coulomb factor on the nodes 1 <= |j| < J."""
    w = lambda x: 1/mp.sqrt((x - delta)**2 + lam**2)
    return [mp.fsum(mp.mpf(j)**m*w(j) + mp.mpf(-j)**m*w(-j) for j in range(1, J)) for m in range(n)]


def analytic_part(Z, delta, lam, J):
    """A_m = Z_m - N_m - E_m: analytic in delta and lambda^2, singular first at lambda = +-i(J - |delta|)."""
    return [z - x - e for z, x, e in zip(Z, near(delta, lam, J), log_part(delta, lam))]


def cheb(n, lo, hi):
    """First-kind Chebyshev nodes on [lo, hi] and their barycentric weights."""
    x = [(lo + hi)/2 + (hi - lo)/2*mp.cos((2*i + 1)*mp.pi/(2*n)) for i in range(n)]
    return x, [(-1)**i*mp.sin((2*i + 1)*mp.pi/(2*n)) for i in range(n)]


def bary(x, xs, ws, fs):
    """Barycentric interpolation at x of the vectors fs given at the nodes xs."""
    c = [w/(x - xi) for xi, w in zip(xs, ws)]
    s = mp.fsum(c)
    return [mp.fsum(ci*f[m] for ci, f in zip(c, fs))/s for m in range(len(fs[0]))]


def from_table(tab, delta, lam):
    """Z_m from a table of A_m on [0, 1/2] x [0, 6], with A_m(-delta) = (-1)^m A_m(delta), plus N_m and E_m."""
    ds, wd, ls, wl, vals = tab
    A = bary(abs(delta), ds, wd, [bary(lam, ls, wl, row) for row in vals])
    sign = -1 if delta < 0 else 1
    return [a*sign**m + x + e for m, (a, x, e) in enumerate(zip(A, near(delta, lam, J_TAB), log_part(delta, lam)))]


def data(r):
    return r**2*mp.exp(-r**2)


def quad_ref(K, y, c):
    """int_0^inf K(y, r) f(r) dr by quadrature with breakpoints at y +- c 10^i."""
    pts = sorted(set([mp.mpf(0), y] + [y + s*c*mp.mpf(10)**i for s in (-1, 1) for i in range(12)
                                        if 0 < y + s*c*mp.mpf(10)**i < 20]))
    return mp.quad(lambda r: K(y, r, c)*data(r), pts + [mp.inf])


def lorentz_ref(y, a):
    """The same for kernel 2: the full line from w(z) = exp(-z^2) erfc(-iz), z = y + ia, less the smooth mirror part."""
    z = y + 1j*a
    wz = mp.exp(-z**2)*mp.erfc(-1j*z)
    full = a/mp.sqrt(mp.pi) - 2*a*y*mp.im(wz) + (y**2 - a**2)*mp.re(wz)   # r^2 = (r - y)^2 + a^2 + 2y(r - y) + ..
    return full - mp.quad(lambda r: a/mp.pi/((y + r)**2 + a**2)*data(r), [0, y, 1, 3, mp.inf])


def soft_ref(y, eps):
    """The same for kernel 3 with r = y + eps sinh(v): int f(y + eps sinh v) dv from r = 0 to r = y + 12."""
    v0 = -mp.asinh(y/eps)
    vs = sorted(set([v0, mp.mpf(0)] + [s*mp.asinh(D/eps) for s in (-1, 1) for D in (mp.mpf(1)/2, 1, 2, 4, 8, 12)
                                       if s*mp.asinh(D/eps) > v0]))
    return mp.quad(lambda v: data(y + eps*mp.sinh(v)), vs)


P4_KERNELS = {
    '2 Lorentzian': dict(alpha=-2, K=lambda y, r, a: a/mp.pi/((y - r)**2 + a**2), moments=lorentz_offset,
                         ref=lorentz_ref, ref_name='the Faddeeva form less the mirror part', expect=-1),
    '3 soft Coulomb': dict(alpha=-1, K=lambda y, r, e: 1/mp.sqrt((y - r)**2 + e**2), moments=soft_series,
                           ref=soft_ref, ref_name='r = y + eps sinh v', expect=0),
}


def ref_job(args):
    """The reference by quadrature, and the other form at 10 more digits: mpmath's quad rounds from 20 bits above
    the working precision, so two converged rules at the same precision agree to the last bit."""
    name, c, y = args
    K = P4_KERNELS[name]
    with mp.workdps(mp.mp.dps + 10):
        other = K['ref'](y, c)
    return quad_ref(K['K'], y, c), other


def log_job(args):
    """Errors on the Log grid r = y e^((j + theta) h) for one output: mpmath against the reference, float64 against
    mpmath, the trapezoidal rule alone; with lambda, delta and the time for the site's moments."""
    name, c, theta, y, h, ref = args
    K = P4_KERNELS[name]
    ty = mp.log(y)
    js = range(int(mp.ceil((mp.log(R_MIN) - ty)/h - theta)), int(mp.floor((mp.log(R_MAX) - ty)/h - theta)) + 1)
    r = {j: mp.exp(ty + (j + theta)*h) for j in js}
    g = {j: h*K['K'](y, r[j], c)*r[j] for j in js}   # h K phi', phi' = r
    f = {j: data(r[j]) for j in js}
    ts = mp.log(y + 1j*c)
    x = (mp.re(ts) - ty)/h - theta
    s = int(mp.nint(x))
    delta, lam = x - s, mp.im(ts)/h
    t = time.time()
    Z = K['moments'](delta, lam)
    out = {'lam': lam, 'delta': delta, 'time': time.time() - t}
    keep = [j for j in js if j != s]
    T = mp.fsum(g[j]*f[j] for j in keep)
    scale = max(abs(ref), mp.fsum(abs(g[j]*f[j]) for j in keep))
    out['plain'] = abs(T + g[s]*f[s] - ref)/scale
    T64 = {'naive64': dot64([g[j] for j in js], [f[j] for j in js]),
           'merged64': dot64([g[j] for j in keep], [f[j] for j in keep])}
    W = lambda l: ((l - delta)**2 + lam**2)**(mp.mpf(K['alpha'])/2)
    for k in KS:
        st = s_plus(k)
        cw = {'merged64': [d*g[s + l]/W(l) for d, l in zip(weights(Z, st), st)]}   # punctured Z: T leaves out s
        cw['naive64'] = [v - (g[s] if l == 0 else 0) for v, l in zip(cw['merged64'], st)]   # weights of Z_0 + w(0)
        fs = [f[s + l] for l in st]
        Q = T + mp.fsum(v*u for v, u in zip(cw['merged64'], fs))
        out[k] = {'mpmath': abs(Q - ref)/scale}
        for v in T64:
            out[k][v] = abs(T64[v] + dot64(cw[v], fs) - Q)/scale
    return out


def reach_job(args):
    """The trapezoidal rule alone on Log for a point lam steps from the axis: c = y tan(lam h)."""
    name, lam, theta, y = args
    c = y*mp.tan(lam*H_REACH)
    return log_job((name, c, theta, y, H_REACH, quad_ref(P4_KERNELS[name]['K'], y, c)))['plain']


def run_p1():
    h = H_MAP
    y0s = ('0', '1e-3', '0.01', '0.1', '1', '10')
    print('   P1 where the maps put y + ia: t* = phi^-1(y + ia), lambda = Im t*/h, delta = Re t*/h - s, s the node')
    print('      nearest Re t*; outputs y on the nodes (theta = 0) nearest the values shown; h = 0.02, r0 = 1e-6 (Log)')
    print('      or 0.01, t0 = 0; cells: lambda, delta')
    print(('      a      grid    ' + ''.join('%-16s' % ('y ~ ' + y0) for y0 in y0s)).rstrip())
    for a in CS:
        for name, r0 in MAPPED:
            phi, dphi, inv = grid(name, r0)
            cells = []
            for y0 in y0s:
                if name == 'Log' and y0 == '0':
                    cells.append('-')
                    continue
                y = phi(h*mp.nint(inv(mp.mpf(y0))/h))
                s, delta, lam = locate(inv, y + 1j*a, h)
                cells.append('%.3g, %+.2f' % (lam, delta))
            print(('      %-6s %-7s ' % (mp.nstr(a, 1), name) + ''.join('%-16s' % x for x in cells)).rstrip())
    print('      lambda < 6, where the site needs weights (e^(-2 pi 6) = 4e-17), for y above')
    for a in CS:
        print('        a = %-6s ' % mp.nstr(a, 1) + ', '.join('%s %.2g' % (name, reach_from(name, r0, a, h))
                                                            for name, r0 in MAPPED))
    print('      Log and Atomic: t* - t_y = log(1 + ia/Y), Y = y or r0 + y, so lambda = atan(a/Y)/h <= pi/(2h) = %.1f,'
          % (mp.pi/(2*h)))
    print('      and Re t* - t_y = -log(cos(h lambda)) = h^2 lambda^2/2 + .., %.2f steps at lambda = 6: delta is theta'
          % (-mp.log(mp.cos(LAM_MAX*h))/h))
    print('      plus that, reduced to [-1/2, 1/2]. Sinh: the same for y >> r0, and lambda = a/(h (r0^2 + y^2)^(1/2)),')
    print('      delta = theta for a << r0; at y = 0, a >= r0 the point lies on the cut of asinh, at Im t* = pi/2.')
    print('      the split, a = 1e-3, output on the node nearest y = 0.1: Chebyshev coefficients on Re t* +- 10h of')
    print('      u = K phi\'/|t - t*|^alpha and of K phi\'; the largest of the last four against the largest,'
          ' n = 8, 16, 32:')
    a = mp.mpf(10)**-3
    for name, r0 in MAPPED:
        phi, dphi, inv = grid(name, r0)
        y = phi(h*mp.nint(inv(mp.mpf(1)/10)/h))
        ts = inv(y + 1j*a)
        lo, hi = mp.re(ts) - 10*h, mp.re(ts) + 10*h
        for alpha, K in ((-2, lambda r: a/mp.pi/((y - r)**2 + a**2)), (-1, lambda r: 1/mp.sqrt((y - r)**2 + a**2))):
            Kt = lambda t: K(phi(t))*dphi(t)
            u = lambda t: Kt(t)/((t - mp.re(ts))**2 + mp.im(ts)**2)**(mp.mpf(alpha)/2)
            cells = [', '.join('%.0e' % tail(cheb_coeffs(F, lo, hi, n)) for n in (8, 16, 32)) for F in (u, Kt)]
            print('        %-6s lambda = %.2f, alpha = %d: u %s; K phi\' %s'
                  % (name, mp.im(ts)/h, alpha, cells[0], cells[1]))


def run_p2():
    """P2; returns kernel 3's sites (series, Abel-Plana, times) for P3."""
    jobs = [(alpha, d, l) for alpha in (-2, -1) for d in DELTAS for l in LAMS]
    res = dict(zip(jobs, pmap(site_job, jobs)))
    E = dict(zip(jobs, pmap(errs, [(Z, [b - a for a, b in zip(Z, Zd)]) for Z, Zd, _, _ in res.values()])))
    print('   P2 per-site moments Z_m(delta, lambda), m < 19, punctured, at 40 digits, against Abel-Plana with')
    print('      breakpoints, on delta in {%s} and the lambda below. Kernel 2: the shift identity'
          % ', '.join(mp.nstr(d, 2) for d in DELTAS))
    print('      Z_m = sum_l binom(m, l) delta^(m - l) [S_l(1 - delta) + (-1)^l S_l(1 + delta)] with the one-sided')
    print('      digamma forms S_l of L1 (40 + G digits). Kernel 3: the nodes 1 <= |j| < J directly, the rest from')
    print('      w = sum_q rho^q P_q(delta/rho) x^(-q - 1) with Hurwitz constants, less int_(-J)^J x^m w dx in closed')
    print('      form, rho = |delta + i lambda|, J = max(2, ceil(2 rho)). Largest over delta: moments')
    print('      max_m |dZ_m|/max(|Z_m|, 1), weights max|dd|/max|d| over k <= 10 and k <= 19')
    print('      lambda   kernel 2: moments  k <= 10  k <= 19    kernel 3: moments  k <= 10  k <= 19')
    for l in LAMS:
        cells = []
        for alpha in (-2, -1):
            e = [max(E[(alpha, d, l)][i] for d in DELTAS) for i in range(3)]
            cells.append('          %.0e    %.0e    %.0e' % tuple(e))
        print('      %-8s %s      %s' % (mp.nstr(l, 2), cells[0], cells[1]))
    fewer = dict(zip(jobs, pmap(fewer_job, [(j, res[j][0]) for j in jobs])))
    print('      moments by Abel-Plana without breakpoints / with the tail split at t = lambda only, largest')
    print('      over delta, lambda = %s:' % ', '.join(mp.nstr(l, 2) for l in LAMS))
    for alpha, kernel in ((-2, 2), (-1, 3)):
        cells = [' '.join('%.0e' % max(fewer[(alpha, d, l)][i] for d in DELTAS) for l in LAMS) for i in (0, 1)]
        print('        kernel %d  %s  /  %s' % (kernel, cells[0], cells[1]))
    t = {alpha: [res[j][2] for j in jobs if j[0] == alpha] for alpha in (-2, -1)}
    td = [res[j][3] for j in jobs]
    Z = res[jobs[0]][0]
    ts = []
    for k in (10, 19):
        t0 = time.time()
        weights(Z, s_plus(k))
        ts.append(time.time() - t0)
    print('      time per site: kernel 2 closed forms %.0f to %.0f ms, kernel 3 series %.0f to %.0f ms,'
          % (1e3*min(t[-2]), 1e3*max(t[-2]), 1e3*min(t[-1]), 1e3*max(t[-1])))
    print('      Abel-Plana %.1f to %.1f s; one solve for the weights %.0f ms (k = 10), %.0f ms (k = 19)'
          % (min(td), max(td), 1e3*ts[0], 1e3*ts[1]))
    return {j[1:]: res[j] for j in jobs if j[0] == -1}


def run_p3(sites):
    half = mp.mpf(1)/2
    lam_nodes = {n: cheb(n, 0, LAM_MAX) for n in NS_LAM}
    delta_nodes = {n: cheb(n, 0, half) for n in NS_DELTA}
    tensor_nodes = {nt: (cheb(nt[0], 0, half), cheb(nt[1], 0, LAM_MAX)) for nt in TENSORS}
    lam_fixed = (mp.mpf(10)**-4, mp.mpf(1), mp.mpf(LAM_MAX))
    rng = random.Random(6)
    rand = []
    for i in range(N_RANDOM):   # lambda log-uniform on [1e-4, 6] for odd i, uniform on [0, 6] for even i
        lam = mp.mpf(10)**rng.uniform(-4, float(mp.log10(LAM_MAX))) if i % 2 else mp.mpf(rng.uniform(0, LAM_MAX))
        rand.append((mp.mpf(rng.uniform(-0.5, 0.5)), lam))
    pts = [(half, x) for n in NS_LAM for x in lam_nodes[n][0]] + [(half, x) for x in LAM_TESTS]
    pts += [(x, l) for l in lam_fixed for n in NS_DELTA for x in delta_nodes[n][0]]
    pts += [(x, l) for l in lam_fixed for x in DELTA_TESTS]
    store = [(mp.mpf(3)/10, l) for l in LAMS]   # the float64 storage loss alone
    pts += [(x, l) for (xd, xl) in tensor_nodes.values() for x in xd[0] for l in xl[0]] + rand + store
    pts = list(dict.fromkeys(pts))
    res = dict(zip(pts, pmap(series_job, pts)))
    Z = {p: v[0] for p, v in res.items()}
    jobs, keys = [], []

    def add(key, Zex, Zint):
        jobs.append((Zex, [a - b for a, b in zip(Zint, Zex)]))
        keys.append(key)

    for J in J_LAM:
        for n in NS_LAM:
            xs, ws = lam_nodes[n]
            vals = [analytic_part(Z[(half, x)], half, x, J) for x in xs]
            for l in LAM_TESTS:
                A = bary(l, xs, ws, vals)
                add(('lam', J, n), Z[(half, l)], [a + x + e for a, x, e in zip(A, near(half, l, J), log_part(half, l))])
    for l in lam_fixed:
        for n in NS_DELTA:
            xs, ws = delta_nodes[n]
            vals = [analytic_part(Z[(x, l)], x, l, J_TAB) for x in xs]
            for d in DELTA_TESTS:
                A = bary(d, xs, ws, vals)
                add(('delta', l, n), Z[(d, l)], [a + x + e for a, x, e in zip(A, near(d, l, J_TAB), log_part(d, l))])
    for p in store:
        A = analytic_part(Z[p], *p, J_TAB)
        add(('store64', p[1]), Z[p], [f64(a) + x + e for a, x, e in zip(A, near(*p, J_TAB), log_part(*p))])
    tables, t_table = {}, []
    for nt, ((ds, wd), (ls, wl)) in tensor_nodes.items():
        vals = [[analytic_part(Z[(x, l)], x, l, J_TAB) for l in ls] for x in ds]
        tables[nt] = (ds, wd, ls, wl, vals)
        tab64 = (ds, wd, ls, wl, [[[f64(v) for v in A] for A in row] for row in vals])
        for p in rand:
            t0 = time.time()
            add(('series', nt), Z[p], from_table(tables[nt], *p))
            t_table.append((nt, time.time() - t0))
            add(('float64', nt), Z[p], from_table(tab64, *p))
        for p, (Zs, Zd, _, _) in sites.items():
            jobs.append((Zs, [a - b for a, b in zip(from_table(tables[nt], *p), Zd)]))
            keys.append(('plana', nt))
    worst = {}
    for key, e in zip(keys, pmap(errs, jobs)):
        worst[key] = [max(a, b) for a, b in zip(worst.get(key, (0, 0, 0)), e)]
    t_series = sorted(v[1] for v in res.values())
    t_direct = [v[3] for v in sites.values()]
    print('   P3 kernel 3 on a table: Chebyshev in (delta, lambda) of A_m = Z_m - N_m - E_m, N_m the nodes')
    print('      1 <= |j| < J, E_m = 2 log(lambda) sum_p binom(m, 2p) delta^(m - 2p) (-lambda^2)^p binom(2p, p)/4^p')
    print('      the log part. A_m is analytic in delta and lambda^2, first singular at lambda = +-i(J - |delta|), and')
    print('      A_m(-delta) = (-1)^m A_m(delta). Exact values from the series of P2; errors moments / weights')
    print('      k <= 10 / weights k <= 19 as in P2')
    print('      in lambda on [0, 6] at delta = 1/2, largest over %d lambda in [1e-4, 5.95]' % len(LAM_TESTS))
    print(('      J   ' + ''.join('%-20s' % ('n = %d' % n) for n in NS_LAM)).rstrip())
    for J in J_LAM:
        print('      %d   ' % J + '   '.join('%.0e %.0e %.0e' % tuple(worst[('lam', J, n)]) for n in NS_LAM))
    print('      in delta on [0, 1/2], J = %d, largest over %d delta in [0, 1/2]' % (J_TAB, len(DELTA_TESTS)))
    print(('      lambda  ' + ''.join('%-20s' % ('n = %d' % n) for n in NS_DELTA)).rstrip())
    for l in lam_fixed:
        print('      %-7s ' % mp.nstr(l, 1) + '   '.join('%.0e %.0e %.0e' % tuple(worst[('delta', l, n)])
                                                   for n in NS_DELTA))
    print('      tensor tables, J = %d, on [0, 1/2] x [0, 6]: errors at %d random points against the series, at the'
          % (J_TAB, N_RANDOM))
    print('      %d points of P2 against Abel-Plana, and at the random points with the table rounded to float64;'
          % len(sites))
    print('      build time from the series on one core, and estimated for Abel-Plana (%.1f s per site in P2)'
          % (sum(t_direct)/len(t_direct)))
    print('      n_delta x n_lambda  values  build: series  Abel-Plana  vs series            vs Abel-Plana'
          '        float64 table')
    for nt in TENSORS:
        (ds, _), (ls, _) = tensor_nodes[nt]
        build = sum(res[(x, l)][1] for x in ds for l in ls)
        print('      %2d x %-2d             %-6d  %5.0f s        %4.0f min    %-20s %-20s %s'
              % (nt[0], nt[1], nt[0]*nt[1]*M, build, len(ds)*len(ls)*sum(t_direct)/len(t_direct)/60,
                 '%.0e %.0e %.0e' % tuple(worst[('series', nt)]), '%.0e %.0e %.0e' % tuple(worst[('plana', nt)]),
                 '%.0e %.0e %.0e' % tuple(worst[('float64', nt)])))
    print('      time per site at 40 digits: from the tables %s ms; from the series %.0f to %.0f ms, median %.0f ms'
          % (', '.join('%.0f' % (1e3*max(t for n, t in t_table if n == nt)) for nt in TENSORS),
             1e3*t_series[0], 1e3*t_series[-1], 1e3*t_series[len(t_series)//2]))
    print('      float64 storage alone: the exact A_m rounded to double, at delta = 0.3. For large lambda A_m grows')
    print('      like lambda^m, while Z_m, m >= 1, is of order e^(-2 pi lambda) lambda^m')
    print(('      lambda   ' + ''.join('%-8s' % mp.nstr(l, 2) for l in LAMS)).rstrip())
    for i, label in ((1, 'k <= 10'), (2, 'k <= 19')):
        print('      %-8s ' % label + '   '.join('%.0e' % worst[('store64', l)][i] for l in LAMS))


def run_refs():
    """P4's references by quadrature, checked against another form; returns them."""
    names = list(P4_KERNELS)
    rjobs = [(n, c, y) for n in names for c in CS for y in YS]
    refs = dict(zip(rjobs, pmap(ref_job, rjobs)))
    print('   references of P4 at y = 0.3 and 1.7, c = %s: quadrature on [0, inf) with breakpoints at y +- c 10^i'
          % ', '.join(mp.nstr(c, 1) for c in CS))
    print('   against another form at 50 digits:')
    for name in names:
        diff = max(abs(refs[j][0] - refs[j][1])/abs(refs[j][1]) for j in rjobs if j[0] == name)
        print('      %-15s %-39s max rel diff %.0e' % (name, P4_KERNELS[name]['ref_name'], diff))
    return {j: refs[j][0] for j in rjobs}


def run_p4(refs):
    names = list(P4_KERNELS)
    ljobs = [(n, c, th, y, h, refs[(n, c, y)]) for n in names for c in CS for th in THETAS for y in YS
             for h in H_ORDER]
    res = dict(zip([j[:5] for j in ljobs], pmap(log_job, ljobs)))
    hs = '1/%d .. 1/%d' % (1/H_ORDER[0], 1/H_ORDER[-1])
    print('   P4 end to end on Log grids r = y e^((j + theta) h) on [1e-12, 9], outputs y = %s on a node'
          % ', '.join(mp.nstr(y, 2) for y in YS))
    print('      (theta = 0) or midway (theta = 1/2), f = r^2 exp(-r^2), h = %s. Site: the node nearest Re t*,' % hs)
    print('      t* = log(y + ic), a or eps = c; T leaves it out; C = sum_S+ d_l h K phi\' f/w(l) with')
    print('      w(l) = ((l - delta)^2 + lambda^2)^(alpha/2), d from the per-site moments of P2')
    print('      (lambda, delta) of the site at h = %s:' % hs)
    for c in CS:
        for th in THETAS:
            for y in YS:
                print('        c = %-6s theta = %-3s y = %-3s ' % (mp.nstr(c, 1), mp.nstr(th, 1), mp.nstr(y, 2))
                      + ' '.join('(%.2g, %+.2f)' % (res[(names[0], c, th, y, h)]['lam'],
                                                    res[(names[0], c, th, y, h)]['delta']) for h in H_ORDER))
    for name in names:
        K = P4_KERNELS[name]
        print('      kernel %s: errors against the reference, largest over y; float64 rounding largest over h and y'
              % name)
        print('      c      theta  k  expected: last two observed orders (err at h = 1/%d)  naive64  merged64'
              % (1/H_ORDER[-1]))
        for c in CS:
            for th in THETAS:
                for k in KS:
                    e = [max(res[(name, c, th, y, h)][k]['mpmath'] for y in YS) for h in H_ORDER]
                    f = [max(res[(name, c, th, y, h)][k][v] for y in YS for h in H_ORDER)
                         for v in ('naive64', 'merged64')]
                    print('      %-6s %-5s %2d  %-50s %.0e    %.0e'
                          % (mp.nstr(c, 1), mp.nstr(th, 1), k, order_cell(e, H_ORDER, k + K['expect']), f[0], f[1]))
        plain = [max(res[(name, c, th, y, h)]['plain'] for c in CS for th in THETAS for y in YS) for h in H_ORDER]
        t = [res[(name, c, th, y, h)]['time'] for c in CS for th in THETAS for y in YS for h in H_ORDER]
        print('      trapezoidal rule alone (T with the site node, no C), largest error: %.0e at h = 1/%d, %.0e at'
              ' 1/%d;' % (plain[0], 1/H_ORDER[0], plain[-1], 1/H_ORDER[-1]))
        print('      time for the site\'s moments %.0f to %.0f ms' % (1e3*min(t), 1e3*max(t)))
    qjobs = [(n, lam, th, y) for n in names for lam in REACH_LAMS for th in THETAS for y in YS]
    reach = dict(zip(qjobs, pmap(reach_job, qjobs)))
    print('      reach: the trapezoidal rule alone at h = 1/%d with c = y tan(lambda h), so that the point lies lambda'
          % (1/H_REACH))
    print('      steps from the axis; largest error over theta and y, against 2 exp(-2 pi lambda)')
    print('      lambda  2 exp(-2 pi lambda)  kernel 2  kernel 3')
    for lam in REACH_LAMS:
        e = [max(reach[(n, lam, th, y)] for th in THETAS for y in YS) for n in names]
        print('      %-7d %.0e                %.0e     %.0e' % (lam, 2*mp.exp(-2*mp.pi*lam), e[0], e[1]))


def run():
    print('P. Item 6: complex points on mapped grids (kernels 2 and 3 on Log, Sinh, Atomic), per site and on a table')
    refs = run_refs()
    run_p1()
    sites = run_p2()
    run_p3(sites)
    run_p4(refs)
```

- [ ] **Step 3: Run it**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py P > out_p.txt 2>&1; cat out_p.txt`
Expected, in about 2 minutes:

```text
P. Item 6: complex points on mapped grids (kernels 2 and 3 on Log, Sinh, Atomic), per site and on a table
   references of P4 at y = 0.3 and 1.7, c = 0.0001, 0.01: quadrature on [0, inf) with breakpoints at y +- c 10^i
   against another form at 50 digits:
      2 Lorentzian    the Faddeeva form less the mirror part  max rel diff 8e-42
      3 soft Coulomb  r = y + eps sinh v                      max rel diff 5e-42
   P1 where the maps put y + ia: t* = phi^-1(y + ia), lambda = Im t*/h, delta = Re t*/h - s, s the node
      nearest Re t*; outputs y on the nodes (theta = 0) nearest the values shown; h = 0.02, r0 = 1e-6 (Log)
      or 0.01, t0 = 0; cells: lambda, delta
      a      grid    y ~ 0           y ~ 1e-3        y ~ 0.01        y ~ 0.1         y ~ 1           y ~ 10
      0.0001 Log     -               5.02, +0.25     0.495, +0.00    0.0496, +0.00   0.00498, +0.00  0.000499, +0.00
      0.0001 Sinh    0.5, +0.00      0.498, +0.00    0.354, +0.00    0.0497, +0.00   0.00499, +0.00  0.0005, +0.00
      0.0001 Atomic  0.5, +0.00      0.452, +0.00    0.248, +0.00    0.0454, +0.00   0.00493, +0.00  0.000504, +0.00
      0.01   Log     -               73.6, -0.24     39, +0.09       4.95, +0.25     0.498, +0.00    0.0499, +0.00
      0.01   Sinh    78.5, +0.00     62.9, -0.05     33.3, +0.01     4.95, +0.24     0.499, +0.00    0.05, +0.00
      0.01   Atomic  39.3, +0.33     36.8, -0.05     23, -0.49       4.52, +0.20     0.493, +0.00    0.0504, +0.00
      lambda < 6, where the site needs weights (e^(-2 pi 6) = 4e-17), for y above
        a = 0.0001 Log 0.00083, Sinh 0, Atomic 0
        a = 0.01   Log 0.083, Sinh 0.082, Atomic 0.073
      Log and Atomic: t* - t_y = log(1 + ia/Y), Y = y or r0 + y, so lambda = atan(a/Y)/h <= pi/(2h) = 78.5,
      and Re t* - t_y = -log(cos(h lambda)) = h^2 lambda^2/2 + .., 0.36 steps at lambda = 6: delta is theta
      plus that, reduced to [-1/2, 1/2]. Sinh: the same for y >> r0, and lambda = a/(h (r0^2 + y^2)^(1/2)),
      delta = theta for a << r0; at y = 0, a >= r0 the point lies on the cut of asinh, at Im t* = pi/2.
      the split, a = 1e-3, output on the node nearest y = 0.1: Chebyshev coefficients on Re t* +- 10h of
      u = K phi'/|t - t*|^alpha and of K phi'; the largest of the last four against the largest, n = 8, 16, 32:
        Log    lambda = 0.50, alpha = -2: u 4e-07, 6e-21, 2e-40; K phi' 5e-01, 2e-01, 9e-02
        Log    lambda = 0.50, alpha = -1: u 1e-07, 5e-22, 1e-40; K phi' 2e-01, 8e-02, 2e-02
        Sinh   lambda = 0.50, alpha = -2: u 5e-07, 4e-21, 6e-41; K phi' 5e-01, 2e-01, 9e-02
        Sinh   lambda = 0.50, alpha = -1: u 1e-07, 7e-22, 3e-41; K phi' 2e-01, 8e-02, 2e-02
        Atomic lambda = 0.45, alpha = -2: u 4e-07, 6e-21, 8e-41; K phi' 5e-01, 2e-01, 9e-02
        Atomic lambda = 0.45, alpha = -1: u 1e-07, 5e-22, 7e-41; K phi' 2e-01, 8e-02, 2e-02
   P2 per-site moments Z_m(delta, lambda), m < 19, punctured, at 40 digits, against Abel-Plana with
      breakpoints, on delta in {0.0, 0.1, 0.37, 0.5, -0.44} and the lambda below. Kernel 2: the shift identity
      Z_m = sum_l binom(m, l) delta^(m - l) [S_l(1 - delta) + (-1)^l S_l(1 + delta)] with the one-sided
      digamma forms S_l of L1 (40 + G digits). Kernel 3: the nodes 1 <= |j| < J directly, the rest from
      w = sum_q rho^q P_q(delta/rho) x^(-q - 1) with Hurwitz constants, less int_(-J)^J x^m w dx in closed
      form, rho = |delta + i lambda|, J = max(2, ceil(2 rho)). Largest over delta: moments
      max_m |dZ_m|/max(|Z_m|, 1), weights max|dd|/max|d| over k <= 10 and k <= 19
      lambda   kernel 2: moments  k <= 10  k <= 19    kernel 3: moments  k <= 10  k <= 19
      0.0001             1e-38    3e-41    3e-41                5e-39    4e-40    5e-40
      0.01               1e-38    1e-41    2e-41                5e-38    1e-38    1e-38
      0.3                2e-38    2e-41    2e-41                6e-38    4e-38    4e-38
      1.0                1e-38    1e-38    1e-38                3e-39    1e-39    2e-39
      3.0                5e-40    2e-41    3e-41                2e-39    2e-41    2e-41
      6.0                2e-39    3e-41    3e-41                2e-36    3e-41    3e-41
      moments by Abel-Plana without breakpoints / with the tail split at t = lambda only, largest
      over delta, lambda = 0.0001, 0.01, 0.3, 1.0, 3.0, 6.0:
        kernel 2  9e+00 3e-09 4e-41 2e-41 2e-35 3e-19  /  9e+00 3e-09 4e-41 2e-41 2e-41 1e-40
        kernel 3  2e+00 2e-10 2e-41 1e-41 3e-36 2e-20  /  2e+00 2e-10 2e-41 1e-41 4e-41 2e-36
      time per site: kernel 2 closed forms 13 to 35 ms, kernel 3 series 23 to 166 ms,
      Abel-Plana 5.3 to 8.9 s; one solve for the weights 3 ms (k = 10), 14 ms (k = 19)
   P3 kernel 3 on a table: Chebyshev in (delta, lambda) of A_m = Z_m - N_m - E_m, N_m the nodes
      1 <= |j| < J, E_m = 2 log(lambda) sum_p binom(m, 2p) delta^(m - 2p) (-lambda^2)^p binom(2p, p)/4^p
      the log part. A_m is analytic in delta and lambda^2, first singular at lambda = +-i(J - |delta|), and
      A_m(-delta) = (-1)^m A_m(delta). Exact values from the series of P2; errors moments / weights
      k <= 10 / weights k <= 19 as in P2
      in lambda on [0, 6] at delta = 1/2, largest over 12 lambda in [1e-4, 5.95]
      J   n = 24              n = 32              n = 40              n = 48
      2   6e-04 3e-08 3e-08   2e-06 3e-11 3e-11   3e-09 8e-14 8e-14   8e-12 5e-16 5e-16
      3   9e-04 3e-10 3e-10   6e-07 8e-14 8e-14   2e-10 1e-17 1e-17   1e-13 1e-20 1e-20
      4   1e-03 1e-11 1e-11   1e-07 3e-16 3e-16   3e-11 7e-20 7e-20   8e-16 3e-24 3e-24
      5   3e-03 1e-12 1e-12   2e-08 4e-18 4e-18   1e-12 4e-22 4e-22   4e-17 1e-26 1e-26
      in delta on [0, 1/2], J = 4, largest over 8 delta in [0, 1/2]
      lambda  n = 8               n = 10              n = 12              n = 14              n = 16
      0.0001  2e-03 1e-11 1e-10   4e-06 7e-15 8e-14   1e-08 5e-18 3e-17   9e-12 5e-21 6e-21   1e-13 5e-24 5e-24
      1.0     3e-04 1e-10 2e-10   7e-07 5e-14 2e-13   9e-10 1e-17 1e-16   4e-13 2e-20 4e-20   2e-15 2e-23 2e-23
      6.0     3e+05 4e-09 8e-05   1e+02 3e-17 2e-08   3e-02 1e-20 3e-12   2e-06 5e-24 2e-16   7e-11 9e-28 4e-21
      tensor tables, J = 4, on [0, 1/2] x [0, 6]: errors at 24 random points against the series, at the
      30 points of P2 against Abel-Plana, and at the random points with the table rounded to float64;
      build time from the series on one core, and estimated for Abel-Plana (7.3 s per site in P2)
      n_delta x n_lambda  values  build: series  Abel-Plana  vs series            vs Abel-Plana        float64 table
      12 x 32             7296       15 s          47 min    1e-02 3e-16 1e-12    3e-02 9e-16 3e-12    1e-02 1e-12 3e-12
      16 x 40             12160      17 s          78 min    2e-11 2e-20 2e-20    1e-10 2e-19 2e-19    2e-03 1e-12 1e-12
      20 x 48             18240      23 s         116 min    3e-16 9e-25 9e-25    8e-16 3e-24 3e-24    1e-03 1e-12 3e-12
      time per site at 40 digits: from the tables 16, 23, 32 ms; from the series 10 to 169 ms, median 26 ms
      float64 storage alone: the exact A_m rounded to double, at delta = 0.3. For large lambda A_m grows
      like lambda^m, while Z_m, m >= 1, is of order e^(-2 pi lambda) lambda^m
      lambda   0.0001  0.01    0.3     1.0     3.0     6.0
      k <= 10  2e-16   4e-16   9e-16   2e-15   3e-15   8e-13
      k <= 19  3e-16   8e-16   9e-16   2e-15   3e-15   9e-12
   P4 end to end on Log grids r = y e^((j + theta) h) on [1e-12, 9], outputs y = 0.3, 1.7 on a node
      (theta = 0) or midway (theta = 1/2), f = r^2 exp(-r^2), h = 1/16 .. 1/128. Site: the node nearest Re t*,
      t* = log(y + ic), a or eps = c; T leaves it out; C = sum_S+ d_l h K phi' f/w(l) with
      w(l) = ((l - delta)^2 + lambda^2)^(alpha/2), d from the per-site moments of P2
      (lambda, delta) of the site at h = 1/16 .. 1/128:
        c = 0.0001 theta = 0.0 y = 0.3 (0.0053, +0.00) (0.011, +0.00) (0.021, +0.00) (0.043, +0.00)
        c = 0.0001 theta = 0.0 y = 1.7 (0.00094, +0.00) (0.0019, +0.00) (0.0038, +0.00) (0.0075, +0.00)
        c = 0.0001 theta = 0.5 y = 0.3 (0.0053, -0.50) (0.011, -0.50) (0.021, -0.50) (0.043, -0.50)
        c = 0.0001 theta = 0.5 y = 1.7 (0.00094, -0.50) (0.0019, -0.50) (0.0038, -0.50) (0.0075, -0.50)
        c = 0.01   theta = 0.0 y = 0.3 (0.53, +0.01) (1.1, +0.02) (2.1, +0.04) (4.3, +0.07)
        c = 0.01   theta = 0.0 y = 1.7 (0.094, +0.00) (0.19, +0.00) (0.38, +0.00) (0.75, +0.00)
        c = 0.01   theta = 0.5 y = 0.3 (0.53, -0.49) (1.1, -0.48) (2.1, -0.46) (4.3, -0.43)
        c = 0.01   theta = 0.5 y = 1.7 (0.094, -0.50) (0.19, -0.50) (0.38, -0.50) (0.75, -0.50)
      kernel 2 Lorentzian: errors against the reference, largest over y; float64 rounding largest over h and y
      c      theta  k  expected: last two observed orders (err at h = 1/128)  naive64  merged64
      0.0001 0.0    2  1:  1.05  1.10 (1e-06) ok                          2e-14    2e-16
      0.0001 0.0    6  5:  5.05  5.10 (2e-15) ok                          2e-14    3e-16
      0.0001 0.0   10  9:  8.97  9.01 (3e-20) ok                          2e-14    4e-16
      0.0001 0.5    2  1:  2.25  2.16 (6e-05) ok                          4e-16    2e-16
      0.0001 0.5    6  5:  6.96  6.89 (2e-12) ok                          2e-16    2e-16
      0.0001 0.5   10  9:  9.80  9.96 (2e-17) ok                          4e-16    2e-16
      0.01   0.0    2  1:  2.09  3.54 (8e-07) ok                          2e-15    1e-15
      0.01   0.0    6  5:  5.97  6.92 (4e-15) ok                          2e-15    1e-15
      0.01   0.0   10  9:  9.85 10.84 (2e-19) ok                          2e-15    1e-15
      0.01   0.5    2  1:  3.88  6.74 (4e-07) ok                          1e-15    1e-15
      0.01   0.5    6  5:  7.88  8.88 (1e-13) ok                          1e-15    1e-15
      0.01   0.5   10  9: 10.69 11.82 (2e-18) ok                          1e-15    1e-15
      trapezoidal rule alone (T with the site node, no C), largest error: 3e+02 at h = 1/16, 4e+01 at 1/128;
      time for the site's moments 19 to 31 ms
      kernel 3 soft Coulomb: errors against the reference, largest over y; float64 rounding largest over h and y
      c      theta  k  expected: last two observed orders (err at h = 1/128)  naive64  merged64
      0.0001 0.0    2  2:  2.01  2.03 (1e-06) ok                          1e-14    4e-16
      0.0001 0.0    6  6:  5.99  6.00 (7e-14) ok                          2e-14    5e-16
      0.0001 0.0   10  10:  9.97  9.99 (2e-19) ok                         1e-14    4e-16
      0.0001 0.5    2  2:  2.38  2.47 (2e-05) ok                          4e-16    5e-16
      0.0001 0.5    6  6:  5.49  6.00 (3e-12) ok                          4e-16    4e-16
      0.0001 0.5   10  10: 10.17 10.25 (1e-17) ok                         4e-16    4e-16
      0.01   0.0    2  2:  2.86  4.25 (3e-08) ok                          5e-16    3e-16
      0.01   0.0    6  6:  6.65  7.64 (2e-14) ok                          4e-16    4e-16
      0.01   0.0   10  10: 10.61 11.52 (5e-20) ok                         5e-16    3e-16
      0.01   0.5    2  2:  7.02  3.55 (9e-09) ok                          6e-16    6e-16
      0.01   0.5    6  6:  6.69  8.36 (6e-14) ok                          7e-16    7e-16
      0.01   0.5   10  10: 11.30 12.38 (3e-19) ok                         7e-16    7e-16
      trapezoidal rule alone (T with the site node, no C), largest error: 5e+01 at h = 1/16, 6e+00 at 1/128;
      time for the site's moments 13 to 88 ms
      reach: the trapezoidal rule alone at h = 1/32 with c = y tan(lambda h), so that the point lies lambda
      steps from the axis; largest error over theta and y, against 2 exp(-2 pi lambda)
      lambda  2 exp(-2 pi lambda)  kernel 2  kernel 3
      2       7e-06                7e-06     7e-07
      3       1e-08                1e-08     1e-09
      4       2e-11                1e-11     1e-12
      5       5e-14                4e-14     2e-15
      6       8e-17                1e-16     9e-18
      7       2e-19                1e-19     1e-20
```

Every order row of P4 ends in `ok`. In P1, `-` marks the output $y \approx 0$, which the Log grid does not have. The times vary from run to run: in the two lines that start with `time per site` and the line after the first of them, in the line that starts with `build time`, in the two `build` columns of the tensor tables, and in the lines that start with `time for the site's moments`. Every other line must match.

- [ ] **Step 4: Record the numbers in the notes**

In `notes/end-corrections.md`, Section 8, replace `Chebyshev in a parameter for gaps that change at many sites (math to check)` with `per site from closed forms at complex points on mapped grids (under 0.2 s per site; check P, Section 12.7)`.

In Section 11, replace `which is the weight engine's class "Chebyshev in a parameter".` with `so Chebyshev tables in that position can serve, as check P showed for complex points on grids (Section 12.7).`

Append to notes Section 12, after Section 12.6:

```markdown
### 12.7 Complex points on mapped grids (check P, math item 6)

**Question.** On Log, Sinh and Atomic grids the complex points of kernels 2 and 3 land at $\tau = \varphi^{-1}(y + \mathrm{i} a)$ in the grid variable $t$, $\lambda = \lvert \operatorname{Im} \tau \rvert / h$ steps from the axis and at an offset $\delta$ from the nearest node. Math item 6 asks whether their moments can come from Chebyshev interpolation in $(\delta, \lambda)$, one table per factor structure, and checks the interpolated moments against direct ones. If not, those kernel and grid pairs leave v1. The check also asks whether a table is needed at all: variant A computes each site's moments directly from closed forms, variant B interpolates them from a table.

**Setup.** At 40 digits:

- **P1** maps $y + \mathrm{i} a$ with the $\varphi^{-1}$ of each grid at $h = 0.02$, for outputs from $y \approx 0$ to $10$ and $a = 10^{-4}$ and $0.01$, and prints $\lambda$ and $\delta$. It also checks the split: the weights hold $\lvert t - \tau \rvert^{\alpha}$ exactly, with $\alpha = -2$ for the pole pair of kernel 2 and $-1$ for the branch pair of kernel 3, so $u = K \varphi' / \lvert t - \tau \rvert^{\alpha}$ should be smooth near the site.
- **P2** computes the punctured moments $Z_m(\delta, \lambda)$ of a site, $m < 19$, directly. Kernel 2 takes the one-sided digamma forms of check L, with its guard digits, shifted by $\delta$. Kernel 3 takes the nodes $1 \le \lvert j \rvert < J$ directly and the rest from a Legendre series in $\rho = \lvert \delta + \mathrm{i} \lambda \rvert$ with Hurwitz constants, $J = \max(2, \lceil 2\rho \rceil)$. Both are compared with Abel-Plana with breakpoints, for $\delta$ in $\{0, 0.1, 0.37, 0.5, -0.44\}$ and $\lambda = 10^{-4}$ to $6$.
- **P3** interpolates the moments of kernel 3, less the nodes $1 \le \lvert j \rvert < J$ and the log part, with Chebyshev polynomials in $\lambda$ on $[0, 6]$, in $\delta$ on $[0, \tfrac12]$, and as tensor tables on $[0, \tfrac12] \times [0, 6]$, and compares them with the series of P2 and with Abel-Plana. The remainder $A_m$ is analytic in $\delta$ and $\lambda^2$, with its first singularity at $\lambda = \pm \mathrm{i} (J - \lvert \delta \rvert)$.
- **P4** runs both kernels end to end on Log grids $r = y e^{(j + \theta) h}$ on $[10^{-12}, 9]$, with $f = r^2 e^{-r^2}$, outputs $y = 0.3$ and $1.7$ on a node ($\theta = 0$) or midway ($\theta = \tfrac12$), $h = 1/16$ to $1/128$, and $a$ or $\varepsilon = 10^{-4}$ and $0.01$. The site is the node nearest $\operatorname{Re} \tau$, $T$ leaves it out, and $C$ uses the weights from the moments of P2. P4 also measures the reach at $h = 1/32$: the trapezoidal rule alone, with the point $\lambda$ steps from the axis, against $2 e^{-2\pi\lambda}$.

The references of P4 are quadrature on $[0, \infty)$ with breakpoints. They agree to $8 \times 10^{-42}$ with the Faddeeva form less its part on $r < 0$ (kernel 2), and to $5 \times 10^{-42}$ with quadrature after $r = y + \varepsilon \sinh v$ (kernel 3).

Tensor tables of $A_m$ for kernel 3, $J = 4$: errors at 24 random points against the series, at the 30 points of P2 against Abel-Plana, and at the random points with the table rounded to float64. Each cell gives the moments; the weights for $k \le 10$; the weights for $k \le 19$:

| $n_\delta \times n_\lambda$ | against the series | against Abel-Plana | float64 table |
|---|---|---|---|
| $12 \times 32$ | $1 \times 10^{-2}$; $3 \times 10^{-16}$; $1 \times 10^{-12}$ | $3 \times 10^{-2}$; $9 \times 10^{-16}$; $3 \times 10^{-12}$ | $1 \times 10^{-2}$; $1 \times 10^{-12}$; $3 \times 10^{-12}$ |
| $16 \times 40$ | $2 \times 10^{-11}$; $2 \times 10^{-20}$; $2 \times 10^{-20}$ | $1 \times 10^{-10}$; $2 \times 10^{-19}$; $2 \times 10^{-19}$ | $2 \times 10^{-3}$; $1 \times 10^{-12}$; $1 \times 10^{-12}$ |
| $20 \times 48$ | $3 \times 10^{-16}$; $9 \times 10^{-25}$; $9 \times 10^{-25}$ | $8 \times 10^{-16}$; $3 \times 10^{-24}$; $3 \times 10^{-24}$ | $1 \times 10^{-3}$; $1 \times 10^{-12}$; $3 \times 10^{-12}$ |

- **The offset changes from output to output.** On Log and Atomic grids $\tau - t_y = \log(1 + \mathrm{i} a/Y)$ with $Y = y$ or $r_0 + y$, so $\lambda = \arctan(a/Y)/h$, at most $\pi/(2h)$, and $\operatorname{Re} \tau$ lies $-\log \cos(h \lambda) / h \approx h \lambda^2 / 2$ steps past the output: $0.36$ steps at $\lambda = 6$. So $\delta$ is $\theta$ plus a drift that changes with $y$, and no table in $n$ applies. Sinh grids behave the same way for $y \gg r_0$; at $y = 0$ with $a \ge r_0$ the point lies on the cut of $\operatorname{asinh}$. A site needs weights while $\lambda < 6$ ($e^{-12\pi} = 4 \times 10^{-17}$): at $a = 0.01$ for $y$ above 0.083 (Log), 0.082 (Sinh) and 0.073 (Atomic), and at $a = 10^{-4}$ for $y$ above 0.00083 on Log and for every $y$ on Sinh and Atomic.
- **The split holds on all three maps.** At $a = 10^{-3}$ and the output nearest $y = 0.1$ ($\lambda = 0.45$ to $0.50$), the Chebyshev coefficients of $u$ on $\operatorname{Re} \tau \pm 10 h$ fall to $5 \times 10^{-7}$, $6 \times 10^{-21}$ and $2 \times 10^{-40}$ of the largest at $n = 8$, $16$ and $32$, while those of $K \varphi'$ stay at $5 \times 10^{-1}$, $2 \times 10^{-1}$ and $9 \times 10^{-2}$ (kernel 2).
- **Direct moments are exact and fast.** Against Abel-Plana, the moments of kernel 2 agree to $2 \times 10^{-38}$ and its weights to $1 \times 10^{-38}$; those of kernel 3 to $2 \times 10^{-36}$ and $4 \times 10^{-38}$, over all $\delta$ and $\lambda$. They take under 0.2 s per site, against 5 to 9 s by Abel-Plana.
- **Abel-Plana needs breakpoints in both integrals.** Without them the moments keep no digits at $\lambda = 10^{-4}$ (errors $9 \times 10^{0}$ and $2 \times 10^{0}$ for kernels 2 and 3) and about 19 at $\lambda = 6$ ($3 \times 10^{-19}$ and $2 \times 10^{-20}$). A split of the tail at $t = \lambda$ alone repairs $\lambda = 6$ ($1 \times 10^{-40}$ and $2 \times 10^{-36}$) but not $\lambda = 10^{-4}$. The head needs breakpoints near the real part of the point as well, where `mlib.plana` places them.
- **A table interpolates well.** The $20 \times 48$ table holds 18240 values and builds in under half a minute from the series, against an estimated two hours by Abel-Plana. In $\lambda$ alone the weights reach $10^{-15}$ with 32 nodes at $J = 4$ ($3 \times 10^{-16}$), in $\delta$ alone with 12 nodes for $k \le 10$ and 14 for $k \le 19$. The moments converge more slowly at large $\lambda$, where they cancel: at $\lambda = 6$ and 16 nodes in $\delta$ they are at $7 \times 10^{-11}$, while the weights for $k \le 19$ are at $4 \times 10^{-21}$. So a table is judged by its weights.
- **A table brings no speed-up.** At 40 digits a lookup costs about as much as the series. A float64 table would be faster, but it loses digits: its weights reach $1 \times 10^{-12}$ and $3 \times 10^{-12}$. Rounding the exact $A_m$ to double alone gives $8 \times 10^{-13}$ ($k \le 10$) and $9 \times 10^{-12}$ ($k \le 19$) at $\lambda = 6$, because $A_m$ grows like $\lambda^m$ while $Z_m$, $m \ge 1$, is of order $e^{-2\pi\lambda} \lambda^m$.
- **End to end on Log grids all 24 cells pass.** At $a = 10^{-4}$ and $\theta = 0$ kernel 2 has order $k - 1$ ($1.05$ to $1.10$, $5.05$ to $5.10$, $8.97$ to $9.01$), as on Uniform grids (Section 12.3), and kernel 3 has order $k$ ($2.01$ to $2.03$, $5.99$ to $6.00$, $9.97$ to $9.99$). With the site's node left out of $T$, the float64 rounding stays at or below $1 \times 10^{-15}$ (kernel 2) and $7 \times 10^{-16}$ (kernel 3); with it in $T$, it reaches $2 \times 10^{-14}$. The trapezoidal rule alone, with that node and no $C$, has errors of $3 \times 10^{2}$ and $5 \times 10^{1}$ at $h = 1/16$.
- **The reach of Section 12.6 holds on mapped grids.** The trapezoidal rule alone follows $2 e^{-2\pi\lambda}$ for kernel 2, from $7 \times 10^{-6}$ at $\lambda = 2$ to $1 \times 10^{-16}$ at $\lambda = 6$ (against $8 \times 10^{-17}$), and stays 9 to 25 times below it for kernel 3 ($9 \times 10^{-18}$ at $\lambda = 6$). So a site with $\lambda \ge 6$ needs no weights at $10^{-16}$.
- **Not run.** A complex site within reach of a grid end, or of its mirror under parity. This happens near the inner end when $a$ or $\varepsilon$ is below about $6 h r_0$, with $r_0$ the scale of a Sinh or Atomic grid or the first node of a Log grid: there $\lambda < 6$ at the end. The per-site moments carry over, since they depend only on $(\delta, \lambda)$, but that local problem needs the finite-sum route. P4 ran on Log grids only; Sinh and Atomic grids were checked through their maps (P1), not end to end.

**Verdict.** Math item 6 passes: a $20 \times 48$ Chebyshev table in $(\delta, \lambda)$ gives the weights of kernel 3 to $9 \times 10^{-25}$, so kernels 2 and 3 stay in v1 on Log, Sinh and Atomic grids. But v1 needs no table. Per-site closed forms (variant A) give the moments of both kernels to 40 digits, as fast as a 40-digit lookup, with nothing to build or ship: the shifted digamma forms for kernel 2 and the Legendre series for kernel 3. A plan computes one set per output whose point lies within reach (Section 12.6), which at $a = 0.01$ on a Log grid is every output above $y = 0.083$. Chebyshev in a parameter stays for panels (spec Section 19). A complex site within reach of a grid end was not run, and P4 ran on Log grids only.
```

- [ ] **Step 5: Check the quoted numbers against the output**

Run: `python3 numbers_in_outputs.py`
Expected: `466 numbers in Section 12; not in any output: none`.

- [ ] **Step 6: Update the spec**

In Section 3, after the sentence "For the Abel kernel with $k = 6$ and $h = 1/64$ it is $10^{-13}$ at every $n$ (check F).", add the sentence:

```markdown
The Lorentzian is the exception: with the output on a node and a fixed $a < h$, its error is proportional to $a/h$, so its observed order is $k - 1$ (checks L and P).
```

In Section 4.1, replace `closed forms (Hurwitz $\zeta$, $\zeta'$, digamma) for a single factor with unbounded sides;` with `closed forms (Hurwitz $\zeta$, $\zeta'$, digamma) for a single factor with unbounded sides, and for the complex points of kernels 2 and 3 (check P);`

In Section 4.1, after the sentence "It costs about $0.1$ s per moment.", add the sentences:

```markdown
Near a complex point $\xi_*$ of $w$ both integrals need breakpoints, the one over $[0, a]$ near $\operatorname{Re} \xi_*$ and the one over $t$ near $t = \lvert \operatorname{Im} \xi_* \rvert$. Without them the moments keep no digits at $\lvert \operatorname{Im} \xi_* \rvert = 10^{-4}$ and about 19 of 40 at $\lvert \operatorname{Im} \xi_* \rvert = 6$ (checks O and P).
```

In Section 4.2, replace:

```markdown
- on an Atomic grid it lies at $t = \ln(1 - y/r_0)$: between nodes for $y < r_0$, where the weights are computed per site, and $\pi/h$ steps off the axis for $y > r_0$, where universal weights serve (check N).
```

with:

```markdown
- on an Atomic grid it lies at $t = \ln(1 - y/r_0)$: between nodes for $y < r_0$, where the weights are computed per site, and $\pi/h$ steps off the axis for $y > r_0$, where universal weights serve (check N).

The complex points $y \pm \mathrm{i} a$ of kernels 2 and 3 ($a = \varepsilon$ for kernel 3) land at $\tau = \varphi^{-1}(y + \mathrm{i} a)$, $\lambda = \lvert \operatorname{Im} \tau \rvert / h$ steps from the axis. On Log and Atomic grids $\lambda = \arctan(a/Y)/h$, with $Y = y$ or $r_0 + y$, and $\operatorname{Re} \tau$ lies about $h \lambda^2 / 2$ steps past the output. So their offset from the nodes changes from output to output, and their weights are computed per site (check P). Sinh grids behave the same way for $y \gg r_0$.
```

In Section 6.5, in the note on shipped tables, replace `those of the free exponents (7, 8, 15) and those of the complex points, whose distance from the axis is set by $a/h$ or $\varepsilon/h$ (2, 3).` with `those of the free exponents (7, 8, 15), and those of the complex points (2, 3), with one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ on Uniform grids and, on mapped grids, one set per output whose points lie within reach (Section 9.3).`

In Section 9.2, after the sentence "These give the universal weights.", add the sentences:

```markdown
They also give the moments at the complex points of kernels 2 and 3. For the Lorentzian these are the one-sided sums from digamma and Hurwitz $\zeta$, shifted by the point's offset $\delta$ from the site's node. For the soft Coulomb kernel they are the nodes $1 \le \lvert j \rvert < J$, summed directly, and the rest from a Legendre series in $\rho = \lvert \delta + \mathrm{i} \lambda \rvert$ with Hurwitz constants, $J = \max(2, \lceil 2\rho \rceil)$. They take 10 to 170 ms per site, against 5 to 9 s by Abel-Plana (check P). Check P ran the Lorentzian's forms with the guard digits of check L, where 40 digits alone changed the correction by $10^{-36}$ at $\lambda = 10$ and by at most $10^{-41}$ for $\lambda \le 1$.
```

In the same section, replace `The tests check the series and Abel-Plana against each other (check O).` with `The tests check the series, the closed forms at complex points and Abel-Plana against each other (checks O and P).`

In Section 9.3, replace:

```markdown
| Chebyshev in a parameter | a gap that changes at many sites (complex points on mapped grids) | one table per factor structure (math item 6) |
```

with:

```markdown
| per site, closed forms | complex points of kernels 2 and 3 within reach on mapped grids, whose offset changes from output to output | 10 to 170 ms per site (check P) |
```

In Section 9.5, after the sentence "A solve takes about $0.014$ s.", add the sentence:

```markdown
Per-site moments of complex points on mapped grids stay in memory rather than in cache files: they cost 10 to 170 ms each, and a plan needs one set per output whose points lie within reach (check P).
```

In Section 10, step 5, replace `or a complex point within reach of it (Section 9.1);` with `or a complex point $\tau$ within reach of it (Section 9.1), whose site is the node nearest $\operatorname{Re} \tau$ (check P);`

In step 6, after the sentence "Take $\theta$ from the site's position relative to the nodes.", add the sentence:

```markdown
At a complex point $\tau$ the offset is $\delta = (\operatorname{Re} \tau - t_j)/h$ and the distance $\lambda = \lvert \operatorname{Im} \tau \rvert / h$, with $t_j$ the site's node.
```

In Section 14, replace `checks H and O as cross-checks` with `checks H, O and P as cross-checks`.

In Section 17, row M4, replace `Chebyshev-in-a-parameter weights (if item 6 passes)` with `per-site moments at complex points (the shifted digamma forms for kernel 2, the Legendre series for kernel 3)`.

In Section 19, replace `Chebyshev in a parameter (Section 9.3) for points inside or near a panel` with `Chebyshev in a parameter (check P) for points inside or near a panel`.

- [ ] **Step 7: Commit**

```bash
cd /home/ohaas/phd/openConv
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): complex points on mapped grids (check P)"
```

### Task 9: Limit rows (check Q, math item 8)

**Files:**
- Create: `notes/check_q.py`, `notes/out_q.txt`
- Modify: `notes/end-corrections.md` (Section 10, the bullet on result factors; new Section 12.8)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 8, the bullet on limit rows)

**Interfaces:**
- Consumes: from `mlib`: `pmap`, `s_plus`, `moments`, `weights`, `order_cell`, `quad_power`; from `check_j` (Task 2): `ABEL_W['y2_over_r2']`, which maps the gap $\nu$ to $w(\xi) = \nu^2 (\nu + \xi)^{-2} (\xi (\xi + 2\nu))^{-1/2}$.
- Produces: `check_q.run()`.

- [ ] **Step 1: Run the check before it exists**

Run: `python3 checks.py Q`
Expected: `ModuleNotFoundError: No module named 'check_q'`.

- [ ] **Step 2: Write the check**

openAbel's mode $-2$ computes $H(y) = 2 \int_y^\infty h(r)\, y^2 / \bigl(r^2 \sqrt{r^2 - y^2}\bigr)\, \mathrm{d}r$, and $H(0) = 2 h(0)$. In grid units its kernel is check J's `y2_over_r2` family at the gap $\nu = y/h$, with the sum over the nodes $r > y$ and $S_+$ at the end $\xi = 0$. As $\nu \to 0$ the moments tend to $Z_0 = -1$ and $Z_m = 0$ for $m \ge 1$ (`LIMIT_Z`). The check follows the weights at the gaps $\varepsilon = 10^{-1}, \dots, 10^{-8}$ to that limit; the node on $r = 0$ then lies at $\xi = -\varepsilon$ and the node $r = h$ at $\xi = 1 - \varepsilon$. Then it applies the rule to $h = e^{-r^2}$ at the outputs $n = 0, \dots, 64$ and at fixed $y$. An output $(n + \tfrac12) h$ stays at the same $y$ only when $h$ is divided by an odd number, so the orders at $\theta = \tfrac12$ use $h = 1/48$, $1/144$ and $1/432$.

Create `notes/check_q.py`:

```python
"""Check Q (math item 8): limit rows where a result factor is zero or infinite, mode -2 at y = 0."""
import mpmath as mp
from mlib import pmap, s_plus, moments, weights, order_cell, quad_power
from check_j import ABEL_W

KS = (6, 10)
K = max(KS)
W = ABEL_W['y2_over_r2']   # w(xi) = nu^2/((nu + xi)^2 sqrt(xi (xi + 2 nu))) at gap nu = y/h
LIMIT_Z = [mp.mpf(-1)] + [mp.mpf(0)]*(K - 1)   # nu -> 0: w vanishes at every node and keeps mass 1 at xi = 0+
EPS = [mp.mpf(10)**-i for i in range(1, 9)]
TINY = mp.mpf(10)**-20   # a gap small enough to stand for the limit in double precision
THETAS = (mp.mpf(0), mp.mpf(1)/2)
NS = range(65)
H_SCAN = tuple(mp.mpf(1)/2**i for i in (4, 5, 6))
# Orders at fixed y need finer steps than the scan: at y = 1, k = 10 observes 9.2, 10.1, 10.3, 10.4, 10.5 from
# h = 1/16 to 1/512.
# An output (n + 1/2) h keeps its place only when h is divided by an odd number, so theta = 1/2 uses h/3.
H_FIXED = {THETAS[0]: tuple(mp.mpf(1)/2**i for i in (6, 7, 8)), THETAS[1]: tuple(mp.mpf(1)/(48*3**i) for i in range(3))}
Y_FIXED = {THETAS[0]: (mp.mpf(1)/16, mp.mpf(1)/4, mp.mpf(1)), THETAS[1]: (mp.mpf(1)/32, mp.mpf(9)/32)}
NEAR = range(1, 9)   # the neighbors of n = 0
R_MAX = 10   # exp(-r^2) < 4e-44 beyond


def gauss(r):
    return mp.exp(-r**2)


def gauss_ref(y):
    return y**2*mp.exp(-y**2/2)*(mp.besselk(1, y**2/2) - mp.besselk(0, y**2/2)) if y else mp.mpf(2)


# H(y) = 2 int_y^inf h(r) y^2/(r^2 sqrt(r^2 - y^2)) dr in closed form, with H(0) = 2 h(0) = 2.
REFS = {'h = 1/(1 + r^2)': (lambda r: 1/(1 + r**2), lambda y: 2 - 2*y**2*mp.asinh(1/y)/mp.sqrt(1 + y**2)),
        'h = exp(-r^2)': (gauss, gauss_ref)}


def quad_ref(h, y):
    return 2*quad_power(lambda s: h(y + s)*y**2/((y + s)**2*mp.sqrt(2*y + s)), -mp.mpf(1)/2)


def gap_moments(args):
    """Z_m, m < K, of w at gap nu, right side only; theta sets the first node, theta = 0 meaning 1."""
    nu, theta = args
    return moments(W(nu), theta, K, sides=(1,), sing=(0, -nu, -2*nu), alpha=-0.5)


def limit_dev(Z, eps, k):
    """max_j |d_j - delta_j0| of the weights at gap eps, where the node j = 0 on r = 0 sits at xi = -eps."""
    d = weights(Z, s_plus(k), -eps)
    return max(abs(x - (1 if j == 0 else 0)) for x, j in zip(d, s_plus(k)))


def rule(theta, h, n, Z, data):
    """{k: error} of H = 2 [sum_{r_i > y} w(xi_i) h_i + sum_{j in S+} d_j h(r)] at y = (n + theta) h."""
    nu = n + theta
    w = W(nu)
    plain = mp.fsum(w(i - nu)*data[i] for i in range(n + 1, max(data) + 1))
    ref = gauss_ref(nu*h)
    err = {}
    for k in KS:
        d = weights(Z[(nu, theta)] if nu else LIMIT_Z, s_plus(k), theta)
        # the label j sits at xi = j + theta, on the grid node n + j (theta = 0) or n + 1 + j (theta = 1/2)
        C = mp.fsum(dj*data[n + j + (1 if theta else 0)] for dj, j in zip(d, s_plus(k)))
        err[k] = abs(2*(plain + C) - ref)/max(abs(ref), 2*plain)
    return err


def scan(args):
    """{n: {k: error}} for h = exp(-r^2) on r_i = i h; stencil nodes at r < 0 carry the mirror image (parity even)."""
    theta, h, ns, Z = args
    data = {i: gauss(i*h) for i in range(-K, int(R_MAX/h) + 1)}
    return {n: rule(theta, h, n, Z, data) for n in ns}


def run():
    print('Q. Item 8: limit rows where a result factor is zero or infinite (mode -2 at y = 0, H(0) = 2 h(0))')
    print('   closed forms against quadrature at y = 0.3 and 1.7:')
    for name, (h, ref) in REFS.items():
        diff = max(abs(ref(y) - quad_ref(h, y))/abs(ref(y)) for y in (mp.mpf(3)/10, mp.mpf(17)/10))
        print('      %-16s max rel diff %.0e' % (name, diff))
    runs = {(th, h): NS if h in H_SCAN else [int(mp.nint(y/h - th)) for y in Y_FIXED[th]]
            for th in THETAS for h in H_SCAN + H_FIXED[th]}
    tiny = EPS + [2*EPS[-1], TINY]
    jobs = [(e, 1 - e) for e in tiny] + sorted({(n + th, th) for (th, h), ns in runs.items() for n in ns if n + th})
    Z = dict(zip(jobs, pmap(gap_moments, jobs)))
    print('   limit row: y = eps h, node j = 0 on r = 0 at xi = -eps; max_j |d_j - delta_j0| and its decay per decade')
    print(('      eps   ' + ''.join('   k = %-2d        ' % k for k in KS)).rstrip())
    prev = {}
    for e in EPS:
        cells = []
        for k in KS:
            dev = limit_dev(Z[(e, 1 - e)], e, k)
            cells.append('%.2e %s' % (dev, '%5.2f' % mp.log10(prev[k]/dev) if k in prev else '     '))
            prev[k] = dev
        print(('      %.0e   %s' % (e, '   '.join(cells))).rstrip())
    e = EPS[-1]
    ext = []
    for k in KS:
        d1, d2 = weights(Z[(e, 1 - e)], s_plus(k), -e), weights(Z[(2*e, 1 - 2*e)], s_plus(k), -2*e)
        ext.append(max(abs(2*a - b - (1 if j == 0 else 0)) for a, b, j in zip(d1, d2, s_plus(k))))
    print('      at eps = %.0e: (pi/2) eps = %.2e; max |2 d(eps) - d(2 eps) - delta| %s'
          % (e, mp.pi/2*e, ', '.join('%.0e (k = %d)' % (x, k) for x, k in zip(ext, KS))))
    Zt = Z[(TINY, 1 - TINY)]
    print('      at eps = %.0e: max |d - delta| %s' % (TINY, ', '.join('%.2e (k = %d)' % (limit_dev(Zt, TINY, k), k)
                                                               for k in KS)))
    print('      Z_0 + 1 = %.0e there, the error of the moments at 40 digits (exact: about zeta(3) eps^2 = %.0e)'
          % (Zt[0] + 1, mp.zeta(3)*TINY**2))
    E = dict(zip(runs, pmap(scan, [(th, h, ns, Z) for (th, h), ns in runs.items()])))
    print('   h = exp(-r^2), error against n = 0..64 at fixed h; at theta = 0, n = 0 is the limit row')
    print('      theta   k  h      n = 0    n = 1    n = 2    max n >= 1 (at n)  n = 0 within 10 times'
          '  n = 0 / max n = 1..8')
    for th in THETAS:
        for k in KS:
            for h in H_SCAN:
                e = E[(th, h)]
                worst = max((e[n][k], n) for n in NS if n > 0)
                print('      %-5s  %2d  1/%-3d  %.1e  %.1e  %.1e  %.1e (%2d)        %-3s                    %.2f'
                      % (mp.nstr(th, 2), k, int(1/h), e[0][k], e[1][k], e[2][k], worst[0], worst[1],
                         'yes' if e[0][k] <= 10*worst[0] else 'NO', e[0][k]/max(e[n][k] for n in NEAR)))
    print('   orders at fixed y, expected k + 1/2 (the end r = y); last two observed orders (err at the finest h)')
    print('      theta 0.0  y = 0 (limit row), largest error over h and k: %.0e'
          % max(E[(THETAS[0], h)][0][k] for h in H_SCAN for k in KS))
    for th in THETAS:
        hs = H_FIXED[th]
        for y in Y_FIXED[th]:
            for k in KS:
                errs = [E[(th, h)][int(mp.nint(y/h - th))][k] for h in hs]
                print('      theta %-3s  y = %-7s  h = 1/%d .. 1/%-3d  k = %2d  %s'
                      % (mp.nstr(th, 2), mp.nstr(y, 4), int(1/hs[0]), int(1/hs[-1]), k,
                         order_cell(errs, hs, k + mp.mpf(1)/2)))
```

- [ ] **Step 3: Run it**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py Q > out_q.txt 2>&1; cat out_q.txt`
Expected, in about 20 seconds:

```text
Q. Item 8: limit rows where a result factor is zero or infinite (mode -2 at y = 0, H(0) = 2 h(0))
   closed forms against quadrature at y = 0.3 and 1.7:
      h = 1/(1 + r^2)  max rel diff 0e+00
      h = exp(-r^2)    max rel diff 0e+00
   limit row: y = eps h, node j = 0 on r = 0 at xi = -eps; max_j |d_j - delta_j0| and its decay per decade
      eps      k = 6            k = 10
      1e-01   1.54e-01         1.56e-01
      1e-02   1.58e-02  0.99   1.59e-02  0.99
      1e-03   1.57e-03  1.00   1.57e-03  1.00
      1e-04   1.57e-04  1.00   1.57e-04  1.00
      1e-05   1.57e-05  1.00   1.57e-05  1.00
      1e-06   1.57e-06  1.00   1.57e-06  1.00
      1e-07   1.57e-07  1.00   1.57e-07  1.00
      1e-08   1.57e-08  1.00   1.57e-08  1.00
      at eps = 1e-08: (pi/2) eps = 1.57e-08; max |2 d(eps) - d(2 eps) - delta| 4e-15 (k = 6), 5e-15 (k = 10)
      at eps = 1e-20: max |d - delta| 1.57e-20 (k = 6), 1.57e-20 (k = 10)
      Z_0 + 1 = 7e-35 there, the error of the moments at 40 digits (exact: about zeta(3) eps^2 = 1e-40)
   h = exp(-r^2), error against n = 0..64 at fixed h; at theta = 0, n = 0 is the limit row
      theta   k  h      n = 0    n = 1    n = 2    max n >= 1 (at n)  n = 0 within 10 times  n = 0 / max n = 1..8
      0.0     6  1/16   0.0e+00  1.0e-08  8.6e-09  1.1e-05 (64)        yes                    0.00
      0.0     6  1/32   0.0e+00  1.7e-10  1.5e-10  5.8e-10 (64)        yes                    0.00
      0.0     6  1/64   0.0e+00  2.7e-12  2.4e-12  2.7e-12 ( 1)        yes                    0.00
      0.0    10  1/16   0.0e+00  1.9e-12  1.4e-12  7.3e-09 (64)        yes                    0.00
      0.0    10  1/32   0.0e+00  2.0e-15  1.7e-15  6.9e-15 (64)        yes                    0.00
      0.0    10  1/64   0.0e+00  2.0e-18  1.8e-18  2.0e-18 ( 1)        yes                    0.00
      0.5     6  1/16   3.2e-08  1.9e-08  1.3e-08  1.5e-05 (64)        yes                    1.68
      0.5     6  1/32   5.2e-10  3.3e-10  2.5e-10  8.2e-10 (64)        yes                    1.58
      0.5     6  1/64   8.3e-12  5.3e-12  4.1e-12  5.3e-12 ( 1)        yes                    1.56
      0.5    10  1/16   5.1e-12  2.8e-12  1.6e-12  9.7e-09 (64)        yes                    1.83
      0.5    10  1/32   5.4e-15  3.3e-15  2.4e-15  9.5e-15 (64)        yes                    1.62
      0.5    10  1/64   5.4e-18  3.4e-18  2.6e-18  3.4e-18 ( 1)        yes                    1.58
   orders at fixed y, expected k + 1/2 (the end r = y); last two observed orders (err at the finest h)
      theta 0.0  y = 0 (limit row), largest error over h and k: 0e+00
      theta 0.0  y = 0.0625   h = 1/64 .. 1/256  k =  6  6.5:  6.41  6.46 (3e-16) ok
      theta 0.0  y = 0.0625   h = 1/64 .. 1/256  k = 10  10.5: 10.41 10.46 (7e-25) ok
      theta 0.0  y = 0.25     h = 1/64 .. 1/256  k =  6  6.5:  6.46  6.48 (9e-17) ok
      theta 0.0  y = 0.25     h = 1/64 .. 1/256  k = 10  10.5: 10.42 10.46 (2e-25) ok
      theta 0.0  y = 1.0      h = 1/64 .. 1/256  k =  6  6.5:  6.48  6.49 (2e-16) ok
      theta 0.0  y = 1.0      h = 1/64 .. 1/256  k = 10  10.5: 10.33 10.42 (8e-26) ok
      theta 0.5  y = 0.03125  h = 1/48 .. 1/432  k =  6  6.5:  6.50  6.51 (2e-17) ok
      theta 0.5  y = 0.03125  h = 1/48 .. 1/432  k = 10  10.5: 10.50 10.52 (6e-27) ok
      theta 0.5  y = 0.2813   h = 1/48 .. 1/432  k =  6  6.5:  6.44  6.48 (4e-18) ok
      theta 0.5  y = 0.2813   h = 1/48 .. 1/432  k = 10  10.5: 10.28 10.44 (6e-28) ok
```

The limit row returns $H(0)$ exactly (the column $n = 0$ at $\theta = 0$ is $0$), the weights approach it in proportion to $\varepsilon$, and every order row ends in `ok`.

- [ ] **Step 4: Record the numbers in the notes**

In `notes/end-corrections.md`, Section 10, in the bullet that starts with `- A result factor $R$ makes the plan return`, replace `(new math item)` with `(math item 8, Section 12.8)`.

Append to notes Section 12, after Section 12.7:

```markdown
### 12.8 Limit rows (check Q, math item 8)

**Question.** Where a result factor is zero or infinite, the row is the limit of the local problem as the output approaches the point (Section 10, spec Section 8). Does the limit exist, and is it as accurate as the rows next to it? The case is openAbel's mode $-2$ at $y = 0$, where $H(0) = 2 h(0)$.

**Setup.** In grid units $H$ is the `y2_over_r2` kernel of Section 12.1 at the gap $\nu = y/h$, on one side with $S_+$, and its moments come from the Abel-Plana formula. The data are $h = e^{-r^2}$ on $r_i = i h$, and stencil nodes at $r < 0$ take the mirror image. The references $H = y^2 e^{-y^2/2} \bigl( K_1(y^2/2) - K_0(y^2/2) \bigr)$ for $h = e^{-r^2}$ and $H = 2 - 2 y^2 \operatorname{asinh}(1/y) / \sqrt{1 + y^2}$ for $h = 1/(1 + r^2)$ agree with quadrature to all 40 digits.

- **The limit row.** As $\nu \to 0$, $w_\nu$ vanishes at every node and keeps its mass $1$ at $\xi = 0$, so the moments tend to $Z_0 = -1$ and $Z_m = 0$ for $m \ge 1$. The row is then weight $1$ on the node at $r = 0$, like the stored row 0 (Section 12.1), and it returns $H(0) = 2 h(0)$ exactly: at $\theta = 0$ the error at $n = 0$ is $0$ for every $h$ and $k$.
- **Continuity.** At $y = \varepsilon h$ the node on $r = 0$ lies at $\xi = -\varepsilon$. The weights differ from the limit row by $\max_j \lvert d_j - \delta_{j0} \rvert = 1.57 \times 10^{-3}$ at $\varepsilon = 10^{-3}$, one decade less per decade of $\varepsilon$, down to $1.57 \times 10^{-8}$ at $\varepsilon = 10^{-8}$, for $k = 6$ and $10$. That is $(\pi/2)\, \varepsilon$. The extrapolation $2 d(\varepsilon) - d(2 \varepsilon)$ lands on $\delta_{j0}$ to $4 \times 10^{-15}$ ($k = 6$) and $5 \times 10^{-15}$ ($k = 10$) at $\varepsilon = 10^{-8}$.
- **Next to the limit row.** For $h = e^{-r^2}$ with $h = 1/16$, $1/32$, $1/64$ and $k = 6$, $10$, over the outputs $n = 0, \dots, 64$: at $\theta = \tfrac12$ the output nearest to $y = 0$ is $n = 0$, at $y = h/2$. Its error is $1.56$ to $1.83$ times the largest error at $n = 1, \dots, 8$, so the limit row is as accurate as the rows next to it.
- **Orders.** At fixed $y$ the predicted order is $k + \tfrac12$, from the end $r = y$ with its factor $(r - y)^{-1/2}$. The last observed orders are $6.46$ to $6.51$ for $k = 6$ and $10.42$ to $10.52$ for $k = 10$, at $y = 1/16$, $1/4$ and $1$ on nodes with $h$ from $1/64$ to $1/256$, and at $y = 1/32$ and $9/32$ halfway between nodes with $h = 1/48$, $1/144$ and $1/432$, which keep them halfway.

**Verdict.** Math item 8 passes. The limit row is the limit of the local problem, continuous in the gap, and returns $H(0) = 2 h(0)$ exactly; the output next to it is as accurate as the others. Result factors that are zero or infinite at an output stay in v1, and M5 builds limit rows.
```

- [ ] **Step 5: Check the quoted numbers against the output**

Run: `python3 numbers_in_outputs.py`
Expected: `476 numbers in Section 12; not in any output: none`.

- [ ] **Step 6: Update the spec**

In Section 8, replace the bullet:

```markdown
- At outputs where $R$ is zero or infinite, the row is the limit of the local problem as the output approaches that point (math item 8).
```

with:

```markdown
- At outputs where $R$ is zero or infinite, the row is the limit of the local problem as the output approaches that point. For mode $-2$ at $y = 0$ (the example below) the moments tend to $Z_0 = -1$ and $Z_m = 0$ for $m \ge 1$, so the row is weight $1$ on the node at $r = 0$. It returns $H(0) = 2 h(0)$ exactly, and at a gap of $\varepsilon$ steps the weights differ from it by about $(\pi/2)\, \varepsilon$ (check Q, math item 8).
```

- [ ] **Step 7: Commit**

```bash
cd /home/ohaas/phd/openConv
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): limit rows (check Q)"
```

### Task 10: Conditions and stencil widths for extra families (check R, math item 9)

**Files:**
- Create: `notes/check_r.py`, `notes/out_r.txt`
- Modify: `notes/end-corrections.md` (Section 10, the conditions of the mixed weights and the sentence after check I's table; new Section 12.9)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 4.3, the conditions and the results of check I; Section 9.4)

**Interfaces:**
- Consumes: from `mlib`: `pmap`, `order_cell`, `quad_power`; from `checks` (check I, unchanged since Task 1): `mixed_weights(families, theta, h, oversample=1) -> list[mpf]`.
  - `families` lists `(g, p, count)`: `count` conditions on $x^{g + m} (\log x)^p$, $m = 0, 1, \dots$, with $p$ at most $1$.
  - The stencil is the nodes $x = (j + \theta) h$, $j = 0, 1, \dots$, from the end at $x = 0$: `int(oversample * c)` of them for $c$ conditions in all, with minimum-norm weights when they are more than $c$.
- Produces: `check_r.run()`.

- [ ] **Step 1: Run the check before it exists**

Run: `python3 checks.py R`
Expected: `ModuleNotFoundError: No module named 'check_r'`.

- [ ] **Step 2: Write the check**

The check has two parts. The first counts conditions: the family part $x^g u_1$ alone, with square weights, has order $1 + g$ plus the number of conditions, so it shows whether $\lceil k - g \rceil$ or $k - \lceil g \rceil$ conditions reach order $k + 1$. The second is check I's integral at four stencil widths, with the same noisy samples in the sum and in the correction, and chooses for each family and order the narrowest width whose error at $N = 160$ is within 10 times the best. The weights are solved at 100 digits, since the minimum-norm solve through $A A^{\mathsf T}$ loses up to 32 of 40 digits at $k = 10$.

Create `notes/check_r.py`:

```python
"""Check R (math item 9): stencil width per family and order for the mixed weights of Section 9.4, under noise."""
import random
import mpmath as mp
from mlib import pmap, order_cell, quad_power
from checks import mixed_weights

THETA = mp.mpf(1)/2
FAMILIES = ((mp.mpf(1)/2, 0, 'x^(1/2)'), (mp.mpf(3)/2, 0, 'x^(3/2)'), (mp.mpf(2), 1, 'x^2 log x'))
KS = (2, 6, 10)
OVERS = (1, 1.5, 2, 3)
NS = (20, 40, 80, 160)
SEEDS = range(1, 6)
NOISE = 1e-16   # relative, uniform, on every sample
X_MAX = 60   # the samples beyond are below e^-60 = 9e-27
DPS = 100   # the minimum-norm solve through A A^T loses up to 32 of 40 digits at k = 10
COUNT_KS = (2, 4)
COUNT_NS = (40, 80, 160, 320, 640, 1280)


def u0(x):
    return mp.exp(-x)*mp.cos(x)


def u1(x):
    return mp.exp(-x)/(1 + x)


def family_integral(g, p):
    """int_0^inf x^g (log x)^p u1 dx, from int x^g e^-x/(1 + x) dx = Gamma(g + 1) e Gamma(-g, 1)."""
    f = lambda s: mp.gamma(s + 1)*mp.e*mp.gammainc(-s, 1)
    return mp.diff(f, g) if p else f(g)


def conditions(g, p, k):
    """The families as mixed_weights takes them: m < k for the smooth part, g + m < k for x^g (log x)^p."""
    return [(0, 0, k), (g, p, max(0, int(mp.ceil(k - g))))]


def stencil_weights(fams, N, over):
    """mixed_weights on ceil(over c) nodes for c conditions (mixed_weights itself rounds down), at h = 1/N."""
    c = sum(count for _, _, count in fams)
    with mp.workdps(DPS):
        e = mixed_weights(fams, THETA, mp.mpf(1)/N, (mp.ceil(over*c) + mp.mpf(1)/2)/c)
    return [+v for v in e]


def job(args):
    """{(k, over): (nodes, max|e|, largest error over the seeds, error without noise)} for one family and N."""
    fi, N = args
    g, p, _ = FAMILIES[fi]
    h = mp.mpf(1)/N
    x = [(j + THETA)*h for j in range(X_MAX*N)]
    F = [u0(t) + t**g*mp.log(t)**p*u1(t) for t in x]
    exact = mp.mpf(1)/2 + family_integral(g, p)
    scale = max(abs(exact), h*mp.fsum(abs(v) for v in F))
    noisy = []
    for seed in SEEDS:
        rng = random.Random(seed)
        noisy.append([v*(1 + NOISE*(2*rng.random() - 1)) for v in F])
    sets = [F] + noisy
    T = [mp.fsum(s) for s in sets]
    out = {}
    for k in KS:
        for over in OVERS:
            e = stencil_weights(conditions(g, p, k), N, over)
            errs = [abs(h*(t + mp.fsum(a*b for a, b in zip(e, s))) - exact)/scale for t, s in zip(T, sets)]
            out[(k, over)] = (len(e), max(abs(v) for v in e), max(errs[1:]), errs[0])
    return out


def count_job(args):
    """Error without noise of the family part x^g u1 alone, count conditions on it, square weights."""
    g, k, count, N = args
    with mp.workdps(DPS):
        e = mixed_weights([(0, 0, k), (g, 0, count)], THETA, 1)
    e = [+v for v in e]
    h = mp.mpf(1)/N
    F = [((j + THETA)*h)**g*u1((j + THETA)*h) for j in range(X_MAX*N)]
    exact = family_integral(g, 0)
    return abs(h*(mp.fsum(F) + mp.fsum(a*b for a, b in zip(e, F))) - exact)/abs(exact)


def run():
    print('R. Item 9: node count per order for extra families, square against minimum-norm weights under noise')
    diff = max(abs(family_integral(g, p) - quad_power(lambda t: mp.log(t)**p*u1(t), g))/abs(family_integral(g, p))
               for g, p, _ in FAMILIES)
    print('   closed forms of int x^g (log x)^p e^-x/(1 + x) dx against quadrature for the three families: '
          'max rel diff %.0e' % diff)
    print('   conditions per family x^g: ceil(k - g) from g + m < k (check I), or k - ceil(g) from m < k - ceil(g),')
    print('   one fewer for non-integer g. Family part x^g u1 alone, no noise, square weights, N = %d .. %d:'
          % (COUNT_NS[0], COUNT_NS[-1]))
    cases = [(g, k, count) for g, _, _ in FAMILIES[:2] for k in COUNT_KS
             for count in (int(mp.ceil(k - g)), k - int(mp.ceil(g)))]
    R = pmap(count_job, [c + (N,) for c in cases for N in COUNT_NS])
    hs = [mp.mpf(1)/N for N in COUNT_NS]
    for i, (g, k, count) in enumerate(cases):
        errs = R[i*len(COUNT_NS):(i + 1)*len(COUNT_NS)]
        print('      g = %-3s  k = %d  count %d = %-11s  expected 1 + g + count, %s'
              % (mp.nstr(g, 2), k, count, 'ceil(k - g)' if count == int(mp.ceil(k - g)) else 'k - ceil(g)',
                 order_cell(errs, hs, 1 + g + count)))
    print('      with the smooth part (order k + 1) the rule has order k + 1 with ceil(k - g) conditions,')
    print('      k + 1/2 with k - ceil(g)')
    print('   smooth data only, square, k nodes: max|e| %s'
          % ', '.join('%.1g (k = %d)' % (max(abs(v) for v in stencil_weights([(0, 0, k)], 1, 1)), k) for k in KS))
    keys = [(fi, N) for fi in range(len(FAMILIES)) for N in NS]
    R = dict(zip(keys, pmap(job, keys)))
    print('   u0 + x^g (log x)^p u1, theta = 1/2, noise %.0e on every sample, largest error over seeds %d .. %d;'
          % (NOISE, SEEDS[0], SEEDS[-1]))
    print('   last column: the largest ratio to the best oversampling at the same N, over N = %d .. %d'
          % (NS[0], NS[-1]))
    print('      family      k  over  nodes  max|e|   ' + '  '.join('N = %-4d' % N for N in NS)
          + '  no noise N = %d  worst/best' % NS[-1])
    choice = {}
    for fi, (g, p, name) in enumerate(FAMILIES):
        for k in KS:
            err = {(over, N): R[(fi, N)][(k, over)][2] for over in OVERS for N in NS}
            best = {N: min(err[(over, N)] for over in OVERS) for N in NS}
            choice[(fi, k)] = min(over for over in OVERS if err[(over, NS[-1])] <= 10*best[NS[-1]])
            for over in OVERS:
                print(('      %-10s %2d  %-4s  %4d  %7.0e   %s  %8.1e      %6.0f  %s'
                       % (name, k, over, R[(fi, NS[0])][(k, over)][0], max(R[(fi, N)][(k, over)][1] for N in NS),
                          '  '.join('%.1e' % err[(over, N)] for N in NS), R[(fi, NS[-1])][(k, over)][3],
                          max(err[(over, N)]/best[N] for N in NS), '<- chosen' if over == choice[(fi, k)] else ''))
                      .rstrip())
    print('   chosen: the smallest oversampling whose error at N = %d is within 10 times the best one' % NS[-1])
    print('      family      k  over  nodes  max|e|   N = %d   N = %d' % (NS[-2], NS[-1]))
    for fi, (g, p, name) in enumerate(FAMILIES):
        for k in KS:
            over = choice[(fi, k)]
            print('      %-10s %2d  %-4s  %4d  %7.0e   %.1e  %.1e'
                  % (name, k, over, R[(fi, NS[0])][(k, over)][0], max(R[(fi, N)][(k, over)][1] for N in NS),
                     R[(fi, NS[-2])][(k, over)][2], R[(fi, NS[-1])][(k, over)][2]))
```

- [ ] **Step 3: Run it**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py R > out_r.txt 2>&1; cat out_r.txt`
Expected, in about 10 seconds:

```text
R. Item 9: node count per order for extra families, square against minimum-norm weights under noise
   closed forms of int x^g (log x)^p e^-x/(1 + x) dx against quadrature for the three families: max rel diff 3e-41
   conditions per family x^g: ceil(k - g) from g + m < k (check I), or k - ceil(g) from m < k - ceil(g),
   one fewer for non-integer g. Family part x^g u1 alone, no noise, square weights, N = 40 .. 1280:
      g = 0.5  k = 2  count 2 = ceil(k - g)  expected 1 + g + count, 3.5:  3.48  3.49 (8e-11) ok
      g = 0.5  k = 2  count 1 = k - ceil(g)  expected 1 + g + count, 2.5:  2.47  2.49 (9e-09) ok
      g = 0.5  k = 4  count 4 = ceil(k - g)  expected 1 + g + count, 5.5:  5.37  5.44 (3e-15) ok
      g = 0.5  k = 4  count 3 = k - ceil(g)  expected 1 + g + count, 4.5:  4.26  4.39 (1e-13) ok
      g = 1.5  k = 2  count 1 = ceil(k - g)  expected 1 + g + count, 3.5:  3.49  3.49 (1e-11) ok
      g = 1.5  k = 2  count 0 = k - ceil(g)  expected 1 + g + count, 2.5:  2.49  2.49 (2e-09) ok
      g = 1.5  k = 4  count 3 = ceil(k - g)  expected 1 + g + count, 5.5:  5.41  5.45 (4e-16) ok
      g = 1.5  k = 4  count 2 = k - ceil(g)  expected 1 + g + count, 4.5:  4.35  4.43 (2e-14) ok
      with the smooth part (order k + 1) the rule has order k + 1 with ceil(k - g) conditions,
      k + 1/2 with k - ceil(g)
   smooth data only, square, k nodes: max|e| 0.04 (k = 2), 0.7 (k = 6), 7 (k = 10)
   u0 + x^g (log x)^p u1, theta = 1/2, noise 1e-16 on every sample, largest error over seeds 1 .. 5;
   last column: the largest ratio to the best oversampling at the same N, over N = 20 .. 160
      family      k  over  nodes  max|e|   N = 20    N = 40    N = 80    N = 160   no noise N = 160  worst/best
      x^(1/2)     2  1        4    1e+00   4.8e-05  5.2e-06  5.1e-07  4.7e-08   4.7e-08           1  <- chosen
      x^(1/2)     2  1.5      6    6e-01   8.1e-05  9.5e-06  9.7e-07  9.2e-08   9.2e-08           2
      x^(1/2)     2  2        8    3e-01   1.2e-04  1.5e-05  1.6e-06  1.5e-07   1.5e-07           3
      x^(1/2)     2  3       12    2e-01   1.9e-04  2.7e-05  3.1e-06  3.1e-07   3.1e-07           7
      x^(1/2)     6  1       12    4e+04   8.4e-08  1.9e-09  2.5e-12  2.4e-13   2.0e-13          50  <- chosen
      x^(1/2)     6  1.5     18    9e+02   1.7e-09  6.9e-09  2.9e-11  5.6e-13   5.5e-13          11
      x^(1/2)     6  2       24    2e+02   3.6e-07  1.4e-08  1.4e-10  9.0e-13   9.0e-13         214
      x^(1/2)     6  3       36    4e+01   1.9e-06  2.1e-08  8.4e-10  1.0e-12   1.0e-12        1151
      x^(1/2)    10  1       20    3e+09   1.7e-08  9.4e-09  5.2e-09  2.7e-09   1.1e-17      259558
      x^(1/2)    10  1.5     30    3e+06   3.9e-10  2.1e-11  6.6e-12  3.2e-12   6.9e-17         316
      x^(1/2)    10  2       40    2e+05   2.0e-08  1.2e-10  1.0e-12  4.0e-13   1.7e-16          51
      x^(1/2)    10  3       60    1e+04   8.5e-08  5.3e-10  9.3e-13  1.0e-14   1.4e-15         217  <- chosen
      x^(3/2)     2  1        3    2e-01   8.2e-06  8.8e-07  8.6e-08  8.0e-09   8.0e-09           1  <- chosen
      x^(3/2)     2  1.5      5    6e-02   1.5e-05  1.7e-06  1.8e-07  1.7e-08   1.7e-08           2
      x^(3/2)     2  2        6    4e-02   1.7e-05  2.2e-06  2.3e-07  2.2e-08   2.2e-08           3
      x^(3/2)     2  3        9    2e-02   2.4e-05  3.5e-06  4.0e-07  4.1e-08   4.1e-08           5
      x^(3/2)     6  1       11    2e+03   2.2e-08  1.7e-10  1.6e-12  3.2e-14   3.1e-14           3  <- chosen
      x^(3/2)     6  1.5     17    5e+01   4.0e-08  1.0e-09  5.7e-13  1.1e-13   1.1e-13           6
      x^(3/2)     6  2       22    1e+01   2.9e-08  2.4e-09  8.5e-12  2.2e-13   2.2e-13          15
      x^(3/2)     6  3       33    3e+00   1.4e-07  7.1e-09  9.6e-11  3.9e-13   3.9e-13         170
      x^(3/2)    10  1       19    7e+07   6.4e-10  1.7e-10  9.7e-11  5.1e-11   8.1e-19       94635
      x^(3/2)    10  1.5     29    1e+05   1.1e-09  1.9e-12  1.1e-13  6.2e-14   7.4e-18         115
      x^(3/2)    10  2       38    9e+03   1.5e-10  5.3e-12  3.2e-14  7.1e-15   2.5e-17          13
      x^(3/2)    10  3       57    6e+02   1.1e-08  7.6e-11  1.8e-13  5.4e-16   2.1e-18          73  <- chosen
      x^2 log x   2  1        2    4e-02   2.0e-05  3.8e-06  6.2e-07  9.5e-08   9.5e-08           1  <- chosen
      x^2 log x   2  1.5      3    2e-02   2.3e-05  4.7e-06  8.2e-07  1.3e-07   1.3e-07           1
      x^2 log x   2  2        4    1e-02   2.3e-05  5.4e-06  9.8e-07  1.6e-07   1.6e-07           2
      x^2 log x   2  3        6    6e-03   2.1e-05  6.1e-06  1.2e-06  2.1e-07   2.1e-07           2
      x^2 log x   6  1       10    2e+02   2.2e-08  5.7e-10  1.0e-11  7.8e-14   7.8e-14           1  <- chosen
      x^2 log x   6  1.5     15    1e+01   1.2e-07  7.3e-10  3.4e-11  3.6e-13   3.6e-13           6
      x^2 log x   6  2       20    4e+00   3.1e-07  6.5e-10  7.6e-11  1.1e-12   1.1e-12          14
      x^2 log x   6  3       30    1e+00   7.7e-07  1.4e-08  1.6e-10  4.8e-12   4.8e-12          61
      x^2 log x  10  1       18    7e+06   2.1e-10  1.2e-11  8.2e-12  4.5e-12   1.3e-20        7073
      x^2 log x  10  1.5     27    2e+04   1.6e-09  8.0e-12  2.5e-14  9.3e-15   8.3e-18          15
      x^2 log x  10  2       36    2e+03   6.3e-09  2.4e-11  1.5e-14  1.7e-15   6.1e-17          30  <- chosen
      x^2 log x  10  3       54    1e+02   1.2e-08  1.0e-12  2.9e-13  6.4e-16   6.2e-16          56
   chosen: the smallest oversampling whose error at N = 160 is within 10 times the best one
      family      k  over  nodes  max|e|   N = 80   N = 160
      x^(1/2)     2  1        4    1e+00   5.1e-07  4.7e-08
      x^(1/2)     6  1       12    4e+04   2.5e-12  2.4e-13
      x^(1/2)    10  3       60    1e+04   9.3e-13  1.0e-14
      x^(3/2)     2  1        3    2e-01   8.6e-08  8.0e-09
      x^(3/2)     6  1       11    2e+03   1.6e-12  3.2e-14
      x^(3/2)    10  3       57    6e+02   1.8e-13  5.4e-16
      x^2 log x   2  1        2    4e-02   6.2e-07  9.5e-08
      x^2 log x   6  1       10    2e+02   1.0e-11  7.8e-14
      x^2 log x  10  2       36    2e+03   1.5e-14  1.7e-15
```

Every row of the first table ends in `ok`, and `<- chosen` marks one width per family and order.

- [ ] **Step 4: Record the numbers in the notes**

In `notes/end-corrections.md`, Section 10, paragraph "**Extra families on samples.**", replace the formula line

```markdown
\sum_{j \in S} e_j\, (j + \theta)^{\gamma_c + m} = -\zeta(-\gamma_c - m, a), \qquad m < k - \lceil \gamma_c \rceil,
```

with:

```markdown
\sum_{j \in S} e_j\, (j + \theta)^{\gamma_c + m} = -\zeta(-\gamma_c - m, a), \qquad m < k - \gamma_c,
```

In the paragraph after check I's table, replace its last sentence, `The node count per order is a choice to make in the math checks.`, with `Check R sets the node count per order (Section 12.9).`

Append to notes Section 12, after Section 12.8:

```markdown
### 12.9 Conditions and stencil width for extra families (check R, math item 9)

**Question.** How many conditions does each extra family need, and how wide must the stencil of the mixed weights be (spec Section 9.4)?

**Setup.** As check I (Section 10): $\int_0^\infty (u_0 + x^{g} (\log x)^p u_1)\, \mathrm{d}x$ with $u_0 = e^{-x} \cos x$, $u_1 = e^{-x}/(1 + x)$ and $\theta = \tfrac12$, for the families $x^{1/2}$, $x^{3/2}$ and $x^2 \log x$, $k = 2, 6, 10$ and $N = 1/h = 20$ to $160$. Each sample carries relative noise of $10^{-16}$, uniform, and the same noisy sample enters the sum and the correction (check I drew it twice); the error is the largest over five seeds. The stencils are $1$, $1.5$, $2$ or $3$ times as wide as the number of conditions, rounded up, with minimum-norm weights when wider than square. The weights are solved at 100 digits, because the minimum-norm solve through $A A^{\mathsf T}$ squares the condition number. The integral of the family, from $\int_0^\infty x^g e^{-x}/(1 + x)\, \mathrm{d}x = \Gamma(g + 1)\, e\, \Gamma(-g, 1)$ and its derivative in $g$, agrees with quadrature to $3 \times 10^{-41}$.

**Conditions.** Section 10 first asked for $m < k - \lceil \gamma_c \rceil$. Check I used $m < k - \gamma_c$, that is $\lceil k - \gamma_c \rceil$ conditions, one more for a non-integer $\gamma_c$. The family part alone ($x^g u_1$ with square weights, no noise, $N = 40$ to $1280$) has order $1 + g$ plus the number of conditions. With $\lceil k - g \rceil$ conditions the last observed orders are $3.49$ ($g = \tfrac12$, $k = 2$), $5.44$ ($g = \tfrac12$, $k = 4$), $3.49$ ($g = \tfrac32$, $k = 2$) and $5.45$ ($g = \tfrac32$, $k = 4$); with $k - \lceil g \rceil$ they are $2.49$, $4.39$, $2.49$ and $4.43$. With the smooth part at order $k + 1$, the rule has order $k + 1$ with $\lceil k - \gamma_c \rceil$ conditions, and only $k + \tfrac12$ with $k - \lceil \gamma_c \rceil$. So the condition is $m < k - \gamma_c$, in Section 10 and in spec Section 4.3.

**Width.** The chosen width is the smallest whose error at $N = 160$ is within $10$ times the best of the four:

| family | $k$ | width | nodes | $\max\lvert e_j\rvert$ | $N = 80$ | $N = 160$ |
|---|---|---|---|---|---|---|
| $x^{1/2}$ | $2$ | square | $4$ | $1$ | $5.1 \times 10^{-7}$ | $4.7 \times 10^{-8}$ |
| $x^{1/2}$ | $6$ | square | $12$ | $4 \times 10^{4}$ | $2.5 \times 10^{-12}$ | $2.4 \times 10^{-13}$ |
| $x^{1/2}$ | $10$ | $3$ times | $60$ | $1 \times 10^{4}$ | $9.3 \times 10^{-13}$ | $1.0 \times 10^{-14}$ |
| $x^{3/2}$ | $2$ | square | $3$ | $0.2$ | $8.6 \times 10^{-8}$ | $8.0 \times 10^{-9}$ |
| $x^{3/2}$ | $6$ | square | $11$ | $2 \times 10^{3}$ | $1.6 \times 10^{-12}$ | $3.2 \times 10^{-14}$ |
| $x^{3/2}$ | $10$ | $3$ times | $57$ | $6 \times 10^{2}$ | $1.8 \times 10^{-13}$ | $5.4 \times 10^{-16}$ |
| $x^2 \log x$ | $2$ | square | $2$ | $0.04$ | $6.2 \times 10^{-7}$ | $9.5 \times 10^{-8}$ |
| $x^2 \log x$ | $6$ | square | $10$ | $2 \times 10^{2}$ | $1.0 \times 10^{-11}$ | $7.8 \times 10^{-14}$ |
| $x^2 \log x$ | $10$ | $2$ times | $36$ | $2 \times 10^{3}$ | $1.5 \times 10^{-14}$ | $1.7 \times 10^{-15}$ |

At $k = 10$ the square weights reach $3 \times 10^{9}$ for $x^{1/2}$, and under noise the error stalls at $2.7 \times 10^{-9}$, against $1.1 \times 10^{-17}$ without noise. Wider stencils need $u_c$ resolved over more nodes: at $N = 20$ the error for $x^{1/2}$ at $k = 10$ is $3.9 \times 10^{-10}$ with $1.5$ times the width and $8.5 \times 10^{-8}$ with $3$ times.

**Verdict.** Math item 9 sets the widths: square stencils up to $k = 6$; at $k = 10$ three times the number of conditions for $x^{1/2}$ and $x^{3/2}$, and twice for $x^2 \log x$. The weights then stay at or below $4 \times 10^{4}$. Spec Sections 4.3 and 9.4 take the condition count and the widths.
```

- [ ] **Step 5: Check the quoted numbers against the output**

Run: `python3 numbers_in_outputs.py`
Expected: `516 numbers in Section 12; not in any output: none`.

- [ ] **Step 6: Update the spec**

In Section 4.3, replace:

```markdown
$$
\sum_{j \in S} e_j\, (j + \theta)^{\gamma_c + m} = -\zeta(-\gamma_c - m, a), \qquad m < k - \lceil \gamma_c \rceil ,
$$

for every $c$. Logs follow from the derivative in $\gamma$, and near kernel points the right side becomes $-Z^{(c)}_m$.

Check I shows that this works, at a cost:

- The weights grow, up to $2 \times 10^5$ at $k = 10$ with minimum-norm stencils twice as wide. For smooth data at $k = 10$ they are $7$.
- The accuracy stays high. At $k = 10$, $N = 80$ and noise of $10^{-16}$, the error is $6.3 \times 10^{-13}$ for the family $x^{1/2}$ and $1.4 \times 10^{-14}$ for $x^2 \log x$.
```

with:

```markdown
$$
\sum_{j \in S} e_j\, (j + \theta)^{\gamma_c + m} = -\zeta(-\gamma_c - m, a), \qquad m < k - \gamma_c ,
$$

for every $c$. That is $\lceil k - \gamma_c \rceil$ conditions for family $c$, which correct it to order $k + 1$ like the smooth part; one fewer, $k - \lceil \gamma_c \rceil$, gives only $k + \tfrac12$ for $\gamma_c = \tfrac12$ and $\tfrac32$ (check R). Logs follow from the derivative in $\gamma$, and near kernel points the right side becomes $-Z^{(c)}_m$.

Checks I and R show that this works, at a cost:

- The weights grow, up to $4 \times 10^4$ with the stencil widths of Section 9.4. For smooth data at $k = 10$ they are $7$.
- The accuracy stays high. At $k = 10$, $N = 160$ and noise of $10^{-16}$, the error is $1.0 \times 10^{-14}$ for the family $x^{1/2}$ and $1.7 \times 10^{-15}$ for $x^2 \log x$.
```

In Section 9.4, replace the first paragraph:

```markdown
The weights of Section 4.3 treat all families at once, on the samples. Square systems (as many nodes as conditions) give weights up to $3 \times 10^9$ at $k = 10$ and stall under noise. Minimum-norm weights on stencils twice as wide stay at or below $2 \times 10^5$ but need the data resolved over more nodes (check I). Math item 9 fixes the stencil width for each family and order.
```

with:

```markdown
The weights of Section 4.3 treat all families at once, on the samples. Their stencil has as many nodes as conditions (square) or more, with minimum-norm weights. Check R (math item 9) chose the width for each family and order: the narrowest of 1, 1.5, 2 and 3 times the number of conditions whose error under noise of $10^{-16}$ at $N = 160$ is within 10 times the best.

| family | $k = 2$ | $k = 6$ | $k = 10$ |
|---|---|---|---|
| $x^{1/2}$ | square | square | 3 times |
| $x^{3/2}$ | square | square | 3 times |
| $x^2 \log x$ | square | square | 2 times |

With these widths the weights stay at or below $4 \times 10^4$, and at $k = 10$ and $N = 160$ the error is $1.0 \times 10^{-14}$, $5.4 \times 10^{-16}$ and $1.7 \times 10^{-15}$ for the three families. Square weights at $k = 10$ reach $3 \times 10^9$ and stall under noise. Wider stencils need $u_c$ resolved over more nodes, so on coarse grids narrower ones win: at $N = 20$ and $k = 10$ the error for $x^{1/2}$ is $3.9 \times 10^{-10}$ with 1.5 times the width and $8.5 \times 10^{-8}$ with 3 times.

Between the measured orders M5 takes the width of the next one above: square up to $k = 6$, and the width of $k = 10$ from $k = 7$ on. Other families are square up to $k = 6$ and take 3 times the number of conditions from $k = 7$ on, the widest of the chosen widths. Orders above $10$ are not measured; M5 extends check R to them before it allows extra families there.
```

The line after it, `Families with $\gamma_c \ge k$ need no correction.`, stays.

- [ ] **Step 7: Commit**

```bash
cd /home/ohaas/phd/openConv
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): conditions and stencil widths of the mixed weights (check R)"
```

### Task 11: The meeting-exponent rule (check S, math item 10)

**Files:**
- Create: `notes/check_s.py`, `notes/out_s.txt`
- Modify: `notes/end-corrections.md` (Section 10: the mode $-2$ declaration, the rule, two rows of its table; new Section 12.10)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 4.3, the rule; Section 8, the bullet on `extra`, the example and "Where results become singular"; Section 13, the `summary()` bullet)

**Interfaces:**
- Consumes: from `mlib`: `quad_power`; SymPy for the expansions.
- Produces: `check_s.run()`.

- [ ] **Step 1: Run the check before it exists**

Run: `python3 checks.py S`
Expected: `ModuleNotFoundError: No module named 'check_s'`.

- [ ] **Step 2: Write the check**

The check expands ten closed forms, for the cases in the table of notes Section 10, at their meeting point $y_*$ with SymPy, and takes the Abel transform of $r^{\beta} u(r)$ for seven $\beta$ from its Beta coefficients. It compares the terms outside the regular series (the actual family) with the family the rule predicts. A family is a dict from each exponent below $7$ to its power of the log. A factor that meets is `(alpha, log power, complex)`. `predict` computes $\gamma = 1 + \sum \alpha$ with the $\alpha$ of complex points halved, adds `shift`, the orders at $y_*$ of the factors in $y$, and adds a log where the exponent less `shift` is a non-negative integer. `show` prints both families and whether the prediction contains every actual term (superset), has the right logs and the right leading exponent.

Create `notes/check_s.py`:

```python
"""Check S (math item 10): the meeting-exponent rule against the closed forms of notes Section 10."""
import mpmath as mp
import sympy as sp
from mlib import quad_power

TOP = 7   # families and expansions below (y - y*)^7
Q = sp.Rational
X = sp.Symbol('x', positive=True)   # y - y* at a real y*, on the side y > y*
Z = sp.Symbol('z')                  # y - y* at the complex y* = i
LOG = sp.Symbol('L')                # stands for log(y - y*)
YS = (mp.mpf(3)/10, mp.mpf(17)/10)
ABEL = [(Q(1), 0, False), (Q(-1, 2), 0, False), (Q(-1, 2), 0, False)]    # 2r = power(1) at 0, power(-1/2) at y, -y
MODE2 = [(Q(-2), 0, False), (Q(-1, 2), 0, False), (Q(-1, 2), 0, False)]  # data factor r^-2, power(-1/2) at y, -y
MODE2_Y = 2   # factors in y: the coefficient 2y and 1/R = y
BETAS = (Q(-3, 2), Q(-1), Q(-1, 2), Q(0), Q(1, 2), Q(1), Q(2))


def abel_quad(f, y):
    """2 int_y^inf f(r) r/sqrt(r^2 - y^2) dr."""
    return quad_power(lambda s: 2*f(y + s)*(y + s)/mp.sqrt(2*y + s), -mp.mpf(1)/2)


def mode2_quad(h, y):
    """openAbel's mode -2, 2 int_y^inf h(r) y^2/(r^2 sqrt(r^2 - y^2)) dr."""
    return quad_power(lambda s: 2*h(y + s)*y**2/((y + s)**2*mp.sqrt(2*y + s)), -mp.mpf(1)/2)


def hilbert_quad(f, y):
    """(1/pi) PV int_0^2 f(r)/(y - r) dr for 0 < y < 2, with the part symmetric about y folded."""
    d = min(y, 2 - y)
    rest = [y + d, 2] if y < 1 else [0, y - d]
    return (mp.quad(lambda t: (f(y - t) - f(y + t))/t, [0, d]) + mp.quad(lambda r: f(r)/(y - r), rest))/mp.pi


# closed forms in the offset from y*, the point y*, and the quadrature of the transform they stand for
FORMS = {
    'Abel e^-r': (2*X*sp.besselk(1, X), 0, lambda y: abel_quad(lambda r: mp.exp(-r), y)),
    'Abel e^-r/r': (2*sp.besselk(0, X), 0, lambda y: abel_quad(lambda r: mp.exp(-r)/r, y)),
    'Abel r e^-r': (X**2*(sp.besselk(0, X) + sp.besselk(2, X)), 0, lambda y: abel_quad(lambda r: r*mp.exp(-r), y)),
    'Abel r^(-3/2)': (sp.gamma(Q(1, 4))*sp.sqrt(sp.pi)/sp.gamma(Q(3, 4))/sp.sqrt(X), 0,
                      lambda y: abel_quad(lambda r: r**(-mp.mpf(3)/2), y)),
    'mode -2 r': (sp.pi*X, 0, lambda y: mode2_quad(lambda r: r, y)),
    'mode -2 exp(-r^2)': (X**2*sp.exp(-X**2/2)*(sp.besselk(1, X**2/2) - sp.besselk(0, X**2/2)), 0,
                          lambda y: mode2_quad(lambda r: mp.exp(-r**2), y)),
    'mode -2 1/(1 + r^2)': (2 - 2*X**2*sp.log((1 + sp.sqrt(1 + X**2))/X)/sp.sqrt(1 + X**2), 0,
                            lambda y: mode2_quad(lambda r: 1/(1 + r**2), y)),
    'Abel 1/(1 + r^2)': (sp.pi/sp.sqrt((sp.I + Z)**2 + 1), mp.j, lambda y: abel_quad(lambda r: 1/(1 + r**2), y)),
    'Hilbert 1 on [0, 2]': ((sp.log(X) - sp.log(2 - X))/sp.pi, 0, lambda y: hilbert_quad(lambda r: 1, y)),
    'Hilbert e^-r on [0, 2]': (sp.exp(-X)*(sp.Ei(X) - sp.Ei(X - 2))/sp.pi, 0,
                               lambda y: hilbert_quad(lambda r: mp.exp(-r), y)),
}


def predict(factors, shift=0, half=True):
    """(gamma, {exponent: log power} below y^TOP) for the factors (alpha, log power, complex point) that meet."""
    # a complex point stands for its conjugate pair and meets with alpha/2; shift adds the factors in y
    gamma = 1 + sum(a/2 if cx and half else a for a, _, cx in factors) + shift
    logs = sum(p for _, p, _ in factors)
    fam, e = {}, gamma
    while e < TOP:
        j = e - shift   # the exponent before the factors in y: a log where it is a power of the regular series
        fam[e] = logs + int(bool(j.is_integer and j >= 0))
        e += 1
    return gamma, fam


def series_terms(f, x):
    """{(exponent, log power): coefficient} of the expansion of f at x = 0 below x^TOP."""
    s = sp.expand(sp.expand_log(sp.series(f, x, 0, TOP).removeO(), force=True).subs(sp.log(x), LOG))
    out = {}
    for t in sp.Add.make_args(s):
        d = t.as_powers_dict()
        key = (d.get(x, sp.Integer(0)), int(d.get(LOG, 0)))
        out[key] = out.get(key, 0) + t/(x**key[0]*LOG**key[1])
    return {key: c for key, c in out.items() if abs(sp.N(c, 30)) > 1e-25}


def family(terms, shift=0, even=False):
    """{exponent: log power} of the terms outside the regular series x^(shift + j), j = 0, 1, .. (even j if even)."""
    fam = {}
    for e, p in terms:
        j = e - shift
        if p or not (j.is_integer and j >= 0 and (not even or j % 2 == 0)):
            fam[e] = max(fam.get(e, 0), p)
    return fam


def beta_kind(e):
    """How B(-e/2, 1/2) enters the term x^e of an Abel-type integral: 'log' at a pole, 'zero' or 'plain'."""
    x = -e/2
    if x.is_integer and x <= 0:
        return 'log'
    if (x + Q(1, 2)).is_integer and x + Q(1, 2) <= 0:
        return 'zero'
    return 'plain'


def beta_family(first, shift=0):
    """{exponent: log power} of the terms B(-(first + m)/2, 1/2) x^(first + m + shift), m = 0, 1, .., below x^TOP."""
    fam, e = {}, first
    while e + shift < TOP:
        if beta_kind(e) != 'zero':
            fam[e + shift] = int(beta_kind(e) == 'log')
        e += 1
    return fam


def cells(fam, slots):
    """The terms of a family in columns, one per exponent."""
    return ''.join(('%s%s' % (e, 'L'*fam[e]) if e in fam else '').ljust(6) for e in slots).rstrip()


def show(label, factors, shift, actual, half=True, abel=True):
    """Print a row: the predicted and the actual family; return (superset, leading right, logs right, gamma)."""
    gamma, pred = predict(factors, shift, half)
    slots = sorted(set(pred) | set(actual))
    superset = all(e in pred and p <= pred[e] for e, p in actual.items())
    logs = all(pred.get(e) == p for e, p in actual.items())
    lead = min(actual)
    why = ''
    if lead != gamma and abel and beta_kind(gamma - shift) == 'zero':
        why = ', the first term carries B(%s, 1/2) = 0' % (-(gamma - shift)/2)
    print('      %s, gamma %s: superset %s, logs %s, leading %s%s'
          % (label, gamma, 'yes' if superset else 'NO', 'right' if logs else 'WRONG',
             'right' if lead == gamma else 'at %s' % lead, why))
    print('         predicted  %s' % cells(pred, slots))
    print('         actual     %s' % cells(actual, slots))
    return superset, lead == gamma, logs, gamma


def run():
    print('S. Item 10: the meeting-exponent rule gamma = 1 + sum alpha against the closed forms of notes Section 10')
    diffs = []
    for name, (f, ystar, quad) in FORMS.items():
        x = Z if ystar else X
        fm = sp.lambdify(x, f, 'mpmath')
        diffs.append('%s %.0e' % (name, max(abs(fm(y - ystar) - quad(y))/abs(quad(y)) for y in YS)))
    print('   closed forms against quadrature at y = %s and %s, max rel diff:' % tuple(mp.nstr(y, 2) for y in YS))
    for i in range(0, len(diffs), 4):
        print('      ' + ', '.join(diffs[i:i + 4]))
    terms, worst = {}, 0
    for name, (f, ystar, _) in FORMS.items():
        x = Z if ystar else X
        terms[name] = series_terms(f, x)
        at = Q(1, 100)
        s = sum(c*at**e*sp.log(at)**p for (e, p), c in terms[name].items())
        worst = max(worst, abs(sp.N((s - f.subs(x, at))/f.subs(x, at), 30)))
    print('   expansions of the closed forms below (y - y*)^%d, summed at y - y* = 1/100, against the forms: '
          'max rel diff %.0e' % (TOP, worst))
    print('   predicted: gamma = 1 + sum of alpha over the factors in r that meet, with alpha/2 at a complex point')
    print('   (a declaration there stands for the conjugate pair), plus the orders at y* of the factors in y (a zero')
    print('   of the coefficient, 1/R); the family gamma + m below y^%d, with a log (L) where gamma + m less the' % TOP)
    print('   factors in y is a non-negative integer. Actual: the terms of the expansion at y* outside its regular')
    print('   series.')
    rows = []
    print('   1  Abel of e^-r at y* = 0, 2 y K_1(y); meeting: 2r = power(1) at 0, power(-1/2) at y and at -y;')
    print('      regular series y^(2j)')
    rows.append(('1',) + show('e^-r', ABEL, 0, family(terms['Abel e^-r'], even=True)))
    print('   2  Abel of r^beta u(r) at y* = 0, u smooth: B(-(beta + 1 + m)/2, 1/2) y^(beta + 1 + m) for each r^m')
    print('      of u, a pole gives a log; meeting: power(beta) at 0 and the factors of 1')
    for beta in BETAS:
        rows.append(('2 beta = %s' % beta,) + show('beta = %s' % beta, [(beta, 0, False)] + ABEL, 0,
                                                   beta_family(beta + 1)))
    same = all(family(terms[name], even=True) == beta_family(beta + 1)
               for name, beta in (('Abel e^-r/r', Q(-1)), ('Abel e^-r', Q(0)), ('Abel r e^-r', Q(1))))
    print('      the closed forms 2 K_0(y), 2 y K_1(y), y^2 (K_0 + K_2)(y) (beta = -1, 0, 1 with u = e^-r) give the')
    print('      actual families of these rows: %s' % ('yes' if same else 'NO'))
    print('   3  openAbel mode -2 at y* = 0, H = 2 y^2 int_y^inf h(r)/(r^2 sqrt(r^2 - y^2)) dr, h = r^m gives')
    print('      B((2 - m)/2, 1/2) y^m; meeting: data factor power(-2) at 0, power(-1/2) at y and at -y; factors')
    print('      in y: the zero of the coefficient 2y and 1/R = y; regular series y^(2 + 2j)')
    generic = beta_family(Q(-2), MODE2_Y)
    rows.append(('3 h = r^m',) + show('h = r^m', MODE2, MODE2_Y, generic))
    for name, label in (('mode -2 exp(-r^2)', 'h = exp(-r^2)'), ('mode -2 1/(1 + r^2)', 'h = 1/(1 + r^2)')):
        rows.append(('3 ' + label,) + show(label, MODE2, MODE2_Y, family(terms[name], MODE2_Y, even=True)))
    unseen = show('h = r^m, the zero of 2y left out', MODE2, MODE2_Y - 1, generic, abel=False)
    print('   4  Abel of 1/(r^2 + 1) = power(-2, at=1j), pi/sqrt(y^2 + 1), at y* = i; meeting: power(-2) at i with')
    print('      the kernel point y, where the path r > y starts (-y meets -i at the same y*, off the path)')
    lorentz = family(terms['Abel 1/(1 + r^2)'])
    pair = [(Q(-2), 0, True), (Q(-1, 2), 0, False)]
    rows.append(('4',) + show('alpha/2 at i', pair, 0, lorentz, abel=False))
    literal = show('alpha at i', pair, 0, lorentz, half=False, abel=False)
    print('      declared as a result family, the pair takes 2 gamma: power(%s, at=1j), as pi/sqrt(y^2 + 1) is'
          % (2*rows[-1][4]))
    print('      pi |y - i|^(-1) on real y')
    print('   5  Hilbert, 1/(pi (y - r)), of data on [0, 2] at y* = 0; meeting: the principal value power(-1, odd)')
    print('      at y, the jump power(0, odd) at 0')
    for name, label in (('Hilbert 1 on [0, 2]', 'data 1'), ('Hilbert e^-r on [0, 2]', 'data e^-r')):
        rows.append(('5 ' + label,) + show(label, [(Q(-1), 0, False), (Q(0), 0, False)], 0, family(terms[name]),
                                           abel=False))
    print('   over the %d rows with alpha/2 at complex points and the factors in y: superset in %d, logs right in %d,'
          % (len(rows), sum(r[1] for r in rows), sum(r[3] for r in rows)))
    print('   leading exponent gamma in %d' % sum(r[2] for r in rows))
    print('      gamma below the leading exponent: %s'
          % (', '.join('case ' + r[0] for r in rows if not r[2]) or 'none'))
    zeros = [b for b in range(-4, 9) if beta_kind(Q(b + 1)) == 'zero']
    print('      Abel at y* = 0 with data r^beta u(r): of the integers beta = -4 .. 8, B(-(beta + 1)/2, 1/2) = 0')
    print("      for beta = %s; there the family starts at gamma + 1, with a log, when u'(0) is not 0"
          % ', '.join(str(b) for b in zeros))
    print('   with the declared alpha = -2 at i instead of alpha/2, case 4: gamma %s, superset %s, leading %s'
          % (literal[3], 'yes' if literal[0] else 'NO', 'right' if literal[1] else 'wrong'))
    print('   without the zero of 2y (2y as a callable coefficient, result factor 1/y), case 3: gamma %s, superset %s,'
          % (unseen[3], 'yes' if unseen[0] else 'NO'))
    print('   logs %s, leading %s' % ('right' if unseen[2] else 'wrong', 'right' if unseen[1] else 'wrong'))
```

- [ ] **Step 3: Run it**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py S > out_s.txt 2>&1; cat out_s.txt`
Expected, in about 10 seconds:

```text
S. Item 10: the meeting-exponent rule gamma = 1 + sum alpha against the closed forms of notes Section 10
   closed forms against quadrature at y = 0.3 and 1.7, max rel diff:
      Abel e^-r 0e+00, Abel e^-r/r 0e+00, Abel r e^-r 1e-41, Abel r^(-3/2) 0e+00
      mode -2 r 0e+00, mode -2 exp(-r^2) 1e-41, mode -2 1/(1 + r^2) 1e-40, Abel 1/(1 + r^2) 0e+00
      Hilbert 1 on [0, 2] 0e+00, Hilbert e^-r on [0, 2] 3e-41
   expansions of the closed forms below (y - y*)^7, summed at y - y* = 1/100, against the forms: max rel diff 1e-16
   predicted: gamma = 1 + sum of alpha over the factors in r that meet, with alpha/2 at a complex point
   (a declaration there stands for the conjugate pair), plus the orders at y* of the factors in y (a zero
   of the coefficient, 1/R); the family gamma + m below y^7, with a log (L) where gamma + m less the
   factors in y is a non-negative integer. Actual: the terms of the expansion at y* outside its regular
   series.
   1  Abel of e^-r at y* = 0, 2 y K_1(y); meeting: 2r = power(1) at 0, power(-1/2) at y and at -y;
      regular series y^(2j)
      e^-r, gamma 1: superset yes, logs right, leading at 2, the first term carries B(-1/2, 1/2) = 0
         predicted  1L    2L    3L    4L    5L    6L
         actual           2L          4L          6L
   2  Abel of r^beta u(r) at y* = 0, u smooth: B(-(beta + 1 + m)/2, 1/2) y^(beta + 1 + m) for each r^m
      of u, a pole gives a log; meeting: power(beta) at 0 and the factors of 1
      beta = -3/2, gamma -1/2: superset yes, logs right, leading right
         predicted  -1/2  1/2   3/2   5/2   7/2   9/2   11/2  13/2
         actual     -1/2  1/2   3/2   5/2   7/2   9/2   11/2  13/2
      beta = -1, gamma 0: superset yes, logs right, leading right
         predicted  0L    1L    2L    3L    4L    5L    6L
         actual     0L          2L          4L          6L
      beta = -1/2, gamma 1/2: superset yes, logs right, leading right
         predicted  1/2   3/2   5/2   7/2   9/2   11/2  13/2
         actual     1/2   3/2   5/2   7/2   9/2   11/2  13/2
      beta = 0, gamma 1: superset yes, logs right, leading at 2, the first term carries B(-1/2, 1/2) = 0
         predicted  1L    2L    3L    4L    5L    6L
         actual           2L          4L          6L
      beta = 1/2, gamma 3/2: superset yes, logs right, leading right
         predicted  3/2   5/2   7/2   9/2   11/2  13/2
         actual     3/2   5/2   7/2   9/2   11/2  13/2
      beta = 1, gamma 2: superset yes, logs right, leading right
         predicted  2L    3L    4L    5L    6L
         actual     2L          4L          6L
      beta = 2, gamma 3: superset yes, logs right, leading at 4, the first term carries B(-3/2, 1/2) = 0
         predicted  3L    4L    5L    6L
         actual           4L          6L
      the closed forms 2 K_0(y), 2 y K_1(y), y^2 (K_0 + K_2)(y) (beta = -1, 0, 1 with u = e^-r) give the
      actual families of these rows: yes
   3  openAbel mode -2 at y* = 0, H = 2 y^2 int_y^inf h(r)/(r^2 sqrt(r^2 - y^2)) dr, h = r^m gives
      B((2 - m)/2, 1/2) y^m; meeting: data factor power(-2) at 0, power(-1/2) at y and at -y; factors
      in y: the zero of the coefficient 2y and 1/R = y; regular series y^(2 + 2j)
      h = r^m, gamma 0: superset yes, logs right, leading right
         predicted  0     1     2L    3L    4L    5L    6L
         actual     0     1     2L          4L          6L
      h = exp(-r^2), gamma 0: superset yes, logs right, leading right
         predicted  0     1     2L    3L    4L    5L    6L
         actual     0           2L          4L          6L
      h = 1/(1 + r^2), gamma 0: superset yes, logs right, leading right
         predicted  0     1     2L    3L    4L    5L    6L
         actual     0           2L          4L          6L
      h = r^m, the zero of 2y left out, gamma -1: superset yes, logs WRONG, leading at 0
         predicted  -1    0     1L    2L    3L    4L    5L    6L
         actual           0     1     2L          4L          6L
   4  Abel of 1/(r^2 + 1) = power(-2, at=1j), pi/sqrt(y^2 + 1), at y* = i; meeting: power(-2) at i with
      the kernel point y, where the path r > y starts (-y meets -i at the same y*, off the path)
      alpha/2 at i, gamma -1/2: superset yes, logs right, leading right
         predicted  -1/2  1/2   3/2   5/2   7/2   9/2   11/2  13/2
         actual     -1/2  1/2   3/2   5/2   7/2   9/2   11/2  13/2
      alpha at i, gamma -3/2: superset yes, logs right, leading at -1/2
         predicted  -3/2  -1/2  1/2   3/2   5/2   7/2   9/2   11/2  13/2
         actual           -1/2  1/2   3/2   5/2   7/2   9/2   11/2  13/2
      declared as a result family, the pair takes 2 gamma: power(-1, at=1j), as pi/sqrt(y^2 + 1) is
      pi |y - i|^(-1) on real y
   5  Hilbert, 1/(pi (y - r)), of data on [0, 2] at y* = 0; meeting: the principal value power(-1, odd)
      at y, the jump power(0, odd) at 0
      data 1, gamma 0: superset yes, logs right, leading right
         predicted  0L    1L    2L    3L    4L    5L    6L
         actual     0L
      data e^-r, gamma 0: superset yes, logs right, leading right
         predicted  0L    1L    2L    3L    4L    5L    6L
         actual     0L    1L    2L    3L    4L    5L    6L
   over the 14 rows with alpha/2 at complex points and the factors in y: superset in 14, logs right in 14,
   leading exponent gamma in 11
      gamma below the leading exponent: case 1, case 2 beta = 0, case 2 beta = 2
      Abel at y* = 0 with data r^beta u(r): of the integers beta = -4 .. 8, B(-(beta + 1)/2, 1/2) = 0
      for beta = 0, 2, 4, 6, 8; there the family starts at gamma + 1, with a log, when u'(0) is not 0
   with the declared alpha = -2 at i instead of alpha/2, case 4: gamma -3/2, superset yes, leading wrong
   without the zero of 2y (2y as a callable coefficient, result factor 1/y), case 3: gamma -1, superset yes,
   logs wrong, leading wrong
```

The summary counts 14 rows: superset in 14, logs right in 14, leading exponent in 11, and each of the other 3 names the Beta zero that removes its first term. The two rows outside the count, `alpha at i` and `the zero of 2y left out`, show what goes wrong without the two conditions.

- [ ] **Step 4: Record the numbers in the notes**

In `notes/end-corrections.md`, Section 10, replace the sentence

```markdown
openAbel's mode $-2$ is then the kernel $2y/\sqrt{r^2 - y^2}$ (the field integrated along the path) with data factor $r^{-2}$ and result factor $y^{-1}$.
```

with:

```markdown
openAbel's mode $-2$ is then the kernel $2y/\sqrt{r^2 - y^2}$ (the field integrated along the path) with data factor $r^{-2}$ and result factor $y^{-1}$. The factor $y$ of the kernel goes into the result factor, where the meeting-exponent rule sees its zero: the kernel $2/\sqrt{r^2 - y^2}$ with result factor $y^{-2}$ (Section 12.10).
```

In the paragraph after the formula of "**Where results become singular.**", replace

```markdown
with $W$, $V$ smooth and the sum over the factors that meet. A log appears where $\gamma + m$ equals a power in the series of $W$. The rule gives the leading exponent. Cancellations can remove terms, as the Beta zeros below show.
```

with:

```markdown
with $W$, $V$ smooth and the sum over the factors that meet. A complex point counts $\alpha/2$, since its declaration stands for the conjugate pair, and the orders at $y_*$ of the factors in $y$, $1/R$ and a zero of the coefficient, add to $\gamma$. A log appears where $\gamma + m$ equals a power in the series of $W$. The rule gives the lowest exponent that can occur and a superset of the terms, with the right logs (Section 12.10). Cancellations can remove terms, the first one included, as the Beta zeros below show.
```

In the table below it, replace `$\beta = 0$ and even $m$ give zero` with `zero where $\beta + m$ is an even integer $\ge 0$`, and replace the row

```markdown
| Abel | $1/(r^2 + c^2)$ | $\pi/\sqrt{y^2 + c^2}$, singular at $y = \pm ic$ |
```

with:

```markdown
| Abel | $1/(r^2 + c^2)$ | $\pi/\sqrt{y^2 + c^2}$, singular at $y = \pm ic$; on real $y$ it is $\pi \lvert y - ic \rvert^{-1}$, the family `power(-1, at=1j*c)` |
```

Append to notes Section 12, after Section 12.9:

```markdown
### 12.10 The meeting-exponent rule (check S, math item 10)

**Question.** Where declared points meet at $y_*$, does $\gamma = 1 + \sum \alpha$ (Section 10, spec Section 4.3) give the exponents and logs of the result? The references are the closed forms of Section 10.

**Setup.** Ten closed forms, each compared with quadrature at $y = 0.3$ and $1.7$, to $1 \times 10^{-40}$ or better:

- the Abel transforms $2 \int_y^\infty f(r)\, r / \sqrt{r^2 - y^2}\, \mathrm{d}r$ of $e^{-r}$, $e^{-r}/r$, $r e^{-r}$, $r^{-3/2}$ and $1/(1 + r^2)$;
- mode $-2$ for $h = r$, $e^{-r^2}$ and $1/(1 + r^2)$;
- the Hilbert transform $\frac{1}{\pi} \mathrm{PV}\! \int_0^2 f(r) / (y - r)\, \mathrm{d}r$ of $f = 1$ and $f = e^{-r}$.

SymPy expands each form at $y_*$ below $(y - y_*)^7$, and the expansions summed at $y - y_* = 1/100$ agree with the forms to $1 \times 10^{-16}$. The actual family is the set of terms outside the regular series. For the Abel transform of $r^{\beta} u(r)$ with smooth $u$, each $r^m$ of $u$ gives $B\bigl(-\tfrac{\beta + 1 + m}{2}, \tfrac12\bigr)\, y^{\beta + 1 + m}$, and a pole of $B$ gives a log; the closed forms for $e^{-r}/r$, $e^{-r}$ and $r e^{-r}$ ($\beta = -1, 0, 1$) have the same families.

**Prediction.** $\gamma = 1 + \sum \alpha$ over the factors in $r$ that meet, counting $\alpha/2$ at a complex point, whose declaration stands for the conjugate pair, plus the orders at $y_*$ of the factors in $y$: $1/R$ and a zero of the coefficient. The family is $\lvert y - y_* \rvert^{\gamma + m}$, $m = 0, 1, \dots$, with a log where $\gamma + m$, less the orders of the factors in $y$, is a non-negative integer.

**Results.** In all 14 rows of the five cases the prediction contains every actual term, with the right power of the log:

| case | $y_*$ | factors that meet | $\gamma$ | actual terms |
|---|---|---|---|---|
| Abel of $e^{-r}$ | $0$ | $2r$ ($\alpha = 1$), the kernel points $y$ and $-y$ ($-\tfrac12$ each) | $1$ | $y^2 \log y$, $y^4 \log y$, $\dots$ |
| Abel of $r^{\beta} u$, seven $\beta$ from $-\tfrac32$ to $2$ | $0$ | the same and $r^{\beta}$ | $\beta + 1$ | from $\gamma$, or from $\gamma + 1$ for $\beta = 0, 2$ |
| mode $-2$: $h = r^m$, $e^{-r^2}$, $1/(1 + r^2)$ | $0$ | $r^{-2}$, $y$ and $-y$; in $y$ the zero of $2y$ and $1/R = y$ | $0$ | $1$, $y$ (if $h'(0) \ne 0$), $y^2 \log y$, $y^4 \log y$, $\dots$ |
| Abel of $1/(1 + r^2)$ | $\mathrm{i}$ | $(r - \mathrm{i})^{-1}$, the kernel point $y$ | $-\tfrac12$ | $(y - \mathrm{i})^{-1/2 + m}$ |
| Hilbert of $1$ and $e^{-r}$ | $0$ | the principal value at $y$ ($\alpha = -1$), the jump at $0$ ($\alpha = 0$) | $0$ | $\log y$; for $e^{-r}$ also $y^m \log y$ |

In 11 of the 14 rows $\gamma$ is the leading exponent. In the other 3, the Abel transform of $e^{-r}$ and of $r^{\beta} u$ for $\beta = 0$ and $2$, the first term carries $B(-\tfrac12, \tfrac12) = 0$ or $B(-\tfrac32, \tfrac12) = 0$, and the family starts at $\gamma + 1$, with a log. Of the integers $\beta = -4$ to $8$, $B\bigl(-\tfrac{\beta + 1}{2}, \tfrac12\bigr) = 0$ for $\beta = 0, 2, 4, 6, 8$: the terms that are smooth in $r^2$ drop out.

- **Complex points.** The Abel transform of $1/(r^2 + 1)$, declared as `power(-2, at=1j)`, is $\pi / \sqrt{y^2 + 1}$, singular at $y_* = \mathrm{i}$, where the kernel point $y$ meets $\mathrm{i}$. With $\alpha/2 = -1$ at $\mathrm{i}$ the rule gives $\gamma = -\tfrac12$, the leading exponent; with $\alpha = -2$ it gives $-\tfrac32$, a term too low. On real $y$ the result is $\pi \lvert y - \mathrm{i} \rvert^{-1}$, so a result family there is declared with $2\gamma$, as `power(-1, at=1j)`. The kernel point $-y$ meets $-\mathrm{i}$ at the same $y_*$, but off the path $r > y$, and adds nothing.
- **Factors in $y$.** In mode $-2$ the rule needs the zero of the coefficient $2y$ as well as $1/R = y$; then $\gamma = 0$ is the leading exponent, and the logs match. A coefficient given as a callable hides its zero: with $1/R$ alone the rule gives $\gamma = -1$, and a log at $y^1$, where $h = r$ gives $\pi y$ without one. So the factor $y$ goes into the result factor, which the rule sees (spec Section 8).

**Verdict.** Math item 10 passes, with $\gamma$ read as the lowest exponent that can occur: the predicted family contains every term, with the right logs, and cancellations remove some, the first one included. The fallback of spec Section 18 (`summary` shows the leading exponent only) would not help, since the cancellations change exactly the leading exponent. The spec takes the two conditions: a complex point counts $\alpha/2$, and factors in $y$ go into $R$, so that the rule sees them.
```

- [ ] **Step 5: Check the quoted numbers against the output**

Run: `python3 numbers_in_outputs.py`
Expected: `518 numbers in Section 12; not in any output: none`.

- [ ] **Step 6: Update the spec**

In Section 4.3, replace:

```markdown
where the sum runs over the factors that meet, and $g_0$ and $g_1$ are smooth. The next plan in a chain then sees data with extra families.
```

with:

```markdown
where the sum runs over the factors that meet, and $g_0$ and $g_1$ are smooth. A complex point counts $\alpha/2$, since its declaration stands for the conjugate pair. For the samples $g/R$ that a plan returns (Section 8), the order of $1/R$ at $y_*$ adds to $\gamma$. Cancellations can remove the first terms, so $\gamma$ is the lowest exponent that can occur (check S). The next plan in a chain then sees data with extra families.
```

In Section 8, replace the bullet:

```markdown
- `extra` lists the families that $g/R$ still carries. In this plan it does not change the numbers: it is there for the next plan in a chain, which takes this form as its data form. `summary()` compares it with the predicted meeting points and warns about predicted families that are missing.
```

with:

```markdown
- `extra` lists the families that $g/R$ still carries. In this plan it does not change the numbers: it is there for the next plan in a chain, which takes this form as its data form. `summary()` lists it next to the predicted meeting points and warns about each meeting point where no family is declared. It does not warn about single predicted terms, since the prediction is a superset: for the screened atom of the example below it contains $y^2 \log y$, which that data does not have.
```

Replace the example, from its heading line to `H = proj.execute(h)` and the closing fence:

````markdown
**Example: openAbel's modified forward transform** (`forward_backward=-2`). It is the kernel $2y/\sqrt{r^2 - y^2}$ with data factor $r^{-2}$ and result factor $y^{-1}$:

```python
proj = oc.Conv(
    oc.Kernel(oc.Term(lambda y, r: 2 * y,
                      oc.power(-0.5, at=lambda y: y),
                      oc.power(-0.5, at=lambda y: -y)),
              support="r > y"),
    grid,
    data=oc.Form(oc.power(-2, at=0)),                  # execute takes h, where E = h / r^2
    result=oc.Form(oc.power(-1, at=0),                 # returns H = y g, which is finite at y = 0
                   extra=[oc.power(4, at=0, logs=1)]), # H still has y^4 log y
)
H = proj.execute(h)
```
````

with:

````markdown
**Example: openAbel's modified forward transform** (`forward_backward=-2`). It is the kernel $2y/\sqrt{r^2 - y^2}$ with data factor $r^{-2}$ and result factor $y^{-1}$. The factor $y$ of the kernel goes into the result factor, where the meeting-point rule sees its zero (check S), so the plan has the kernel $2/\sqrt{r^2 - y^2}$ and the result factor $y^{-2}$:

```python
proj = oc.Conv(
    oc.Kernel(oc.Term(lambda y, r: 2.0,
                      oc.power(-0.5, at=lambda y: y),
                      oc.power(-0.5, at=lambda y: -y)),
              support="r > y"),
    grid,
    data=oc.Form(oc.power(-2, at=0)),                  # execute takes h, where E = h / r^2
    result=oc.Form(oc.power(-2, at=0),                 # returns H = y^2 g, which is finite at y = 0
                   extra=[oc.power(4, at=0, logs=1)]), # a screened atom's H has y^4 log y
)
H = proj.execute(h)
```
````

Replace the paragraph "**Where results become singular.**" with its list and the sentence after the list:

```markdown
**Where results become singular.** At every $y_*$ where declared points meet, `summary()` lists the meeting and the predicted leading exponent $\gamma = 1 + \sum \alpha$ (Section 4.3), with a log where $\gamma + m$ hits a power of the regular series. Meetings are of four kinds:

- kernel points with data points;
- kernel points with each other;
- points with grid ends or support boundaries;
- complex points with the real axis.

The rule gives a superset of the terms, because cancellations such as the zeros of the Beta function remove some (notes Section 10).
```

with:

```markdown
**Where results become singular.** At every $y_*$ where declared points meet, `summary()` lists the meeting, the lowest exponent $\gamma = 1 + \sum \alpha$ (Section 4.3) and the possible terms $\lvert y - y_* \rvert^{\gamma + m}$, $m = 0, 1, \dots$, with a log where $\gamma + m$ hits a power of the regular series. For the samples $g/R$, the regular series is $1/R$ times the powers of $y - y_*$. Meetings are of four kinds:

- kernel points with data points;
- kernel points with each other;
- points with grid ends or support boundaries;
- complex points with the real axis.

A result family at a complex $y_*$ is declared like a data factor there, for the conjugate pair, so with the exponent $2\gamma$. For example, the Abel transform of $1/(1 + r^2)$ is $\pi/\sqrt{y^2 + 1} = \pi \lvert y - \mathrm{i} \rvert^{-1}$ on real $y$; it has $\gamma = -\tfrac12$ at $y_* = \mathrm{i}$ and is declared as `power(-1, at=1j)`.

The rule gives a superset of the terms, with the right logs (check S, math item 10). Cancellations remove some terms, the first one included. The Abel transform of smooth data has $\gamma = 1$ at $y = 0$, but its first term carries $B(-\tfrac12, \tfrac12) = 0$, so for data with $f'(0) \ne 0$ its singular part starts at $y^2 \log y$. The terms that drop out are those that are smooth in $r^2$ (notes Section 10).
```

In Section 13, replace the last bullet of `conv.summary()`:

```markdown
- the meeting points with their predicted leading exponents, and warnings about predicted families that the result form does not declare.
```

with:

```markdown
- the meeting points with their lowest exponents and possible terms, next to the declared families, and a warning for each meeting point where no family is declared.
```

- [ ] **Step 7: Commit**

```bash
cd /home/ohaas/phd/openConv
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): the meeting-exponent rule as a lower bound (check S)"
```

### Task 12: Rerun every check and record the verdicts

**Files:**
- Create: `notes/compare_outputs.py`, `notes/rerun/` (a second run of every check, 11 files)
- Modify: `notes/end-corrections.md` (Section 8, the line on the math to check; new Section 12.11)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (the Status and Background lines; Section 17, the order of M0 and M1; Section 18, the verdicts)

**Interfaces:**
- Consumes: `checks.py` with every check of Tasks 1 to 11; the saved outputs `notes/out_a_to_i.txt` (Task 1) and `notes/out_j.txt` to `notes/out_s.txt` (Tasks 2 to 11); `notes/numbers_in_outputs.py` (Task 2).
- Produces: the verdicts in spec Section 18, which the plans of M2 to M6 build on.

- [ ] **Step 1: Write the comparison script**

Each saved output comes from one run. A second run of every check must reproduce it digit for digit, apart from the run times that checks L, M, N and P print. The script masks every run time, that is a number, or a list or range of numbers, followed by `ms`, `s` or `min`. It also collapses runs of spaces, so that a wider time does not shift the columns after it.

Create `notes/compare_outputs.py`:

```python
"""Compare the saved check outputs with a rerun, with run times masked: python3 compare_outputs.py RERUN_DIR."""
import difflib
import glob
import os
import re
import sys

# a run time, or a list or range of them: '2.7 ms', '6 to 12 s', '16, 23, 32 ms', '47 min'
TIME = re.compile(r'\b(\d+(\.\d+)?(, | to ))*\d+(\.\d+)? ?(ms|s|min)\b')


def masked(path):
    return [' '.join(TIME.sub('<time>', line).split()) for line in open(path).read().split('\n')]


def main(rerun):
    names = sorted(os.path.basename(p) for p in glob.glob('out_*.txt'))
    differ = 0
    for name in names:
        new = os.path.join(rerun, name)
        if not os.path.exists(new):
            print('%-14s missing in %s' % (name, rerun))
            differ += 1
            continue
        diff = list(difflib.unified_diff(masked(name), masked(new), name, new, lineterm='', n=0))
        print('%-14s %s' % (name, 'differs' if diff else 'same'))
        for line in diff[2:]:
            print('   ' + line)
        differ += bool(diff)
    print('%d of %d outputs differ' % (differ, len(names)))


if __name__ == '__main__':
    main(sys.argv[1])
```

- [ ] **Step 2: Test the mask on a changed copy**

Run:

```bash
T=$(mktemp -d)
cp out_*.txt $T/
sed -i -e 's/closed forms 2.7 ms, Abel-Plana 2.5 s/closed forms 1.8 ms, Abel-Plana 1.8 s/' -e 's/max rel diff 3e-41/max rel diff 4e-41/' $T/out_l.txt
python3 compare_outputs.py $T
rm -r $T
```

Expected: the changed times are masked, and the changed number is reported:

```text
out_a_to_i.txt same
out_j.txt      same
out_k.txt      same
out_l.txt      differs
   @@ -3 +3 @@
   -2 Lorentzian Voigt Re w(y + ia) against quadrature max rel diff 3e-41
   +2 Lorentzian Voigt Re w(y + ia) against quadrature max rel diff 4e-41
out_m.txt      same
out_n.txt      same
out_o.txt      same
out_p.txt      same
out_q.txt      same
out_r.txt      same
out_s.txt      same
1 of 11 outputs differ
```

- [ ] **Step 3: Rerun every check**

Run:

```bash
mkdir -p rerun
nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py > rerun/out_a_to_i.txt 2>&1
for x in j k l m n o p q r s; do
  nice --adjustment=19 taskset -c 8-15,24-31 python3 checks.py $x > rerun/out_$x.txt 2>&1
done
ls rerun
```

Expected, in about 25 minutes: `out_a_to_i.txt` and `out_j.txt` to `out_s.txt`, 11 files.

- [ ] **Step 4: Compare the outputs**

Run: `python3 compare_outputs.py rerun`
Expected:

```text
out_a_to_i.txt same
out_j.txt      same
out_k.txt      same
out_l.txt      same
out_m.txt      same
out_n.txt      same
out_o.txt      same
out_p.txt      same
out_q.txt      same
out_r.txt      same
out_s.txt      same
0 of 11 outputs differ
```

If an output differs, stop and report the lines that differ. Do not record verdicts from outputs that do not reproduce.

- [ ] **Step 5: Record the verdicts in the notes**

In `notes/end-corrections.md`, Section 8, replace `Math to check before implementing: two-sided points inside the interval (kernels 4, 7, 9, 10, 17 to 20), complex points near the axis (2, 3; Wu 2024), points that meet a fixed end (11, 16), and the non-integer gap on the atomic grid (Section 7).` with `Math checked before implementing (Section 12, verdicts in Section 12.11): two-sided points inside the interval (kernels 4, 7, 9, 10, 17 to 20), complex points near the axis (2, 3; Wu 2024), points that meet a fixed end (8, 11, 16 and data points), the non-integer gap on the atomic grid (Section 7), and the spec's items 5, 6 and 8 to 10.`

Append to notes Section 12, after Section 12.10:

```markdown
### 12.11 Verdicts

A second run of every check, A to S, reproduced the saved outputs apart from the run times.

| item | check | verdict |
|---|---|---|
| 1, two-sided points inside the interval | K (12.2) | passes; no kernel leaves v1 |
| 2, complex points near the axis | L (12.3) | passes for kernels 2 and 3, with no bound on the distance from the axis |
| 3, points that meet a fixed end | M (12.4) | passes with ordered sites, for kernels 8, 11 and 16 and for data points |
| 4, non-integer gaps on Atomic grids | N (12.5) | passes for kernels 12 to 16; 17 and 20 were not run and do not support Atomic grids in v1 |
| 5, reach | O (12.6) | sets the reach, the tables in $n$ and the rows in $1/n$ |
| 6, Chebyshev in a parameter | P (12.7) | passes, but per-site closed forms serve without a table |
| 8, limit rows | Q (12.8) | passes |
| 9, node count per order for extra families | R (12.9) | sets the stencil widths |
| 10, meeting-exponent rule | S (12.10) | passes, with $\gamma$ the lowest exponent that can occur |

Item 7, the per-output error of the shifted FMM, belongs to M3. Not run: data points at gaps beyond 31 steps, a grid end with an earlier site and an outside point, and the rows in $1/n$ at $\theta = \tfrac12$ (Section 12.6); a complex site within reach of a grid end and complex points on Sinh and Atomic grids end to end (Section 12.7); and kernels 17 and 20 on Atomic grids (Section 12.5).
```

- [ ] **Step 6: Check the quoted numbers against the output**

Run: `python3 numbers_in_outputs.py`
Expected: `518 numbers in Section 12; not in any output: none`. Section 12.11 quotes no new numbers.

- [ ] **Step 7: Update the spec**

In the Status line, replace `Milestone M0 updates this spec where its checks require it (Section 17).` with `Milestone M0 checked the math items and updated this spec where the checks required it; the verdicts are in Section 18.`

In the Background line, replace `` (Sections 1 to 11) and `notes/checks.py` (checks A to I). Both are `` with `` (Sections 1 to 12), `notes/checks.py` (checks A to I) and `notes/check_j.py` to `notes/check_s.py` (checks J to S). All are ``.

In Section 17, replace `M0 and M1 do not depend on each other and come first.` with `` M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`. ``

In Section 18, replace:

```markdown
| 10 | Meeting-exponent rule | `summary`, chain examples | predicted exponents and logs against the closed forms of notes Section 10 | `summary` shows the leading exponent only |
```

with:

```markdown
| 10 | Meeting-exponent rule | `summary`, chain examples | predicted exponents and logs against the closed forms of notes Section 10 | `summary` shows the leading exponent only |

**Verdicts.** M0 checked every item except 7, which belongs to M3 (notes Section 12, checks K to S):

- **Item 1** passes: every kernel reaches its predicted order for $k$ up to 10, with the declarations of Section 6.5 (check K).
- **Item 2** passes for kernels 2 and 3, with no bound on the distance from the axis. The weights agree with Wu's coefficients, and the node on a complex site goes into $C$ (Section 10, step 7; check L).
- **Item 3** passes with ordered sites (Section 9.1) for kernels 8, 11 and 16 and for data points. Criterion 3 is stated as an order (Section 3; check M).
- **Item 4** passes for kernels 12 to 16, with per-site weights for $y < r_0$ and universal weights beyond. Kernels 17 and 20 were not run, so they do not support Atomic grids in v1 (check N).
- **Item 5** sets the reach (Section 9.1) and the tables: tables in $n$ below 32, and 35 rows in $1/n$ beyond (Section 9.3; check O).
- **Item 6** passes, but v1 needs no table: per-site closed forms give the moments at complex points on mapped grids as fast as a lookup, with nothing to build or ship (Sections 9.2 and 9.3; check P).
- **Item 8** passes: the limit row returns $H(0) = 2 h(0)$ exactly, and M5 builds limit rows (Section 8; check Q).
- **Item 9** sets the stencil widths (Sections 4.3 and 9.4; check R).
- **Item 10** passes, with $\gamma$ read as the lowest exponent that can occur. A complex point counts $\alpha/2$, and factors in $y$ go into $R$ (Sections 4.3 and 8; check S).

**Not run.** The milestone that builds each of these cases checks it first: data points at gaps beyond 31 steps and the rows in $1/n$ at $\theta = \tfrac12$ (Section 9.3); a grid end with an earlier site and an outside point (Section 9.1); a complex site within reach of a grid end, or of its mirror under parity; and complex points on Sinh and Atomic grids end to end, where check P checked only the maps.
```

- [ ] **Step 8: Commit**

```bash
cd /home/ohaas/phd/openConv
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -m "docs(spec): verdicts of the math checks (M0)"
```

M0 is then complete: every item except 7 has a verdict, and the spec is updated where the checks required it (spec Section 17). Report the verdicts and the cases that were not run (notes Section 12.11) to the user. Push only when the user says so.
