"""Weights interpolated in 1/n from the rows, and folded at a grid end after far complex points, against weights solved
from the moments (spec Section 9.3)."""

from dataclasses import replace
from fractions import Fraction

import pytest

from openconv.weights import Earlier, Factor, Problem, cache, compute, moments, prefetch, solve, tables, weights
from openconv.weights.routes import CTX, value
from openconv.weights.tables import REFERENCE, ROWS, by_powers, far_points, interpolated, needed, powers, row

HALF = Fraction(1, 2)


def s_plus(k):
    return list(range(-((k - 1) // 2), k // 2 + 1))


FAMILIES = {  # the problem at n steps and theta, the stencil of k nodes, and the tolerance
    "lin": (
        lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(1, -n), Factor(-HALF, -2 * n))),
        s_plus,
        1e-20,
    ),
    "plain": (lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(-HALF, -2 * n),)), s_plus, 1e-18),
    "y2": (
        lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(-2, -n), Factor(-HALF, -2 * n))),
        s_plus,
        1e-17,
    ),
    "end": (
        lambda n, t: Problem(Factor(0), t, (-1,), earlier=(Earlier(Factor(-HALF, -n), (1,), s_plus(6)),)),
        lambda k: list(range(1 - k, 1)),
        1e-17,
    ),
    "guarded end": (  # a range end first, which holds no factor, then the far site
        lambda n, t: Problem(
            Factor(0),
            t,
            (-1,),
            earlier=(Earlier(Factor(0, -2 * n), (1,), s_plus(6)), Earlier(Factor(-HALF, -n), (1, -1), s_plus(6))),
        ),
        lambda k: list(range(1 - k, 1)),
        1e-17,
    ),
    "held end": (  # the far point held beyond a range end
        lambda n, t: Problem(
            Factor(0),
            t,
            (-1,),
            earlier=(Earlier(Factor(0, -Fraction(n) / 2), (1,), s_plus(6), outside=(Factor(-HALF, -n),)),),
            outside=(Factor(-HALF, -n),),
        ),
        lambda k: list(range(1 - k, 1)),
        1e-17,
    ),
}
SAMPLE = ((1, 10, 19), (32, Fraction(65, 2), 1000, 5000))
FULL = (
    range(1, 20),
    (32, Fraction(65, 2), 33, 37, Fraction(181, 4), 50, 77, 100, 128, 129, 200, 333, 1000, 5000, 100000),
)


def interpolation_error(family, theta, ks, ns):
    """The largest difference over k and n, in units of the largest weight or the far factors at the site."""
    make, stencil, _ = FAMILIES[family]
    problems = [make(n, theta) for n in ns]
    prefetch([row(problems[0], Fraction(i, REFERENCE)) for i in range(ROWS)] + problems)
    worst = 0
    for p in problems:
        far = far_points(p)
        for k in ks:
            direct = solve(moments(p), stencil(k), theta, k)
            unit = max(value(far, CTX.zero), *(abs(d) for d in direct))
            got = interpolated(p, tuple(stencil(k)), k)
            worst = max(worst, max(abs(a - b) for a, b in zip(got, direct, strict=True)) / unit)
    return worst


@pytest.mark.parametrize(("family", "theta"), [("lin", HALF), ("end", 0), ("guarded end", 0), ("held end", 0)])
def test_rows_match_the_solved_weights(family, theta):
    assert interpolation_error(family, theta, *SAMPLE) < FAMILIES[family][2]


@pytest.mark.slow
@pytest.mark.parametrize("theta", [0, HALF])
@pytest.mark.parametrize("family", FAMILIES)
def test_rows_match_the_solved_weights_everywhere(family, theta):
    assert interpolation_error(family, theta, *FULL) < FAMILIES[family][2]


LOGS = {  # far logs, which take their distance as unit in the rows: the problem, the stencil and the tolerance
    "outside": (
        lambda n, t: Problem(Factor(-HALF, logs=1), t, (1,), outside=(Factor(-HALF, -2 * n, logs=2),)),
        s_plus,
        1e-19,
    ),
    "end": (
        lambda n, t: Problem(Factor(0), t, (-1,), earlier=(Earlier(Factor(-HALF, -n, logs=2), (1,), s_plus(6)),)),
        lambda k: list(range(1 - k, 1)),
        1e-18,
    ),
}


@pytest.mark.parametrize("theta", [0, HALF])
@pytest.mark.parametrize("family", LOGS)
def test_rows_with_far_logs_match_the_solved_weights(family, theta):
    """Every tuple of log powers, turned from the distance as unit into unit 1 (spec 9.3)."""
    make, stencil, tolerance = LOGS[family]
    problems = [make(n, theta) for n in SAMPLE[1]]
    prefetch([q for p in problems for q in needed(p)] + [p.reduced(w) for p in problems for w in powers(p)])
    for p in problems:
        for k in SAMPLE[0]:
            got = by_powers(p, tuple(stencil(k)), k)
            direct = {w: solve(moments(p.reduced(w)), stencil(k), theta, k) for w in powers(p)}
            unit = max(abs(value(far_points(p), CTX.zero)), *(abs(d) for ds in direct.values() for d in ds))
            assert max(abs(a - b) for w in direct for a, b in zip(got[w], direct[w], strict=True)) / unit < tolerance


@pytest.mark.parametrize(
    "problem",
    [
        FAMILIES["lin"][0](40, HALF),
        Problem(Factor(-HALF, logs=1), HALF),
        FAMILIES["end"][0](3, 0),
        LOGS["outside"][0](40, HALF),
        LOGS["end"][0](40, 0),
    ],
    ids=["rows", "logs", "solved", "far logs", "far logs at an end"],
)
def test_needed_lists_the_moments_weights_loads(problem, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(tables, "_ROWS", {})
    prefetch(needed(problem))

    def fail(p):
        raise AssertionError(f"not prefetched: {p}")

    monkeypatch.setattr(cache, "work", fail)
    weights(problem, s_plus(6))


def after(theta, *factors, side=1):
    """A grid end summing on side after a complex site at each lifted factor and a data site at each other one, the
    factors given at their distance from the end."""

    def site(f):
        f = replace(f, at=side * f.at)
        return Earlier(Factor(0, f.at), (1, -1), s_plus(6), lifted=[f]) if f.lift else Earlier(f, (1, -1), s_plus(6))

    return Problem(Factor(0), theta, (side,), [site(f) for f in factors])


FOLDED = {
    "Lorentzian at the fold gap": after(0, Factor(-2, 12, lift=Fraction(1, 10**4))),
    "soft Coulomb": after(HALF, Factor(-1, 15, lift=1)),
    "logs": after(HALF, Factor(-1, 13, logs=2, lift=HALF)),
    "with a data site": after(HALF, Factor(-2, 20, lift=2), Factor(-HALF, 14)),
    "right end": after(0, Factor(-2, 12, lift=Fraction(1, 3)), side=-1),
}


@pytest.mark.parametrize("problem", FOLDED.values(), ids=FOLDED.keys())
def test_a_grid_end_after_far_complex_points_folds_their_series(problem):
    """The Taylor series of the earlier factors summed term by term beyond the end, against the moments (spec 9.3)."""
    z = compute(problem)
    for k in (1, 2, 6, 10, 19):
        stencil = tuple(range(k)) if problem.sides == (1,) else tuple(range(1 - k, 1))
        direct = solve(z, stencil, problem.theta, k)
        got = tables.fold(problem, stencil, k)
        assert max(abs(a - b) for a, b in zip(got, direct, strict=True)) / max(abs(d) for d in direct) < 1e-20


def test_a_grid_end_that_folds_needs_no_moments(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})

    def fail(p):
        raise AssertionError(f"computed: {p}")

    monkeypatch.setattr(cache, "work", fail)
    problem = FOLDED["Lorentzian at the fold gap"]
    assert needed(problem) == []
    weights(problem, range(6))


def test_complex_points_take_no_rows():
    """A real point beyond 31 steps leaves the moments of a site with complex points to its own problem."""
    problem = Problem(Factor(-HALF), HALF, (1,), outside=(Factor(-HALF, -40),), lifted=(Factor(-2, -HALF, lift=1),))
    got = by_powers(problem, tuple(s_plus(6)), 6)[()]
    direct = solve(compute(problem), s_plus(6), HALF, 6)
    assert max(abs(a - b) for a, b in zip(got, direct, strict=True)) / max(abs(d) for d in direct) < 1e-30
