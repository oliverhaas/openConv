"""Weights interpolated in 1/n from the rows, and folded at a grid end after far complex points, against weights solved
from the moments (spec Section 9.3)."""

import math
from copy import replace
from fractions import Fraction

import numpy as np
import pytest

from openconv.weights import Earlier, Factor, Problem, cache, compute, moments, prefetch, solve, tables, weights
from openconv.weights.routes import CTX, first_node, side, value
from openconv.weights.tables import by_powers, far_points, needed, powers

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
    prefetch([q for p in problems for q in needed(p)] + problems)
    worst = 0
    for p in problems:
        far = far_points(p)
        for k in ks:
            direct = solve(moments(p), stencil(k), theta, k)
            unit = max(value(far, CTX.zero), *(abs(d) for d in direct))
            got = by_powers(p, tuple(stencil(k)), k)[()]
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
    "bare": (  # without the log of its nearest point, the gap is twice as wide
        lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(0, -n, logs=1), Factor(-HALF, -2 * n))),
        s_plus,
        1e-18,
    ),
}
STEEP = {  # far factors |x + n|^25.5, whose sixth Taylor coefficient in x = 1/n is 2e5: finer rows from 256 steps on
    "steep outside": (
        lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(Fraction(51, 2), -n),)),
        s_plus,
        2e-18,
    ),
    "steep end": (
        lambda n, t: Problem(Factor(0), t, (-1,), earlier=(Earlier(Factor(Fraction(51, 2), -n), (1,), s_plus(6)),)),
        lambda k: list(range(1 - k, 1)),
        2e-18,
    ),
    "steep far logs": (
        lambda n, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(Fraction(51, 2), -n, logs=1),)),
        s_plus,
        2e-18,
    ),
}
BY_POWERS = {**LOGS, **STEEP}


@pytest.mark.parametrize("theta", [0, HALF])
@pytest.mark.parametrize("family", BY_POWERS)
def test_rows_match_the_solved_weights_for_each_log_power(family, theta):
    """Every tuple of log powers, turned from the distance as unit into unit 1, and the gaps below finer rows solved
    (spec 9.3)."""
    make, stencil, tolerance = BY_POWERS[family]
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
@pytest.mark.usefixtures("nothing_shipped")
def test_needed_lists_the_moments_weights_loads(problem, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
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


ROW_T_AT = Fraction(-1714104154994995, 1125899906842624)
ROW = Factor(
    -2,
    13,
    lift=Fraction(4),
    shape=("de", Fraction(1, 8), ROW_T_AT, Fraction(-6)),
)
FOLDED = {
    "Lorentzian at the fold gap": after(0, Factor(-2, 12, lift=Fraction(1, 10**4))),
    "soft Coulomb": after(HALF, Factor(-1, 15, lift=1)),
    "logs": after(HALF, Factor(-1, 13, logs=2, lift=HALF)),
    "with a data site": after(HALF, Factor(-2, 20, lift=2), Factor(-HALF, 14)),
    "right end": after(0, Factor(-2, 12, lift=Fraction(1, 3)), side=-1),
    "far pair over the end": Problem(Factor(0), 0, (1,), outside=(Factor(-2, 0, lift=12),)),
    "far pairs, right end": Problem(Factor(0), HALF, (-1,), outside=(Factor(-1, -9, lift=8), Factor(-2, -30, lift=6))),
    "exp shape": after(HALF, Factor(-2, 13, lift=Fraction(16 * math.pi), shape=("exp", Fraction(1, 16)))),
    "exp shape, right end": after(
        0,
        Factor(-2, 13, lift=Fraction(16 * math.pi), shape=("exp", Fraction(1, 16))),
        side=-1,
    ),
    "de shape, right end": after(HALF, ROW, side=-1),
}


@pytest.mark.parametrize("problem", FOLDED.values(), ids=FOLDED.keys())
def test_a_grid_end_after_far_complex_points_folds_their_series(problem):
    """The Taylor series of the earlier factors summed term by term beyond the end, against the moments (spec 9.3)."""
    assert tables.folds(problem)
    z = compute(problem)
    for k in (1, 2, 6, 10, 19):
        stencil = tuple(range(k)) if problem.sides == (1,) else tuple(range(1 - k, 1))
        direct = solve(z, stencil, problem.theta, k)
        got = tables.fold(problem, stencil, k)
        assert max(abs(a - b) for a, b in zip(got, direct, strict=True)) / max(abs(d) for d in direct) < 1e-20


@pytest.mark.parametrize(
    ("problem", "folds"),
    [
        (after(HALF, ROW, side=-1), True),
        (after(HALF, ROW), False),
        (after(HALF, replace(ROW, at=Fraction(8)), side=-1), False),
        (after(HALF, replace(ROW, shape=("de", Fraction(1, 8), ROW_T_AT, Fraction(6))), side=-1), False),
        (after(HALF, replace(ROW, shape=("de", Fraction(1, 8), Fraction(-69, 40), Fraction(1))), side=-1), False),
    ],
)
def test_a_grid_end_folds_a_doubleexp_shape_by_its_roots(problem, folds):
    assert tables.folds(problem) is folds


@pytest.mark.usefixtures("nothing_shipped")
def test_a_grid_end_that_folds_needs_no_moments(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))

    def fail(p):
        raise AssertionError(f"computed: {p}")

    monkeypatch.setattr(cache, "work", fail)
    problem = FOLDED["Lorentzian at the fold gap"]
    assert needed(problem) == []
    weights(problem, range(6))


@pytest.mark.parametrize(
    "problem",
    [
        after(0, Factor(-10, 12, lift=Fraction(1, 10**4))),
        Problem(Factor(0), 0, (1,), outside=(Factor(-30, 0, lift=12),)),
    ],
    ids=["exponent -10", "exponent -30 over the end"],
)
def test_a_grid_end_after_steep_complex_points_matches_the_solved_weights(problem):
    """Points 12 steps away whose series falls too slowly to fold at k = 19: the weights come from the moments (spec
    9.3)."""
    stencil = tuple(range(19))
    got = by_powers(problem, stencil, 19)[()]
    direct = solve(compute(problem), stencil, problem.theta, 19)
    assert max(abs(a - b) for a, b in zip(got, direct, strict=True)) / max(abs(d) for d in direct) < 1e-20


def poisson(m, at, lift, theta, terms=40):
    """sum_n g(n + theta) - int g for g = x^m / ((x - at)^2 + lift^2), from the transform of x^m P, (i d/dw)^m P^,
    at w = 2 pi k, k != 0."""
    a, b, c = (CTX.mpf(v.numerator) / v.denominator for v in map(Fraction, (at, lift, theta)))
    total = CTX.zero
    for k in range(1, terms):
        w = 2 * CTX.pi * k
        total += (-1j * (b + 1j * a)) ** m * CTX.exp(-(b + 1j * a) * w) * CTX.expj(w * c)
        total += (1j * (b - 1j * a)) ** m * CTX.exp(-(b - 1j * a) * w) * CTX.expj(-w * c)
    return CTX.re(total) * CTX.pi / b


@pytest.mark.parametrize(("theta", "at", "lift"), [(0, 0, 6), (HALF, -9, 8), (HALF, -30, 6)])
def test_a_grid_end_of_far_complex_points_corrects_its_own_terms(theta, at, lift):
    """Without earlier sites, a grid end that holds a far complex point takes minus the sums beyond it. These moments
    differ from the sums on its side by the point's terms of the Poisson sum, which the trapezoidal rule keeps and
    leaves below eps at least R steps off the axis (spec 9.1 and 10)."""
    s = 1 if at >= 0 else -1
    problem = Problem(Factor(0), theta, (s,), outside=(Factor(-2, at, lift=lift),))
    direct = side(Fraction(0), s, first_node(problem.theta, s), Factor(0), problem.outside)
    for m, (d, z) in enumerate(zip(direct, compute(problem), strict=True)):
        want = poisson(m, at, lift, theta)
        assert abs(d - z - want) < 1e-36 * max(abs(d), abs(want))  # 6e-38


def test_complex_points_take_no_rows():
    """A real point beyond 31 steps leaves the moments of a site with complex points to its own problem."""
    problem = Problem(Factor(-HALF), HALF, (1,), outside=(Factor(-HALF, -40),), lifted=(Factor(-2, -HALF, lift=1),))
    got = by_powers(problem, tuple(s_plus(6)), 6)[()]
    direct = solve(compute(problem), s_plus(6), HALF, 6)
    assert max(abs(a - b) for a, b in zip(got, direct, strict=True)) / max(abs(d) for d in direct) < 1e-30


def test_members_of_a_family_differ_only_in_the_gap():
    lin = FAMILIES["lin"][0]
    assert tables.family(lin(40, HALF)) == tables.family(lin(1000, HALF)) is not None
    assert tables.family(lin(40, HALF)) != tables.family(lin(40, 0))
    assert tables.family(lin(31, HALF)) is None


AT_ONCE = {**FAMILIES, **{f"far logs {name}": case for name, case in LOGS.items()}, **STEEP}
GAPS = (32, Fraction(65, 2), 33, 50, 129, 1000, 5000, 100000)


@pytest.mark.parametrize("theta", [0, HALF])
@pytest.mark.parametrize("family", AT_ONCE)
def test_rows_at_once_match_the_rows_at_40_digits(family, theta):
    """The rows rounded to double and interpolated in double for every gap of the family at once, against weights(),
    which interpolates them at 40 digits (spec 9.3), relative to the largest weight or the far factors at the site."""
    make, stencil, _ = AT_ONCE[family]
    problems = [p for p in (make(n, theta) for n in GAPS) if tables.family(p) is not None]
    prefetch([q for p in problems for q in needed(p)])
    for k in (1, 6, 10, 19):
        got, twos = tables.batch(problems[0], np.array([float(tables.gap(p)) for p in problems]), tuple(stencil(k)), k)
        for number, p in enumerate(problems):
            want = weights(p, stencil(k), k)
            unit = max(abs(float(value(far_points(p), CTX.zero))), *(np.abs(w).max() for w in want.values()))
            assert max(np.abs(np.ldexp(got[w][number], twos[number]) - want[w]).max() for w in want) / unit < 1e-14
