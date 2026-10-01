"""The routes against each other (spec Sections 9.2 and 14): Hurwitz, Abel-Plana, the series, and 80 digits."""

import math
from fractions import Fraction

import pytest

from openconv.weights import Earlier, Factor, Problem, compute, routes
from openconv.weights.routes import COUNT, CTX, abel_plana, first_node, hurwitz, num

HALF, THIRD = Fraction(1, 2), Fraction(1, 3)


def s_plus(k):
    return list(range(-((k - 1) // 2), k // 2 + 1))


def worst(got, reference):
    """The largest relative difference; moments that vanish exactly count against 1e-30."""
    return max(abs(a - b) / max(abs(b), CTX.mpf(10) ** -30) for a, b in zip(got, reference, strict=True))


FAMILIES = {
    "lin": lambda g, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(1, -g), Factor(-HALF, -2 * g))),
    "plain": lambda g, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(-HALF, -g),)),
    "y2": lambda g, t: Problem(Factor(-HALF), t, (1,), outside=(Factor(-2, -g), Factor(-HALF, -2 * g))),
    "end": lambda g, t: Problem(Factor(0), t, (-1,), earlier=(Earlier(Factor(-HALF, -g), (1,), s_plus(6)),)),
    "logs": lambda g, t: Problem(Factor(-HALF, logs=1), t, (1,), outside=(Factor(-HALF, -g, logs=2),)),
    "principal value": lambda g, t: Problem(
        Factor(-1, odd=True),
        t,
        (1, -1),
        earlier=(Earlier(Factor(-HALF, -g), (1, -1), s_plus(6)),),
    ),
}


def both(*cases):
    """The first cases run by default, all of them in the slow job."""
    return [pytest.param(*c, marks=() if i < 2 else pytest.mark.slow) for i, c in enumerate(cases)]


@pytest.mark.parametrize(("alpha", "theta"), both((-HALF, HALF), (-THIRD, THIRD), (-HALF, 0), (HALF, 0), (HALF, HALF)))
def test_abel_plana_matches_hurwitz(alpha, theta):
    a, al = first_node(theta, 1), num(alpha)
    plana = [abel_plana(lambda x, m=m: x**m, a, alpha) for m in range(COUNT)]
    assert worst(plana, [hurwitz(-al - m, num(a), 0) for m in range(COUNT)]) < 1e-38


@pytest.mark.parametrize(
    ("family", "theta"),
    [
        *both(("lin", HALF), ("end", 0), ("lin", 0), ("plain", 0), ("plain", HALF), ("y2", 0), ("y2", HALF)),
        *both(("logs", HALF), ("principal value", 0), ("end", HALF), ("logs", 0), ("principal value", HALF)),
    ],
)
def test_series_matches_abel_plana_where_it_takes_over(family, theta, monkeypatch):
    """At 30 steps, the smallest gap of the large-gap series (check O)."""
    problem = FAMILIES[family](routes.SERIES_GAP, theta)
    series = compute(problem)
    monkeypatch.setattr(routes, "SERIES_GAP", math.inf)
    assert worst(series, compute(problem)) < 1e-36


def test_value_holds_the_logs():
    """W at a node: the power times its logs, 0 on a point with a positive exponent, refused on a bare log."""
    assert routes.value([Factor(HALF, logs=2)], num(4)) == 2 * CTX.log(4) ** 2
    assert routes.value([Factor(HALF, logs=2)], CTX.zero) == 0
    with pytest.raises(ValueError, match="lies on a point with exponent 0, where the weight is infinite"):
        routes.value([Factor(0, logs=1)], CTX.zero)


SAMPLES = {
    "universal with a log": Problem(Factor(-THIRD, logs=1), THIRD, (1, -1)),
    "principal value with a log": Problem(Factor(-1, logs=1, odd=True), THIRD, (1, -1)),
    "series": FAMILIES["lin"](40, HALF),
    "grid end, series": FAMILIES["end"](40, HALF),
    "Abel-Plana": FAMILIES["lin"](5, HALF),
    "grid end, Abel-Plana": FAMILIES["end"](5, 0),
    "later site": Problem(Factor(HALF), 0, (1, -1), earlier=(Earlier(Factor(-HALF, -6), (1, -1), s_plus(6)),)),
}


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.slow) if "Abel" in n or "later" in n else n for n in SAMPLES],
)
def test_moments_hold_at_80_digits(name):
    z = compute(SAMPLES[name])
    with CTX.workdps(80):
        assert worst(z, compute(SAMPLES[name])) < 1e-37
