"""The routes against each other (spec Sections 9.2 and 14): Hurwitz, Abel-Plana, the series, Euler-Maclaurin against
the Lorentzian's closed form and Abel-Plana, and 80 digits."""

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


def lorentzian(c, lam, a):
    """Z_m of one side for 1/((x - c)^2 + lam^2), nodes x = a + i, i >= 0: that is Im(1/(x - z))/lam for
    z = c + i lam, where x^m/(x - z) is a polynomial plus z^m/(x - z), whose sum less the integral is a digamma.
    The two parts cancel about m log10|z| digits, so the reference takes 100."""
    with CTX.workdps(100):
        z, aa, la = num(c) + 1j * num(lam), num(a), num(lam)
        tail = CTX.log(-z) - CTX.digamma(aa - z)
        poly = [CTX.fsum(z ** (m - 1 - i) * CTX.zeta(-i, aa) for i in range(m)) for m in range(COUNT)]
        return [CTX.im(p + z**m * tail) / la for m, p in enumerate(poly)]


@pytest.mark.parametrize("lam", [Fraction(1, 10**4), Fraction(3, 10), 3])
@pytest.mark.parametrize("delta", [Fraction(-37, 100), HALF])
def test_complex_site_matches_the_lorentzian_closed_form(delta, lam):
    """The site at the node nearest the pole, delta steps along and lam steps off the axis (check P). The
    sides cancel about 6 digits of Z_1 at lam = 3."""
    right, left = lorentzian(delta, lam, 1), lorentzian(-delta, lam, 1)
    with CTX.workdps(100):
        reference = [r + (-1) ** m * x for m, (r, x) in enumerate(zip(right, left, strict=True))]
    assert worst(compute(Problem(lifted=(Factor(-2, delta, lift=lam),))), reference) < 1e-34


@pytest.mark.parametrize(
    ("c", "lam", "theta"),
    [(Fraction(-61, 2), 3, 0), (Fraction(23, 10), 1, HALF), (Fraction(-61, 2), Fraction(1, 10**4), HALF)],
)
def test_one_side_matches_the_lorentzian_closed_form(c, lam, theta):
    """A pole far behind the site or ahead of it on the summed side, where the sums run past it. A grid end that holds
    complex points alone takes the sums beyond it instead (spec 10), so the route is called directly."""
    first = first_node(theta, 1)
    got = routes.side(Fraction(0), 1, first, Factor(0), (Factor(-2, c, lift=lam),))
    assert worst(got, lorentzian(c, lam, first)) < 1e-36


@pytest.mark.parametrize(("c", "lam", "theta"), both((Fraction(-5, 2), 1, HALF), (Fraction(-3, 2), Fraction(1, 10), 0)))
def test_one_side_matches_abel_plana_at_branch_points(c, lam, theta):
    """The soft Coulomb factor, whose branch points lie behind the first node, where Abel-Plana holds."""
    cc, la = num(c), num(lam)
    reference = [
        abel_plana(lambda x, m=m: ((x - cc) ** 2 + la**2) ** CTX.mpf(-0.5) * x**m, first_node(theta, 1), Fraction(0))
        for m in range(COUNT)
    ]
    problem = Problem(Factor(0), theta, (1,), outside=(Factor(-1, c, lift=lam),))
    assert worst(compute(problem), reference) < 1e-36


def test_one_side_with_a_far_pair_matches_abel_plana_next_to_a_real_point():
    """A branch point half a step behind the grid end and a soft Coulomb pair 40 steps behind it: the nodes run past
    both before the Euler-Maclaurin series starts (spec 9.2)."""
    c, b = num(-HALF), num(-40)
    reference = [
        abel_plana(
            lambda x, m=m: (x - c) ** CTX.mpf(-0.5) * ((x - b) ** 2 + 4) ** CTX.mpf(-0.5) * x**m,
            first_node(Fraction(0), 1),
            Fraction(0),
        )
        for m in range(COUNT)
    ]
    problem = Problem(Factor(0), 0, (1,), outside=(Factor(-HALF, -HALF), Factor(-1, -40, lift=2)))
    assert worst(compute(problem), reference) < 1e-36


def test_value_holds_the_logs():
    """W at a node: the power times its logs, 0 on a point with a positive exponent, refused on a bare log, and
    finite at the real part of a point off the axis."""
    assert routes.value([Factor(HALF, logs=2)], num(4)) == 2 * CTX.log(4) ** 2
    assert routes.value([Factor(-2, logs=1, lift=2)], CTX.zero) == CTX.log(2) / 4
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
    "complex site": Problem(lifted=(Factor(-1, Fraction(-37, 100), lift=Fraction(3, 10)),)),
    "later site with a complex point": Problem(
        Factor(-HALF),
        HALF,
        (1, -1),
        earlier=(Earlier(Factor(-HALF, -6), (1, -1), s_plus(6)),),
        lifted=(Factor(-2, HALF, lift=1),),
    ),
}


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.slow) if "Abel" in n or "later" in n else n for n in SAMPLES],
)
def test_moments_hold_at_80_digits(name):
    z = compute(SAMPLES[name])
    with CTX.workdps(80):
        assert worst(z, compute(SAMPLES[name])) < 1e-37
