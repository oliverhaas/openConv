"""The routes against each other (spec Sections 9.2 and 14): Hurwitz, Abel-Plana, the series, Euler-Maclaurin against
the Lorentzian's closed form and Abel-Plana, and 80 digits."""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import pytest

from openconv._core import moments
from openconv.weights import Earlier, Factor, Problem, compute, routes
from openconv.weights.routes import COUNT, CTX, abel_plana, far_product, first_node, hurwitz, num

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


def both(*cases, default=2):
    """The first cases run by default, all of them in the slow job."""
    return [pytest.param(*c, marks=() if i < default else pytest.mark.slow) for i, c in enumerate(cases)]


@pytest.mark.parametrize(("alpha", "theta"), both((-HALF, HALF), (-THIRD, THIRD), (-HALF, 0), (HALF, 0), (HALF, HALF)))
def test_abel_plana_matches_hurwitz(alpha, theta):
    a, al = first_node(theta, 1), num(alpha)
    plana = abel_plana(lambda _: CTX.one, a, alpha)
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
    reference = abel_plana(lambda x: ((x - cc) ** 2 + la**2) ** CTX.mpf(-0.5), first_node(theta, 1), Fraction(0))
    problem = Problem(Factor(0), theta, (1,), outside=(Factor(-1, c, lift=lam),))
    assert worst(compute(problem), reference) < 1e-36


def test_one_side_with_a_far_pair_matches_abel_plana_next_to_a_real_point():
    """A branch point half a step behind the grid end and a soft Coulomb pair 40 steps behind it: the nodes run past
    both before the Euler-Maclaurin series starts (spec 9.2)."""
    c, b = num(-HALF), num(-40)
    reference = abel_plana(
        lambda x: (x - c) ** CTX.mpf(-0.5) * ((x - b) ** 2 + 4) ** CTX.mpf(-0.5),
        first_node(Fraction(0), 1),
        Fraction(0),
    )
    problem = Problem(Factor(0), 0, (1,), outside=(Factor(-HALF, -HALF), Factor(-1, -40, lift=2)))
    assert worst(compute(problem), reference) < 1e-36


def far_power(alpha, gap, a):
    """Z_m of one side for |x + gap|^alpha, nodes x = a + i: in powers of x + gap the sum is Hurwitz's zeta at
    a + gap, and the integral is gap^(m + alpha + 1) B(m + 1, -alpha - m - 1), both continued in alpha."""
    with CTX.workdps(160):
        al, d, aa = num(alpha), num(gap), num(a)
        zeta = [CTX.zeta(-al - i, aa + d) for i in range(COUNT)]
        sums = [CTX.fsum(math.comb(m, i) * (-d) ** (m - i) * zeta[i] for i in range(m + 1)) for m in range(COUNT)]
        beta = [d ** (m + al + 1) * CTX.gamma(m + 1) * CTX.gamma(-al - m - 1) / CTX.gamma(-al) for m in range(COUNT)]
        return [s - b for s, b in zip(sums, beta, strict=True)]


def relative(got, reference):
    return max(abs(a / b - 1) for a, b in zip(got, reference, strict=True))


@pytest.mark.parametrize(
    ("alpha", "gap", "theta"),
    both(
        (Fraction(51, 2), 30, 0),
        (Fraction(-201, 2), 5, 0),
        (HALF, 5, HALF),
        (Fraction(-51, 2), 30, 0),
        (Fraction(201, 2), 30, 0),
        (Fraction(501, 2), 64, 0),
        default=3,
    ),
)
def test_one_side_matches_the_hurwitz_form_behind_a_far_power(alpha, gap, theta):
    """The series past the hump of its first terms and where it stops short of 40 digits, and Abel-Plana on a far
    factor far from 1 and on its tail from a half step."""
    first = first_node(theta, 1)
    got = routes.side(Fraction(0), 1, first, Factor(0), (Factor(alpha, -gap),))
    assert relative(got, far_power(alpha, gap, first)) < 1e-36


def test_one_side_holds_a_point_off_the_axis_far_below_1():
    """Euler-Maclaurin stops its series by the size of the factor where it starts, here 4e-100, against Abel-Plana at
    80 digits."""
    first = first_node(Fraction(0), 1)
    with CTX.workdps(80):
        c, lam, alpha = num(-3), num(30), num(-60)
        reference = abel_plana(lambda x: ((x - c) ** 2 + lam**2) ** (alpha / 2), first, Fraction(0))
    got = routes.side(Fraction(0), 1, first, Factor(0), (Factor(-60, -3, lift=30),))
    assert relative(got, reference) < 1e-36


@pytest.mark.parametrize("alpha", [-100, -200])
def test_one_side_matches_abel_plana_behind_a_pair_of_a_large_exponent(alpha):
    """A pair 33 steps behind the first node and a step off the axis: the Euler-Maclaurin series starts where its
    smallest term falls below 10^-dps for a factor this steep (spec 9.2)."""
    c, half = num(-33), num(alpha) / 2
    reference = abel_plana(lambda x: ((x - c) ** 2 + 1) ** half, first_node(Fraction(0), 1), Fraction(0))
    problem = Problem(Factor(0), 0, (1,), outside=(Factor(alpha, -33, lift=1),))
    assert relative(compute(problem), reference) < 1e-36


def test_the_finite_part_holds_a_factor_far_below_1():
    """At alpha = -1, head's integral near 0 by the size of the factor there, 2e-48."""
    got = routes.head(Factor(-1), [Factor(-100, -3)], num(2), 1)
    with CTX.workdps(200):
        reference = routes.head(Factor(-1), [Factor(-100, -3)], num(2), 1)
    assert relative(got, reference) < 1e-36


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


F = Fraction
PLANA = {
    "no parts": ([], F(1, 2), F(5, 4), 2, F(0), 1, 1),
    "one far factor": ([(40, F(-7, 10), 0, 1)], F(1, 3), F(-3, 10), 0, F(0), 1, 1),
    "logs": ([(35, HALF, 1, 1), (50, -HALF, 0, 1)], F(7, 10), HALF, 1, F(3, 10), 1, 1),
    "alpha -1, s -1": ([(31, 2, 2, HALF)], F(3, 2), F(-1), 0, F(5, 2), -1, -1),
    "alpha -1 with a log": ([(3, -HALF, 0, 1)], HALF, F(-1), 1, F(0), 1, 1),
    "near branch point": ([(HALF, -HALF, 0, 1)], F(1), F(0), 0, F(0), 1, 1),
    "large exponents": ([(2, -2, 0, 1)], HALF, F(3), 0, F(7), 1, 1),
    "riesz far point": ([(F(283, 10), F(-3, 10), 0, 1)], F(1), F(0), 0, F(0), -1, 1),
    "log far point": ([(F(287, 10), F(0), 1, 1)], F(1), F(0), 0, F(0), 1, 1),
}


def compiled(parts, a, alpha, logs, origin, s, sgn, prec=None, degrees=None):  # noqa: PLR0913, PLR0917
    prec = CTX.prec if prec is None else prec
    degrees = routes.TANH_SINH.guess_degree(prec) + 2 if degrees is None else degrees
    return moments.abel_plana(parts, a, alpha, logs, origin, s, sgn, prec, degrees)


def reference(parts, a, alpha, logs, origin, s, sgn):  # noqa: PLR0913, PLR0917
    far = [(F(d), Factor(e, logs=lg, unit=u)) for d, e, lg, u in parts]
    return abel_plana(far_product(far, sgn), a, alpha, logs, origin, s)


@pytest.mark.parametrize("name", PLANA)
def test_the_compiled_abel_plana_is_as_accurate_as_mpmath(name):
    got = [CTX.mpf(x) for x in compiled(*PLANA[name])]
    want = reference(*PLANA[name])
    with CTX.workprec(CTX.prec + 64):
        exact = reference(*PLANA[name])
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - CTX.prec))


def test_the_compiled_abel_plana_matches_mpmath_at_80_digits():
    with CTX.workdps(80):
        got = [CTX.mpf(x) for x in compiled(*PLANA["logs"])]
        assert worst(got, reference(*PLANA["logs"])) < 2.0 ** (10 - CTX.prec)


def test_the_compiled_abel_plana_gives_the_same_bits_from_threads():
    precs = [136, 170, 203, 236] * 2
    alone = {p: compiled(*PLANA["logs"], prec=p) for p in precs}
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda p: compiled(*PLANA["logs"], prec=p), precs))
    assert found == [alone[p] for p in precs]


def changed(**change):
    parts, a, alpha, logs, origin, s, sgn = PLANA["one far factor"]
    return {"parts": parts, "a": a, "alpha": alpha, "logs": logs, "origin": origin, "s": s, "sgn": sgn} | change


@pytest.mark.parametrize(
    "change",
    [
        {"alpha": F(-3, 2)},
        {"a": 0},
        {"parts": [(0, F(-7, 10), 0, 1)]},
        {"parts": [(40, F(-7, 10), 0, 0)]},
        {"prec": moments.MAX_PREC + 1},
        {"parts": [(40, F(-7, 10), 0, 1)] * (moments.MAX_PARTS + 1)},
        {"degrees": 0},
        {"degrees": moments.MAX_DEGREES + 1},
        {"logs": -1},
        {"logs": moments.MAX_LOGS + 1},
        {"parts": [(40, F(-7, 10), moments.MAX_LOGS + 1, 1)]},
        {"s": 0},
        {"sgn": 2},
    ],
    ids=lambda c: next(iter(c)) + " " + str(c[next(iter(c))])[:20],
)
def test_the_compiled_abel_plana_rejects_inputs_outside_its_rule(change):
    with pytest.raises(ValueError):
        compiled(**changed(**change))


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every moment")
def test_the_moments_of_a_far_point_come_from_c_within_its_tolerance(monkeypatch):
    problem = FAMILIES["logs"](5, HALF)
    got = compute(problem)
    monkeypatch.setattr(routes, "COMPILED", False)
    want = compute(problem)
    assert got != want
    assert worst(got, want) < 2.0 ** (10 - CTX.prec)
