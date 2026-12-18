"""The routes against each other (spec Sections 9.2 and 14): Hurwitz, Abel-Plana, the series, Euler-Maclaurin against
the Lorentzian's closed form and Abel-Plana, and 80 digits."""

import contextlib
import copy
import functools
import itertools
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from openconv._core import moments
from openconv.weights import Earlier, Factor, Problem, compute, kinds, routes, tables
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


def lorentzian(c, lam, a, dps=100):
    """Z_m of one side for 1/((x - c)^2 + lam^2), nodes x = a + i, i >= 0: that is Im(1/(x - z))/lam for
    z = c + i lam, where x^m/(x - z) is a polynomial plus z^m/(x - z), whose sum less the integral is a digamma.
    The two parts cancel about m log10|z| digits, so the reference takes 100 by default."""
    with CTX.workdps(dps):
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


@pytest.mark.parametrize(("c", "lam", "dps"), [(Fraction(400), 30, 40), (Fraction(0), 30, 100)])
def test_one_side_holds_a_pole_off_the_axis_ahead_of_the_site_or_level_with_it(c, lam, dps):
    with CTX.workdps(dps):
        got = routes.side(Fraction(0), 1, Fraction(1), Factor(0), (Factor(-2, c, lift=lam),))
        want = lorentzian(c, lam, 1, dps + 60)
        assert max(abs(g - w) for g, w in zip(got, want, strict=True)) < 10 ** (4 - dps) * max(map(abs, want))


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
    "exponents over 3": ([(40, F(1, 3), 0, 1), (45, F(-2, 3), 1, 1)], F(1, 3), HALF, 0, F(0), 1, 1),
    "exponents over 4 and 8": ([(40, F(-3, 4), 0, 1), (45, F(3, 8), 0, 1)], HALF, -THIRD, 0, F(1, 4), 1, -1),
    "exponent over 7": ([(38, F(5, 7), 0, 1)], F(2, 3), -HALF, 1, F(0), -1, 1),
    "denominator past 8": ([(40, F(1, 9), 0, 1)], HALF, F(1, 10), 0, F(0), 1, 1),
    "origin at -a": ([(F(5, 2), -HALF, 0, 1)], F(1), F(0), 0, F(-1), 1, 1),
}


def compiled(parts, a, alpha, logs, origin, s, sgn, prec=None, degrees=None, legendre=None):  # noqa: PLR0913, PLR0917
    prec = CTX.prec if prec is None else prec
    degrees = routes.TANH_SINH.guess_degree(prec) + 2 if degrees is None else degrees
    legendre = routes.legendre_degrees(prec) if legendre is None else legendre
    return moments.abel_plana(parts, a, alpha, logs, origin, s, sgn, prec, degrees, legendre)


def reference(parts, a, alpha, logs, origin, s, sgn):  # noqa: PLR0913, PLR0917
    far = [(F(d), Factor(e, logs=lg, unit=u)) for d, e, lg, u in parts]
    return abel_plana(far_product(far, sgn), a, alpha, logs, origin, s)


def as_accurate_as_mpmath(row, legendre=None):
    got = [CTX.mpf(x) for x in compiled(*row, legendre=legendre)]
    want = reference(*row)
    with CTX.workprec(CTX.prec + 64):
        exact = reference(*row)
    return worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - CTX.prec))


@pytest.mark.parametrize("name", PLANA)
def test_the_compiled_abel_plana_is_as_accurate_as_mpmath(name):
    assert as_accurate_as_mpmath(PLANA[name])


@pytest.mark.parametrize("name", PLANA)
def test_the_compiled_abel_plana_falls_back_to_tanh_sinh(name):
    assert as_accurate_as_mpmath(PLANA[name], legendre=3)


def held(row):
    """The compiled values within 2^(10 - prec) of mpmath at 64 more bits, where mpmath at prec too would take half as
    long again."""
    got = [CTX.mpf(x) for x in compiled(*row)]
    with CTX.workprec(CTX.prec + 64):
        exact = reference(*row)
    return worst(got, exact) <= 2.0 ** (10 - CTX.prec)


@pytest.mark.slow
def test_the_compiled_abel_plana_holds_at_480_bits():
    """The first precision of Gauss-Legendre degree 8, which the values meet with a factor of 300 to spare."""
    with CTX.workprec(480):
        assert held(PLANA["origin at -a"])


def doubled(row):
    """The compiled values within 2^(10 - prec) of their own at twice the precision, where Gauss-Legendre and tanh-sinh
    take higher degrees."""
    with CTX.workprec(2 * CTX.prec):
        exact = [CTX.mpf(x) for x in compiled(*row)]
    return worst([CTX.mpf(x) for x in compiled(*row)], exact) <= 2.0 ** (10 - CTX.prec)


@pytest.mark.slow
def test_the_compiled_abel_plana_holds_with_logs_at_480_bits():
    """Gauss-Legendre and tanh-sinh at 960 bits take one degree more, and the values meet the bound with a factor of 60
    to spare: mpmath at 544 bits took 5 s."""
    with CTX.workprec(480):
        assert doubled(PLANA["logs"])


def cold(precs, legendre):
    start = time.perf_counter()
    for prec in precs:
        compiled(*PLANA["riesz far point"], prec=prec, legendre=legendre)
    return time.perf_counter() - start


def test_the_compiled_abel_plana_is_fast_at_fresh_precisions():
    assert cold(range(241, 247), None) < 0.75 * cold(range(247, 253), 0)


SMALL = {
    "first node 1/10": ([(F(1, 4), -HALF, 0, 1)], F(1, 10), -HALF, 0, F(0), 1, 1),
    "first node 1/1000": ([(5, -HALF, 0, 1)], F(1, 1000), -HALF, 0, F(0), 1, 1),
}


@pytest.mark.parametrize(
    ("row", "check"),
    both((SMALL["first node 1/10"], held), (SMALL["first node 1/1000"], doubled), default=1),
    ids=list(SMALL),
)
def test_the_compiled_abel_plana_holds_small_first_nodes(row, check):
    """Against mpmath, and at the smaller node against the compiled values at twice the precision: mpmath took 4 s."""
    assert check(row)


def from_first_node(a):
    parts, _, *rest = SMALL["first node 1/1000"]
    start = time.perf_counter()
    compiled(parts, a, *rest, prec=136)
    return time.perf_counter() - start


def test_the_compiled_abel_plana_grades_small_first_nodes():
    from_first_node(F(1, 1000))
    from_first_node(F(1))
    assert min(from_first_node(F(1, 1000)) for _ in range(3)) < 4 * min(from_first_node(F(1)) for _ in range(3))


def tails(legendre):
    start = time.perf_counter()
    compiled(*PLANA["logs"], prec=136, legendre=legendre)
    return time.perf_counter() - start


def test_the_compiled_abel_plana_takes_gauss_legendre_on_the_tails():
    tails(None)
    tails(0)
    assert min(tails(None) for _ in range(3)) < min(tails(0) for _ in range(3)) / 2


def test_the_compiled_abel_plana_matches_mpmath_at_80_digits():
    with CTX.workdps(80):
        got = [CTX.mpf(x) for x in compiled(*PLANA["logs"])]
        assert worst(got, reference(*PLANA["logs"])) < 2.0 ** (10 - CTX.prec)


def test_the_compiled_abel_plana_gives_the_same_bits_from_threads(monkeypatch):
    precs = [136, 170, 203, 236] * 2
    alone = {p: compiled(*PLANA["logs"], prec=p) for p in precs}
    built = {}
    monkeypatch.setattr(moments, "_NODES", built)
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda p: compiled(*PLANA["logs"], prec=p), precs))
    assert found == [alone[p] for p in precs]
    assert {rule for rule, _, _ in built} == {0, 1}


@pytest.mark.parametrize(
    "call",
    [
        lambda prec: compiled(*PLANA["riesz far point"], prec=prec, degrees=8),
        lambda prec: compiled_head(prec, degrees=8),
    ],
    ids=["abel_plana", "head"],
)
def test_the_compiled_quadratures_share_tanh_sinh_nodes_within_64_bits(monkeypatch, call):
    built = {}
    monkeypatch.setattr(moments, "_NODES", built)
    for prec in range(193, 257, 9):
        call(prec)
    assert len([key for key in built if key[0] == 0]) == 1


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
        {"legendre": -1},
        {"legendre": moments.MAX_LEGENDRE + 1},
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


HEAD = {
    "one real factor ahead": (Factor(0), [Factor(HALF, F(5, 2))], HALF, 1),
    "two real factors, own power": (Factor(-HALF), [Factor(-HALF, F(-1, 4)), Factor(1, F(3, 2))], HALF, 1),
    "own power with logs": (Factor(HALF, logs=1, unit=THIRD), [Factor(F(-3, 10), -4, logs=2)], F(2), -1),
    "finite part with a log": (Factor(-1, logs=1), [Factor(-HALF, -3)], F(2), 1),
    "odd factor ahead": (Factor(-THIRD), [Factor(-HALF, 3, odd=True)], F(3, 2), 1),
    "lifted factor with a log": (Factor(0), [Factor(-2, F(1, 4), logs=1, lift=F(3, 10))], F(2), 1),
    "lifted and real": (Factor(HALF), [Factor(-1, F(7, 10), lift=F(1, 100)), Factor(-HALF, -2)], F(3), 1),
    "roots over 4 and 8": (Factor(-THIRD), [Factor(F(-3, 4), F(-1, 4)), Factor(F(3, 8), F(3, 2))], F(2), 1),
    "own power over 3 with logs": (Factor(F(2, 3), logs=1), [Factor(F(5, 7), -3)], F(2), -1),
    "own power past the bound": (Factor(F(-5, 9)), [Factor(F(1, 9), F(5, 2))], HALF, 1),
}


def head(own, rest, end, sgn):
    return routes.head(own, rest, num(end), sgn)


@pytest.mark.parametrize("name", HEAD)
def test_the_compiled_head_is_as_accurate_as_mpmath(name):
    got = head(*HEAD[name])
    with routes.reference():
        want = head(*HEAD[name])
        with CTX.workprec(CTX.prec + 64):
            exact = head(*HEAD[name])
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - CTX.prec))


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every moment")
def test_head_comes_from_c(monkeypatch):
    calls = []

    def spy(*args):
        calls.append(args)
        return compiled(*args)

    compiled = moments.head
    monkeypatch.setattr(moments, "head", spy)
    got = head(*HEAD["two real factors, own power"])
    with routes.reference():
        want = head(*HEAD["two real factors, own power"])
    assert len(calls) == 1
    assert worst(got, want) < 2.0 ** (10 - CTX.prec)


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference takes tanh-sinh")
def test_head_takes_its_series_in_c(monkeypatch):
    calls = {"series": 0, "tanh-sinh": 0}
    series, tanh_sinh = moments.head_series, moments.head

    def spy(name, f):
        def call(*args):
            calls[name] += 1
            return f(*args)

        return call

    monkeypatch.setattr(moments, "head_series", spy("series", series))
    monkeypatch.setattr(moments, "head", spy("tanh-sinh", tanh_sinh))
    got = head(*HEAD["one real factor ahead"])
    assert calls == {"series": 1, "tanh-sinh": 0}
    assert got == taylor_head(*HEAD["one real factor ahead"])


def test_the_compiled_head_stops_at_the_degree_of_mpmath(monkeypatch):
    monkeypatch.setattr(moments, "head_series", lambda *_: None)
    with CTX.workprec(249):
        got = head(Factor(0), [Factor(HALF, 167)], F(9, 4), 1)
        with routes.reference():
            want = head(Factor(0), [Factor(HALF, 167)], F(9, 4), 1)
    assert got == want


def compiled_head(prec=136, **change):
    args: dict[str, Any] = {
        "own": (HALF, 1, THIRD),
        "rest": [(F(-4), F(-3, 10), 2, F(1), F(0), False)],
        "points": [F(0), F(2)],
        "sgn": -1,
        "prec": prec,
        "degrees": routes.TANH_SINH.guess_degree(prec) + 2,
    }
    return moments.head(**(args | change))


def test_the_compiled_head_gives_the_same_bits_from_threads():
    precs = [136, 170, 203, 236] * 2
    alone = {p: compiled_head(p) for p in precs}
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(compiled_head, precs))
    assert found == [alone[p] for p in precs]


@pytest.mark.parametrize("on", [True, False])
def test_head_refuses_a_node_on_a_singular_point(on, monkeypatch):
    monkeypatch.setattr(routes, "COMPILED", on)
    with pytest.raises(ValueError, match="where the weight is infinite"):
        head(Factor(0), [Factor(-HALF, HALF)], F(1), 1)


def test_head_takes_mpmath_past_the_limits(monkeypatch):
    monkeypatch.setattr(moments, "MAX_PARTS", 1)
    got = head(*HEAD["two real factors, own power"])
    with routes.reference():
        assert got == head(*HEAD["two real factors, own power"])


@pytest.mark.parametrize(
    "change",
    [
        {"own": (F(-3, 2), 0, F(1))},
        {"own": (HALF, -1, F(1))},
        {"own": (HALF, 0, F(0))},
        {"rest": [(F(-4), HALF, 1, F(0), F(0), False)]},
        {"rest": [(F(-4), HALF, 0, F(1), F(-1), False)]},
        {"rest": [(F(-4), HALF, 0, F(1), F(1), True)]},
        {"rest": [(F(-4), HALF, moments.MAX_LOGS + 1, F(1), F(0), False)]},
        {"rest": [(F(-4), HALF, 0, F(1), F(0), False)] * (moments.MAX_PARTS + 1)},
        {"points": [F(0)]},
        {"points": [F(1, 4), F(1, 2)]},
        {"points": [F(0), F(1, 2), F(1, 4)]},
        {"points": [F(i, moments.MAX_POINTS) for i in range(moments.MAX_POINTS + 1)]},
        {"prec": moments.MAX_PREC + 1},
        {"degrees": 0},
        {"degrees": moments.MAX_DEGREES + 1},
        {"sgn": 2},
    ],
    ids=lambda c: next(iter(c)) + " " + str(c[next(iter(c))])[:30],
)
def test_the_compiled_head_rejects_inputs_outside_its_rule(change):
    with pytest.raises(ValueError):
        compiled_head(**change)


A = F(4389250418081793, 35184372088832)  # an Abel site at 124.75 in binary, as a mapped grid gives it
TAYLOR = {  # (own, rest, end, sgn), each within the reach of the series
    "data end, log ahead": (Factor(HALF), [Factor(0, 2, logs=1)], F(1), 1),
    "log end, power ahead": (Factor(0, logs=1), [Factor(HALF, 2)], F(1), 1),
    "two points at one distance": (
        Factor(-HALF),
        [Factor(-HALF, 2), Factor(-HALF, -2), Factor(1, F(-5, 2))],
        F(1),
        1,
    ),
    "finite part with a log": (Factor(-1, logs=1), [Factor(-HALF, -3)], F(1), -1),
    "three roots near twice the head": (
        Factor(-HALF),
        [Factor(-HALF, 2), Factor(-HALF, F(-11, 5)), Factor(-HALF, F(21, 10))],
        F(1),
        1,
    ),
    "two powers with logs": (Factor(0, logs=1), [Factor(-HALF, 3, logs=1), Factor(F(-3, 2), F(-5, 2))], F(1), -1),
    "a root next to a steeper pole": (Factor(HALF), [Factor(HALF, F(9, 4)), Factor(F(-5, 2), F(-5, 2))], F(1), 1),
    "own logs over a unit": (
        Factor(F(-1, 3), logs=2, unit=THIRD),
        [Factor(F(-3, 10), -4, logs=2), Factor(F(2, 3), 3, odd=True)],
        F(3, 2),
        -1,
    ),
    "steep pole ahead": (Factor(0), [Factor(F(-7, 2), F(5, 2))], F(1), 1),
    "polynomials only": (Factor(HALF), [Factor(2, 3), Factor(1, -2, odd=True)], F(1), 1),
    "large denominators": (Factor(-HALF), [Factor(-HALF, A), Factor(-HALF, -3 * A), Factor(1, -2 * A)], A / 2, 1),
}


def taylor_head(own, rest, end, sgn, prec=None):
    mine = None if own.trivial else (own.alpha, own.logs, own.unit)
    parts = [(f.at, f.alpha, f.logs, f.unit, f.lift, f.odd) for f in rest]
    found = moments.head_series(mine, parts, end, sgn, prec or CTX.prec)
    return None if found is None else [CTX.mpf(x) for x in found]


@pytest.mark.parametrize("name", TAYLOR)
def test_the_series_head_is_exact_to_its_precision(name):
    got = taylor_head(*TAYLOR[name])
    with routes.reference(), CTX.workprec(CTX.prec + 64):
        exact = head(*TAYLOR[name])
    assert got is not None
    assert worst(got, exact) <= 2.0 ** (2 - CTX.prec)


def test_the_series_head_is_as_accurate_as_mpmath_where_moments_cancel():
    case = (Factor(0, logs=1, unit=HALF), [Factor(-HALF, 3)], F(1), 1)  # the own log changes sign at 1/2
    got = taylor_head(*case)
    with routes.reference():
        want = head(*case)
        with CTX.workprec(CTX.prec + 64):
            exact = head(*case)
    assert got is not None
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - CTX.prec))


TAYLOR_DECLINED = {  # (own, rest, end, sgn, prec)
    "lifted factor": (Factor(0), [Factor(-2, F(5, 2), lift=F(3, 10))], F(1), 1, None),
    "point within the head": (Factor(0), [Factor(-HALF, HALF)], F(1), 1, None),
    "point at the head's length": (Factor(0), [Factor(-HALF, 1)], F(1), 1, None),
    "polynomial within the head": (Factor(0), [Factor(1, HALF), Factor(-HALF, 3)], F(1), 1, None),
    "growth past the terms": (Factor(-1), [Factor(-100, -3)], F(2), 1, None),
    "precision past the terms": (Factor(HALF), [Factor(0, 2, logs=1)], F(1), 1, 2000),
    "terms that alternate past the guard": (Factor(0), [Factor(-80, -3)], F(1), 1, None),
    "two alternating powers": (Factor(0), [Factor(F(-79, 2), -3), Factor(F(-81, 2), F(-31, 10))], F(1), 1, None),
    "log powers past the products": (
        Factor(0, logs=3),
        [Factor(-HALF, F(7, 5), logs=3), Factor(-HALF, F(-7, 5), logs=3)],
        F(1),
        1,
        None,
    ),
}


@pytest.mark.parametrize("name", TAYLOR_DECLINED)
def test_the_series_head_declines_where_its_series_does_not_reach(name):
    assert taylor_head(*TAYLOR_DECLINED[name]) is None


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"prec": 1}, "precision"),
        ({"sgn": 0}, "sgn"),
        ({"own": (-2, 0, 1)}, "alpha >= -1"),
        ({"end": 0}, "rise from 0"),
    ],
)
def test_the_series_head_checks_its_inputs(change, match):
    args = {"own": None, "rest": [(F(2), HALF, 0, F(1), F(0), False)], "end": F(1), "sgn": 1, "prec": 136}
    with pytest.raises(ValueError, match=match):
        moments.head_series(**(args | change))


NODES = {
    "powers": ([Factor(-HALF), Factor(HALF, 7)], HALF, 1, 7),
    "logs with units": ([Factor(-HALF, logs=1, unit=THIRD), Factor(F(-3, 10), 9, logs=2)], F(1, 4), 1, 9),
    "odd": ([Factor(-THIRD), Factor(-HALF, 5, odd=True)], F(1, 5), -3, 5),
    "lifted with logs": ([Factor(-2, F(1, 4), logs=1, lift=F(3, 10)), Factor(HALF, -1)], THIRD, 0, 12),
    "positive exponent hit": ([Factor(HALF, 2), Factor(-HALF, -1)], F(0), 0, 6),
    "point between nodes": ([Factor(-HALF, F(5, 7)), Factor(1, F(-3, 2))], THIRD, -4, 8),
    "far nodes": ([Factor(-HALF, F(1, 2)), Factor(-HALF, 10**6 + F(2, 5))], THIRD, 10**6 - 50, 10**6),
    "no node": ([Factor(-HALF, F(1, 2))], THIRD, 3, 3),
    "roots over 3": ([Factor(-THIRD, 7), Factor(F(-2, 3), F(-1, 2))], F(1, 4), 1, 6),
    "lifted root": ([Factor(F(-3, 2), F(1, 4), lift=F(3, 10)), Factor(HALF, -1)], THIRD, 0, 8),
    "powers past 64": ([Factor(F(-65, 2), -3), Factor(HALF, -1)], THIRD, 1, 9),
}


@pytest.mark.parametrize("name", NODES)
def test_the_compiled_node_sums_are_as_accurate_as_mpmath(name):
    got = routes.node_sums(*NODES[name])
    with routes.reference():
        want = routes.node_sums(*NODES[name])
        with CTX.workprec(CTX.prec + 64):
            exact = routes.node_sums(*NODES[name])
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - CTX.prec))


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every sum")
def test_node_sums_come_from_c(monkeypatch):
    calls = []

    def spy(*args):
        calls.append(args)
        return compiled(*args)

    compiled = moments.node_sums
    monkeypatch.setattr(moments, "node_sums", spy)
    got = routes.node_sums(*NODES["powers"])
    with routes.reference():
        want = routes.node_sums(*NODES["powers"])
    assert len(calls) == 1
    assert worst(got, want) < 2.0 ** (10 - CTX.prec)


@pytest.mark.parametrize("on", [True, False])
def test_node_sums_refuse_a_node_on_a_singular_point(on, monkeypatch):
    monkeypatch.setattr(routes, "COMPILED", on)
    with pytest.raises(ValueError, match="where the weight is infinite"):
        routes.node_sums([Factor(-HALF, F(2, 3))], F(2, 3), -2, 3)


@pytest.mark.parametrize(("limit", "value"), [("MAX_NODES", 4), ("MAX_PARTS", 1), ("MAX_PREC", 100)])
def test_node_sums_take_mpmath_past_the_limits(limit, value, monkeypatch):
    monkeypatch.setattr(moments, limit, value, raising=False)
    monkeypatch.setattr(moments, "node_sums", fail, raising=False)
    got = routes.node_sums(*NODES["powers"])
    with routes.reference():
        assert got == routes.node_sums(*NODES["powers"])


def compiled_nodes(prec=136, **change):
    args: dict[str, Any] = {
        "rest": [(F(-4), F(-3, 10), 2, F(1), F(0), False), (F(0), -HALF, 0, F(1), HALF, False)],
        "theta": THIRD,
        "j0": -3,
        "j1": 9,
        "prec": prec,
    }
    return moments.node_sums(**(args | change))


def test_the_compiled_node_sums_give_the_same_bits_from_threads():
    precs = [136, 170, 203, 236] * 2
    alone = {p: compiled_nodes(p) for p in precs}
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(compiled_nodes, precs))
    assert found == [alone[p] for p in precs]


@pytest.mark.parametrize(
    "change",
    [
        {"rest": [(F(-4), HALF, 1, F(0), F(0), False)]},
        {"rest": [(F(-4), HALF, 0, F(1), F(-1), False)]},
        {"rest": [(F(-4), HALF, 0, F(1), F(1), True)]},
        {"rest": [(F(-4), HALF, moments.MAX_LOGS + 1, F(1), F(0), False)]},
        {"rest": [(F(-4), HALF, 0, F(1), F(0), False)] * (moments.MAX_PARTS + 1)},
        {"j1": -4},
        {"j1": -3 + moments.MAX_NODES + 1},
        {"prec": 1},
        {"prec": moments.MAX_PREC + 1},
    ],
    ids=lambda c: next(iter(c)) + " " + str(c[next(iter(c))])[:30],
)
def test_the_compiled_node_sums_reject_inputs_outside_their_rule(change):
    with pytest.raises(ValueError):
        compiled_nodes(**change)


SPAN = ([Factor(-HALF, logs=1), Factor(F(-3, 10), 300, logs=2), Factor(HALF, -2)], THIRD, 1, 200)


def spent(pure):
    start = time.perf_counter()
    with routes.reference() if pure else contextlib.nullcontext():
        routes.node_sums(*SPAN)
    return time.perf_counter() - start


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every sum")
def test_the_compiled_node_sums_are_faster_than_the_loop():
    assert min(spent(pure=False) for _ in range(3)) < min(spent(pure=True) for _ in range(3)) / 4


def rooted(alpha):
    rest = [(F(-40 - 7 * i), alpha, 0, F(1), F(0), False) for i in range(8)]
    start = time.perf_counter()
    moments.node_sums(rest, THIRD, 1, 201, 136)
    return time.perf_counter() - start


def test_exponents_over_small_denominators_take_roots():
    logs = -HALF + F(1, 10**9)
    assert min(rooted(-HALF) for _ in range(5)) < min(rooted(logs) for _ in range(5)) / 1.5


HURWITZ = {
    "riesz own": (F(0), F(1), 0),
    "data power at a half": (F(1), HALF, 0),
    "float exponent": (F(-0.3), F(3, 4), 0),
    "own log": (F(0), F(3, 4), 1),
    "alpha -1 with a log": (F(-1), F(1), 1),
    "two logs, small a": (THIRD, F(1, 10), 2),
}


def zeta_size(s):
    return 2 * CTX.gamma(s) / (2 * CTX.pi) ** s if s > 1 else CTX.one


@pytest.mark.parametrize("prec", [136, 299])
@pytest.mark.parametrize("name", HURWITZ)
def test_the_compiled_hurwitz_values_hold_their_bits(name, prec):
    alpha, a, logs = HURWITZ[name]
    got = moments.hurwitz(alpha, a, logs, prec)
    with CTX.workprec(prec + 64):
        for m in range(0, moments.ZETAS, 9):
            want = hurwitz(-num(alpha) - m, num(a), logs)
            bound = 2.0 ** (10 - prec) * max(abs(want), zeta_size(1 + num(alpha) + m))
            assert abs(CTX.mpf(got[m]) - want) <= bound, m


@pytest.mark.parametrize(
    "change",
    [
        {"alpha": F(-3, 2)},
        {"a": F(0)},
        {"a": F(3, 2)},
        {"logs": -1},
        {"logs": moments.MAX_LOGS + 1},
        {"prec": 1},
        {"prec": moments.MAX_PREC + 1},
    ],
    ids=lambda c: next(iter(c)) + " " + str(c[next(iter(c))]),
)
def test_the_compiled_hurwitz_values_reject_inputs_outside_their_rule(change):
    with pytest.raises(ValueError):
        moments.hurwitz(**({"alpha": F(0), "a": F(1), "logs": 0, "prec": 136} | change))


SERIES = {
    "one far power": (Factor(0), [(F(61, 2), Factor(HALF))], HALF, 1),
    "own power at a half": (Factor(1), [(F(63, 2), Factor(HALF))], HALF, 1),
    "far log at its unit": (Factor(HALF), [(F(31), Factor(0, logs=1, unit=31))], F(3, 4), 1),
    "alpha -1 with a log": (Factor(-1, logs=1), [(F(35), Factor(F(-3, 10)))], F(1), -1),
    "two far factors with logs": (Factor(-HALF), [(F(40), Factor(-HALF, logs=2)), (F(61), Factor(1))], F(3, 10), 1),
    "own logs, small a": (Factor(THIRD, logs=2), [(F(45), Factor(-2))], F(1, 10), -1),
    "far point off the axis behind": (Factor(-HALF), [(F(5), Factor(-1, lift=30))], F(1), 1),
    "far point off the axis ahead": (Factor(0), [(F(-20), Factor(-HALF, lift=31))], HALF, -1),
    "lifted log at its unit": (Factor(0), [(F(30), Factor(-HALF, logs=1, unit=50, lift=40))], HALF, 1),
    "lifted and on the axis": (  # with an own log, which other cases take, mpmath's references took 20 s
        Factor(HALF),
        [(F(1, 3), Factor(-2, lift=31)), (F(40), Factor(-HALF))],
        F(3, 4),
        1,
    ),
}


def nones(values):
    return [i for i, x in enumerate(values) if x is None]


def kept(values, rows):
    return [values[i] for i in rows]


@pytest.mark.parametrize(("own", "far", "a", "sgn"), both(*SERIES.values(), default=4), ids=list(SERIES))
def test_the_compiled_series_is_as_accurate_as_mpmath(own, far, a, sgn):
    """Against mpmath at 32 more bits, which loses 10 at most here: its errors agree with those at 64 more bits to 10
    digits, in half the time."""
    got = routes.series(own, far, a, sgn)
    with routes.reference():
        want = routes.series(own, far, a, sgn)
        with CTX.workprec(CTX.prec + 32):
            exact = routes.series(own, far, a, sgn)
    assert nones(got) == nones(want)
    rows = [i for i in range(COUNT) if None not in {got[i], want[i], exact[i]}]
    bound = max(4 * worst(kept(want, rows), kept(exact, rows)), 2.0 ** (10 - CTX.prec))
    assert worst(kept(got, rows), kept(exact, rows)) <= bound


@pytest.mark.parametrize(
    ("own", "far", "a", "sgn", "bits"),
    [
        (Factor(1), [(F(61, 2), Factor(HALF))], HALF, 1, 299),
        (Factor(0), [(F(93, 2), Factor(-HALF))], F(1), 1, 312),
    ],
)
def test_the_compiled_series_finds_no_sum_where_mpmath_finds_none(own, far, a, sgn, bits):
    with CTX.workprec(bits):
        got = nones(routes.series(own, far, a, sgn))
        with routes.reference():
            want = nones(routes.series(own, far, a, sgn))
    assert got == want
    assert got


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every moment")
@pytest.mark.parametrize("name", ["one far power", "far point off the axis behind"])
def test_series_comes_from_c(name, monkeypatch):
    calls = []

    def spy(*args):
        calls.append(args)
        return compiled(*args)

    compiled = moments.series
    monkeypatch.setattr(moments, "series", spy)
    got = routes.series(*SERIES[name])
    with routes.reference():
        want = routes.series(*SERIES[name])
    assert len(calls) == 1
    assert got != want
    assert worst(got, want) < 2.0 ** (10 - CTX.prec)


def compiled_series(prec):
    own, far, a, sgn = SERIES["two far factors with logs"]
    parts = [(d, f.alpha, f.logs, f.unit, f.lift) for d, f in far]
    return moments.series(parts, a, own.alpha, own.logs, sgn, prec)


def test_the_compiled_series_gives_the_same_bits_from_threads():
    precs = [136, 170, 203, 236] * 2
    alone = {p: compiled_series(p) for p in precs}
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(compiled_series, precs))
    assert found == [alone[p] for p in precs]


def fail(*_):
    raise ArithmeticError("no digits")


@pytest.mark.parametrize("change", ["parts", "a", "error"])
def test_series_takes_mpmath_past_the_limits(change, monkeypatch):
    own, far, a, sgn = SERIES["one far power"]
    if change == "parts":
        monkeypatch.setattr(moments, "MAX_PARTS", 0)
    if change == "a":
        a = F(3, 2)
    if change == "error":
        monkeypatch.setattr(moments, "series", fail, raising=False)
    got = routes.series(own, far, a, sgn)
    with routes.reference():
        assert got == routes.series(own, far, a, sgn)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"alpha": F(-3, 2)}, id="alpha"),
        pytest.param({"a": F(0)}, id="a 0"),
        pytest.param({"a": F(3, 2)}, id="a 3/2"),
        pytest.param({"logs": moments.MAX_LOGS + 1}, id="logs"),
        pytest.param({"parts": [(F(40), -HALF, moments.MAX_LOGS + 1, F(1), F(0))]}, id="far logs"),
        pytest.param({"parts": [(F(0), -HALF, 0, F(1), F(0))]}, id="d"),
        pytest.param({"parts": [(F(-1), -HALF, 0, F(1), F(0))]}, id="d on the axis"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(1), F(-1))]}, id="lift"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(0), F(0))]}, id="unit"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(1), F(0))] * (moments.MAX_PARTS + 1)}, id="parts"),
        pytest.param({"sgn": 2}, id="sgn"),
        pytest.param({"prec": moments.MAX_PREC + 1}, id="prec"),
    ],
)
def test_the_compiled_series_rejects_inputs_outside_its_rule(change):
    args = {"parts": [(F(40), -HALF, 0, F(1), F(0))], "a": HALF, "alpha": F(0), "logs": 0, "sgn": 1, "prec": 136}
    with pytest.raises(ValueError):
        moments.series(**(args | change))


FAR_TAYLOR = {
    "pair at the fold gap": [(F(12), Factor(-2, lift=F(1, 10**4)))],
    "straight above the end": [(F(0), Factor(-2, lift=12))],
    "logs": [(F(13), Factor(-1, logs=2, lift=HALF))],
    "pair and a real point": [(F(20), Factor(-2, lift=2)), (F(14), Factor(-HALF))],
    "sent log at its unit": [(F(30), Factor(-1, logs=1, unit=50, lift=40))],
}


def flat(found):
    terms, scale = found
    return [*terms, scale]


@pytest.mark.parametrize("far", FAR_TAYLOR.values(), ids=FAR_TAYLOR.keys())
def test_the_compiled_taylor_series_is_as_accurate_as_mpmath(far):
    got = flat(routes.taylor(far, tables.FOLD_TERMS))
    with routes.reference():
        want = flat(routes.taylor(far, tables.FOLD_TERMS))
        with CTX.workprec(CTX.prec + 64):
            exact = flat(routes.taylor(far, tables.FOLD_TERMS))
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - CTX.prec))


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every moment")
def test_taylor_comes_from_c(monkeypatch):
    calls = []

    def spy(*args):
        calls.append(args)
        return compiled(*args)

    compiled = moments.taylor
    monkeypatch.setattr(moments, "taylor", spy)
    routes.taylor(FAR_TAYLOR["logs"], tables.FOLD_TERMS)
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["parts", "count", "error"])
def test_taylor_takes_mpmath_past_the_limits(change, monkeypatch):
    far = FAR_TAYLOR["pair and a real point"]
    if change == "parts":
        monkeypatch.setattr(moments, "MAX_PARTS", 0)
    if change == "count":
        monkeypatch.setattr(moments, "MAX_TAYLOR_TERMS", 10)
    if change == "error":
        monkeypatch.setattr(moments, "taylor", fail, raising=False)
    got = routes.taylor(far, tables.FOLD_TERMS)
    with routes.reference():
        assert got == routes.taylor(far, tables.FOLD_TERMS)


def compiled_taylor(prec):
    return moments.taylor([(F(20), F(-2), 0, F(1), F(2)), (F(14), -HALF, 1, F(1), F(0))], 40, prec)


def test_the_compiled_taylor_gives_the_same_bits_from_threads():
    precs = [136, 170, 203, 236] * 2
    alone = {p: compiled_taylor(p) for p in precs}
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(compiled_taylor, precs))
    assert found == [alone[p] for p in precs]


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"count": 0}, id="count 0"),
        pytest.param({"count": moments.MAX_TAYLOR_TERMS + 1}, id="count"),
        pytest.param({"prec": moments.MAX_PREC + 1}, id="prec"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(1), F(0))] * (moments.MAX_PARTS + 1)}, id="parts"),
        pytest.param({"parts": [(F(40), -HALF, moments.MAX_LOGS + 1, F(1), F(0))]}, id="logs"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(0), F(0))]}, id="unit"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(1), F(-1))]}, id="lift"),
        pytest.param({"parts": [(F(0), -HALF, 0, F(1), F(0))]}, id="d 0"),
        pytest.param({"parts": [(F(-1), -HALF, 0, F(1), F(0))]}, id="d on the axis"),
    ],
)
def test_the_compiled_taylor_rejects_inputs_outside_its_rule(change):
    args = {"parts": [(F(40), -HALF, 0, F(1), F(0))], "count": 40, "prec": 136}
    with pytest.raises(ValueError):
        moments.taylor(**(args | change))


OFF_AXIS = [(F(30), F(1, 2)), (F(5), F(30)), (F(1, 3), F(31)), (F(-1, 2), F(31)), (F(-20), F(30))]


@pytest.mark.parametrize(("d", "lam"), both(*OFF_AXIS, default=3))
def test_series_matches_euler_maclaurin_off_the_axis(d, lam):
    own, far = Factor(-HALF), [(d, Factor(-1, lift=lam))]
    got = routes.series(own, far, F(1), 1)
    want = routes.lifted_sums(own, far, F(1), 1)
    assert None not in got
    assert worst(got, want) < 1e-38


@pytest.mark.parametrize(
    ("d", "lam", "takes"),
    [
        (F(31), F(1, 2), True),
        (F(5), F(30), True),
        (F(-1, 2), F(30), False),
        (F(0), F(64), False),
        (F(-40), F(5), False),
        (F(3), F(12), False),
    ],
)
def test_side_takes_the_series_where_far_points_off_the_axis_serve(d, lam, takes, monkeypatch):
    calls = []
    monkeypatch.setattr(routes, "euler_maclaurin", lambda *args: calls.append(args) or [CTX.zero] * COUNT)
    routes.side(F(0), 1, F(1), Factor(-HALF), (Factor(-1, -d, lift=lam),))
    assert bool(calls) is not takes


def test_side_fills_a_series_of_lifted_factors_from_euler_maclaurin(monkeypatch):
    own, far = Factor(-HALF), (Factor(-1, -5, lift=30),)
    monkeypatch.setattr(routes, "series", lambda *_: [None] * COUNT)
    got = routes.side(F(0), 1, F(1), own, far)
    want = routes.lifted_sums(own, [(F(5), far[0])], F(1), 1)
    assert worst(got, want) < 1e-38


EM = {
    "lifted behind": (Factor(-HALF), [(F(3), Factor(-1, lift=F(5, 2)))], F(1), 1),
    "lifted ahead, sums past it": (Factor(0), [(F(-23, 10), Factor(-2, lift=1))], HALF, 1),
    "own logs, two lifted": (
        Factor(-HALF, logs=1),
        [(F(2), Factor(-HALF, lift=3)), (F(7), Factor(-1, lift=F(1, 10)))],
        F(1),
        -1,
    ),
    "lifted logs and on the axis": (
        Factor(HALF),
        [(F(4), Factor(-HALF, logs=1, lift=2)), (F(6), Factor(-HALF))],
        F(3, 4),
        1,
    ),
}


def em(own, far, a, sgn):
    with CTX.extradps(routes.extra_digits(routes.EM_GAP + 3)):
        return [+x for x in routes.euler_maclaurin(own, far, a, sgn)]


def em_bits():
    with CTX.extradps(routes.extra_digits(routes.EM_GAP + 3)):
        return CTX.prec


@pytest.mark.parametrize(("own", "far", "a", "sgn"), both(*EM.values(), default=2), ids=list(EM))
def test_the_compiled_euler_maclaurin_is_as_accurate_as_mpmath(own, far, a, sgn):
    got = em(own, far, a, sgn)
    with routes.reference():
        want = em(own, far, a, sgn)
        with CTX.workprec(CTX.prec + 64):
            exact = em(own, far, a, sgn)
    bound = max(4 * worst(want, exact), 2.0 ** (10 - em_bits()))
    assert worst(got, exact) <= bound


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every moment")
@pytest.mark.parametrize("change", ["none", "parts", "terms", "error"])
def test_euler_maclaurin_takes_its_tail_from_c_within_the_limits(change, monkeypatch):
    calls = []
    compiled = moments.em_tail

    def spy(*args):
        calls.append(args)
        if change == "error":
            raise ArithmeticError("no digits")
        return compiled(*args)

    monkeypatch.setattr(moments, "em_tail", spy)
    if change == "parts":
        monkeypatch.setattr(moments, "MAX_PARTS", 0)
    if change == "terms":
        monkeypatch.setattr(moments, "MAX_EM_TERMS", 1)
    got = em(*EM["lifted behind"])
    with routes.reference():
        want = em(*EM["lifted behind"])
    assert len(calls) == (change in {"none", "error"})
    assert worst(got, want) < 2.0 ** (10 - CTX.prec)


def compiled_tail(prec):
    return moments.em_tail([(F(41), -HALF, 1, F(1), F(3)), (F(38), -HALF, 0, F(1), F(0))], 120, 1, prec)


def test_the_compiled_tail_gives_the_same_bits_from_threads():
    precs = [236, 270, 303, 336] * 2
    alone = {p: compiled_tail(p) for p in precs}
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(compiled_tail, precs))
    assert found == [alone[p] for p in precs]


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"prec": moments.MAX_PREC + 1}, id="prec"),
        pytest.param({"terms": 0}, id="terms 0"),
        pytest.param({"terms": moments.MAX_EM_TERMS + 1}, id="terms"),
        pytest.param({"sgn": 2}, id="sgn"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(1), F(0))] * (moments.MAX_PARTS + 1)}, id="parts"),
        pytest.param({"parts": [(F(40), -HALF, moments.MAX_LOGS + 1, F(1), F(0))]}, id="logs"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(0), F(0))]}, id="unit"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(1), F(-1))]}, id="lift"),
        pytest.param({"parts": [(F(0), -HALF, 0, F(1), F(0))]}, id="dist"),
    ],
)
def test_the_compiled_tail_rejects_inputs_outside_its_rule(change):
    args = {"parts": [(F(40), -HALF, 0, F(1), F(0))], "terms": 120, "sgn": 1, "prec": 236}
    with pytest.raises(ValueError):
        moments.em_tail(**(args | change))


def test_fraction_keeps_the_sign():
    assert routes.fraction(CTX.mpf(-0.75)) == F(-3, 4)


SIDES = {
    "plain power": (Factor(-HALF), HALF, 1, F(0)),
    "log at a quarter": (Factor(0, logs=1), F(1, 4), -1, F(0)),
    "Stieltjes": (Factor(-1, logs=1), F(1), 1, F(0)),
    "integer power at a half": (Factor(2), HALF, 1, F(0)),
    "odd with an origin": (Factor(F(-3, 10), odd=True), F(3, 4), -1, F(2)),
    "two logs, small a": (Factor(THIRD, logs=2), F(1, 10), 1, F(0)),
}


def alone(own, a, s, origin):
    return routes.side(origin, s, a, own, [])


@pytest.mark.parametrize(
    ("own", "a", "s", "origin", "bits"),
    both(*((*row, bits) for bits in (136, 299) for row in SIDES.values()), default=4),
    ids=[f"{name}-{bits}" for bits in (136, 299) for name in SIDES],
)
def test_side_without_far_factors_is_as_accurate_as_mpmath(own, a, s, origin, bits):
    with CTX.workprec(bits):
        got = alone(own, a, s, origin)
        with routes.reference():
            want = alone(own, a, s, origin)
            with CTX.workprec(bits + 64):
                exact = alone(own, a, s, origin)
        assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - bits))


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every moment")
def test_side_without_far_factors_comes_from_c(monkeypatch):
    calls = []

    def spy(*args):
        calls.append(args)
        return compiled(*args)

    compiled = moments.hurwitz
    monkeypatch.setattr(moments, "hurwitz", spy)
    got = alone(*SIDES["log at a quarter"])
    with routes.reference():
        want = alone(*SIDES["log at a quarter"])
    assert len(calls) == 1
    assert got != want
    assert worst(got, want) < 2.0 ** (10 - CTX.prec)


@pytest.mark.parametrize("change", ["alpha", "a", "prec", "error"])
def test_side_without_far_factors_takes_mpmath_past_the_limits(change, monkeypatch):
    own, a, s, origin = SIDES["plain power"]
    if change == "alpha":
        own = Factor(F(-3, 2))
    if change == "a":
        a = F(3, 2)
    if change == "prec":
        monkeypatch.setattr(moments, "MAX_PREC", 100)
    if change == "error":
        monkeypatch.setattr(moments, "hurwitz", fail)
    got = alone(own, a, s, origin)
    with routes.reference():
        assert got == alone(own, a, s, origin)


def compiled_zetas(prec):
    return moments.hurwitz(F(-3, 10), F(1, 4), 1, prec)


def test_the_zeta_sets_give_the_same_bits_from_threads(monkeypatch):
    precs = [170, 136, 236, 203] * 2
    monkeypatch.setattr(moments, "_ZETAS", {})
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(compiled_zetas, precs))
    monkeypatch.setattr(moments, "_ZETAS", {})
    built = {p: compiled_zetas(p) for p in reversed(precs)}
    assert found == [built[p] for p in precs]


def refuse(*_):
    raise AssertionError("C was called past its limits")


SHIFTS = {
    "positive": (lambda: [num(F(1, i + 1)) for i in range(COUNT)], F(7, 3)),
    "cancelling": (lambda: [(-1) ** i / CTX.factorial(i) for i in range(COUNT)], F(-250)),
    "large denominator": (lambda: [CTX.sqrt(i + 2) for i in range(COUNT)], F(123456789, 2**20)),
    "zeros": (lambda: [CTX.zero if i % 3 else num(i + 1) for i in range(COUNT)], F(-5, 7)),
    "short": (lambda: [num(3), num(-2)], F(9, 4)),
}


@pytest.mark.parametrize("name", SHIFTS)
@pytest.mark.parametrize("prec", [136, 359])
def test_the_compiled_shifts_are_as_accurate_as_mpmath(name, prec):
    values, origin = SHIFTS[name]
    with CTX.workprec(prec + 64):
        t = values()
    with CTX.workprec(prec):
        got = routes.shifted(t, origin)
        with routes.reference():
            want = routes.shifted(t, origin)
    with CTX.workprec(prec + 64):
        exact = routes.shifted(t, origin)
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - prec))


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every sum")
def test_shifts_come_from_c(monkeypatch):
    calls = []

    def spy(*args):
        calls.append(args)
        return compiled(*args)

    compiled = moments.shifted
    monkeypatch.setattr(moments, "shifted", spy)
    values, origin = SHIFTS["positive"]
    routes.shifted(values(), origin)
    assert len(calls) == 1


def test_shifts_take_mpmath_past_the_limits(monkeypatch):
    values, origin = SHIFTS["positive"]
    monkeypatch.setattr(moments, "MAX_PREC", 100)
    monkeypatch.setattr(moments, "shifted", refuse, raising=False)
    got = routes.shifted(values(), origin)
    with routes.reference():
        assert got == routes.shifted(values(), origin)


def test_shifts_of_values_that_are_not_finite_take_mpmath():
    t = [CTX.inf, *[num(1)] * (COUNT - 1)]
    got = routes.shifted(t, F(-1, 3))
    with routes.reference():
        assert got == routes.shifted(t, F(-1, 3))
    assert all(CTX.isinf(x) for x in got)


@pytest.mark.parametrize(
    "change",
    [{"prec": 1}, {"prec": moments.MAX_PREC + 1}, {"values": [(1, 0)] * (COUNT + 1)}],
    ids=["prec 1", "prec past MAX_PREC", "21 values"],
)
def test_the_compiled_shifts_reject_inputs_outside_their_rule(change):
    args = {"values": [(1, 0)] * COUNT, "origin": THIRD, "prec": 136} | change
    with pytest.raises(ValueError):
        moments.shifted(**args)


def shift_time(pure):
    values, origin = SHIFTS["cancelling"]
    with CTX.workprec(359), routes.reference() if pure else contextlib.nullcontext():
        t = values()
        start = time.perf_counter()
        routes.shifted(t, origin)
    return time.perf_counter() - start


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every sum")
def test_the_compiled_shifts_are_faster_than_mpmath():
    assert min(shift_time(pure=False) for _ in range(3)) < min(shift_time(pure=True) for _ in range(3)) / 4


INTEGRALS = {
    "constant": ([], F(-3), F(5, 2)),
    "abel ends": ([Factor(-HALF, F(0)), Factor(-HALF, F(7))], F(0), F(7)),
    "odd end": ([Factor(-THIRD, F(-2)), Factor(-HALF, F(3), odd=True)], F(-2), F(3)),
    "far": ([Factor(F(3, 2), F(1, 4)), Factor(F(-2, 3), F(250))], F(1, 4), F(250)),
}


@pytest.mark.parametrize("name", INTEGRALS)
def test_the_compiled_beta_integrals_are_as_accurate_as_mpmath(name):
    with CTX.workprec(359):
        got = kinds.integral(*INTEGRALS[name])
        with routes.reference():
            want = kinds.integral(*INTEGRALS[name])
            with CTX.workprec(359 + 64):
                exact = kinds.integral(*INTEGRALS[name])
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - 359))


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every sum")
def test_beta_moments_come_from_c(monkeypatch):
    calls = []

    def spy(*args):
        calls.append(args)
        return compiled(*args)

    compiled = moments.beta
    monkeypatch.setattr(moments, "beta", spy)
    kinds.integral(*INTEGRALS["abel ends"])
    assert len(calls) == 1


def test_beta_moments_at_a_pole_take_mpmath():
    """a0 + a1 + 2 = 0: B(1/2, -1/2) is 0 and the next value divides by 0."""
    case = ([Factor(-HALF, F(0)), Factor(F(-3, 2), F(1))], F(0), F(1))
    got = kinds.integral(*case)
    with routes.reference():
        assert got == kinds.integral(*case)


@pytest.mark.parametrize(
    "change",
    [{"length": F(0)}, {"length": F(-1)}, {"prec": 1}, {"prec": moments.MAX_PREC + 1}],
    ids=["length 0", "length -1", "prec 1", "prec past MAX_PREC"],
)
def test_the_compiled_beta_rejects_inputs_outside_its_rule(change):
    args = {"a0": -HALF, "a1": THIRD, "length": F(7), "prec": 136} | change
    with pytest.raises(ValueError):
        moments.beta(**args)


WEIGHTED = {
    "powers": ([Factor(-HALF), Factor(HALF, 7)], [F(1, 3) + j for j in range(-2, 4)]),
    "logs and odd": (
        [Factor(-HALF, logs=1, unit=THIRD), Factor(F(-3, 10), 9, odd=True)],
        [F(2, 5) + j for j in range(1, 7)],
    ),
    "lifted": ([Factor(-2, F(1, 4), logs=1, lift=F(3, 10))], [THIRD + j for j in range(6)]),
    "positive exponent hit": ([Factor(HALF, 2), Factor(-HALF, -1)], [F(j) for j in range(6)]),
    "far nodes": ([Factor(-HALF, F(1, 2)), Factor(-HALF, 10**6 + F(2, 5))], [10**6 + THIRD - j for j in range(6)]),
}


def weights_of(xs):
    return [(-1) ** k * CTX.sqrt(k + 2) for k in range(len(xs))]


@pytest.mark.parametrize("name", WEIGHTED)
def test_the_compiled_weighted_sums_are_as_accurate_as_mpmath(name):
    factors, xs = WEIGHTED[name]
    with CTX.workprec(359):
        w = weights_of(xs)
        got = routes.weighted_sums(factors, xs, w)
        with routes.reference():
            want = routes.weighted_sums(factors, xs, w)
            with CTX.workprec(359 + 64):
                exact = routes.weighted_sums(factors, xs, w)
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - 359))


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every sum")
def test_weighted_sums_come_from_c(monkeypatch):
    calls = []

    def spy(*args):
        calls.append(args)
        return compiled(*args)

    compiled = moments.weighted_sums
    monkeypatch.setattr(moments, "weighted_sums", spy)
    factors, xs = WEIGHTED["powers"]
    routes.weighted_sums(factors, xs, weights_of(xs))
    assert len(calls) == 1


@pytest.mark.parametrize("on", [True, False])
def test_weighted_sums_refuse_a_node_on_a_singular_point(on, monkeypatch):
    monkeypatch.setattr(routes, "COMPILED", on)
    with pytest.raises(ValueError, match="where the weight is infinite"):
        routes.weighted_sums([Factor(-HALF, F(2, 3))], [F(-1, 3), F(2, 3)], [CTX.one] * 2)


@pytest.mark.parametrize(("limit", "value"), [("MAX_NODES", 4), ("MAX_PARTS", 1), ("MAX_PREC", 100)])
def test_weighted_sums_take_mpmath_past_the_limits(limit, value, monkeypatch):
    factors, xs = WEIGHTED["powers"]
    monkeypatch.setattr(moments, limit, value)
    monkeypatch.setattr(moments, "weighted_sums", refuse, raising=False)
    got = routes.weighted_sums(factors, xs, weights_of(xs))
    with routes.reference():
        assert got == routes.weighted_sums(factors, xs, weights_of(xs))


def compiled_weighted(prec=136, **change):
    args: dict[str, Any] = {
        "rest": [(F(-4), F(-3, 10), 2, F(1), F(0), False), (F(0), -HALF, 0, F(1), HALF, False)],
        "xs": [THIRD + j for j in range(-3, 3)],
        "weights": [(3 * k + 1, -k) for k in range(6)],
        "prec": prec,
    }
    return moments.weighted_sums(**(args | change))


def test_the_compiled_weighted_sums_give_the_same_bits_from_threads():
    precs = [136, 170, 203, 236] * 2
    alone = {p: compiled_weighted(p) for p in precs}
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(compiled_weighted, precs))
    assert found == [alone[p] for p in precs]


@pytest.mark.parametrize(
    "change",
    [
        {"rest": [(F(-4), HALF, 1, F(0), F(0), False)]},
        {"rest": [(F(-4), HALF, 0, F(1), F(0), False)] * (moments.MAX_PARTS + 1)},
        {"xs": [THIRD, F(4, 3)], "weights": [(1, 0)]},
        {"prec": 1},
        {"prec": moments.MAX_PREC + 1},
    ],
    ids=["unit 0", "too many factors", "a weight short", "prec 1", "prec past MAX_PREC"],
)
def test_the_compiled_weighted_sums_reject_inputs_outside_their_rule(change):
    with pytest.raises(ValueError):
        compiled_weighted(**change)


def test_expansion_takes_the_binomials_of_an_exponent_once(monkeypatch):
    calls = []
    binomial = CTX.binomial

    def counted(*args):
        calls.append(args)
        return binomial(*args)

    monkeypatch.setattr(CTX, "binomial", counted)
    routes.binomials.cache_clear()
    first = routes.expansion(Factor(F(-2, 7)), num(3), 8)
    routes.expansion(Factor(F(-2, 7), 5), num(5), 8)
    assert len(calls) == 8
    assert first == [binomial(num(F(-2, 7)), r) / 3**r for r in range(8)]


EXP_SHAPE = Factor(-2, Fraction(-7, 3), lift=Fraction(4 * math.pi), shape=("exp", Fraction(1, 4)))
DE_SHAPE = Factor(
    -2,
    Fraction(-25254294731059, 140737488355328),
    lift=Fraction(83081805019989, 17592186044416),
    shape=(
        "de",
        Fraction(1, 8),
        Fraction(-1714104154994995, 1125899906842624),
        Fraction(-6001132885800315, 1125899906842624),
    ),
)
SHAPES = {"exp": EXP_SHAPE, "de": DE_SHAPE}


def exponent(f, xi):
    kind, h, *rest = f.shape
    d = xi - num(f.at)
    if kind == "exp":
        return num(h) * d
    t = num(rest[0]) + num(h) * d
    return t - CTX.exp(-t) - num(rest[1])


def whole(f, xi):
    return (1 + CTX.exp(-exponent(f, xi))) ** (num(f.alpha) / 2)


@pytest.mark.parametrize("kind", SHAPES)
def test_the_value_of_a_shape_is_the_whole_factor(kind, monkeypatch):
    monkeypatch.setattr(routes, "COMPILED", False)
    f = SHAPES[kind]
    with CTX.workdps(40):
        for x in map(CTX.mpf, (-200, -3, 0.5, 7, 400)):
            want = whole(f, x)
            assert abs(routes.value([f], x) / want - 1) < CTX.mpf(10) ** -35


@pytest.mark.parametrize("kind", SHAPES)
@pytest.mark.parametrize("d", [-40, -2.5, 3, 60])
def test_the_expansion_of_a_shape_matches_its_taylor_series(kind, d):
    f = SHAPES[kind]
    with CTX.workdps(80):
        x0 = num(f.at) + CTX.mpf(d)
        ref = CTX.taylor(lambda x: whole(f, x0 + x) / whole(f, x0), 0, 11)
    with CTX.workdps(40):
        got = routes.shape_expansion(f, CTX.mpf(d), 12)
        rate = max(abs(r) ** (CTX.one / k) for k, r in enumerate(ref) if k and r)
        assert all(abs(g - r) <= CTX.mpf(10) ** -30 * rate**k for k, (g, r) in enumerate(zip(got, ref, strict=True)))


def brute_side(f, s, a):
    tends_to_one = s * f.shape[1] > 0

    @functools.cache  # the quadratures of the 8 moments meet the same nodes
    def w(x):
        if tends_to_one:
            return CTX.expm1(num(f.alpha) / 2 * CTX.log1p(CTX.exp(-exponent(f, s * x))))
        return whole(f, s * x)

    n = 0
    while n < 20 + abs(float(f.at)) + float(f.lift) or abs(w(num(a) + n)) * (num(a) + n) ** 7 > CTX.mpf(10) ** -45:
        n += 1
    sums = [CTX.fsum(w(num(a) + j) * (s * (num(a) + j)) ** m for j in range(n)) for m in range(8)]
    cuts = sorted({*CTX.linspace(0, num(a) + n, max(2, n // 4)), *(CTX.mpf(2) ** -k for k in range(1, 40))})
    scale = max(abs(w(x)) for x in cuts)
    out = [
        p - scale * CTX.quad(lambda x, m=m: w(x) / scale * (s * x) ** m, cuts, method="gauss-legendre")
        for m, p in enumerate(sums)
    ]
    if tends_to_one:
        out = [p + q for p, q in zip(out, routes.side(Fraction(0), s, a, Factor(0), []), strict=False)]
    return out


@pytest.mark.parametrize("kind", SHAPES)
@pytest.mark.parametrize("s", [1, -1])
@pytest.mark.parametrize("gap", [0, 40])
def test_a_side_of_a_shape_matches_brute_force_sums(kind, s, gap, monkeypatch):
    monkeypatch.setattr(routes, "COMPILED", False)
    f = SHAPES[kind] if not gap else copy.replace(SHAPES[kind], at=Fraction(-gap * s))
    with CTX.workdps(40):
        got = routes.side(Fraction(0), s, HALF, Factor(0), [f])[:8]
        with CTX.workdps(50):
            want = brute_side(f, s, HALF)
        top = max(abs(x) for x in want)
        assert max(abs(g - w) for g, w in zip(got, want, strict=True)) < CTX.mpf(10) ** -30 * top


def test_a_fast_decaying_side_sums_directly(monkeypatch):
    monkeypatch.setattr(routes, "COMPILED", False)
    f = Factor(-12, Fraction(-7, 3), lift=Fraction(math.pi), shape=("exp", Fraction(1)))
    with CTX.workdps(40):
        got = routes.side(Fraction(0), -1, HALF, Factor(0), [f])[:8]
        with CTX.workdps(50):
            want = brute_side(f, -1, HALF)
        top = max(abs(x) for x in want)
        assert max(abs(g - w) for g, w in zip(got, want, strict=True)) < CTX.mpf(10) ** -30 * top


ROW_T_AT = Fraction(-1714104154994995, 1125899906842624)


def de_row(c):
    return Factor(-2, 13, lift=Fraction(4), shape=("de", Fraction(1, 8), ROW_T_AT, c))


ROW = de_row(Fraction(-6))
ROOT_CASES = [
    (ROW, -13),
    (ROW, 0),
    (ROW, 13),
    (ROW, 40),
    (DE_SHAPE, 0),
    (DE_SHAPE, 60),
    (de_row(Fraction(1)), 13),
]


def site_of(f, d):
    _, h, t_at, _ = f.shape
    return num(t_at) + num(h) * d


@pytest.mark.parametrize(("f", "d"), ROOT_CASES)
def test_shape_roots_are_roots_of_the_weight(f, d):
    h, c = num(f.shape[1]), num(f.shape[3])
    roots = routes.shape_roots(f, Fraction(d), 30)
    assert roots
    with CTX.workdps(30):
        site = site_of(f, d)
        for x in roots:
            t = site + h * CTX.mpc(x)
            found = CTX.findroot(lambda u: 1 + CTX.exp(-(u - CTX.exp(-u) - c)), t)
            assert abs(found - t) / h < 1e-8


def brute_ladders(f, d, reach):
    h, c = num(f.shape[1]), num(f.shape[3])
    with CTX.workdps(30):
        site = site_of(f, d)
        branches = 2 + int(CTX.exp(reach * h - site) / (2 * CTX.pi))
        for k in range(-4 * branches - 10, 4 * branches + 11):
            w = CTX.lambertw(-CTX.exp(-c), k)
            j0 = int(CTX.nint(-w.imag / (2 * CTX.pi)))
            ladder = [(c + w + CTX.j * CTX.pi * (2 * j + 1) - site) / h for j in range(j0 - 3, j0 + 4)]
            if any(abs(x) <= reach or x.real >= 0 for x in ladder):
                x = min(ladder, key=abs)
                yield complex(x.real, abs(x.imag))


@pytest.mark.parametrize("d", [-13, 0, 13])
def test_shape_roots_hold_every_root_within_reach_and_ahead(d):
    roots = routes.shape_roots(ROW, Fraction(d), 30)
    want = list(brute_ladders(ROW, d, 30))
    assert roots is not None
    assert want
    assert all(min(abs(x - r) for r in roots) < 1e-8 for x in want)


@pytest.mark.parametrize(
    ("f", "d"),
    [
        (ROW.reflected(), 0),
        (de_row(Fraction(701)), 0),
        (ROW, -200),
    ],
)
def test_shape_roots_refuse_what_they_cannot_bound(f, d):
    assert routes.shape_roots(f, Fraction(d), 30) is None


@pytest.mark.parametrize(
    ("d", "f", "serves"),
    [
        (40, ROW, True),
        (60, DE_SHAPE, True),
        (13, ROW, False),
        (-13, ROW, False),
        (40, ROW.reflected(), False),
    ],
)
def test_the_large_gap_series_serves_a_de_shape_by_its_roots(d, f, serves):
    assert routes.serves(Fraction(d), f) is serves


@pytest.mark.parametrize("compiled", [True, False])
def test_a_side_by_the_series_of_a_de_shape_matches_euler_maclaurin(compiled, monkeypatch):
    monkeypatch.setattr(routes, "COMPILED", compiled)
    far = copy.replace(DE_SHAPE, at=Fraction(-60))
    calls = []
    real = routes.series
    monkeypatch.setattr(routes, "series", lambda *args: calls.append(args) or real(*args))
    with CTX.workdps(40):
        got = routes.side(Fraction(0), 1, HALF, Factor(0), [far])
        want = routes.lifted_sums(Factor(0), [(Fraction(60), far)], HALF, 1)
        top = max(abs(w) for w in want)
        assert calls
        assert max(abs(g - w) for g, w in zip(got, want, strict=True)) < CTX.mpf(10) ** -30 * top


@pytest.mark.parametrize(("d", "prec"), [(60, 133), (60, 233), (100, 333)])
def test_the_c_series_of_a_de_shape_matches_python(d, prec, monkeypatch):
    far = [(Fraction(d), DE_SHAPE)]
    with CTX.workprec(prec):
        monkeypatch.setattr(routes, "COMPILED", False)
        want = routes.series(Factor(0), far, HALF, 1)
        monkeypatch.setattr(routes, "COMPILED", True)
        got = routes.series(Factor(0), far, HALF, 1)
        assert [x is None for x in got] == [x is None for x in want]
        pairs = [(g, w) for g, w in zip(got, want, strict=True) if w is not None]
        top = max(abs(w) for _, w in pairs)
        assert max(abs(g - w) for g, w in pairs) <= CTX.mpf(2) ** (8 - prec) * top


LIFTED = Factor(-HALF, Fraction(5, 2), lift=Fraction(3))
SHAPE_ROUTES = {
    "node_sums": lambda f: routes.node_sums([f, LIFTED], HALF, 0, 30),
    "weighted_sums": lambda f: routes.weighted_sums(
        [f, LIFTED],
        [Fraction(k, 3) for k in range(1, 12)],
        [CTX.one / k for k in range(1, 12)],
    ),
    "head": lambda f: routes.head(Factor(-HALF), [f, LIFTED], CTX.mpf(6), 1),
    "taylor": lambda f: [*(found := routes.taylor([(Fraction(3), f), (Fraction(2), LIFTED)], 12))[0], found[1]],
    "series": lambda f: routes.series(Factor(-HALF), [(Fraction(60), f), (Fraction(60), LIFTED)], HALF, 1),
    "em_tail": lambda f: em(Factor(-HALF), [(Fraction(-3), f), (Fraction(2), LIFTED)], HALF, 1),
}


@pytest.mark.parametrize(
    ("kind", "route"),
    [(kind, route) for kind in SHAPES for route in SHAPE_ROUTES if (kind, route) != ("de", "series")],
)
def test_the_c_moments_of_a_shape_match_python(kind, route, monkeypatch):
    calls = []
    real = getattr(moments, route)

    def counted(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(moments, route, counted)
    with CTX.workdps(40):
        monkeypatch.setattr(routes, "COMPILED", False)
        want = SHAPE_ROUTES[route](SHAPES[kind])
        monkeypatch.setattr(routes, "COMPILED", True)
        got = SHAPE_ROUTES[route](SHAPES[kind])
    assert calls
    assert [x is None for x in got] == [x is None for x in want]
    pairs = [(g, w) for g, w in zip(got, want, strict=True) if w is not None]
    top = max(abs(w) for _, w in pairs)
    assert max(abs(g - w) for g, w in pairs) <= CTX.mpf(10) ** -35 * top


@pytest.mark.parametrize(
    ("alpha", "logs", "shape"),
    [
        (-2, 0, (3, HALF, 0, 0)),
        (-2, 0, (1, 0, 0, 0)),
        (2, 0, (1, HALF, 0, 0)),
        (-2, 1, (2, HALF, 0, 0)),
    ],
)
def test_the_c_moments_reject_a_shape_outside_the_rule(alpha, logs, shape):
    with pytest.raises(ValueError, match="shape needs"):
        moments.node_sums([(0, alpha, logs, 1, 3, False, shape)], HALF, 0, 4, 128)
    with pytest.raises(ValueError, match="shape needs"):
        moments.taylor([(2, alpha, logs, 1, 3, shape)], 4, 128)


AXIS_KINDS = {"expm1": ("expm1", Fraction(1, 4)), "dem1": ("dem1", Fraction(1, 16), Fraction(-3))}


def axis_factor(kind, alpha, at=Fraction(-7, 3)):
    base = AXIS_KINDS[kind.removeprefix("q")]
    shape = (kind, base[1]) if len(base) == 2 else (kind, base[1], base[2])
    return Factor(alpha, at, odd=alpha == -1 and not kind.startswith("q"), shape=shape)


def axis_parts(shape, d):
    kind, h, *rest = shape
    hh = num(h)
    if kind.endswith("expm1"):
        return hh * d, hh, hh, CTX.one
    e = CTX.exp(-num(rest[0]))
    q = e * CTX.exp(-hh * d)
    return hh * d - e * CTX.expm1(-hh * d), hh * (1 + q), hh * (1 + e), (1 + q) / (1 + e)


def axis_whole(f, xi):
    d = xi - num(f.at)
    if f.shape[0].startswith("q") and d == 0:
        return CTX.one
    g, _, slope, jac = axis_parts(f.shape, d)
    w = CTX.exp(g) * jac * abs(CTX.expm1(g) / slope) ** num(f.alpha)
    if f.shape[0].startswith("q"):
        return w / abs(d) ** num(f.alpha)
    return w * (CTX.sign(d) if f.odd else 1)


@pytest.mark.parametrize("kind", AXIS_KINDS)
@pytest.mark.parametrize("alpha", [-HALF, -1])
def test_the_value_of_an_axis_shape_is_the_whole_factor(kind, alpha, monkeypatch):
    monkeypatch.setattr(routes, "COMPILED", False)
    f = axis_factor(kind, alpha)
    with CTX.workdps(40):
        for x in map(CTX.mpf, (-200, -3, 0.5, 7, 400)):
            got = routes.value([f], x)
            with CTX.workdps(60):
                want, g = axis_whole(f, x), axis_parts(f.shape, x - num(f.at))[0]
            assert abs(got / want - 1) < CTX.mpf(10) ** -35 * (1 + abs(g))
        with pytest.raises(ValueError, match="lies on a point"):
            routes.value([f], num(f.at))


@pytest.mark.parametrize(
    ("kind", "d"),
    [(k, d) for k in ("expm1", "dem1", "qexpm1", "qdem1") for d in (-40, -2.5, 3, 60)] + [("qexpm1", 0), ("qdem1", 0)],
)
@pytest.mark.parametrize("alpha", [-HALF, -1])
def test_the_expansion_of_an_axis_shape_matches_its_taylor_series(kind, d, alpha):
    f = axis_factor(kind, alpha)
    with CTX.workdps(80):
        x0 = num(f.at) + CTX.mpf(d)
        ref = CTX.taylor(lambda x: axis_whole(f, x0 + x) / axis_whole(f, x0), 0, 11)
    with CTX.workdps(40):
        got = routes.shape_expansion(f, CTX.mpf(d), 12)
        rate = max(abs(r) ** (CTX.one / k) for k, r in enumerate(ref) if k and r)
        assert all(abs(g - r) <= CTX.mpf(10) ** -30 * rate**k for k, (g, r) in enumerate(zip(got, ref, strict=True)))


@pytest.mark.parametrize("kind", AXIS_KINDS)
def test_the_roots_of_an_axis_shape_are_zeros(kind):
    f = axis_factor(kind, -1)
    roots = routes.axis_roots(f, 200)
    assert roots
    assert all(z != 0 for z in roots)
    with CTX.workdps(40):
        for z in roots:
            g, slope, _, _ = axis_parts(f.shape, CTX.mpc(z))
            assert abs(CTX.expm1(g) / (CTX.exp(g) * slope)) < 1e-10 * (1 + abs(z))
    if kind == "expm1":
        assert min(roots, key=abs) == pytest.approx(2j * math.pi / float(f.shape[1]))


def gauss_panels(w, s, lo, hi, count=8):
    """The moments of w from lo to hi on panels that double in length, where w is smooth and decays."""
    cuts = [lo, *(x for x in (2, 4, 8, 16) if lo < x < hi)]
    while 2 * cuts[-1] < hi:
        cuts.append(2 * cuts[-1])
    cuts.append(hi)
    nodes = routes.GAUSS_LEGENDRE.get_nodes(-1, 1, 6, CTX.prec)
    out = [CTX.zero] * count
    for p, q in itertools.pairwise(cuts):
        half, mid = (q - p) / 2, (q + p) / 2
        for t, wt in nodes:
            x = mid + half * t
            y = wt * half * w(x)
            for m in range(count):
                out[m] += y * (s * x) ** m
    return out


def axis_brute_side(f, s, a):
    sign, al = s if f.odd else 1, num(f.alpha)
    level = sign * abs(num(f.shape[1])) if s * f.shape[1] > 0 else CTX.zero

    def w(x):
        return axis_whole(f, s * x) - level

    n = 20
    while abs(w(num(a) + n)) * (num(a) + n) ** 19 > CTX.mpf(10) ** -45:
        n += 1
    xs = [num(a) + j for j in range(n)]
    ws = [w(x) for x in xs]
    sums = [CTX.fsum(y * (s * x) ** m for x, y in zip(xs, ws, strict=True)) for m in range(8)]
    far = gauss_panels(w, s, CTX.one, xs[-1] + 1)
    near = []
    for m in range(8):
        q = CTX.quad(lambda x, m=m: x ** (al + m) * (axis_whole(f, s * x) / (sign * x**al) - 1), [0, 1])
        pole = 0 if al + m == -1 else 1 / (al + m + 1)
        near.append(sign * s**m * (q + pole) - level * s**m / (m + 1))
    out = [p - u - v for p, u, v in zip(sums, near, far, strict=True)]
    if level:
        out = [p + level * q for p, q in zip(out, routes.side(Fraction(0), s, a, Factor(0), []), strict=False)]
    return out


def assert_side_matches_brute_force(f, s):
    with CTX.workdps(40):
        got = routes.side(Fraction(0), s, HALF, f, [])[:8]
        with CTX.workdps(70):
            want = axis_brute_side(f, s, HALF)
        top = max(abs(x) for x in want)
        assert max(abs(g - w) for g, w in zip(got, want, strict=True)) < CTX.mpf(10) ** -30 * top


@pytest.mark.parametrize(
    ("kind", "s", "alpha"),
    [(k, -1, a) for k in AXIS_KINDS for a in (-HALF, -1)] + [(k, 1, -1) for k in AXIS_KINDS],
)
def test_a_side_of_an_axis_shape_matches_brute_force_sums(kind, s, alpha, monkeypatch):
    monkeypatch.setattr(routes, "COMPILED", False)
    assert_side_matches_brute_force(axis_factor(kind, alpha, Fraction(0)), s)


def test_a_fast_decaying_axis_side_sums_directly(monkeypatch):
    monkeypatch.setattr(routes, "COMPILED", False)
    assert routes.sums_directly(Factor(-1, shape=("expm1", Fraction(-1))))
    assert routes.sums_directly(Factor(-1, shape=("dem1", Fraction(-1, 16), Fraction(-3))))
    assert not routes.sums_directly(Factor(-1, shape=("expm1", Fraction(-1, 2))))
    assert_side_matches_brute_force(Factor(-1, odd=True, shape=("expm1", Fraction(1))), -1)


@pytest.mark.parametrize("t_at", [-3, 0, 3])
def test_head_panels_keep_their_length_from_every_root_of_an_axis_shape(t_at):
    f = Factor(-1, Fraction(0), shape=("qdem1", Fraction(-1, 16), Fraction(t_at)))
    with CTX.workdps(30):
        cuts = sorted(float(x) for x in routes.graded_cuts([f], CTX.mpf(120)))
    roots = np.array(routes.axis_roots(f, 240))
    assert len(cuts) <= 16
    for a, b in itertools.pairwise(cuts):
        gap = np.hypot(np.maximum(np.maximum(a - roots.real, roots.real - b), 0), roots.imag)
        assert gap.min() >= b - a


def test_head_cuts_refuse_a_root_of_an_axis_shape_on_the_axis(monkeypatch):
    monkeypatch.setattr(routes, "axis_roots", lambda _f, _reach: (complex(7, 1e-30),))
    f = Factor(-1, Fraction(0), shape=("qexpm1", Fraction(1, 4)))
    with CTX.workdps(30), pytest.raises(ValueError, match="too near the axis"):
        routes.graded_cuts([f], CTX.mpf(20))


def axis_route(kind, alpha, route):
    f, plain = axis_factor(kind, alpha), Factor(-HALF, Fraction(-16, 3))
    grows = Factor(alpha, shape=AXIS_KINDS[kind.removeprefix("q")])
    quotient = kind.startswith("q")
    if route == "node_sums":
        return routes.node_sums([f, plain], HALF, -10, 10)
    if route == "weighted_sums":
        xs = [Fraction(j, 3) + Fraction(1, 7) for j in range(-12, 12)]
        return routes.weighted_sums([f, plain], xs, [1 / CTX.mpf(2 + j * j) for j in range(-12, 12)])
    if route == "head":
        own, rest = (grows, [plain]) if quotient else (Factor(-HALF), [f, plain])
        return routes.head(own, rest, CTX.mpf(5) / 2, 1)
    if route == "taylor":
        terms, scale = routes.taylor([(Fraction(5, 2), f), (Fraction(3), plain)], 12)
        return [*terms, scale]
    own, far = (Factor(-HALF), [(Fraction(7, 3), f)]) if quotient else (grows, [(Fraction(3), plain)])
    return em(own, far, HALF, 1)


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every moment")
@pytest.mark.parametrize("route", ["node_sums", "weighted_sums", "head", "taylor", "em_tail"])
@pytest.mark.parametrize("kind", ["expm1", "dem1", "qexpm1", "qdem1"])
@pytest.mark.parametrize("alpha", [-HALF, -1])
def test_the_c_moments_of_an_axis_shape_match_python(alpha, kind, route, monkeypatch):
    calls = []
    compiled = getattr(moments, route)

    def spy(*args):
        calls.append(args)
        return compiled(*args)

    monkeypatch.setattr(moments, route, spy)
    with CTX.workdps(40):
        got = axis_route(kind, alpha, route)
        with routes.reference():
            want = axis_route(kind, alpha, route)
        top = max(abs(w) for w in want)
        assert calls
        assert max(abs(g - w) for g, w in zip(got, want, strict=True)) < CTX.mpf(10) ** -35 * top
