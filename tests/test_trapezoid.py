"""The corrected trapezoidal rule (spec Section 10): sites, stencils and C, applied with the dense backend."""

import gc
import math
import tracemalloc
from collections import Counter
from dataclasses import replace
from functools import partial

import mpmath as mp
import numpy as np
import pytest

from openconv import grids, trapezoid
from openconv.backends import Layout
from openconv.backends.dense import Dense
from openconv.forms import Form
from openconv.kernels import Kernel, Term, builtin, log, power
from openconv.trapezoid import AXIS, EPS, KINK_REACH, MAX_FAMILIES, SHAPED, Sites, axis_gap, axis_limit, end_reach
from openconv.weights import cache, prefetch, routes, shipped, tables

K = 6
GRID = grids.Uniform(h=0.05, n=21)
POLY = (0.3, -1.2, 0.8, 2.0, -0.7, 0.4)  # degree 5, below K
ABEL = Kernel(
    Term(2.0, power(1, at=0), power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)),
    support="r > y",
)


def planned(kernel, grid, **options):
    options.setdefault("order", K)
    sites = Sites(kernel, grid, **options)
    prefetch(sites.needed())
    return sites.rule()


def apply(plan, f):
    return Dense(plan.points).apply(f) + plan.corrections @ f


def poly(r, c=POLY):
    return sum(a * r**m for m, a in enumerate(c))


def quad(integrand, *breaks):
    with mp.workdps(30):
        return float(mp.quad(integrand, breaks))


def cauchy(c, z):
    """int_0^1 p(r) / (r - z) dr for p with coefficients c and z off the axis: (p(r) - p(z)) / (r - z) is a polynomial,
    and p(z) / (r - z) integrates to a log."""
    quotient = [mp.mpf(0)]
    for a in reversed(c):  # Horner's scheme: the quotient's coefficients from the top, then p(z)
        quotient.append(quotient[-1] * z + a)
    *top, pz = quotient[1:]
    return mp.fsum(b / (m + 1) for m, b in enumerate(reversed(top))) + pz * (mp.log(1 - z) - mp.log(-z))


def lorentzian(y, b, c=POLY):
    """int_0^1 p(r) / ((r - y)^2 + b^2) dr = Im cauchy(p, y + i b) / b."""
    with mp.workdps(30):
        return float(mp.im(cauchy(c, mp.mpc(y, b))) / b)


def log_off_axis(y, b):
    """int_0^1 p(r) log|r - y - i b| dr = Re[P(1) log(1 - z) - cauchy(P, z)], by parts with P' = p and P(0) = 0."""
    with mp.workdps(30):
        big, z = [0, *(a / (m + 1) for m, a in enumerate(POLY))], mp.mpc(y, b)
        return float(mp.re(sum(big) * mp.log(1 - z) - cauchy(big, z)))


def soft_coulomb(y, b):
    """int_0^1 p(r) / sqrt((r - y)^2 + b^2) dr, in pieces on both sides of y."""
    return quad(lambda r: poly(r) / mp.sqrt((r - y) ** 2 + b**2), 0, min(y, 1), 1)


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_running_integral_is_exact_for_polynomials(theta):
    kernel = Kernel(Term(1.0), support="r < y")
    top = np.minimum(GRID.shifted(theta).r, GRID.r[-1])  # the grid ends the integral
    exact = [sum(a * v ** (m + 1) / (m + 1) for m, a in enumerate(POLY)) for v in top]
    assert np.max(np.abs(apply(planned(kernel, GRID, theta=theta), poly(GRID.r)) - exact)) < 1e-14


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_riemann_liouville_is_exact_for_polynomials(theta):
    kernel = Kernel(Term(1 / math.gamma(0.5), power(-0.5, at=lambda y: y)), support="r < y")
    y = GRID.shifted(theta).r
    got = apply(planned(kernel, GRID, theta=theta), poly(GRID.r))
    gammas = [math.gamma(m + 1) / math.gamma(m + 1.5) for m in range(len(POLY))]
    exact = [sum(a * v ** (m + 0.5) * g for m, (a, g) in enumerate(zip(POLY, gammas, strict=True))) for v in y]
    inside = y <= GRID.r[-1]
    assert np.max(np.abs(got - exact)[inside]) < 1e-14


def test_output_past_the_grid_end_holds_its_point_at_the_end():
    """At theta = 1/2 the last output lies half a step past the grid, and the end n - 1 holds its point."""
    kernel = Kernel(Term(1 / math.gamma(0.5), power(-0.5, at=lambda y: y)), support="r < y")
    y = GRID.shifted(0.5).r[-1]
    got = apply(planned(kernel, GRID, theta=0.5), poly(GRID.r))[-1]
    exact = quad(lambda r: (y - r) ** -0.5 * poly(r), 0, 1) / math.gamma(0.5)
    assert abs(got - exact) < 1e-7  # end 0 takes the point 20.5 steps away as smooth: 3.7e-9


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_two_sided_point_is_exact_for_polynomials(theta):
    kernel = Kernel(Term(1.0, power(-0.5, at=lambda y: y)))
    y = GRID.shifted(theta).r
    got = apply(planned(kernel, GRID, theta=theta), poly(GRID.r))
    for i in np.flatnonzero(y <= GRID.r[-1]):
        exact = quad(lambda r, v=y[i]: abs(r - v) ** -0.5 * poly(r), 0, y[i], 1)
        assert abs(got[i] - exact) < 1e-14


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_log_point_is_exact_for_polynomials(theta):
    """Kernel 9: the weights of the log at y are sets in the powers of log h (spec 10)."""
    kernel = Kernel(Term(1.0, log(at=lambda y: y)))
    y = GRID.shifted(theta).r
    got = apply(planned(kernel, GRID, theta=theta), poly(GRID.r))
    for i in np.flatnonzero(y <= GRID.r[-1]):
        exact = quad(lambda r, v=y[i]: mp.log(abs(r - v)) * poly(r), 0, y[i], 1)
        assert abs(got[i] - exact) < 1e-14


OFF_AXIS = {  # factor and integral
    "lorentzian": (partial(power, -2), lorentzian),
    "soft-coulomb": (partial(power, -1), soft_coulomb),
    "log": (log, log_off_axis),
}


@pytest.mark.parametrize("theta", [0.0, 0.5])
@pytest.mark.parametrize(
    ("kind", "lam"),
    [
        ("lorentzian", 1e-4),
        ("lorentzian", 0.3),
        ("lorentzian", 3.0),
        ("lorentzian", 10.0),
        ("soft-coulomb", 0.3),
        ("soft-coulomb", 3.0),
        ("log", 0.3),
    ],
)
def test_complex_point_is_exact_for_polynomials(kind, lam, theta):
    """The pair y +- i lam h takes a site at the node nearest y, which T leaves out, and the ends hold it at any lam
    (spec 10, steps 5 to 7)."""
    b, (factor, integral) = lam * GRID.h, OFF_AXIS[kind]
    got = apply(planned(Kernel(Term(1.0, factor(at=lambda y: y + 1j * b))), GRID, theta=theta), poly(GRID.r))
    y = GRID.shifted(theta).r
    inside = np.flatnonzero(y <= GRID.r[-1])
    exact = np.array([integral(y[i], b) for i in inside])
    assert np.max(np.abs(got[inside] - exact)) < 1e-13 * np.max(np.abs(exact))


@pytest.mark.parametrize(("alpha", "gap"), [(-60, 40), (-100, 33), (-200, 33)])
def test_a_pair_with_a_large_exponent_far_behind_the_start_is_exact_for_polynomials(alpha, gap):
    """|r - z|^alpha for z gap steps behind the start and a step off the axis: the start holds the pair, and so does the
    far end, where in u it would cost binom(alpha / 2, k + 1) times what a pair of exponent -2 costs (spec 9.1)."""
    grid = grids.Uniform(h=1 / 32, n=81)  # a binary step keeps z exact, whose rounding |alpha| would amplify
    z = complex(-gap, 1) * grid.h
    got = apply(planned(Kernel(Term(1.0, power(alpha, at=z))), grid), poly(grid.r))
    exact = quad(lambda r: abs(r - z) ** alpha * poly(r), 0, 0.05, 0.2, 0.5, grid.r[-1])
    assert np.max(np.abs(got / exact - 1)) < 1e-14


@pytest.mark.parametrize("z", [-0.5, complex(-0.5, 0.05)])
@pytest.mark.parametrize("order", [2, 6, 10])
def test_the_far_end_holds_a_steep_point_behind_the_start(order, z):
    """|r - z|^-30 on r > y, z 10 steps behind the start: in u its derivative of order k + 1 at the far end grows like
    binom(-30, k + 1), and the rows before the end missed by 0.04 at k = 2 and by 13 at k = 10 (spec 9.1, Reach)."""
    grid = grids.Uniform(h=0.05, n=21)
    kernel = Kernel(Term(1.0, power(-30, at=z)), support="r > y")
    got = apply(planned(kernel, grid, order=order), np.ones(grid.n))[:-1]
    exact = np.array([quad(lambda r: abs(r - z) ** -30, y, grid.r[-1]) for y in grid.r[:-1]])
    assert np.max(np.abs(got / exact - 1)) < 1e-14


def test_complex_data_point_is_a_site_of_every_output():
    """The data factor at 0.4 +- 0.01 i takes a site at the node 0.4, the ends hold it (spec 8 and 10)."""
    kernel = Kernel(Term(lambda y, r: 1 + (y - r) ** 2))
    got = apply(planned(kernel, GRID, data=Form(power(-2, at=0.4 + 0.01j))), poly(GRID.r, POLY[:3]))
    for i, v in enumerate(GRID.r):
        c = np.polynomial.polynomial.polymul([1 + v**2, -2 * v, 1], POLY[:3])
        exact = lorentzian(0.4, 0.01, c)
        assert abs(got[i] - exact) < 1e-13 * abs(exact)


@pytest.mark.parametrize("theta", [pytest.param(0.0, marks=pytest.mark.slow), 0.5])
def test_outputs_next_to_the_ends_are_exact_with_a_far_complex_data_point(theta):
    """The data pair at 0.4 +- 0.01 i lies 40 and 60 steps from the grid ends. At the 8 outputs next to each end the
    point at y lies a few steps inside it, and the end sums past both (spec 9.2); at those within 5 steps of 0.4 it
    meets the pair."""
    grid = grids.Uniform(h=0.01, n=101)
    kernel = Kernel(Term(1.0, power(-0.5, at=lambda y: y)))
    got = apply(planned(kernel, grid, theta=theta, data=Form(power(-2, at=0.4 + 0.01j))), poly(grid.r))
    y = grid.shifted(theta).r
    inside = np.flatnonzero(y <= grid.r[-1])
    for i in np.r_[inside[:8], np.flatnonzero(np.abs(y - 0.4) <= 0.05), inside[-8:]]:
        breaks = sorted({y[i], *grid.r[[0, 39, 40, 41, -1]]})
        exact = quad(lambda r, v=y[i]: abs(r - v) ** -0.5 / ((r - 0.4) ** 2 + 1e-4) * poly(r), *breaks)
        assert abs(got[i] - exact) < 1e-13 * abs(exact)


def exp_lorentzian(y, b, lo, hi):
    """int_lo^hi e^r / ((r - y)^2 + b^2) dr = Im[e^z (Ei(hi - z) - Ei(lo - z))] / b at z = y + i b: r - z stays below
    the axis, off the cut of Ei."""
    with mp.workdps(30):
        z = mp.mpc(y, b)
        return float(mp.im(mp.exp(z) * (mp.ei(hi - z) - mp.ei(lo - z))) / b)


MAPPED = [  # up to r = 1, where e^r changes by at most 7 % a step; Atomic is Log shifted by r0
    grids.Log(r0=0.05, h=1 / 16, n=49),
    grids.Sinh(r0=0.1, h=1 / 16, n=49),
    grids.Mapped(lambda t: np.sinh(t) / 10, lambda t: np.cosh(t) / 10, lambda r: np.arcsinh(10 * r), h=1 / 16, n=49),
]


def pair_error(grid, lam, theta):
    """The largest relative error of e^r against the pair y +- i b about lam steps off the axis in t: Ei."""

    def width(y):
        return lam * grid.h * grid.map.dphi(np.real(grid.map.inverse(y)))

    kernel = Kernel(Term(1.0, power(-2, at=lambda y: y + 1j * width(y))))
    got = apply(planned(kernel, grid, theta=theta), np.exp(grid.r))
    y = grid.shifted(theta).r
    inside = np.flatnonzero(y <= grid.r[-1])
    exact = np.array([exp_lorentzian(y[i], width(y[i]), grid.r[0], grid.r[-1]) for i in inside])
    return np.max(np.abs(got[inside] / exact - 1))


@pytest.mark.parametrize("theta", [0.0, 0.5])
@pytest.mark.parametrize("lam", [1e-4, 0.3, 3.0])
@pytest.mark.parametrize("grid", MAPPED, ids=["log", "sinh", "mapped"])
def test_complex_point_within_reach_of_a_mapped_grid_is_a_site(grid, lam, theta):
    """The pair takes a site, and u holds |Q|^-2 (spec 10)."""
    assert pair_error(grid, lam, theta) < 1e-6  # 1.2e-7 at lam = 1e-4 and theta = 0.5, next to the end


@pytest.mark.parametrize("theta", [0.0, 0.5])
@pytest.mark.parametrize("grid", MAPPED, ids=["log", "sinh", "mapped"])
def test_range_ends_hold_far_complex_points_within_end_reach(grid, theta):
    """The pair 9 steps off the axis lies beyond reach, in u, but within end reach of both ends, which hold it in W
    (spec 10)."""
    assert pair_error(grid, 10.0, theta) < 1e-7  # 9.8e-9, and 1.2e-6 when the ends leave it in u


def test_a_support_boundary_holds_far_complex_points_within_end_reach():
    """Abel's y is a range end. The data pair +- i a lies 5.6 steps above the start of the Sinh line, beyond reach, and
    the site at y holds it as grid ends do (spec 10)."""
    grid = MAPPED[1]
    a = 0.1 * np.sin(5.6 * grid.h)
    got = apply(planned(ABEL, grid, theta=0.5, data=Form(power(-2, at=1j * a))), np.ones(grid.n))
    y = grid.shifted(0.5).r
    y, got = y[y < grid.r[-1]], got[y < grid.r[-1]]
    s = np.hypot(y, a)
    exact = 2 / s * np.arctan(np.sqrt(grid.r[-1] ** 2 - y**2) / s)
    assert np.max(np.abs(got / exact - 1)) < 1e-8  # 4.1e-10, and 8.0e-6 when y leaves the pair in u


@pytest.mark.parametrize(
    ("data", "weight"),
    [
        (Form(power(1, at=0)), lambda r: r),
        (Form(power(0.5, at=-0.05)), lambda r: mp.sqrt(r + 0.05)),
        (Form(power(1, at=0), power(0.5, at=0.5)), lambda r: r * mp.sqrt(abs(r - 0.5))),
    ],
    ids=["data-point", "guard", "later-site"],
)
def test_data_points_and_guards_at_range_ends_hold_far_complex_points(data, weight):
    """The start of the Sinh line holds a data point, or guards the one below it. The pair y +- i b lies 5.7 steps off
    the axis, beyond reach, and the start holds it as plain range ends do, and so do the sites after it (spec 10)."""
    grid = MAPPED[1]

    def width(y):
        return 5.7 * grid.h * grid.map.dphi(np.real(grid.map.inverse(y)))

    kernel = Kernel(Term(1.0, power(-2, at=lambda y: y + 1j * width(y))))
    got = apply(planned(kernel, grid, order=10, theta=0.5, data=data), np.exp(grid.r))
    y = grid.shifted(0.5).r
    inside = y < grid.r[-1]
    worst = 0.0
    for v, g in zip(y[inside], got[inside], strict=True):
        b, breaks = width(v), sorted((grid.r[0], v, 0.5, grid.r[-1]))
        exact = quad(lambda r, v=v, b=b: weight(r) * mp.exp(r) / ((r - v) ** 2 + b**2), *breaks)
        worst = max(worst, abs(g / exact - 1))
    assert worst < 1e-8  # at most 7.0e-10, and 1.8e-7 to 6.3e-6 when the start leaves the pair in u


SINH = grids.Sinh(r0=0.1, h=0.02, n=61)


def sinh_point(x, lam):
    """The point lam steps above x in t on SINH: r0 sinh(asinh(x / r0) + i lam h)."""
    with mp.workdps(30):
        return complex(0.1 * mp.sinh(mp.asinh(mp.mpf(x) / 0.1) + 1j * lam * SINH.h))


def test_range_ends_hold_a_steep_far_pair_beyond_the_other_end():
    """|r - z|^-10 on r > y, z 10 steps off the axis in t, beyond reach, and 34 steps or more behind the rows next to
    the grid end: in u its derivative of order k + 1 at the end grows like binom(-5, k + 1), and at order 10 those rows
    missed by up to 5e-6, while end reach left pairs past the other end of the range in u (spec 9.1, Reach)."""
    z = sinh_point(0.05, 10)
    kernel = Kernel(Term(abs(z.imag) ** 10, power(-10, at=z)), support="r > y")
    rows = range(52, 60)
    got = apply(planned(kernel, SINH, order=10), np.ones(SINH.n))[rows]
    exact = np.array([quad(lambda r: (abs(r - z) / abs(z.imag)) ** -10, SINH.r[i], SINH.r[-1]) for i in rows])
    assert np.max(np.abs(got / exact - 1)) < 1e-13


def test_a_mapped_grid_holds_a_steep_pair_farther_off_the_axis():
    """|r - z|^-20, z 6 steps off the axis in t, past ln(2 / eps) / (2 pi) = 5.5: in u the trapezoidal sum aliases
    4 (pi lam)^nu K_nu(2 pi lam) / Gamma(nu) of it, nu = 9.5, which is 2 e^(-2 pi lam) at nu = 1/2 (spec 9.1, Reach)."""
    grid = grids.Sinh(r0=0.1, h=0.02, n=151)
    z = sinh_point(0.5, 6)
    kernel = Kernel(Term(abs(z.imag) ** 20, power(-20, at=z)))
    got = apply(planned(kernel, grid, order=10), np.ones(grid.n))
    exact = quad(lambda r: (abs(r - z) / abs(z.imag)) ** -20, grid.r[0], z.real, grid.r[-1])
    assert np.max(np.abs(got / exact - 1)) < 1e-12


@pytest.mark.parametrize(("k", "steps"), [(2, 7.66e4), (6, 172.3), (10, 61.2)])
def test_end_reach_is_where_a_complex_point_costs_eps_at_an_end(k, steps):
    """A complex point rho steps from a range end that leaves it in u costs about 10^max(0, k - 5) rho^-(k + 1)."""
    assert end_reach(k, EPS) == pytest.approx(steps, rel=1e-3)


@pytest.mark.parametrize(("k", "eps", "steps"), [(2, EPS, 3.534e4), (6, EPS, 163.4), (10, EPS, 55.33), (6, 1e-2, 6)])
def test_real_reach_is_where_a_real_point_costs_eps_at_a_range_end(k, eps, steps):
    """A real point rho steps from a range end that leaves it in u costs at most C_k (rho - (k - 1) / 2)^-(k + 1) of the
    sum of |K D f|; within k steps C_k is not measured (spec 9.1)."""
    assert trapezoid.real_reach(k, eps) == pytest.approx(steps, rel=1e-3)


ROTATED = Kernel(Term(1.0, power(-2, at=lambda y: y * np.exp(3j))))  # on a Log grid 3 / h steps above the output


def every_site(kernel, grid, **options):
    """The sites of every output as the planner finds them, before it keeps them in groups of arrays."""
    found = []
    keep = Sites.keep

    def record(self, sites):
        found.extend(sites)
        keep(self, sites)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Sites, "keep", record)
        Sites(kernel, grid, **options)
    return found


def held(kernel, h, k, n):
    """The outputs with a site that holds a point off the axis, on a Log grid of n nodes."""
    sites = every_site(kernel, grids.Log(r0=0.01, h=h, n=n), order=k)
    return {s.output for s in sites if any(q.factor.lift for q in s.held)}


def test_only_range_ends_within_end_reach_hold_far_complex_points():
    """On a Log grid the pair y e^(+-3i) lies 3 / h steps above the output in t, beyond reach. At order 6 the grid
    ends hold it within end reach, 172 steps: at h = 1/32 it lies 96 steps off the axis, and hypot(143, 96) = 172.2.
    At h = 1/64 it lies 192 steps off and stays in u (spec 10)."""
    assert held(ROTATED, 1 / 32, 6, 513) == set(range(144)) | set(range(369, 513))
    assert held(ROTATED, 1 / 64, 6, 513) == set()


def test_range_ends_hold_real_points_off_the_axis_within_end_reach():
    assert held(ABEL, 1 / 32, 6, 257) == set(range(256))
    assert held(ABEL, 1 / 64, 6, 513) == set()


def test_a_range_end_holds_minus_y_as_one_pair_factor():
    sites = every_site(ABEL, grids.Log(r0=0.01, h=1 / 32, n=257), order=6)
    assert {q.factor.alpha for s in sites for q in s.held if q.factor.lift} == {-1}


@pytest.mark.parametrize("flag", [{"logs": 1}, {"odd": True}], ids=["logs", "odd"])
def test_range_ends_leave_real_points_off_the_axis_with_logs_or_a_sign_in_u(flag):
    kernel = Kernel(Term(1.0, power(1, at=0), power(-0.5, at=lambda y: -y, **flag)), support="r > y")
    assert held(kernel, 1 / 32, 6, 257) == set()


ROOT = Kernel(Term(1.0, power(-0.5, at=lambda y: y)))
SIXTY = grids.Uniform(h=1 / 60, n=61)


def holding(sites, rank):
    """The outputs whose site of the rank holds the kernel's point y, by the place of the site in steps."""
    outputs = {}
    for s in (s for s in sites if s.held[0].rank == rank):
        found = outputs.setdefault(round(float(s.held[0].x), 1), set())
        if any(q.rank == trapezoid.KERNEL for q in s.held[1:]):
            found.add(s.output)
    return outputs


@pytest.mark.parametrize(
    ("alpha", "outputs"),
    [(-0.5, {0: set(range(12)), 60: set(range(48, 61))}), (0.75, {0: set(range(60)), 60: set(range(61))})],
)
def test_range_ends_leave_the_point_y_in_u_past_real_reach(alpha, outputs):
    """At eps = 1e-6 real reach is 11.8 steps at order 6: the ends hold |r - y|^(-1/2) within it, and the end at 60
    guards the last output, past the range. LEAVE holds for exponents up to 1/2, so they hold |r - y|^(3/4) at every
    distance (spec 9.1)."""
    sites = every_site(Kernel(Term(1.0, power(alpha, at=lambda y: y))), SIXTY, order=K, theta=0.5, eps=1e-6)
    assert holding(sites, trapezoid.END) == outputs


def test_a_data_point_holds_y_at_every_distance():
    """The data point at 30.3 steps holds y at every output, past real reach too (spec 9.1)."""
    sites = every_site(ROOT, SIXTY, order=K, theta=0.5, eps=1e-6, data=Form(power(-0.5, at=30.3 / 60)))
    assert holding(sites, trapezoid.DATA) == {30.3: set(range(61))}


def test_a_range_end_that_keeps_a_data_point_holds_y_with_it():
    """The end at 0 keeps the data point at 5.3 steps and holds y at every distance. The end at 60 leaves the data
    point and holds y within real reach (spec 9.1)."""
    sites = every_site(ROOT, SIXTY, order=K, theta=0.5, eps=1e-6, data=Form(power(-0.5, at=5.3 / 60)))
    assert holding(sites, trapezoid.END) == {0: set(range(60)), 60: set(range(48, 61))}


def test_range_ends_keep_the_points_within_their_stencils():
    """At eps = 1e-3 real reach is 6 steps at order 6. The family at 0 makes node 0 void, so the stencil of the end at 0
    spans nodes 1 to 8, and the end keeps y up to the output at 7.5 steps (spec 9.1 and 9.4)."""
    sites = every_site(ROOT, GRID, order=K, theta=0.5, eps=1e-3, data=Form(extra=[power(-0.5, at=0)]))
    assert holding(sites, trapezoid.END)[0] == set(range(8))


def bump(y, r):
    """log|r - y| + exp(-2 / (r - y)^2): the log alone near y, where the rest is flat to every order."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = r - y
        return np.log(np.abs(x)) + np.where(x == 0, 0.0, np.exp(-2 / np.where(x == 0, 1.0, x) ** 2))


def test_range_ends_past_real_reach_take_value():
    """Range ends past real reach leave y in u, which takes value where the term log|r - y| falls short of it."""
    kernel = Kernel(Term(1.0, log(at=lambda y: y)), value=bump)
    grid = grids.Uniform(h=0.02, n=101)
    got = apply(planned(kernel, grid, theta=0.5, eps=1e-6), 1 / (1 + grid.r))

    def integrand(r, v):
        rest = mp.exp(-2 / (r - v) ** 2) if r != v else 0
        return (mp.log(abs(r - v)) + rest) / (1 + r)

    def exact(v):
        return quad(partial(integrand, v=v), *sorted({0.0, 2.0, *([v] if 0 < v < 2 else [])}))

    y = grid.shifted(0.5).r
    assert max(abs(g - exact(v)) for g, v in zip(got, y, strict=True)) < 1e-7  # at most 2.6e-8


def test_range_ends_past_real_reach_need_fewer_moment_problems():
    """On 801 nodes the range ends leave y and the data point at 240 steps in u past real reach (spec 9.1)."""

    def needed():
        sites = Sites(ROOT, grids.Uniform(h=1 / 800, n=801), order=K, theta=0.5, data=Form(power(-0.5, at=0.3001)))
        return len(sites.needed())

    left = needed()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trapezoid, "real_reach", lambda _k, _eps: math.inf)
        assert left < needed() / 2  # 937 against 2438


@pytest.mark.slow
@pytest.mark.parametrize(
    ("factor", "k", "beta"),
    [(power(-0.9, at=lambda y: y), 2, -0.9), (power(-0.5, at=lambda y: y, logs=2), 1, -0.5)],
    ids=["-9/10", "-1/2-log2"],
)
def test_data_points_keep_the_bound_of_real_reach(factor, k, beta):
    """With a data point, the plan stays within eps of the sum of |K D f| of the plan that holds every point at every
    distance (spec 9.1)."""
    kernel = Kernel(Term(1.0, factor))
    grid = grids.Uniform(h=1 / 40, n=41)
    f = 1 / (1 + grid.r)
    options = {"order": k, "eps": 1e-2, "theta": 0.5, "data": Form(power(beta, at=0.5))}
    got = apply(planned(kernel, grid, **options), f)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trapezoid, "real_reach", lambda _k, _eps: math.inf)
        held = apply(planned(kernel, grid, **options), f)
    d = np.abs(grid.r - 0.5)
    weight = np.divide(f, d**-beta, out=np.zeros_like(f), where=d > 1e-9)
    scale = grid.h * np.abs(kernel(grid.shifted(0.5).r[:, None], grid.r)) @ weight
    assert np.max(np.abs(got - held) / scale) < 1e-2


def test_a_complex_point_moves_to_a_node_only_by_rounding():
    """On Log the Lorentzian's pair at the end node lies a^2 / 2 past it in t, 8e-12 steps at a = 1e-6, beyond rounding.
    Moving it to the node would cost a / pi (spec 10, step 7)."""
    grid = grids.Log(r0=math.exp(-6), h=1 / 16, n=97)
    got = apply(planned(builtin.lorentzian(1e-6), grid), np.exp(grid.r))[-1]
    exact = exp_lorentzian(grid.r[-1], 1e-6, grid.r[0], grid.r[-1]) * 1e-6 / math.pi
    assert abs(got / exact - 1) < 1e-9  # 6.6e-11, and 3.2e-7 at the node


@pytest.mark.parametrize(("r0", "h", "tolerance"), [(1.0, 3e-5, 1e-12), (0.01, 1e-5, 1e-12), (1.0, 1e-8, 1e-9)])
def test_the_point_at_y_snaps_onto_its_node_on_log_grids_of_small_steps(r0, h, tolerance):
    """On Log, t = log(y / r0) carries a rounding of up to eps / 2 in t, whatever t is: up to 4e-12 steps at h = 3e-5,
    past the 1e-12 of SNAP, and 1e-8 steps at h = 1e-8, where the rounding of y alone moves g by 1e-10 of g (spec 10,
    step 6)."""
    grid = grids.Log(r0=r0, h=h, n=101)
    got = apply(planned(builtin.abel(), grid), np.ones(grid.n))
    top, y = grid.r[-1], grid.r
    exact = 2 * np.sqrt((top - y) * (top + y))
    assert np.max(np.abs(got - exact)) < tolerance * exact[0]


def test_an_output_near_the_grid_end_keeps_its_own_y():
    """At output_shift 1 - 3e-11 the point y of output 39 lies 3e-11 steps before the last node, beyond rounding, so it
    does not snap onto the node: there g differs by 1e-6 (spec 10, step 6)."""
    grid, theta = grids.Uniform(h=0.025, n=41), 1 - 3e-11
    got = apply(planned(builtin.riesz(0.5), grid, theta=theta), np.cos(grid.r))[39]
    y = mp.mpf(grid.h * (39 + theta))
    exact = mp.quad(lambda u: 2 * mp.cos(y - u**2), [0, mp.sqrt(y)]) + mp.quad(
        lambda u: 2 * mp.cos(y + u**2),
        [0, mp.sqrt(1 - y)],
    )
    assert abs(got - exact) < 1e-10


LOG_END = mp.mpf(1e-3) * mp.exp(mp.mpf(1e-5) * 40)


@pytest.mark.parametrize(
    ("kernel", "grid", "theta", "exact"),
    [
        (
            builtin.abel(),
            grids.Log(r0=1e-3, h=1e-5, n=41),
            3e-11,
            lambda x: 2 * mp.sqrt(LOG_END**2 - (mp.mpf(1e-3) * mp.exp(mp.mpf(1e-5) * x)) ** 2),
        ),
        (
            builtin.riesz(0.5),
            grids.Uniform(start=1e8, h=1e-3, n=41),
            5e-4,
            lambda x: 2 * mp.sqrt(mp.mpf(1e-3) * x) + 2 * mp.sqrt(mp.mpf(1e-3) * (40 - x)),
        ),
    ],
    ids=["log", "uniform-far-from-0"],
)
def test_the_point_of_an_output_stays_at_its_y_where_t_rounds_by_more_than_the_shift(kernel, grid, theta, exact):
    """The factor at r = y lies at the output, though a node or lattice point lies within the rounding of t there."""
    got = apply(planned(kernel, grid, theta=theta), np.ones(grid.n))[:-1]
    ref = np.array([float(exact(i + mp.mpf(theta))) for i in range(grid.n - 1)])
    assert np.max(np.abs(got - ref)) < 1e-10 * np.max(np.abs(ref))


def test_data_point_is_a_site_of_every_output():
    kernel = Kernel(Term(lambda y, r: 1 + (y - r) ** 2))
    got = apply(planned(kernel, GRID, data=Form(power(0.5, at=0.4))), poly(GRID.r, POLY[:3]))
    for i, v in enumerate(GRID.r):
        exact = quad(lambda r, v=v: (1 + (v - r) ** 2) * abs(r - 0.4) ** 0.5 * poly(r, POLY[:3]), 0, 0.4, 1)
        assert abs(got[i] - exact) < 1e-16


def test_log_data_point_on_the_stencil_of_the_output_is_exact_for_polynomials():
    """The data sqrt(r) log r is 0 at the node r = 0 on the stencil of the site at y, not 0 times infinity."""
    kernel = Kernel(Term(1.0, power(-0.5, at=lambda y: y)))
    got = apply(planned(kernel, GRID, data=Form(power(0.5, at=0, logs=1))), poly(GRID.r))
    for i, v in enumerate(GRID.r):
        exact = quad(lambda r, v=v: abs(r - v) ** -0.5 * mp.sqrt(r) * mp.log(r) * poly(r), 0, v, 1)
        assert abs(got[i] - exact) < 1e-14


def test_kink_past_the_grid_end_goes_into_u():
    """At theta = 1/2 the last output and its kink lie past the grid end: every site takes the kink in u (spec 9.1)."""
    kernel = Kernel(Term(1.0, power(1, at=lambda y: y)))
    y = GRID.shifted(0.5).r
    got = apply(planned(kernel, GRID, theta=0.5, data=Form(power(0.5, at=0))), poly(GRID.r, POLY[:5]))
    for i, v in enumerate(y):
        exact = quad(lambda r, v=v: abs(r - v) * mp.sqrt(r) * poly(r, POLY[:5]), *sorted({0.0, min(v, 1.0), 1.0}))
        assert abs(got[i] - exact) < 1e-14


def test_kink_on_the_last_node_of_a_grid_end_stencil_stays_in_u():
    """Below y = 0.25 the kink lies on the last node of the stencil at r = 0, where it is a polynomial (spec 9.1)."""
    kernel = Kernel(Term(1.0, power(1, at=0.25)), support="r < y")
    got = apply(planned(kernel, GRID), poly(GRID.r, POLY[:5]))
    for i, v in enumerate(GRID.r[1:], 1):
        exact = quad(lambda r: abs(r - 0.25) * poly(r, POLY[:5]), *sorted({0.0, min(v, 0.25), v}))
        assert abs(got[i] - exact) < 1e-14


@pytest.mark.parametrize(("t0", "theta"), [(0.0, 0.0), (1 / 32, 0.5)])
def test_kinks_at_r_0_stay_in_w_on_mapped_grids(t0, theta):
    """On an Atomic grid r^4 is no polynomial in t, so the sites near the kink at r = 0 hold it in W, whether it lies on
    the first node or half a step before it (spec 9.1)."""
    grid = grids.Atomic(r0=0.01, h=1 / 16, n=33, t0=t0)
    kernel = Kernel(Term(lambda y, _: y**-5.0, power(4, at=0), support="r < y"))
    got = apply(planned(kernel, grid, theta=theta), np.ones(grid.n))
    y = grid.shifted(theta).r
    inside = y > 0  # at y = 0 the support is empty
    exact = (np.minimum(y[inside], grid.r[-1]) ** 5 - grid.r[0] ** 5) / (5 * y[inside] ** 5)
    assert np.abs(got[inside] - exact).max() < 1e-6


def test_range_ends_keep_earlier_kinks_of_degree_above_1_on_uniform_grids():
    """(y - r)^4 is a polynomial on the range, but near y it varies faster than the steps resolve. The grid start keeps
    it in W, as mapped grids do, and the rule stays exact for polynomials (spec 9.1)."""
    kernel = Kernel(Term(1.0, power(4, at=lambda y: y)), support="r < y")
    got = apply(planned(kernel, GRID), poly(GRID.r))
    for i, v in enumerate(GRID.r):
        exact = quad(lambda r, v=v: (v - r) ** 4 * poly(r), 0, v)
        assert abs(got[i] - exact) < 1e-14


def test_grid_ends_guard_kinks_of_degree_above_1_beyond_them_on_uniform_grids():
    """Kinks of degree 2 lie a step past each end of a Uniform grid. The ends hold them as guards, as they hold other
    outside points, and the rule stays exact for polynomials (spec 9.1)."""
    kernel = Kernel(Term(1.0, power(2, at=-0.05), power(2, at=1.05)))
    got = apply(planned(kernel, GRID), poly(GRID.r))
    exact = quad(lambda r: (r + 0.05) ** 2 * (r - 1.05) ** 2 * poly(r), 0, 1)
    assert np.abs(got - exact).max() < 1e-14


@pytest.mark.parametrize("length", [0.75, 1.5])
def test_grid_ends_hold_kinks_on_mapped_grids_only_within_kink_reach(length):
    """ABEL's kink at r = 0 lies length kink reaches below the end of an Atomic grid. Within reach it bends u at the end
    like t - t_q, so the end holds it for every output that keeps it (at y = 0 the factors cancel). Beyond, the map
    bends u more, and holding the kink only adds an O(h^k) term with a large constant (spec 9.1)."""
    h = 1 / 16
    grid = grids.Atomic(r0=0.01, h=h, n=round(length * KINK_REACH / h) + 1)
    end = grid.n - 1
    sites = [s for s in every_site(ABEL, grid, order=K) if s.held[0].x == end]
    holding = {s.output for s in sites if any(q.x == 0 and not q.factor.lift for q in s.held)}
    assert holding == (set(range(1, end)) if length < 1 else set())


@pytest.mark.parametrize("start", [0.0, 0.05])
def test_abel_points_beyond_the_range_join_the_site_at_y(start):
    """0 and -y lie left of the summed range: the site at y holds them, and the far end leaves them in u (spec 9.1)."""
    grid = grids.Uniform(h=0.1, n=13, start=start)
    got = apply(planned(ABEL, grid), np.exp(-(grid.r**2)))
    top = grid.r[-1]
    exact = [math.sqrt(math.pi) * math.exp(-(v**2)) * math.erf(math.sqrt(top**2 - v**2)) for v in grid.r]
    assert np.max(np.abs(got - exact)) < 1e-5


def test_data_site_after_the_site_at_y_corrects_it_with_the_points_it_holds():
    """At y = 0.05 and 0.1 the site at y holds 0 and -y, and the data site at 0.15 corrects the weights of the site at
    y as solved, with them (spec 9.1). The rest of the kernel is in u, so the error is O(h^6)."""
    got = apply(planned(ABEL, GRID, data=Form(power(0.5, at=0.15))), poly(GRID.r))
    for i, v in enumerate(GRID.r[1:3], 1):
        exact = quad(
            lambda r, v=v: 2 * r * abs(r - v) ** -0.5 * (r + v) ** -0.5 * abs(r - 0.15) ** 0.5 * poly(r),
            v,
            0.15,
            1,
        )
        assert abs(got[i] - exact) < 1e-7


def integral(integrand, top, *points):
    """int_0^top integrand(r) p(r) dr for p with coefficients POLY[:5], broken at the points that lie inside."""
    return quad(lambda r: integrand(r) * poly(r, POLY[:5]), *sorted({0.0, top, *(x for x in points if 0 < x < top)}))


def hilbert_of_sqrt(v):
    """int_0^1 sqrt(r) p(r) / (pi (v - r)) dr, a principal value for v in (0, 1): with g(v) taken off, the integrand is
    smooth at v, and g(v) / (v - r) integrates to g(v) log(v / (1 - v))."""

    def g(r):
        return mp.sqrt(r) * poly(r, POLY[:5]) / mp.pi

    if v > 1:
        return integral(lambda r: mp.sqrt(r) / (mp.pi * (v - r)), 1.0)
    return quad(lambda r: (g(r) - g(v)) / (v - r), 0, v, 1) + float(g(v) * mp.log(v / (1 - v)))


RIEMANN = Kernel(Term(1.0, power(-0.5, at=lambda y: y)), support="r < y")
KINK = Kernel(Term(1.0, power(1, at=0.2)), support="r < y")
SQRT = Form(power(0.5, at=0))


@pytest.mark.parametrize(
    ("kernel", "options", "exact", "tol"),
    [
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y))),
            {"theta": 0.5},
            lambda v: integral(lambda r: abs(r - v) ** -0.5 * (r + v) ** -0.5, 1.0, v),
            1e-8,  # below y = 1 the end r = 1 takes -y into u: 1.1e-9, order k + 1
        ),
        (
            RIEMANN,
            {"theta": 0.5, "data": Form(power(0.5, at=0.4))},
            lambda v: integral(lambda r: (v - r) ** -0.5 * abs(r - 0.4) ** 0.5, min(v, 1.0), 0.4),
            1e-6,  # the end r = 0 takes 0.4 or y into u: 1.3e-7, order k + 1
        ),
        (builtin.hilbert(), {"theta": 0.5, "data": SQRT}, hilbert_of_sqrt, 1e-14),
        (
            RIEMANN,
            {"theta": 0.5, "data": Form(power(0.5, at=0), power(-0.6, at=1.0))},
            lambda v: integral(lambda r: (v - r) ** -0.5 * mp.sqrt(r) * abs(r - 1) ** -0.6, min(v, 1.0)),
            1e-11,  # at y = 1.025, where the result is 6.1: 3.6e-13, not falling with h
        ),
        (KINK, {"data": SQRT}, lambda v: integral(lambda r: abs(r - 0.2) * mp.sqrt(r), v, 0.2), 1e-14),
        (
            Kernel(Term(1.0, power(1, at=0.75)), support="r < y"),
            {"data": SQRT},
            lambda v: integral(lambda r: abs(r - 0.75) * mp.sqrt(r), v, 0.75),
            1e-14,
        ),
        (
            builtin.running_integral(),
            {"data": Form(power(0.5, at=0.2))},
            lambda v: integral(lambda r: abs(r - 0.2) ** 0.5, v, 0.2),
            1e-14,
        ),
        (KINK, {}, lambda v: integral(lambda r: abs(r - 0.2), v, 0.2), 1e-14),
        (
            builtin.riemann_liouville(0.5),
            {"data": Form(power(0.5, at=0.2))},
            lambda v: integral(lambda r: (v - r) ** -0.5 * abs(r - 0.2) ** 0.5 / mp.gamma(0.5), v, 0.2),
            1e-14,
        ),
    ],
    ids=[
        "two-sided-outside",
        "past-the-end-outside",
        "principal-value-past-the-end",
        "past-the-end-onto-a-data-point",
        "kink-in-a-data-stencil",
        "kink-in-a-range-end-stencil",
        "point-in-a-grid-end-stencil",
        "kink-in-a-grid-end-stencil",
        "point-in-a-grid-end-stencil-after-a-site",
    ],
)
def test_range_ends_guard_the_points_beyond_them(kernel, options, exact, tol):
    """A range end with points outside the range beyond it takes its site first and holds them, and the later sites,
    cut there, hold them too; a kink within a stencil makes its range end such a guard (spec 9.1)."""
    got = apply(planned(kernel, GRID, **options), poly(GRID.r, POLY[:5]))
    y = GRID.shifted(options.get("theta", 0.0)).r
    assert max(abs(got[i] - exact(v)) for i, v in enumerate(y)) < tol


def test_result_form_scales_the_rows():
    kernel = Kernel(Term(1.0), support="r < y")
    grid = grids.Uniform(h=0.05, n=21, start=0.025)
    plain = apply(planned(kernel, grid), poly(grid.r))
    scaled = apply(planned(kernel, grid, result=Form(power(-2, at=0))), poly(grid.r))
    assert np.allclose(scaled, grid.r**2 * plain, rtol=1e-14, atol=0)


def test_order_0_is_the_plain_trapezoidal_sum():
    smooth = Kernel(Term(lambda y, r: np.exp(-((y - r) ** 2))))
    f = poly(GRID.r)
    expected = [np.trapezoid(np.exp(-((v - GRID.r) ** 2)) * f, GRID.r) for v in GRID.r]
    assert np.allclose(apply(Sites(smooth, GRID, order=0).rule(), f), expected, rtol=1e-14, atol=0)
    below = Kernel(Term(1.0), support="r < y")
    expected = [np.trapezoid(f[: i + 1], GRID.r[: i + 1]) for i in range(GRID.n)]
    assert np.max(np.abs(apply(Sites(below, GRID, order=0).rule(), f) - expected)) < 1e-15


@pytest.mark.usefixtures("nothing_shipped")
@pytest.mark.parametrize(
    ("kernel", "options", "kinds"),
    [
        (
            Kernel(Term(1 / math.gamma(0.5), power(-0.5, at=lambda y: y)), support="r < y"),
            {"theta": 0.5},
            {"universal", "boundary", "outside"},
        ),
        (builtin.running_integral(), {"data": Form(extra=[power(-0.5, at=0.33)])}, {"universal", "later"}),
    ],
    ids=["riemann-liouville", "extra-family"],
)
def test_needed_lists_every_moment_rule_loads(monkeypatch, tmp_path, kernel, options, kinds):
    """With the memory, the files, the shipped moments and the rows emptied, rule() computes nothing after
    prefetch(needed()): an extra family adds the absorbers' later problems and those of their rows."""
    grid = grids.Uniform(h=0.025, n=41)  # the end 0 lies up to 39.5 steps from y: rows from 32 steps on
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    sites = Sites(kernel, grid, **options)
    problems = sites.needed()
    assert {p.kind for p in problems} == kinds
    prefetch(problems)

    def fail(problem):
        raise AssertionError(f"not prefetched: {problem}")

    monkeypatch.setattr(cache, "work", fail)
    sites.rule()


@pytest.mark.usefixtures("nothing_shipped")
def test_rule_checks_value_before_it_computes_a_moment(monkeypatch, tmp_path):
    """With the memory, the files, the shipped moments and the rows emptied, terms that outgrow value fail before any
    moment is computed."""
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))

    def fail(problem):
        raise AssertionError(f"computed before the check: {problem}")

    monkeypatch.setattr(cache, "work", fail)
    with pytest.raises(ValueError, match="times value"):
        Sites(builtin.thin_disc(), grids.Log(r0=1e-6, h=1 / 4, n=112)).rule()


@pytest.mark.parametrize("order", [0, K])
@pytest.mark.parametrize(
    ("kernel", "options", "message"),
    [
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)), support="r > y"),
            {},
            (
                r"diverges at y = 0: the exponents at r = 0 add up to -1: an output_shift such as output_shift=0\.5"
                r" moves the outputs off the points, or, if the data vanish there, a declared zero such as"
                r" data=oc\.Form\(oc\.power\(1, at=0\)\) makes it converge$"
            ),
        ),
        (
            Kernel(Term(1.0, power(-0.6, at=lambda y: y))),
            {"theta": 0.5, "data": Form(power(-0.6, at=0.525))},
            r"diverges at y = 0\.525: the exponents at r = 0\.525 add up to -1\.2: .* moves the outputs off the points$",
        ),
        (
            Kernel(Term(1.0, power(-1.5, at=lambda y: y))),
            {"theta": 0.5},
            r"diverges at y = 0\.025: .* add up to -1\.5$",
        ),
        (Kernel(Term(1.0, power(-1, at=0.5))), {}, r"diverges at y = 0: the exponents at r = 0\.5 add up to -1$"),
        (
            Kernel(Term(1.0, power(-1, at=lambda y: y)), support="r > y"),
            {},
            r"diverges at y = 0: the exponents at r = 0 add up to -1$",
        ),
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: y))),
            {},
            (
                r"diverges at y = 0: the exponents at r = 0 add up to -1: the points meet at every output, so no"
                r" output_shift parts them$"
            ),
        ),
    ],
    ids=[
        "meet-at-the-end",
        "meet-at-a-data-point",
        "alone",
        "constant-point",
        "range-end-at-every-output",
        "meet-at-every-output",
    ],
)
def test_divergent_output_suggests_a_shift_and_a_zero_of_the_data_where_they_help(kernel, options, message, order):
    """A shift helps where the points that meet converge alone: kernel 13 at y = 0 as in spec 13, not a lone -3/2.
    A zero of the data helps where only points of the kernel meet, not at a data point (spec 6.5)."""
    with pytest.raises(ValueError, match=message):
        Sites(kernel, GRID, order=order, **options)


@pytest.mark.parametrize(
    ("kernel", "options", "message"),
    [
        (
            Kernel(Term(1.0, power(-0.3, at=lambda y: y))),
            {"theta": 0.5, "data": Form(power(-0.7, at=0.525))},
            r"diverges at y = 0\.525: the exponents at r = 0\.525 add up to -1: .* moves the outputs off the points$",
        ),
        (
            Kernel(Term(1.0, power(-0.3, at=lambda y: y, odd=True), power(-0.7, at=lambda y: y))),
            {},
            r"diverges at y = 0: the exponents at r = 0 add up to -1:",
        ),
    ],
    ids=["meet", "principal-value-at-an-end"],
)
def test_exponents_that_add_up_to_minus_1_within_rounding_diverge(kernel, options, message):
    """The floats -0.3 and -0.7 add up to -1 + 5.6e-17, where the exact integral is finite but near 1e17."""
    with pytest.raises(ValueError, match=message):
        Sites(kernel, GRID, **options)


def test_exponents_that_add_up_to_an_integer_within_rounding_take_its_moments():
    """The floats 0.3 and 0.7 add up to 1 - 5.6e-17: the kink of power(1), whose moments the plan shares."""

    def keys(*factors):
        return {p.key for p in Sites(Kernel(Term(1.0, *factors)), GRID).needed()}

    assert keys(power(0.3, at=lambda y: y), power(0.7, at=lambda y: y)) == keys(power(1, at=lambda y: y))


def test_earlier_stencil_gives_way_to_a_later_point():
    """Nodes of the site at 0.3 on the later site at 0.35 give way to the node past its other end (spec 9.1)."""
    kernel = Kernel(Term(1.0, power(-0.5, at=0.3), power(-0.5, at=0.35)))
    (later,) = [p for p in Sites(kernel, grids.Uniform(h=0.01, n=61), order=10).needed() if p.kind == "later"]
    assert later.earlier[0].factor.at == -5
    assert later.earlier[0].stencil == tuple(range(-5, 5))


@pytest.mark.slow
def test_two_points_five_steps_apart_are_corrected_in_order():
    """The site at 0.35 is a later site: its problem holds the factor and stencil of the site at 0.3 (spec 9.1)."""
    kernel = Kernel(Term(1.0, power(-0.5, at=0.3), power(-0.5, at=0.35)))
    grid = grids.Uniform(h=0.01, n=61)
    got = apply(planned(kernel, grid, order=10), np.exp(grid.r))
    exact = quad(lambda r: abs(r - 0.3) ** -0.5 * abs(r - 0.35) ** -0.5 * mp.exp(r), 0, 0.3, 0.35, 0.6)
    assert np.max(np.abs(got - exact)) < 1e-14


def unmappable():
    return grids.Mapped(np.sinh, np.cosh, lambda r: np.where(np.abs(r) > 5, np.nan, np.arcsinh(r)), h=0.1, n=12)


def infinite_beyond(y):
    return np.where(y > 0.5, np.inf, y)


@pytest.mark.parametrize(
    ("kernel", "grid", "kwargs", "error", "message"),
    [
        (Kernel(Term(1.0, power(-0.5, at=10.0))), unmappable(), {}, ValueError, "cannot send the point r = 10"),
        (Kernel(Term(1.0, power(-0.5, at=infinite_beyond))), GRID, {}, ValueError, "not finite at y = 0.55"),
        (
            Kernel(Term(1.0, power(-1, at=lambda y: y + 1j, odd=True))),
            GRID,
            {},
            ValueError,
            "the odd version needs a real point",
        ),
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: -y, logs=1))),
            grids.Log(r0=0.1, h=1.0, n=10),
            {},
            NotImplementedError,
            r"r = -0\.1 off the axis within reach with log factors, at y = 0\.1: a step h below 0\.573",
        ),
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: -y, odd=True))),
            grids.Log(r0=0.1, h=1.0, n=10),
            {},
            NotImplementedError,
            r"within reach with an odd sign",
        ),
        (
            Kernel(Term(1.0, power(-0.5, at=lambda y: y))),
            grids.Log(r0=0.1, h=1.0, n=10),
            {"data": Form(extra=[power(0.5, at=-0.05)])},
            NotImplementedError,
            r"within reach for a family",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"data": Form(extra=[power(0.5, at=0.5 + 0.1j)])},
            NotImplementedError,
            "extra families need real points",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"data": Form(extra=[power(-0.5, at=0.5, odd=True)])},
            NotImplementedError,
            r"extra families have no odd version: .* so power\(-1\.5, at=0\.5\) declares it",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"data": Form(extra=[power(2, at=0.5)])},
            ValueError,
            "the extra family with exponent 2 at r = 0.5 is a polynomial in r",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"data": Form(extra=[power(0.5, at=0.05 * m + 0.01) for m in range(MAX_FAMILIES + 1)])},
            ValueError,
            "a data form takes at most",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"result": Form(extra=[power(0.5, at=0.05 * m + 0.01) for m in range(MAX_FAMILIES + 1)])},
            ValueError,
            "a result form takes at most 8 extra families, got 9",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"data": Form(extra=[power(-1.5, at=0.33)])},
            ValueError,
            r"the exponents at r = 0\.33 add up to -1\.5 with an extra family of the data",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"order": 10, "data": Form(extra=[power(-0.5, at=0.5)])},
            ValueError,
            r"the absorber at r = 0\.5 \(y = 0\) takes extra families, whose weights need 21 nodes",
        ),
        (
            Kernel(Term(1.0)),
            GRID,
            {"data": Form(*(power(0.5, at=0.05 * m, logs=10) for m in (1, 2, 3)))},
            ValueError,
            r"the site at r = 0\.15 \(y = 0\) holds points with \(10, 10, 10\) log factors, whose weights take 1331 sets",
        ),
    ],
    ids=[
        "unmappable",
        "not-finite",
        "odd-complex",
        "real-sent-off-the-axis-log",
        "real-sent-off-the-axis-odd",
        "real-sent-off-the-axis-family",
        "family-complex",
        "family-odd",
        "family-polynomial",
        "family-count",
        "result-family-count",
        "family-diverges",
        "family-too-few-nodes",
        "log-sets-of-a-site",
    ],
)
def test_planner_rejects(kernel, grid, kwargs, error, message):
    with pytest.raises(error, match=message):
        Sites(kernel, grid, **kwargs)


def test_a_data_point_that_the_map_sends_off_the_axis_is_held_within_reach():
    """A data factor at r = -0.05 on a Log grid lies pi / h off the axis in t: W holds it, closer than u would."""
    grid = grids.Log(r0=0.1, h=1.0, n=9)
    kernel, form = Kernel(Term(1.0, power(-0.5, at=lambda y: y))), Form(power(-0.5, at=-0.05))
    sites = Sites(kernel, grid, order=6, data=form)
    assert any(kind == SHAPED for g in sites.groups.values() for _, kind in g.held)
    got = apply(planned(kernel, grid, order=6, data=form), np.ones(9))
    want = [quad(lambda r, v=v: 1 / mp.sqrt((r + 0.05) * abs(r - v)), grid.r[0], v, grid.r[-1]) for v in grid.r]
    assert np.max(np.abs(got / np.array(want) - 1)) < 5e-4


def lorentzian_square(r):
    return 1 / (1 + r**2) ** 2


def lorentzian_square_kk(y, a, b):
    """The principal value of (2 / pi) r f(r) / (r^2 - y^2) from a to b for f = (1 + r^2)^-2, in s = log r."""
    f, lo, at, hi = lorentzian_square, mp.log(a), mp.log(y), mp.log(b)
    pole = mp.quad(lambda s: (f(mp.exp(s)) - f(y)) * mp.exp(s) / (mp.exp(s) - y), [lo, at, hi])
    mirror = mp.quad(lambda s: f(mp.exp(s)) * mp.exp(s) / (mp.exp(s) + y), [lo, at, hi])
    return (pole + f(y) * mp.log((b - y) / (y - a)) + mirror) / mp.pi


def first_third(kernel, grid, f, theta, **options):
    sites = Sites(kernel, grid, order=6, theta=theta, **options)
    prefetch(sites.needed())
    first = sites.y.size // 3
    return sites, sites.y[:first], apply(sites.rule(), f(grid.r))[:first]


def doubleexp_start(kernel, h, n, f, theta, **options):
    return first_third(kernel, grids.DoubleExp(r0=0.5, h=h, n=n), f, theta, **options)


def kramers_kronig_errors(sites, y, got):
    with mp.workdps(30):
        a, b = mp.mpf(sites.grid.r[0]), mp.mpf(sites.grid.r[-1])
        want = np.array([float(lorentzian_square_kk(mp.mpf(v), a, b)) for v in y])
    return np.abs(got / want - 1)


def test_kramers_kronig_near_the_doubleexp_start():
    errors = kramers_kronig_errors(*doubleexp_start(builtin.kramers_kronig(), 1 / 16, 90, lorentzian_square, 0.5))
    assert np.max(errors) < 1e-9


def test_kramers_kronig_near_the_log_start():
    grid = grids.Log(r0=1e-3, h=1 / 4, n=80)
    errors = kramers_kronig_errors(*first_third(builtin.kramers_kronig(), grid, lorentzian_square, 0.5))
    assert errors[0] < 1e-9


def test_abel_near_the_doubleexp_start():
    sites, y, got = doubleexp_start(builtin.abel(), 1 / 16, 208, lorentzian_square, 0.5)
    b = sites.grid.r[-1]
    want = [
        2 * quad(lambda s, v=v: lorentzian_square(mp.sqrt(v * v + s * s)), 0, 1, 10, 100, math.sqrt(b * b - v * v))
        for v in y[:5]
    ]
    assert np.max(np.abs(got[:5] / np.array(want) - 1)) < 1e-12


def test_kramers_kronig_at_a_loose_eps_keeps_it():
    sites, y, got = doubleexp_start(builtin.kramers_kronig(), 1 / 16, 90, lorentzian_square, 0.5, eps=1e-8)
    assert sites.targets[0] < sites.axis_limit < sites.targets[-1]
    assert any(kind == AXIS for g in sites.groups.values() for _, kind in g.held)
    assert np.max(kramers_kronig_errors(sites, y, got)) < 1e-8


def test_a_data_factor_at_a_kernel_point_keeps_it_plain():
    grid = grids.Log(r0=1e-3, h=1 / 4, n=80)
    y = Sites(builtin.abel(), grid, order=6).y[10]
    got = apply(planned(builtin.abel(), grid, order=6, data=Form(power(0.5, at=y))), lorentzian_square(grid.r))
    want = quad(lambda r: lorentzian_square(r) * 2 * r / mp.sqrt(r + y), y, 1, 10, 100, grid.r[-1])
    assert abs(got[10] / want - 1) < 1e-8


def test_the_axis_gap_grows_with_t_on_doubleexp_grids():
    grid = grids.DoubleExp(r0=0.5, h=1 / 16, n=90)
    gaps = np.array([axis_gap(grid, t) for t in np.linspace(-8, 8, 33)])
    assert np.all(np.diff(gaps) >= 0)
    assert gaps[0] < 1
    assert abs(gaps[-1] - 32 * np.pi) < 1e-3
    assert axis_gap(grids.Log(r0=1e-3, h=1 / 4, n=80), 0.0) == pytest.approx(8 * np.pi)


def test_the_axis_limit_splits_a_doubleexp_grid():
    grid = grids.DoubleExp(r0=0.5, h=1 / 16, n=90)
    reach = end_reach(6, 1e-8)
    limit = axis_limit(grid, reach)
    assert math.isfinite(limit)
    assert axis_gap(grid, limit) == pytest.approx(reach, abs=1e-9)
    assert axis_limit(grid, end_reach(6, EPS)) == math.inf
    assert axis_limit(grids.Log(r0=1e-3, h=1 / 32, n=80), end_reach(6, EPS)) == -math.inf
    assert axis_limit(grids.Log(r0=1e-3, h=1 / 4, n=80), end_reach(6, EPS)) == math.inf


def test_the_axis_limit_takes_the_roots_within_reach_only(monkeypatch):
    grid = grids.DoubleExp(h=1 / 256, n=2000)
    reach = end_reach(6, EPS)
    want = axis_limit(grid, reach)
    reaches = []

    def recorded(f, within):
        reaches.append(within)
        return routes.axis_roots(f, within)

    monkeypatch.setattr(trapezoid, "axis_roots", recorded)
    assert math.isfinite(want)
    assert axis_limit(grid, reach) == want
    assert max(reaches) <= reach * (1 + trapezoid.BISECTION)


def test_stieltjes_near_the_doubleexp_start_converges():
    sites, y, got = doubleexp_start(builtin.stieltjes(), 1 / 16, 90, lambda r: np.exp(-(r**2)), 0.0)
    grid = sites.grid
    with mp.workdps(30):
        a, b = mp.mpf(grid.r[0]), mp.mpf(grid.r[-1])
        want = np.array([float(mp.quad(lambda r, v=v: mp.exp(-(r**2)) / (r + v), [a, v, 1, b])) for v in y[:12]])
    assert np.max(np.abs(got[:12] / want - 1)) < 1e-10


def test_planning_maps_each_node_a_few_times_only():
    """The grid keeps its nodes, so the rule costs O(n) evaluations of the map, not O(n) per site."""
    mapped = [0]

    def phi(t):
        mapped[0] += np.size(t)
        return np.sinh(t)

    grid = grids.Mapped(phi, np.cosh, np.arcsinh, h=0.01, n=400)
    mapped[0] = 0
    Sites(Kernel(Term(1.0), support="r < y"), grid).rule()
    assert mapped[0] < 20 * grid.n


def sites_at(sites, i):
    """The places and terms of the sites of output i."""
    return {(s.held[0].x, s.term) for s in sites if s.output == i}


def test_range_ends_of_every_term_merge_into_one_site():
    """Kernel 4's terms meet at each grid end in one site of the kernel, whose u takes value (spec 9.1 and 10).

    Where the kink lies in the stencil of a grid end, the terms hold different points there and keep their sites.
    """
    sites = every_site(builtin.exponential(2.0), GRID)
    assert sites_at(sites, 10) == {(0, None), (10, 1), (20, None)}
    assert sites_at(sites, 2) == {(0, 0), (0, 1), (2, 1), (20, None)}


def test_data_points_of_every_term_merge_into_one_site():
    """A data point merges like a grid end; on the kink at the output it ranks with the kink, so the terms keep theirs."""
    sites = every_site(builtin.exponential(2.0), GRID, data=Form(power(0.5, at=0.0)))
    assert sites_at(sites, 2) == {(0, None), (2, 1), (20, None)}
    assert sites_at(sites, 0) == {(0, 0), (0, 1), (20, None)}


def test_range_ends_keep_a_far_data_point_in_every_term_where_one_term_keeps_it():
    """At eps = 1e-6 the grid ends lie past real reach of the data point at 30 steps. Kernel 4's kink term keeps it at
    both ends through the kink at y, so the cosh term keeps it too, and the terms merge there (spec 9.1 and 10)."""
    sites = every_site(builtin.exponential(2.0), SIXTY, eps=1e-6, data=Form(power(0.5, at=0.5)))
    assert sites_at(sites, 20) == {(0, None), (20, 1), (30, None), (60, None)}


def test_range_ends_find_the_data_points_they_keep_before_the_sites_take_their_problems(monkeypatch):
    """Kernel 4 keeps the data point at 30 steps in both terms at the grid ends. The planner finds that before any
    stencil, so each site of an output takes its problem once (spec 9.1)."""
    built, found = [], []
    check, merge = Sites.check_sets, Sites.merge
    monkeypatch.setattr(Sites, "check_sets", lambda self, i, *args: built.append(i) or check(self, i, *args))
    monkeypatch.setattr(Sites, "merge", lambda self, i, sites: found.extend([i] * len(sites)) or merge(self, i, sites))
    Sites(builtin.exponential(2.0), SIXTY, order=K, eps=1e-6, data=Form(power(0.5, at=0.5)))
    assert Counter(built) == Counter(found)


UNIFORM = grids.Uniform(h=0.05, n=40, start=-1.0)
LOG = grids.Log(r0=1e-3, h=0.1, n=40)
DATA, RESULT = Form(power(0.5, at=-3.0)), Form(power(1.0, at=-4.0))


def test_points_split_the_forms_and_phi_prime_off_the_kernel():
    """T holds scale[i] K(y, r) weights[j]: 1/R(y) in scale, h phi'(t) S(r) in the weights, as one sum as before."""
    kernel, grid = builtin.gaussian(0.3), grids.Sinh(r0=0.5, h=0.05, n=30, t0=-0.7)
    pts = Sites(kernel, grid, order=0, theta=0.25, data=DATA, result=RESULT).rule().points
    y, r = grid.map.phi(pts.targets), grid.r
    whole = kernel(y[:, None], r[None, :]) * DATA(r) * grid.map.dphi(grid.t) * grid.h / RESULT(y)[:, None]
    whole[:, pts.weights == 0] = 0.0
    assert pts.scale is not None
    assert np.allclose(pts.scale[:, None] * pts.kernel(pts.targets[:, None], grid.t[None, :]) * pts.weights, whole)
    assert pts.layout == Layout(grid.t0, grid.h, 0.25)


@pytest.mark.parametrize(
    ("kernel", "grid", "theta"),
    [
        (builtin.hilbert(), GRID, 0.5),
        (builtin.abel(), LOG, 0.25),
        (builtin.abel(), grids.Sinh(r0=0.5, h=0.05, n=30), 0.0),
    ],
    ids=["hilbert-uniform", "abel-log", "abel-sinh"],
)
def test_outputs_from_a_later_node_are_those_rows_of_the_plan(kernel, grid, theta):
    """Parity takes the outputs from the right half of a mirrored grid (spec 7): node first on, the same rows."""
    whole, part = (planned(kernel, grid, theta=theta, first=first) for first in (0, 8))
    assert np.array_equal(part.corrections.toarray(), whole.corrections.toarray()[8:])
    assert np.array_equal(Dense(part.points).matrix, Dense(whole.points).matrix[8:])


@pytest.mark.parametrize(
    ("kernel", "support"),
    [
        (builtin.abel(), "r > y"),
        (builtin.causal_exponential(0.1), "r < y"),
        (builtin.gaussian(0.2), "all"),
        (Kernel(Term(1.0, support="r > y"), Term(2.0, support="r < y")), "all"),
    ],
    ids=["abel", "causal", "gaussian", "two-pieces"],
)
def test_points_carry_the_support_that_all_terms_share(kernel, support):
    assert Sites(kernel, grids.Sinh(r0=0.5, h=0.05, n=30), order=0).rule().points.support == support


@pytest.mark.parametrize(
    ("kernel", "grid", "data"),
    [
        (builtin.gaussian(0.2), UNIFORM, DATA),
        (builtin.causal_exponential(0.1), UNIFORM, DATA),
        (builtin.riemann_liouville(0.5), UNIFORM, DATA),
        (builtin.abel(), LOG, DATA),
        (builtin.erdelyi_kober(0.7), LOG, DATA),
    ],
    ids=["gaussian", "causal", "riemann-liouville", "abel", "erdelyi-kober"],
)
def test_toeplitz_form_holds_the_same_sum(kernel, grid, data):
    pts = Sites(kernel, grid, order=0, theta=0.25, data=data, result=RESULT).rule().points
    assert pts.toeplitz is not None
    general = Dense(replace(pts, toeplitz=None)).matrix
    assert np.allclose(Dense(pts).matrix, general, rtol=1e-12, atol=0)


def test_homogeneous_core_keeps_its_digits_where_t_minus_s_is_small():
    """The Abel core e^u K(1, e^u) = 2 e^(2u) / sqrt(e^(2u) - 1), where e^u - 1 would cancel."""
    toeplitz = Sites(builtin.abel(), LOG, order=0).rule().points.toeplitz
    assert toeplitz is not None
    u = np.geomspace(1e-9, 1.0, 50)
    assert np.allclose(toeplitz.core(u), 2 * np.exp(2 * u) / np.sqrt(np.expm1(2 * u)), rtol=1e-14, atol=0)


def test_homogeneous_core_keeps_its_digits_where_the_coefficient_times_a_factor_underflows():
    """The core of erdelyi_kober(171) at e^u = 1.5 is 2 (1.5)^2 (1.25)^170 / 170!, but 1 / 170! times 0.5^170 underflows."""
    toeplitz = Sites(builtin.erdelyi_kober(171), grids.Log(r0=0.5, h=0.1, n=20), order=0).rule().points.toeplitz
    assert toeplitz is not None
    exact = 2 * 1.5**2 * 1.25**170 / math.factorial(170)
    assert toeplitz.core(np.array([math.log(1.5)]))[0] == pytest.approx(exact, rel=1e-13, abs=0)


def test_end_corrections_keep_their_digits_where_the_coefficient_times_a_factor_underflows():
    """Near r = 1, 1e-300 times (1 + r)^-60 lies below the normal floats, before (2 + r)^130 lifts it again."""
    grid = grids.Uniform(h=1 / 64, n=65)
    f = np.exp(-(grid.r**2))
    g = [apply(planned(Kernel(Term(c, power(-60, at=-1.0), power(130, at=-2.0))), grid), f) for c in (1e-300, 1.0)]
    assert np.allclose(g[0] / 1e-300, g[1], rtol=1e-13, atol=0)


@pytest.mark.parametrize(
    ("factors", "h"),
    [
        (((-70, -1.0), (150, -2.0)), 2.0**-12),  # a far factor overflows, and so do the weights
        (((110.5, -32.0),), 2.0**-10),  # the weights overflow, h^111.5 underflows
        (((-200.5, -16.0),), 2.0**-14),  # the weights underflow, h^-199.5 overflows
        (((25.5, -(2.0**-23)),), 2.0**-40),  # h^26.5 is subnormal
        (((-27.5, -(2.0**-23)),), 2.0**-40),  # h^-26.5 overflows
    ],
)
def test_end_corrections_keep_their_digits_where_the_weights_or_powers_of_h_leave_the_floats(factors, h):
    """The weights and h^(1 + p) leave the floats, but their product, about the kernel, does not."""
    grid = grids.Uniform(h=h, n=65)
    kernel = Kernel(Term(1.0, *(power(a, at=s) for a, s in factors)))
    exact = quad(lambda r: mp.fprod(abs(r - s) ** a for a, s in factors) * mp.exp(-(r**2)), 0, grid.r[-1])
    g = apply(planned(kernel, grid), np.exp(-(grid.r**2)))
    assert np.allclose(g, exact, rtol=1e-12, atol=0)


def test_end_corrections_keep_their_digits_where_their_solved_weights_leave_the_floats():
    """The range ends hold y of |r - y|^250.5, whose weights pass 10^308 from 17 steps on, while h^251.5 underflows."""
    grid = grids.Uniform(h=1 / 32, n=33)
    g = apply(planned(Kernel(Term(1.0, power(250.5, at=lambda y: y))), grid), np.ones(grid.n))
    assert np.allclose(g, (grid.r**251.5 + (1 - grid.r) ** 251.5) / 251.5, rtol=1e-12, atol=0)


def multipole_of_gaussian(l, y, top):  # noqa: E741
    """int_0^top r_<^l / r_>^(l + 1) e^(-r^2) dr
    = (gamma((l + 1) / 2, y^2) / y^(l + 1) + y^l Gamma(-l / 2, y^2, top^2)) / 2."""
    with mp.workdps(30):
        y, top = mp.mpf(y), mp.mpf(top)
        return float((mp.gammainc((l + 1) / 2, 0, y**2) / y ** (l + 1) + y**l * mp.gammainc(-l / 2, y**2, top**2)) / 2)


@pytest.mark.parametrize(
    ("kernel", "grid", "data", "exact"),
    [
        (
            builtin.multipole(40),
            grids.Atomic(r0=1.0, h=0.075 / 40, n=40),
            lambda r: np.exp(-(r**2)),
            partial(multipole_of_gaussian, 40),
        ),
        (
            Kernel(Term(1.0, power(19, at=lambda y: y)), support="r < y"),
            grids.Uniform(h=0.01, n=21),
            np.ones_like,
            lambda y, _: y**20 / 20,
        ),
    ],
)
def test_short_ranges_keep_their_digits_where_a_range_end_and_a_large_exponent_take_the_same_nodes(
    kernel,
    grid,
    data,
    exact,
):
    """r^40 at r = 0 and (y - r)^19 at r = y: within ten steps of the other range end, the weights of both sites on
    the same nodes are each far larger than their sum."""
    g = apply(planned(kernel, grid, order=10), data(grid.r))
    assert np.allclose(g[1:11], [exact(y, grid.r[-1]) for y in grid.r[1:11]], rtol=1e-13, atol=0)


@pytest.mark.parametrize("order", [2, 4, 6])
@pytest.mark.parametrize(
    ("kernel", "grid", "data", "exact", "rtol"),
    [
        (
            builtin.multipole(40),
            grids.Atomic(r0=1.0, h=0.075 / 40, n=40),
            lambda r: np.exp(-(r**2)),
            partial(multipole_of_gaussian, 40),
            {2: 1e-4, 4: 2e-8, 6: 1e-11},
        ),
        (
            Kernel(Term(1.0, power(100, at=lambda y: y)), support="r < y"),
            grids.Uniform(h=0.01, n=21),
            np.ones_like,
            lambda y, _: y**101 / 101,
            {2: 1e-13, 4: 1e-13, 6: 1e-13},
        ),
    ],
)
def test_short_ranges_keep_their_digits_where_a_large_exponent_lies_a_few_steps_from_the_range_end(  # noqa: PLR0913
    kernel,
    grid,
    data,
    exact,
    rtol,
    *,
    order,
):
    """r^40 at r = 0 and (y - r)^100 at r = y, a few steps from the other range end, on other nodes: apart, the
    weights of the two sites and their errors are far larger than their sum."""
    g = apply(planned(kernel, grid, order=order), data(grid.r))
    assert np.allclose(g[1:11], [exact(y, grid.r[-1]) for y in grid.r[1:11]], rtol=rtol[order], atol=0)


@pytest.mark.parametrize("order", [2, 4, 6])
def test_short_ranges_keep_their_digits_where_the_large_exponent_holds_a_point_that_the_range_end_leaves(order):
    """r (r - y)^29.5 on r > y a few steps below the grid end: the site of y holds the zero at 0, which the end
    leaves in u, as erdelyi_kober's sites hold 0 and -y."""
    grid = grids.Uniform(h=0.01, n=21)
    kernel = Kernel(Term(1.0, power(1, at=0), power(29.5, at=lambda y: y)), support="r > y")
    g = apply(planned(kernel, grid, order=order), np.ones(grid.n))
    top = mp.mpf(grid.r[-1])
    exact = [(top - y) ** 31.5 / 31.5 + y * (top - y) ** 30.5 / 30.5 for y in map(mp.mpf, grid.r[10:20])]
    assert np.allclose(g[10:20], np.array(exact, dtype=float), rtol=1e-13, atol=0)


def peak(size):
    return Term(lambda y, r: size * np.exp(-((r - y) ** 2) - (r - 32) ** 2))


@pytest.mark.parametrize(
    "kernel",
    [
        Kernel(Term(1.7e308, power(-0.5, at=lambda y: y))),
        Kernel(Term(1.0, power(-0.5, at=lambda y: y)), peak(1.7e308)),
        Kernel(Term(1.0, power(-0.5, at=lambda y: y)), peak(3e307), peak(3e307)),
    ],
)
def test_plans_refuse_a_kernel_that_overflows_with_its_weights(kernel):
    """1.7e308 overflows times the weights at y and times h = 4 in the plain rule at r = y = 32, two terms of 3e307 in
    their sum there."""
    with pytest.raises(ValueError, match=r"times its weights overflows at y = .*: scale the kernel into the range"):
        planned(kernel, grids.Uniform(h=4.0, n=17))


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("slope", [1e307, 1e308])
def test_a_point_past_the_floats_in_steps_is_far(slope):
    """At 1e307 y the position of the point in steps times the lattice of the shift overflows, at 1e308 y the position
    itself. The factor is smooth on the grid, with the integral 2 |s|^-1/2."""
    grid = grids.Uniform(h=0.1, n=21, start=-1.0)
    plan = planned(Kernel(Term(1.0, power(-0.5, at=lambda y: slope * y + 0.5))), grid, theta=0.5)
    s = slope * (grid.r + 0.05) + 0.5
    assert np.allclose(apply(plan, np.ones(grid.n)), 2 / np.sqrt(np.abs(s)), rtol=1e-14, atol=0)


def test_homogeneous_core_takes_value():
    """With value, the core is e^u value(1, e^u) = e^u (1 / e^u)^2 = e^(-u); the term 1 would give e^u."""
    kernel = Kernel(Term(1.0), value=lambda y, r: (y / r) ** 2, homogeneous=0)
    toeplitz = Sites(kernel, LOG, order=0).rule().points.toeplitz
    assert toeplitz is not None
    u = np.linspace(-1.0, 1.0, 21)
    assert np.allclose(toeplitz.core(u), np.exp(-u), rtol=1e-14, atol=0)


@pytest.mark.parametrize(
    ("kernel", "grid"),
    [
        (builtin.abel(), grids.Sinh(r0=0.5, h=0.05, n=30)),
        (builtin.gaussian(0.2), LOG),
        (builtin.abel(), grids.Uniform(h=0.05, n=40)),
        (Kernel(Term(lambda _, r: r**300.0), homogeneous=300), grids.Log(r0=1e-6, h=0.02, n=50)),
        (Kernel(Term(1.0, power(-0.5, at=0.5)), difference=True), UNIFORM),
    ],
    ids=["sinh-grid", "not-homogeneous", "not-difference", "left-underflows", "point-not-moving-with-y"],
)
def test_no_toeplitz_form_where_the_terms_are_no_function_of_t_minus_s(kernel, grid):
    assert Sites(kernel, grid, order=0).rule().points.toeplitz is None


@pytest.mark.parametrize(
    ("kernel", "grid", "offsets"),
    [
        (builtin.gaussian(0.2), UNIFORM, ()),
        (builtin.causal_exponential(0.1), UNIFORM, (0,)),
        (builtin.riemann_liouville(0.5), UNIFORM, (0, 0)),
        (builtin.abel(), LOG, (0, 1j * math.pi, 0)),
    ],
    ids=["gaussian", "causal", "riemann-liouville", "abel"],
)
def test_toeplitz_offsets_are_where_the_kernel_is_not_smooth(kernel, grid, offsets):
    """The point at 0 of the Abel kernel lies at t = -inf on a log grid, so it is no curve."""
    toeplitz = Sites(kernel, grid, order=0).rule().points.toeplitz
    assert toeplitz is not None
    assert len(toeplitz.offsets) == len(offsets)
    assert np.allclose(toeplitz.offsets, offsets, rtol=0, atol=1e-12)


def test_curves_are_the_points_in_t_of_the_factors_that_are_not_polynomials():
    kernel = Kernel(
        Term(2.0, power(1, at=0), power(-0.5, at=lambda y: y), power(-0.5, at=lambda y: -y)),
        Term(1.0, power(2, at=lambda y: y), power(3, at=0.5, odd=True)),
        support="r > y",
    )
    grid = grids.Sinh(r0=0.5, h=0.05, n=30)
    pts = Sites(kernel, grid, order=0).rule().points
    s = pts.targets
    assert np.allclose(np.array([c(s) for c in pts.curves]), np.array([0 * s, s, -s, s]), rtol=0, atol=1e-12)


def test_the_planner_holds_its_sites_in_arrays():
    """Abel's kernel at order 6 on a Sinh grid: about 0.7 kB per output, where Python objects took 8.2 kB (spec 10)."""
    grid = grids.Sinh(r0=0.01, h=8 / 1000, n=1000)
    Sites(builtin.abel(), grid, order=K)  # the caches of the planner fill
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        sites = Sites(builtin.abel(), grid, order=K)
        gc.collect()
        held = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert held / len(sites.y) < 1000


def test_the_sites_of_a_family_with_rows_take_their_weights_at_once(monkeypatch):
    """On a Log grid the far grid end of each output beyond 31 steps holds the point y: one family, whose weights
    rule() interpolates from the rows in double for all its sites in one call (spec 9.3 and 10). Without -y, which
    range ends hold within end reach, and at a step whose other roots of phi(t) = y lie beyond it (M9e)."""
    calls = []
    batch = tables.batch

    def counted(problem, gaps, stencil, k):
        calls.append(len(gaps))
        return batch(problem, gaps, stencil, k)

    def fail(*args):
        raise AssertionError(args)

    monkeypatch.setattr(tables, "batch", counted)
    monkeypatch.setattr(tables, "interpolated", fail)
    kernel = Kernel(Term(1.0, power(-0.5, at=lambda y: y)), support="r > y")
    planned(kernel, grids.Log(r0=0.01, h=1 / 64, n=100))
    assert calls == [100 - 32]


LONE = grids.Uniform(h=1 / 100, n=101)  # each output 32 steps or more from the data point has a family of its own


@pytest.mark.parametrize(("logs", "count"), [(0, 18), (1, 19)])  # without logs, one family's rows ship
def test_a_family_of_one_site_takes_the_weights_of_its_own_problem(monkeypatch, logs, count):
    """A family of one site whose rows do not ship solves its own problem, one solve in place of 35 rows, to the
    same C (spec 9.3)."""
    data = Form(power(-0.5, at=0.5 + LONE.h / 4, logs=logs))
    sites = Sites(builtin.abel(), LONE, data=data)
    lone = [g for g in sites.groups.values() if g.direct]
    assert len(lone) == count
    assert all(len(g) == 1 and not g.rows for g in lone)
    keys = set(sites.records())
    assert all(tables.direct_key(g.problem, g.offsets, len(g.offsets)) in keys for g in lone)
    direct = sites.rule().corrections.toarray()
    monkeypatch.setattr(tables, "ships", lambda *_: True)
    with_rows = Sites(builtin.abel(), LONE, data=data)
    assert sites.classes()["per site"] - with_rows.classes()["per site"] == count
    rows = with_rows.rule().corrections.toarray()
    assert np.any(direct != rows)
    np.testing.assert_allclose(direct, rows, rtol=1e-13, atol=1e-13 * np.abs(rows).max())


def test_a_family_of_one_site_loads_the_moments_of_its_own_problem():
    sites = Sites(builtin.abel(), LONE, data=Form(power(-0.5, at=0.5 + LONE.h / 4, logs=1)))
    needed = {q.key for q in sites.needed()}
    lone = [g for g in sites.groups.values() if g.direct]
    assert all(q.key in needed for g in lone for q in map(g.problem.reduced, tables.powers(g.problem)))
    assert not any(r.key in needed for g in lone for r in tables.row_problems(g.problem))


def test_a_family_of_one_site_whose_rows_ship_keeps_them():
    sites = Sites(builtin.abel(), shipped.GRIDS["uniform"](shipped.N, shipped.STEP), order=shipped.ORDER)
    assert any(g.rows and len(g) == 1 for g in sites.groups.values())
    assert not any(g.direct for g in sites.groups.values())


def test_sites_in_chunks_of_any_size_give_the_same_rule(monkeypatch):
    """rule() takes a group of sites a chunk at a time: chunks of 7 sites give the C of whole groups (spec 10)."""
    grid = grids.Log(r0=0.01, h=1 / 16, n=100)
    whole = planned(builtin.abel(), grid).corrections
    monkeypatch.setattr(trapezoid, "CHUNK", 7)
    chunked = planned(builtin.abel(), grid).corrections
    assert np.array_equal(chunked.toarray(), whole.toarray())


def test_a_value_that_is_not_finite_is_named_at_the_first_site():
    """rule() computes the sites group by group, yet names the first site in the order of the outputs: the grid end of
    the output at 0.2, whose group comes after the group of the points y, where the output at 0.3 fails (spec 13)."""

    def coefficient(y, r):
        bad = (np.isclose(y, 0.2) & np.isclose(r, 0.0)) | (np.isclose(y, 0.3) & np.isclose(r, 0.35))
        return np.where(bad, np.inf, 1.0)

    with pytest.raises(ValueError, match=r"the kernel is not finite at y = 0\.2, r = 0, away from its declared points"):
        Sites(Kernel(Term(coefficient, power(-0.5, at=lambda y: y))), GRID, order=K).rule()


def test_a_coefficient_that_is_not_finite_at_a_declared_point_is_named_as_such():
    """The factor r at 0 declares the node r = 0, where the coefficient |r - y|^(-1/2) is infinite at y = 0."""
    kernel = Kernel(Term(lambda y, r: 1 / np.sqrt(np.abs(r - y)), power(1, at=0)), support="r > y")
    with pytest.raises(ValueError, match=r"not finite at y = 0, r = 0, because its coefficient is not finite there"):
        Sites(kernel, GRID, order=K).rule()
