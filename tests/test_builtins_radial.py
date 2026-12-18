"""The built-in kernels 16 to 20 (spec Sections 3, 6.5 and 14): formulas, references and orders on their grids."""

import math
from dataclasses import dataclass
from functools import cache, partial
from typing import TYPE_CHECKING

import mpmath as mp
import numpy as np
import pytest
from scipy.special import ellipk, spherical_in, spherical_kn

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

if TYPE_CHECKING:
    from collections.abc import Callable

Y = np.array([[0.3], [1.1], [2.0]])
R = np.array([[0.1, 0.7, 1.3, 1.6, 2.4]])
TOP = 0.8  # the grids end at r = TOP or near it
THETAS = (0.0, 0.5)
STEP_10 = 1 / 32  # at order 10 the errors reach rounding before they settle to their order: they are held to tolerances
A, B = 0.05, 2.5  # the range of the quadrature checks


@dataclass(frozen=True)
class Case:
    """A built-in with the data r^zero rest(r), the integral of K f over a range in mpmath, and per grid the steps its
    orders need: the first grid is its natural grid, and the others run in the slow job."""

    kernel: oc.Kernel
    zero: int  # the order of the data's zero at r = 0, declared on every grid but Log
    rest: Callable  # the data over r^zero, in NumPy
    reference: Callable  # of y, a and b: the integral of K f from a to b
    quadrature: Callable  # the same by mpmath quadrature, of y, a and b
    alpha: float  # the exponent of the site at y: criterion 2 predicts the order k + 1 + alpha
    steps: dict[str, dict[int, float]]  # the coarse steps for the orders 2 and 6, past the data resolution
    tolerances: dict[str, tuple[float, float]]  # of the largest errors near the ends and away at order 10 and step_10
    thetas: tuple[float, ...] = THETAS
    logs: int = 0  # log factors at y: the errors are divided by |log h|^logs (spec 14)


def sph_i(n, x):
    return mp.sqrt(mp.pi / (2 * x)) * mp.besseli(n + mp.mpf(1) / 2, x) if x else mp.mpf(n == 0)


def coefficients(n):
    """c_j = (n + j)! / (j! (n - j)! 2^j): x^(n + 1) e^x k_n(x) is the sum of c_j x^(n - j)."""
    return [mp.factorial(n + j) / (mp.factorial(j) * mp.factorial(n - j) * 2**j) for j in range(n + 1)]


def sph_k(n, x):
    """k_n(x) = sqrt(2 / (pi x)) K_(n + 1/2)(x) as its finite sum: mpmath's besselk fails near x = 2000 at n = 1000."""
    return mp.exp(-x) / x * mp.fsum(c / x**j for j, c in enumerate(coefficients(n)))


def stieltjes(y, a, b):
    """The integral of r e^-r / (y + r) from a to b."""
    if y == 0:
        return mp.exp(-a) - mp.exp(-b)
    return mp.exp(-a) - mp.exp(-b) - y * mp.exp(y) * (mp.e1(a + y) - mp.e1(b + y))


def kramers_kronig(y, a, b):
    """The principal value of the integral of (2 / pi) r^2 e^-r / (r^2 - y^2) from a to b, for a < y < b."""
    pole = mp.exp(-y) * (mp.ei(y - b) - mp.ei(y - a))
    mirror = mp.exp(y) * (mp.e1(a + y) - mp.e1(b + y))
    return (2 * (mp.exp(-a) - mp.exp(-b)) + y * (pole - mirror)) / mp.pi


def principal(g, y, a, b):
    """The principal value of the integral of g(r) / (r - y) from a to b: symmetric pairs about y, the rest plain."""
    d = min(y - a, b - y)
    pairs = mp.quad(lambda u: (g(y + u) - g(y - u)) / u, [0, d])
    return pairs + mp.quad(lambda r: g(r) / (r - y), [a, y - d]) + mp.quad(lambda r: g(r) / (r - y), [y + d, b])


def multipole(n):
    """The integral of r_<^n / r_>^(n + 1) r^(n + 2) e^-r^2 from a to b."""

    def reference(y, a, b):
        lo, hi = min(max(y, a), b), max(min(y, b), a)
        inner = mp.gammainc(n + mp.mpf(3) / 2, a**2, lo**2) / 2 / y ** (n + 1) if lo > a else 0
        outer = y**n * (mp.exp(-(hi**2)) - mp.exp(-(b**2))) / 2 if hi < b else 0
        return inner + outer

    return reference


def moments(top, beta, p, q):
    """The integrals of r^m exp(-r^2 + beta r) from p to q, for m = 0 to top."""
    g = lambda r: mp.exp(-(r**2) + beta * r)  # noqa: E731
    out = [mp.exp(beta**2 / 4) * mp.sqrt(mp.pi) / 2 * (mp.erf(q - beta / 2) - mp.erf(p - beta / 2))]
    out.append((beta * out[0] + g(p) - g(q)) / 2)
    for m in range(1, top):
        out.append((beta * out[m] + m * out[m - 1] - (q**m * g(q) - p**m * g(p))) / 2)
    return out


def screened(n, kappa):
    """The integral of (2n + 1) kappa i_n(kappa r_<) k_n(kappa r_>) r^(n + 2) e^-r^2 from a to b, by moments: i_n and
    k_n are e^(+-x) / x^(n + 1) times polynomials with the coefficients c_j."""
    c = coefficients(n)

    def reference(y, a, b):
        with mp.workdps(mp.mp.dps + 40):
            y, a, b, k = mp.mpf(y), mp.mpf(a), mp.mpf(b), mp.mpf(kappa)
            lo, hi = min(max(y, a), b), max(min(y, b), a)
            total = 0
            if lo > a:
                plus, minus = moments(n + 1, k, a, lo), moments(n + 1, -k, a, lo)
                s = mp.fsum(
                    c[j] * k ** (-1 - j) / 2 * ((-1) ** j * plus[n + 1 - j] - (-1) ** n * minus[n + 1 - j])
                    for j in range(n + 1)
                )
                total += s * sph_k(n, k * y)
            if hi < b:
                minus = moments(n + 1, -k, hi, b)
                total += mp.fsum(c[j] * k ** (-1 - j) * minus[n + 1 - j] for j in range(n + 1)) * sph_i(n, k * y)
            return (2 * n + 1) * k * total

    return reference


def disc(c, y):
    """The integral of 4r / (r + y) K(4ry / (r + y)^2) from 0 to c: the potential of a uniform disc of radius c."""
    if y <= c:
        return 4 * c * mp.ellipe((y / c) ** 2)
    m = (c / y) ** 2
    return 4 * y * (mp.ellipe(m) - (1 - m) * mp.ellipk(m))


def across(f, y, a, b):
    """The integral of f(y, d) over r = y + d from a to b, in d on each side of y, so that no node rounds onto y."""
    return mp.quad(lambda d: f(y, -d), [0, y - a]) + mp.quad(lambda d: f(y, d), [0, b - y])


def thin_disc_in_d(y, d):
    """Kernel 20 at r = y + d, with K(m) = (pi / 2) / agm(1, sqrt(1 - m)) and sqrt(1 - m) = |d| / (r + y) exactly."""
    r = y + d
    return 4 * r / (r + y) * (mp.pi / 2) / mp.agm(1, abs(d) / (r + y))


def exp_data(r):
    return np.exp(-r)


def gauss_data(r):
    return np.exp(-(r**2))


def ones(r):
    return np.ones_like(r)


def multipole_case(n, steps, tolerances):
    return Case(
        oc.kernels.multipole(n),
        n + 2,
        gauss_data,
        multipole(n),
        lambda y, a, b: mp.quad(
            lambda r: min(y, r) ** n / max(y, r) ** (n + 1) * r ** (n + 2) * mp.exp(-(r**2)),
            [a, y, b],
        ),
        0.0,
        steps,
        tolerances,
    )


def screened_case(n, kappa, steps, tolerances):
    return Case(
        oc.kernels.screened_multipole(n, kappa),
        n + 2,
        gauss_data,
        screened(n, kappa),
        lambda y, a, b: mp.quad(
            lambda r: (
                (2 * n + 1)
                * kappa
                * sph_i(n, kappa * min(y, r))
                * sph_k(n, kappa * max(y, r))
                * r ** (n + 2)
                * mp.exp(-(r**2))
            ),
            [a, y, b],
        ),
        0.0,
        steps,
        tolerances,
    )


CASES = {
    "stieltjes": Case(
        oc.kernels.stieltjes(),
        1,
        exp_data,
        stieltjes,
        lambda y, a, b: mp.quad(lambda r: r * mp.exp(-r) / (y + r), [a, b]),
        0.0,
        {
            "log": {2: 1 / 8, 6: 1 / 16},
            "atomic": {2: 1 / 8, 6: 1 / 16},
            "atomic_half": {2: 1 / 8, 6: 1 / 16},
            "doubleexp": {2: 1 / 32, 6: 1 / 32},
        },
        {"log": (1e-14, 1e-14), "atomic": (1e-14, 1e-14), "atomic_half": (1e-14, 1e-14), "doubleexp": (1e-13, 1e-14)},
    ),
    "kramers_kronig": Case(
        oc.kernels.kramers_kronig(),
        1,
        exp_data,
        kramers_kronig,
        lambda y, a, b: principal(lambda r: 2 / mp.pi * r**2 * mp.exp(-r) / (r + y), y, a, b),
        -1.0,
        {
            "log": {2: 1 / 8, 6: 1 / 13},
            "uniform": {2: 1 / 8, 6: 1 / 8},
            "sinh": {2: 1 / 8, 6: 1 / 8},
            "sinh_half": {2: 1 / 8, 6: 1 / 16},
            "doubleexp": {2: 1 / 32, 6: 1 / 16},
        },
        {
            "log": (1e-13, 1e-14),
            "uniform": (1e-14, 1e-14),
            "sinh": (1e-13, 1e-13),
            "sinh_half": (1e-12, 1e-13),
            "doubleexp": (1e-12, 1e-13),
        },
        thetas=(0.5,),  # at output_shift = 0 an output lies on a grid end, where the principal value has one side
    ),
    "multipole-0": multipole_case(
        0,
        {
            "log": {2: 1 / 16, 6: 1 / 32},
            "atomic": {2: 1 / 16, 6: 1 / 32},
            "atomic_half": {2: 1 / 8, 6: 1 / 32},
            "doubleexp": {2: 1 / 32, 6: 1 / 32},
        },
        {"log": (1e-11, 1e-12), "atomic": (1e-11, 1e-11), "atomic_half": (1e-11, 1e-11), "doubleexp": (1e-12, 1e-14)},
    ),
    "multipole-2": multipole_case(
        2,
        {
            "log": {2: 1 / 8, 6: 1 / 32},
            "atomic": {2: 1 / 8, 6: 1 / 32},
            "atomic_half": {2: 1 / 8, 6: 1 / 32},
            "doubleexp": {2: 1 / 32, 6: 1 / 32},
        },
        {"log": (1e-10, 1e-11), "atomic": (1e-10, 1e-11), "atomic_half": (1e-10, 1e-11), "doubleexp": (1e-11, 1e-11)},
    ),
    "multipole-4": multipole_case(
        4,
        {"atomic": {2: 1 / 16, 6: 1 / 32}, "atomic_half": {2: 1 / 16, 6: 1 / 32}},
        {"atomic": (1e-9, 1e-11), "atomic_half": (1e-9, 1e-10)},
    ),
    "screened-0": screened_case(
        0,
        3.0,
        {
            "atomic": {2: 1 / 8, 6: 1 / 32},
            "log": {2: 1 / 8, 6: 1 / 32},
            "atomic_half": {2: 1 / 8, 6: 1 / 16},
            "doubleexp": {2: 1 / 32, 6: 1 / 32},
        },
        {"atomic": (1e-11, 1e-12), "log": (1e-11, 1e-12), "atomic_half": (1e-11, 1e-12), "doubleexp": (1e-12, 1e-13)},
    ),
    "screened-1": screened_case(
        1,
        1.0,
        {
            "atomic": {2: 1 / 8, 6: 1 / 32},
            "log": {2: 1 / 8, 6: 1 / 16},
            "atomic_half": {2: 1 / 8, 6: 1 / 16},
            "doubleexp": {2: 1 / 32, 6: 1 / 32},
        },
        {"atomic": (1e-10, 1e-11), "log": (1e-10, 1e-12), "atomic_half": (1e-10, 1e-11), "doubleexp": (1e-12, 1e-13)},
    ),
    "thin_disc": Case(
        oc.kernels.thin_disc(),
        0,
        ones,
        lambda y, a, b: disc(b, y) - disc(a, y),
        lambda y, a, b: across(thin_disc_in_d, y, a, b),
        0.0,
        {"log": {2: 1 / 8, 6: 1 / 8}, "doubleexp": {2: 1 / 32, 6: 1 / 32}},
        {"log": (1e-14, 1e-14), "doubleexp": (1e-14, 1e-14)},
        logs=1,
    ),
}


def log_grid(h):
    """The Log grid that ends at r = TOP and spans 8 in t."""
    return oc.grids.Log(r0=TOP * math.exp(-8), h=h, n=round(8 / h) + 1)


def atomic_grid(h, t0=0.0):
    """The Atomic grid with r0 = 0.01 from r = 0, or half a step from it, to about TOP: 4.375 in t."""
    return oc.grids.Atomic(r0=0.01, h=h, n=round(4.375 / h) + 1, t0=t0)


def uniform_grid(h):
    """The Uniform grid from r = 0 to 2."""
    return oc.grids.Uniform(h=h, n=round(2 / h) + 1)


def sinh_grid(h, t0=0.0):
    """The Sinh grid with r0 = 0.1 from r = 0, or half a step from it, to about 1: 3 in t."""
    return oc.grids.Sinh(r0=0.1, h=h, n=round(3 / h) + 1, t0=t0)


def doubleexp_grid(h):
    """The DoubleExp grid that ends at r = TOP and spans 3 in t, from r near 1e-7."""
    n = round(3 / h) + 1
    t1 = float(oc.grids.double_exponential(1.0).inverse(np.array(TOP)))
    return oc.grids.DoubleExp(r0=1.0, h=h, n=n, t0=t1 - (n - 1) * h)


GRIDS = {  # and the distance in t that counts as near an end
    "log": (log_grid, 1.0),
    "atomic": (atomic_grid, 0.5),
    "atomic_half": (lambda h: atomic_grid(h, h / 2), 0.5),
    "uniform": (uniform_grid, 0.5),
    "sinh": (sinh_grid, 0.5),
    "sinh_half": (lambda h: sinh_grid(h, h / 2), 0.5),
    "doubleexp": (doubleexp_grid, 0.5),
}


def declared(case, grid):
    """The data's zero at r = 0 as a form on the grids that start at r = 0 or half a step from it, and no form on Log
    or DoubleExp."""
    return oc.Form(oc.power(case.zero, at=0)) if grid not in {"log", "doubleexp"} and case.zero else None


def runs():
    """Each case on each grid it supports at each output shift it takes: its natural grid in the fast job, the others in
    the slow job. The data vanish like r^(l + 2) at r = 0, where the steps in log r of DoubleExp grids grow wide past
    the multipole warnings, which hold for data that do not."""
    out = []
    for grid in GRIDS:
        for natural in (True, False):
            for name, case in CASES.items():
                if grid in case.steps and (next(iter(case.steps)) == grid) == natural:
                    marks = [] if natural else [pytest.mark.slow]
                    if grid == "doubleexp":
                        marks.append(pytest.mark.filterwarnings("ignore:.*needs steps in log r"))
                    out += [
                        pytest.param(name, (grid, natural), theta, marks=marks, id=f"{name}-{grid}-{theta}")
                        for theta in case.thetas
                    ]
    return out


@pytest.fixture(scope="module")
def grid(request):
    """The name of a grid, from the grid and whether it is natural to the case."""
    return request.param[0]


@cache
def prefetched(name, grid):
    """The moments of the plans of a case on a grid, computed in parallel per case, so that no first row waits for all
    the cases."""
    case, (make, _) = CASES[name], GRIDS[grid]
    plans = [(k, s) for k, h in case.steps[grid].items() for s in (h, h / 2)] + [(10, step_10(case, grid))]
    prefetch(
        [
            p
            for k, h in plans
            for theta in case.thetas
            for p in Sites(case.kernel, make(h), order=k, theta=theta, data=declared(case, grid)).needed()
        ],
    )


def order(coarse, fine):
    return math.log2(coarse / fine)


def step_10(case, grid):
    """The step of the order-10 test: STEP_10, and on DoubleExp grids the fine step of the order-6 test."""
    return case.steps[grid][6] / 2 if grid == "doubleexp" else STEP_10


@pytest.mark.parametrize(
    ("kernel", "formula", "q"),
    [
        (oc.kernels.stieltjes(), lambda y, r: 1 / (y + r), -1),
        (oc.kernels.kramers_kronig(), lambda y, r: 2 / math.pi * r / (r**2 - y**2), -1),
        (oc.kernels.multipole(0), lambda y, r: 1 / np.maximum(y, r), -1),
        (oc.kernels.multipole(3), lambda y, r: np.minimum(y, r) ** 3 / np.maximum(y, r) ** 4, -1),
        (
            oc.kernels.screened_multipole(0, 2.0),
            lambda y, r: (
                2 * spherical_in(0, 2 * np.minimum(y, r)) * spherical_kn(0, 2 * np.maximum(y, r)) * 2 / math.pi
            ),
            None,
        ),
        (
            oc.kernels.screened_multipole(3, 0.5),
            lambda y, r: (
                3.5 * spherical_in(3, np.minimum(y, r) / 2) * spherical_kn(3, np.maximum(y, r) / 2) * 2 / math.pi
            ),
            None,
        ),
        (oc.kernels.thin_disc(), lambda y, r: 4 * r / (r + y) * ellipk(4 * r * y / (r + y) ** 2), 0),
    ],
    ids=["stieltjes", "kramers_kronig", "multipole-0", "multipole-3", "screened-0", "screened-3", "thin_disc"],
)
def test_builtins_are_their_formulas(kernel, formula, q):
    """kernel() gives value where the built-in has one, and by_terms the sum of the terms, which the sites use. k_l(x)
    is sqrt(2 / (pi x)) K_(l + 1/2)(x), which is 2 / pi times scipy's spherical_kn (spec 6.5)."""
    assert np.allclose(kernel(Y, R), formula(Y, R), rtol=1e-14, atol=0)
    assert np.allclose(kernel.by_terms(Y, R), formula(Y, R), rtol=1e-14, atol=0)
    assert kernel.homogeneous == q
    kernel.check_flags(np.linspace(0.05, 2.0, 9), np.linspace(0.02, 2.5, 11))


@pytest.mark.parametrize(
    ("kernel", "formula"),
    [
        (oc.kernels.multipole(3), lambda y, r: np.minimum(y, r) ** 3 / np.maximum(y, r) ** 4),
        (
            oc.kernels.screened_multipole(3, 0.5),
            lambda y, r: (
                3.5 * spherical_in(3, np.minimum(y, r) / 2) * spherical_kn(3, np.maximum(y, r) / 2) * 2 / math.pi
            ),
        ),
    ],
    ids=["multipole-3", "screened-3"],
)
def test_multipoles_keep_their_formulas_at_r_below_0(kernel, formula):
    """Parity takes the kernel at r < 0, where r_< is r: an odd l gives an odd power r^l there (spec 7)."""
    assert np.allclose(kernel(Y, -R), formula(Y, -R), rtol=1e-14, atol=0)
    assert np.allclose(kernel.by_terms(Y, -R), formula(Y, -R), rtol=1e-14, atol=0)


@pytest.mark.parametrize("grid", ["log", "uniform"])
def test_kramers_kronig_points_to_output_shift_at_the_grid_ends(grid):
    """At output_shift = 0 the first or last output lies on a grid end, where its principal value has one side."""
    case, (make, _) = CASES["kramers_kronig"], GRIDS[grid]
    with pytest.raises(ValueError, match="a principal value needs both sides of its point, and an output_shift such"):
        oc.Conv(case.kernel, make(1 / 8), order=6, data=declared(case, grid))


@pytest.mark.parametrize("name", ["stieltjes", "multipole-0", "screened-0"])
def test_point_at_r_0_points_to_output_shift_and_the_zero_at_y_0(name):
    """From r = 0 at output_shift = 0, the kernel's point at r = 0 diverges alone at y = 0 where the data's zero is
    undeclared: the other shift leaves it out of the summed range, and the zero makes it converge (spec 13)."""
    with pytest.raises(
        ValueError,
        match=(
            r"diverges at y = 0: the exponents at r = 0 add up to -1: an output_shift such as output_shift=0\.5 moves"
            r" the outputs off the points, or, if the data vanish there, a declared zero such as"
            r" data=oc\.Form\(oc\.power\(1, at=0\)\) makes it converge$"
        ),
    ):
        oc.Conv(CASES[name].kernel, atomic_grid(1 / 8), order=6)


@pytest.mark.parametrize(
    ("make", "value", "message"),
    [
        (oc.kernels.multipole, -1, "l must be an integer from 0 to 1,000, got -1"),
        (oc.kernels.multipole, 1.5, "l must be an integer from 0 to 1,000, got 1.5"),
        (oc.kernels.multipole, True, "l must be an integer from 0 to 1,000, got True"),
        (oc.kernels.multipole, 1001, "l must be an integer from 0 to 1,000, got 1001"),
        (partial(oc.kernels.screened_multipole, kappa=1.0), -1, "l must be an integer from 0 to 1,000, got -1"),
        (partial(oc.kernels.screened_multipole, kappa=1.0), 1001, "l must be an integer from 0 to 1,000, got 1001"),
        (partial(oc.kernels.screened_multipole, 0), 0.0, "kappa must be a positive finite number, got 0.0"),
        (partial(oc.kernels.screened_multipole, 0), -1.0, "kappa must be a positive finite number, got -1.0"),
        (partial(oc.kernels.screened_multipole, 0), np.inf, "kappa must be a positive finite number, got inf"),
    ],
)
def test_builtins_reject(make, value, message):
    with pytest.raises(ValueError, match=message):
        make(value)


@pytest.mark.parametrize("l", [0, 1, 1000])
def test_multipole_declares_its_powers_at_0(l):  # noqa: E741
    """The zero r^l of the piece for r < y, odd for odd l, and the pole r^-(l + 1) of the piece for r > y, up to
    l = 1000 (spec 6.5)."""
    inner, outer = oc.kernels.multipole(l).terms
    assert [f for f in inner.factors if f.at == 0] == ([oc.power(l, at=0, odd=l % 2 == 1)] if l else [])
    assert [f for f in outer.factors if f.at == 0] == [oc.power(-(l + 1), at=0)]


@pytest.mark.parametrize(("l", "kappa"), [(0, 2000.0), (3, 2000.0), (1000, 2000.0), (1000, 600.0)])
def test_screened_multipole_keeps_its_digits_where_the_bessels_overflow(l, kappa):  # noqa: E741
    """i_l(kappa r) alone overflows past kappa r = 710: the kernel and its pieces meet the Bessel functions in logs. At
    l = 1000 and kappa = 600 the log of i_l comes from its series, which holds up to kappa r = l + 1/2."""
    y, r = np.array([[0.9], [1.0]]), np.array([[0.85, 0.95, 1.05, 1.1]])
    kernel = oc.kernels.screened_multipole(l, kappa)
    with mp.workdps(40):
        k = mp.mpf(kappa)  # so that the Bessel functions get mpf arguments
        exact = [
            [float((2 * l + 1) * k * sph_i(l, k * min(v, x)) * sph_k(l, k * max(v, x))) for x in r[0]] for v in y[:, 0]
        ]
    assert np.allclose(kernel(y, r), exact, rtol=1e-11, atol=0)
    assert np.allclose(kernel.by_terms(y, r), exact, rtol=1e-11, atol=0)


@pytest.mark.parametrize(("y", "r"), [(1.0, 1e16), (1e16, 1.0)])
def test_thin_disc_stays_finite_where_its_modulus_rounds_to_1(y, r):
    """At r / y = 1e+-16 the parameter ((r - y) / (r + y))^2 of the log's coefficient rounds to 1, where K is infinite.
    The terms take K(1 - p) with p = 4ry / (r + y)^2 computed apart, so they stay finite and add up to the kernel."""
    kernel = oc.kernels.thin_disc()
    with mp.workdps(40):
        exact = float(4 * r / (r + y) * mp.ellipk(4 * mp.mpf(r) * y / (mp.mpf(r) + y) ** 2))
    assert abs(kernel(y, r) / exact - 1) < 1e-14
    assert abs(kernel.by_terms(y, r) / exact - 1) < 1e-12


@pytest.mark.parametrize(("y", "r"), [(1e155, 2e155), (1.0, 1e300), (1e-300, 1e-290)])
def test_thin_disc_holds_its_terms_where_r_y_leaves_the_floats(y, r):
    """The coefficient of kernel 20 depends on y / r alone, and its rest stays finite: 4 r y would overflow or
    underflow."""
    logged, rest = oc.kernels.thin_disc().terms
    y, r = np.array([y]), np.array([r])
    assert logged.coefficient_at(y, r) == pytest.approx(logged.coefficient_at(y / r, np.ones(1)), rel=1e-14)
    assert np.isfinite(rest.coefficient_at(y, r)).all()


def test_thin_disc_takes_value_at_range_ends_past_real_reach():
    """On Log from r0 = 1e-6 with h = 1/8 the terms of kernel 20 reach 116 times value at the far range ends. Past real
    reach, 163 steps, the ends take value, and within it the terms reach 87 times value (rule 3 and spec 9.1)."""
    grid = oc.grids.Log(r0=1e-6, h=1 / 8, n=222)
    got = oc.Conv(oc.kernels.thin_disc(), grid).execute(np.ones(grid.n))
    with mp.workdps(20):
        exact = np.array([float(disc(grid.r[-1], mp.mpf(y)) - disc(grid.r[0], mp.mpf(y))) for y in grid.r])
    assert np.max(np.abs(got / exact - 1)) < 1e-7  # at most 5.3e-8


@pytest.mark.parametrize("y", [0.3, 1.7])
@pytest.mark.parametrize("name", CASES)
def test_reference_agrees_with_quadrature(name, y):
    case = CASES[name]
    with mp.workdps(60):
        v, a, b = mp.mpf(y), mp.mpf(A), mp.mpf(B)
        assert abs(case.reference(v, a, b) / case.quadrature(v, a, b) - 1) < 1e-31


def errors(case, grid, h, k, theta):
    """The largest errors near the grid start, near its end and away from both, relative to the output or to sum |K f|
    and divided by |log h|^logs (criterion 2).

    The outputs run from the grid start, y = 0 on the grids that reach it, to the grid end, or half a step past it.
    """
    make, d = GRIDS[grid]
    form, grid = declared(case, grid), make(h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta, data=form)
    y, rest = conv.y, case.rest(grid.r)
    with mp.workdps(30):
        a, b = mp.mpf(grid.r[0]), mp.mpf(grid.r[-1])
        exact = np.array([float(case.reference(mp.mpf(v), a, b)) for v in y])
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.abs(case.kernel(y[:, None], grid.r[None, :]) * grid.r**case.zero * rest)
    size = np.where(np.isfinite(terms), terms, 0.0) @ (grid.h * grid.map.dphi(grid.t))
    got = conv.execute(rest if form else grid.r**case.zero * rest)
    error = np.abs(got - exact) / np.maximum(np.maximum(np.abs(exact), size), np.finfo(float).tiny)
    error /= abs(math.log(h)) ** case.logs
    t = np.real(grid.map.inverse(y))
    start, end = t <= grid.t[0] + d, t >= grid.t[-1] - d
    return error[start].max(), error[end].max(), error[~(start | end)].max()


@pytest.mark.parametrize("k", [2, 6])
@pytest.mark.parametrize(("name", "grid", "theta"), runs(), indirect=["grid"], scope="module")
def test_orders_on_the_supported_grids(name, grid, k, theta):
    """Criterion 3 near each grid end and criterion 2 away from them, between the steps h and h/2."""
    prefetched(name, grid)
    case = CASES[name]
    h = case.steps[grid][k]
    (start, end, far), (start_fine, end_fine, far_fine) = (errors(case, grid, s, k, theta) for s in (h, h / 2))
    assert order(start, start_fine) >= k - 0.3
    assert order(end, end_fine) >= k - 0.3
    assert order(far, far_fine) >= k + 1 + case.alpha - 0.3


@pytest.mark.parametrize(
    ("h", "bound"),
    [
        pytest.param(1 / 32, 3e-4, marks=pytest.mark.filterwarnings("ignore:multipole")),  # past l h = 0.3 it warns
        (1 / 64, 5e-6),
    ],
)
def test_multipole_errors_grow_with_l_h(h, bound):
    """The steps resolve (r / y)^l, which changes by e^(l h) per step on Log grids: l = 10 at l h = 0.31 and 0.16."""
    prefetch(Sites(oc.kernels.multipole(10), log_grid(h), order=6).needed())
    assert max(errors(multipole_case(10, {}, {}), "log", h, 6, 0.0)) < bound


def test_multipole_on_doubleexp_keeps_data_that_do_not_vanish_at_r_0_where_quiet():
    """At l times the first step in log r of 0.3 multipole(1) plans without a warning, and keeps e^-r from r = 9.4e-11
    near 1e-3 or below: 1.7e-4 (at twice the step 3.7e-2)."""
    grid = oc.grids.DoubleExp(r0=1.0, h=0.0143, n=451, t0=-3.0)
    conv = oc.Conv(oc.kernels.multipole(1), grid, order=6)
    with mp.workdps(30):
        a, b = mp.mpf(grid.r[0]), mp.mpf(grid.r[-1])
        exact = np.array([float(mp.gammainc(2, a, v) / v**2 + v * mp.gammainc(-1, v, b)) for v in map(mp.mpf, conv.y)])
    assert np.max(np.abs(conv.execute(np.exp(-grid.r)) / exact - 1)) < 1e-3


def test_multipole_plans_large_l_where_its_pieces_underflow():
    """At l = 600 on [0.5, 2] the pieces lose their digits below 1e-308, far below the kernel at r = y (l h = 0.29).
    For f = 1 the outputs meet (1 - (a / y)^(l + 1)) / (l + 1) + (1 - (y / b)^l) / l."""
    l, h = 600, 1 / 2048  # noqa: E741
    grid = oc.grids.Log(r0=0.5, h=h, n=round(math.log(4) / h) + 1)
    conv = oc.Conv(oc.kernels.multipole(l), grid, order=6)
    a, b = grid.r[0], grid.r[-1]
    exact = (1 - (a / conv.y) ** (l + 1)) / (l + 1) + (1 - (conv.y / b) ** l) / l
    assert np.allclose(conv.execute(np.ones(grid.n)), exact, rtol=1e-5, atol=0)


@pytest.mark.parametrize(("name", "grid", "theta"), runs(), indirect=["grid"], scope="module")
def test_order_10_is_held_to_tolerances(name, grid, theta):
    """At order 10 the errors approach their order so slowly that rounding sets in first (criterion 3)."""
    prefetched(name, grid)
    start, end, far = errors(CASES[name], grid, step_10(CASES[name], grid), 10, theta)
    near, away = CASES[name].tolerances[grid]
    assert start < near
    assert end < near
    assert far < away
