"""The built-in kernels 1 to 11 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform.

In the slow job kernels 2 and 3 also run on a Sinh line and on radial Log, Atomic and Sinh grids, where their complex
points move with the output.
"""

import functools
import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mpmath as mp
import numpy as np
import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

if TYPE_CHECKING:
    from collections.abc import Callable

Y = np.array([[0.3], [1.1], [2.0]])
R = np.array([[0.1, 0.7, 1.1, 1.6, 2.4]])
SIGMA = TAU = NU = ALPHA = 0.5
KAPPA = 2.0
L, D = 3.0, 0.5  # the grid runs from 0 to L, and outputs within D of an end are near it
THETAS = (0.0, 0.5)
A = 1e-4  # a and eps of kernels 2 and 3 where their orders are measured: below both steps, so near the axis
LIFTS = (1e-4, 1.0, 10.0)  # the distances of the complex points from the axis in steps, at the step 1/16
LIFTED = {  # the bounds per line for (k, theta) at the lifts 1e-4 and 1: 5 times the largest error, rounded up to a
    # power of ten. The Sinh line's step in r grows to 1.41 h at |y| = 1. There its errors at order 10 reach 50 to 200
    # times those of the uniform line.
    "uniform": {(2, 0.0): 1e-3, (2, 0.5): 1e-2, (6, 0.0): 1e-8, (6, 0.5): 1e-6, (10, 0.0): 1e-12, (10, 0.5): 1e-10},
    "sinh": {(2, 0.0): 1e-3, (2, 0.5): 1e-1, (6, 0.0): 1e-7, (6, 0.5): 1e-5, (10, 0.0): 1e-10, (10, 0.5): 1e-8},
}
A_RADIAL = 1e-3  # a and eps of kernels 2 and 3 on Log and Atomic grids, with the data f = 1
RADIAL_10 = {  # the bounds at order 10 and h = 1/16 per theta: 5 times the largest error, rounded up. On Sinh grids
    # the Lorentzian's errors near the start reach 7.5e-13 with the outputs on nodes and 5.6e-13 between them.
    "log": {0.0: 1e-11, 0.5: 1e-13},
    "atomic": {0.0: 1e-11, 0.5: 1e-13},
    "atomic_half": {0.0: 1e-11, 0.5: 1e-13},
    "sinh": {0.0: 1e-11, 0.5: 1e-11},
    "sinh_half": {0.0: 1e-11, 0.5: 1e-11},
    "doubleexp": {0.0: 1e-11, 0.5: 1e-11},  # at h = 1/32
}


@dataclass(frozen=True)
class Case:
    """A built-in with smooth data, K f and its integral over the grid in mpmath, and the steps its orders need."""

    kernel: oc.Kernel
    data: Callable[[np.ndarray], np.ndarray]
    integrand: Callable  # K(y, r) f(r)
    reference: Callable
    alpha: float  # the exponent of the least regular site: criterion 2 predicts the order k + 1 + alpha
    steps: dict[int, float]  # the coarse step for each order, past the data resolution and above rounding
    lo: float = 0.0  # the grid runs from lo to hi
    hi: float = L
    logs: int = 0  # the log factors at the least regular site, whose power of |log h| divides the error
    thetas: tuple[float, ...] = THETAS  # a principal value takes the outputs off the nodes


def gaussian_reference(y):
    """The integral of exp(-(y - r)^2 / (2 sigma^2) - r^2) over r from 0 to L."""
    c, m = 1 + 1 / (2 * SIGMA**2), y / (1 + 2 * SIGMA**2)  # the exponent is -c (r - m)^2 - c m (y - m)
    return mp.exp(-c * m * (y - m)) * mp.sqrt(mp.pi / c) / 2 * (mp.erf(mp.sqrt(c) * (L - m)) + mp.erf(mp.sqrt(c) * m))


def exponential_reference(y, kappa=KAPPA, lo=0, hi=L):
    """The integral of exp(-kappa |y - r| - r^2) over r from lo to hi, in erfc, which keeps its digits at large kappa."""
    below = mp.exp(-kappa * y) * (mp.erfc(kappa / 2 - min(y, hi)) - mp.erfc(kappa / 2 - lo)) if y > lo else 0
    above = mp.exp(kappa * y) * (mp.erfc(max(y, lo) + kappa / 2) - mp.erfc(hi + kappa / 2)) if y < hi else 0
    return mp.sqrt(mp.pi) / 2 * mp.exp(kappa**2 / 4) * (below + above)


def causal_reference(y):
    """The integral of exp(-(y - r) / tau - r^2) over r from 0 to y."""
    s = 1 / (2 * TAU)  # the exponent is -(r - s)^2 + s^2 - y / tau
    return mp.exp(s**2 - y / TAU) * mp.sqrt(mp.pi) / 2 * (mp.erf(y - s) + mp.erf(s))


def riesz_reference(y):
    """The integral of |y - r|^(-alpha) e^r over r from 0 to L: a lower incomplete gamma and a Kummer function."""
    a, x = 1 - ALPHA, L - y
    return mp.exp(y) * (mp.gammainc(a, 0, y) + x**a / a * mp.hyp1f1(a, a + 1, x))


def logarithmic_reference(y):
    """The integral of log|y - r| e^r over r from 0 to L, in exponential integrals, whose terms tend to Euler's
    constant at y = 0 and to -e^L times it at y = L."""
    start = mp.euler if y == 0 else mp.exp(y) * mp.ei(-y) - mp.log(y)
    end = -mp.euler * mp.e**L if y == L else mp.e**L * mp.log(L - y) - mp.exp(y) * mp.ei(L - y)
    return start + end


def hilbert_reference(y, lo=0, hi=L):
    """The principal value of the integral of e^r / (pi (y - r)) over r from lo to hi, in exponential integrals."""
    return -mp.exp(y) / mp.pi * (mp.ei(hi - y) - mp.ei(lo - y))


CASES = {
    "gaussian": Case(
        oc.kernels.gaussian(SIGMA),
        lambda r: np.exp(-(r**2)),
        lambda y, r: mp.exp(-((y - r) ** 2) / (2 * SIGMA**2) - r**2),
        gaussian_reference,
        0.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 8},
    ),
    "exponential": Case(
        oc.kernels.exponential(KAPPA),
        lambda r: np.exp(-(r**2)),
        lambda y, r: mp.exp(-KAPPA * abs(y - r) - r**2),
        exponential_reference,
        0.0,  # the kink gives k + 2 (rule 5), but the grid ends give k + 1 at every output
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 4},
    ),
    "causal_exponential": Case(
        oc.kernels.causal_exponential(TAU),
        lambda r: np.exp(-(r**2)),
        lambda y, r: mp.exp(-(y - r) / TAU - r**2),
        causal_reference,
        0.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 16},
    ),
    "running_integral": Case(
        oc.kernels.running_integral(),
        lambda r: np.exp(-(r**2)),
        lambda _y, r: mp.exp(-(r**2)),
        lambda y: mp.sqrt(mp.pi) / 2 * mp.erf(y),
        0.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 8},
    ),
    "riesz": Case(
        oc.kernels.riesz(ALPHA),
        np.exp,
        lambda y, r: abs(y - r) ** -ALPHA * mp.exp(r),
        riesz_reference,
        -ALPHA,
        {2: 1 / 16, 6: 1 / 8, 10: 1 / 6},  # at h = 1/16 the far order at k = 6 is still 6.07 (spec Section 14)
    ),
    "riemann_liouville": Case(
        oc.kernels.riemann_liouville(NU),
        np.exp,
        lambda y, r: (y - r) ** (NU - 1) / mp.gamma(NU) * mp.exp(r),
        lambda y: mp.exp(y) * mp.gammainc(NU, 0, y, regularized=True),
        NU - 1,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 4},
    ),
    "logarithmic": Case(
        oc.kernels.logarithmic(),
        np.exp,
        lambda y, r: mp.log(abs(y - r)) * mp.exp(r),
        logarithmic_reference,
        0.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 6},
        logs=1,
    ),
    "hilbert": Case(
        oc.kernels.hilbert(),
        np.exp,
        lambda y, r: mp.exp(r) / (mp.pi * (y - r)),
        hilbert_reference,
        -1.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 7},
        thetas=(0.5,),
    ),
    "finite_hilbert": Case(
        oc.kernels.finite_hilbert(),
        np.exp,
        lambda y, r: mp.exp(r) / (mp.pi * (y - r)),
        lambda y: hilbert_reference(y, -1, 1),
        -1.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 7},
        lo=-1.0,
        hi=1.0,
        thetas=(0.5,),
    ),
}


def voigt(y, a):
    """The integral of a / (pi ((y - r)^2 + a^2)) exp(-r^2) over the line: the real part of the Faddeeva function."""
    z = mp.mpc(y, a)
    return mp.re(mp.exp(-z * z) * mp.erfc(-1j * z))


def soft_coulomb_reference(y, eps):
    """The integral of ((y - r)^2 + eps^2)^(-1/2) exp(-r^2) over r from -10 to 10, with r = y + eps sinh(v)."""
    ends = [mp.asinh((-10 - y) / eps), mp.asinh(-y / eps), mp.asinh((10 - y) / eps)]
    return mp.quad(lambda v: mp.exp(-((y + eps * mp.sinh(v)) ** 2)), ends)


NEAR = {  # kernels 2 and 3 with the data exp(-r^2): the kernel at a, K f at a and the integral of K f over the line
    "lorentzian": (oc.kernels.lorentzian, lambda a, y, r: a / (mp.pi * ((y - r) ** 2 + a**2)) * mp.exp(-(r**2)), voigt),
    "soft_coulomb": (
        oc.kernels.soft_coulomb,
        lambda a, y, r: ((y - r) ** 2 + a**2) ** -0.5 * mp.exp(-(r**2)),
        soft_coulomb_reference,
    ),
}


def uniform(case, h):
    return oc.grids.Uniform(h=h, n=round((case.hi - case.lo) / h) + 1, start=case.lo)


def line(h):
    """The grid from -6 to 6, on which exp(-r^2) is below rounding at the ends."""
    return oc.grids.Uniform(h=h, n=round(12 / h) + 1, start=-6.0)


def sinh_line(h):
    """The Sinh grid with r0 = 1 from about -22 to 22: its step in r grows from h at r = 0 to 22 h at the ends, so
    exp(-r^2) lies below rounding over the end stencils of order 10 from h = 1/8."""
    m = round(math.asinh(22) / h)
    return oc.grids.Sinh(r0=1.0, h=h, n=2 * m + 1, t0=-m * h)


def log_grid(h):
    """The Log grid that ends at r = 0.8 and spans 8 in t."""
    return oc.grids.Log(r0=0.8 * math.exp(-8), h=h, n=round(8 / h) + 1)


def atomic_grid(h, t0=0.0):
    """The Atomic grid with r0 = 0.01 from r = 0, or half a step from it, to about 0.8: 4.375 in t."""
    return oc.grids.Atomic(r0=0.01, h=h, n=round(4.375 / h) + 1, t0=t0)


def sinh_grid(h, t0=0.0):
    """The Sinh grid with r0 = 0.01 from r = 0, or half a step from it, to about 1: 5.3 in t. Its step in r grows from
    0.01 h to about h, where the complex points lie 1e-3 / h steps from the axis."""
    return oc.grids.Sinh(r0=0.01, h=h, n=round(5.3 / h) + 1, t0=t0)


def doubleexp_grid(h):
    """The DoubleExp grid that ends at r = 1 and spans 3.3 in t, from r near 1e-8."""
    n = round(3.3 / h) + 1
    t1 = float(oc.grids.double_exponential(1.0).inverse(np.array(1.0)))
    return oc.grids.DoubleExp(r0=1.0, h=h, n=n, t0=t1 - (n - 1) * h)


LINES = {"uniform": line, "sinh": sinh_line}
RADIAL = {  # and the distance in t that counts as near an end
    "log": (log_grid, 1.0),
    "atomic": (atomic_grid, 0.5),
    "atomic_half": (lambda h: atomic_grid(h, h / 2), 0.5),
    "sinh": (sinh_grid, 0.5),
    "sinh_half": (lambda h: sinh_grid(h, h / 2), 0.5),
    "doubleexp": (doubleexp_grid, 0.5),
}
RADIAL_STEPS = {"doubleexp": (1 / 16, 1 / 32)}  # the coarse and fine steps, by default 1/8 and 1/16
ONE = {  # the integral of kernel 2 or 3 at a times f = 1 over r from lo to hi
    "lorentzian": lambda y, a, lo, hi: (np.arctan((hi - y) / a) + np.arctan((y - lo) / a)) / np.pi,
    "soft_coulomb": lambda y, a, lo, hi: np.arcsinh((hi - y) / a) + np.arcsinh((y - lo) / a),
}


LINE = {2: 1 / 16, 6: 1 / 16}  # the coarse steps of kernel 4 on the line
POINT = oc.Form(oc.power(0.5, at=0))  # the data sqrt(r) exp(-r^2)


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of the plans below, computed in parallel: Conv computes what is missing one by one. Those of
    kernels 2 and 3 come with their grids."""
    plans = [
        (case.kernel, uniform(case, step), k, theta, None)
        for case in CASES.values()
        for k, h in case.steps.items()
        for step in (h, h / 2)
        for theta in case.thetas
    ]
    plans += [
        (CASES["exponential"].kernel, line(s), k, t, None) for k, h in LINE.items() for s in (h, h / 2) for t in THETAS
    ]
    plans += [(CASES["exponential"].kernel, uniform(CASES["exponential"], 1 / 64), 6, 0.0, POINT)]
    prefetch(
        [
            p
            for kernel, grid, k, theta, data in plans
            for p in Sites(kernel, grid, order=k, theta=theta, data=data).needed()
        ],
    )


def order(coarse, fine):
    return math.log2(coarse / fine)


def pole(y, r):
    return np.where(y == r, np.nan, 1 / (np.pi * (y - r)))


@pytest.mark.parametrize(
    ("kernel", "formula"),
    [
        (oc.kernels.gaussian(0.5), lambda y, r: np.exp(-2 * (y - r) ** 2)),
        (oc.kernels.lorentzian(0.5), lambda y, r: 0.5 / (np.pi * ((y - r) ** 2 + 0.25))),
        (oc.kernels.soft_coulomb(0.5), lambda y, r: ((y - r) ** 2 + 0.25) ** -0.5),
        (oc.kernels.exponential(2.0), lambda y, r: np.exp(-2 * np.abs(y - r))),
        (oc.kernels.causal_exponential(0.5), lambda y, r: np.where(r < y, np.exp(2 * (r - y)), 0.0)),
        (oc.kernels.running_integral(), lambda y, r: np.where(r < y, 1.0, 0.0)),
        (oc.kernels.riesz(0.5), lambda y, r: np.abs(y - r) ** -0.5),
        (
            oc.kernels.riemann_liouville(0.5),
            lambda y, r: np.where(r < y, np.abs(y - r) ** -0.5 / math.sqrt(math.pi), 0),
        ),
        (
            oc.kernels.riemann_liouville(2.5),
            lambda y, r: np.where(r < y, (y - r) ** 1.5 / (0.75 * math.sqrt(math.pi)), 0),
        ),
        (oc.kernels.logarithmic(), lambda y, r: np.log(np.abs(y - r))),
        (oc.kernels.hilbert(), pole),
        (oc.kernels.finite_hilbert(), pole),
    ],
    ids=[
        "gaussian",
        "lorentzian",
        "soft_coulomb",
        "exponential",
        "causal_exponential",
        "running_integral",
        "riesz",
        "riemann_liouville",
        "riemann_liouville-2.5",
        "logarithmic",
        "hilbert",
        "finite_hilbert",
    ],
)
def test_builtins_are_their_formulas(kernel, formula):
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = formula(Y, R)
        got = kernel(Y, R)
    assert np.allclose(got, expected, rtol=1e-15, atol=0, equal_nan=True)
    assert kernel.difference
    kernel.check_flags(np.linspace(0.05, 2.0, 9), np.linspace(0.02, 2.5, 11))


@pytest.mark.parametrize(
    ("sigma", "limit"),
    [(1e-170, lambda y, r: np.where(y == r, 1.0, 0.0)), (1e300, lambda y, r: np.ones_like(y - r))],
    ids=["narrow", "wide"],
)
def test_gaussians_whose_sigma_squared_leaves_float64_take_their_limits(sigma, limit):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = oc.kernels.gaussian(sigma)(Y, R)
    assert np.array_equal(got, limit(Y, R))


@pytest.mark.parametrize(
    ("make", "value", "message"),
    [
        (oc.kernels.gaussian, 0.0, "sigma must be a positive finite number, got 0.0"),
        (oc.kernels.gaussian, np.inf, "sigma must be a positive finite number, got inf"),
        (oc.kernels.gaussian, "1", "sigma must be a positive finite number, got '1'"),
        (oc.kernels.lorentzian, 0.0, "a must be a positive finite number, got 0.0"),
        (oc.kernels.soft_coulomb, np.inf, "eps must be a positive finite number, got inf"),
        (oc.kernels.exponential, 0.0, "kappa must be a positive finite number, got 0.0"),
        (oc.kernels.causal_exponential, -1.0, "tau must be a positive finite number, got -1.0"),
        (oc.kernels.riesz, 0, "alpha must be a number between 0 and 1, got 0"),
        (oc.kernels.riesz, 1.0, "alpha must be a number between 0 and 1, got 1.0"),
        (oc.kernels.riesz, "x", "alpha must be a number between 0 and 1, got 'x'"),
        (oc.kernels.riesz, 0.5 + 0j, r"between 0 and 1, got \(0\.5\+0j\) \(a real number is .* or Decimal\)$"),
        (oc.kernels.riemann_liouville, np.nan, "nu must be a positive finite number, got nan"),
        (oc.kernels.riemann_liouville, True, "nu must be a positive finite number, got True"),
        (
            oc.kernels.riemann_liouville,
            172,
            "nu must be at most 171, where 1 / Gamma[(]nu[)] is a normal float64, got 172",
        ),
    ],
)
def test_builtins_reject(make, value, message):
    with pytest.raises(ValueError, match=message):
        make(value)


@pytest.mark.parametrize(
    ("make", "y", "r", "exact"),
    [
        (oc.kernels.riemann_liouville, 2.0, 1.0, 1 / math.factorial(170)),
        (oc.kernels.erdelyi_kober, 1.0, 2.0, 2 * 2 * 3.0**170 / math.factorial(170)),
        (oc.kernels.erdelyi_kober, 0.5, 1.25, 2 * 1.25 * 1.3125**170 / math.factorial(170)),
        (oc.kernels.erdelyi_kober, 0.5, 1.375, 2 * 1.375 * 1.640625**170 / math.factorial(170)),
        (oc.kernels.erdelyi_kober, 0.5, 8.5, 17 * 72**170 / math.factorial(170)),
    ],
    ids=[
        "riemann-liouville",
        "erdelyi-kober",
        "erdelyi-kober-underflow",
        "erdelyi-kober-subnormal-midway",
        "erdelyi-kober-factors-overflow",
    ],
)
def test_the_kernels_with_nu_take_it_up_to_171(make, y, r, exact):
    """Past 171.35, 1 / Gamma(nu) is subnormal in float64; past 171.62, scipy's rgamma returns 0 (spec Section 13).
    At y = 0.5, 1 / Gamma(171) times r (r - y)^170 is 0 at r = 1.25 and subnormal at r = 1.375, while the factors alone
    overflow at r = 8.5."""
    assert make(171)(np.array([y]), np.array([r]))[0] == pytest.approx(exact, rel=1e-13, abs=0)


def quadrature(case, y):
    """mpmath's integral of K f over the grid; the pieces at equal distances on both sides of y go in one integrand.

    That makes the principal value of the Hilbert kernels an ordinary integral.
    """

    def g(r):
        return case.integrand(y, r)

    if case.kernel.support == "r < y":
        return mp.quad(g, [case.lo, y])
    d = min(y - case.lo, case.hi - y)
    return mp.quad(g, [case.lo, y - d]) + mp.quad(g, [y + d, case.hi]) + mp.quad(lambda s: g(y - s) + g(y + s), [0, d])


@pytest.mark.parametrize("y", [0.3, 1.7])
@pytest.mark.parametrize("name", CASES)
def test_reference_agrees_with_quadrature(name, y):
    case = CASES[name]
    with mp.workdps(60):  # the endpoint singularity of kernel 8 costs quadrature half the digits
        v = case.lo + mp.mpf(y) / L * (case.hi - case.lo)
        assert abs(case.reference(v) / quadrature(case, v) - 1) < 1e-31  # 9.1e-33 for kernel 8 at y = 1.7


def errors(case, h, k, theta):
    """The largest errors near the grid start, near its end and away from both (spec Section 14).

    Each is relative to the larger of |exact| and h sum |K f|, over |log h| to the power of the logs.
    """
    grid = uniform(case, h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta)
    inside = (conv.y >= case.lo) & (conv.y <= case.hi)
    y, f = conv.y[inside], case.data(grid.r)
    with mp.workdps(30):
        exact = np.array([float(case.reference(mp.mpf(v))) for v in y])
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = case.kernel(y[:, None], grid.r[None, :]) * f
    size = h * np.abs(np.where(np.isfinite(terms), terms, 0.0)).sum(axis=1)
    miss = np.abs(conv.execute(f)[inside] - exact)  # 0 over 0 at y = 0 of a causal kernel, whose range is empty
    error = np.divide(miss, np.maximum(np.abs(exact), size), out=np.zeros_like(miss), where=miss > 0)
    error /= abs(math.log(h)) ** case.logs
    start, end = y <= case.lo + D, y >= case.hi - D
    return error[start].max(), error[end].max(), error[~(start | end)].max()


@pytest.mark.parametrize(("name", "theta"), [(name, theta) for name, case in CASES.items() for theta in case.thetas])
@pytest.mark.parametrize("k", [2, 6, 10])
def test_orders_on_the_natural_grid(name, k, theta):
    """Criterion 3 within D of each grid end and criterion 2 away from them, between the steps h and h/2."""
    case = CASES[name]
    (start, end, far), (start_fine, end_fine, far_fine) = (
        errors(case, h, k, theta) for h in (case.steps[k], case.steps[k] / 2)
    )
    assert order(start, start_fine) >= k - 0.3
    assert order(end, end_fine) >= k - 0.3
    assert order(far, far_fine) >= k + 1 + case.alpha - 0.3


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", LINE)
def test_exponential_reaches_k_plus_2_at_its_kink(k, theta):
    """Rule 5: away from grid ends the kink of kernel 4 gives the order k + 2, here with the data exp(-r^2)."""
    errors = []
    for h in (LINE[k], LINE[k] / 2):
        grid = line(h)
        conv = oc.Conv(CASES["exponential"].kernel, grid, order=k, output_shift=theta)
        near = np.abs(conv.y) <= 1
        with mp.workdps(30):
            exact = np.array([float(exponential_reference(mp.mpf(v), lo=-mp.inf, hi=mp.inf)) for v in conv.y[near]])
        errors.append(np.max(np.abs(conv.execute(np.exp(-(grid.r**2)))[near] / exact - 1)))
    assert order(*errors) >= k + 2 - 0.3


def test_exponential_keeps_its_digits_where_its_terms_cancel():
    """At kappa L = 30 the terms of kernel 4 reach cosh(30) and cancel to exp(-30), so the rule takes value there."""
    kernel, grid = oc.kernels.exponential(10.0), oc.grids.Uniform(h=1 / 64, n=193)
    f = np.exp(-(grid.r**2))
    with mp.workdps(30):
        exact = np.array([float(exponential_reference(mp.mpf(v), 10)) for v in grid.r])
    size = np.abs(kernel(grid.r[:, None], grid.r[None, :]) * f).sum(axis=1) / 64
    by_terms = oc.Kernel(*kernel.terms, difference=True)
    got = {k: oc.Conv(k, grid).execute(f) for k in (kernel, by_terms)}
    assert np.max(np.abs(got[kernel] - exact) / np.maximum(np.abs(exact), size)) < 1e-6
    assert np.max(np.abs(got[by_terms] - exact) / np.maximum(np.abs(exact), size)) > 0.1


def kinked(kappa, y):
    """The integral of exp(-kappa |y - r| - r^2) sqrt(r) over r from 0 to L."""
    return mp.quad(lambda r: mp.exp(-kappa * abs(y - r) - r**2) * mp.sqrt(r), [0, y, L])


@pytest.mark.parametrize("kappa", [2.0, 20.0])
def test_exponential_meets_a_data_point_at_the_output(kappa):
    """At y = 0 the data point sqrt(r) lies on the kink: the site there ranks with the kink, and each term keeps its own.
    Every eighth output past it takes the point and the kink apart."""
    grid = uniform(CASES["exponential"], 1 / 64)
    got = oc.Conv(oc.kernels.exponential(kappa), grid, data=POINT).execute(np.exp(-(grid.r**2)))[::8]
    with mp.workdps(30):
        exact = np.array([float(kinked(kappa, mp.mpf(y))) for y in grid.r[::8]])
    assert np.max(np.abs(got - exact)) < 1e-6 * np.max(np.abs(exact))


@pytest.mark.slow
def test_finite_hilbert_of_the_semicircle_is_y():
    """(1/pi) PV int sqrt(1 - r^2) / (y - r) dr over (-1, 1) is y, and y - sqrt(y^2 - 1) at the output past 1."""
    grid = oc.grids.Uniform(h=1 / 32, n=65, start=-1.0)
    data = oc.Form(oc.power(0.5, at=1.0), oc.power(0.5, at=-1.0))
    conv = oc.Conv(oc.kernels.finite_hilbert(), grid, output_shift=0.5, data=data)
    y = conv.y
    exact = np.where(np.abs(y) < 1, y, y - np.sqrt(np.abs(y**2 - 1)))
    np.testing.assert_allclose(conv.execute(np.ones(grid.n)), exact, rtol=0, atol=1e-10)


@pytest.mark.parametrize("y", [0.3, 1.7])
@pytest.mark.parametrize("name", NEAR)
def test_complex_point_references_agree_with_quadrature(name, y):
    """At a = 1e-4 the peak of K f is 1e-4 wide, so quadrature takes the distance from y in pieces that grow from a."""
    _, integrand, reference = NEAR[name]
    with mp.workdps(60):
        v, a = mp.mpf(y), mp.mpf(A)
        pieces = [0, a, 10 * a, 100 * a, 1000 * a, mp.mpf(1) / 10, 1, 4, 12]
        quad = mp.quad(lambda s: integrand(a, v, v - s) + integrand(a, v, v + s), pieces)
        assert abs(reference(v, a) / quad - 1) < 1e-31


@functools.cache
def line_exact(name, y, a):
    """The integral of K f over the line for kernel 2 or 3, kept for the outputs that several orders share."""
    with mp.workdps(30):
        return float(NEAR[name][2](mp.mpf(y), mp.mpf(a)))


def line_error(name, a, h, k, theta, *, line="uniform"):  # noqa: PLR0913
    """The largest error of kernel 2 or 3 over the outputs |y| <= 1 on the line, relative to |exact|."""
    grid = LINES[line](h)
    conv = oc.Conv(NEAR[name][0](a), grid, order=k, output_shift=theta)
    near = np.abs(conv.y) <= 1
    exact = np.array([line_exact(name, float(v), a) for v in conv.y[near]])
    return np.max(np.abs(conv.execute(np.exp(-(grid.r**2)))[near] / exact - 1))


@pytest.fixture(scope="module", params=["uniform", pytest.param("sinh", marks=pytest.mark.slow)])
def line_name(request):
    """A line for kernels 2 and 3, after their moments on it are computed in parallel. The uniform line is their
    natural grid, and the Sinh line runs in the slow job (spec Section 14)."""
    near = [(A, 1 / 8), (A, 1 / 16)] + [(lift / 16, 1 / 16) for lift in LIFTS]
    prefetch(
        [
            p
            for make, _, _ in NEAR.values()
            for a, h in near
            for k in (2, 6, 10)
            for theta in THETAS
            for p in Sites(make(a), LINES[request.param](h), order=k, theta=theta).needed()
        ],
    )
    return request.param


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6, 10])
@pytest.mark.parametrize("name", NEAR)
def test_complex_points_near_the_axis_reach_order_k(name, k, theta, line_name):
    """Criterion 3 at a = 1e-4, below both steps. With the outputs on nodes the Lorentzian reaches k - 1 (check L)."""
    expected = k - 1 if name == "lorentzian" and theta == 0 else k
    coarse, fine = (line_error(name, A, h, k, theta, line=line_name) for h in (1 / 8, 1 / 16))
    assert order(coarse, fine) >= expected - 0.3


@pytest.mark.parametrize("lift", LIFTS)
@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6, 10])
@pytest.mark.parametrize("name", NEAR)
def test_complex_points_hold_from_1e_4_to_10_steps_from_the_axis(name, k, theta, lift, line_name):
    """Spec Section 14. At 10 steps from the axis the kernels are smooth on the grid, so only rounding remains."""
    tolerance = 1e-14 if lift == 10 else LIFTED[line_name][k, theta]
    assert line_error(name, lift / 16, 1 / 16, k, theta, line=line_name) < tolerance


def radial_errors(name, grid, h, k, theta):
    """The largest errors of kernel 2 or 3 with f = 1 near the start, near the end and away, relative to |exact|."""
    make, d = RADIAL[grid]
    grid = make(h)
    conv = oc.Conv(NEAR[name][0](A_RADIAL), grid, order=k, output_shift=theta)
    inside = conv.y <= grid.r[-1]
    exact = ONE[name](conv.y[inside], A_RADIAL, grid.r[0], grid.r[-1])
    error = np.abs(conv.execute(np.ones(grid.n))[inside] / exact - 1)
    t = (grid.t + theta * h)[inside]
    start, end = t <= grid.t[0] + d, t >= grid.t[-1] - d
    return error[start].max(), error[end].max(), error[~(start | end)].max()


@pytest.fixture(scope="module", params=[pytest.param(name, marks=pytest.mark.slow) for name in RADIAL])
def radial_name(request):
    """A radial grid for kernels 2 and 3, after their moments on it are computed in parallel. All run in the slow job
    (spec Section 14)."""
    coarse, fine = RADIAL_STEPS.get(request.param, (1 / 8, 1 / 16))
    steps = [(coarse, 2), (fine, 2), (coarse, 6), (fine, 6), (fine, 10)]
    prefetch(
        [
            p
            for make, _, _ in NEAR.values()
            for h, k in steps
            for theta in THETAS
            for p in Sites(make(A_RADIAL), RADIAL[request.param][0](h), order=k, theta=theta).needed()
        ],
    )
    return request.param


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6])
@pytest.mark.parametrize("name", NEAR)
def test_complex_points_on_radial_grids_reach_order_k(name, radial_name, k, theta):
    """Criterion 3 near both ends and away from them, between RADIAL_STEPS, with the Lorentzian's exception.

    The data f = 1 is phi'(t) in t, so the orders settle at coarse steps, as exp(-r^2) does not near the grid end.
    """
    expected = k - 1 if name == "lorentzian" and theta == 0 else k
    steps = RADIAL_STEPS.get(radial_name, (1 / 8, 1 / 16))
    coarse, fine = (radial_errors(name, radial_name, h, k, theta) for h in steps)
    assert all(order(c, f) >= expected - 0.3 for c, f in zip(coarse, fine, strict=True))


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("name", NEAR)
def test_complex_points_on_radial_grids_are_held_to_tolerances_at_order_10(name, radial_name, theta):
    """With the outputs on nodes the last output lies on the grid end, where rounding t costs 2/pi ulp(t) phi'(t) / 2a
    of the result."""
    fine = RADIAL_STEPS.get(radial_name, (1 / 8, 1 / 16))[1]
    assert max(radial_errors(name, radial_name, fine, 10, theta)) < RADIAL_10[radial_name][theta]
