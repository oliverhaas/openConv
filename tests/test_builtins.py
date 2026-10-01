"""The built-in kernels 1 and 4 to 11 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""

import math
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
    """The integral of log|y - r| e^r over r from 0 to L, in exponential integrals."""
    return mp.e**L * mp.log(L - y) - mp.exp(y) * mp.ei(L - y) - mp.log(y) + mp.exp(y) * mp.ei(-y)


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


def uniform(case, h):
    return oc.grids.Uniform(h=h, n=round((case.hi - case.lo) / h) + 1, start=case.lo)


def line(h):
    """The grid from -6 to 6, on which exp(-r^2) is below rounding at the ends."""
    return oc.grids.Uniform(h=h, n=round(12 / h) + 1, start=-6.0)


LINE = {2: 1 / 16, 6: 1 / 16}  # the coarse steps of kernel 4 on the line
POINT = oc.Form(oc.power(0.5, at=0))  # the data sqrt(r) exp(-r^2)


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of every plan below, computed in parallel: Conv computes what is missing one by one."""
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
    ("make", "value", "message"),
    [
        (oc.kernels.gaussian, 0.0, "sigma must be a positive finite number, got 0.0"),
        (oc.kernels.gaussian, np.inf, "sigma must be a positive finite number, got inf"),
        (oc.kernels.gaussian, "1", "sigma must be a positive finite number, got '1'"),
        (oc.kernels.exponential, 0.0, "kappa must be a positive finite number, got 0.0"),
        (oc.kernels.causal_exponential, -1.0, "tau must be a positive finite number, got -1.0"),
        (oc.kernels.riesz, 0, "alpha must be a number between 0 and 1, got 0"),
        (oc.kernels.riesz, 1.0, "alpha must be a number between 0 and 1, got 1.0"),
        (oc.kernels.riesz, "x", "alpha must be a number between 0 and 1, got 'x'"),
        (oc.kernels.riemann_liouville, np.nan, "nu must be a positive finite number, got nan"),
        (oc.kernels.riemann_liouville, True, "nu must be a positive finite number, got True"),
    ],
)
def test_builtins_reject(make, value, message):
    with pytest.raises(ValueError, match=message):
        make(value)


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
    inside = (conv.y > case.lo) & (conv.y < case.hi)
    y, f = conv.y[inside], case.data(grid.r)
    with mp.workdps(30):
        exact = np.array([float(case.reference(mp.mpf(v))) for v in y])
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = case.kernel(y[:, None], grid.r[None, :]) * f
    size = h * np.abs(np.where(np.isfinite(terms), terms, 0.0)).sum(axis=1)
    error = np.abs(conv.execute(f)[inside] - exact) / np.maximum(np.abs(exact), size) / abs(math.log(h)) ** case.logs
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


@pytest.mark.parametrize("kappa", [2.0, 20.0])
def test_exponential_meets_a_data_point_at_the_output(kappa):
    """At y = 0 the data point sqrt(r) lies on the kink: the site there ranks with the kink, and each term keeps its own."""
    grid = uniform(CASES["exponential"], 1 / 64)
    got = oc.Conv(oc.kernels.exponential(kappa), grid, data=POINT).execute(np.exp(-(grid.r**2)))[0]
    with mp.workdps(30):
        exact = mp.quad(lambda r: mp.exp(-kappa * r - r**2) * mp.sqrt(r), [0, L])
    assert abs(got / float(exact) - 1) < 1e-5
