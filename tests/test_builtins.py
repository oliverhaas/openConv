"""The built-in kernels 1, 5, 6 and 8 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""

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
SIGMA = TAU = NU = 0.5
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


def gaussian_reference(y):
    """The integral of exp(-(y - r)^2 / (2 sigma^2) - r^2) over r from 0 to L."""
    c, m = 1 + 1 / (2 * SIGMA**2), y / (1 + 2 * SIGMA**2)  # the exponent is -c (r - m)^2 - c m (y - m)
    return mp.exp(-c * m * (y - m)) * mp.sqrt(mp.pi / c) / 2 * (mp.erf(mp.sqrt(c) * (L - m)) + mp.erf(mp.sqrt(c) * m))


def causal_reference(y):
    """The integral of exp(-(y - r) / tau - r^2) over r from 0 to y."""
    s = 1 / (2 * TAU)  # the exponent is -(r - s)^2 + s^2 - y / tau
    return mp.exp(s**2 - y / TAU) * mp.sqrt(mp.pi) / 2 * (mp.erf(y - s) + mp.erf(s))


CASES = {
    "gaussian": Case(
        oc.kernels.gaussian(SIGMA),
        lambda r: np.exp(-(r**2)),
        lambda y, r: mp.exp(-((y - r) ** 2) / (2 * SIGMA**2) - r**2),
        gaussian_reference,
        0.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 8},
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
    "riemann_liouville": Case(
        oc.kernels.riemann_liouville(NU),
        np.exp,
        lambda y, r: (y - r) ** (NU - 1) / mp.gamma(NU) * mp.exp(r),
        lambda y: mp.exp(y) * mp.gammainc(NU, 0, y, regularized=True),
        NU - 1,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 4},
    ),
}


def uniform(h):
    return oc.grids.Uniform(h=h, n=round(L / h) + 1)


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of every plan below, computed in parallel: Conv computes what is missing one by one."""
    prefetch(
        [
            p
            for case in CASES.values()
            for k, h in case.steps.items()
            for step in (h, h / 2)
            for theta in THETAS
            for p in Sites(case.kernel, uniform(step), order=k, theta=theta).needed()
        ],
    )


def order(coarse, fine):
    return math.log2(coarse / fine)


@pytest.mark.parametrize(
    ("kernel", "formula"),
    [
        (oc.kernels.gaussian(0.5), lambda y, r: np.exp(-2 * (y - r) ** 2)),
        (oc.kernels.causal_exponential(0.5), lambda y, r: np.where(r < y, np.exp(2 * (r - y)), 0.0)),
        (oc.kernels.running_integral(), lambda y, r: np.where(r < y, 1.0, 0.0)),
        (
            oc.kernels.riemann_liouville(0.5),
            lambda y, r: np.where(r < y, np.abs(y - r) ** -0.5 / math.sqrt(math.pi), 0),
        ),
        (
            oc.kernels.riemann_liouville(2.5),
            lambda y, r: np.where(r < y, (y - r) ** 1.5 / (0.75 * math.sqrt(math.pi)), 0),
        ),
    ],
    ids=["gaussian", "causal_exponential", "running_integral", "riemann_liouville", "riemann_liouville-2.5"],
)
def test_builtins_are_their_formulas(kernel, formula):
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = formula(Y, R)
    assert np.allclose(kernel(Y, R), expected, rtol=1e-15, atol=0)
    assert kernel.difference
    kernel.check_flags(np.linspace(0.05, 2.0, 9), np.linspace(0.02, 2.5, 11))


@pytest.mark.parametrize(
    ("make", "value", "message"),
    [
        (oc.kernels.gaussian, 0.0, "sigma must be a positive finite number, got 0.0"),
        (oc.kernels.gaussian, np.inf, "sigma must be a positive finite number, got inf"),
        (oc.kernels.gaussian, "1", "sigma must be a positive finite number, got '1'"),
        (oc.kernels.causal_exponential, -1.0, "tau must be a positive finite number, got -1.0"),
        (oc.kernels.riemann_liouville, np.nan, "nu must be a positive finite number, got nan"),
        (oc.kernels.riemann_liouville, True, "nu must be a positive finite number, got True"),
    ],
)
def test_builtins_reject(make, value, message):
    with pytest.raises(ValueError, match=message):
        make(value)


@pytest.mark.parametrize("y", [0.3, 1.7])
@pytest.mark.parametrize("name", CASES)
def test_reference_agrees_with_quadrature(name, y):
    case = CASES[name]
    with mp.workdps(60):  # the endpoint singularity of kernel 8 costs quadrature half the digits
        v = mp.mpf(y)
        quad = mp.quad(lambda r: case.integrand(v, r), [0, v, L] if name == "gaussian" else [0, v])
        assert abs(case.reference(v) / quad - 1) < 1e-31  # 9.1e-33 for kernel 8 at y = 1.7


def errors(case, h, k, theta):
    """The largest errors relative to the outputs near the grid start, near its end, and away from both."""
    grid = uniform(h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta)
    inside = (conv.y > 0) & (conv.y <= L)
    y = conv.y[inside]
    with mp.workdps(30):
        exact = np.array([float(case.reference(mp.mpf(v))) for v in y])
    error = np.abs(conv.execute(case.data(grid.r))[inside] / exact - 1)
    start, end = y <= D, y >= L - D
    return error[start].max(), error[end].max(), error[~(start | end)].max()


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6, 10])
@pytest.mark.parametrize("name", CASES)
def test_orders_on_the_natural_grid(name, k, theta):
    """Criterion 3 within D of each grid end and criterion 2 away from them, between the steps h and h/2."""
    case = CASES[name]
    (start, end, far), (start_fine, end_fine, far_fine) = (
        errors(case, h, k, theta) for h in (case.steps[k], case.steps[k] / 2)
    )
    assert order(start, start_fine) >= k - 0.3
    assert order(end, end_fine) >= k - 0.3
    assert order(far, far_fine) >= k + 1 + case.alpha - 0.3
