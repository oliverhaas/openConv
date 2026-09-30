"""The built-in kernels 12 to 15 (spec Sections 3, 6.5 and 14): formulas, references and orders on Log."""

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
NU, N = 0.25, 3
TOP, SPAN, D = 0.8, 8.0, 1.0  # the grid ends at r = TOP and spans SPAN in t, and near means within D in t of an end
THETAS = (0.0, 0.5)
STEP_10 = 1 / 32  # at order 10 the errors reach rounding before they settle to their order: they are held to tolerances
ORIGIN = oc.grids.Uniform(h=0.1, n=13)  # a grid from r = 0, where cormack's pole and the points +-y meet at y = 0


@dataclass(frozen=True)
class Case:
    """A built-in with smooth data, K f and its integral from y to top in mpmath, and the steps its orders need."""

    kernel: oc.Kernel
    data: Callable[[np.ndarray], np.ndarray]
    smooth: Callable  # K(y, r) f(r) / (r - y)^alpha for r > y, smooth up to r = y
    reference: Callable  # of y and top
    alpha: float  # the exponent of the site at y: criterion 2 predicts the order k + 1 + alpha
    steps: dict[int, float]  # the coarse step for the orders 2 and 6, past the data resolution and above rounding
    tolerances: tuple[float, float]  # of the largest errors near the ends and away from them at order 10 and STEP_10


def gaussian(y, top):
    """The integral of 2 r exp(-r^2) / sqrt(r^2 - y^2) over r from y to top."""
    return mp.sqrt(mp.pi) * mp.exp(-(y**2)) * mp.erf(mp.sqrt(top**2 - y**2))


def hermite(y, top):
    """The integral of 2 r T_N(y / r) r^N exp(-r^2) / sqrt(r^2 - y^2), where r^N T_N(y / r) = Re (y + i u)^N and u^2 = r^2 - y^2."""
    u2 = top**2 - y**2
    terms = (
        mp.binomial(N, 2 * j) * (-1) ** j * y ** (N - 2 * j) * mp.gammainc(j + 0.5, 0, u2) for j in range(N // 2 + 1)
    )
    return mp.exp(-(y**2)) * mp.fsum(terms)


CASES = {
    "abel": Case(
        oc.kernels.abel(),
        lambda r: np.exp(-(r**2)),
        lambda y, r: 2 * r * (r + y) ** -0.5 * mp.exp(-(r**2)),
        gaussian,
        -0.5,
        {2: 1 / 64, 6: 1 / 32},
        (1e-10, 1e-12),
    ),
    "abel_inverse_kernel": Case(
        oc.kernels.abel_inverse_kernel(),
        lambda r: r * np.exp(-(r**2)),
        lambda y, r: (r + y) ** -0.5 * r * mp.exp(-(r**2)),
        lambda y, top: gaussian(y, top) / 2,
        -0.5,
        {2: 1 / 64, 6: 1 / 32},
        (1e-10, 1e-12),
    ),
    "cormack": Case(
        oc.kernels.cormack(N),
        lambda r: r**N * np.exp(-(r**2)),
        lambda y, r: 2 * r * mp.chebyt(N, y / r) * (r + y) ** -0.5 * r**N * mp.exp(-(r**2)),
        hermite,
        -0.5,
        {2: 1 / 32, 6: 1 / 64},
        (1e-10, 1e-11),
    ),
    "erdelyi_kober": Case(
        oc.kernels.erdelyi_kober(NU),
        lambda r: np.exp(-(r**2)),
        lambda y, r: 2 * r * (r + y) ** (NU - 1) / mp.gamma(NU) * mp.exp(-(r**2)),
        lambda y, top: mp.exp(-(y**2)) * mp.gammainc(NU, 0, top**2 - y**2, regularized=True),
        NU - 1,
        {2: 1 / 32, 6: 1 / 32},
        (1e-10, 1e-13),
    ),
}


def log_grid(h):
    return oc.grids.Log(r0=TOP * math.exp(-SPAN), h=h, n=round(SPAN / h) + 1)


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of the plans below, computed in parallel: they count positions in steps, so h/2 needs those of h."""
    prefetch(
        [
            p
            for case in CASES.values()
            for k, step in [*case.steps.items(), (10, STEP_10)]
            for theta in THETAS
            for p in Sites(case.kernel, log_grid(step), order=k, theta=theta).needed()
        ]
        + [p for n in range(5) for p in Sites(oc.kernels.cormack(n), ORIGIN).needed()],
    )


def order(coarse, fine):
    return math.log2(coarse / fine)


@pytest.mark.parametrize(
    ("kernel", "formula", "q"),
    [
        (oc.kernels.abel(), lambda y, r: 2 * r / np.sqrt(r**2 - y**2), 0),
        (oc.kernels.abel_inverse_kernel(), lambda y, r: 1 / np.sqrt(r**2 - y**2), -1),
        (oc.kernels.cormack(0), lambda y, r: 2 * r / np.sqrt(r**2 - y**2), 0),
        (oc.kernels.cormack(1), lambda y, r: 2 * y / np.sqrt(r**2 - y**2), 0),
        (oc.kernels.cormack(2), lambda y, r: 2 * r * np.cos(2 * np.arccos(y / r)) / np.sqrt(r**2 - y**2), 0),
        (oc.kernels.cormack(3), lambda y, r: 2 * r * np.cos(3 * np.arccos(y / r)) / np.sqrt(r**2 - y**2), 0),
        (oc.kernels.cormack(4), lambda y, r: 2 * r * np.cos(4 * np.arccos(y / r)) / np.sqrt(r**2 - y**2), 0),
        (oc.kernels.erdelyi_kober(0.25), lambda y, r: 2 * r * (r**2 - y**2) ** -0.75 / math.gamma(0.25), -0.5),
        (oc.kernels.erdelyi_kober(2.5), lambda y, r: 2 * r * (r**2 - y**2) ** 1.5 / (0.75 * math.sqrt(math.pi)), 4),
    ],
    ids=[
        "abel",
        "abel_inverse_kernel",
        "cormack-0",
        "cormack-1",
        "cormack-2",
        "cormack-3",
        "cormack-4",
        "erdelyi_kober",
        "erdelyi_kober-2.5",
    ],
)
def test_builtins_are_their_formulas(kernel, formula, q):
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.where(R > Y, formula(Y, R), 0.0)
    assert np.allclose(kernel(Y, R), expected, rtol=1e-14, atol=0)
    assert kernel.homogeneous == q
    kernel.check_flags(np.linspace(0.05, 2.0, 9), np.linspace(0.02, 2.5, 11))


@pytest.mark.parametrize(
    ("n", "declared"),
    [(0, [oc.power(1, at=0)]), (1, []), (2, [oc.power(-1, at=0)]), (3, [oc.power(-2, at=0)])],
)
def test_cormack_declares_its_zero_or_pole_at_0(n, declared):
    """The zero of 2r for n = 0, as in abel, nothing for n = 1, and the pole of order n - 1 for n >= 2 (spec 6.5)."""
    assert [f for f in oc.kernels.cormack(n).terms[0].factors if f.at == 0] == declared


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_cormack_converges_at_y_0(n):
    """At y = 0 the kernel is 2 T_n(0), though its exponents at r = 0 add up to -n: the rule there is abel's (n = 0)."""
    f = np.exp(-(ORIGIN.r**2))
    got = oc.Conv(oc.kernels.cormack(n), ORIGIN).execute(f)[0]
    t_n = 0 if n % 2 else (-1) ** (n // 2)
    assert got == t_n * oc.Conv(oc.kernels.cormack(0), ORIGIN).execute(f)[0]
    assert abs(got - t_n * math.sqrt(math.pi) * math.erf(ORIGIN.r[-1])) < 1e-7  # 2.7e-8 for even n


@pytest.mark.parametrize(
    ("make", "value", "message"),
    [
        (oc.kernels.cormack, -1, "n must be an integer from 0 to 1,000, got -1"),
        (oc.kernels.cormack, 1.5, "n must be an integer from 0 to 1,000, got 1.5"),
        (oc.kernels.cormack, True, "n must be an integer from 0 to 1,000, got True"),
        (oc.kernels.cormack, 1001, "n must be an integer from 0 to 1,000, got 1001"),
        pytest.param(oc.kernels.cormack, 10**400, "n must be an integer from 0 to 1,000", id="cormack-10**400"),
        (oc.kernels.erdelyi_kober, 0.0, "nu must be a positive finite number, got 0.0"),
        (oc.kernels.erdelyi_kober, np.inf, "nu must be a positive finite number, got inf"),
    ],
)
def test_builtins_reject(make, value, message):
    with pytest.raises(ValueError, match=message):
        make(value)


def test_cormack_takes_n_up_to_1000():
    """Past about 1000, r^n or r^(1 - n) overflows on every grid that spans a factor of 4 in r."""
    assert [f for f in oc.kernels.cormack(1000).terms[0].factors if f.at == 0] == [oc.power(-999, at=0)]


@pytest.mark.parametrize("y", [0.3, 1.7])
@pytest.mark.parametrize("name", CASES)
def test_reference_agrees_with_quadrature(name, y):
    """With r = y + u^p and p = 1 / (1 + alpha) the power at y cancels: tanh-sinh in r misses the mass next to y."""
    case = CASES[name]
    p = 1 / (1 + case.alpha)
    with mp.workdps(60):
        v, top = mp.mpf(y), mp.mpf(2.5)
        quad = p * mp.quad(lambda u: case.smooth(v, v + u**p), [0, (top - v) ** (1 / p)])
        assert abs(case.reference(v, top) / quad - 1) < 1e-31


def errors(case, h, k, theta):
    """The largest errors near the grid start, near its end and away from both, relative to the output or to sum |K f|."""
    grid = log_grid(h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta)
    inside = conv.y < grid.r[-1]
    y, f = conv.y[inside], case.data(grid.r)
    with mp.workdps(30):
        top = mp.mpf(grid.r[-1])
        exact = np.array([float(case.reference(mp.mpf(v), top)) for v in y])
    size = np.abs(case.kernel(y[:, None], grid.r[None, :]) * f) @ (grid.h * grid.r)
    error = np.abs(conv.execute(f)[inside] - exact) / np.maximum(np.abs(exact), size)
    t = np.log(y / grid.r0)
    start, end = t <= D, t >= SPAN - D
    return error[start].max(), error[end].max(), error[~(start | end)].max()


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6])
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


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("name", CASES)
def test_order_10_is_held_to_tolerances(name, theta):
    """At order 10 on Log the errors approach their order so slowly that rounding sets in first (criterion 3)."""
    start, end, far = errors(CASES[name], STEP_10, 10, theta)
    assert start < CASES[name].tolerances[0]
    assert end < CASES[name].tolerances[0]
    assert far < CASES[name].tolerances[1]
