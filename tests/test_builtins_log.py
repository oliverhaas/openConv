"""The built-in kernels 12 to 15 (spec Sections 3, 6.5 and 14): formulas, references and orders on their grids."""

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mpmath as mp
import numpy as np
import pytest
from scipy import special

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

if TYPE_CHECKING:
    from collections.abc import Callable

Y = np.array([[0.3], [1.1], [2.0]])
R = np.array([[0.1, 0.7, 1.1, 1.6, 2.4]])
NU, N = 0.25, 3
TOP = 0.8  # the Log and Atomic grids end at r = TOP or near it
THETAS = (0.0, 0.5)
ROUNDING = 1e-14  # a finer error than this is rounding, whose ratio to the coarse one is no order
STEP_10 = 1 / 32  # at order 10 the errors reach rounding before they settle to their order: they are held to tolerances
ORIGIN = oc.grids.Uniform(h=0.1, n=13)  # a grid from r = 0, where cormack's pole and the points +-y meet at y = 0
# the cases whose orders miss on DoubleExp grids at every step pair, and 5 times their largest errors there at order 6
# and h = 1/64: at 1/32 and 1/64 abel's start and far orders at output_shift = 0.5 fall short by 0.05 and 0.3, and at
# 1/128 its errors reach rounding; erdelyi_kober's end orders stay below 5.6
OUTSIDE = {"abel": 1e-8, "abel_inverse_kernel": 1e-8, "erdelyi_kober": 1e-8}


@dataclass(frozen=True)
class Case:
    """A built-in with the data r^zero exp(-r^2), K f and its integral from y to top in mpmath, and per grid the steps
    its orders need."""

    kernel: oc.Kernel
    zero: int  # the order of the data's zero at r = 0, which Atomic grids reach and declare
    smooth: Callable  # K(y, r) f(r) / (r - y)^alpha for r > y, smooth up to r = y
    reference: Callable  # of y and top
    alpha: float  # the exponent of the site at y: criterion 2 predicts the order k + 1 + alpha
    steps: dict[str, dict[int, float]]  # the coarse steps for the orders 2 and 6, past the data resolution
    tolerances: dict[str, tuple[float, float]]  # of the largest errors near the ends and away at order 10 and step_10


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
        0,
        lambda y, r: 2 * r * (r + y) ** -0.5 * mp.exp(-(r**2)),
        gaussian,
        -0.5,
        {
            "log": {2: 1 / 64, 6: 1 / 64},
            "atomic": {2: 1 / 16, 6: 1 / 32},
            "uniform": {2: 1 / 8, 6: 1 / 16},
            "uniform_half": {2: 1 / 8, 6: 1 / 8},
            "atomic_half": {2: 1 / 8, 6: 1 / 8},
        },
        {
            "log": (1e-10, 1e-12),
            "atomic": (1e-10, 1e-12),
            "uniform": (1e-11, 1e-13),
            "uniform_half": (1e-11, 1e-13),
            "atomic_half": (1e-10, 1e-12),
        },
    ),
    "abel_inverse_kernel": Case(
        oc.kernels.abel_inverse_kernel(),
        1,
        lambda y, r: (r + y) ** -0.5 * r * mp.exp(-(r**2)),
        lambda y, top: gaussian(y, top) / 2,
        -0.5,
        {
            "log": {2: 1 / 64, 6: 1 / 64},
            "atomic": {2: 1 / 16, 6: 1 / 32},
            "uniform": {2: 1 / 8, 6: 1 / 16},
            "uniform_half": {2: 1 / 8, 6: 1 / 8},
            "atomic_half": {2: 1 / 8, 6: 1 / 8},
        },
        {
            "log": (1e-10, 1e-12),
            "atomic": (1e-10, 1e-12),
            "uniform": (1e-11, 1e-13),
            "uniform_half": (1e-11, 1e-13),
            "atomic_half": (1e-10, 1e-12),
        },
    ),
    "cormack": Case(
        oc.kernels.cormack(N),
        N,
        lambda y, r: 2 * r * mp.chebyt(N, y / r) * (r + y) ** -0.5 * r**N * mp.exp(-(r**2)),
        hermite,
        -0.5,
        {
            "log": {2: 1 / 32, 6: 1 / 64},
            "atomic": {2: 1 / 16, 6: 1 / 64},
            "uniform": {2: 1 / 8, 6: 1 / 32},
            "uniform_half": {2: 1 / 8, 6: 1 / 32},
            "atomic_half": {2: 1 / 16, 6: 1 / 64},
            "doubleexp": {2: 1 / 32, 6: 1 / 128},
        },
        {
            "log": (1e-10, 1e-11),
            "atomic": (1e-10, 1e-12),
            "uniform": (1e-10, 1e-12),
            "uniform_half": (1e-10, 1e-12),
            "atomic_half": (1e-10, 1e-11),
            "doubleexp": (1e-13, 1e-13),
        },
    ),
    "erdelyi_kober": Case(
        oc.kernels.erdelyi_kober(NU),
        0,
        lambda y, r: 2 * r * (r + y) ** (NU - 1) / mp.gamma(NU) * mp.exp(-(r**2)),
        lambda y, top: mp.exp(-(y**2)) * mp.gammainc(NU, 0, top**2 - y**2, regularized=True),
        NU - 1,
        {
            "log": {2: 1 / 32, 6: 1 / 64},
            "atomic": {2: 1 / 16, 6: 1 / 6},
            "uniform": {2: 1 / 8, 6: 1 / 16},
            "uniform_half": {2: 1 / 8, 6: 1 / 16},
            "atomic_half": {2: 1 / 8, 6: 1 / 6},
        },
        {
            "log": (1e-10, 1e-13),
            "atomic": (1e-11, 1e-13),
            "uniform": (1e-11, 1e-13),
            "uniform_half": (1e-11, 1e-13),
            "atomic_half": (1e-11, 1e-13),
        },
    ),
}


def log_grid(h):
    """The Log grid that ends at r = TOP and spans 8 in t."""
    return oc.grids.Log(r0=TOP * math.exp(-8), h=h, n=round(8 / h) + 1)


def atomic_grid(h, t0=0.0):
    """The Atomic grid with r0 = 0.01 from r = 0, or half a step from it, to about TOP: 4.375 in t."""
    return oc.grids.Atomic(r0=0.01, h=h, n=round(4.375 / h) + 1, t0=t0)


def uniform_grid(h, start=0.0):
    """The Uniform grid from r = 0, or half a step from it, over 2 in r."""
    return oc.grids.Uniform(h=h, n=round(2 / h) + 1, start=start)


def doubleexp_grid(h):
    """The DoubleExp grid that ends at r = TOP and spans 3 in t, from r near 1e-7."""
    n = round(3 / h) + 1
    t1 = float(oc.grids.double_exponential(1.0).inverse(np.array(TOP)))
    return oc.grids.DoubleExp(r0=1.0, h=h, n=n, t0=t1 - (n - 1) * h)


GRIDS = {  # and the distance in t that counts as near an end
    "log": (log_grid, 1.0),
    "atomic": (atomic_grid, 0.5),
    "uniform": (uniform_grid, 0.5),
    "uniform_half": (lambda h: uniform_grid(h, h / 2), 0.5),
    "atomic_half": (lambda h: atomic_grid(h, h / 2), 0.5),
    "doubleexp": (doubleexp_grid, 0.5),
}


def declared(case, grid):
    """The data's zero at r = 0 as a form on the grids that start at r = 0 or half a step from it, and no form on Log
    or DoubleExp."""
    return oc.Form(oc.power(case.zero, at=0)) if grid not in {"log", "doubleexp"} and case.zero else None


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of cormack on the grid from r = 0, computed in parallel: Conv computes what is missing one by one."""
    prefetch([p for n in range(5) for p in Sites(oc.kernels.cormack(n), ORIGIN).needed()])


def order(coarse, fine):
    return math.log2(coarse / fine)


def step_10(case, grid):
    """The step of the order-10 test: STEP_10, and on DoubleExp grids the fine step of the order-6 test."""
    return case.steps[grid][6] / 2 if grid == "doubleexp" else STEP_10


def prepared(name, grid):
    """Skips a case that has no orders on the grid, or computes the moments of its plans there in parallel, once."""
    if grid not in CASES[name].steps:
        pytest.skip(f"{name} misses its orders on {grid} grids: test_doubleexp_records_the_errors_outside_coverage")
    prefetched(name, grid)


@functools.cache
def prefetched(name, grid):
    """The moments of the plans of a case on a grid, per case so that no first row waits for all of them."""
    case, (make, _) = CASES[name], GRIDS[grid]
    plans = [(k, s) for k, h in case.steps[grid].items() for s in (h, h / 2)] + [(10, step_10(case, grid))]
    prefetch(
        [
            p
            for k, h in plans
            for theta in THETAS
            for p in Sites(case.kernel, make(h), order=k, theta=theta, data=declared(case, grid)).needed()
        ],
    )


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
        (oc.kernels.erdelyi_kober, 171.5, "nu must be at most 171, where 1 / Gamma[(]nu[)] is a normal float64"),
    ],
)
def test_builtins_reject(make, value, message):
    with pytest.raises(ValueError, match=message):
        make(value)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("n", [600, 1000])
def test_cormack_takes_n_up_to_1000(n):
    """Past about 1000, r^n or r^(1 - n) overflows on every grid that spans a factor of 4 in r. Below, the plan takes
    the kernel at the pairs, where the core e^u K(1, e^u) of the Toeplitz form overflows."""
    grid = oc.grids.Log(r0=0.5, h=1 / 16, n=23)
    f = np.zeros(grid.n)
    f[12] = 1.0  # away from the sites of the first outputs and from the end of the grid
    with pytest.warns(UserWarning, match="needs the last six steps to span at most"):  # far coarser than T_n needs
        conv = oc.Conv(oc.kernels.cormack(n), grid, order=2)
    g = conv.execute(f)[:5]
    y, r = grid.r[:5], grid.r[12]
    assert np.allclose(g, grid.h * r * 2 * r * np.cos(n * np.arccos(y / r)) / np.sqrt(r**2 - y**2), rtol=1e-11, atol=0)


@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(
    ("grid", "f", "exact", "rows"),
    [
        (
            oc.grids.Log(r0=8.65e-9, h=0.02, n=900),
            lambda r: np.exp(-((r / 0.02) ** 2)),
            lambda y, _end: 0.02**40 * np.exp(-((y / 0.02) ** 2)),
            slice(0, 81),
        ),
        (
            oc.grids.Log(r0=1e-6, h=0.05, n=400),
            lambda r: np.exp(-(r**2)),
            lambda y, end: np.exp(-(y**2)) * special.gammainc(20, end**2 - y**2),
            slice(0, 300),
        ),
    ],
    ids=["y-to-the-40-subnormal", "core-overflows"],
)
def test_erdelyi_kober_keeps_its_digits_where_the_toeplitz_form_leaves_the_floats(grid, f, exact, rows, backend):
    """erdelyi_kober(20) on Gaussian data, up to the grid's end: y^40 falls below the normal floats at the first outputs
    of the first grid, and e^u K(1, e^u) passes float64 on the second, where the kernel stays finite. Order 0 needs no
    moments and is exact here, since (r^2 - y^2)^19 vanishes to order 19 at r = y."""
    conv = oc.Conv(oc.kernels.erdelyi_kober(20), grid, order=0, backend=backend)
    g = conv.execute(f(grid.r))
    assert np.allclose(g[rows], exact(conv.y, grid.r[-1])[rows], rtol=1e-13, atol=0)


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


def errors(case, grid, h, k, theta):
    """The largest errors near the grid start, near its end and away from both, relative to the output or to sum |K f|.

    The outputs run from the grid start, y = 0 on the grids that reach it, to the grid end, or half a step past it,
    where the range from y up is empty and the result 0. At y = 0 the result of cormack(3) is 0, and so is the rule's
    (spec 6.5).
    """
    make, d = GRIDS[grid]
    form, grid = declared(case, grid), make(h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta, data=form)
    y, f = conv.y, grid.r**case.zero * np.exp(-(grid.r**2))
    with mp.workdps(30):
        top = mp.mpf(grid.r[-1])
        exact = np.array([float(case.reference(mp.mpf(v), top)) if v < top else 0.0 for v in y])
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.abs(case.kernel(y[:, None], grid.r[None, :]) * f)
    size = np.where(np.isfinite(terms), terms, 0.0) @ (grid.h * grid.map.dphi(grid.t))
    got = conv.execute(np.exp(-(grid.r**2)) if form else f)
    error = np.abs(got - exact) / np.maximum(np.maximum(np.abs(exact), size), np.finfo(float).tiny)
    t = np.real(grid.map.inverse(y))
    start, end = t <= grid.t[0] + d, t >= grid.t[-1] - d
    return error[start].max(), error[end].max(), error[~(start | end)].max()


@pytest.fixture(
    scope="module",
    params=["log", *(pytest.param(name, marks=pytest.mark.slow) for name in list(GRIDS)[1:])],
)
def grid(request):
    """A grid for kernels 12 to 15. Log is their natural grid, and the others run in the slow job (spec Section 14)."""
    return request.param


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6])
@pytest.mark.parametrize("name", CASES)
def test_orders_on_the_supported_grids(name, grid, k, theta):
    """Criterion 3 near each grid end and criterion 2 away from them, between the steps h and h/2."""
    prepared(name, grid)
    case = CASES[name]
    h = case.steps[grid][k]
    (start, end, far), (start_fine, end_fine, far_fine) = (errors(case, grid, s, k, theta) for s in (h, h / 2))
    assert start_fine < ROUNDING or order(start, start_fine) >= k - 0.3
    assert end_fine < ROUNDING or order(end, end_fine) >= k - 0.3
    assert far_fine < ROUNDING or order(far, far_fine) >= k + 1 + case.alpha - 0.3


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("name", CASES)
def test_order_10_is_held_to_tolerances(name, grid, theta):
    """At order 10 the errors approach their order so slowly that rounding sets in first (criterion 3)."""
    prepared(name, grid)
    start, end, far = errors(CASES[name], grid, step_10(CASES[name], grid), 10, theta)
    near, away = CASES[name].tolerances[grid]
    assert start < near
    assert end < near
    assert far < away


@pytest.mark.slow
@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("name", OUTSIDE)
def test_doubleexp_records_the_errors_outside_coverage(name, theta):
    """The cases outside the DoubleExp coverage keep its warning, and their errors at order 6 and h = 1/64."""
    case = CASES[name]
    prefetch(Sites(case.kernel, doubleexp_grid(1 / 64), order=6, theta=theta).needed())
    with pytest.warns(UserWarning, match="the accuracy tests of"):
        largest = max(errors(case, "doubleexp", 1 / 64, 6, theta))
    assert largest < OUTSIDE[name]


@pytest.mark.parametrize("theta", THETAS)
def test_stieltjes_on_doubleexp_holds_minus_y_within_reach(theta):
    """The map sends r = -y off the axis by a lift in t that shrinks with y, within reach at the first outputs."""
    grid = oc.grids.DoubleExp(r0=0.5, h=1 / 16, n=90)
    conv = oc.Conv(oc.kernels.stieltjes(), grid, output_shift=theta)
    y, got = conv.y[:12], conv.execute(np.exp(-(grid.r**2)))[:12]
    with mp.workdps(30):
        start = mp.mpf(grid.r[0])
        want = [mp.quad(lambda r, v=v: mp.exp(-(r**2)) / (r + v), [start, v, 1, mp.inf]) for v in map(mp.mpf, y)]
    assert np.max(np.abs(got / np.array(want, float) - 1)) < 1e-5


@pytest.mark.parametrize(
    ("grid", "bound"),
    [
        pytest.param(oc.grids.DoubleExp(r0=0.5, h=1 / 64, n=360), 2e-9, id="doubleexp"),
        pytest.param(oc.grids.Log(r0=1e-4, h=1 / 16, n=208), 5e-14, id="log"),
    ],
)
def test_stieltjes_holds_minus_y_within_end_reach(grid, bound):
    conv = oc.Conv(oc.kernels.stieltjes(), grid)
    pick = np.unique(np.r_[np.arange(12), np.linspace(0, conv.y.size - 1, 12).astype(int)])
    got = conv.execute(np.exp(-(grid.r**2)))[pick]
    with mp.workdps(30):
        start = mp.mpf(grid.r[0])
        want = [
            mp.quad(lambda r, v=v: mp.exp(-(r**2)) / (r + v), [start, v, 1, mp.inf]) for v in map(mp.mpf, conv.y[pick])
        ]
    assert np.max(np.abs(got / np.array(want, float) - 1)) < bound


def test_stieltjes_on_a_coarse_doubleexp_grid_holds_every_preimage():
    """Near the first node of a coarse DoubleExp grid, -y has a second preimage within reach: W holds the whole factor
    |phi(t) + y|^-1 with every preimage, so u takes none and no warning comes. The grid ends at r = 8.4, past the data."""
    grid = oc.grids.DoubleExp(r0=0.5, h=1 / 8, n=48)
    conv = oc.Conv(oc.kernels.stieltjes(), grid)
    y, got = conv.y[:12], conv.execute(np.exp(-(grid.r**2)))[:12]
    with mp.workdps(30):
        start, top = mp.mpf(grid.r[0]), mp.mpf(grid.r[-1])
        want = [mp.quad(lambda r, v=v: mp.exp(-(r**2)) / (r + v), [start, v, 1, top]) for v in map(mp.mpf, y)]
    assert np.max(np.abs(got / np.array(want, float) - 1)) < 1e-7


def test_a_kernel_with_a_positive_power_at_minus_y_still_warns():
    """A shape holds negative powers only: u takes the second preimage of a positive one, with the warning."""
    kernel = oc.Kernel(oc.Term(1.0, oc.power(0.5, at=lambda y: -y)))
    with pytest.warns(UserWarning, match="second preimage"):
        oc.Conv(kernel, oc.grids.DoubleExp(r0=0.5, h=1 / 8, n=40))


def test_a_kernel_with_a_power_below_minus_one_at_minus_y_still_warns():
    """A shape holds powers from -1 to 0 only: below -1, u would take phi^(p + 1) steep near the start."""
    kernel = oc.Kernel(oc.Term(1.0, oc.power(-3, at=lambda y: -y)))
    with pytest.warns(UserWarning, match="second preimage"):
        oc.Conv(kernel, oc.grids.DoubleExp(r0=0.5, h=1 / 8, n=48))


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    ("grid", "scale", "count"),
    [(oc.grids.DoubleExp(r0=0.5, h=1 / 16, n=96), 1, 12), (oc.grids.Log(r0=0.1, h=1 / 2, n=17), 50, 17)],
)
def test_a_power_below_minus_one_at_minus_y_keeps_its_digits_near_the_start(grid, scale, count):
    """|r + y|^-3 against e^(-r / scale) over the grid: e^(y / s) s^-2 Gamma(-2, a / s, b / s) with s the scale."""
    kernel = oc.Kernel(oc.Term(1.0, oc.power(-3, at=lambda y: -y)))
    conv = oc.Conv(kernel, grid)
    got = conv.execute(np.exp(-grid.r / scale))[:count]
    with mp.workdps(30):
        a, b, s = mp.mpf(grid.r[0]), mp.mpf(grid.r[-1]), mp.mpf(scale)
        want = [mp.exp(v / s) / s**2 * mp.gammainc(-2, (v + a) / s, (v + b) / s) for v in map(mp.mpf, conv.y[:count])]
    assert np.max(np.abs(got / np.array(want, float) - 1)) < 3e-3


@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("name", ["abel", "abel_inverse_kernel", "erdelyi_kober"])
def test_kernels_with_minus_y_plan_on_doubleexp_at_a_coarse_step(name):
    """At h = 1/16 the point -y comes within reach at the first outputs, where M8b raised."""
    assert max(errors(CASES[name], "doubleexp", 1 / 16, 6, 0.0)) < 1e-5
