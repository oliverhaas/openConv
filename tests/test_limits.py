"""Limit rows (spec Section 8): at an output where the result form is infinite, the limit of the local problem."""

import math

import numpy as np
import pytest

import openconv as oc
from openconv.backends.fmm import FMM
from openconv.core import CoreFMM
from openconv.trapezoid import Sites
from openconv.weights import prefetch

MODE_2 = oc.Kernel(  # mode -2 of openAbel, as in spec Section 8
    oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    support="r > y",
)
SQUARE = oc.Form(oc.power(-2, at=0))
GRID = oc.grids.Uniform(h=0.05, n=41)
FAR = oc.grids.Uniform(h=20 / 1024, n=1025)  # enough nodes for far pairs in the FMM, output 0 among them
STEPS = oc.grids.Uniform(h=0.2, n=11)  # r = 0 to 2, y = 1 is output 5
ABEL = oc.Kernel(oc.Term(2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)), support="r > y")
MEET = oc.Kernel(oc.Term(1.0, oc.power(-0.75, at=lambda y: y)))  # meets the data point r = 1 at y = 1
ROOT = oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y)))
DATA_1, RESULT_1 = oc.Form(oc.power(-0.75, at=1.0)), oc.Form(oc.power(-0.5, at=1.0))
INNER = [  # grids from r = 0 to 2 where y = 1 is an output, with their output shifts
    (oc.grids.Uniform(h=0.2, n=11), 0.0),
    (oc.grids.Uniform(h=0.2, n=11, start=-0.1), 0.5),  # y = 1 lies between two nodes
    (oc.grids.Log(r0=0.5, h=math.log(2) / 5, n=11), 0.0),
]
ROUNDING = [  # exponents that carry rounding on STEPS: kernel, data and result forms, the output, and the limit over f
    (
        oc.kernels.riemann_liouville(0.3),
        oc.Form(oc.power(-0.5, at=0)),
        oc.Form(oc.power(0.3 - 0.5, at=0)),
        0,
        math.gamma(0.5) / math.gamma(0.8),
    ),
    (
        oc.kernels.riemann_liouville(1 / 3),
        oc.Form(oc.power(-0.5, at=0)),
        oc.Form(oc.power(1 / 3 - 0.5, at=0)),
        0,
        math.gamma(0.5) / math.gamma(1 / 3 + 0.5),
    ),
    (
        oc.kernels.riesz(0.7),
        oc.Form(oc.power(-0.7, at=1.0)),
        oc.Form(oc.power(-0.4, at=1.0)),
        5,
        math.gamma(0.3) ** 2 / math.gamma(0.6) + 2 * math.gamma(0.3) * math.gamma(0.4) / math.gamma(0.7),
    ),
]


def root(y):
    with np.errstate(invalid="ignore"):
        return np.sqrt(y)


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of the plans below, computed in parallel: Conv computes what is missing one by one."""
    sites = [Sites(MEET, grid, theta=shift, data=DATA_1, result=RESULT_1) for grid, shift in INNER]
    sites += [Sites(MODE_2, GRID, data=SQUARE, result=SQUARE), Sites(ABEL, GRID, result=oc.Form(oc.power(-1, at=0)))]
    sites += [Sites(kernel, STEPS, data=data, result=result) for kernel, data, result, _, _ in ROUNDING]
    sites += [Sites(ROOT, STEPS)]
    prefetch([p for s in sites for p in s.needed()])


@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_mode_minus_2_returns_twice_the_data_at_zero(backend):
    """H(0) = 2 h(0), exactly: the row is weight 2 on the node r = 0, and T's row is zero, its far field too."""
    f = np.exp(-2 * FAR.r) * (1 + 2 * FAR.r + 2 * FAR.r**2)
    conv = oc.Conv(MODE_2, FAR, data=SQUARE, result=SQUARE, backend=backend)
    if backend == "fmm":
        fmm = conv._backend  # noqa: SLF001
        if isinstance(fmm, FMM):
            assert sum(len(far.a) for far in fmm.far) > 0
        else:
            assert isinstance(fmm, CoreFMM)
            assert sum(len(group["b"]) for level in fmm.far for group in level) > 0
    assert conv.execute(f)[0] == 2 * f[0]


@pytest.mark.parametrize(("grid", "shift"), INNER, ids=["on-a-node", "between-nodes", "log-grid"])
def test_inner_limit_is_the_scaled_integral_times_the_data(grid, shift):
    """|y - 1|^(1/2) int |r - y|^(-3/4) |r - 1|^(-3/4) f(r) dr tends to f(1) times the integral over the whole line
    of |s|^(-3/4) |s - 1|^(-3/4), which is B(1/4, 1/4) + 2 B(1/2, 1/4), from either side."""
    f = 1 + grid.r + grid.r**2
    got = oc.Conv(MEET, grid, output_shift=shift, data=DATA_1, result=RESULT_1).execute(f)
    beta = math.gamma(0.25) ** 2 / math.gamma(0.5) + 2 * math.gamma(0.5) * math.gamma(0.25) / math.gamma(0.75)
    y = grid.shifted(shift).r
    i = int(np.argmin(np.abs(y - 1)))
    assert got[i] == pytest.approx(3 * beta, rel=1e-14)


@pytest.mark.slow
def test_limit_at_the_last_output_takes_the_integral_below_it():
    """At y = 2, the grid end, the range of the scaled integral is the half line below 0: B(1/4, 1/4) + B(1/2, 1/4)."""
    f = 1 + GRID.r + GRID.r**2
    got = oc.Conv(MEET, GRID, data=oc.Form(oc.power(-0.75, at=2.0)), result=oc.Form(oc.power(-0.5, at=2.0))).execute(f)
    beta = math.gamma(0.25) ** 2 / math.gamma(0.5) + math.gamma(0.5) * math.gamma(0.25) / math.gamma(0.75)
    assert got[-1] == pytest.approx(beta * f[-1], rel=1e-14)


@pytest.mark.parametrize(
    ("kernel", "data", "result", "i", "expected"),
    ROUNDING,
    ids=["start-tenths", "start-thirds", "inner-tenths"],
)
def test_limit_rows_take_exponents_that_carry_rounding(kernel, data, result, i, expected):
    """J^nu of r^(-1/2) f(r) over y^(nu - 1/2) tends to Gamma(1/2) / Gamma(nu + 1/2) f(0), and Riesz's potential of
    |r - 1|^(-0.7) f(r) to the integral over the line of |s|^(-0.7) |s - 1|^(-0.7) times f(1)."""
    f = 1 + STEPS.r + STEPS.r**2
    got = oc.Conv(kernel, STEPS, data=data, result=result).execute(f)
    assert got[i] == pytest.approx(expected * f[i], rel=1e-14)


@pytest.mark.parametrize("alphas", [(0.5, -0.5), (0.3, -0.1, -0.2)], ids=["halves", "tenths"])
def test_result_form_is_finite_where_its_exponents_add_up_to_zero(alphas):
    """R is 1 near y = 1, though the floats 0.3, -0.1 and -0.2 add up to -2.8e-17."""
    f = 1 + STEPS.r + STEPS.r**2
    got = oc.Conv(ROOT, STEPS, result=oc.Form(*(oc.power(a, at=1.0) for a in alphas))).execute(f)
    assert got[5] == pytest.approx(12.8, rel=1e-14)  # the integral of |u|^(-1/2) (3 + 3 u + u^2) from -1 to 1


def test_limit_row_is_zero_where_g_grows_slower_than_r():
    """At y = 0 the integral of 2 f(r) / sqrt(r^2 - y^2) grows like log y, slower than R = 1/y."""
    got = oc.Conv(ABEL, GRID, result=oc.Form(oc.power(-1, at=0))).execute(np.exp(-GRID.r))
    assert got[0] == 0.0
    assert np.all(got[1:-1] > 0)  # at y = L the range is empty


@pytest.mark.parametrize(
    ("kernel", "grid", "kwargs", "error", "message"),
    [
        (
            oc.Kernel(oc.Term(1.0)),
            GRID,
            {"result": oc.Form(oc.power(2, at=0.0))},
            ValueError,
            r"result form is zero at y = 0, an output, where the plan does not take the limit of g/R.*output_shift=0\.5",
        ),
        (
            oc.Kernel(oc.Term(1.0)),
            oc.grids.Uniform(h=0.25, n=9),
            {"theta": 0.5, "result": oc.Form(oc.power(2, at=0.375))},
            ValueError,
            r"result form is zero at y = 0\.375.*output_shift=0 moves",
        ),
        (
            oc.Kernel(oc.Term(1.0)),
            GRID,
            {"result": oc.Form(oc.log(at=0.0))},
            NotImplementedError,
            r"log factor at y = 0, an output",
        ),
        (
            oc.Kernel(oc.Term(1.0)),
            oc.grids.Uniform(h=0.25, n=9, start=0.5),
            {"result": oc.Form(oc.log(at=0.0))},
            ValueError,
            r"zero or not finite at y = 1, away from its points",
        ),
        (
            MODE_2,
            GRID,
            {"data": SQUARE, "result": oc.Form(oc.power(-1, at=0))},
            ValueError,
            (
                r"g/R is infinite at y = 0: the points that meet at r = 0 there have exponents adding up to -3, .* faster"
                r" than R: R with exponents adding up to -2 at y = 0 takes this growth, or an output_shift such as"
                r" output_shift=0\.5 moves"
            ),
        ),
        (
            oc.Kernel(oc.Term(1.0, oc.power(-0.75, at=lambda y: y, odd=True))),
            GRID,
            {"data": DATA_1, "result": RESULT_1},
            ValueError,
            r"g/R has no limit at y = 1: the limits from below and above differ; an output_shift such as output_shift=0\.5",
        ),
        (
            oc.Kernel(oc.Term(1.0)),
            GRID,
            {"result": oc.Form(oc.power(0.5, at=1.0, odd=True), oc.power(-0.5, at=1.0))},
            ValueError,
            r"g/R has no limit at y = 1: the limits from below and above differ",
        ),
        (
            oc.Kernel(
                oc.Term(2.0, oc.power(-0.5, at=lambda y: y, logs=1), oc.power(-0.5, at=lambda y: -y)),
                support="r > y",
            ),
            GRID,
            {"data": SQUARE, "result": SQUARE},
            NotImplementedError,
            r"points with log factors meet at r = 0 as y nears 0, .* an output_shift such as output_shift=0\.5 moves",
        ),
        (
            oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y, odd=True))),
            oc.grids.Uniform(h=0.05, n=41, start=-1.025),  # outputs between nodes: none sits on a grid end
            {"theta": 0.5, "data": oc.Form(oc.power(-0.5, at=0.0)), "result": oc.Form(oc.power(-0.5, at=0.0))},
            NotImplementedError,
            r"meet at r = \S+ in the limit row at y = 0: principal values are not implemented there, .*output_shift=0 moves",
        ),
        (
            oc.Kernel(oc.Term(1.0, oc.power(-0.3, at=lambda y: y, odd=True), oc.power(-0.7, at=lambda y: y))),
            oc.grids.Uniform(h=0.05, n=41, start=-1.025),
            {
                "theta": 0.5,
                "data": oc.Form(oc.power(-0.5, at=0.0)),
                "result": oc.Form(oc.power(-0.3, at=0.0), oc.power(-0.7, at=0.0), oc.power(0.5, at=0.0)),
            },
            NotImplementedError,
            r"meet at r = \S+ in the limit row at y = 0: principal values are not implemented there, .*output_shift=0 moves",
        ),
        (
            MODE_2,
            GRID,
            {"data": oc.Form(oc.power(-2, at=0), extra=[oc.power(0.5, at=0.12)]), "result": SQUARE},
            NotImplementedError,
            r"the limit row at y = 0 interpolates the data at r = 0, and an extra family of the data at r = 0\.12 lies",
        ),
        (
            oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=root))),
            GRID,
            {"result": oc.Form(oc.power(-0.5, at=0))},
            ValueError,
            r"the limit row at y = 0 takes the slope in y of a point with exponent -0\.5, which is not finite there",
        ),
    ],
    ids=[
        "zero",
        "zero-shifted",
        "log",
        "zero-away",
        "faster",
        "sides",
        "sides-of-r",
        "logs-meet",
        "principal-value",
        "principal-value-rounding",
        "extra-family",
        "point-without-slope",
    ],
)
def test_limit_rows_reject(kernel, grid, kwargs, error, message):
    with pytest.raises(error, match=message):
        Sites(kernel, grid, **kwargs)


def test_a_limit_row_that_reads_a_coefficient_that_is_not_finite_names_no_sampled_kernel():
    """The coefficient is nan at r = y, which T never reads off the outputs: the limit row at y = 0.7 reads it there."""
    kernel = oc.Kernel(oc.Term(lambda y, r: np.where(abs(r - y) < 1e-9, np.nan, 1.0), oc.power(-0.75, at=lambda y: y)))
    data, result = oc.Form(oc.power(-0.75, at=0.7)), oc.Form(oc.power(-0.5, at=0.7))
    with pytest.raises(ValueError, match=r"at r = 0\.7, which is nan: the coefficients must be finite where") as error:
        oc.Conv(kernel, oc.grids.Uniform(h=0.2, n=8), order=4, output_shift=0.5, data=data, result=result)
    assert "Sampled" not in str(error.value)
