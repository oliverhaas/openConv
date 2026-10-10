"""Limit rows (spec Section 8): at an output where the result form is infinite, the limit of the local problem."""

import math

import numpy as np
import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

MODE_2 = oc.Kernel(  # mode -2 of openAbel, as in spec Section 8
    oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    support="r > y",
)
SQUARE = oc.Form(oc.power(-2, at=0))
GRID = oc.grids.Uniform(h=0.05, n=41)
ABEL = oc.Kernel(oc.Term(2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)), support="r > y")
MEET = oc.Kernel(oc.Term(1.0, oc.power(-0.75, at=lambda y: y)))  # meets the data point r = 1 at y = 1
DATA_1, RESULT_1 = oc.Form(oc.power(-0.75, at=1.0)), oc.Form(oc.power(-0.5, at=1.0))
INNER = [  # grids from r = 0 to 2 where y = 1 is an output, with their output shifts
    (oc.grids.Uniform(h=0.2, n=11), 0.0),
    (oc.grids.Uniform(h=0.2, n=11, start=-0.1), 0.5),  # y = 1 lies between two nodes
    (oc.grids.Log(r0=0.5, h=math.log(2) / 5, n=11), 0.0),
]


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of the plans below, computed in parallel: Conv computes what is missing one by one."""
    sites = [Sites(MEET, grid, theta=shift, data=DATA_1, result=RESULT_1) for grid, shift in INNER]
    sites += [Sites(MODE_2, GRID, data=SQUARE, result=SQUARE), Sites(ABEL, GRID, result=oc.Form(oc.power(-1, at=0)))]
    prefetch([p for s in sites for p in s.needed()])


@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_mode_minus_2_returns_twice_the_data_at_zero(backend):
    """H(0) = 2 h(0), exactly: the row is weight 2 on the node r = 0."""
    f = np.exp(-2 * GRID.r) * (1 + 2 * GRID.r + 2 * GRID.r**2)
    got = oc.Conv(MODE_2, GRID, data=SQUARE, result=SQUARE, backend=backend).execute(f)
    assert got[0] == 2 * f[0]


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
            r"result form is zero at y = 0, an output, where g/R is infinite.*output_shift=0\.5",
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
            r"g/R is infinite at y = 0: the points that meet at r = 0 there have exponents adding up to -3",
        ),
        (
            oc.Kernel(oc.Term(1.0, oc.power(-0.75, at=lambda y: y, odd=True))),
            GRID,
            {"data": DATA_1, "result": RESULT_1},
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
            r"points with log factors meet at r = 0 as y nears 0",
        ),
        (
            oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y, odd=True))),
            oc.grids.Uniform(h=0.05, n=41, start=-1.025),  # outputs between nodes: none sits on a grid end
            {"theta": 0.5, "data": oc.Form(oc.power(-0.5, at=0.0)), "result": oc.Form(oc.power(-0.5, at=0.0))},
            NotImplementedError,
            r"principal values are not implemented",
        ),
    ],
    ids=["zero", "zero-shifted", "log", "zero-away", "faster", "sides", "logs-meet", "principal-value"],
)
def test_limit_rows_reject(kernel, grid, kwargs, error, message):
    with pytest.raises(error, match=message):
        Sites(kernel, grid, **kwargs)
