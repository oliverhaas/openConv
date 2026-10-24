"""The listing of the meeting points that summary prints (spec Section 8): where declared points meet, and how."""

import pytest

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

GRID = oc.grids.Uniform(h=0.25, n=9)  # from 0 to 2
LINE = oc.grids.Uniform(h=0.25, n=17, start=-2.0)
FINE = oc.grids.Uniform(h=0.05, n=41)  # the absorbers of an extra family take more nodes than GRID has
MODE_2 = oc.Kernel(  # mode -2 of openAbel, as in spec Section 8
    oc.Term(lambda _y, _r: 2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    support="r > y",
)
SQUARE = oc.Form(oc.power(-2, at=0))
PAIR = oc.Form(oc.power(-2, at=1j))  # the data 1 / (1 + r^2)
CURVED = oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y**2)))
HEADER = "meeting points (spec 8), where the result can carry the terms |y - y*|^e:"
SQRT = "e = 1/2, 3/2, 5/2, 7/2, 9/2, 11/2; warning: no family declared"
LOGS = "e = 0 log, 1 log, 2 log, 3 log, 4 log, 5 log; warning: no family declared"
EVEN = "e = 0 log, 2 log, 4 log, 6 log, 8 log, 10 log for the pair; warning: no family declared"
PLANS = {
    "limit-row": (MODE_2, GRID, 0.0, SQUARE, oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)])),
    "complex-pinch": (oc.kernels.abel(), GRID, 0.0, PAIR, oc.Form(extra=[oc.power(-1, at=1j)])),
    "complex-kernel-point": (oc.kernels.lorentzian(1.0), GRID, 0.0, PAIR, None),
    "full-line": (oc.kernels.hilbert(), LINE, 0.5, PAIR, None),
    "not-affine": (CURVED, GRID, 0.5, None, None),
    "data-family": (oc.kernels.running_integral(), FINE, 0.0, oc.Form(extra=[oc.power(-0.5, at=0.33)]), None),
    "fractional-result": (  # 1/R has the order 1/5 at 0.5, so g_0 / R adds |y - 0.5|^(1/5 + m)
        oc.Kernel(oc.Term(1.0, oc.power(-0.6, at=lambda y: y))),
        FINE,
        0.0,
        oc.Form(oc.power(-0.6, at=0.5)),
        oc.Form(oc.power(-0.2, at=0.5)),
    ),
}
FIFTHS = "e = 2/5, 7/5, 12/5, 17/5, 22/5, 27/5; warning: no family declared"


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of the plans below, computed in parallel: Conv computes what is missing one by one."""
    sites = [Sites(k, g, theta=s, data=d, result=r) for k, g, s, d, r in PLANS.values()]
    prefetch([p for s in sites for p in s.needed()])


def listing(conv: oc.Conv) -> list[str]:
    """The lines of the summary of a plan from its listing of the meeting points to its plan time."""
    lines = conv.summary().splitlines()
    marks = [i for i, line in enumerate(lines) if line.startswith(("meeting points", "plan time"))]
    return lines[marks[0] : marks[-1]]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "limit-row",
            [
                (
                    "  y* = 0: kernel points y and -y, data point 0, support r > y; e = 0, 1, 2 log, 3 log, 4 log, 5 log;"
                    " declared 4 log"
                ),
                f"  y* = 2: kernel point y, grid end 2, support r > y; {SQRT}",
            ],
        ),
        (
            "complex-pinch",
            [
                (
                    "  y* = 0: kernel points 0, y and -y, support r > y; e = 1 log, 2 log, 3 log, 4 log, 5 log, 6 log;"
                    " warning: no family declared"
                ),
                f"  y* = 2: kernel point y, grid end 2, support r > y; {SQRT}",
                (
                    "  y* = 1j: kernel point y, data point 1j, support r > y; e = -1, 1, 3, 5, 7, 9 for the pair;"
                    " declared -1"
                ),
            ],
        ),
        (
            "complex-kernel-point",
            [
                f"  y* = 1j: kernel point y - 1j, grid end 0; {EVEN}",
                f"  y* = 2+1j: kernel point y - 1j, grid end 2; {EVEN}",
                (
                    "  y* = 2j: kernel point y - 1j, data point 1j; e = -2, 0, 2, 4, 6, 8 for the pair;"
                    " warning: no family declared"
                ),
            ],
        ),
        (
            "full-line",
            [
                f"  y* = -2: kernel point y, grid end -2; {LOGS}",
                f"  y* = 2: kernel point y, grid end 2; {LOGS}",
                (
                    "  y* = 1j: kernel point y, data point 1j; e = -2, 0, 2, 4, 6, 8 for the pair;"
                    " warning: no family declared"
                ),
            ],
        ),
        ("not-affine", ["  a kernel point is not a y + b with real a, so its meetings are not predicted"]),
        ("data-family", [f"  y* = 0.33: data point 0.33, support r < y; {SQRT}"]),
        (
            "fractional-result",
            [
                f"  y* = 0: kernel point y, grid end 0; {FIFTHS}",
                (
                    "  y* = 0.5: kernel point y, data point 0.5; e = 0, 1/5, 1, 6/5, 2, 11/5, 3, 16/5, 4, 21/5, 5, 26/5;"
                    " warning: no family declared"
                ),
                f"  y* = 2: kernel point y, grid end 2; {FIFTHS}",
            ],
        ),
    ],
    ids=list(PLANS),
)
def test_summary_lists_the_meeting_points(name, expected):
    kernel, grid, shift, data, result = PLANS[name]
    conv = oc.Conv(kernel, grid, output_shift=shift, data=data, result=result)
    assert listing(conv) == [HEADER, *expected]


def test_summary_lists_no_meeting_points_where_none_are_declared():
    assert listing(oc.Conv(oc.kernels.gaussian(0.5), GRID)) == ["meeting points (spec 8): none"]


def test_a_log_at_a_grid_end_takes_no_second_log():
    """log|r - y| meets the ends like (r - y) log|r - y| integrated: one log, as its power is a polynomial."""
    terms = "e = 1 log, 2 log, 3 log, 4 log, 5 log, 6 log; warning: no family declared"
    assert listing(oc.Conv(oc.kernels.logarithmic(), GRID)) == [
        HEADER,
        f"  y* = 0: kernel point y, grid end 0; {terms}",
        f"  y* = 2: kernel point y, grid end 2; {terms}",
    ]


def test_a_slope_past_the_floats_over_the_outputs_meets_a_grid_end():
    """1.05e306 y + 0.5 moves by 2e308 over the outputs from -95 to 105, past the largest float. The fit rounds 0.5
    away, and the meeting with the other end lies as near y = 0, so as the same y*."""
    kernel = oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: 1.05e306 * y + 0.5)))
    conv = oc.Conv(kernel, oc.grids.Uniform(h=10.0, n=21, start=-100.0), output_shift=0.5)
    found = [line.split(";")[0] for line in listing(conv)[1:]]
    assert found == ["  y* = -9.52381e-305: kernel point 1.05e+306y, grid end -100"]


def test_the_fold_of_a_folded_plan_is_no_grid_end():
    """Under parity the images go on below the first node, so only the last one meets the kernel points."""
    grid = oc.grids.Log(r0=1e-3, h=1 / 16, n=129)
    conv = oc.Conv(oc.kernels.lorentzian(1.0), grid, parity="even")
    assert listing(conv) == [HEADER, f"  y* = 2.98096+1j: kernel point y - 1j, grid end 2.98096; {EVEN}"]
