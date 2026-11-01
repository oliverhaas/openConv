import pytest

import openconv as oc
from openconv.weights import stored

K, U = oc.kernels, oc.grids.Uniform
GRID = U(h=1 / 64, n=60, start=0.5 / 64)


def planner(conv):
    return next(line for line in conv.summary().splitlines() if line.startswith("planner: "))


def logged():
    return oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y, logs=1)), support="r > y")


@pytest.mark.parametrize(
    ("kernel", "grid", "options", "expected"),
    [
        (K.abel, oc.grids.Log(r0=1e-3, h=0.05, n=40), {}, "planner: Python (a mapped grid)"),
        (K.abel, GRID, {"order": 0}, "planner: Python (order 0)"),
        (lambda: K.cormack(2), GRID, {}, "planner: Python (a kernel of several terms)"),
        (K.hilbert, U(h=0.05, n=41, start=-1), {"output_shift": 0.5}, "planner: Python (a difference kernel)"),
        (logged, GRID, {"order": 2}, "planner: Python (log factors)"),
        (
            K.running_integral,
            U(h=0.05, n=21),
            {"data": oc.Form(oc.power(1, at=0))},
            "planner: Python (a data or result form)",
        ),
    ],
)
def test_summary_says_why_the_python_planner_took_a_plan(kernel, grid, options, expected):
    assert planner(oc.Conv(kernel(), grid, **options)) == expected


def test_summary_names_pure_mode_as_the_reason(monkeypatch):
    monkeypatch.setattr(stored, "PURE", True)
    assert planner(oc.Conv(K.abel(), GRID)) == "planner: Python (OPENCONV_PURE=1)"
