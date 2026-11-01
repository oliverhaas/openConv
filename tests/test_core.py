import numpy as np
import pytest

import openconv as oc
from openconv._core import Fallback
from openconv._core.keys import encode
from openconv._core.sites import analyse
from openconv.trapezoid import Sites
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


KERNELS = {
    "12": K.abel,
    "13": K.abel_inverse_kernel,
    "14-0": lambda: K.cormack(0),
    "14-1": lambda: K.cormack(1),
    "14-3": lambda: K.cormack(3),
    "15-0.3": lambda: K.erdelyi_kober(0.3),
    "15-1.5": lambda: K.erdelyi_kober(1.5),
    "16": K.stieltjes,
}
FAST = [
    pytest.param(name, order, start, theta, n, id=f"{name}-k{order}-s{start}-t{theta}-n{n}")
    for name in KERNELS
    for order in (1, 2, 6, 10, 19)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (order + 2, 60)
]


def python_sites(name, order, start, theta, n):
    try:
        return Sites(KERNELS[name](), U(h=1 / 64, n=n, start=start / 64), order=order, theta=theta)
    except ValueError:
        return None


def groups_of(sites):
    return [
        (encode(g.problem.canon()), g.offsets, g.rows, np.frombuffer(g.values).reshape(-1, g.width)[:, :4])
        for g in sites.groups.values()
    ]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "order", "start", "theta", "n"), FAST)
def test_the_core_finds_the_sites_of_the_python_planner(name, order, start, theta, n):
    sites = python_sites(name, order, start, theta, n)
    if sites is None:
        pytest.skip("the Python planner rejects this plan")
    found = analyse(sites)
    assert len(found) == len(sites.groups)
    for g, (canon, offsets, rows, members) in enumerate(groups_of(sites)):
        assert (found.canon(g), found.offsets(g), found.rows(g)) == (canon, offsets, rows)
        np.testing.assert_array_equal(np.column_stack(found.members(g)), members)
    pairs = [(i, j) for i, left in enumerate(sites.left) for j in sorted(left)]
    assert list(zip(*found.left(), strict=True)) == pairs
    np.testing.assert_array_equal(found.plain(), np.array(sites.nodes, float).reshape(-1, 4))
    assert found.count == sites.count


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_leaves_an_exponent_past_int64_to_python():
    kernel = oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y), oc.power(1e-5, at=0)), support="r > y")
    with pytest.raises(Fallback, match="int64"):
        analyse(Sites(kernel, GRID, order=6))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_leaves_a_point_off_the_lattice_to_python():
    with pytest.raises(Fallback, match="off the lattice"):
        analyse(Sites(K.abel(), U(h=1 / 64, n=60, start=0.3 / 64), order=6))
