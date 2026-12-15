"""What backend "auto" keeps (M11b, Section 5.3): running sums, a far field within the cap, dense, or an error."""

import copy
import tracemalloc
from functools import partial

import numpy as np
import pytest
from test_fmm import BUILT_INS, EPS, NONE, data, rule
from test_h2 import standing
from test_separable import PRODUCTS

import openconv as oc
from openconv import backends, core
from openconv._core import Fallback, OverBudgetError
from openconv._core import fmm as core_fmm
from openconv._core import h2 as core_h2
from openconv._core.kernel import describe
from openconv.backends import AUTO_MAX_BYTES, Points, cap, choose
from openconv.backends import fmm as python_fmm
from openconv.backends.fmm import FMM
from openconv.backends.separable import Separable
from openconv.kernels import builtin
from openconv.memory import held
from openconv.weights import stored

compiled = pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
PLANNERS = [pytest.param("core", marks=compiled), "Python"]
KEPT = {
    **dict.fromkeys(
        ["riesz", "hilbert", "finite-hilbert", "abel", "abel-inverse", "cormack", "kramers-kronig", "stieltjes"],
        "CoreH2",
    ),
    "thin-disc": "CoreH2",
    **dict.fromkeys(
        ["gaussian", "riemann-liouville", "logarithmic", "erdelyi-kober", "abel-sinh", "gaussian-sinh", "lorentzian"],
        "CoreFMM",
    ),
    "soft-coulomb": "CoreFMM",
}


def rough(y, r):
    """Values with no pattern, which no far field can compress."""
    x = np.sin(12.9898 * y + 78.233 * r) * 43758.5453
    return x - np.floor(x) - 0.5


def plan(n, backend="auto"):
    grid = oc.grids.Uniform(h=1 / 64, n=n, start=0.5 / 64)
    return oc.Conv(oc.Kernel(oc.Term(rough)), grid, order=0, backend=backend)


@compiled
@pytest.mark.parametrize("name", BUILT_INS)
def test_auto_keeps_running_sums_on_products_and_a_far_field_on_the_other_built_ins(name):
    kernel, grid, theta = BUILT_INS[name]
    sites = core.CoreSites(kernel, grid, order=0, theta=theta)
    points = sites.rule().points
    backend = core.choose("auto", describe(sites), points, EPS)
    assert type(backend).__name__ == KEPT.get(name, "CoreSeparable")
    assert (name in KEPT) != (name in PRODUCTS)
    assert held(backend) <= cap(points)


@pytest.mark.parametrize("name", ["exponential", "multipole", "gaussian", "abel", "soft-coulomb"])
def test_auto_in_the_python_planner_keeps_running_sums_on_products_and_else_the_fmm(name):
    backend = choose("auto", rule(*BUILT_INS[name]), EPS)
    assert isinstance(backend, Separable if name in PRODUCTS else FMM)


def test_auto_sums_a_fast_wave_at_100000_nodes_within_2_gb():
    """The FMM needs more memory than that on this wave."""
    points = standing(100.0, 100_000)
    tracemalloc.start()
    try:
        backend = choose("auto", points, EPS)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert isinstance(backend, Separable)
    assert peak < 2e9


@pytest.mark.parametrize(
    ("planner", "tried"),
    [pytest.param("core", "both the FMM and the H²", marks=compiled), ("Python", "the FMM")],
    ids=["core", "Python"],
)
def test_auto_raises_where_every_far_field_passes_the_cap(planner, tried, monkeypatch):
    monkeypatch.setattr(stored, "PURE", planner == "Python")
    message = rf"T needs more than 20 kB per node at n = 2600 \(52 MB\) with {tried}, so backend=\"auto\" stopped"
    with pytest.raises(ValueError, match=message):
        plan(2600)


@pytest.mark.parametrize(
    ("planner", "tried"),
    [pytest.param("core", "both the FMM and the H²", marks=compiled), ("Python", "the FMM")],
    ids=["core", "Python"],
)
def test_auto_takes_dense_up_to_2500_nodes_where_every_far_field_holds_more(planner, tried, monkeypatch):
    monkeypatch.setattr(stored, "PURE", planner == "Python")
    conv = plan(2100)
    assert "T: dense, a 2,100 x 2,100 matrix" in conv.summary()
    assert f"; auto took it because {tried} would hold more" in conv.summary()


@pytest.mark.parametrize("planner", PLANNERS)
def test_auto_names_a_term_that_is_not_finite_before_the_cap(planner, monkeypatch):
    def holed(y, r):
        return np.where((np.abs(y - r) > 1) & (np.minimum(y, r) > 2) & (np.maximum(y, r) < 60), np.nan, 1.0)

    monkeypatch.setattr(stored, "PURE", planner == "Python")
    with pytest.raises(ValueError, match="kernel is NaN at"):
        oc.Conv(oc.Kernel(oc.Term(holed)), oc.grids.Uniform(h=1 / 64, n=4000), order=0)


@pytest.mark.parametrize("planner", PLANNERS)
def test_a_named_backend_has_no_cap(planner, monkeypatch):
    monkeypatch.setattr(stored, "PURE", planner == "Python")
    assert held(vars(plan(2600, "fmm"))["_backend"]) > 2600 * AUTO_MAX_BYTES


def fmm_case(name, planner):
    """The points of a built-in, and the FMM on them within a budget."""
    kernel, grid, theta = BUILT_INS[name]
    if planner == "Python":
        points = rule(kernel, grid, theta)
        return points, lambda budget=None: FMM(points, EPS, budget)
    sites = core.CoreSites(kernel, grid, order=0, theta=theta)
    points = sites.rule().points
    return points, lambda budget=None: core.CoreFMM(describe(sites), points, EPS, budget)


@pytest.mark.parametrize("planner", PLANNERS)
@pytest.mark.parametrize("name", ["abel", "gaussian-sinh"])  # shared operators, and rates of their own
def test_a_budget_it_meets_leaves_the_fmm_as_without(name, planner):
    points, make = fmm_case(name, planner)
    plain, f = make(), data(len(points.sources))
    assert np.array_equal(make(held(plain)).apply(f), plain.apply(f))


def test_the_fmm_of_scattered_points_counts_no_zero_weights():
    r, weights = np.arange(1024) / 64, np.ones(1024)
    weights[::2] = 0
    points = Points(r, r, weights, rough, NONE)
    size = held(FMM(points, EPS))
    assert held(FMM(points, EPS, size)) == size


@pytest.mark.parametrize("planner", PLANNERS)
@pytest.mark.parametrize("name", ["abel", "gaussian-sinh"])
def test_the_fmm_stops_before_its_near_blocks_where_its_operators_pass_the_budget(name, planner, monkeypatch):
    def fail(*_args):
        raise AssertionError

    _, make = fmm_case(name, planner)
    for place in (python_fmm, core_fmm):
        for blocks in ("blocks", "diagonals"):
            monkeypatch.setattr(place, blocks, fail)
    with pytest.raises(OverBudgetError):
        make(10_000)


@pytest.mark.parametrize("planner", PLANNERS)
def test_the_fmm_of_a_kernel_with_no_pattern_stops_above_its_leaves(planner, monkeypatch):
    """Split pairs hold at least a block each, so the levels below need no test."""
    grid = oc.grids.Uniform(h=1 / 64, n=4096, start=0.5 / 64)
    sites = core.CoreSites(oc.Kernel(oc.Term(rough)), grid, order=0, theta=0.0)
    points, seen, place = sites.rule().points, [], FMM if planner == "Python" else core_fmm
    admit = place.admit

    def record(*args):  # once a level, from 0 to the depth
        seen.append((args[0].tree if planner == "Python" else args[1]).depth)
        return admit(*args)

    monkeypatch.setattr(place, "admit", record)
    make = FMM if planner == "Python" else partial(core.CoreFMM, describe(sites))
    with pytest.raises(OverBudgetError):
        make(points, EPS, 4096 * 2000)
    assert len(seen) <= seen[0]


@compiled
def test_auto_keeps_the_h2_where_only_the_fmm_passes_the_cap(monkeypatch):
    kernel, grid, theta = BUILT_INS["kramers-kronig"]
    sites = core.CoreSites(kernel, grid, order=0, theta=theta)
    points, kern = sites.rule().points, describe(sites)
    sizes = [held(make(kern, points, EPS)) // len(points.targets) for make in (core.CoreH2, core.CoreFMM)]
    assert sizes[0] < sizes[1]
    monkeypatch.setattr(backends, "AUTO_MAX_BYTES", sum(sizes) // 2)
    backend = core.choose("auto", kern, points, EPS)
    assert isinstance(backend, core.CoreH2)
    assert (backend.against or "").startswith("auto kept it against the FMM, stopped past ")


@compiled
def test_auto_goes_to_the_python_planner_where_the_fmm_passes_the_cap_and_the_core_builds_no_h2(monkeypatch):
    def refuse(*_args):
        raise Fallback("a probe")

    monkeypatch.setattr(core_h2, "setup", refuse)
    with pytest.raises(ValueError, match="with the FMM, so"):
        plan(2600)


@pytest.mark.parametrize("planner", PLANNERS)
def test_summary_says_why_auto_took_running_sums(planner, monkeypatch):
    monkeypatch.setattr(stored, "PURE", planner == "Python")
    grid = oc.grids.Uniform(h=1 / 64, n=2100)
    conv = oc.Conv(builtin.exponential(2.0), grid, order=0, backend="auto")
    for text in (conv.summary(), copy.deepcopy(conv).summary()):
        line = next(line for line in text.splitlines() if line.startswith("T: running sums, "))
        assert line.endswith("; auto took them because the kernel passed the check")
