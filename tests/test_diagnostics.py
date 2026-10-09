"""Diagnostics (spec Section 13): the warnings where the grid does not suit a kernel and conv.summary()."""

import warnings

import numpy as np
import pytest

import openconv as oc
from openconv.kernels import Fitted
from openconv.trapezoid import Sites
from openconv.weights import cache, prefetch

UNIFORM = oc.grids.Uniform(h=1 / 32, n=97)  # from 0 to 3
LOG = oc.grids.Log(r0=1e-3, h=1 / 16, n=129)  # from 1e-3 to 2.98
HALF = 1 / 32  # t0 of the Sinh grids of step 1/16 that start half a step from r = 0
NEAR = oc.grids.Uniform(h=0.125, n=17)  # steps far above the distance 0.01 of the points below from the axis
AXIS = [oc.kernels.lorentzian(0.01), oc.kernels.soft_coulomb(0.01)]
MULTIPOLE = {  # the grids of the multipole warnings, by their step h
    "log": lambda h: oc.grids.Log(r0=0.01, h=h, n=9),
    "atomic": lambda h: oc.grids.Atomic(r0=1.0, h=h, n=9),
}


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments that no table holds, computed in parallel: Conv computes what is missing one by one. Points near
    the axis have moments of their own, and so has each site of an Atomic grid."""
    plans = [
        *((kernel, NEAR) for kernel in AXIS),
        *((oc.kernels.multipole(10), MULTIPOLE["atomic"](h)) for h in (0.03, 0.0306)),
    ]
    prefetch([p for kernel, grid in plans for p in Sites(kernel, grid, order=6).needed()])


def quiet(kernel, grid, **options):
    """The plan, with every warning raised as an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return oc.Conv(kernel, grid, **options)


@pytest.mark.parametrize(
    ("kernel", "grid", "options", "match"),
    [
        (oc.kernels.gaussian(0.5), oc.grids.Log(r0=0.01, h=0.05, n=101), {}, "gaussian.* cover Uniform grids, not"),
        (oc.kernels.abel(), oc.grids.Sinh(r0=0.1, h=1 / 16, n=65), {}, "abel.* cover Log grids, .* not this Sinh"),
        (
            oc.kernels.kramers_kronig(),
            oc.grids.Uniform(h=0.1, n=17, start=0.05),
            {"output_shift": 0.5},
            "kramers_kronig.* Uniform grids from r = 0 and Sinh .* not this Uniform grid from r = 0.05",
        ),
        (oc.kernels.hilbert(), LOG, {"output_shift": 0.5}, "hilbert.* cover Uniform grids, not this Log grid"),
    ],
    ids=["gaussian-log", "abel-sinh", "kramers_kronig-half", "hilbert-log"],
)
def test_builtins_warn_on_grids_their_accuracy_tests_do_not_cover(kernel, grid, options, match):
    with pytest.warns(UserWarning, match=f"the accuracy tests of {match}"):
        oc.Conv(kernel, grid, **options)


@pytest.mark.parametrize(
    ("kernel", "grid", "options"),
    [
        (oc.kernels.abel(), oc.grids.Uniform(h=1 / 16, n=65), {}),
        (oc.kernels.abel(), oc.grids.Uniform(h=1 / 16, n=65, start=1 / 32), {}),
        (oc.kernels.lorentzian(0.1), oc.grids.Sinh(r0=0.1, h=1 / 16, n=17, t0=HALF), {}),
        (oc.kernels.hilbert(), LOG, {"output_shift": 0.5, "parity": "odd"}),
        (oc.kernels.hilbert(), oc.grids.Sinh(r0=0.1, h=1 / 16, n=17, t0=HALF), {"output_shift": 0.5, "parity": "odd"}),
    ],
    ids=["abel-uniform", "abel-uniform-half", "lorentzian-sinh-half", "hilbert-log-parity", "hilbert-sinh-half-parity"],
)
def test_builtins_plan_quietly_on_grids_their_accuracy_tests_cover(kernel, grid, options):
    quiet(kernel, grid, **options)


def test_parity_lists_the_grids_of_the_parity_tests_too():
    grid = oc.grids.Sinh(r0=0.1, h=1 / 16, n=65)  # the full line, which the parity tests of kernel 5 do not run
    match = "causal_exponential.* cover Uniform grids, and under parity Atomic grids from r = 0 or half a step and Log"
    with pytest.warns(UserWarning, match=match):
        oc.Conv(oc.kernels.causal_exponential(0.5), grid, parity="even")


def test_the_warnings_name_the_line_that_plans():
    """Both warnings of a plan point at the line that makes it, not at the planner."""
    with pytest.warns(UserWarning, match=r"gaussian\(0\.1\)") as record:
        oc.Conv(oc.kernels.gaussian(0.1), LOG)  # neither a Uniform grid nor steps of at most sigma / 2
    assert len(record) == 2
    assert {w.filename for w in record} == {__file__}


def test_the_support_warning_comes_before_a_plan_that_raises():
    with (
        pytest.warns(UserWarning, match="the accuracy tests of thin_disc"),
        pytest.raises(ValueError, match="the kernel is NaN at y = 0, r = 0"),
    ):
        oc.Conv(oc.kernels.thin_disc(), oc.grids.Uniform(h=0.1, n=31))


@pytest.mark.parametrize("kernel", AXIS)
def test_points_near_the_axis_need_no_step_below_their_distance(kernel):
    quiet(kernel, NEAR)


@pytest.mark.parametrize(
    ("kernel", "rule"),
    [
        (oc.kernels.gaussian(0.25), "sigma / 2"),
        (oc.kernels.exponential(4.0), r"1 / \(2 kappa\)"),
        (oc.kernels.causal_exponential(0.25), "tau / 2"),
    ],
    ids=["gaussian", "exponential", "causal_exponential"],
)
def test_length_scales_warn_past_their_threshold(kernel, rule):
    quiet(kernel, oc.grids.Uniform(h=0.125, n=41))
    with pytest.warns(UserWarning, match=f"needs steps in r of at most {rule} = 0.125, .* steps by 0.128"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.1275, n=41))


@pytest.mark.parametrize("name", MULTIPOLE)
def test_multipoles_warn_past_l_h_of_0_3(name):
    quiet(oc.kernels.multipole(10), MULTIPOLE[name](0.03))
    with pytest.warns(UserWarning, match=r"multipole\(10\) needs steps h of at most 0.3 / l = 0.03 .* h = 0.0306"):
        oc.Conv(oc.kernels.multipole(10), MULTIPOLE[name](0.0306))


def test_screened_multipoles_warn_where_kappa_steps_past_one_half():
    """On a Log grid the largest step in r is the last: kappa times it can reach 1/2."""
    grid = oc.grids.Log(r0=0.01, h=1 / 16, n=65)
    step = grid.r[-1] - grid.r[-2]
    quiet(oc.kernels.screened_multipole(0, 0.99 * 0.5 / step), grid, output_shift=0.5)
    with pytest.warns(UserWarning, match=rf"1 / \(2 kappa\) = .* at r = {grid.r[-2]:.6g}: refine the grid"):
        oc.Conv(oc.kernels.screened_multipole(0, 1.01 * 0.5 / step), grid, output_shift=0.5)


def test_fitted_kernels_warn_where_the_steps_do_not_resolve_s():
    """The Gaussian s at sigma = 1 misses 2.5e-4 of its peak halfway between samples 0.4 apart, and 2.35e-3 at 0.6."""
    kernel = Fitted(lambda x: np.exp(-(x**2) / 2), difference=True)
    quiet(kernel, oc.grids.Uniform(h=0.4, n=41))
    with pytest.warns(
        UserWarning,
        match="s of the Fitted kernel changes faster .* samples 0.6 apart in r, .* up to 0.002",
    ):
        oc.Conv(kernel, oc.grids.Uniform(h=0.6, n=41))


def test_fitted_kernels_warn_where_the_steps_do_not_resolve_the_tail():
    kernel = Fitted(lambda x: np.exp(-2 * np.abs(x)), difference=True, tail=2.0)
    quiet(kernel, oc.grids.Uniform(h=0.25, n=41))
    with pytest.warns(UserWarning, match=r"the tail 2 of the Fitted kernel needs steps in r of at most .* = 0.25"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.26, n=41))


def test_summary_reports_a_dense_plan():
    text = oc.Conv(oc.kernels.abel(), LOG).summary()
    assert text.startswith("abel() on Log(r0=0.001, h=0.0625, n=129): order 6, output_shift 0")
    assert "T: dense, a 129 x 129 matrix, 133 kB" in text
    lines = dict(line.rsplit(maxsplit=1) for line in text.splitlines() if line.startswith("  "))
    assert {k.strip(): v for k, v in lines.items()} == {
        "universal": "128",
        "table in n": "128",
        "per site": "0",
        "per site, Euler-Maclaurin": "0",
        "folded": "0",
    }
    assert "plan time " in text


def test_summary_reports_an_fmm_plan():
    grid = oc.grids.Log(r0=1e-3, h=1 / 256, n=4001)
    text = oc.Conv(oc.kernels.abel(), grid, backend="fmm").summary()
    assert "T: FMM with p = 19, 7 levels and shared operators" in text


def test_summary_reports_the_map_onto_the_full_line():
    grid = oc.grids.Uniform(h=1 / 16, n=49)
    text = oc.Conv(oc.kernels.hilbert(), grid, parity="odd", output_shift=0.5).summary()
    assert "T: dense, a 49 x 97 matrix" in text
    assert "and the map onto the full line" in text


def test_summary_says_where_the_moments_came_from(tmp_path, monkeypatch, forget_moments):
    def moments_line(conv):
        return next(line for line in conv.summary().splitlines() if line.startswith("moments"))

    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    kernel = oc.kernels.gaussian(0.5)
    assert moments_line(oc.Conv(kernel, UNIFORM)) == "moments of 2 problems: 2 shipped, 0 cached, 0 computed"
    forget_moments()
    monkeypatch.setattr(cache, "packaged", dict)
    assert moments_line(oc.Conv(kernel, UNIFORM)) == "moments of 2 problems: 0 shipped, 0 cached, 2 computed"
    forget_moments()
    assert moments_line(oc.Conv(kernel, UNIFORM)) == "moments of 2 problems: 0 shipped, 2 cached, 0 computed"
