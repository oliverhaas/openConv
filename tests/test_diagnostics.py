"""Diagnostics (spec Section 13): the warnings where the grid does not suit a kernel, conv.summary() and
conv.estimate_error(f)."""

import copy
import gc
import math
import re
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy import special

import openconv as oc
from openconv.kernels import Fitted
from openconv.trapezoid import Sites
from openconv.weights import prefetch, stored

UNIFORM = oc.grids.Uniform(h=1 / 32, n=97)  # from 0 to 3
LOG = oc.grids.Log(r0=1e-3, h=1 / 16, n=129)  # from 1e-3 to 2.98
HALF = 1 / 32  # t0 of the Sinh grids of step 1/16 that start half a step from r = 0
POINT = oc.Form(oc.power(0.5, at=0))  # the data sqrt(r) e^-r
DOUBLE_EXP = oc.grids.DoubleExp(r0=1.0, h=1 / 32, n=97, t0=-2.75)  # from 1.0e-8, where Abel's step bound is 0.034
NEAR = oc.grids.Uniform(h=0.125, n=17)  # steps far above the distance 0.01 of the points below from the axis
AXIS = [oc.kernels.lorentzian(0.01), oc.kernels.soft_coulomb(0.01)]
MULTIPOLE = {  # the grids of the multipole warnings, by their step h
    "log": lambda h: oc.grids.Log(r0=0.01, h=h, n=9),
    "atomic": lambda h: oc.grids.Atomic(r0=1.0, h=h, n=9),
}
CORMACK = [  # n, grids whose last six steps span less and more than ln cosh(6 / n) in log r, and the larger span
    (10, oc.grids.Log(r0=0.01, h=0.028, n=9), oc.grids.Log(r0=0.01, h=0.0287, n=9), "0.172"),
    (5, oc.grids.Uniform(h=0.1, n=15), oc.grids.Uniform(h=0.1, n=14), "0.619"),
]


def gaussian_reference(y, sigma=0.5):
    """The integral of exp(-(y - r)^2 / (2 sigma^2) - r^2) over r from 0 to 3."""
    c, m = 1 + 1 / (2 * sigma**2), y / (1 + 2 * sigma**2)
    return (
        np.exp(-c * m * (y - m))
        * np.sqrt(np.pi / c)
        / 2
        * (special.erf(np.sqrt(c) * (3 - m)) + special.erf(np.sqrt(c) * m))
    )


ESTIMATES = {  # a built-in, its data and K f in closed form, on UNIFORM
    "gaussian": (oc.kernels.gaussian(0.5), lambda r: np.exp(-(r**2)), gaussian_reference),
    "causal_exponential": (
        oc.kernels.causal_exponential(0.5),
        lambda r: np.exp(-(r**2)),
        lambda y: np.exp(1 - 2 * y) * np.sqrt(np.pi) / 2 * (special.erf(y - 1) + special.erf(1)),
    ),
    "running_integral": (
        oc.kernels.running_integral(),
        lambda r: np.exp(-(r**2)),
        lambda y: np.sqrt(np.pi) / 2 * special.erf(y),
    ),
    "riesz": (
        oc.kernels.riesz(0.5),
        np.exp,
        lambda y: (
            np.exp(y)
            * (math.gamma(0.5) * special.gammainc(0.5, y) + 2 * np.sqrt(3 - y) * special.hyp1f1(0.5, 1.5, 3 - y))
        ),
    ),
    "riemann_liouville": (
        oc.kernels.riemann_liouville(0.5),
        np.exp,
        lambda y: np.exp(y) * special.gammainc(0.5, y),
    ),
    "logarithmic": (
        oc.kernels.logarithmic(),
        np.exp,
        lambda y: np.e**3 * np.log(3 - y) - np.exp(y) * special.expi(3 - y) - np.log(y) + np.exp(y) * special.expi(-y),
    ),
}


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments that no table holds, computed in parallel: Conv computes what is missing one by one. Free exponents
    and points near the axis have moments of their own, and so has each site of an Atomic grid. The plans of
    estimate_error on every second and every fourth node need no others."""
    plans = [
        *((ESTIMATES[name][0], UNIFORM, None) for name in ("riesz", "riemann_liouville")),
        (oc.kernels.running_integral(), UNIFORM, POINT),
        *((kernel, NEAR, None) for kernel in AXIS),
        *((oc.kernels.multipole(10), MULTIPOLE["atomic"](h), None) for h in (0.03, 0.0306)),
        *((oc.kernels.cormack(n), grid, None) for n, *grids, _ in CORMACK for grid in grids),
    ]
    prefetch([p for kernel, grid, data in plans for p in Sites(kernel, grid, order=6, data=data).needed()])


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
        (oc.kernels.abel(), DOUBLE_EXP, {}, "abel.* cover Log grids, .* not this DoubleExp grid"),
    ],
    ids=["gaussian-log", "abel-sinh", "kramers_kronig-half", "hilbert-log", "abel-doubleexp"],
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
        (oc.kernels.cormack(3), DOUBLE_EXP, {}),
        (oc.kernels.stieltjes(), DOUBLE_EXP, {}),
        (oc.kernels.kramers_kronig(), DOUBLE_EXP, {"output_shift": 0.5}),
        (oc.kernels.thin_disc(), DOUBLE_EXP, {}),
        (oc.kernels.lorentzian(0.1), DOUBLE_EXP, {}),
        (oc.kernels.causal_exponential(1.0), DOUBLE_EXP, {"parity": "even"}),
        (oc.kernels.hilbert(), DOUBLE_EXP, {"output_shift": 0.5, "parity": "odd"}),
    ],
    ids=[
        "abel-uniform",
        "abel-uniform-half",
        "lorentzian-sinh-half",
        "hilbert-log-parity",
        "hilbert-sinh-half-parity",
        "cormack-doubleexp",
        "stieltjes-doubleexp",
        "kramers_kronig-doubleexp",
        "thin_disc-doubleexp",
        "lorentzian-doubleexp",
        "causal_exponential-doubleexp-parity",
        "hilbert-doubleexp-parity",
    ],
)
def test_builtins_plan_quietly_on_grids_their_accuracy_tests_cover(kernel, grid, options):
    quiet(kernel, grid, **options)


def test_parity_lists_the_grids_of_the_parity_tests_too():
    grid = oc.grids.Sinh(r0=0.1, h=1 / 16, n=65)  # the full line, which the parity tests of kernel 5 do not run
    match = (
        "causal_exponential.* cover Uniform grids, and under parity Atomic grids from r = 0 or half a step, Log grids and"
        " DoubleExp grids, not"
    )
    with pytest.warns(UserWarning, match=match):
        oc.Conv(oc.kernels.causal_exponential(0.5), grid, parity="even")


def test_the_warnings_name_the_line_that_plans():
    """Both warnings of a plan point at the line that makes it, not at the planner."""
    with pytest.warns(UserWarning, match=r"gaussian\(0\.1\)") as record:
        oc.Conv(oc.kernels.gaussian(0.1), LOG)  # neither a Uniform grid nor steps of at most sigma / 2
    assert len(record) == 2
    assert {w.filename for w in record} == {__file__}


def test_the_support_warning_comes_before_a_plan_that_raises_and_is_a_note_of_its_error():
    """The NaN is in a coefficient the user did not write, so the error names the grids the kernel is tested on."""
    with (
        pytest.warns(UserWarning, match="the accuracy tests of thin_disc"),
        pytest.raises(ValueError, match=r"(?s)the kernel is NaN at y = 0, r = 0.*\nthe accuracy tests of thin_disc"),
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


@pytest.mark.parametrize(
    ("kernel", "grid", "error"),
    [
        (oc.kernels.exponential(1e300), oc.grids.Uniform(h=0.05, n=41), "overflows"),
        (oc.kernels.causal_exponential(1e-6), oc.grids.Uniform(h=0.05, n=41), "past the support"),
        (oc.kernels.screened_multipole(0, 1e300), oc.grids.Log(r0=0.01, h=0.1, n=41), "NaN"),
    ],
    ids=["exponential", "causal_exponential", "screened_multipole"],
)
def test_a_length_scale_warns_also_where_the_plan_then_raises(kernel, grid, error):
    with (
        pytest.warns(UserWarning, match=rf"{re.escape(kernel.name)} needs steps in r of at most"),
        pytest.raises(ValueError, match=error),
    ):
        oc.Conv(kernel, grid)


@pytest.mark.parametrize("name", MULTIPOLE)
def test_multipoles_warn_past_l_h_of_0_3(name):
    quiet(oc.kernels.multipole(10), MULTIPOLE[name](0.03))
    with pytest.warns(UserWarning, match=r"multipole\(10\) needs steps h of at most 0.3 / l = 0.03 .* h = 0.0306"):
        oc.Conv(oc.kernels.multipole(10), MULTIPOLE[name](0.0306))


@pytest.mark.parametrize(
    ("kernel", "h", "match"),
    [(2, 0.075, r"0\.15, .* by 1\.53"), (10, 0.03, r"0\.03, .* by 0\.624")],
)
def test_multipoles_warn_past_l_steps_of_0_3_in_log_r_on_doubleexp_grids(kernel, h, match):
    """From t0 = -3 the first step in log r is h (1 + e^-t0), 21 h: at h = 0.075 multipole(2) missed data that do not
    vanish at r = 0 by 8e2 at its first output."""
    quiet(oc.kernels.multipole(kernel), oc.grids.DoubleExp(r0=1.0, h=0.001, n=9, t0=-3.0))
    pattern = rf"multipole\({kernel}\) needs steps in log r of at most 0.3 / l = {match} in log r at r = 9.42e-11"
    with pytest.warns(UserWarning, match=pattern):
        oc.Conv(oc.kernels.multipole(kernel), oc.grids.DoubleExp(r0=1.0, h=h, n=9, t0=-3.0))


@pytest.mark.parametrize(("n", "fine", "coarse", "span"), CORMACK)
def test_cormack_warns_past_a_span_of_ln_cosh_6_over_n(n, fine, coarse, span):
    """ln cosh(6 / n) is 0.170 at n = 10, a step of 0.0284 on Log grids, and 0.593 at n = 5."""
    quiet(oc.kernels.cormack(n), fine)
    with pytest.warns(
        UserWarning,
        match=rf"cormack\({n}\) needs the last six steps to span at most ln cosh\(6 / n\) = .* in log r, .* span {span}",
    ):
        oc.Conv(oc.kernels.cormack(n), coarse)


def test_cormack_says_where_the_last_six_steps_start_at_r_0():
    """On 7 nodes from r = 0 the last six steps span all of log r below r = 0.6."""
    with pytest.warns(UserWarning, match=r"but they start at r = 0, where log r is not finite: refine the grid"):
        oc.Conv(oc.kernels.cormack(6), oc.grids.Uniform(h=0.1, n=7), order=4)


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


def test_warnings_and_summary_name_no_section_of_the_design_spec():
    with pytest.warns(UserWarning, match="refine the grid|not known") as caught:
        conv = oc.Conv(oc.kernels.gaussian(0.2), oc.grids.Log(r0=1e-3, h=1 / 16, n=129))
    assert len(caught) == 2
    assert [str(w.message) for w in caught if "spec" in str(w.message)] == []
    assert "spec" not in conv.summary()


def classes(text: str) -> dict[str, str]:
    """The counts of sites by weight class in a summary."""
    lines = text.splitlines()
    start = lines.index("sites by weight class:") + 1
    return {k.strip(): v for k, v in (line.rsplit(maxsplit=1) for line in lines[start : start + 6])}


def test_summary_reports_a_dense_plan():
    text = oc.Conv(oc.kernels.abel(), LOG).summary()
    assert text.startswith("abel() on Log(r0=0.001, h=0.0625, n=129): order 6, output_shift 0")
    assert "T: dense, a 129 x 129 matrix, 133 kB" in text
    assert classes(text) == {
        "universal": "0",
        "table in n": "0",
        "per site": "0",
        "per site, Euler-Maclaurin": "256",
        "folded": "0",
        "mixed": "0",
    }
    assert "plan time " in text


def test_summary_counts_the_absorbers_of_extra_families_as_mixed():
    """Each output of the running integral with a range takes one absorber of the family at 0.33 (spec 9.4)."""
    data = oc.Form(extra=[oc.power(0.5, at=0.33)])
    text = oc.Conv(oc.kernels.running_integral(), oc.grids.Uniform(h=0.05, n=21), data=data).summary()
    assert classes(text) == {
        "universal": "40",
        "table in n": "0",
        "per site": "0",
        "per site, Euler-Maclaurin": "0",
        "folded": "0",
        "mixed": "20",
    }


def test_summary_reports_an_fmm_plan():
    grid = oc.grids.Log(r0=1e-3, h=1 / 256, n=4001)
    text = oc.Conv(oc.kernels.abel(), grid, backend="fmm").summary()
    assert "T: FMM with p = 19, 7 levels and shared operators" in text


def test_summary_reports_an_h2_plan():
    grid = oc.grids.Log(r0=1e-3, h=1 / 256, n=4001)
    text = oc.Conv(oc.kernels.abel(), grid, backend="h2").summary()
    assert "T: H² with 7 levels and shared bases" in text
    assert "rows checked" in text
    assert "summed exactly" in text


@pytest.mark.parametrize(
    ("result", "scaled"),
    [(None, False), (oc.Form(oc.power(1, at=-1)), True)],
    ids=["flat", "form"],
)
def test_summary_reports_an_fft_plan(result, scaled):
    """Under a result form R the outputs are g / R, and the error of g scales with the largest of g (spec 11)."""
    text = oc.Conv(oc.kernels.abel(), LOG, backend="fft", result=result).summary()
    assert "T: FFT" in text
    assert "error scales with the largest output" in text
    assert ("times R" in text) == scaled


@pytest.mark.parametrize(
    ("n", "parity", "backend"),
    [(2000, None, "dense"), (2001, None, "FMM"), (1000, "even", "dense"), (1001, "even", "FMM")],
    ids=["2000 nodes", "2001 nodes", "1999 on the full line", "2001 on the full line"],
)
def test_auto_takes_the_fmm_above_2000_nodes(monkeypatch, n, parity, backend):
    """Under parity "auto" counts the 2n - 1 nodes of the full line from -r_(n-1) to r_(n-1), in the Python planner."""
    monkeypatch.setattr(stored, "PURE", True)
    grid = oc.grids.Uniform(h=1 / 64, n=n)
    assert f"T: {backend}" in oc.Conv(oc.kernels.gaussian(0.05), grid, parity=parity).summary()


def test_summary_reports_the_map_onto_the_full_line():
    grid = oc.grids.Uniform(h=1 / 16, n=49)
    text = oc.Conv(oc.kernels.hilbert(), grid, parity="odd", output_shift=0.5).summary()
    assert "T: dense, a 49 x 97 matrix" in text
    assert "and the map onto the full line" in text


@pytest.mark.filterwarnings("ignore:estimate_error uses the first 97 of the 99 nodes")
@pytest.mark.parametrize(
    ("n", "plans"),
    [
        (97, "plans on every second and every fourth node, 38.6 kB"),
        (99, "plans on the first 97 nodes and on every second and every fourth of them, 133 kB"),
    ],
    ids=["all nodes", "leading nodes"],
)
def test_summary_reports_the_plans_of_estimate_error(n, plans):
    grid = oc.grids.Uniform(h=1 / 32, n=n)
    conv = oc.Conv(oc.kernels.running_integral(), grid)
    assert "estimate_error" not in conv.summary()
    conv.estimate_error(np.exp(-(grid.r**2)))
    assert f"estimate_error: {plans}" in conv.summary().splitlines()


def weights_line(conv):
    return next(line for line in conv.summary().splitlines() if line.startswith("weights:"))


@pytest.mark.skipif(stored.PURE, reason="the Python reference solves every weight")
def test_summary_says_where_the_weights_came_from(tmp_path, monkeypatch, forget_moments):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    kernel = oc.kernels.gaussian(0.5)
    assert weights_line(oc.Conv(kernel, UNIFORM)) == "weights: 2 shipped, 0 cached, 0 computed"
    forget_moments()
    monkeypatch.setattr(stored, "shipped", lambda: None)
    assert weights_line(oc.Conv(kernel, UNIFORM)) == "weights: 0 shipped, 0 cached, 2 computed"
    forget_moments()
    assert weights_line(oc.Conv(kernel, UNIFORM)) == "weights: 0 shipped, 2 cached, 0 computed"


@pytest.mark.skipif(stored.PURE, reason="the Python reference solves every weight")
def test_summary_counts_the_mixed_weights_of_absorbers_as_cached(tmp_path, monkeypatch, forget_moments):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    kernel, grid = oc.kernels.running_integral(), oc.grids.Uniform(h=0.025, n=41)
    data = oc.Form(extra=[oc.power(-0.5, at=0.33)])
    oc.Conv(kernel, grid, data=data)
    forget_moments()
    assert weights_line(oc.Conv(kernel, grid, data=data)).endswith(" 0 computed")


@pytest.mark.parametrize("name", ESTIMATES)
def test_estimate_error_follows_the_true_error(name):
    kernel, data, reference = ESTIMATES[name]
    conv = oc.Conv(kernel, UNIFORM)
    estimate = conv.estimate_error(data(UNIFORM.r))
    inside = (estimate.y > 0) & (estimate.y < 3)
    true = np.abs(conv.execute(data(UNIFORM.r))[::4][inside] - reference(estimate.y[inside]))
    assert 0.5 < estimate.error[inside].max() / true.max() < 5
    assert 0.5 < np.median(estimate.error[inside] / true) < 2.5


def test_estimate_error_follows_the_true_error_on_a_log_grid():
    """The error comes from the grid end at r = 2.98, where e^-r^2 falls by e^-4.4 per step on every fourth node: there
    the estimate can fall to a quarter of the error (docs, the error estimate)."""
    conv = oc.Conv(oc.kernels.abel(), LOG)
    estimate = conv.estimate_error(np.exp(-(LOG.r**2)))
    top = LOG.r[-1]
    exact = np.sqrt(np.pi) * np.exp(-(estimate.y**2)) * special.erf(np.sqrt(top**2 - estimate.y**2))
    true = np.abs(conv.execute(np.exp(-(LOG.r**2)))[::4] - exact)
    assert 0.25 < estimate.error.max() / true.max() < 5


def test_a_missing_declaration_shows_as_a_low_order():
    """sqrt(r) e^-r has the power 1/2 at r = 0: undeclared, the order falls to about 1.5."""
    kernel, f = oc.kernels.running_integral(), np.exp(-UNIFORM.r)
    undeclared = oc.Conv(kernel, UNIFORM).estimate_error(np.sqrt(UNIFORM.r) * f)
    declared = oc.Conv(kernel, UNIFORM, data=POINT).estimate_error(f)
    assert np.nanmedian(undeclared.order) < 2
    assert np.nanmedian(declared.order) > 5


def test_estimate_error_holds_where_only_the_fine_grid_sees_the_data():
    """A bump narrower than a step on an odd node: every second and every fourth node miss it, so their results agree
    within the floor, and the fine result is off by most of the bump."""
    rb, w = UNIFORM.r[49], UNIFORM.h / 8
    f = np.exp(-(UNIFORM.r**2)) + np.exp(-((UNIFORM.r - rb) ** 2) / (2 * w**2))
    conv = oc.Conv(oc.kernels.gaussian(0.5), UNIFORM, eps=1e-6)
    estimate = conv.estimate_error(f)
    s = math.hypot(0.5, w)  # the bump's integral against the kernel is a Gaussian of width s
    bump = math.sqrt(2 * math.pi) * 0.5 * w / s * np.exp(-((estimate.y - rb) ** 2) / (2 * s**2))
    true = np.abs(conv.execute(f)[::4] - gaussian_reference(estimate.y) - bump)
    assert np.all(estimate.error > true / 2)


def test_estimate_error_uses_the_leading_nodes_with_n_minus_1_divisible_by_4():
    grid = oc.grids.Uniform(h=1 / 32, n=99)
    conv = oc.Conv(oc.kernels.running_integral(), grid)
    with pytest.warns(UserWarning, match="uses the first 97 of the 99 nodes"):
        estimate = conv.estimate_error(np.exp(-(grid.r**2)))
    assert np.array_equal(estimate.y, conv.y[:97:4])


def test_estimate_error_needs_k_plus_2_nodes_on_every_fourth():
    conv = oc.Conv(oc.kernels.running_integral(), oc.grids.Uniform(h=0.1, n=27))
    with pytest.raises(ValueError, match=r"needs n >= 29 nodes for order 6, .* leaves 8, but the grid has n = 27$"):
        conv.estimate_error(np.ones(27))


def test_estimate_error_under_parity_needs_a_grid_from_r_0():
    grid = oc.grids.Uniform(h=1 / 16, n=49, start=1 / 32)
    conv = oc.Conv(oc.kernels.hilbert(), grid, output_shift=0.5, parity="odd")
    with pytest.raises(ValueError, match="under parity needs a grid that starts at r = 0, or a Log or DoubleExp grid"):
        conv.estimate_error(grid.r)


def test_estimate_error_warns_where_every_fourth_node_does_not_resolve_the_kernel():
    grid = oc.grids.Uniform(h=1 / 16, n=97)
    conv = quiet(oc.kernels.gaussian(0.25), grid)
    for _ in range(2):  # each call, though the plans are kept
        with pytest.warns(UserWarning, match=r"every fourth node, .* gaussian\(0.25\) needs steps in r of at most"):
            conv.estimate_error(np.exp(-(grid.r**2)))


def test_the_warnings_of_estimate_error_name_the_line_that_calls_it():
    grid = oc.grids.Uniform(h=1 / 16, n=99)
    conv = quiet(oc.kernels.gaussian(0.25), grid)
    with pytest.warns(UserWarning, match="estimate_error") as record:
        conv.estimate_error(np.exp(-(grid.r**2)))
    assert len(record) == 2  # the first 97 nodes, and every fourth node, whose step exceeds sigma / 2
    assert {w.filename for w in record} == {__file__}


def test_estimate_error_takes_data_sets_in_columns():
    """Each column gets the estimate it gets alone, with the floor of its own largest output."""
    f = np.exp(-(UNIFORM.r**2))
    conv = oc.Conv(oc.kernels.running_integral(), UNIFORM)
    both = conv.estimate_error(np.stack([f, 1e-8 * f], axis=1))
    for column, scale in enumerate((1, 1e-8)):
        alone = conv.estimate_error(scale * f)
        np.testing.assert_allclose(both.error[:, column], alone.error, rtol=1e-3, atol=1e-12 * scale)


def test_estimate_error_takes_complex_data():
    f = np.exp(-(UNIFORM.r**2))
    conv = oc.Conv(oc.kernels.running_integral(), UNIFORM)
    real, imaginary = conv.estimate_error(f), conv.estimate_error(1j * f)
    np.testing.assert_allclose(imaginary.error, real.error, rtol=1e-3, atol=1e-12)


def test_estimate_error_follows_the_true_error_under_parity():
    """cos r is even about r = 0: kernel 5 takes it on the full line from -3, whose end sets the error."""
    conv = oc.Conv(oc.kernels.causal_exponential(0.5), UNIFORM, parity="even")
    estimate = conv.estimate_error(np.cos(UNIFORM.r))
    y = estimate.y
    exact = (2 * np.cos(y) + np.sin(y) - np.exp(-2 * y - 6) * (2 * np.cos(3) - np.sin(3))) / 5
    true = np.abs(conv.execute(np.cos(UNIFORM.r))[::4] - exact)
    assert 0.5 < estimate.error.max() / true.max() < 5


def test_threads_share_the_plans_of_estimate_error(monkeypatch):
    conv = oc.Conv(oc.kernels.running_integral(), UNIFORM)
    plans = []
    real = oc.Conv._plan  # noqa: SLF001

    def spy(self, *args):
        plans.append(args[0])
        return real(self, *args)

    monkeypatch.setattr(oc.Conv, "_plan", spy)
    with ThreadPoolExecutor(4) as pool:
        estimates = list(pool.map(conv.estimate_error, [np.exp(-(UNIFORM.r**2))] * 4))
    assert [g.n for g in plans] == [49, 25]
    assert all(np.array_equal(e.error, estimates[0].error) for e in estimates)


def test_estimate_error_keeps_its_plans(monkeypatch):
    conv = oc.Conv(oc.kernels.running_integral(), UNIFORM)
    plans = []
    real = oc.Conv._plan  # noqa: SLF001

    def spy(self, *args):
        plans.append(args[0])
        return real(self, *args)

    monkeypatch.setattr(oc.Conv, "_plan", spy)
    first = conv.estimate_error(np.exp(-(UNIFORM.r**2)))
    second = conv.estimate_error(np.exp(-(UNIFORM.r**2)))
    assert [g.n for g in plans] == [49, 25]
    assert np.array_equal(first.error, second.error)


def test_a_plan_goes_with_its_last_reference_after_estimate_error():
    """With n - 1 divisible by 4 the plan is its own plan on the leading nodes, and no cycle keeps it alive."""
    conv = oc.Conv(oc.kernels.running_integral(), UNIFORM)
    conv.estimate_error(np.exp(-(UNIFORM.r**2)))
    plan = weakref.ref(conv)
    gc.disable()
    try:
        del conv
        assert plan() is None
    finally:
        gc.enable()


def test_estimate_error_checks_the_shape_of_f():
    conv = oc.Conv(oc.kernels.running_integral(), UNIFORM)
    with pytest.raises(ValueError, match=r"f must have shape \(n,\) or \(n, m\) with n = 97"):
        conv.estimate_error(np.ones(96))


@pytest.mark.parametrize(
    ("kernel", "grid", "error"),
    [
        (oc.kernels.exponential(8.0), UNIFORM, ValueError),
        (
            oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: -y, logs=1))),
            oc.grids.Log(r0=1e-3, h=0.15, n=29),
            NotImplementedError,
        ),
    ],
    ids=["ValueError", "NotImplementedError"],
)
def test_estimate_error_names_the_coarse_plan_that_raises(kernel, grid, error):
    """At the step of every fourth node, kernel 4's terms grow past 100 times the kernel, and on a Log grid a point -y
    with a log factor comes within reach, where the map sends it off the axis."""
    conv = oc.Conv(kernel, grid)
    with pytest.raises(error, match=r"estimate_error could not plan on every fourth node \(h = 0\.\d+\): "):
        conv.estimate_error(np.ones(grid.n))


class RefusalError(ValueError):
    """An error class of the user's own, whose constructor takes two arguments."""

    def __init__(self, what, why):
        super().__init__(f"{what}: {why}")


def test_estimate_error_names_the_coarse_plan_for_an_error_class_of_the_user():
    """The coefficient refuses only after the plan, so the first coarse plan meets the error."""
    armed = []

    def coefficient(_y, _r):
        if armed:
            raise RefusalError("coefficient", "armed")
        return 1.0

    conv = oc.Conv(oc.Kernel(oc.Term(coefficient)), UNIFORM)
    armed.append(True)
    pattern = r"estimate_error could not plan on every second node \(h = 0\.0625\): coefficient: armed"
    with pytest.raises(ValueError, match=pattern):
        conv.estimate_error(np.ones(UNIFORM.n))


def test_estimate_error_names_the_coarse_step_it_could_not_plan():
    """At h = 1/32 the point r = -y with a log factor stays out of reach near r = 1e-8; every second node doubles the
    step, which brings it within reach."""
    grid = oc.grids.DoubleExp(r0=1.0, h=1 / 32, n=129, t0=-2.75)
    conv = oc.Conv(oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: -y, logs=1))), grid)
    pattern = r"estimate_error could not plan on every second node \(h = 0\.0625\): .* a step h below"
    with pytest.raises(NotImplementedError, match=pattern):
        conv.estimate_error(np.exp(-grid.r))


@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_a_plan_copies_with_the_plans_of_estimate_error(backend, monkeypatch):
    conv = oc.Conv(oc.kernels.gaussian(0.5), UNIFORM, backend=backend)
    f = np.exp(-(UNIFORM.r**2))
    first = conv.estimate_error(f)
    other = copy.deepcopy(conv)
    plans = []
    real = oc.Conv._plan  # noqa: SLF001

    def spy(self, *args):
        plans.append(args[0])
        return real(self, *args)

    monkeypatch.setattr(oc.Conv, "_plan", spy)
    assert np.array_equal(other.execute(f), conv.execute(f))
    assert np.array_equal(other.estimate_error(f).error, first.error)
    assert plans == []
