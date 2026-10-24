"""Fitted kernels (spec Section 6.3): a black box s, fitted at plan time, against the built-ins and references."""

import math
from decimal import Decimal

import mpmath as mp
import numpy as np
import pytest

import openconv as oc
from openconv.kernels import Fitted, fitted
from openconv.trapezoid import Sites
from openconv.weights import prefetch

Y = np.array([[0.3], [1.1], [2.0]])
R = np.array([[0.1, 0.7, 1.1, 1.6, 2.4]])
L, TOP = 3.0, 0.8
ORDER = 10
UNIFORM = oc.grids.Uniform(h=L / 300, n=301)
SINH = oc.grids.Sinh(r0=0.01, h=1 / 16, n=86, t0=1 / 32)
LOG = oc.grids.Log(r0=TOP * math.exp(-8), h=1 / 16, n=129)


def multipole(l):  # noqa: E741
    """s of r_<^l / r_>^(l + 1) = s(log(r / y)) / y: e^(-(l + 1/2) |x|) times the smooth e^(-x / 2)."""
    return lambda x: np.exp(l * np.minimum(x, 0) - (l + 1) * np.maximum(x, 0))


def abel():
    """2r / sqrt(r^2 - y^2) = y 2e^x |r - y|^(-1/2) |r + y|^(-1/2), with x = log(r / y) and q = 0."""
    return Fitted(
        lambda x: 2 * np.exp(x),
        oc.power(-0.5, at=lambda y: y),
        oc.power(-0.5, at=lambda y: -y),
        homogeneous=0,
        support="r > y",
    )


CASES = {  # a built-in, the same kernel as a Fitted one, its grid and its output shifts
    "gaussian": (oc.kernels.gaussian(0.5), Fitted(lambda x: np.exp(-2 * x**2), difference=True), UNIFORM, (0.0, 0.5)),
    "gaussian_sinh": (oc.kernels.gaussian(0.5), Fitted(lambda x: np.exp(-2 * x**2), difference=True), SINH, (0.0, 0.5)),
    "causal_exponential": (
        oc.kernels.causal_exponential(0.5),
        Fitted(lambda x: np.exp(-2 * x), difference=True, support="r < y"),
        UNIFORM,
        (0.0, 0.5),
    ),
    "causal_exponential_tail": (
        oc.kernels.causal_exponential(0.5),
        Fitted(lambda x: np.exp(-2 * x), difference=True, support="r < y", tail=2.0),
        UNIFORM,
        (0.0, 0.5),
    ),
    "hilbert": (
        oc.kernels.hilbert(),
        Fitted(lambda x: np.full_like(x, -1 / math.pi), oc.power(-1, at=lambda y: y, odd=True), difference=True),
        UNIFORM,
        (0.5,),
    ),
    "multipole": (oc.kernels.multipole(2), Fitted(multipole(2), homogeneous=-1, tail=2.5), LOG, (0.0, 0.5)),
    "abel": (oc.kernels.abel(), abel(), LOG, (0.0, 0.5)),
}


@pytest.mark.parametrize("name", ["gaussian", "causal_exponential", "multipole", "abel"])
def test_fitted_is_the_kernel_of_spec_6_3(name):
    builtin, kernel, _, _ = CASES[name]
    with np.errstate(divide="ignore", invalid="ignore"):
        expected, got = builtin(Y, R), kernel(Y, R)
    assert np.allclose(got, expected, rtol=1e-15, atol=0, equal_nan=True)


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "message"),
    [
        ((2.0,), {"difference": True}, TypeError, "smooth must be a vectorized callable of x, got 2.0"),
        ((np.exp,), {}, ValueError, "a Fitted kernel needs difference=True or homogeneous=q, and not both"),
        ((np.exp,), {"difference": True, "homogeneous": 0}, ValueError, "needs difference=True or homogeneous=q"),
        ((np.exp, np.exp), {"difference": True}, TypeError, "factors of a term must come from power"),
        ((np.exp,), {"difference": True, "tail": 0.0}, ValueError, "tail must be a positive finite number, got 0.0"),
        ((np.exp,), {"difference": True, "tail": np.inf}, ValueError, "tail must be a positive finite number, got inf"),
        ((np.exp,), {"difference": True, "tol": 1e-17}, ValueError, "tol must be between machine epsilon"),
        ((np.exp,), {"difference": True, "tol": 2.22e-16}, ValueError, r"epsilon \(2\.220446049250313e-16\) and"),
        ((np.exp,), {"difference": True, "tol": 0.1}, ValueError, "tol must be between machine epsilon .* got 0.1"),
        ((np.exp,), {"difference": True, "tol": "1e-10"}, ValueError, "tol must be between machine epsilon"),
        (
            (np.exp,),
            {"difference": True, "tol": Decimal("1e-10")},
            ValueError,
            r"got Decimal\('1E-10'\) \(a real number is .* or Decimal\)$",
        ),
        ((np.exp,), {"difference": True, "support": "left"}, ValueError, "support must be"),
    ],
)
def test_fitted_rejects(args, kwargs, error, message):
    with pytest.raises(error, match=message):
        Fitted(*args, **kwargs)


def outputs(kernel, grid, theta, backend="dense"):
    return oc.Conv(kernel, grid, order=ORDER, output_shift=theta, backend=backend).execute(np.exp(-(grid.r**2)))


@pytest.fixture(scope="module")
def moments():
    """The moments of the cases, computed in parallel as in the built-in tests."""
    prefetch(
        [
            p
            for builtin, _, grid, thetas in CASES.values()
            for theta in thetas
            for p in Sites(builtin, grid, order=ORDER, theta=theta).needed()
        ],
    )


@pytest.mark.usefixtures("moments")
@pytest.mark.filterwarnings("ignore:the accuracy tests of gaussian")  # on the Sinh grid, which the match needs not
@pytest.mark.parametrize(("name", "theta"), [(name, theta) for name, case in CASES.items() for theta in case[3]])
def test_fitted_matches_the_builtin(name, theta):
    builtin, kernel, grid, _ = CASES[name]
    expected, got = outputs(builtin, grid, theta), outputs(kernel, grid, theta)
    assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14


@pytest.mark.parametrize(
    ("builtin", "kernel", "grid"),
    [
        pytest.param(
            oc.kernels.causal_exponential(0.5),
            Fitted(lambda x: np.exp(-2 * x), difference=True, support="r < y"),
            oc.grids.Uniform(h=1.0, n=60),
            marks=[  # the steps do not resolve the kernel, and both plans say so
                pytest.mark.filterwarnings("ignore:causal_exponential"),
                pytest.mark.filterwarnings("ignore:s of the Fitted kernel"),
            ],
            id="steep",
        ),
        pytest.param(
            oc.kernels.gaussian(0.5),
            Fitted(lambda x: np.exp(-2 * x**2), difference=True, tol=fitted.MACHINE),
            UNIFORM,
            id="machine_tol",
        ),
    ],
)
def test_fitted_holds_s_to_rounding(builtin, kernel, grid):
    """s steep across a coarse step, and tol at machine epsilon: the fit and its checks stop at the rounding of s."""
    expected, got = outputs(builtin, grid, 0.0), outputs(kernel, grid, 0.0)
    assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_fitted_takes_a_numpy_chebyshev_series(theta):
    """Spec 6.3 names a numpy.polynomial.Chebyshev series as a black box: it plans as the kernel it stands for."""
    series = np.polynomial.Chebyshev([1.0, 0.5, -0.25, 0.125], domain=[-L, L])
    declared = oc.Kernel(oc.Term(lambda y, r: series(y - r)), difference=True)
    expected, got = outputs(declared, UNIFORM, theta), outputs(Fitted(series, difference=True), UNIFORM, theta)
    assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14


def exponential_reference(y, kappa):
    """The integral of exp(-kappa |y - r| - r^2) over r from 0 to L, in erfc, which keeps its digits at large kappa."""
    below = mp.exp(-kappa * y) * (mp.erfc(kappa / 2 - min(y, L)) - mp.erfc(kappa / 2)) if y > 0 else 0
    above = mp.exp(kappa * y) * (mp.erfc(max(y, 0) + kappa / 2) - mp.erfc(L + kappa / 2)) if y < L else 0
    return mp.sqrt(mp.pi) / 2 * mp.exp(kappa**2 / 4) * (below + above)


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_fitted_with_a_tail_meets_the_exponential_reference(theta):
    """s = e^(-2 |x|) has a kink at 0, which tail=2 takes out: the fit is of G = 1, and each side is a term."""
    kernel = Fitted(lambda x: np.exp(-2 * np.abs(x)), difference=True, tail=2.0)
    conv = oc.Conv(kernel, UNIFORM, order=ORDER, output_shift=theta)
    inside = conv.y <= L
    with mp.workdps(30):
        exact = np.array([float(exponential_reference(mp.mpf(v), 2.0)) for v in conv.y[inside]])
    got = conv.execute(np.exp(-(UNIFORM.r**2)))[inside]
    assert np.max(np.abs(got / exact - 1)) < 1e-14


FMM_GRID = oc.grids.Uniform(h=L / 999, n=1000)
FMM_LOG = oc.grids.Log(r0=TOP * math.exp(-8), h=8 / 999, n=1000)


@pytest.mark.parametrize(
    ("kernel", "grid"),
    [
        (Fitted(lambda x: np.exp(-2 * x**2), difference=True), FMM_GRID),
        (Fitted(lambda x: np.exp(-(x**2)), homogeneous=-1), FMM_LOG),
        (Fitted(lambda x: np.exp(-2 * np.abs(x)), difference=True, tail=2.0), FMM_GRID),
        (Fitted(lambda x: np.exp(-np.abs(x)) * np.cos(5 * x), difference=True, tail=1.0), FMM_GRID),
        (Fitted(multipole(2), homogeneous=-1, tail=2.5), FMM_LOG),
    ],
    ids=["gaussian", "log_gaussian", "exponential", "oscillating", "multipole"],
)
def test_fitted_on_the_fmm_matches_dense(kernel, grid):
    expected, got = outputs(kernel, grid, 0.0, "dense"), outputs(kernel, grid, 0.0, "fmm")
    assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14


class Recorder:
    """A black box that keeps the points x it was called at."""

    def __init__(self, smooth):
        self.smooth, self.calls = smooth, []

    def __call__(self, x):
        self.calls.append(np.array(x, copy=True))
        return self.smooth(x)


def test_plan_calls_the_black_box_only_to_fit_it():
    s = Recorder(lambda x: np.exp(-2 * x**2))
    conv = oc.Conv(Fitted(s, difference=True), UNIFORM, order=ORDER)
    planned = len(s.calls)
    conv.execute(np.exp(-(UNIFORM.r**2)))
    assert planned > 0
    assert len(s.calls) == planned
    assert all(np.all(np.isfinite(x)) for x in s.calls)


def test_homogeneous_fitted_needs_a_log_grid():
    s = Recorder(lambda x: np.exp(-(x**2)))
    grid = oc.grids.Atomic(r0=0.01, h=1 / 16, n=71, t0=1 / 32)
    with pytest.raises(ValueError, match="a homogeneous Fitted kernel needs a Log grid, got Atomic"):
        oc.Conv(Fitted(s, homogeneous=-1), grid)
    assert not s.calls


@pytest.mark.parametrize(
    ("kernel", "grid", "message"),
    [
        (
            Fitted(lambda x: np.exp(-2 * np.abs(x)), difference=True),
            UNIFORM,
            "s is not smooth across x = 0 .* pass tail=kappa for a kink",
        ),
        (
            Fitted(lambda x: np.exp(-2 * np.abs(x)), difference=True),
            oc.grids.Log(),
            "s is not smooth across x = 0 .* pass tail=kappa for a kink",
        ),
        (
            Fitted(lambda x: 1 / np.cosh(x), difference=True, tail=1.0),
            UNIFORM,
            "is not smooth across x = 0 .* drop it for a smooth s",
        ),
        (
            Fitted(lambda x: np.where(x > 0, np.exp(-2 * x), 0.0), difference=True, support="r < y"),
            UNIFORM,
            "is not smooth across x = 0 .* pass s with its smooth continuation past 0",
        ),
        (
            Fitted(lambda x: np.sqrt(np.abs(x)) * np.exp(-(x**2)), difference=True),
            UNIFORM,
            "is not smooth across x = 0 .* declare its singular factor at r = y with power or log",
        ),
        (
            Fitted(lambda x: np.sqrt(np.abs(x)) * np.exp(-(x**2)), difference=True, tail=1.0),
            UNIFORM,
            "is not smooth across x = 0 .* declare its singular factor at r = y with power or log",
        ),
        (Fitted(lambda x: np.sqrt(4 - x**2), difference=True), UNIFORM, "smooth is not finite at x = "),
        (Fitted(lambda x: np.where(x < 1, 1.0, 2.0), difference=True), UNIFORM, "s is not smooth near x = (1|0.99999)"),
        (Fitted(lambda x: np.exp(-np.abs(x - 1)), difference=True), UNIFORM, "s is not smooth near x = (1|0.99999)"),
        (
            Fitted(lambda x: np.round(np.exp(-(x**2)), 15), difference=True),
            UNIFORM,
            "s is not smooth near x = .* noise past tol relative to s reads as roughness too",
        ),
        (
            Fitted(lambda x: np.exp(-(x**2)) + 1e-13 * np.sin(1e6 * x), difference=True),
            UNIFORM,
            "s is not smooth across x = 0 .* noise past tol relative to s reads as roughness too",
        ),
        (Fitted(lambda x: np.exp(1j * x), difference=True), UNIFORM, "smooth returned complex values"),
        (Fitted(lambda _: np.ones(3), difference=True), UNIFORM, "smooth must return values of the shape of x"),
        (
            Fitted(lambda x: np.exp(-(x**2)).astype(np.float32), difference=True),
            UNIFORM,
            "smooth must return float64 values, got float32",
        ),
        (
            Fitted(lambda x: np.asarray(math.exp(-(x**2))), difference=True),
            UNIFORM,
            r"smooth failed on an array of x \(TypeError: .*\): Fitted calls smooth with numpy arrays, so it needs",
        ),
        (
            Fitted(lambda x: np.asarray(1.0 if x < 0 else 2.0), difference=True),
            UNIFORM,
            r"smooth failed on an array of x \(ValueError: .*\): Fitted calls smooth with numpy arrays, so it needs",
        ),
        (
            Fitted(lambda x: np.exp(-2 * np.abs(x)), oc.power(-1, at=lambda y: y, odd=True), difference=True, tail=2.0),
            UNIFORM,
            "the factor with exponent -1 at r = y diverges on each side alone",
        ),
        (
            Fitted(
                lambda x: np.exp(-2 * np.abs(x)),
                oc.power(-0.9999999999999999, at=lambda y: y, odd=True),
                difference=True,
                tail=2.0,
            ),
            UNIFORM,
            "the factor with exponent -1 at r = y diverges on each side alone",
        ),
        (
            Fitted(lambda x: np.exp(-(x**2)), oc.power(1, at=0), difference=True),
            UNIFORM,
            "difference=True does not hold",
        ),
        (
            Fitted(lambda x: np.exp(-(x**2)), difference=True),
            oc.grids.Uniform(h=6e306, n=30, start=-8.9e307),
            "the offsets x that the plan takes reach inf, beyond float64: take units of r",
        ),
        (
            Fitted(lambda x: np.exp(-(x**2)), homogeneous=0),
            oc.grids.Log(r0=1e300, h=1e-15, n=30),
            "steps of the grid round to 0 in float64 at r = 1e\\+300",
        ),
    ],
    ids=[
        "kink_at_0",
        "kink_at_0_underflow",
        "smooth_with_tail",
        "cut_off",
        "undeclared_factor",
        "undeclared_factor_with_tail",
        "not_finite",
        "jump",
        "kink",
        "noise",
        "noise_at_0",
        "complex",
        "shape",
        "float32",
        "scalar_math",
        "scalar_branch",
        "principal_value_with_tail",
        "principal_value_with_tail_rounded",
        "flags",
        "float64",
        "coinciding",
    ],
)
def test_conv_rejects_fitted(kernel, grid, message):
    with pytest.raises(ValueError, match=message):
        oc.Conv(kernel, grid)


def test_fitted_plans_a_delay_that_vanishes_near_0():
    """The check across 0 sees the bump at x = 50 on its wide panels, and s underflows on its narrow ones."""
    s = lambda x: np.exp(-(((x - 50) / 1.5) ** 2))  # noqa: E731
    grid = oc.grids.Sinh(r0=0.5, h=0.04, n=200)
    declared = oc.Kernel(oc.Term(lambda y, r: s(y - r)), difference=True)
    expected = outputs(declared, grid, 0.0)
    with pytest.warns(UserWarning, match="s of the Fitted kernel changes faster"):  # the steps reach 28 at the far end
        got = outputs(Fitted(s, difference=True), grid, 0.0)
    assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14


def test_fit_stops_at_max_panels(monkeypatch):
    monkeypatch.setattr(fitted, "MAX_PANELS", 20)
    with pytest.raises(ValueError, match="the fit of s needs more than MAX_PANELS = 20 panels"):
        oc.Conv(Fitted(lambda x: np.cos(100 * x), difference=True), UNIFORM)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_offsets_near_the_largest_float_fit_as_at_unit_scale():
    """The midpoints of panels out to 1.5e308 passed the largest float, and the fit read s at nan."""
    got = [
        oc.Conv(
            Fitted(lambda x, scale=scale: np.exp(-((x / (1e7 * scale)) ** 2)), difference=True),
            oc.grids.Uniform(h=1.5e5 * scale, n=1000, start=-7.4e7 * scale),
            backend="dense",
        ).execute(np.ones(1000))
        / scale
        for scale in (1.0, 1e300)
    ]
    assert np.max(np.abs(got[1] - got[0])) / np.max(np.abs(got[0])) < 1e-14


def test_a_log_grid_whose_root_box_passes_the_floats_plans():
    """Nodes from 1e-250 to 5e53, 699 steps in log r: the FMM's root box ends at e^716 r0, past the floats. The first
    half of the grid holds every pair that the kernel does not round to 0 at the outputs compared."""
    kernel = Fitted(lambda x: np.exp(-((x / 5) ** 2)), homogeneous=0)
    full, half = (oc.Conv(kernel, oc.grids.Log(r0=1e-250, h=0.7, n=n)).execute(np.ones(n))[:400] for n in (1000, 500))
    assert np.max(np.abs(full - half) / half) < 1e-14


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_tail_far_steeper_than_the_steps_asks_for_a_finer_grid():
    kernel = Fitted(lambda x: np.exp(-1e5 * np.abs(x)), difference=True, tail=1e5)
    with pytest.raises(ValueError, match="refine the grid"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.1, n=50))


def test_one_fitted_kernel_plans_on_two_grids_and_stays_unchanged():
    kernel = Fitted(lambda x: np.exp(-2 * x**2), difference=True)
    terms = kernel.terms
    for grid in (UNIFORM, oc.grids.Uniform(h=0.02, n=101, start=-1.0)):
        expected, got = outputs(oc.kernels.gaussian(0.5), grid, 0.0), outputs(kernel, grid, 0.0)
        assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14
    assert kernel.terms is terms
