"""Sampled kernels (spec Section 6.4): the kernel from its samples at the offsets of the plan, against the built-ins."""

import math
import re
import warnings

import mpmath as mp
import numpy as np
import pytest
from scipy import special

import openconv as oc
from openconv.kernels import Sampled, sampled
from openconv.trapezoid import Sites
from openconv.weights import prefetch

L, TOP = 3.0, 0.8
ORDER = 10
UNIFORM = oc.grids.Uniform(h=L / 300, n=301)
LOG = oc.grids.Log(r0=TOP * math.exp(-8), h=1 / 16, n=129)
WIDE = oc.grids.Uniform(h=0.1, n=21)  # the fit of a kernel's family takes 16 samples a side: the kernel is smooth there


def lattice(grid, theta):
    """The offsets of spec 6.4 without parity: from -(n - 1) to n - 1 steps, theta past them."""
    return (np.arange(2 * grid.n - 1) - (grid.n - 1) + theta) * grid.h


def gaussian(grid, theta):
    return Sampled(np.exp(-2 * lattice(grid, theta) ** 2))


def causal_exponential(grid, theta):
    """e^(-2x) on r < y, and its smooth continuation past x = 0."""
    return Sampled(np.exp(-2 * lattice(grid, theta)), support="r < y")


def hilbert(grid, _theta):
    """1 / (pi x): the form takes 1 / x, odd in x, and the samples are 1 / pi."""
    return Sampled(np.full(2 * grid.n - 1, 1 / math.pi), form=oc.Form(oc.power(-1, at=0, odd=True)))


def abel(grid, theta):
    """K(1, rho) = 2 rho / sqrt(rho^2 - 1) on rho > 1: the form takes |rho - 1|^(-1/2), the samples the rest."""
    rho = np.exp(lattice(grid, -theta))
    return Sampled(2 * rho / np.sqrt(rho + 1), homogeneous=0, support="r > y", form=oc.Form(oc.power(-0.5, at=1)))


CASES = {  # a built-in, the same kernel as a Sampled one on a grid and an output shift, the grid and its shifts
    "gaussian": (oc.kernels.gaussian(0.5), gaussian, UNIFORM, (0.0, 0.5)),
    "causal_exponential": (oc.kernels.causal_exponential(0.5), causal_exponential, UNIFORM, (0.0, 0.5)),
    "hilbert": (oc.kernels.hilbert(), hilbert, UNIFORM, (0.5,)),
    "abel": (oc.kernels.abel(), abel, LOG, (0.0, 0.5)),
}


def outputs(kernel, grid, theta, backend="dense", **kwargs):
    conv = oc.Conv(kernel, grid, order=ORDER, output_shift=theta, backend=backend, **kwargs)
    return conv.execute(np.exp(-(grid.r**2)))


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
@pytest.mark.parametrize(("name", "theta"), [(name, theta) for name, case in CASES.items() for theta in case[3]])
def test_sampled_matches_the_builtin(name, theta):
    builtin, make, grid, _ = CASES[name]
    expected, got = outputs(builtin, grid, theta), outputs(make(grid, theta), grid, theta)
    assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "message"),
    [
        ((np.ones(3),), {"difference": True, "homogeneous": 0}, ValueError, "needs difference=True or homogeneous=q"),
        ((np.ones(3),), {"difference": False}, ValueError, "needs difference=True or homogeneous=q"),
        ((np.ones(3),), {"parity": "symmetric"}, ValueError, "parity must be None, 'even' or 'odd'"),
        ((np.ones(3),), {"homogeneous": 0, "parity": "even"}, ValueError, "that of a difference kernel's kappa"),
        ((np.ones((2, 2)),), {}, ValueError, "one-dimensional array of samples, got shape"),
        ((np.array([]),), {}, ValueError, "one-dimensional array of samples, got shape"),
        ((np.ones(3) + 0j,), {}, ValueError, "values must hold real numbers, got dtype complex128"),
        ((np.array([True, False]),), {}, ValueError, "values must hold real numbers, got dtype bool"),
        ((np.array([1.0, np.nan, np.inf]),), {}, ValueError, "values must be finite: .* got 2 that are not"),
        ((np.broadcast_to(0.0, (sampled.MAX_VALUES + 1,)),), {}, ValueError, "takes at most"),
        ((np.ones(3),), {"form": "x"}, TypeError, "form must be a Form or None, got 'x'"),
        ((np.ones(3),), {"form": oc.Form(oc.power(-1, at=1))}, ValueError, "with its point at 0 .* lies at 1"),
        ((np.ones(3),), {"homogeneous": 0, "form": oc.Form(oc.log(at=0))}, ValueError, "with its point at 1"),
        ((np.ones(3),), {"support": "left"}, ValueError, "support must be"),
        (
            (np.ones(3),),
            {"form": oc.Form(extra=[oc.power(0.5, at=0, odd=True)])},
            NotImplementedError,
            "no odd version",
        ),
        ((np.ones(3),), {"form": oc.Form(extra=[oc.power(2, at=0)])}, ValueError, "is a polynomial in x"),
        (
            (np.ones(3),),
            {"form": oc.Form(extra=[oc.power(0.5 + m, at=0) for m in range(sampled.MAX_FAMILIES + 1)])},
            ValueError,
            "takes at most 8 extra families, got 9",
        ),
    ],
)
def test_sampled_rejects(args, kwargs, error, message):
    with pytest.raises(error, match=message):
        Sampled(*args, **kwargs)


@pytest.mark.parametrize(
    ("kernel", "grid", "theta", "message"),
    [
        (Sampled(np.ones(5)), LOG, 0.0, "a difference Sampled kernel needs a Uniform grid, got Log"),
        (
            Sampled(np.ones(5), homogeneous=0),
            UNIFORM,
            0.0,
            "a homogeneous Sampled kernel needs a Log grid, got Uniform",
        ),
        (Sampled(np.ones(5)), UNIFORM, 0.0, "has 5 values, but the plan needs 601, for the offsets from -300 to 300"),
        (Sampled(np.ones(5), homogeneous=0), LOG, 0.5, "has 5 values, but the plan needs 257"),
    ],
)
def test_sampled_needs_the_lattice_of_its_plan(kernel, grid, theta, message):
    with pytest.raises(ValueError, match=message):
        oc.Conv(kernel, grid, order=ORDER, output_shift=theta)


def coarse(grid, theta):
    """8 samples a period, which the polynomials of the FMM do not hold between the samples."""
    x = lattice(grid, theta)
    return Sampled(np.cos(2 * np.pi * x / (8 * grid.h)) * np.exp(-((x / 0.5) ** 2)))


def rounded(grid, theta):
    """The Gaussian in float32, whose rounding the polynomials of the FMM do not hold to eps: finer samples do not help."""
    return Sampled(gaussian(grid, theta).values.astype(np.float32))


@pytest.mark.parametrize(
    ("make", "backend", "warned"),
    [(coarse, "fmm", True), (rounded, "fmm", True), (coarse, "dense", False), (gaussian, "fmm", False)],
    ids=["coarse", "float32", "dense", "resolved"],
)
def test_sampled_warns_where_the_fmm_cannot_interpolate(make, backend, warned):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        oc.Conv(make(UNIFORM, 0.0), UNIFORM, order=ORDER, backend=backend)
    found = [str(w.message) for w in caught if "polynomials of degree 16" in str(w.message)]
    assert len(found) == warned
    if warned:
        assert re.search(r"miss eps at \d+ of its 601 samples, from x = y - r = -[\d.]+ to [\d.]+", found[0])
        assert "a larger eps" in found[0]


def half_line(grid, theta):
    """The offsets of spec 6.4 under kernel parity: from 0 to n - 1 steps, theta past them."""
    return (np.arange(grid.n) + theta) * grid.h


@pytest.mark.parametrize(
    ("builtin", "kernel", "theta"),
    [
        (oc.kernels.gaussian(0.5), lambda t: Sampled(np.exp(-2 * half_line(UNIFORM, t) ** 2), parity="even"), 0.0),
        (oc.kernels.gaussian(0.5), lambda t: Sampled(np.exp(-2 * half_line(UNIFORM, t) ** 2), parity="even"), 0.5),
        (  # kappa = 1 / (pi x) is odd, and so is the form's 1 / x: the samples of kappa / S are even
            oc.kernels.hilbert(),
            lambda _t: Sampled(
                np.full(UNIFORM.n, 1 / math.pi),
                parity="odd",
                form=oc.Form(oc.power(-1, at=0, odd=True)),
            ),
            0.5,
        ),
    ],
    ids=["gaussian", "gaussian_half", "hilbert"],
)
def test_sampled_takes_the_negative_offsets_from_the_parity_of_kappa(builtin, kernel, theta):
    expected, got = outputs(builtin, UNIFORM, theta), outputs(kernel(theta), UNIFORM, theta)
    assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14


@pytest.mark.parametrize(
    ("grid", "theta", "count"),
    [
        (UNIFORM, 0.0, 3 * 301 - 2),
        (UNIFORM, 0.5, 3 * 301 - 2),
        (oc.grids.Uniform(h=0.01, n=301, start=0.005), 0.0, 3 * 301 - 1),
    ],
    ids=["from_zero", "from_zero_half", "from_half_a_step"],
)
def test_sampled_under_data_parity_holds_the_full_line(grid, theta, count):
    """Parity takes the data onto the full line, n - 1 or n nodes more, and the kernel's offsets with it (spec 7)."""
    first = count - 2 * grid.n + 1
    x = (np.arange(-(grid.n - 1), first + grid.n) + theta) * grid.h
    kernel = Sampled(np.exp(-2 * x**2))
    assert len(kernel.values) == count
    f = np.exp(-(grid.r**2))
    expected = oc.Conv(oc.kernels.gaussian(0.5), grid, order=ORDER, output_shift=theta, parity="even").execute(f)
    got = oc.Conv(kernel, grid, order=ORDER, output_shift=theta, parity="even").execute(f)
    assert np.max(np.abs(got - expected)) / np.max(np.abs(expected)) < 1e-14


@pytest.mark.parametrize(
    ("kernel", "parity", "theta", "message"),
    [
        (Sampled(np.ones(301), parity="even"), None, 0.25, "parity='even' .* needs output_shift 0 or 0.5, got 0.25"),
        (Sampled(np.ones(5), parity="odd"), None, 0.0, "has 5 values, but the plan needs 301, for the offsets from 0"),
        (Sampled(np.ones(601)), "even", 0.0, "needs 901, for the offsets from -300 to 600 steps, on the full line"),
    ],
    ids=["shift", "half_line", "full_line"],
)
def test_sampled_parity_needs_its_layout(kernel, parity, theta, message):
    with pytest.raises(ValueError, match=message):
        oc.Conv(kernel, UNIFORM, order=ORDER, output_shift=theta, parity=parity)


def test_homogeneous_sampled_raises_where_parity_folds_it():
    """A kernel on r > y only keeps its plan under parity (spec 7), but one that reaches r < y would take K(y, -r)."""
    kernel = Sampled(np.ones(2 * LOG.n - 1), homogeneous=0)
    with pytest.raises(ValueError, match="parity folds K\\(y, -r\\) into the kernel"):
        oc.Conv(kernel, LOG, order=ORDER, parity="even")


@pytest.mark.parametrize("parity", [None, "even"])
def test_sampled_estimates_its_error_on_its_own_samples(parity):
    """The plans on every second and fourth node take every second and fourth sample: the estimate of the built-in."""
    n = UNIFORM.n
    first = 0 if parity is None else n - 1
    x = np.arange(-(n - 1), first + n) * UNIFORM.h
    f = np.exp(-(UNIFORM.r**2))
    conv = oc.Conv(Sampled(np.exp(-2 * x**2)), UNIFORM, order=ORDER, parity=parity)
    expected = oc.Conv(oc.kernels.gaussian(0.5), UNIFORM, order=ORDER, parity=parity).estimate_error(f)
    got = conv.estimate_error(f)
    assert np.array_equal(got.error, expected.error, equal_nan=True)
    assert conv.summary().startswith("a Sampled kernel on Uniform(")


def smooth(r):
    return np.exp(-r) * np.cos(r)


def test_sampled_takes_an_extra_family_of_its_samples():
    """kappa = e^(-x^2 / 8) (1 + x^2 log|x|): declaring the family x^2 log|x| at x = 0 splits the kernel into
    g + c x^2 log|x|, with c fitted from the samples nearest x = 0, 1000 times closer than the samples alone (spec 6.4)."""
    x = lattice(WIDE, 0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.exp(-(x**2) / 8) * (1 + np.where(x == 0, 0.0, x**2 * np.log(np.abs(x))))

    def exact(y):
        def integrand(r):
            d = y - r
            return mp.exp(-(d**2) / 8) * (1 + (0 if d == 0 else d**2 * mp.log(abs(d)))) * mp.exp(-r) * mp.cos(r)

        with mp.workdps(20):
            y = mp.mpf(float(y))
            return float(mp.quad(integrand, sorted({mp.mpf(0), mp.mpf(2), *([y] if y < 2 else [])})))

    errors = []
    for form in (oc.Form(extra=[oc.power(2, at=0, logs=1)]), None):
        conv = oc.Conv(Sampled(values, form=form), WIDE, order=6, output_shift=0.5)
        errors.append(np.max(np.abs(conv.execute(smooth(WIDE.r)) - [exact(y) for y in conv.y])))
    assert errors[0] < errors[1] / 1000


def test_a_family_splits_a_sampled_kernel_into_terms_that_add_up_to_its_samples():
    """kappa = 2 |x| K_1(|x|) = g + c x^2 log|x| (chain example 1): the terms add up to the samples, and the fit gives
    g(0) where the family has its point, whatever the sample there holds (spec 6.4)."""
    grid = oc.grids.Uniform(h=1 / 16, n=65)
    x = np.arange(-(grid.n - 1), grid.n) * grid.h
    exact = np.where(x == 0, 2.0, 2 * np.abs(x) * special.k1(np.where(x == 0, 1.0, np.abs(x))))
    values = exact[grid.n - 1 :].copy()
    values[0] = 0.0
    kernel = Sampled(values, parity="even", form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
    bound = kernel.bind(grid, 0.0, order=6, eps=1e-10)
    np.testing.assert_allclose(bound.by_terms(np.zeros_like(x), -x), exact, rtol=1e-12)
    np.testing.assert_allclose(bound(np.zeros_like(x), -x), exact, rtol=1e-12)


def test_a_sampled_family_on_too_few_samples_raises():
    """The fit of a family's coefficient needs 7 samples on each side of x = 0, but a grid of 6 nodes holds 5."""
    kernel = Sampled(np.ones(11), form=oc.Form(extra=[oc.power(0.5, at=0)]))
    with pytest.raises(ValueError, match=r"holds 5 samples on each side of x = 0, but the fit of 1 family member"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.1, n=6), order=2)


def test_a_sampled_family_whose_coefficient_the_samples_hold_too_briefly_raises():
    """kappa = e^(-2 x^2) (1 + x^2 log|x|) at h = 0.1: the fits of the coefficient agree only 4 steps from x = 0, but
    order 6 corrects up to 8 steps from it (spec 6.4)."""
    grid = oc.grids.Uniform(h=0.1, n=31)
    x = lattice(grid, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.exp(-2 * x**2) * (1 + np.where(x == 0, 0.0, x**2 * np.log(np.abs(x))))
    kernel = Sampled(values, form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
    with pytest.raises(ValueError, match=r"only 4 steps from x = 0, .* but order 6 needs 8: a finer grid"):
        oc.Conv(kernel, grid, order=6)


@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(("grid", "point", "kwargs"), [(WIDE, 0, {}), (LOG, 1, {"homogeneous": 0})], ids=["x", "rho"])
def test_sampled_reads_no_sample_where_its_family_is_infinite(grid, point, kwargs, backend):
    """kappa = e^(-x^2 / 8) (1 + |x|^(-1/2)) is infinite at x = 0, and K(1, rho) = e^(-log^2 rho / 8) (1 + |rho -
    1|^(-1/2)) at rho = 1, where the plan reads no sample: any finite value stands in for it, on either backend."""
    z = lattice(grid, 0.0)
    with np.errstate(divide="ignore"):
        values = np.exp(-(z**2) / 8) * (1 + np.abs(np.expm1(z) if point else z) ** -0.5)
    out = []
    for placeholder in (0.0, 1e300):
        values[grid.n - 1] = placeholder
        kernel = Sampled(values, form=oc.Form(extra=[oc.power(-0.5, at=point)]), **kwargs)
        out.append(oc.Conv(kernel, grid, order=6, backend=backend).execute(smooth(grid.r)))
    assert np.array_equal(out[0], out[1])


def test_sampled_lists_the_meetings_of_its_families():
    """The family |x|^(1/2) at r = y meets each grid end, where the result can carry |y - y*|^(3/2) (spec 8)."""
    kernel = Sampled(np.ones(21), form=oc.Form(extra=[oc.power(0.5, at=0)]))
    lines = oc.Conv(kernel, oc.grids.Uniform(h=0.1, n=11), order=4).summary().splitlines()
    for end in (0, 1):
        assert (
            f"  y* = {end}: kernel point y, grid end {end}; e = 3/2, 5/2, 7/2, 9/2; warning: no family declared"
            in lines
        )


def test_sampled_family_among_the_nodes_of_a_limit_row_raises():
    """|x|^(-3/4) meets the data's |r - 1|^(-3/4) at y = 1, whose limit row interpolates the data near the family."""
    kernel = Sampled(np.ones(21), form=oc.Form(oc.power(-0.75, at=0), extra=[oc.power(0.5, at=0)]))
    data, result = oc.Form(oc.power(-0.75, at=1.0)), oc.Form(oc.power(-0.5, at=1.0))
    with pytest.raises(NotImplementedError, match=r"an extra family of the kernel at r = 1 lies among its nodes"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.2, n=11), order=4, data=data, result=result)


def test_a_limit_row_that_reads_a_sampled_kernel_between_its_samples_raises():
    """|r - y|^(-3/4) meets the data's |r - 0.7|^(-3/4) at the output y = 0.7, where the limit row takes the kernel at
    r - y = 0, between its samples: 15 samples are too few for its polynomials of degree 16 (spec 6.4)."""
    kernel = Sampled(np.ones(15), form=oc.Form(oc.power(-0.75, at=0)))
    data, result = oc.Form(oc.power(-0.75, at=0.7)), oc.Form(oc.power(-0.5, at=0.7))
    with pytest.raises(ValueError, match=r"the limit row at y = 0\.7 takes the kernel's coefficient at r = 0\.7"):
        oc.Conv(kernel, oc.grids.Uniform(h=0.2, n=8), order=4, output_shift=0.5, data=data, result=result)
