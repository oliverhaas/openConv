"""Sampled kernels (spec Section 6.4): the kernel from its samples at the offsets of the plan, against the built-ins."""

import itertools
import math
import re
import warnings

import mpmath as mp
import numpy as np
import pytest
from scipy import integrate, special

import openconv as oc
from openconv._core.lattice import polynomial
from openconv.kernels import Sampled, sampled
from openconv.trapezoid import Sites
from openconv.weights import prefetch

L, TOP = 3.0, 0.8
ORDER = 10
UNIFORM = oc.grids.Uniform(h=L / 300, n=301)
LOG = oc.grids.Log(r0=TOP * math.exp(-8), h=1 / 16, n=129)
FINE = oc.grids.Log(r0=TOP * math.exp(-8), h=1 / 32, n=257)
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
    """K(1, rho) = 2 rho / sqrt(rho^2 - 1) on rho > 1: the form takes |rho - 1|^(-1/2), the samples the rest. On FINE,
    -y lies past end reach, so the built-in leaves it in u as the samples do."""
    rho = np.exp(lattice(grid, -theta))
    return Sampled(2 * rho / np.sqrt(rho + 1), homogeneous=0, support="r > y", form=oc.Form(oc.power(-0.5, at=1)))


CASES = {  # a built-in, the same kernel as a Sampled one on a grid and an output shift, the grid and its shifts
    "gaussian": (oc.kernels.gaussian(0.5), gaussian, UNIFORM, (0.0, 0.5)),
    "causal_exponential": (oc.kernels.causal_exponential(0.5), causal_exponential, UNIFORM, (0.0, 0.5)),
    "hilbert": (oc.kernels.hilbert(), hilbert, UNIFORM, (0.5,)),
    "abel": (oc.kernels.abel(), abel, FINE, (0.0, 0.5)),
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
        (
            (np.array([1.0, np.nan, np.inf]),),
            {},
            ValueError,
            "values must be finite: .* stands in .* got 2 that are not",
        ),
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
    np.testing.assert_allclose(got.error, expected.error, rtol=1e-12, atol=0)
    assert conv.summary().startswith("a Sampled kernel on Uniform(")


def smooth(r):
    return np.exp(-r) * np.cos(r)


def with_family(x, scale):
    """kappa = e^(-scale x^2) (1 + x^2 log|x|) at the offsets x."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.exp(-scale * x**2) * (1 + np.where(x == 0, 0.0, x**2 * np.log(np.abs(x))))


def with_family_exact(y, scale, top, power=0.0):
    """The integral of e^(-scale (y - r)^2) (1 + (y - r)^2 log|y - r|) r^power e^(-r) cos r over 0 < r < top, to 20
    digits."""

    def integrand(r):
        d = y - r
        kernel = mp.exp(-scale * d**2) * (1 + (0 if d == 0 else d**2 * mp.log(abs(d))))
        return kernel * r**power * mp.exp(-r) * mp.cos(r)

    with mp.workdps(20):
        y = mp.mpf(float(y))
        return float(mp.quad(integrand, sorted({mp.mpf(0), mp.mpf(top), *([y] if 0 < y < top else [])})))


def test_sampled_takes_an_extra_family_of_its_samples():
    """kappa = e^(-x^2 / 8) (1 + x^2 log|x|): declaring the family x^2 log|x| at x = 0 splits the kernel into
    g + c x^2 log|x|, with c fitted from the samples nearest x = 0, 1000 times closer than the samples alone (spec 6.4)."""
    values = with_family(lattice(WIDE, 0.5), 1 / 8)
    errors = []
    for form in (oc.Form(extra=[oc.power(2, at=0, logs=1)]), None):
        conv = oc.Conv(Sampled(values, form=form), WIDE, order=6, output_shift=0.5)
        expected = [with_family_exact(y, 1 / 8, 2.0) for y in conv.y]
        errors.append(np.max(np.abs(conv.execute(smooth(WIDE.r)) - expected)))
    assert errors[0] < errors[1] / 1000


def chain_kernel(grid, count):
    """P = 2|x| K_1(|x|) of chain example 1, even, at the offsets 0 to count - 1 steps."""
    x = np.arange(count) * grid.h
    values = np.where(x == 0, 2.0, 2 * x * special.k1(np.where(x == 0, 1.0, x)))
    return Sampled(values, parity="even", form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))


def chain_data(r):
    """P' = -2 r K_0(|r|) of chain example 1, odd, with the family r log|r| at r = 0."""
    a = np.abs(r)
    return np.where(a == 0, 0.0, -2 * r * special.k0(np.where(a == 0, 1.0, a)))


def chain_exact(y, lo, hi):
    """The integral of P'(r) P(y - r) over lo < r < hi, cut at r = 0 and r = y."""

    def integrand(r):
        d = abs(y - r)
        return float(chain_data(np.array(r))) * (2.0 if d == 0 else 2 * d * float(special.k1(d)))

    cuts = sorted({lo, hi, *(c for c in (0.0, float(y)) if lo < c < hi)})
    return sum(
        integrate.quad(integrand, a, b, limit=400, epsabs=1e-13, epsrel=1e-12)[0] for a, b in itertools.pairwise(cuts)
    )


@pytest.mark.parametrize(("n", "bound"), [(65, 1e-5), (129, 5e-8)])
def test_a_split_sampled_kernel_holds_the_order_of_its_plan(n, bound):
    """F' = P' * P of chain example 1 on [-4, 4], with the family x^2 log|x| of P at r = y and log|r| of P' at r = 0:
    range ends past the reach of the split take the samples, the terms nearer y (spec 6.4)."""
    grid = oc.grids.Uniform(h=4 / (n - 1), n=n)
    kernel = chain_kernel(grid, 2 * grid.n - 1)  # data parity takes the offsets of the full line
    conv = oc.Conv(kernel, grid, order=6, parity="odd", data=oc.Form(extra=[oc.log(at=0)]))
    got = conv.execute(chain_data(grid.r))
    assert np.max(np.abs(got - [chain_exact(y, -4.0, 4.0) for y in conv.y])) < bound


@pytest.mark.slow
def test_a_split_sampled_kernel_keeps_the_factor_at_y_where_an_absorber_stencil_comes_near_y():
    """F' = P' * P of chain example 1 on [0, 4] at h = 1/8, with log r at r = 0. Past the reach of the split the
    absorbers leave the factor at y to u. Where a stencil comes within order + 2 steps of y they keep it (spec 9.4)."""
    grid = oc.grids.Uniform(h=1 / 8, n=33)
    conv = oc.Conv(chain_kernel(grid, grid.n), grid, order=6, data=oc.Form(extra=[oc.log(at=0)]))
    got = conv.execute(chain_data(grid.r))
    assert np.max(np.abs(got - [chain_exact(y, 0.0, 4.0) for y in conv.y])) < 5e-3  # 2.2e-3


@pytest.mark.parametrize(("theta", "bound"), [(0.0, 5e-8), (0.5, 5e-8)])
def test_a_split_sampled_kernel_beats_its_samples_alone(theta, bound):
    """kappa = e^(-2 x^2) (1 + x^2 log|x|) at h = 0.05 on [0, 3]: the split keeps order 6, where the samples alone
    leave the family to the trapezoid rule, with 3e-5 and 1.6e-5 measured at theta 0 and 1/2 (spec 6.4)."""
    grid = oc.grids.Uniform(h=0.05, n=61)
    kernel = Sampled(with_family(lattice(grid, theta), 2), form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
    conv = oc.Conv(kernel, grid, order=6, output_shift=theta)
    got = conv.execute(smooth(grid.r))
    assert np.max(np.abs(got - [with_family_exact(y, 2, 3.0) for y in conv.y])) < bound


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


@pytest.mark.parametrize(
    ("n", "order", "scale", "families", "power", "bound"),
    [
        (61, 6, 2, [2], 0.5, 5e-7),
        (61, 15, 0.5, [2], 0.0, 3e-5),
        (61, 6, 2, [2, 4, 6], 0.0, 4e-6),
        (7, 4, 2, [2], 0.0, 4e-6),
    ],
    ids=["data point", "order 15", "three members", "seven nodes"],
)
def test_a_family_the_split_cannot_hold_keeps_its_absorbers(n, order, scale, families, power, *, bound):  # noqa: PLR0913
    """kappa = e^(-scale x^2) (1 + x^2 log|x|) at h = 0.05: a data point keeps the members at every distance, order 15
    needs a reach of 17 steps, three members need 17 samples a side and 7 nodes hold 6, where the fit takes at most 16.
    There the absorbers correct the families, below the errors of the samples alone (spec 6.4)."""
    grid = oc.grids.Uniform(h=0.05, n=n)
    form = oc.Form(extra=[oc.power(a, at=0, logs=1) for a in families])
    data = oc.Form(oc.power(power, at=0)) if power else None
    conv = oc.Conv(
        Sampled(with_family(lattice(grid, 0.5), scale), form=form),
        grid,
        order=order,
        output_shift=0.5,
        data=data,
    )
    expected = [with_family_exact(y, scale, float(grid.r[-1]), power) for y in conv.y]
    assert np.max(np.abs(conv.execute(smooth(grid.r)) - expected)) < bound


def test_a_sampled_family_whose_coefficient_the_samples_hold_too_briefly_raises():
    """kappa = e^(-2 x^2) (1 + x^2 log|x|) at h = 0.1: the fits of the coefficient agree only 4 steps from x = 0, but
    order 6 corrects up to 8 steps from it (spec 6.4)."""
    grid = oc.grids.Uniform(h=0.1, n=31)
    kernel = Sampled(with_family(lattice(grid, 0.0), 2), form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
    with pytest.raises(ValueError, match=r"only 4 steps from x = 0, .* but order 6 needs 8: a lower order"):
        oc.Conv(kernel, grid, order=6)


def test_a_split_of_float32_samples_names_their_rounding():
    """float32 rounding of kappa = e^(-x^2 / 2) (1 + x^2 log|x|) at h = 1/40 leaves one step from x = 0 where the fits
    of the coefficient agree, against the two that order 0 needs."""
    grid = oc.grids.Uniform(h=1 / 40, n=41)
    values = with_family(lattice(grid, 0.0), 0.5).astype(np.float32).astype(float)
    kernel = Sampled(values, form=oc.Form(extra=[oc.power(2, at=0, logs=1)]))
    with pytest.raises(ValueError, match=r"only 1 step from x = 0, .* noise or float32 rounding in the samples"):
        oc.Conv(kernel, grid, order=0)


@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(("grid", "point", "kwargs"), [(WIDE, 0, {}), (LOG, 1, {"homogeneous": 0})], ids=["x", "rho"])
def test_sampled_reads_no_sample_where_its_family_is_infinite(grid, point, kwargs, backend):
    """kappa = e^(-x^2 / 8) (1 + |x|^(-1/2)) is infinite at x = 0, and K(1, rho) = e^(-log^2 rho / 8) (1 + |rho -
    1|^(-1/2)) at rho = 1, where the plan reads no sample: any finite value stands in for it, on either backend.
    A first plan fills the store, so that one planner takes both."""
    z = lattice(grid, 0.0)
    with np.errstate(divide="ignore"):
        values = np.exp(-(z**2) / 8) * (1 + np.abs(np.expm1(z) if point else z) ** -0.5)

    def plan(placeholder):
        values[grid.n - 1] = placeholder
        kernel = Sampled(values, form=oc.Form(extra=[oc.power(-0.5, at=point)]), **kwargs)
        return oc.Conv(kernel, grid, order=6, backend=backend)

    plan(0.0)
    out = [plan(placeholder).execute(smooth(grid.r)) for placeholder in (0.0, 1e300)]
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


@pytest.mark.parametrize(
    ("kernel", "grid", "c"),
    [
        (Sampled(np.ones(15), form=oc.Form(oc.power(-0.75, at=0))), oc.grids.Uniform(h=0.2, n=8), 0.7),
        (
            Sampled(np.ones(15), homogeneous=-1.0, form=oc.Form(oc.power(-0.75, at=1))),
            oc.grids.Log(r0=1.0, h=0.2, n=8),
            math.exp(0.2 * 3.5),
        ),
    ],
    ids=["difference", "homogeneous"],
)
def test_a_limit_row_that_reads_a_sampled_kernel_between_its_samples_raises(kernel, grid, c):
    """The kernel's point at r = y meets the data's point at the output y = c, where the limit row takes the kernel
    between its samples: 15 samples are too few for its polynomials of degree 16 (spec 6.4)."""
    data, result = oc.Form(oc.power(-0.75, at=c)), oc.Form(oc.power(-0.5, at=c))
    at = re.escape(f"{c:.6g}")
    with pytest.raises(ValueError, match=rf"the limit row at y = {at} takes .*: a Sampled kernel is nan between"):
        oc.Conv(kernel, grid, order=4, output_shift=0.5, data=data, result=result)


def numpy_polynomial(samples, scale, s, c, degree):
    """sampled._polynomial on c6561f6, the reference that the C loop matches bit for bit."""
    lo = np.clip(c - degree // 2, 0, len(samples) - degree - 1)
    nodes = lo[:, None] + np.arange(degree + 1)
    v = samples[nodes]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(scale[c][:, None] != 0, np.log(np.abs(v)), v)
        q = sampled.WEIGHTS[degree] / (s[:, None] - nodes)
        total = q.sum(1)
        return (q * v).sum(1) / total, np.abs(q).sum(1) / np.abs(total), np.abs(v).max(1)


def bits(x):
    """The bits of x, with every NaN the same NaN."""
    return np.where(np.isnan(x), np.nan, x).view(np.uint64)


def samples_of(kind, rng):
    if kind == "mixed":
        return rng.standard_normal(40), rng.integers(-1, 2, 40).astype(np.int8)
    if kind == "zero":
        samples = rng.uniform(0.5, 2.0, 40)
        samples[20] = 0.0
        return samples, np.ones(40, np.int8)
    if kind == "nan":
        samples = rng.standard_normal(40)
        samples[5], samples[30] = np.nan, np.inf
        return samples, rng.integers(-1, 2, 40).astype(np.int8)
    samples = rng.uniform(0.5, 2.0, 17)
    samples.flags.writeable = False
    return samples, rng.integers(-1, 2, 17).astype(np.int8)


@pytest.mark.parametrize("count", [1, 8, 9, 1000])
@pytest.mark.parametrize("kind", ["mixed", "zero", "nan", "few"])
@pytest.mark.parametrize("degree", [sampled.DEGREE, sampled.DEGREE - 2])
def test_the_polynomial_between_samples_matches_numpy_bit_for_bit(degree, kind, count):
    rng = np.random.default_rng([degree, len(kind), count])
    samples, scale = samples_of(kind, rng)
    n = len(samples)
    s = rng.uniform(0, n - 1, count)
    edges = [0.5, 1.25, n - 1.5, n - 1.25][:count]
    s[: len(edges)] = edges
    c = np.clip(np.rint(s), 0, n - 1).astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(np.abs(samples))
    got = polynomial(samples, logs, scale, s, c, sampled.WEIGHTS[degree])
    want = numpy_polynomial(samples, scale, s, c, degree)
    for a, b in zip(got, want, strict=True):
        assert np.array_equal(bits(a), bits(b))


@pytest.mark.parametrize(
    "change",
    [
        {"c": np.array([-1])},
        {"c": np.array([40])},
        {"s": np.array([3.5, 4.5])},
        {"logs": np.zeros(39)},
        {"scale": np.zeros(39, np.int8)},
        {"samples": np.ones(16), "logs": np.zeros(16), "scale": np.zeros(16, np.int8)},
        {"samples": np.ones(100), "logs": np.zeros(100), "scale": np.zeros(100, np.int8), "weights": np.ones(65)},
    ],
    ids=["c below", "c past", "s and c", "logs", "scale", "too few samples", "too many weights"],
)
def test_the_polynomial_rejects_inputs_that_leave_its_arrays(change):
    args = {
        "samples": np.ones(40),
        "logs": np.zeros(40),
        "scale": np.zeros(40, np.int8),
        "s": np.array([3.5]),
        "c": np.array([3]),
        "weights": sampled.WEIGHTS[sampled.DEGREE],
    }
    with pytest.raises(ValueError, match="polynomial"):
        polynomial(**(args | change))
