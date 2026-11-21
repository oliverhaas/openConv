"""The plan (spec Sections 5.3, 12 and 13): Conv checks its inputs and builds T and C, and execute applies them."""

import math
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from test_fmm import MACHINE, TINY, Reference, data, offsets

import openconv as oc
from openconv.trapezoid import Sites
from openconv.weights import prefetch

GRID = oc.grids.Uniform(h=0.05, n=21)
LOG = oc.grids.Log(r0=0.05, h=0.1, n=21)
POLY = (0.3, -1.2, 0.8, 2.0, -0.7, 0.4)  # degree 5, below the default order 6
BIG = oc.grids.Uniform(h=1 / 4000, n=3001)
RL = oc.Kernel(oc.Term(1 / math.gamma(0.5), oc.power(-0.5, at=lambda y: y)), support="r < y")


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of RL's sites, computed in parallel: Conv computes what is missing one by one."""
    prefetch(
        [
            p
            for grid, theta in ((GRID, 0.0), (GRID, 0.5), (LOG, 0.0), (BIG, 0.0))
            for p in Sites(RL, grid, theta=theta).needed()
        ],
    )


@pytest.fixture(scope="module")
def conv():
    return oc.Conv(RL, GRID)


@pytest.fixture(scope="module")
def mirror_conv():
    """A plan with parity on a Uniform grid, which takes the samples onto the full line (spec 7)."""
    return oc.Conv(RL, GRID, parity="even")


@pytest.fixture(scope="module")
def fmm_conv():
    """A plan above the dense limit of 2000 nodes, where "auto" takes the FMM."""
    return oc.Conv(RL, BIG)


def poly(r):
    return sum(a * r**m for m, a in enumerate(POLY))


@pytest.mark.parametrize("shift", [0.0, 0.5])
def test_execute_is_exact_for_polynomials(shift):
    conv = oc.Conv(RL, GRID, output_shift=shift)
    gammas = [math.gamma(m + 1) / math.gamma(m + 1.5) for m in range(len(POLY))]
    exact = [sum(a * v ** (m + 0.5) * g for m, (a, g) in enumerate(zip(POLY, gammas, strict=True))) for v in conv.y]
    inside = conv.y <= GRID.r[-1]  # past the grid end, the integral stops at the end
    assert np.max(np.abs(conv.execute(poly(GRID.r)) - exact)[inside]) < 1e-14
    assert conv.output_grid == GRID.shifted(shift)
    assert np.allclose(conv.y, conv.output_grid.r, rtol=1e-14, atol=0)


def test_a_shift_that_snaps_to_0_puts_the_outputs_on_the_nodes():
    """output_shift 1e-13 is the shift 0 (spec 10, step 5), so y[0] is 0, where the plan computes g: at y = 5e-15 the
    result differs by 2.4e-8."""
    conv = oc.Conv(RL, GRID, output_shift=1e-13)
    gammas = [math.gamma(m + 1) / math.gamma(m + 1.5) for m in range(len(POLY))]
    exact = [sum(a * v ** (m + 0.5) * g for m, (a, g) in enumerate(zip(POLY, gammas, strict=True))) for v in conv.y]
    assert np.max(np.abs(conv.execute(poly(GRID.r)) - exact)) < 1e-14
    assert conv.output_grid == GRID


@pytest.mark.parametrize(
    "f",
    [
        list(np.linspace(-1, 1, 21)),
        np.arange(21),
        np.arange(21, dtype=np.float32) / 7,
        np.arange(21) % 3 == 0,
        np.array([Fraction(j, 7) for j in range(21)], dtype=object),
    ],
    ids=["list", "int", "float32", "bool", "fractions"],
)
def test_execute_reads_numeric_input_as_float64(conv, f):
    got = conv.execute(f)
    assert got.dtype == np.float64
    assert got.shape == (21,)
    assert np.array_equal(got, conv.execute(np.asarray(f, float)))


@pytest.mark.parametrize(
    "f",
    [
        np.array([complex(j, 1) for j in range(21)], dtype=object),
        np.array([np.complex128(j + 1j) for j in range(21)], dtype=object),
        [Fraction(j, 7) for j in range(20)] + [np.complex64(1 + 1j)],
    ],
    ids=["complex", "numpy-complex", "fractions-and-numpy-complex"],
)
def test_execute_reads_object_arrays_of_complex_numbers_as_complex128(conv, f):
    got = conv.execute(f)
    assert got.dtype == np.complex128
    assert np.array_equal(got, conv.execute(np.asarray(f, complex)))


@pytest.mark.parametrize("plan", ["conv", "mirror_conv"])
def test_execute_takes_complex_data_and_columns(plan, request):
    conv = request.getfixturevalue(plan)
    a, b = np.exp(GRID.r), np.cos(3 * GRID.r)
    z = conv.execute(a + 1j * b)
    assert z.dtype == np.complex128
    assert np.allclose(z, conv.execute(a) + 1j * conv.execute(b), rtol=1e-15, atol=0)
    columns = conv.execute(np.stack([a, b, a - b], axis=1))
    assert columns.shape == (21, 3)
    assert np.allclose(columns[:, 2], conv.execute(a - b), rtol=1e-14, atol=0)
    assert conv.execute(np.stack([a, b], axis=1).astype(np.complex64)).dtype == np.complex128


@pytest.mark.parametrize(
    ("f", "error", "message"),
    [
        (lambda r: np.exp(-(r**2)), TypeError, "f must be a numeric array, got function"),
        (["a"] * 21, TypeError, "f must be a numeric array, got list of dtype <U1"),
        ([[1.0], [1.0, 2.0]], TypeError, "f must be a numeric array, got list"),
        ([np.exp] * 21, TypeError, "f must be a numeric array, got list"),
        ([0.5] * 20 + [None], TypeError, "f must be a numeric array, got list"),
        (np.array(["1"] * 21, dtype=object), TypeError, "f must be a numeric array, got ndarray"),
        ([10**400] * 21, ValueError, "f holds numbers beyond the range of float64"),
        pytest.param(
            np.full(21, np.longdouble("1e400")),
            ValueError,
            "f holds numbers beyond the range of float64",
            marks=pytest.mark.skipif(bool(np.finfo(np.longdouble).max <= np.finfo(float).max), reason="no long double"),
        ),
        ([0.5] * 20 + [np.nan], ValueError, "the sample at r = 1 is nan"),
        (np.stack([np.ones(21), np.r_[np.ones(10), -np.inf, np.ones(10)]], axis=1), ValueError, "r = 0.5 in column 1"),
        (np.ones(20), ValueError, r"f must have shape \(n,\) or \(n, m\) with n = 21, got shape \(20,\)"),
        (np.ones((21, 2, 2)), ValueError, r"got shape \(21, 2, 2\)"),
        (1.0, ValueError, r"got shape \(\)"),
    ],
    ids=[
        "callable",
        "strings",
        "ragged",
        "callables",
        "none",
        "object-strings",
        "huge",
        "long-double",
        "nan",
        "inf-in-column",
        "length",
        "three-d",
        "scalar",
    ],
)
def test_execute_rejects(conv, f, error, message):
    with pytest.raises(error, match=message):
        conv.execute(f)


def test_execute_asks_for_the_limit_of_f_over_s_where_the_data_form_is_0():
    """f / S by division is nan at the point of S = r^(1/2), where the plan reads the smooth part (spec Section 12)."""
    conv = oc.Conv(RL, GRID, data=oc.Form(oc.power(0.5, at=0)))
    with np.errstate(invalid="ignore"):
        f = np.sqrt(GRID.r) / np.sqrt(GRID.r)
    with pytest.raises(ValueError, match=r"the sample at r = 0 is nan: .* the limit of f / S"):
        conv.execute(f)


def test_auto_takes_the_fmm_above_the_dense_limit(fmm_conv):
    """The FMM result, which matches dense to rounding: criterion 4 itself is tested on T in test_fmm."""
    f = np.exp(-BIG.r) * np.cos(40 * BIG.r)
    got = fmm_conv.execute(f)
    assert np.array_equal(got, oc.Conv(RL, BIG, backend="fmm").execute(f))
    dense = oc.Conv(RL, BIG, backend="dense").execute(f)
    assert not np.array_equal(got, dense)
    assert np.max(np.abs(got - dense)) < 1e-13 * np.max(np.abs(dense))


def test_an_fmm_plan_takes_complex_data_and_columns(fmm_conv):
    a, b = np.exp(BIG.r), np.cos(30 * BIG.r)
    z = fmm_conv.execute(a + 1j * b)
    assert z.dtype == np.complex128
    assert z.shape == (BIG.n,)
    tolerance = 1e-14 * np.max(np.abs(z))
    assert np.max(np.abs(z - (fmm_conv.execute(a) + 1j * fmm_conv.execute(b)))) < tolerance
    columns = fmm_conv.execute(np.stack([a, b, a - b], axis=1))
    assert columns.shape == (BIG.n, 3)
    assert np.max(np.abs(columns[:, 2] - fmm_conv.execute(a - b))) < tolerance


H2_PLANS = {
    "riesz": (oc.kernels.riesz(0.5), oc.grids.Uniform(h=0.01 * 2048 / 3000, n=3000, start=-10), 0.25, None),
    "screened": (
        oc.kernels.screened_multipole(0, 3.0),
        oc.grids.Atomic(r0=0.01, h=0.0034 * 2048 / 3000, n=3000),
        0.5,
        oc.Form(oc.power(2.0, at=0.0)),
    ),
}


@pytest.mark.parametrize("case", H2_PLANS)
def test_a_plan_on_h2_matches_the_dense_plan(case):
    kernel, grid, theta, form = H2_PLANS[case]
    f = data(grid.n)
    rule = Sites(kernel, grid, order=6, theta=theta, data=form).rule()
    reference = Reference(rule.points, f)
    rounding = reference.conditioned + abs(rule.corrections) @ np.abs(f)
    bound = 1e-10 * reference.plain + 10 * MACHINE * rounding + TINY * reference.data
    got, want = (
        oc.Conv(kernel, grid, output_shift=theta, data=form, eps=1e-10, backend=backend).execute(f)
        for backend in ("h2", "dense")
    )
    assert np.all(np.abs(got - want) <= np.maximum(bound, TINY))


def test_the_h2_warning_reaches_the_caller():
    grid = oc.grids.Uniform(h=0.02, n=2048, start=-20)
    x = offsets(grid, 0.25) * grid.h
    values = np.cos(10 * x) / (1 + x**2 / 25) + 1e-8 * np.random.default_rng(0).standard_normal(len(x))
    with pytest.warns(UserWarning, match=r"^backend h2: .*summed exactly") as record:
        oc.Conv(oc.kernels.Sampled(values), grid, output_shift=0.25, eps=1e-10, backend="h2")
    assert not any("the FMM interpolates" in str(w.message) for w in record)


@pytest.mark.parametrize("plan", ["conv", "fmm_conv"])
def test_one_plan_runs_in_several_threads(plan, request):
    conv = request.getfixturevalue(plan)
    x = np.linspace(0, 1, len(conv.y))
    real = [np.exp(c * x) for c in np.linspace(-2, 2, 16)]
    columns = np.stack(real, axis=1)
    inputs = [*real, *(f + 1j * f[::-1] for f in real), columns, (1 - 2j) * columns]
    serial = [conv.execute(f) for f in inputs]
    with ThreadPoolExecutor(4) as pool:
        threaded = list(pool.map(conv.execute, inputs))
    assert all(np.array_equal(a, b) for a, b in zip(serial, threaded, strict=True))


def test_one_kernel_serves_plans_on_two_grids_unchanged():
    """Planning keeps its own state: the kernel is unchanged, and a plan on another grid changes no other plan."""
    before = dict(vars(RL))
    plan = oc.Conv(RL, GRID)
    first = plan.execute(np.exp(GRID.r))
    other = oc.Conv(RL, LOG).execute(np.exp(LOG.r))
    assert np.array_equal(plan.execute(np.exp(GRID.r)), first)
    assert np.array_equal(oc.Conv(RL, GRID).execute(np.exp(GRID.r)), first)
    assert vars(RL) == before
    exact = [math.exp(y) * math.erf(math.sqrt(y - LOG.r0)) for y in LOG.r]  # the integral from r0 to y
    assert np.max(np.abs(other - exact)) < 1e-6  # 8.9e-8 at the last output


def test_value_is_the_kernel_that_the_rule_sums():
    """T sums value, and so do the sites at the grid ends, where the sites of all terms merge (spec 6.1 and 9.1).

    The one term, 1, has no points, so the rule never takes it: value (r - y)^2 is the kernel.
    """
    grid = oc.grids.Uniform(h=1 / 16, n=17)
    kernel = oc.Kernel(oc.Term(1.0), value=lambda y, r: (r - y) ** 2)
    got = oc.Conv(kernel, grid).execute(np.ones(grid.n))
    assert np.max(np.abs(got - ((1 - grid.r) ** 3 + grid.r**3) / 3)) < 1e-15
    plain = oc.Conv(kernel, grid, order=0).execute(np.ones(grid.n))
    assert np.allclose(plain, [np.trapezoid((grid.r - v) ** 2, grid.r) for v in grid.r], rtol=1e-14, atol=0)


@pytest.mark.parametrize("shift", [0.0, 0.5])
def test_value_can_take_either_side_where_the_supports_of_the_terms_meet(shift):
    """At r = y each term counts from its own side, so the check of value against the terms leaves r = y out."""
    grid = oc.grids.Uniform(h=1 / 16, n=17)
    kernel = oc.Kernel(
        oc.Term(lambda y, r: np.exp(r - y), support="r < y"),
        oc.Term(lambda y, r: 2 * np.exp(y - r), support="r > y"),
        value=lambda y, r: np.where(r < y, np.exp(r - y), 2 * np.exp(y - r)),
    )
    got = oc.Conv(kernel, grid, output_shift=shift).execute(np.ones(grid.n))
    y = grid.shifted(shift).r
    exact = 1 - np.exp(-y) + 2 * (1 - np.exp(y - 1))
    assert np.max(np.abs(got - exact)[y <= 1]) < 1e-9  # 1.2e-10


def infinite_at_half(_y, r):
    with np.errstate(divide="ignore"):
        return 1 / (r - 0.5)


def overflowing(_y, r):
    with np.errstate(over="ignore"):
        return np.exp(800 * r)


def nan_below_half(_y, r):
    with np.errstate(invalid="ignore"):
        return np.sqrt(r - 0.5)


def largest_at_32(y, r):
    return 1.7e308 * np.exp(-((r - y) ** 2) - (r - 32) ** 2)


def twice_the_pole(y, r):
    return 2 * np.abs(r - y) ** -0.5


def one_more_far_away(y, r):
    """|r - y|^(3/4), plus 1 past 0.9 from y: a range end holds the point at every distance, past real reach too."""
    return np.abs(r - y) ** 0.75 + (np.abs(r - y) > 0.9)


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "message"),
    [
        ((lambda _y, _r: 1.0, GRID), {}, TypeError, "kernel must be a Kernel"),
        ((RL, np.linspace(0, 1, 21)), {}, TypeError, "grid must be a grid from openconv.grids"),
        ((RL, GRID), {"order": 20}, ValueError, "order must be an integer from 0 to 19, got 20"),
        ((RL, GRID), {"order": 2.0}, ValueError, "order must be an integer from 0 to 19, got 2.0"),
        ((RL, GRID), {"order": True}, ValueError, "order must be an integer from 0 to 19, got True"),
        ((RL, oc.grids.Uniform(h=0.1, n=11)), {"order": 10}, ValueError, "order 10 needs n >= 12 nodes"),
        ((RL, GRID), {"eps": 1e-17}, ValueError, "eps must be between machine epsilon"),
        ((RL, GRID), {"eps": 2.22e-16}, ValueError, r"epsilon \(2\.220446049250313e-16\) and 0\.01, got 2\.22e-16$"),
        ((RL, GRID), {"eps": 0.1}, ValueError, "eps must be between machine epsilon"),
        ((RL, GRID), {"eps": 10**400}, ValueError, "eps lies beyond the range of float64"),
        (
            (RL, GRID),
            {"eps": Decimal("1e-8")},
            ValueError,
            r"0\.01, got Decimal\('1E-8'\) \(a real number is .* or Decimal\)$",
        ),
        ((RL, GRID), {"output_shift": 1.0}, ValueError, "output_shift must be a number from 0 to below 1"),
        ((RL, GRID), {"output_shift": -0.25}, ValueError, "output_shift must be a number from 0 to below 1"),
        ((RL, GRID), {"output_shift": 10**400}, ValueError, "output_shift lies beyond the range of float64"),
        (
            (RL, GRID),
            {"output_shift": 0.5 + 0j},
            ValueError,
            r"below 1, got \(0\.5\+0j\) \(a real number is .* or Decimal\)$",
        ),
        ((RL, GRID), {"parity": "both"}, ValueError, "parity must be None, 'even' or 'odd'"),
        ((RL, GRID), {"backend": "direct"}, ValueError, "backend must be one of"),
        ((oc.kernels.abel(), GRID), {"backend": "fft"}, ValueError, "backend 'fft' takes Toeplitz sums only"),
        (
            (oc.kernels.gaussian(0.1), GRID),
            {"backend": "fft", "result": oc.Form(oc.power(-1, at=0))},
            ValueError,
            r"backend 'fft' needs the same terms at every output, but the output at y = 0 is a limit row of the result",
        ),
        (
            (oc.kernels.stieltjes(), oc.grids.Log(r0=1e-200, h=0.5, n=1419)),
            {"backend": "fft"},
            ValueError,
            r"homogeneous kernels on Log grids of span \(n \+ 1\) h below 709\.78",
        ),
        (
            (oc.kernels.erdelyi_kober(20), oc.grids.Log(r0=8.65e-9, h=0.02, n=900)),
            {"backend": "fft"},
            ValueError,
            r"needs the same terms at every output, but y\^40 is \S+e-323 at y = 8\.65e-09, outside the normal floats: the",
        ),
        (
            (oc.kernels.erdelyi_kober(20), oc.grids.Log(r0=1e-6, h=0.05, n=400)),
            {"backend": "fft"},
            ValueError,
            r"needs the same terms at every output, but the core e\^u K\(1, e\^u\) is inf at u = \S+, where the kernel at y",
        ),
        ((RL, GRID), {"data": oc.power(0.5, at=0)}, TypeError, "data must be a Form or None"),
        ((RL, GRID), {"result": 2.0}, TypeError, "result must be a Form or None"),
        (
            (oc.Kernel(oc.Term(1.0, oc.power(0, at=0.525, logs=6), oc.power(0, at=0.525, logs=6))), GRID),
            {},
            ValueError,
            r"the log factors at r = 0\.525 \(y = 0\) add up to 12, but a point takes at most 10$",
        ),
        (
            (oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y)), value=twice_the_pole), GRID),
            {},
            ValueError,
            (
                r"the terms add up to 4\.47214 but value is 8\.94427 at y = 0, r = 0\.05: the terms must add up"
                r" to value where the rule takes them one by one: near their points, at data points, and at range"
                r" ends, which leave them to value only past 163\.4 steps from kernel and data points on the axis with"
                r" exponents from -1 to 1/2 and at most two log powers \(rule 3 and spec 9\.1\)$"
            ),
        ),
        (
            (
                oc.Kernel(oc.Term(1.0, oc.power(0.75, at=lambda y: y)), value=one_more_far_away),
                oc.grids.Uniform(h=1 / 200, n=201),
            ),
            {},
            ValueError,
            r"at y = \S+, r = \S+: .* range ends, which leave them to value only past 163\.4 steps from kernel and data",
        ),
        (
            (oc.kernels.exponential(30.0), GRID),
            {},
            ValueError,
            r"at y = 0 the terms reach \S+ times value where the rule takes them one by one .* a finer grid or a lower order",
        ),
        (
            (oc.kernels.thin_disc(), oc.grids.Log(r0=1e-6, h=1 / 4, n=112)),
            {},
            ValueError,
            (
                r"the terms reach \S+ times value .* the kernel is homogeneous, so units in which the grid ends near"
                r" r = 1 make its log terms smaller, or a finer grid puts the range ends past real reach, 163\.4 steps,"
                r" where the rule takes value$"
            ),
        ),
        (
            (oc.Kernel(oc.Term(lambda y, r: np.exp(-(y**2) - r**2)), difference=True), GRID),
            {},
            ValueError,
            "difference=True does not hold",
        ),
        (
            (oc.Kernel(oc.Term(infinite_at_half)), GRID),
            {},
            ValueError,
            r"not finite at y = 0, r = 0\.5, away from its declared points: declare the point with power or log$",
        ),
        (
            (oc.Kernel(oc.Term(1.0), value=infinite_at_half), GRID),
            {},
            ValueError,
            (
                r"value is not finite at y = 0, r = 0\.5, away from the declared points: declare the point with power"
                r" or log, or make value finite there$"
            ),
        ),
        (
            (oc.kernels.hilbert(), GRID),
            {},
            ValueError,
            (
                r"the integral diverges at y = 0: the exponents at r = 0 add up to -1: a principal value needs both"
                r" sides of its point, and an output_shift such as output_shift=0\.5 moves the outputs off the grid ends$"
            ),
        ),
        (
            (oc.Kernel(oc.Term(overflowing)), GRID),
            {},
            ValueError,
            r"the kernel overflows at y = 0, r = 0\.9: scale it into the range of float64$",
        ),
        (
            (oc.kernels.cormack(128), oc.grids.Log(r0=1e-3, h=0.05, n=150)),
            {},
            ValueError,
            r"the factor with exponent -127 at r = 0 overflows at y = 0\.001, r = 0\.001: start the grid farther",
        ),
        (
            (oc.Kernel(oc.Term(nan_below_half)), GRID),
            {},
            ValueError,
            r"the kernel is NaN at y = 0, r = 0: its coefficient must have a finite value there$",
        ),
        (
            (oc.Kernel(oc.Term(largest_at_32)), oc.grids.Uniform(h=4.0, n=17)),
            {"backend": "dense"},
            ValueError,
            r"the kernel times its weights overflows at y = 32, r = 32: scale the kernel into the range of float64$",
        ),
        (
            (oc.kernels.erdelyi_kober(3), oc.grids.Log(r0=1e-30, h=0.2, n=1300)),
            {},
            ValueError,
            r"the kernel overflows at y = 1e-30, r = 2\.48549e\+82: scale it into the range of float64$",
        ),
        (
            (oc.Kernel(oc.Term(infinite_at_half), support="r < y"), GRID),
            {},
            ValueError,
            r"coefficient of a term is not finite at y = 0\.35, r = 0\.5, past the support of the term: stencils reach",
        ),
        (
            (RL, oc.grids.Uniform(h=0.5, n=21, start=1e16)),
            {},
            ValueError,
            r"the nodes r\[0\] and r\[1\] of the grid are both 1e\+16 in float64: the step 0\.5 lies below the spacing",
        ),
    ],
    ids=[
        "kernel",
        "grid",
        "order-high",
        "order-float",
        "order-bool",
        "order-nodes",
        "eps-small",
        "eps-near-machine",
        "eps-large",
        "eps-huge",
        "eps-decimal",
        "shift-one",
        "shift-negative",
        "shift-huge",
        "shift-complex",
        "parity-name",
        "backend",
        "backend-fft-toeplitz",
        "backend-fft-same-terms",
        "backend-fft-long-log",
        "backend-fft-subnormal-left",
        "backend-fft-core-overflows",
        "data",
        "result",
        "logs",
        "value",
        "value-past-real-reach",
        "value-growth",
        "value-growth-units",
        "flags",
        "not-finite",
        "value-not-finite",
        "principal-value-at-an-end",
        "overflow",
        "factor-overflow",
        "nan",
        "weights-overflow",
        "product-overflow",
        "past-the-support",
        "repeated-nodes",
    ],
)
@pytest.mark.filterwarnings(r"ignore:\S+ needs (steps|the last six steps)")
def test_conv_rejects(args, kwargs, error, message):
    with pytest.raises(error, match=message):
        oc.Conv(*args, **kwargs)


def test_backend_fft_refuses_before_the_weights(monkeypatch):
    """Sites.rule() computes the weights of the sites, which take most of the time of a plan: backend "fft" raises
    before it where the terms are not the same at every output (spec 11)."""
    monkeypatch.setattr(Sites, "rule", lambda _self: pytest.fail("the plan computed the weights"))
    with pytest.raises(ValueError, match="backend 'fft' needs the same terms at every output"):
        oc.Conv(oc.kernels.gaussian(0.1), GRID, backend="fft", result=oc.Form(oc.power(-1, at=0)))


@pytest.mark.slow
def test_a_core_that_overflows_far_below_y_is_found_in_seconds():
    """In the core e^u K(1, e^u), (e^u)^-40 overflows where y / r passes e^17.75, from half the grid on. One search per
    output finds the first such pair, where a pass over every lag per output took 50 s."""
    n = 10**5
    kernel = oc.Kernel(oc.Term(1.0, oc.power(-40, at=0)), homogeneous=-40)
    start = time.perf_counter()
    with pytest.raises(ValueError, match=r"the core e\^u K\(1, e\^u\) is inf at u = -17\.74"):
        oc.Conv(kernel, oc.grids.Log(r0=math.exp(-17.7), h=35 / n, n=n), order=0, backend="fft")
    assert time.perf_counter() - start < 10


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    ("grid", "message"),
    [
        (
            oc.grids.Log(r0=1e-200, h=0.5, n=1421),
            r"r\[1420\] of the grid, at t = 710, is inf: .* exponential overflows",
        ),
        (oc.grids.Sinh(r0=1e-300, h=1.0, n=21, t0=-720.0), r"r\[0\] of the grid, at t = -720, is -inf: .* exponential"),
        (
            oc.grids.Uniform(h=1e307, n=21, start=1.7e308),
            r"r\[1\] of the grid, at t = inf, is inf: the plan needs finite",
        ),
    ],
    ids=["log", "sinh", "uniform"],
)
def test_a_grid_whose_nodes_overflow_float64_does_not_plan(grid, message):
    """On Log r0 e^t is 2e108 at t = 710, but e^t overflows there: the plan names the node, without a warning of NumPy
    (spec Section 7)."""
    with pytest.raises(ValueError, match=message):
        oc.Conv(RL, grid)


@pytest.mark.parametrize(
    ("coefficient", "message"),
    [
        (infinite_at_half, r"not finite at y = 0, r = 0\.5, away from its declared points"),
        (nan_below_half, r"the kernel is NaN at y = 0, r = 0: "),
    ],
    ids=["infinite", "nan"],
)
@pytest.mark.parametrize("backend", ["auto", "dense"])
def test_an_fmm_plan_names_the_same_bad_value_as_dense(coefficient, message, backend):
    with pytest.raises(ValueError, match=message):
        oc.Conv(oc.Kernel(oc.Term(coefficient)), BIG, backend=backend)
