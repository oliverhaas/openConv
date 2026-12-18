"""The running sums (M11a, Sections 5.1 and 5.2): one product on each side of r = y, found and checked from values."""

import copy
import pickle
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from test_fmm import BUILT_INS, EPS, FAST, MACHINE, NONE, TINY, Reference, data, random_points, rule
from test_h2 import SIZE, goal, standing

from openconv import Conv, core, grids
from openconv._core import Fallback
from openconv._core.kernel import describe
from openconv.backends import Points, choose, separable
from openconv.backends.dense import NotFiniteError
from openconv.backends.separable import NotProductError, Separable
from openconv.forms import Form
from openconv.kernels import Sampled, builtin, power
from openconv.weights import stored

SQUARE = Form(power(2.0, at=0.0))
GRIDS = {
    "uniform": lambda n: grids.Uniform(h=20 / n, n=n, start=0.0),
    "log": lambda n: grids.Log(r0=1e-4, h=12 / n, n=n),
    "sinh": lambda n: grids.Sinh(r0=0.01, h=8 / n, n=n),
    "atomic": lambda n: grids.Atomic(r0=0.01, h=7 / n, n=n),
    "double-exp": lambda n: grids.DoubleExp(r0=1.0, h=6 / n, n=n, t0=-3.0),
}
KERNELS = {
    "exponential": lambda: builtin.exponential(2.0),
    "causal-exponential": lambda: builtin.causal_exponential(1.0),
    "running-integral": builtin.running_integral,
    "multipole": lambda: builtin.multipole(2),
    "screened-3": lambda: builtin.screened_multipole(0, 3.0),
    "screened-30": lambda: builtin.screened_multipole(2, 30.0),
    "screened-100": lambda: builtin.screened_multipole(0, 100.0),
}
PRODUCTS = ("exponential", "causal-exponential", "running-integral", "multipole", "screened-multipole")


def product(name, grid, theta, n):
    data = SQUARE if name.startswith("screened") else None
    return FAST(KERNELS[name](), GRIDS[grid](n), order=0, theta=theta, data=data).rule().points


def zeros(n):
    h = 32 / n
    r = np.arange(n) * h

    def kernel(s, t):
        return np.where(t < s, (s - 5) * (t - 3) * (t - 20), (t - 5) * (s - 3) * (s - 20))

    return Points(r, r, np.full(n, h), kernel, NONE)


def made(kernel, n=2048):
    r = (np.arange(n) + 1) * 20 / n
    return Points(r, r, np.full(n, 20 / n), kernel, NONE)


def decay(s, t):
    return np.exp(-np.abs(s - t))


def ridge(s, t):
    return decay(s, t) * (1 + 1e-9 * np.exp(-(((s - t - 3) / 0.03) ** 2)))


def wave_sum(k):
    def kernel(s, t):
        low, high = np.minimum(s, t), np.maximum(s, t)
        return (np.sin(k * (low + high)) + np.sin(k * (low - high))) / (2 * k)

    return kernel


def noisy(level):
    return lambda s, t: decay(s, t) * (1 + level * np.sin(12345.678 * s + 54321.123 * t))


NOT_PRODUCTS = {
    **{name: lambda case=case: rule(*case) for name, case in BUILT_INS.items() if name not in PRODUCTS},
    "wave-sum-100": lambda: made(wave_sum(100.0)),
    "ridge": lambda: made(ridge),
    "two-products": lambda: made(lambda s, t: decay(s, t) * np.cos(5 * (s - t))),
    "noise": lambda: made(noisy(1e-10)),
}


def meets(points, f, sums, eps):
    goal(points, f, sums.apply(f), max(eps, 1e-13))


@pytest.mark.parametrize(
    ("theta", "n"),
    [(None, 1024), pytest.param(0.0, 8192, marks=pytest.mark.slow), pytest.param(0.25, 8192, marks=pytest.mark.slow)],
    ids=["1024", "8192", "8192-shifted"],
)
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("name", KERNELS)
def test_every_product_meets_goal_2(name, grid, theta, n):
    """At 1024 nodes the kernels and grids take the two output shifts in turn, on every output; at 8192 on every 127th
    and the last, where the dense sums of the Bessel functions take a second per 60 rows."""
    if theta is None:
        theta = 0.25 * ((list(KERNELS).index(name) + list(GRIDS).index(grid)) % 2)
    points = product(name, grid, theta, n)
    f = data(n)
    found = {eps: Separable(points, eps).apply(f) for eps in (1e-6, 1e-10, 1e-12, EPS)}
    reference = Reference(points, f, np.arange(n) if n <= 1024 else np.r_[np.arange(0, n - 1, 127), n - 1])
    for eps, got in found.items():
        bound = max(eps, 1e-13) * reference.plain + 10 * MACHINE * reference.conditioned + TINY * reference.data
        assert np.all(np.abs(got[reference.rows] - reference.exact) <= np.maximum(bound, TINY))


@pytest.mark.parametrize(
    "make",
    [lambda n: standing(10.0, n), lambda n: standing(100.0, n), zeros],
    ids=["wave-10", "wave-100", "zeros"],
)
def test_products_that_change_sign_meet_goal_2(make):
    points = make(SIZE)
    meets(points, data(SIZE), Separable(points, EPS), EPS)


@pytest.mark.parametrize("name", PRODUCTS)
def test_the_product_built_ins_pass_the_check(name):
    assert Separable(rule(*BUILT_INS[name]), EPS).report.largest < 1e-12


def test_roundings_do_not_add_up_along_hundreds_of_anchors():
    points = FAST(builtin.multipole(60), GRIDS["log"](8192), order=0, theta=0.0).rule().points
    sums = Separable(points, EPS)
    assert len(sums.lower.carry) > 200
    f = data(8192)
    reference = Reference(points, f, np.arange(0, 8192, 101))
    bound = 1e-13 * reference.plain + 10 * MACHINE * reference.conditioned + TINY * reference.data
    assert np.all(np.abs(sums.apply(f)[reference.rows] - reference.exact) <= bound)


@pytest.mark.parametrize("name", NOT_PRODUCTS)
def test_kernels_that_are_no_product_fail_the_check(name):
    with pytest.raises(NotProductError, match="not one product"):
        Separable(NOT_PRODUCTS[name](), 1e-12)


@pytest.mark.parametrize("support", ["r < y", "r > y"])
@pytest.mark.parametrize("steps", [2.2, 3.5, 5.0])
def test_a_kernel_that_reaches_a_few_steps_to_one_side_fails_the_check(steps, support):
    """It is zero past the first targets of a block, and on a graded grid past those of every block but a few."""
    r = grids.Log(r0=0.01, h=0.01, n=2100).r
    reach = steps * (r[1] - r[0])

    def kernel(s, t):
        return np.maximum(1 - np.abs(s - t) / reach, 0.0) ** 2

    with pytest.raises(NotProductError):
        Separable(Points(r, r, np.ones(2100), kernel, NONE, support=support), EPS)


@pytest.mark.parametrize("name", ["wave-sum-100", "ridge", "noise"])
def test_kernels_within_eps_of_a_product_meet_goal_2(name):
    points = NOT_PRODUCTS[name]()
    meets(points, data(len(points.sources)), Separable(points, 1e-6), 1e-6)


@pytest.mark.parametrize("k", [1.0, 10.0, 30.0, 150.0])
def test_a_wave_written_as_a_sum_raises_or_meets_goal_2(k):
    points = made(wave_sum(k))
    for eps in (1e-12, 1e-10):
        try:
            sums = Separable(points, eps)
        except NotProductError:
            continue
        meets(points, data(2048), sums, eps)


@pytest.mark.parametrize("level", [1e-14, 1e-13, 1e-12, 1e-11])
def test_a_noisy_product_raises_or_meets_goal_2(level):
    points = made(noisy(level), 1024)
    try:
        sums = Separable(points, 1e-12)
    except NotProductError:
        assert level > 1e-14
        return
    assert level < 1e-11
    meets(points, data(1024), sums, 1e-12)


STEEP = np.linspace(10.0, 11.0, 2049)
STEEP[129] = STEEP[128] + 1e-12


def dip(s, t):
    """1e-200 at one source, and off a product by 10 % two sources after it."""
    return decay(s, t) * np.where(t == STEEP[128], 1e-200, 1 + 0.1 * np.sin(5 * s) * (t == STEEP[130]))


def fast_wave(s, t):
    """8 nodes per period, and off a product by 1e-10."""
    return decay(s, t) * np.sin(512 * np.pi * (t - 10) + 1e-11) * (1 + 1e-10 * np.cos(3 * s + 5 * t))


@pytest.mark.parametrize("kernel", [dip, fast_wave])
def test_a_steep_source_does_not_loosen_the_check_of_the_others(kernel):
    points = Points(STEEP, STEEP, np.full(2049, 1 / 2048), kernel, NONE, support="r < y")
    with pytest.raises(NotProductError):
        Separable(points, EPS)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    ("value", "weight", "scale"),
    [(1.0, 1e308, 1e-308), (1.0, 1e-300, 1e300), (1e-310, 1e100, 1e100)],
)
def test_weights_and_scale_far_from_1_keep_every_term(value, weight, scale):
    def kernel(s, t):
        return value * (1 + 9 * np.minimum(s, t))

    r = np.linspace(0.0, 1.0, 64)
    points = Points(r, r, np.full(64, weight), kernel, NONE, scale=np.full(64, scale))
    meets(points, data(64), Separable(points, EPS), EPS)


def test_a_tiny_miss_that_weights_and_scale_lift_raises():
    r = np.linspace(0.0, 1.0, 64)

    def kernel(s, t):
        return np.where(s < 0.8, 1.0, np.where(t == r[1], 0.0, 50 * TINY)) * np.where(t == r[0], 2.0, 1.0)

    points = Points(r, r, np.full(64, 1e25), kernel, NONE, scale=np.full(64, 1e25), support="r < y")
    with pytest.raises(NotProductError, match="the products miss it; take another backend"):
        Separable(points, EPS)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_factors_that_are_not_finite_drop_out_with_their_pairs():
    n = 16
    first, every = np.zeros(n, int), np.arange(n)
    infinite = np.where(every == 0, np.inf, 1.0)
    points = made(decay, n)
    for case in (
        replace(points, scale=infinite, left_out=(first, every)),
        replace(points, weights=infinite, left_out=(every, first)),
        replace(points, scale=infinite, weights=np.zeros(n)),
    ):
        got = Separable(case, EPS).apply(np.ones(n))
        np.testing.assert_allclose(got, choose("dense", case, EPS).apply(np.ones(n)), rtol=1e-14)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("gap", [False, True])
def test_a_product_that_underflows_before_a_zero_of_its_target_factor_passes(gap):
    """The anchor before gives zero at every row of a block whose first row is a zero of u(y)."""
    r = np.linspace(0.0, 10.0, 256)
    held = np.arange(256) // 4
    zero = r[204]

    def steep(s, t):
        return (s - zero) * np.exp(-100 * (s - t))

    def stepped(s, t):
        u = np.where(s < zero, 1.0, (s - zero) * 5e-309)
        return u * np.where(t < 2, 1.0, np.where(t < 6, 12.0, 1000.0))

    if gap:
        kernel, live = steep, (held < 2) | (held >= 50)
    else:
        kernel, live = stepped, np.isin(held, [0, 25, 50])
    points = Points(r, r, np.where(live, 10 / 256, 0.0), kernel, NONE, support="r < y")
    meets(points, data(256), Separable(points, EPS), EPS)


def test_the_check_stops_at_the_first_call(monkeypatch):
    calls = []
    real = separable.Sweep.take
    monkeypatch.setattr(separable.Sweep, "take", lambda self, b: (calls.append(len(b)), real(self, b)))
    for name in ("gaussian", "riesz", "abel", "two-products"):
        calls.clear()
        with pytest.raises(NotProductError):
            Separable(NOT_PRODUCTS[name](), 1e-12)
        assert sum(calls) <= 2 * separable.WAVE


def test_unsorted_points_with_scale_and_zero_weights_give_the_exact_sum():
    points = random_points(lambda s, t: np.exp(-3 * np.abs(t - s)))
    rng = np.random.default_rng(5)
    rows, cols = rng.permutation(len(points.targets)), rng.permutation(len(points.sources))
    weights = np.where(rng.random(len(cols)) < 0.1, 0.0, points.weights[cols])
    points = replace(
        points,
        targets=points.targets[rows],
        sources=points.sources[cols],
        weights=weights,
        scale=rng.uniform(1, 2, len(rows)),
    )
    meets(points, data(len(cols)), Separable(points, EPS), EPS)


@pytest.mark.parametrize("width", [0, 3])
def test_pairs_left_out_next_to_the_diagonal_drop_out(width):
    n = 2048
    r = (np.arange(n) + 1) * 20 / n
    rows = np.repeat(np.arange(n), 2 * width + 1)
    cols = rows + np.tile(np.arange(-width, width + 1), n)
    held = (cols >= 0) & (cols < n)

    def kernel(s, t):
        with np.errstate(divide="ignore"):
            return decay(s, t) / (np.abs(s - t) > (width + 0.5) * 20 / n)

    points = Points(r, r, np.full(n, 20 / n), kernel, (rows[held], cols[held]))
    meets(points, data(n), Separable(points, EPS), EPS)


def test_pairs_left_out_away_from_the_diagonal_raise():
    points = replace(made(decay), left_out=(np.arange(1000, 2048), np.arange(1048)))
    with pytest.raises(NotProductError, match="leaves out pairs away from the diagonal"):
        Separable(points, EPS)
    points = replace(points, weights=np.where(np.arange(2048) < 1048, 0.0, points.weights))
    meets(points, data(2048), Separable(points, EPS), EPS)


def test_terms_outside_the_support_are_zero_whatever_the_kernel_gives_there():
    r = (np.arange(2048) + 1) / 64
    for support, live in (("r < y", np.less), ("r > y", np.greater)):

        def kernel(s, t, live=live):
            return np.where(live(t, s), decay(s, t), np.nan)

        points = Points(r, r, np.full(2048, 1 / 64), kernel, (np.arange(2048), np.arange(2048)), support=support)
        meets(points, data(2048), Separable(points, EPS), EPS)


def test_terms_that_are_not_finite_raise():
    points = made(decay)
    cases = [
        replace(points, weights=np.where(np.arange(2048) == 7, np.inf, points.weights)),
        replace(points, scale=np.where(np.arange(2048) == 2, np.nan, 1.0)),
        replace(points, kernel=lambda s, t: np.where(s == t, np.inf, decay(s, t))),
    ]
    for case, pair in zip(cases, [(0, 7), (2, 0), (0, 0)], strict=True):
        with pytest.raises(NotFiniteError) as err:
            Separable(case, EPS)
        assert (err.value.target, err.value.source) == pair


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 9, 17])
def test_a_few_points_give_the_exact_sum(n):
    points = made(decay, n)
    f = np.arange(1.0, n + 1)[:, None]
    meets(points, f, Separable(points, EPS), EPS)
    one = replace(points, targets=np.array([4.0]))
    meets(one, f, Separable(one, EPS), EPS)


def test_complex_data_and_columns_give_the_exact_sum():
    points = product("exponential", "atomic", 0.25, 2048)
    sums = Separable(points, EPS)
    f = data(2048) + 1j * data(2048, seed=1)
    got = sums.apply(f)
    assert got.shape == (2048, 9)
    goal(points, np.hstack([f.real, f.imag]), np.hstack([got.real, got.imag]), 1e-13)
    one = sums.apply(f[:, 0])
    goal(points, np.stack([f[:, 0].real, f[:, 0].imag], 1), np.stack([one.real, one.imag], 1), 1e-13)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("scale", [2.0**1010, 2.0**-1010])
def test_data_near_the_ends_of_float64_give_the_result_at_unit_scale_times_their_scale(scale):
    sums = Separable(made(decay), EPS)
    f = 1 + np.arange(2048) / 2048
    np.testing.assert_allclose(sums.apply(scale * f) / scale, sums.apply(f), rtol=1e-15)


def test_two_plans_give_the_same_outputs_bit_for_bit():
    points = product("screened-30", "atomic", 0.0, 2048)
    first, second = Separable(points, EPS), Separable(points, EPS)
    assert np.array_equal(first.apply(data(2048)), second.apply(data(2048)))


def test_the_sums_hold_at_most_90_bytes_per_node():
    sums = choose("separable", product("multipole", "atomic", 0.0, 8192), EPS)
    assert isinstance(sums, Separable)
    assert sums.near.nbytes + sum(x.nbytes for s in (sums.lower, sums.upper) for x in vars(s).values()) <= 90 * 8192


compiled = pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")


def core_sums(name, grid, theta, n, eps):
    form = SQUARE if name.startswith("screened") else None
    sites = core.CoreSites(KERNELS[name](), GRIDS[grid](n), order=0, theta=theta, data=form)
    points = sites.rule().points
    return points, core.CoreSeparable(describe(sites), points, eps)


@compiled
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("name", KERNELS)
def test_the_core_meets_goal_2_on_every_product(name, grid):
    theta = 0.25 * ((list(KERNELS).index(name) + list(GRIDS).index(grid)) % 2)
    f = data(1024)
    points, sums = core_sums(name, grid, theta, 1024, EPS)
    z = f + 1j * data(1024, seed=1)
    got = sums.apply(z)
    assert np.array_equal(sums.apply(f), got.real)
    goal(points, np.hstack([f, z.imag]), np.hstack([got.real, got.imag]), 1e-13)


@compiled
def test_the_core_meets_goal_2_at_many_nodes():
    n = 2**15
    f = data(n)
    points, sums = core_sums("screened-30", "atomic", 0.0, n, EPS)
    reference = Reference(points, f, np.arange(0, n, 2999))
    bound = 1e-13 * reference.plain + 10 * MACHINE * reference.conditioned + TINY * reference.data
    assert np.all(np.abs(sums.apply(f)[reference.rows] - reference.exact) <= bound)


@compiled
@pytest.mark.parametrize("scale", [2.0**1010, 2.0**-1010])
def test_the_core_scales_data_near_the_ends_of_float64(scale):
    _, sums = core_sums("exponential", "atomic", 0.0, 1024, EPS)
    f = 1 + np.arange(1024) / 1024
    np.testing.assert_allclose(sums.apply(scale * f) / scale, sums.apply(f), rtol=1e-15)


@compiled
def test_the_core_rejects_data_and_corrections_of_another_shape():
    _, sums = core_sums("exponential", "atomic", 0.0, 64, EPS)
    with pytest.raises(ValueError, match="f must have 64 rows, got 63"):
        sums.apply(np.ones(63))


@compiled
def test_a_value_that_is_not_finite_goes_to_the_python_planner():
    sites = core.CoreSites(builtin.multipole(2), GRIDS["atomic"](64), order=0, theta=0.0)
    points = replace(sites.rule().points, left_out=NONE, weights=np.full(64, np.inf))
    with pytest.raises(Fallback, match="not finite"):
        core.CoreSeparable(describe(sites), points, EPS)


@compiled
def test_points_out_of_order_go_to_the_python_planner():
    sites = core.CoreSites(builtin.exponential(2.0), GRIDS["uniform"](64), order=0, theta=0.25)
    points = sites.rule().points
    points = replace(points, targets=points.targets[::-1], left_out=NONE, toeplitz=None)
    with pytest.raises(Fallback, match="out of order"):
        core.CoreSeparable(describe(sites), points, EPS)


PLANS: dict[str, tuple[Any, grids.Grid, dict[str, Any]]] = {
    "exponential": (builtin.exponential(2.0), GRIDS["uniform"](900), {}),
    "shifted": (builtin.screened_multipole(0, 3.0), GRIDS["atomic"](900), {"output_shift": 0.25, "data": SQUARE}),
    "multipole": (builtin.multipole(2), GRIDS["log"](900), {"order": 4}),
    "even": (builtin.exponential(2.0), GRIDS["uniform"](450), {"parity": "even"}),
    "odd": (builtin.exponential(2.0), grids.Uniform(h=0.04, n=450, start=0.02), {"parity": "odd"}),
}


@pytest.mark.parametrize("planner", [pytest.param("core", marks=compiled), "Python"])
@pytest.mark.parametrize("name", PLANS)
def test_a_plan_matches_its_dense_plan(name, planner, monkeypatch):
    monkeypatch.setattr(stored, "PURE", planner == "Python")
    kernel, grid, options = PLANS[name]
    conv = Conv(kernel, grid, backend="separable", **options)
    dense = Conv(kernel, grid, backend="dense", **options)
    assert f"planner: {planner}" in conv.summary()
    assert "T: running sums, one product on each side of r = y, " in conv.summary()
    f = np.exp(-grid.r)[:, None] * data(grid.n)[:, :3]
    size = np.abs(vars(dense)["_backend"].matrix)
    mirror = vars(dense)["_mirror"]
    plain = size @ np.abs(f if mirror is None else mirror @ f)
    assert np.all(np.abs(conv.execute(f) - dense.execute(f)) <= 1e-12 * plain + TINY)


@compiled
def test_a_plan_survives_deepcopy_and_pickle():
    conv = Conv(builtin.multipole(2), GRIDS["log"](900), backend="separable")
    f = np.exp(-GRIDS["log"](900).r)
    want = conv.execute(f)
    backend = pickle.loads(pickle.dumps(vars(conv)["_backend"]))  # noqa: S301
    assert isinstance(backend, core.CoreSeparable)
    assert np.array_equal(backend.execute(f, vars(conv)["_corrections"]), want)
    assert np.array_equal(copy.deepcopy(conv).execute(f), want)


@pytest.mark.parametrize("pure", [pytest.param(False, marks=compiled), True], ids=["core", "python"])
def test_a_plan_on_a_kernel_that_is_no_product_names_y_and_r(pure, monkeypatch):
    monkeypatch.setattr(stored, "PURE", pure)
    message = r"one product u\(y\) v\(r\) on each side of r = y: at y = [\d.e-]+ and r = [\d.e-]+ the products .*another backend"
    with pytest.raises(ValueError, match=message):
        Conv(builtin.gaussian(1.0), GRIDS["uniform"](900), backend="separable")


def test_a_product_route_plan_on_a_kernel_that_is_no_product_names_y_and_r():
    own = grids.Sinh(r0=0.1, h=0.02, n=320)
    kernel = Sampled(np.exp(-(own.r**2)), grid=own, parity="even")
    with pytest.raises(ValueError, match=r"at y = .* and r = .* the products .*another backend"):
        Conv(kernel, GRIDS["sinh"](300), parity="even", backend="separable")
