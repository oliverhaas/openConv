"""The exponential sums (M11c, Section 5.4): one sum per side of the diagonal, checked at every lag of the grid."""

import copy
import pickle
import re
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from test_fmm import BUILT_INS, DEEP, EPS, MACHINE, NONE, TINY, WIDE, Reference, data, forms, rule
from test_h2 import goal

from openconv import Conv, grids
from openconv.backends import Layout, Points, Toeplitz, choose, exp
from openconv.backends.dense import NotFiniteError
from openconv.backends.exp import Exp
from openconv.backends.fft import on_lags
from openconv.forms import Form
from openconv.kernels import Sampled, builtin, power
from openconv.weights import stored


def built_in(name, n):
    kernel, grid, theta = BUILT_INS[name]
    return rule(kernel, replace(grid, h=grid.h * grid.n / n, n=n), theta)


TOEPLITZ = [name for name in BUILT_INS if built_in(name, 150).toeplitz is not None]
ALWAYS = {name for name in TOEPLITZ if name not in ("gaussian", "logarithmic")}


def even(core, n, *, m=None, theta=0.25, first=0, support="all", weights=None, left_out=NONE):  # noqa: PLR0913
    """The points of a function of t - s: n sources and m targets in steps of 1/64, the first target near source first."""
    m, h = n if m is None else m, 1 / 64
    w = np.full(n, h) if weights is None else weights
    form = Toeplitz(core, np.ones(m), w, ())
    s, t = (first + np.arange(m) + theta) * h, np.arange(n) * h
    layout = Layout(0.0, h, theta, first)
    return Points(s, t, w, lambda s, t: core(t - s), left_out, layout=layout, toeplitz=form, support=support)


def decay(u):
    return np.exp(-np.abs(u)) * np.cos(3 * u)


def singular(u):
    return 1 / np.sqrt(np.abs(u))


def within(points, f, *found):
    """goal for each pair of outputs and eps in found, with the envelope in place of the kernel, whose own values near a
    change of sign are close to 0."""
    z, n = points.toeplitz, len(points.sources)
    core = np.abs(on_lags(points, z, points.layout)[0])
    top = core.max()
    sides = core[:n][::-1], core[n - 1 :]
    upper, lower = (top * exp.envelope(side / top) for side in sides)
    bar = np.concatenate([upper[::-1], lower[1:]])
    f = f.reshape(n, -1)
    for rows in np.array_split(np.arange(len(points.targets)), -(-len(points.targets) // 1024)):
        reference = Reference(points, f, rows)
        terms = np.abs(z.left[rows, None]) * bar[rows[:, None] - np.arange(n) + n - 1]
        plain = terms @ np.abs(z.right[:, None] * f)
        floor = 10 * MACHINE * reference.conditioned + TINY * reference.data
        for got, eps in found:
            error = np.abs(got.reshape(len(got), -1)[rows] - reference.exact)
            assert np.all(error <= np.maximum(eps * plain + floor, TINY)), eps


def meets(points, eps):
    f = data(len(points.sources))
    within(points, f, (Exp(points, eps).apply(f), max(eps, exp.LEAST)))


@pytest.mark.parametrize("n", [150, 2048, pytest.param(4096, marks=pytest.mark.slow)])
@pytest.mark.parametrize("name", TOEPLITZ)
def test_a_sum_meets_eps_or_raises(name, n):
    """The kernels in ALWAYS fit down to 1e-12 at every size. Past the first eps that a kernel misses, a smaller one
    is not tried: the Gaussian took 4 s to miss each of them."""
    points, f, found = built_in(name, n), data(n), []
    for eps in (1e-6, 1e-10, 1e-12, EPS):
        try:
            sums = Exp(points, eps)
        except ValueError:
            break
        found.append((sums.apply(f), max(eps, exp.LEAST)))
    assert name not in ALWAYS or [eps for _, eps in found[:3]] == [1e-6, 1e-10, 1e-12]
    if found:
        within(points, f, *found)


@pytest.mark.slow
def test_roundings_do_not_add_up_over_thousands_of_boxes():
    points = even(singular, 200_000)
    f = data(200_000)[:, :2]
    sums, rows = Exp(points, 1e-12), np.array([0, 1, 77_777, 199_900, 199_999])
    u = (np.arange(200_000) - rows[:, None] - 0.25) / 64
    terms = singular(u) / 64
    assert np.all(np.abs(sums.apply(f)[rows] - terms @ f) <= 2e-12 * (np.abs(terms) @ np.abs(f)))


@pytest.mark.parametrize(
    ("core", "n", "theta"),
    [
        (lambda u: np.exp(-(u**2)), 2_000, 0.25),
        (lambda u: np.where(np.abs(u) < 150, 1.0, 0.5), 20_000, 0.25),
        (lambda u: np.cos(160 * u) / np.sqrt(np.abs(u)), 20_000, 0.25),
        (lambda u: np.where(np.abs(u) < 5.5 / 64, 1.0, 0.0), 300, 0.25),
        (lambda u: np.where(np.abs(np.abs(u) - 5000.25 / 64) < 0.4 / 64, 1.0, 0.0), 20_000, 0.25),
        (lambda u: np.cos(64 * np.pi * u), 300, 0.0),
        (lambda u: np.abs(u) ** 74, 150, 0.25),
        (lambda u: np.exp(700 * (u / 5) ** 2 - 700), 300, 0.25),
    ],
    ids=["gaussian", "step", "fast wave", "a few lags", "spike", "a flip per lag", "power", "growing gaussian"],
)
def test_a_kernel_that_no_sum_fits_raises(core, n, theta):
    with pytest.raises(ValueError, match=r"no sum of exponentials fits this kernel on this grid: .* another backend"):
        Exp(even(core, n, theta=theta), 1e-6)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("rate", [-700, -50, 50, 300, 700])
def test_a_kernel_that_grows_or_falls_fast_gives_the_exact_sum(rate):
    """Its terms grow by up to e^690 over the grid and more in the padding of the last boxes."""
    meets(even(lambda u: np.exp(rate * np.abs(u) / 5 - max(rate, 0)), 300), 1e-11)


def test_a_core_near_the_largest_float_gives_the_exact_sum():
    """300 of its terms sum to more than the floats hold, before the factor of the targets brings them back."""
    points = even(lambda u: 1e307 * np.exp(-np.abs(u)), 300, weights=np.ones(300))
    assert points.toeplitz is not None
    meets(replace(points, toeplitz=replace(points.toeplitz, left=np.full(300, 1e-307))), 1e-12)


def test_a_slow_wave_fits():
    """With rates that flip their sign at every sample, whose sines are 0 there, the fit of this wave was off between."""
    Exp(even(lambda u: np.cos(19.2 * u) / np.sqrt(np.abs(u)), 20_000), 1e-11)


@pytest.mark.parametrize("core", [lambda u: np.log(np.abs(u) / 32), lambda u: np.sinc(u / 32)], ids=["log", "sinc"])
def test_the_eps_that_the_error_names_passes(core):
    points = even(core, 2048)
    with pytest.raises(ValueError, match=r"reaches .* above eps = 2.22e-16: pass eps=.* or larger") as raised:
        Exp(points, 2.22e-16)
    found = re.search(r"pass eps=(\S+)", str(raised.value))
    assert found is not None
    meets(points, float(found[1]))


def noisy(size):
    noise = np.random.default_rng(0).standard_normal(2**16)
    return lambda u: (1 + size * noise[np.rint(u * 64 + 0.25).astype(int)]) / (1 + np.abs(u))


def test_noise_raises():
    with pytest.raises(ValueError, match=r"takes more than 400 rates .* a larger eps, or another backend"):
        Exp(even(noisy(1e-9), 20_000), 1e-12)


def test_the_better_of_two_fits_counts():
    """The second fit, at 1e-13, follows the noise and is off by 2e-7 between the lags that it takes."""
    with pytest.raises(ValueError, match=r"reaches 3\.\de-12 .* pass eps=4e-12"):
        Exp(even(noisy(1e-12), 1000), 1e-12)


def test_a_second_fit_that_fails_leaves_the_error_of_the_first(monkeypatch):
    first = exp.fit

    def fit(v, env, start, goal):
        if goal == exp.LEAST:
            raise ValueError(exp.UNFIT)
        return first(v, env, start, goal)

    monkeypatch.setattr(exp, "fit", fit)
    with pytest.raises(ValueError, match=r"reaches 3\.\de-12 .* above eps = 1e-12"):
        Exp(even(noisy(1e-12), 1000), 1e-12)


@pytest.mark.parametrize(
    ("error", "message"),
    [(3.2e-9, "pass eps=4e-09"), (9.7e-3, "pass eps=1e-02"), (1e-2, "no sum"), (np.nan, "no sum")],
)
def test_the_message_names_an_eps_that_a_plan_takes(error, message):
    assert message in exp.missed(error, 1e-12)


@pytest.mark.parametrize(("n", "m", "first"), [(300, 200, 310), (300, 200, 800), (200, 300, -310), (400, 300, -100)])
def test_targets_off_the_sources_give_the_exact_sum(n, m, first):
    meets(even(singular, n, m=m, first=first), 1e-11)


@pytest.mark.parametrize("support", ["all", "r > y", "r < y"])
@pytest.mark.parametrize(("theta", "first", "m"), [(0.5, 0, 900), (0.25, 449, 450), (0.0, 300, 77), (0.25, 0, 2000)])
def test_targets_on_a_part_of_the_line_give_the_exact_sum(theta, first, m, support):
    """Parity puts the targets on the right half of the line."""
    rows = np.arange(m)
    rows = rows[rows + first < 900]
    left_out = (rows, rows + first) if theta == 0 else NONE
    meets(even(singular, 900, m=m, theta=theta, first=first, support=support, left_out=left_out), 1e-11)


@pytest.mark.parametrize("n", [2, 48, 49, 132, 133, 134, 135, 192, 193])
def test_a_few_points_give_the_exact_sum(n):
    meets(even(decay, n), 1e-11)


def test_a_lag_that_every_pair_leaves_out_adds_no_rounding():
    """The spike at node 7 reaches target 52 as e^(-15), and the pair left out at node 52 holds the largest term."""
    n = 60
    pairs = np.arange(n)
    points = even(lambda u: np.exp(-20 * np.abs(u)), n, theta=0.0, left_out=(pairs, pairs))
    f = (pairs == 7) * 1.0 - (pairs == 52)
    goal(points, f[:, None], Exp(points, 1e-12).apply(f)[:, None], 1e-15)


def test_single_pairs_left_out_near_and_far_and_zero_weights_give_the_exact_sum():
    n = 900
    weights = np.full(n, 1 / 64)
    weights[[0, 450, 899]] = 0
    left_out = (np.array([5, 5, 800, 10, 300]), np.array([5, 700, 20, 10, 450]))
    meets(even(singular, n, weights=weights, left_out=left_out), 1e-11)


def test_complex_data_and_columns_give_the_exact_sum():
    points = even(decay, 900)
    sums = Exp(points, 1e-12)
    f = data(900) + 1j * data(900, seed=1)
    got = sums.apply(f)
    assert got.shape == (900, 9)
    np.testing.assert_allclose(sums.apply(f[:, 0]), got[:, 0], rtol=1e-14)
    for part, value in ((f.real, got.real), (f.imag, got.imag)):
        within(points, part, (value, 1e-12))


def test_a_term_that_is_not_finite_raises():
    with pytest.raises(NotFiniteError) as raised:
        Exp(even(lambda u: np.where(u == 40 / 64, np.nan, decay(u)), 900, theta=0.0), 1e-12)
    assert (raised.value.target, raised.value.source) == (0, 40)


def test_points_without_a_toeplitz_form_raise():
    with pytest.raises(ValueError, match="backend 'exp' needs the same terms at every output"):
        choose("exp", rule(*BUILT_INS["abel-sinh"]), 1e-9)


def test_two_plans_give_the_same_outputs_bit_for_bit():
    points = built_in("abel", 2048)
    first, second = (Exp(points, 1e-12).apply(data(2048)) for _ in range(2))
    assert np.array_equal(first, second)


def test_the_sums_hold_16_bytes_per_node_and_a_few_tables():
    sums = choose("exp", even(singular, 20_000), 1e-12)
    assert isinstance(sums, Exp)
    sides = [x for s in (sums.lower, sums.upper) for x in vars(s).values() if isinstance(x, np.ndarray)]
    assert sums.near.nbytes + sum(x.nbytes for x in sides) <= 500_000
    assert sums.left.nbytes + sums.right.nbytes == 16 * 20_000


compiled = pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
LINE, LOG = grids.Uniform(h=0.02, n=900), grids.Log(r0=1e-3, h=0.01, n=900)
PLANS: dict[str, tuple[Any, grids.Grid, dict[str, Any]]] = {
    "riesz": (builtin.riesz(0.5), LINE, {}),
    "shifted": (builtin.exponential(2.0), LINE, {"output_shift": 0.25, "order": 4}),
    "abel": (builtin.abel(), LOG, {}),
    "thin-disc": (builtin.thin_disc(), LOG, {"output_shift": 0.5}),
    "even": (builtin.riesz(0.5), LINE, {"parity": "even"}),
    "odd": (builtin.exponential(2.0), grids.Uniform(h=0.02, n=900, start=0.01), {"parity": "odd"}),
}


@pytest.mark.parametrize("planner", [pytest.param("core", marks=compiled), "Python"])
@pytest.mark.parametrize("name", PLANS)
def test_a_plan_matches_its_dense_plan(name, planner, monkeypatch):
    monkeypatch.setattr(stored, "PURE", planner == "Python")
    kernel, grid, options = PLANS[name]
    conv = Conv(kernel, grid, backend="exp", eps=1e-11, **options)
    dense = Conv(kernel, grid, backend="dense", eps=1e-11, **options)
    assert f"planner: {planner}" in conv.summary()
    assert re.search(r"T: \d+ and \d+ exponentials, largest error \S+ over all lags, \d+ boxes, \S+ kB", conv.summary())
    f = np.exp(-grid.r)[:, None] * data(grid.n)[:, :3]
    mirror = vars(dense)["_mirror"]
    plain = np.abs(vars(dense)["_backend"].matrix) @ np.abs(f if mirror is None else mirror @ f)
    plain += abs(vars(dense)["_corrections"]) @ np.abs(f)
    assert np.all(np.abs(conv.execute(f) - dense.execute(f)) <= 2e-11 * plain + TINY)


@pytest.mark.parametrize(
    "case",
    [
        (builtin.abel(), WIDE, forms(8, None), np.ones(500)),
        (builtin.abel(), WIDE, forms(-8, None), np.minimum(WIDE.r**-5, 1e100)),
        (builtin.abel(), grids.Log(r0=1e-100, h=0.5, n=500), {}, np.full(500, 1e210)),
        (builtin.abel_inverse_kernel(), DEEP, forms(-5, -5), np.ones(231)),
        (builtin.abel_inverse_kernel(), DEEP, forms(-5, -3), np.ones(231)),
        (builtin.abel_inverse_kernel(), DEEP, forms(None, 4), np.ones(231)),
    ],
    ids=["growing data", "falling data", "large data", "factors past the floats", "small right", "small left"],
)
def test_outputs_over_hundreds_of_decades_match_the_dense_plan(case):
    """The factor y of the Abel kernel ranges over up to 108 decades: applied last, it left inf and lost digits.
    Factors of 1e-250 to 1e250 keep their own scale: scaled to the terms, the smallest gave 0."""
    kernel, grid, options, f = case
    found, dense = (Conv(kernel, grid, backend=name, eps=1e-11, **options) for name in ("exp", "dense"))
    plain = np.abs(vars(dense)["_backend"].matrix) @ np.abs(f)
    want = dense.execute(f)  # mostly corrections on the inverse kernel: an ulp of it exceeds 2e-11 of the plain sums
    assert np.all(np.abs(found.execute(f) - want) <= 2e-11 * plain + 2 * MACHINE * np.abs(want) + 1e-290)


def test_a_plan_survives_deepcopy_and_pickle():
    conv = Conv(builtin.abel(), LOG, backend="exp", eps=1e-11)
    f = np.exp(-LOG.r)
    assert np.array_equal(copy.deepcopy(conv).execute(f), conv.execute(f))
    backend = vars(conv)["_backend"]
    assert np.array_equal(pickle.loads(pickle.dumps(backend)).apply(f), backend.apply(f))  # noqa: S301


def test_the_error_estimate_takes_other_backends_on_its_grids(monkeypatch):
    """A fit can miss eps on a coarse grid alone."""
    grid = grids.Log(r0=1e-3, h=0.01, n=901)
    conv, dense = (Conv(builtin.abel(), grid, backend=name, eps=1e-11) for name in ("exp", "dense"))
    f = np.exp(-grid.r)
    monkeypatch.setattr(exp, "fit", None)
    np.testing.assert_allclose(conv.estimate_error(f).error, dense.estimate_error(f).error, rtol=1e-3, atol=1e-11)


@pytest.mark.parametrize(
    ("kernel", "grid", "options", "message"),
    [
        (builtin.abel(), LINE, {}, "backend 'exp' takes Toeplitz sums only"),
        (
            builtin.riesz(0.5),
            LINE,
            {"result": Form(power(-1, at=0))},
            "backend 'exp' needs the same terms at every output, but .* limit row",
        ),
        (
            Sampled(np.exp(-(LINE.r**2)), grid=LINE, parity="even"),
            LINE,
            {"parity": "even"},
            "the product route has no Toeplitz sums, which backend 'exp' needs",
        ),
    ],
    ids=["homogeneous on a line", "limit row", "product route"],
)
def test_a_plan_without_toeplitz_sums_raises(kernel, grid, options, message):
    with pytest.raises(ValueError, match=message):
        Conv(kernel, grid, backend="exp", eps=1e-9, **options)
