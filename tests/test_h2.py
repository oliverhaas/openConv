"""The H² backend (M10a, spec Sections 6 and 7): far pairs from kernel values, checked, against exact sums."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import airy
from test_fmm import (
    AT_LARGE,
    BUILT_INS,
    EPS,
    FIRST,
    IDS,
    MACHINE,
    NONE,
    OWN,
    RESULT,
    SAMPLED,
    SHARED,
    SINH,
    TINY,
    UNIFORM,
    N,
    Reference,
    bad,
    causal,
    data,
    exponential,
    gabor,
    gauss,
    kept,
    left_out_twice,
    offsets,
    one_sided,
    pole,
    random_points,
    rule,
    singular,
    smooth_toeplitz,
)

from openconv import grids
from openconv.backends import Layout, Points, Toeplitz, skeleton
from openconv.backends.dense import Dense, NotFiniteError
from openconv.backends.h2 import H2
from openconv.forms import Form
from openconv.kernels import Fitted, Sampled, builtin, power
from openconv.trapezoid import Sites

SIZE = 1024  # points of the tests that build an H² off a Toeplitz form, whose dense sums cost the most
SPREAD = [0, 1, 2, 3, 4, 7, 8]


def leaf_cover(h2):
    depth = h2.tree.depth
    cover = np.zeros((2**depth, 2**depth), int)
    for level, far in enumerate(h2.far):
        m = 2 ** (depth - level)
        for a, b in zip(far.a, far.b, strict=True):
            cover[a * m : (a + 1) * m, b * m : (b + 1) * m] += 1
    a, b = h2.near
    np.add.at(cover, (a, b), 1)
    return cover


@pytest.mark.parametrize(
    ("kernel", "curves"),
    [
        (gauss(0.3), ()),
        (gauss(0.01), ()),
        (singular, (lambda s: s + 0.3 + 0j,)),
        (exponential, (lambda s: s + 0j,)),
    ],
    ids=["wide", "narrow", "singular", "exponential"],
)
def test_h2_matches_dense_per_output_on_random_points(kernel, curves):
    rng = np.random.default_rng(2)
    left_out = (rng.integers(0, SIZE + 7, 50), rng.integers(0, SIZE, 50))
    at_each_eps(random_points(kernel, n=SIZE, left_out=left_out, curves=curves))


def test_h2_matches_dense_per_output_on_a_layout():
    n, h = SIZE, 1 / SIZE
    i = np.arange(n)
    rng = np.random.default_rng(3)
    weights = np.where(rng.random(n) < 0.1, 0.0, h)
    scale = rng.uniform(1, 2, n)
    points = Points((i + 0.25) * h, i * h, weights, exponential, NONE, scale, (lambda s: s + 0j,), Layout(0.0, h, 0.25))
    h2, at = checked(points, EPS)
    matches(points, data(n), h2.apply(data(n)), at)


def test_left_out_pairs_and_zero_weights_can_hold_infinite_terms():
    n, h = SIZE, 1 / SIZE
    i = np.arange(n)
    weights = np.full(n, h)
    weights[5] = 0.0
    diagonal = np.delete(i, 5)
    points = Points(
        i * h,
        i * h,
        weights,
        pole,
        (diagonal, diagonal),
        curves=(lambda s: s + 0j,),
        layout=Layout(0.0, h, 0.0),
    )
    h2, at = checked(points, EPS)
    matches(points, data(n), h2.apply(data(n)), at)


@pytest.mark.parametrize(
    "make",
    [
        lambda: random_points(gauss(0.3), n=SIZE),
        lambda: replace(smooth_toeplitz(SIZE), toeplitz=None),
        lambda: smooth_toeplitz(SIZE),
    ],
    ids=["points", "layout", "toeplitz"],
)
def test_complex_data_and_columns_give_the_dense_result(make):
    points = make()
    h2 = H2(points, EPS)
    f = data(SIZE) + 1j * data(SIZE, seed=1)
    got = h2.apply(f)
    assert got.shape == (len(points.targets), 9)
    assert h2.apply(f[:, 0]).shape == (len(points.targets),)
    for part, value in ((f.real, got.real), (f.imag, got.imag)):
        matches(points, part, value)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("scale", [2.0**1010, 2.0**-1010])
def test_data_near_the_ends_of_float64_give_the_result_at_unit_scale_times_their_scale(scale):
    n, h = 2049, 1 / 2048
    r = np.arange(n) * h
    weights = np.full(n, h)
    weights[[0, -1]] = h / 2
    points = Points(r, r, weights, lambda s, t: np.exp(-300 * np.abs(t - s)), NONE, curves=(lambda s: s + 0j,))
    h2 = H2(points, EPS)
    f = 1 + r
    np.testing.assert_allclose(h2.apply(scale * f) / scale, h2.apply(f), rtol=1e-15)


@pytest.mark.parametrize("case", ["kernel", "weight", "scale", "toeplitz", "toeplitz far"])
def test_terms_that_are_not_finite_raise_at_the_same_pair_as_dense(case):
    with pytest.raises(NotFiniteError) as dense:
        Dense(bad(case))
    with pytest.raises(NotFiniteError) as h2:
        H2(bad(case), EPS)
    assert (h2.value.target, h2.value.source) == (dense.value.target, dense.value.source)


@pytest.mark.parametrize("kind", ["random", "layout", "toeplitz"])
def test_terms_outside_the_support_are_zero_whatever_the_kernel_gives_there(kind):
    points = one_sided(kind)
    h2 = H2(points, EPS)
    matches(points, data(3000), h2.apply(data(3000)))
    assert h2.report.boxes == ()


def test_an_infinite_term_off_the_diagonal_raises_at_the_first_pair_not_left_out():
    with pytest.raises(NotFiniteError) as h2:
        H2(bad("toeplitz far"), EPS)
    assert (h2.value.target, h2.value.source) == (10, 110)


def test_a_toeplitz_form_leaves_out_pairs_like_dense():
    points = left_out_twice()
    matches(points, data(3000), H2(points, EPS).apply(data(3000)))


@pytest.mark.parametrize(("kernel", "grid", "theta"), SHARED, ids=IDS)
def test_shared_bases_give_the_dense_sum(kernel, grid, theta):
    points = rule(kernel, grid, theta)
    h2 = H2(points, EPS)
    assert h2.shared
    assert all(len(ranks) == 1 for ranks in h2.ranks.values())
    matches(points, data(grid.n), h2.apply(data(grid.n)))


@pytest.mark.parametrize(("kernel", "grid", "theta"), BUILT_INS.values(), ids=BUILT_INS.keys())
def test_every_output_meets_criterion_4_on_the_built_ins(kernel, grid, theta):
    at_each_eps(rule(kernel, resized(grid), theta))


@pytest.mark.parametrize(("kernel", "grid", "theta"), FIRST.values(), ids=FIRST.keys())
def test_outputs_from_a_later_node_meet_criterion_4(kernel, grid, theta):
    points = Sites(kernel, resized(grid), order=0, theta=theta, result=RESULT, first=SIZE // 3).rule().points
    matches(points, data(SIZE), H2(points, EPS).apply(data(SIZE)))


@pytest.mark.parametrize("shared", [True, False], ids=["shared", "per-box"])
def test_bases_of_a_steep_kernel_pass_their_checks_at_machine_eps(shared):
    points = rule(builtin.exponential(20.0), UNIFORM, 0.0)
    h2 = H2(points if shared else replace(points, toeplitz=None), MACHINE)
    assert (h2.report.boxes, h2.report.limits) == ((), ())


def test_shared_bases_hold_partial_boxes_at_the_grid_end():
    grid = grids.Uniform(h=1 / 2999, n=2999)
    points = Sites(builtin.gaussian(0.05), grid, order=0, theta=0.25, result=RESULT, first=1000).rule().points
    h2 = H2(points, EPS)
    assert h2.shared
    matches(points, data(grid.n), h2.apply(data(grid.n)))


@pytest.mark.parametrize("n", [600, 1000, 3000])
def test_a_sampled_kernel_keeps_its_bases_where_the_points_end_inside_a_box(n):
    """Shared bases read the core only at lags between points, past which a Sampled kernel has none (spec 6.7)."""
    points, f = sampled(10.0, n, 1e-10), data(n)[:, SPREAD]
    h2 = H2(points, 1e-10)
    assert h2.report.boxes == ()
    assert h2.report.exact < 0.01
    goal(points, f, h2.apply(f), 1e-10)


def test_a_kernel_that_changes_sign_meets_criterion_4():
    points = random_points(gabor, n=2048)
    matches(points, data(2048), H2(points, EPS).apply(data(2048)))


def gabor_toeplitz(n):
    h, i = 1 / n, np.arange(n)
    z = Toeplitz(lambda u: gabor(0.0, u), np.ones(n), np.full(n, h), ())
    return Points(i * h, i * h, np.full(n, h), gabor, NONE, layout=Layout(0.0, h, 0.0), toeplitz=z)


@pytest.mark.parametrize(
    "make",
    [lambda: random_points(gabor, n=512, seed=2), lambda: random_points(gabor, n=1024), lambda: gabor_toeplitz(1024)],
    ids=["points-512", "points-1024", "toeplitz"],
)
def test_a_kernel_that_changes_sign_meets_goal_2_at_1e_12(make):
    """Outputs 1e-28 to 1e-195 times the largest of their column, where the envelope of the kernel falls by orders
    across a far pair."""
    points = make()
    f = data(len(points.sources))
    goal(points, f, H2(points, 1e-12).apply(f), 1e-12)


def test_far_and_near_pairs_cover_every_pair_of_leaves_once():
    h2 = H2(random_points(gauss(0.3)), EPS)
    tree = h2.tree
    targets = np.bincount(tree.target_boxes, minlength=2**tree.depth) > 0
    sources = np.bincount(tree.source_boxes, minlength=2**tree.depth) > 0
    cover = leaf_cover(h2)
    assert np.all(cover[np.ix_(targets, sources)] == 1)
    assert sum(len(far.a) for far in h2.far) > 0


def test_clustered_unsorted_points_give_the_dense_sum():
    rng = np.random.default_rng(5)
    sources = np.concatenate([rng.uniform(0, 0.1, 1500), rng.uniform(0.9, 1, 1500)])
    sources = sources[rng.permutation(3000)]
    targets = rng.uniform(0, 1, 401)
    points = Points(targets, sources, rng.uniform(0.5, 1.5, 3000) / 3000, gauss(0.3), NONE)
    f = data(3000)
    matches(points, f, H2(points, EPS).apply(f))


@pytest.mark.parametrize("unit", [2.0**-660, 2.0**660])
def test_any_unit_gives_the_same_bases(unit):
    found = []
    for u in (1.0, unit):
        p = random_points(lambda s, t, u=u: np.exp(-(((t - s) / (0.02 * u)) ** 2) / 2), n=SIZE)
        h2 = H2(replace(p, targets=p.targets * u, sources=p.sources * u), EPS)
        found.append(h2)
    assert found[0].ranks.keys() == found[1].ranks.keys()
    for key, ranks in found[0].ranks.items():
        assert np.array_equal(ranks, found[1].ranks[key])
    assert (found[1].report.checked, found[1].report.failed) == (found[0].report.checked, found[0].report.failed)


FROM_FMM = {
    "subnormal": lambda: random_points(gauss(0.004), n=SIZE),
    "curve": lambda: random_points(gauss(0.3), n=SIZE, curves=(lambda s: s + 0.3 + 0j,)),
    "curve-toeplitz": lambda: smooth_toeplitz(SIZE),
    "curve-narrow": lambda: random_points(gauss(0.02), n=SIZE, curves=(lambda s: s + 0.3 + 0j,)),
    "abel-support": lambda: rule(builtin.abel(), resized(SINH), 0.25),
    "causal-support": lambda: random_points(causal(0.02), n=SIZE, curves=(lambda s: s + 0j,), support="r < y"),
    "left-out-outside-support": lambda: rule(builtin.abel(), grids.Sinh(r0=0.01, h=8 / SIZE, n=SIZE, t0=-8 / 3), 0.0),
}


@pytest.mark.parametrize("make", FROM_FMM.values(), ids=FROM_FMM.keys())
def test_the_points_of_the_fmm_tests_meet_criterion_4(make):
    points = make()
    f = data(len(points.sources))
    matches(points, f, H2(points, EPS).apply(f))


def test_a_left_out_term_rounds_no_kept_term_of_its_leaf_away():
    points = rule(builtin.exponential(20.0), UNIFORM, 0.0)
    f = np.zeros((N, 1))
    f[[N - 10, N - 8], 0] = 1e-12, 1.0
    matches(points, f, H2(points, EPS).apply(f))


@pytest.mark.parametrize("call", [2**10, 2**22])
@pytest.mark.parametrize("kind", OWN)
def test_kernel_values_in_any_batches_meet_criterion_4(kind, call, monkeypatch):
    monkeypatch.setattr("openconv.backends.h2.CALL", call)
    points = OWN[kind](SIZE)
    f = data(len(points.sources))
    matches(points, f, H2(points, EPS).apply(f))


def green(k):
    def kernel(s, t):
        return np.exp(1j * k * np.abs(s - t))

    return kernel


def waves(k, kind, n):
    h = 20 / n
    r = (np.arange(n) + 1) * h
    layout = None if kind == "points" else Layout(r[0], h, 0.0)
    form = (
        Toeplitz(lambda u: green(k)(0.0, u), np.ones(n), np.full(n, h), (0j,)) if kind in ("toeplitz", "held") else None
    )
    left_out = tuple(np.random.default_rng(1).integers(0, n, (2, 30))) if kind == "held" else NONE
    return Points(r, r, np.full(n, h), green(k), left_out, curves=(lambda s: s + 0j,), layout=layout, toeplitz=form)


@pytest.mark.parametrize("kind", ["points", "layout", "toeplitz", "held"])
@pytest.mark.parametrize("k", [10.0, 40.0])
def test_complex_terms_meet_goal_2(k, kind):
    n, eps = 2048, 1e-10
    points = waves(k, kind, n)
    h2 = H2(points, eps)
    r = points.targets.astype(np.longdouble)
    terms = np.asarray(green(k)(r[:, None], r[None, :]), np.clongdouble) * points.weights[0]
    terms[points.left_out] = 0
    f = data(n)
    exact = (terms @ f.astype(np.clongdouble)).astype(complex)
    size = np.abs(terms).astype(float) @ np.abs(f)
    bound = eps * size + 1e-14 * size.max(axis=0)
    for z in (1, 1j):
        assert np.all(np.abs(h2.apply(z * f) - z * exact) <= bound)


CHUNK = 1024


def chunks(n):
    return np.array_split(np.arange(n), -(-n // CHUNK))


def swings(points):
    """Whether the points form a Toeplitz form whose kernel takes both signs, where rows of both signs take a floor."""
    z, lay = points.toeplitz, points.layout
    if z is None or lay is None:
        return False
    with np.errstate(all="ignore"):
        k = z.core((np.arange(1 - len(z.left), len(z.right)) - lay.first - lay.theta) * lay.h)
    return bool((k > 0).any() and (k < 0).any())


def checked(points, eps):
    """The H² at eps and the goal its checks keep: eps, or where larger the default eps, the rounding of the products of
    its largest rank k, 2 (k + 1) u, or where the points swing a tenth of its largest CHECK (Sections 6.5 and 15)."""
    h2 = H2(points, eps)
    at = max(eps, EPS, (h2.report.ranks[1] + 1) * MACHINE / 5)
    if swings(points):
        at = max(at, max((far.check.max(initial=0.0) for far in h2.far), default=0.0) / 10)
    return h2, at


def matches(points, f, got, eps=EPS):
    """Criterion 4 on every output, against a dense sum built CHUNK rows at a time."""
    for rows in chunks(len(points.targets)):
        Reference(points, f, rows).check(got, eps)


def at_each_eps(points, eps=(MACHINE, 1e-8)):
    """Criterion 4 on every output of the H² at each eps, against one dense sum."""
    f = data(len(points.sources))
    references = [Reference(points, f, rows) for rows in chunks(len(points.targets))]
    for e in eps:
        h2, at = checked(points, e)
        got = h2.apply(f)
        for reference in references:
            reference.check(got, at)


def resized(grid):
    """The grid over the same range at SIZE nodes."""
    return replace(grid, h=grid.h * (grid.n - 1) / (SIZE - 1), n=SIZE)


def goal(points, f, got, eps):
    for rows in chunks(len(points.targets)):
        reference = Reference(points, f, rows)
        bound = eps * reference.plain + 10 * MACHINE * reference.conditioned + TINY * reference.data
        assert np.all(np.abs(got[rows] - reference.exact) <= np.maximum(bound, TINY))


def planned(kernel, grid, theta, data=None):
    return Sites(kernel, grid, order=0, theta=theta, data=data).rule().points


def standing(k, n):
    h = 20 / n
    r = (np.arange(n) + 1) * h

    def kernel(s, t):
        return np.sin(k * np.minimum(s, t)) * np.cos(k * np.maximum(s, t)) / k

    return Points(r, r, np.full(n, h), kernel, NONE, curves=(lambda s: s + 0j,))


def screened(kappa, n):
    grid = grids.Atomic(r0=0.01, h=0.0034 * 2048 / n, n=n)
    return planned(builtin.screened_multipole(0, kappa), grid, 0.5, Form(power(2.0, at=0.0)))


def sampled(k, n, eps, noise=0.0):
    grid = grids.Uniform(h=0.02 * 2048 / n, n=n, start=-20)
    x = offsets(grid, 0.25) * grid.h
    values = np.cos(k * x) / (1 + x**2 / 25) + noise * np.random.default_rng(0).standard_normal(len(x))
    return planned(Sampled(values).bind(grid, 0.25, order=0, eps=eps), grid, 0.25)


CASES = {
    "green-10": lambda n, _eps: standing(10.0, n),
    "green-40": lambda n, _eps: standing(40.0, n),
    "screened-3": lambda n, _eps: screened(3.0, n),
    "screened-30": lambda n, _eps: screened(30.0, n),
    "screened-100": lambda n, _eps: screened(100.0, n),
    "sampled-10": lambda n, eps: sampled(10.0, n, eps),
    "sampled-40": lambda n, eps: sampled(40.0, n, eps),
    "airy": lambda n, _eps: planned(
        Fitted(lambda x: airy(x)[0], difference=True),
        grids.Uniform(h=0.04 * 2048 / n, n=n, start=-41),
        0.25,
    ),
    "riesz": lambda n, _eps: planned(builtin.riesz(0.5), grids.Uniform(h=0.01 * 2048 / n, n=n, start=-10), 0.25),
    "gaussian": lambda n, _eps: planned(builtin.gaussian(1.0), grids.Uniform(h=0.01 * 2048 / n, n=n, start=-10), 0.25),
}


def ridge(steps, width, n=2048):
    h = 0.02 * 2048 / n
    r = -20 + h * np.arange(n)

    def kernel(s, t):
        x = s - t
        return 1 / (1 + x**2 / 25) + np.exp(-(((x - steps * h) / (width * h)) ** 2))

    return Points(r, r, np.full(n, h), kernel, NONE, layout=Layout(r[0], h, 0.0))


def bump(s0, t0, n=2048):
    h = 0.02 * 2048 / n
    r = -20 + h * np.arange(n)

    def kernel(s, t):
        return 1 / (1 + (s - t) ** 2 / 25) + np.exp(-((s - s0) ** 2 + (t - t0) ** 2) / (3 * h) ** 2)

    return Points(r, r, np.full(n, h), kernel, NONE)


@pytest.mark.parametrize("steps", [66, 258, 513])
def test_a_ridge_the_samples_miss_meets_goal_2(steps):
    points = ridge(steps, 3)
    h2 = H2(points, 1e-10)
    goal(points, data(2048), h2.apply(data(2048)), 1e-10)
    assert h2.report.failed > 0


RIDGES = [
    *(
        (steps, width)
        for steps in (
            *(20, 33, 57, 100, 150, 257, 513, 777, 1500, 31, 63, 65, 127, 129, 130),
            *(255, 383, 385, 511, 514, 767, 769, 1023, 1025, 1026, 1537),
        )
        for width in (1, 3, 10)
    ),
]


@pytest.mark.slow
@pytest.mark.parametrize(
    "make",
    [*(lambda s=s, w=w: ridge(s, w) for s, w in RIDGES), lambda: bump(-5.0, 8.0), lambda: bump(3.3, -12.1)],
    ids=[*(f"ridge-{s}-{w}" for s, w in RIDGES), "bump-1", "bump-2"],
)
def test_ridges_and_bumps_meet_goal_2(make):
    points = make()
    goal(points, data(2048), H2(points, 1e-10).apply(data(2048)), 1e-10)


def test_noisy_samples_are_summed_exactly_and_warn():
    points = sampled(10.0, 2048, 1e-10, noise=1e-8)
    h2 = H2(points, 1e-10)
    goal(points, data(2048), h2.apply(data(2048)), 1e-10)
    assert any(m.startswith("backend h2: ") and "summed exactly" in m for m in h2.messages)


def test_a_limit_falls_back_to_exact_sums_and_is_named(monkeypatch):
    monkeypatch.setattr(skeleton, "MAX_RANK", 2)
    points = random_points(gauss(0.3))
    h2 = H2(points, EPS)
    matches(points, data(3000), h2.apply(data(3000)), EPS)
    assert "MAX_RANK" in h2.report.limits
    assert any("MAX_RANK" in m for m in h2.messages)


@pytest.mark.parametrize(
    "make",
    [lambda: ridge(66, 3, SIZE), lambda: CASES["screened-30"](SIZE, 1e-10), lambda: CASES["green-40"](SIZE, 1e-10)],
    ids=["ridge", "screened-30", "green-40"],
)
def test_every_far_block_meets_ten_times_its_check_through_the_composed_tables(make):
    points = make()
    h2 = H2(points, 1e-10)
    got = h2.apply(np.eye(len(points.sources)))
    exact = kept(points, np.arange(len(points.targets)))[0]
    depth = h2.tree.depth
    for level, far in enumerate(h2.far):
        tb, sb = h2.tree.target_boxes >> (depth - level), h2.tree.source_boxes >> (depth - level)
        for a, b, check in zip(far.a.tolist(), far.b.tolist(), far.check.tolist(), strict=True):
            block = np.ix_(np.flatnonzero(tb == a), np.flatnonzero(sb == b))
            fail, _ = skeleton.compare(exact[block], got[block], np.full(len(block[0]), 10 * check))
            assert not fail.any(), (level, a, b)


@pytest.mark.parametrize("name", CASES)
def test_every_scaled_table_stays_within_two(name):
    assert H2(CASES[name](2048, 1e-10), 1e-10).report.bound <= 2


@pytest.mark.parametrize(
    "make",
    [lambda: ridge(66, 3, SIZE), lambda: CASES["screened-30"](SIZE, 1e-10)],
    ids=["ridge", "screened-30"],
)
def test_two_plans_give_the_same_outputs_bit_for_bit(make):
    first, second = H2(make(), 1e-10), H2(make(), 1e-10)
    assert np.array_equal(first.apply(data(SIZE)), second.apply(data(SIZE)))


@pytest.mark.parametrize(
    "make",
    [lambda: rule(builtin.gaussian(0.002), UNIFORM, 0.25), lambda: CASES["screened-100"](2048, 1e-10)],
    ids=["gaussian", "screened-100"],
)
def test_an_underflowing_far_field_takes_bases_everywhere(make):
    h2 = H2(make(), 1e-10)
    assert (h2.report.boxes, h2.report.limits, h2.messages) == ((), (), [])


@pytest.mark.parametrize("eps", [1e-6, 1e-10, 1e-12])
@pytest.mark.parametrize("name", CASES)
def test_every_case_meets_goal_2(name, eps):
    """Goal 2 on data over many sources, with no warning: the noise of the samples sets the floor (spec 6.3). The
    screened kernels take data that grows like their kernel falls, e^(kappa r), whose far field stays a float."""
    n = SIZE
    points = CASES[name](n, eps)
    h2 = H2(points, eps)
    f, g = data(n)[:, SPREAD], data(n, seed=1)[:, SPREAD]
    z = h2.apply(f + 1j * g)
    columns, sums = [f, f[:, :3], f, g], [h2.apply(f), h2.apply(f[:, :3]), z.real, z.imag]
    if name.startswith("screened"):
        r = grids.Atomic(r0=0.01, h=0.0034 * 2048 / n, n=n).r
        e = np.exp(float(name.split("-")[1]) * (r - r.max()))[:, None]
        columns, sums = [*columns, e], [*sums, h2.apply(e)]
    goal(points, np.hstack(columns), np.hstack(sums), eps)
    assert h2.messages == []


@pytest.mark.parametrize("name", CASES)
def test_every_case_meets_the_default_bound(name):
    n = SIZE
    points = CASES[name](n, EPS)
    h2, at = checked(points, EPS)
    matches(points, data(n), h2.apply(data(n)), at)


@pytest.mark.parametrize(("values", "kwargs", "grid", "theta"), SAMPLED.values(), ids=SAMPLED.keys())
def test_every_output_meets_criterion_4_on_sampled_kernels(values, kwargs, grid, theta):
    """At 1e-8 single sources leave the data: on the coarse kernel they sit at exact zeros (spec 11)."""
    x = offsets(grid, -theta if "homogeneous" in kwargs else theta) * grid.h
    kernel = Sampled(values(np.exp(x) if "homogeneous" in kwargs else x), **kwargs)
    for eps, f in ((MACHINE, data(N)), (1e-8, data(N)[:, SPREAD])):
        points = rule(kernel.bind(grid, theta, order=0, eps=eps), grid, theta)
        h2, at = checked(points, eps)
        matches(points, f, h2.apply(f), at)


@pytest.mark.slow
@pytest.mark.parametrize("eps", [MACHINE, 1e-8])
@pytest.mark.parametrize(
    ("name", "n"),
    [
        ("abel-log", 10**5),
        ("causal-exponential", 10**5),
        ("running-integral", 10**5),
        ("abel-sinh", 2**12),
        ("random-exponential", 2**12),
    ],
)
def test_every_output_meets_criterion_4_at_large_n(name, n, eps):
    """At 10^5 on Toeplitz forms and 4096 off them, where the Python H² took 3 to 4 min at 10^5, on 50 rows spread over
    the outputs."""
    points = AT_LARGE[name](n)
    f = data(n)
    h2, at = checked(points, eps)
    Reference(points, f, np.unique(np.linspace(0, n - 1, 50).astype(int))).check(h2.apply(f), at)
