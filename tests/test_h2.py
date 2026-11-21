"""The H² backend (M10a, spec Sections 6 and 7): far pairs from kernel values, checked, against exact sums."""

from dataclasses import replace

import numpy as np
import pytest
from test_fmm import (
    BUILT_INS,
    EPS,
    FIRST,
    IDS,
    MACHINE,
    NONE,
    RESULT,
    SHARED,
    UNIFORM,
    N,
    Reference,
    bad,
    data,
    exponential,
    gabor,
    gauss,
    left_out_twice,
    one_sided,
    pole,
    random_points,
    rule,
    singular,
)

from openconv import grids
from openconv.backends import Layout, Points
from openconv.backends.dense import Dense, NotFiniteError
from openconv.backends.h2 import H2
from openconv.kernels import builtin
from openconv.trapezoid import Sites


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
    left_out = (rng.integers(0, 3007, 50), rng.integers(0, 3000, 50))
    points = random_points(kernel, left_out=left_out, curves=curves)
    f = data(3000)
    reference = Reference(points, f)
    for eps in (MACHINE, 1e-8):
        reference.check(H2(points, eps).apply(f), eps)


def test_h2_matches_dense_per_output_on_a_layout():
    n, h = 3000, 1 / 3000
    i = np.arange(n)
    rng = np.random.default_rng(3)
    weights = np.where(rng.random(n) < 0.1, 0.0, h)
    scale = rng.uniform(1, 2, n)
    points = Points((i + 0.25) * h, i * h, weights, exponential, NONE, scale, (lambda s: s + 0j,), Layout(0.0, h, 0.25))
    Reference(points, data(n)).check(H2(points, EPS).apply(data(n)))


def test_left_out_pairs_and_zero_weights_can_hold_infinite_terms():
    n, h = 3000, 1 / 3000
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
    Reference(points, data(n)).check(H2(points, EPS).apply(data(n)))


def test_complex_data_and_columns_give_the_dense_result():
    points = random_points(gauss(0.3))
    h2 = H2(points, EPS)
    f = data(3000) + 1j * data(3000, seed=1)
    got = h2.apply(f)
    assert got.shape == (3007, 9)
    assert h2.apply(f[:, 0]).shape == (3007,)
    for part, value in ((f.real, got.real), (f.imag, got.imag)):
        Reference(points, part).check(value)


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
    Reference(points, data(3000)).check(h2.apply(data(3000)))
    assert h2.report.boxes == ()


def test_an_infinite_term_off_the_diagonal_raises_at_the_first_pair_not_left_out():
    with pytest.raises(NotFiniteError) as h2:
        H2(bad("toeplitz far"), EPS)
    assert (h2.value.target, h2.value.source) == (10, 110)


def test_a_toeplitz_form_leaves_out_pairs_like_dense():
    points = left_out_twice()
    Reference(points, data(3000)).check(H2(points, EPS).apply(data(3000)))


@pytest.mark.parametrize(("kernel", "grid", "theta"), SHARED, ids=IDS)
def test_shared_bases_give_the_dense_sum(kernel, grid, theta):
    points = rule(kernel, grid, theta)
    h2 = H2(points, EPS)
    assert h2.shared
    assert all(len(ranks) == 1 for ranks in h2.ranks.values())
    Reference(points, data(grid.n)).check(h2.apply(data(grid.n)))


@pytest.mark.parametrize(("kernel", "grid", "theta"), BUILT_INS.values(), ids=BUILT_INS.keys())
def test_every_output_meets_criterion_4_on_the_built_ins(kernel, grid, theta):
    points = rule(kernel, grid, theta)
    f = data(N)
    reference = Reference(points, f)
    for eps in (MACHINE, 1e-8):
        reference.check(H2(points, eps).apply(f), eps)


@pytest.mark.parametrize(("kernel", "grid", "theta"), FIRST.values(), ids=FIRST.keys())
def test_outputs_from_a_later_node_meet_criterion_4(kernel, grid, theta):
    points = Sites(kernel, grid, order=0, theta=theta, result=RESULT, first=N // 3).rule().points
    Reference(points, data(N)).check(H2(points, EPS).apply(data(N)))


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
    Reference(points, data(grid.n)).check(h2.apply(data(grid.n)))


def test_a_kernel_that_changes_sign_meets_criterion_4():
    points = random_points(gabor)
    Reference(points, data(3000)).check(H2(points, EPS).apply(data(3000)))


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
    Reference(points, f).check(H2(points, EPS).apply(f))


@pytest.mark.parametrize("unit", [2.0**-660, 2.0**660])
def test_any_unit_gives_the_same_bases(unit):
    found = []
    for u in (1.0, unit):
        p = random_points(lambda s, t, u=u: np.exp(-(((t - s) / (0.02 * u)) ** 2) / 2))
        h2 = H2(replace(p, targets=p.targets * u, sources=p.sources * u), EPS)
        found.append(h2)
    assert found[0].ranks.keys() == found[1].ranks.keys()
    for key, ranks in found[0].ranks.items():
        assert np.array_equal(ranks, found[1].ranks[key])
    assert (found[1].report.checked, found[1].report.failed) == (found[0].report.checked, found[0].report.failed)


def green(k):
    def kernel(s, t):
        return np.exp(1j * k * np.abs(s - t))

    return kernel


@pytest.mark.parametrize("k", [10.0, 40.0])
def test_complex_terms_meet_goal_2(k):
    n, eps = 2048, 1e-10
    h = 20 / n
    r = (np.arange(n) + 1) * h
    points = Points(r, r, np.full(n, h), green(k), NONE, curves=(lambda s: s + 0j,))
    h2 = H2(points, eps)
    terms = np.asarray(green(k)(r[:, None].astype(np.longdouble), r[None, :].astype(np.longdouble)), np.clongdouble)
    terms *= h
    for f in (data(n), data(n) * 1j):
        got = h2.apply(f)
        exact = terms @ f.astype(np.clongdouble)
        size = np.abs(terms) @ np.abs(f)
        bound = eps * size + 1e-14 * size.max(axis=0)
        assert np.all(np.abs(got - exact.astype(complex)) <= bound)
