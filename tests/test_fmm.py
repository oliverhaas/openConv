"""The FMM backend (spec Section 11): far and near pairs of boxes, and the sum against the dense backend."""

import numpy as np
import pytest

from openconv.backends import Layout, Points
from openconv.backends.fmm import FMM, order

MACHINE = float(np.finfo(float).eps)
EPS = 10 * MACHINE
NONE = (np.array([], int), np.array([], int))


def gauss(width):
    def kernel(s, t):
        return np.exp(-((t - s) ** 2) / (2 * width**2))

    return kernel


def random_points(kernel, n=3000, seed=0, left_out=NONE, **fields):
    """Non-uniform sources on [0, 1], targets on [-0.2, 1.1] (some outside the sources), random weights."""
    rng = np.random.default_rng(seed)
    sources = np.sort(rng.random(n) ** 2)
    targets = np.sort(rng.uniform(-0.2, 1.1, n + 7))
    return Points(targets, sources, rng.uniform(0.5, 1.5, n) / n, kernel, left_out, **fields)


def leaf_cover(fmm):
    """How many far and near pairs cover each pair of leaves."""
    depth = fmm.tree.depth
    cover = np.zeros((2**depth, 2**depth), int)
    for level, far in enumerate(fmm.far):
        m = 2 ** (depth - level)
        for a, b in zip(far.a, far.b, strict=True):
            cover[a * m : (a + 1) * m, b * m : (b + 1) * m] += 1
    a, b = fmm.near
    np.add.at(cover, (a, b), 1)
    return cover


@pytest.mark.parametrize(("eps", "p"), [(EPS, 19), (MACHINE, 20), (1e-8, 10), (1e-2, 4)])
def test_order_follows_eps(eps, p):
    assert order(eps) == p


def test_far_and_near_pairs_cover_every_pair_of_leaves_once():
    fmm = FMM(random_points(gauss(0.3)), EPS)
    tree = fmm.tree
    targets = np.bincount(tree.target_boxes, minlength=2**tree.depth) > 0
    sources = np.bincount(tree.source_boxes, minlength=2**tree.depth) > 0
    cover = leaf_cover(fmm)
    assert np.all(cover[np.ix_(targets, sources)] == 1)
    assert sum(len(far.a) for far in fmm.far) > 0


def test_pairs_that_hold_a_left_out_pair_stay_near():
    rng = np.random.default_rng(1)
    rows, cols = rng.integers(0, 3007, 50), rng.integers(0, 3000, 50)
    fmm = FMM(random_points(gauss(0.3), left_out=(rows, cols)), EPS)
    tree = fmm.tree
    leaves = set(zip(*fmm.near, strict=True))
    for i, j in zip(rows, cols, strict=True):
        assert (tree.target_boxes[i], tree.source_boxes[j]) in leaves


def test_pairs_where_the_kernel_is_zero_drop_out():
    """A causal kernel is zero for t > s: no far pair lies above the diagonal, and near pairs touch it."""
    n, h = 4000, 1 / 4000

    def causal(s, t):
        with np.errstate(over="ignore"):
            return np.where(t < s, np.exp((t - s) / 0.01), 0.0)

    i = np.arange(n)
    pts = Points(i * h, i * h, np.full(n, h), causal, NONE, curves=(lambda s: s + 0j,), layout=Layout(0.0, h, 0.0))
    fmm = FMM(pts, EPS)
    assert all(np.all(far.b < far.a) for far in fmm.far)
    a, b = fmm.near
    assert np.all(b <= a + 1)
    assert len(a) <= 3 * 2**fmm.tree.depth


def test_pairs_where_the_kernel_underflows_drop_out_before_the_shift_limit():
    """A rate of 1e4 is too steep to shift above the leaves, but pairs far apart underflow and need no split."""
    n, h = 4000, 1 / 4000
    calls = []

    def steep(s, t):
        calls.append(np.broadcast(s, t).size)
        with np.errstate(over="ignore"):
            return np.where(t < s, np.exp((t - s) / 1e-4), 0.0)

    i = np.arange(n)
    FMM(Points(i * h, i * h, np.full(n, h), steep, NONE, curves=(lambda s: s + 0j,), layout=Layout(0.0, h, 0.0)), EPS)
    assert sum(calls) < 20 * n * order(EPS)


def test_far_pairs_keep_clear_of_the_curves():
    """The declared curve t = s + 0.3 decides, even on a smooth kernel: widened by w / 2, far boxes miss it."""
    fmm = FMM(random_points(gauss(0.3), curves=(lambda s: s + 0.3 + 0j,)), EPS)
    tree = fmm.tree
    for level, far in enumerate(fmm.far):
        w = tree.w(level)
        ca, cb = tree.centre(level, far.a), tree.centre(level, far.b)
        assert np.all((ca + w + 0.3 < cb - w / 2) | (ca - w + 0.3 > cb + w / 2))
    assert sum(len(far.a) for far in fmm.far) > 0
