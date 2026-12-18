"""The FMM and FFT backends (spec Section 11): far and near pairs of boxes, and the sums against the dense backend and
exact sums."""

import gc
import time
import weakref
from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

from openconv import Conv, grids
from openconv.backends import Layout, Points, Toeplitz
from openconv.backends.dense import Dense, NotFiniteError, terms
from openconv.backends.fft import FFT
from openconv.backends.fmm import FMM, Blocks, Sparse, diagonals, order
from openconv.backends.fmm import tree as tree_of
from openconv.core import CoreSites
from openconv.forms import Form
from openconv.kernels import Kernel, Sampled, Term, builtin, power
from openconv.kernels.terms import inside
from openconv.trapezoid import Sites
from openconv.weights import stored

MACHINE = float(np.finfo(float).eps)
TINY = float(np.finfo(float).tiny)
EPS = 10 * MACHINE
NONE = (np.array([], int), np.array([], int))


def gauss(width):
    def kernel(s, t):
        return np.exp(-((t - s) ** 2) / (2 * width**2))

    return kernel


def causal(width):
    def kernel(s, t):
        with np.errstate(over="ignore"):
            return np.where(t < s, np.exp((t - s) / width), 0.0)

    return kernel


def random_points(kernel, n=3000, seed=0, left_out=NONE, **fields):
    """Non-uniform sources on [0, 1], targets on [-0.2, 1.1] (some outside the sources), random weights."""
    rng = np.random.default_rng(seed)
    sources = np.sort(rng.random(n) ** 2)
    targets = np.sort(rng.uniform(-0.2, 1.1, n + 7))
    return Points(targets, sources, rng.uniform(0.5, 1.5, n) / n, kernel, left_out, **fields)


def leaf_cover(fmm):
    """How many far, own and near pairs cover each pair of leaves."""
    depth = fmm.tree.depth
    cover = np.zeros((2**depth, 2**depth), int)
    for level, pairs in [*enumerate(fmm.far), *enumerate(fmm.own)]:
        m = 2 ** (depth - level)
        for a, b in zip(pairs.a, pairs.b, strict=True):
            cover[a * m : (a + 1) * m, b * m : (b + 1) * m] += 1
    a, b = fmm.near
    np.add.at(cover, (a, b), 1)
    return cover


@pytest.mark.parametrize(("eps", "p"), [(EPS, 19), (MACHINE, 20), (1e-8, 10), (1e-2, 4)])
def test_order_follows_eps(eps, p):
    assert order(eps) == p


def test_far_own_and_near_pairs_cover_every_pair_of_leaves_once():
    fmm = FMM(random_points(gauss(0.3)), EPS)
    tree = fmm.tree
    targets = np.bincount(tree.target_boxes, minlength=2**tree.depth) > 0
    sources = np.bincount(tree.source_boxes, minlength=2**tree.depth) > 0
    cover = leaf_cover(fmm)
    assert np.all(cover[np.ix_(targets, sources)] == 1)
    assert sum(len(far.a) for far in fmm.far) > 0
    assert sum(len(own.a) for own in fmm.own) > 0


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
    i = np.arange(n)
    pts = Points(
        i * h,
        i * h,
        np.full(n, h),
        causal(0.01),
        NONE,
        curves=(lambda s: s + 0j,),
        layout=Layout(0.0, h, 0.0),
    )
    fmm = FMM(pts, EPS)
    assert all(np.all(far.b < far.a) for far in fmm.far)
    a, b = fmm.near
    assert np.all(b <= a + 1)
    assert len(a) <= 3 * 2**fmm.tree.depth


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_kernel_that_grows_past_the_floats_plans_without_numpy_warnings():
    """erdelyi_kober(20) passes 1e308 across this Log grid, where the drop rule's test overflows."""
    Conv(builtin.erdelyi_kober(20.0), grids.Log(r0=1e-6, h=0.05, n=341), backend="fmm")


def evaluations(n):
    """Kernel values the FMM takes for a rate of 1e4 on n steps: too steep to shift above the leaves."""
    h, calls = 1 / n, []

    def steep(s, t):
        calls.append(np.broadcast(s, t).size)
        with np.errstate(over="ignore"):
            return np.where(t < s, np.exp((t - s) / 1e-4), 0.0)

    i = np.arange(n)
    FMM(Points(i * h, i * h, np.full(n, h), steep, NONE, curves=(lambda s: s + 0j,), layout=Layout(0.0, h, 0.0)), EPS)
    return sum(calls)


def test_pairs_where_the_kernel_underflows_drop_out_before_the_shift_limit():
    """Pairs far apart underflow and need no split, so the work grows like n, not n^2."""
    assert evaluations(8000) < 2.5 * evaluations(4000)


def test_pairs_whose_terms_lie_below_the_smallest_normal_float_drop_out():
    """Subnormal kernel values hold too few digits to interpolate: their pairs drop out, not split to the leaves."""
    points = random_points(gauss(0.004))
    fmm = FMM(points, EPS)
    tree = fmm.tree
    a, b = fmm.near
    gap = np.maximum(np.abs(tree.centre(tree.depth, a) - tree.centre(tree.depth, b)) - tree.w(tree.depth), 0.0)
    assert np.all(gauss(0.004)(0.0, gap) * np.abs(points.weights).max() >= TINY)
    assert_close(points, fmm, data(3000))


def smooth_toeplitz(n=3000):
    """gauss(0.3) as a Toeplitz form on a layout, with the curve t = s + 0.3 declared."""
    h, i = 1 / n, np.arange(n)
    z = Toeplitz(lambda u: np.exp(-(u**2) / 0.18), np.ones(n), np.full(n, h), (0.3 + 0j,))
    curves = (lambda s: s + 0.3 + 0j,)
    return Points(i * h, i * h, np.full(n, h), gauss(0.3), NONE, curves=curves, layout=Layout(0.0, h, 0.0), toeplitz=z)


@pytest.mark.parametrize(
    ("points", "mostly_own"),
    [
        (random_points(gauss(0.3), curves=(lambda s: s + 0.3 + 0j,)), False),
        (smooth_toeplitz(), False),
        (random_points(gauss(0.02), curves=(lambda s: s + 0.3 + 0j,)), True),
    ],
    ids=["points", "toeplitz", "narrow"],
)
def test_far_pairs_keep_clear_of_the_curves(points, mostly_own):
    """The declared curve t = s + 0.3 decides, even on a smooth kernel: widened by w / 2, far boxes miss it. Most far
    pairs of the narrow Gaussian take rates of their own."""
    fmm = FMM(points, EPS)
    tree = fmm.tree
    for level, pairs in [*enumerate(fmm.far), *enumerate(fmm.own)]:
        w = tree.w(level)
        ca, cb = tree.centre(level, pairs.a), tree.centre(level, pairs.b)
        assert np.all((ca + w + 0.3 < cb - w / 2) | (ca - w + 0.3 > cb + w / 2))
    far, own = (sum(len(x.a) for x in pairs) for pairs in (fmm.far, fmm.own))
    assert far > 0
    assert (own > far) == mostly_own


def slope(core, u, h):
    """|u K'(u)| of a kernel known only at the lags u + m h, from its neighbouring samples."""
    up, at, down = core(u + h), core(u), core(u - h)
    one = np.where(np.isfinite(up), np.abs(up - at), np.abs(at - down))
    return np.abs(u) / h * np.where(np.isfinite(up - down), np.abs(up - down) / 2, one)


def kept(points, rows):
    """The terms the sum keeps at the sorted rows, zero elsewhere, and kappa |K| with kappa = 1 + |x d log K / dx|."""
    keep = np.ones((len(rows), len(points.sources)), bool)
    keep[:, np.asarray(points.weights) == 0] = False
    at = np.isin(points.left_out[0], rows)
    keep[np.searchsorted(rows, points.left_out[0][at]), points.left_out[1][at]] = False
    keep &= inside(points.support, np.asarray(points.targets, float)[rows][:, None], np.asarray(points.sources, float))
    delta = 1e-6  # kappa by central differences in the log of each argument
    with np.errstate(all="ignore"):
        z, lay = points.toeplitz, points.layout
        if z is not None and lay is not None:  # the core once per lag j - i, as terms computes it
            lag = np.arange(len(z.right))[None, :] - rows[:, None]
            low = int(lag.min(initial=0))
            u = (np.arange(low, int(lag.max(initial=0)) + 1) - lay.first - lay.theta) * lay.h

            def core(x):  # complex where the core is, and at every x where it returns one value
                return np.broadcast_to(z.core(x), x.shape)

            d = np.abs(core(u * (1 + delta)) - core(u * (1 - delta)))
            bad = ~np.isfinite(d)
            d[bad] = 2 * delta * slope(z.core, u[bad], lay.h)
            k = z.left[rows, None] * core(u)[lag - low] * z.right
            d = d[lag - low]
            outer = np.abs(z.left[rows])[:, None] * np.abs(z.right)
        else:
            k = terms(points, rows)
            s, t = points.targets[rows][:, None], points.sources[None, :]
            d = np.abs(points.kernel(s * (1 + delta), t) - points.kernel(s * (1 - delta), t))
            d += np.abs(points.kernel(s, t * (1 + delta)) - points.kernel(s, t * (1 - delta)))
            scale = np.ones(len(points.targets)) if points.scale is None else np.abs(points.scale)
            outer = scale[rows][:, None] * np.abs(points.weights)
        kappa = np.abs(k) + outer * d / (2 * delta)
    return np.where(keep, k, 0.0), np.where(keep & np.isfinite(kappa), kappa, 0.0)


def compensated(k, f):
    """The sum over j of k[:, j] f[j] for f in columns, with a carry for each rounding (TwoSum): the exact sum of the products."""
    total = np.zeros((len(k), f.shape[1]))
    carry = np.zeros_like(total)
    for column, fj in zip(np.ascontiguousarray(k.T), f, strict=True):
        x = np.multiply.outer(column, fj)
        t = total + x
        b = t - total
        carry += (total - (t - b)) + (x - b)
        total = t
    return total + carry


class Reference:
    """The exact sums of the points at the sorted rows, and their criterion 4 bounds, for results at several eps."""

    def __init__(self, points, f, rows=None):
        self.rows = np.arange(len(points.targets)) if rows is None else rows
        k, kappa = kept(points, self.rows)
        self.exact = compensated(k, f)
        self.plain, self.conditioned = np.abs(k) @ np.abs(f), kappa @ np.abs(f)
        self.data = np.abs(f).sum(0)

    def check(self, got, eps=EPS):
        """Within 10 eps sum |K f| + 10 u sum kappa |K f| of the exact sum, plus the smallest normal float times sum |f|
        for the terms below it that drop out, or within that float."""
        bound = 10 * eps * self.plain + 10 * MACHINE * self.conditioned + TINY * self.data
        assert np.all(np.abs(got[self.rows] - self.exact) <= np.maximum(bound, TINY))


def assert_close(points, fmm, f, eps=EPS):
    Reference(points, f).check(fmm.apply(f), eps)


def data(n, seed=0):
    """Data of one sign and of both, blocks at both ends and in the middle, spikes, a cosine and a narrow bump."""
    rng = np.random.default_rng(seed)
    j = np.arange(n)
    x = j / (n - 1)
    return np.stack(
        [
            rng.random(n),
            rng.standard_normal(n),
            (j < n // 10) * 1.0,
            (j >= n - n // 10) * 1.0,
            (np.abs(j - n // 2) < n // 20) * 1.0,
            (j == n // 3) * 1.0,
            (j == 7) * 1.0 - (j == n - 8),
            np.cos(3 * np.pi * x),
            np.exp(-(((x - 0.6) / 0.01) ** 2)),
        ],
        axis=1,
    )


def singular(s, t):
    with np.errstate(divide="ignore"):
        return np.abs(t - s - 0.3) ** -0.5


def exponential(s, t):
    return np.exp(-np.abs(t - s) / 0.02)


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
def test_fmm_matches_dense_per_output_on_random_points(kernel, curves):
    rng = np.random.default_rng(2)
    left_out = (rng.integers(0, 3007, 50), rng.integers(0, 3000, 50))
    points = random_points(kernel, left_out=left_out, curves=curves)
    f = data(3000)
    reference = Reference(points, f)
    for eps in (MACHINE, 1e-8):
        reference.check(FMM(points, eps).apply(f), eps)


def test_fmm_matches_dense_per_output_on_a_layout():
    n, h = 3000, 1 / 3000
    i = np.arange(n)
    rng = np.random.default_rng(3)
    weights = np.where(rng.random(n) < 0.1, 0.0, h)
    scale = rng.uniform(1, 2, n)
    points = Points((i + 0.25) * h, i * h, weights, exponential, NONE, scale, (lambda s: s + 0j,), Layout(0.0, h, 0.25))
    assert_close(points, FMM(points, EPS), data(n))


def pole(s, t):
    with np.errstate(divide="ignore"):
        return 1 / (t - s)


def test_left_out_pairs_and_zero_weights_can_hold_infinite_terms():
    """1 / (t - s) is infinite on the diagonal: left out there, but at node 5, whose weight is zero."""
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
    assert_close(points, FMM(points, EPS), data(n))


def reciprocal(u):
    with np.errstate(divide="ignore"):
        return 1 / u


def left_out_twice():
    """1 / u is infinite on the diagonal, left out there but at node 5 of weight zero; finite at 25 pairs listed twice."""
    n, h = 3000, 1 / 3000
    i = np.arange(n)
    weights = np.full(n, h)
    weights[5] = 0.0
    diagonal = np.delete(i, 5)
    rows, cols = np.random.default_rng(4).integers(0, n, (2, 25))
    left_out = (np.concatenate([diagonal, rows, rows]), np.concatenate([diagonal, cols, cols]))
    z = Toeplitz(reciprocal, np.ones(n), weights, (0j,))
    return Points(i * h, i * h, weights, pole, left_out, layout=Layout(0.0, h, 0.0), toeplitz=z)


def test_a_toeplitz_form_leaves_out_pairs_like_dense():
    points = left_out_twice()
    assert_close(points, FMM(points, EPS), data(3000))


def test_complex_data_and_columns_give_the_dense_result():
    points = random_points(gauss(0.3))
    fmm = FMM(points, EPS)
    f = data(3000) + 1j * data(3000, seed=1)
    got = fmm.apply(f)
    assert got.shape == (3007, 9)
    assert fmm.apply(f[:, 0]).shape == (3007,)
    for part, value in ((f.real, got.real), (f.imag, got.imag)):
        Reference(points, part).check(value)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("scale", [2.0**1010, 2.0**-1010])
def test_data_near_the_ends_of_float64_give_the_result_at_unit_scale_times_their_scale(scale):
    """Moments of data of 1e304 overflow in their shifts, and those of 1e-304 times the weights fall below the normal
    floats and lose digits, where the outputs are normal floats."""
    grid = grids.Uniform(h=1 / 2048, n=2049)
    conv = Conv(builtin.exponential(300.0), grid, backend="fmm")
    f = 1 + grid.r
    np.testing.assert_allclose(conv.execute(scale * f) / scale, conv.execute(f), rtol=1e-15)


def shifted_pole(s, t):
    with np.errstate(divide="ignore"):
        return 1 / (t - s - 0.5)


def bad(case):
    """Points where the terms are not finite at a pair the sum keeps, on steps of 2^-12 so that t - s - 0.5 is exact."""
    n, h = 3000, 2.0**-12
    i = np.arange(n)
    weights, scale, left_out = np.full(n, h), np.ones(n), NONE
    if case == "weight":
        weights[7] = np.inf
        left_out = (np.array([0]), np.array([7]))
    if case == "scale":
        weights[0], scale[2] = 0.0, np.inf
        left_out = (np.array([2]), np.array([1]))
    if case == "toeplitz":  # 1/(t - s) on the diagonal, left out at node 0 only
        left_out = (np.array([0]), np.array([0]))
        z = Toeplitz(reciprocal, scale, weights, ())
        return Points(i * h, i * h, weights, pole, left_out, layout=Layout(0.0, h, 0.0), toeplitz=z)
    if case == "toeplitz far":
        rows = np.concatenate([i, np.arange(10)])
        left_out = (rows, np.concatenate([i, np.arange(10) + 100]))
        z = Toeplitz(far_poles, scale, weights, ())
        return Points(i * h, i * h, weights, far_pole, left_out, layout=Layout(0.0, h, 0.0), toeplitz=z)
    kernel = shifted_pole if case == "kernel" else gauss(0.3)
    return Points(i * h, i * h, weights, kernel, left_out, scale, layout=Layout(0.0, h, 0.0))


def far_poles(u):
    """Infinite at u = 0 and at u = 100 steps of 2^-12 either way, exactly."""
    with np.errstate(divide="ignore"):
        return 1 / u + 1 / (u * u - (100 * 2.0**-12) ** 2)


def far_pole(s, t):
    return far_poles(t - s)


@pytest.mark.parametrize("case", ["kernel", "weight", "scale", "toeplitz", "toeplitz far"])
def test_terms_that_are_not_finite_raise_at_the_same_pair_as_dense(case):
    with pytest.raises(NotFiniteError) as dense:
        Dense(bad(case))
    with pytest.raises(NotFiniteError) as fmm:
        FMM(bad(case), EPS)
    assert (fmm.value.target, fmm.value.source) == (dense.value.target, dense.value.source)


def test_an_infinite_term_off_the_diagonal_raises_at_the_first_pair_not_left_out():
    with pytest.raises(NotFiniteError) as fmm:
        FMM(bad("toeplitz far"), EPS)
    assert (fmm.value.target, fmm.value.source) == (10, 110)


def test_the_near_blocks_take_no_longer_in_batches_of_one_entry(monkeypatch):
    """1 / u on the diagonal of 2^18 nodes, left out there: a batch costs its pairs, not a sort of the left-out pairs."""
    n, h = 2**18, 2.0**-18
    i = np.arange(n)
    weights = np.full(n, h)
    z = Toeplitz(reciprocal, np.ones(n), weights, ())
    points = Points(i * h, i * h, weights, pole, (i, i), layout=Layout(0.0, h, 0.0), toeplitz=z)
    tree = tree_of(points, order(MACHINE))
    leaves = np.arange(2**tree.depth)

    def took():
        start = time.perf_counter()
        diagonals(points, tree, (leaves, leaves))
        return time.perf_counter() - start

    whole = min(took() for _ in range(3))
    monkeypatch.setattr("openconv.backends.fmm.BAD", 1)
    assert min(took() for _ in range(3)) < 3 * whole


N = 3000
UNIFORM = grids.Uniform(h=1 / N, n=N)
RESULT = Form(power(1.0, at=-4.0))  # a result form, so that the targets carry a factor


FAST = Sites if stored.PURE else CoreSites  # the same points, at a tenth to a thirtieth of the time at large n


def rule(kernel, grid, theta, planner=FAST):
    """The points of the planner at order 0, with theta = 0 leaving out the diagonal."""
    return planner(kernel, grid, order=0, theta=theta, result=RESULT).rule().points


SHARED = [
    (builtin.gaussian(0.05), UNIFORM, 0.25),
    (builtin.causal_exponential(0.01), UNIFORM, 0.0),
    (builtin.riemann_liouville(0.5), UNIFORM, 0.0),
    (builtin.abel(), grids.Log(r0=1e-4, h=12 / N, n=N), 0.25),
    # the core at y = 1 meets r^100 T_100(1 / r), which overflows past r = 1200, inside the span of 8100
    (builtin.cormack(100), grids.Log(r0=1e-3, h=np.log(8100) / 999, n=1000), 0.25),
]
IDS = ["gaussian", "causal", "riemann-liouville", "abel", "cormack"]


@pytest.mark.parametrize(("kernel", "grid", "theta"), SHARED, ids=IDS)
def test_shared_operators_give_the_dense_sum(kernel, grid, theta):
    """Data columns include a spike, on the diagonal node left out for one target when theta is 0."""
    points = rule(kernel, grid, theta)
    fmm = FMM(points, EPS)
    assert fmm.shared
    assert_close(points, fmm, data(grid.n))


@pytest.mark.parametrize(("kernel", "grid", "theta"), SHARED, ids=IDS)
def test_far_pairs_at_the_same_offset_share_one_operator(kernel, grid, theta):
    """At each level, operators and pairs of (b - a, rate) match one to one, however many pairs there are."""
    for far in FMM(rule(kernel, grid, theta), EPS).far:
        keys = set(zip((far.b - far.a).tolist(), far.rate.tolist(), far.op.tolist(), strict=True))
        assert len(far.ops) == len(keys) == len({key[:2] for key in keys}) == len({key[2] for key in keys})


LOG = grids.Log(r0=1e-4, h=12 / N, n=N)
SINH = grids.Sinh(r0=0.01, h=8 / N, n=N)
ATOMIC = grids.Atomic(r0=0.01, h=8 / N, n=N)
BUILT_INS = {
    "gaussian": (builtin.gaussian(0.05), UNIFORM, 0.25),
    "exponential": (builtin.exponential(20.0), UNIFORM, 0.0),
    "causal-exponential": (builtin.causal_exponential(0.01), UNIFORM, 0.0),
    "running-integral": (builtin.running_integral(), UNIFORM, 0.5),
    "riesz": (builtin.riesz(0.5), UNIFORM, 0.25),
    "riemann-liouville": (builtin.riemann_liouville(0.25), UNIFORM, 0.0),
    "logarithmic": (builtin.logarithmic(), UNIFORM, 0.0),
    "hilbert": (builtin.hilbert(), UNIFORM, 0.5),
    "finite-hilbert": (builtin.finite_hilbert(), grids.Uniform(h=2 / N, n=N, start=-1.0), 0.5),
    "abel": (builtin.abel(), LOG, 0.25),
    "abel-inverse": (builtin.abel_inverse_kernel(), LOG, 0.5),
    "cormack": (builtin.cormack(3), LOG, 0.25),
    "erdelyi-kober": (builtin.erdelyi_kober(0.25), LOG, 0.0),
    "abel-sinh": (builtin.abel(), SINH, 0.25),  # no Toeplitz form: an operator per pair
    "gaussian-sinh": (builtin.gaussian(0.05), SINH, 0.25),
    "lorentzian": (builtin.lorentzian(0.01), SINH, 0.0),
    "soft-coulomb": (builtin.soft_coulomb(0.1), SINH, 0.5),
    "kramers-kronig": (builtin.kramers_kronig(), SINH, 0.5),
    "stieltjes": (builtin.stieltjes(), LOG, 0.0),
    "thin-disc": (builtin.thin_disc(), LOG, 0.5),
    "multipole": (builtin.multipole(1), ATOMIC, 0.5),  # off y = 0, where every term vanishes (spec criterion 4)
    # Bessel functions, which the dense sums of the tests evaluate five times per term: 3 s at 1500 nodes
    "screened-multipole": (builtin.screened_multipole(1, 2.0), grids.Atomic(r0=0.01, h=8 / 1000, n=1000), 0.5),
}


@pytest.mark.parametrize(("kernel", "grid", "theta"), BUILT_INS.values(), ids=BUILT_INS.keys())
def test_every_output_meets_criterion_4_on_the_built_ins(kernel, grid, theta):
    """At eps = u and 1e-8, also on outputs whose sum is tiny: the tails of causal kernels and data far away."""
    points = rule(kernel, grid, theta)
    f = data(grid.n)
    reference = Reference(points, f)
    for eps in (MACHINE, 1e-8):
        reference.check(FMM(points, eps).apply(f), eps)


FIRST = {
    "gaussian": (builtin.gaussian(0.05), UNIFORM, 0.25),
    "gaussian-sinh": (builtin.gaussian(0.05), SINH, 0.25),  # pairs with rates of their own
    "hilbert": (builtin.hilbert(), UNIFORM, 0.5),
    "abel": (builtin.abel(), LOG, 0.25),
    "abel-sinh": (builtin.abel(), SINH, 0.25),
}


@pytest.mark.parametrize(("kernel", "grid", "theta"), FIRST.values(), ids=FIRST.keys())
def test_outputs_from_a_later_node_meet_criterion_4(kernel, grid, theta):
    """Parity takes the outputs from the right half of a mirrored grid (spec 7): the targets start at node first."""
    points = Sites(kernel, grid, order=0, theta=theta, result=RESULT, first=N // 3).rule().points
    assert_close(points, FMM(points, EPS), data(N))


def test_pairs_outside_the_support_drop_out():
    """Abel is zero for t <= s, where the curves t = s and t = 0 (r = 0) keep pairs from being far: none stays near."""
    close = FMM(rule(builtin.abel(), SINH, 0.25), EPS).close
    assert isinstance(close, Blocks)
    assert not np.any(np.all(close.values == 0, axis=(1, 2)))
    points = random_points(causal(0.02), curves=(lambda s: s + 0j,), support="r < y")
    fmm = FMM(points, EPS)
    assert isinstance(fmm.close, Sparse)
    assert np.all(fmm.close.matrix.data != 0)
    assert_close(points, fmm, data(3000))


def test_a_left_out_pair_outside_the_support_changes_no_kept_term():
    """On a Sinh grid through r = 0, Abel's point -y sits on nodes where r < y, in pairs of leaves that drop out."""
    n = N // 2
    points = rule(builtin.abel(), grids.Sinh(r0=0.01, h=8 / n, n=n, t0=-500 * 8 / n), 0.0)
    rows, cols = points.left_out
    assert np.any(np.asarray(points.sources)[cols] < np.asarray(points.targets)[rows])
    fmm = FMM(points, EPS)
    assert isinstance(fmm.close, Blocks)
    assert_close(points, fmm, data(n))


def test_a_left_out_term_rounds_no_kept_term_of_its_leaf_away():
    points = rule(builtin.exponential(20.0), UNIFORM, 0.0)
    f = np.zeros((N, 1))
    f[[N - 10, N - 8], 0] = 1e-12, 1.0
    assert_close(points, FMM(points, EPS), f)


def shifted_root(s, t):
    """Finite a little past its support r > y, at t - s > -0.001, and without value further out."""
    with np.errstate(invalid="ignore"):
        return np.sqrt(t - s + 0.001)


def one_sided(kind):
    """Points of the shifted root at random, and on a layout, alone or as a Toeplitz form, there with the diagonal left
    out: every pair (i, i) lies a little outside the support."""
    curve = (lambda s: s + 0j,)
    if kind == "random":
        return random_points(shifted_root, curves=curve, support="r > y")
    n, h = 3000, 1 / 3000
    i, weights = np.arange(n), np.full(n, h)
    form = Toeplitz(lambda u: shifted_root(0.0, u), np.ones(n), weights, (0j,)) if kind == "toeplitz" else None
    return Points((i + 0.5) * h, i * h, weights, shifted_root, (i, i), None, curve, Layout(0.0, h, 0.5), form, "r > y")


@pytest.mark.parametrize("kind", ["random", "layout", "toeplitz"])
def test_terms_outside_the_support_are_zero_whatever_the_kernel_gives_there(kind):
    points = one_sided(kind)
    assert_close(points, FMM(points, EPS), data(3000))


@pytest.mark.parametrize(
    ("kernel", "grid"),
    [(builtin.abel(), SINH), (builtin.abel(), LOG), (builtin.causal_exponential(0.01), UNIFORM)],
    ids=["abel-sinh", "abel-log", "causal-exponential"],
)
def test_a_one_sided_support_takes_the_rate_of_its_side_only(kernel, grid):
    """The kernel is zero on the other side, where a rate of its own would only add a second far field."""
    assert len(FMM(rule(kernel, grid, 0.25), EPS).rates) == 1


@pytest.mark.parametrize("unit", [1.0, 1e-200])
def test_the_rates_in_steps_keep_at_any_unit(unit):
    """Kernel 4 with a decay length of 30 steps. At a unit of 1e-200 the line fit in t lost its rank and took the rate
    0, so T held 4.7 times the memory."""
    grid = grids.Uniform(h=unit, n=1024)
    fmm = FMM(rule(builtin.exponential(1 / (30 * unit)), grid, 0.25), EPS)
    np.testing.assert_allclose(np.array(fmm.rates) * unit, [-1 / 30, 1 / 30], rtol=1e-9)


@pytest.mark.parametrize("unit", [2.0**-660, 2.0**660])
def test_pairs_take_rates_of_their_own_at_any_unit(unit):
    """Points and kernel scaled by a power of 2, which is exact. At 2^-660 the squared nodes of a box underflowed and
    the slopes of a pair were nan, at 2^660 they overflowed and the slopes were 0."""
    own = []
    for u in (1.0, unit):
        p = random_points(lambda s, t, u=u: np.exp(-(((t - s) / (0.02 * u)) ** 2) / 2))
        fmm = FMM(replace(p, targets=p.targets * u, sources=p.sources * u), EPS)
        own.append(sum(len(pairs.a) for pairs in fmm.own))
    assert own[1] == own[0] > 0


def gabor(s, t):
    """A Gaussian times a cosine: its sign changes leave it unresolved whatever rates tilt it."""
    return np.exp(-((t - s) ** 2) / (2 * 0.01**2)) * np.cos((t - s) / 0.004)


def test_a_kernel_that_changes_sign_splits_where_no_rates_flatten_it():
    """Rates of their own only tilt the kernel, so pairs it leaves unresolved split down to the leaves."""
    points = random_points(gabor)
    assert_close(points, FMM(points, EPS), data(3000))


def test_a_wave_keeps_the_far_pairs_whose_tails_lie_within_the_rounding_of_criterion_4():
    """A wave of 16 periods on [0, 1]: rows of one sign near its zeros, blocks of both signs."""
    points = random_points(lambda s, t: np.cos((t - s) / 0.01))
    fmm = FMM(points, EPS)
    assert nbytes(fmm.close, set()) < 0.05 * 8 * len(points.targets) * len(points.sources)
    assert_close(points, fmm, data(3000))


def zeros_in_s(s, t):
    return np.sin(s / 0.005) * np.exp(-(((t - s) / 0.05) ** 2) / 2)


@pytest.mark.parametrize("eps", [1e-10, 1e-8])
def test_a_kernel_with_zeros_in_a_factor_of_the_target_meets_criterion_4(eps):
    """Rows near a zero of sin(s / 0.005) are small next to the largest entry of their block."""
    points = random_points(zeros_in_s, seed=1)
    assert_close(points, FMM(points, eps), data(3000), eps)


OWN = {
    "layout": lambda n=N: rule(builtin.gaussian(0.05), grids.Sinh(r0=0.01, h=8 / n, n=n), 0.25),
    "points": lambda n=N: random_points(gauss(0.02), n=n),
}


@pytest.mark.parametrize("budget", [2**10, 2**19])
@pytest.mark.parametrize("kind", OWN)
def test_pairs_with_rates_of_their_own_sum_alike_in_any_batches(kind, budget, monkeypatch):
    """The pairs of a level that take their own rates go at most POINTS points times columns at a time."""
    monkeypatch.setattr("openconv.backends.fmm.POINTS", budget)
    points = OWN[kind]()
    fmm = FMM(points, EPS)
    assert sum(len(pairs.a) for pairs in fmm.own) > 0
    assert_close(points, fmm, data(len(points.sources)))


LARGE = 100_000
AT_LARGE = {
    "abel-log": lambda n=LARGE: rule(builtin.abel(), grids.Log(r0=1e-4, h=12 / n, n=n), 0.25),
    "abel-sinh": lambda n=LARGE: rule(builtin.abel(), grids.Sinh(r0=0.01, h=8 / n, n=n), 0.25),
    "causal-exponential": lambda n=LARGE: rule(builtin.causal_exponential(0.01), grids.Uniform(h=1 / n, n=n), 0.0),
    "running-integral": lambda n=LARGE: rule(builtin.running_integral(), grids.Uniform(h=1 / n, n=n), 0.5),
    "random-exponential": lambda n=LARGE: random_points(exponential, n=n, curves=(lambda s: s + 0j,)),
}


@pytest.mark.slow
@pytest.mark.parametrize("make", AT_LARGE.values(), ids=AT_LARGE.keys())
def test_every_output_meets_criterion_4_at_large_n(make):
    """At n = 10^5, on 20 rows spread over the outputs, with trees of depth 12 and 13."""
    points = make()
    f = data(LARGE)
    reference = Reference(points, f, np.unique(np.linspace(0, LARGE - 1, 20).astype(int)))
    for eps in (MACHINE, 1e-8):
        reference.check(FMM(points, eps).apply(f), eps)


def nbytes(x, seen):
    """The bytes of the arrays x holds, each buffer once, however many views share it."""
    while isinstance(x, np.ndarray) and isinstance(x.base, np.ndarray):
        x = x.base
    if id(x) in seen:
        return 0
    seen.add(id(x))
    if isinstance(x, np.ndarray):
        return x.nbytes
    if isinstance(x, sparse.sparray):
        return x.data.nbytes + x.indices.nbytes + x.indptr.nbytes
    if isinstance(x, list | tuple):
        return sum(nbytes(y, seen) for y in x)
    if hasattr(x, "__dict__"):
        return sum(nbytes(y, seen) for y in vars(x).values())
    return 0


def cost(points, eps=MACHINE):
    """The best of 5 apply times on one column, the bytes of the FMM, and its per-pair operators over 70 N p bytes."""
    fmm = FMM(points, eps)
    f = data(len(points.sources))[:, 0]
    times = []
    for _ in range(5):
        start = time.perf_counter()
        fmm.apply(f)
        times.append(time.perf_counter() - start)
    ops = sum(pairs.ops.nbytes for pairs in (*fmm.far, *fmm.own))
    return min(times), nbytes(fmm, set()), ops / (70 * len(points.sources) * fmm.p)


SCALING = {
    "abel-sinh": lambda n: rule(builtin.abel(), grids.Sinh(r0=0.01, h=8 / n, n=n), 0.25),
    "abel-log": lambda n: rule(builtin.abel(), grids.Log(r0=1e-4, h=12 / n, n=n), 0.25),
    "causal-exponential": lambda n: rule(builtin.causal_exponential(0.01), grids.Uniform(h=1 / n, n=n), 0.0),
    "gaussian": lambda n: rule(builtin.gaussian(0.05), grids.Uniform(h=1 / n, n=n), 0.25),
    "gaussian-sinh": lambda n: rule(builtin.gaussian(0.05), grids.Sinh(r0=0.01, h=8 / n, n=n), 0.25),
    "random-exponential": lambda n: random_points(exponential, n=n, curves=(lambda s: s + 0j,)),
}


@pytest.mark.slow
@pytest.mark.parametrize("make", SCALING.values(), ids=SCALING.keys())
def test_time_and_memory_grow_linearly(make):
    """Criterion 5 from n = 10^4 to 10^5, where at 10^6 the plans took a minute; the slack of 3 on time is for the
    caches, which hold the near field at 10^4."""
    small, large = cost(make(10**4)), cost(make(10**5))
    assert large[0] < 3 * 10 * small[0]
    assert large[1] < 2 * 10 * small[1]
    assert max(small[2], large[2]) <= 2


def test_the_leaves_off_a_layout_keep_one_map_each_way_whatever_the_rates():
    """The kernel decays on both sides, so two rates: an entry of a map is a value and a 32-bit index, 12 bytes."""
    points = random_points(exponential, curves=(lambda s: s + 0j,))
    fmm = FMM(points, EPS)
    assert len(fmm.rates) == 2
    assert nbytes(fmm.leaves, set()) < 14 * (len(points.sources) + len(points.targets)) * fmm.p


def test_the_near_field_off_a_layout_keeps_12_bytes_per_term():
    """A value and a 32-bit column index per term, and a 32-bit start per row."""
    points = random_points(exponential, curves=(lambda s: s + 0j,))
    close = FMM(points, EPS).close
    assert isinstance(close, Sparse)
    matrix = close.matrix
    assert nbytes(matrix, set()) == 12 * matrix.nnz + 4 * (len(points.targets) + 1)


def test_an_fmm_keeps_no_reference_to_the_planner():
    """The kernel serves the setup only; the planner it is a method of holds about 0.5 kB per output."""
    sites = Sites(builtin.abel(), SINH, order=0, theta=0.25, result=RESULT)
    fmm = FMM(sites.rule().points, EPS)
    planner = weakref.ref(sites)
    del sites
    gc.collect()
    assert planner() is None
    assert np.isfinite(fmm.apply(data(N))).all()


def test_per_pair_operators_of_a_gaussian_on_a_sinh_grid_meet_criterion_5():
    """With rates of their own they take 0.8 times 70 N p bytes at n = 2 10^4, where the rate 0 alone took 2.3."""
    n = 20_000
    assert cost(rule(builtin.gaussian(0.05), grids.Sinh(r0=0.01, h=8 / n, n=n), 0.25))[2] <= 2


@pytest.mark.parametrize(
    ("eps", "n", "steps", "most"),
    [(MACHINE, 10_240, 36, 3.5), (EPS, 9728, 38, 4.0)],
    ids=["machine", "default"],
)
def test_per_pair_operators_of_a_gaussian_meet_criterion_5_at_the_width_where_they_take_most(eps, n, steps, most):
    """3.4 times 70 N p bytes at eps = u, at 1.8 leaves of p = 20 points, and 3.9 times at the default eps, at 2 leaves
    of p = 19. With rates of their own at the leaves too they took 3.9 times at u, and up to 5.3 at other widths."""
    h = 1 / n
    i = np.arange(n)
    points = Points(i * h, i * h, np.full(n, h), gauss(steps * h), NONE, layout=Layout(0.0, h, 0.0))
    assert cost(points, eps)[2] <= most


def offsets(grid, theta):
    """The offsets y - r of a plan on the grid, in steps from -(n - 1) to n - 1 and theta past them (spec 6.4)."""
    return np.arange(2 * grid.n - 1) - (grid.n - 1) + theta


SAMPLED = {  # values from x = y - r, or from rho = r / y on the Log grid; the grid and the output shift
    "gaussian": (lambda x: np.exp(-(x**2) / (2 * 0.05**2)), {}, UNIFORM, 0.25),
    "lorentzian": (lambda x: 0.01 / (np.pi * (x**2 + 0.01**2)), {}, UNIFORM, 0.25),
    "oscillating": (lambda x: np.cos(40 * x) * np.exp(-(np.abs(x) ** 1.5)), {}, UNIFORM, 0.0),
    "coarse": (lambda x: np.cos(2 * np.pi * x / (8 / N)) * np.exp(-((x / 0.1) ** 2)), {}, UNIFORM, 0.0),
    "hilbert": (lambda x: np.full_like(x, -1 / np.pi), {"form": Form(power(-1, at=0, odd=True))}, UNIFORM, 0.5),
    "abel": (
        lambda rho: 2 * rho / np.sqrt(rho + 1),
        {"homogeneous": 0, "support": "r > y", "form": Form(power(-0.5, at=1))},
        LOG,
        0.25,
    ),
}


@pytest.mark.parametrize(("values", "kwargs", "grid", "theta"), SAMPLED.values(), ids=SAMPLED.keys())
def test_every_output_meets_criterion_4_on_sampled_kernels(values, kwargs, grid, theta):
    """The far field interpolates the samples, or leaves a pair near where the polynomials do not hold them (spec 6.4):
    the coarse kernel takes 8 samples a period."""
    x = offsets(grid, -theta if "homogeneous" in kwargs else theta) * grid.h
    kernel = Sampled(values(np.exp(x) if "homogeneous" in kwargs else x), **kwargs)
    f = data(N)
    for eps in (MACHINE, 1e-8):
        points = rule(kernel.bind(grid, theta, order=0, eps=eps), grid, theta)
        Reference(points, f).check(FMM(points, eps).apply(f), eps)


def test_every_term_of_an_oscillating_spline_meets_criterion_4_at_twice_the_unit_roundoff():
    """The spline holds structure below u that its last Chebyshev coefficients do not show."""
    values, _, grid, theta = SAMPLED["oscillating"]
    eps = 2 * MACHINE
    points = rule(Sampled(values(offsets(grid, theta) * grid.h)).bind(grid, theta, order=0, eps=eps), grid, theta)
    k, kappa = (x[:, ::7] for x in kept(points, np.arange(len(points.targets))))
    got = FMM(points, eps).apply(np.eye(len(points.sources))[:, ::7])
    assert np.all(
        np.abs(got - k) <= np.maximum((10 * eps + 2 * MACHINE) * np.abs(k) + 10 * MACHINE * kappa + TINY, TINY),
    )


@pytest.mark.slow
def test_the_near_field_of_every_pair_of_leaves_sets_up_in_seconds():
    """Where the polynomials hold no sample, every pair of leaves is near: 4.2 million at n = 2^16. One sort by offset
    takes a second, where a pass over all pairs per offset took minutes at 2^17 (M5c)."""
    n = 2**16
    grid = grids.Uniform(h=1 / n, n=n)
    x = offsets(grid, 0.0) * grid.h
    kernel = Sampled(np.cos(2 * np.pi * x / (8 * grid.h)) * np.exp(-((x / 0.1) ** 2)))
    points = rule(kernel.bind(grid, 0.0, order=0, eps=MACHINE), grid, 0.0)
    tree = tree_of(points, order(MACHINE))
    leaves = np.arange(2**tree.depth)
    start = time.perf_counter()
    diagonals(points, tree, (np.repeat(leaves, len(leaves)), np.tile(leaves, len(leaves))))
    assert time.perf_counter() - start < 10


def assert_fft_close(points, f, got):
    """Within 100 u of the largest output times R, divided by R at the output, under a result form R (spec 11)."""
    exact = Reference(points, f).exact
    scale = np.ones((len(exact), 1)) if points.scale is None else np.abs(points.scale)[:, None]
    assert np.all(np.abs(got - exact) <= 100 * MACHINE * scale * (np.abs(exact) / scale).max(axis=0))


TOEPLITZ_BUILT_INS = {
    name: case for name, case in BUILT_INS.items() if not isinstance(case[1], grids.Sinh | grids.Atomic)
}


@pytest.mark.parametrize(("kernel", "grid", "theta"), TOEPLITZ_BUILT_INS.values(), ids=TOEPLITZ_BUILT_INS.keys())
def test_the_fft_errs_by_the_largest_output_on_the_built_ins(kernel, grid, theta):
    """On Log grids the core of a homogeneous kernel grows with the lag: the FFT moves y^(q + 1) into the terms."""
    points = rule(kernel, grid, theta)
    f = data(N)
    assert_fft_close(points, f, FFT(points).apply(f))


def test_the_fft_leaves_out_pairs_like_dense():
    points = left_out_twice()
    f = data(3000)
    assert_fft_close(points, f, FFT(points).apply(f))


def test_the_fft_zeroes_terms_outside_the_support_whatever_the_kernel_gives_there():
    points = one_sided("toeplitz")
    f = data(3000)
    assert_fft_close(points, f, FFT(points).apply(f))


def test_the_fft_takes_complex_data_and_columns():
    points = rule(builtin.abel(), LOG, 0.25)
    fft = FFT(points)
    f = data(N) + 1j * data(N, seed=1)
    got = fft.apply(f)
    assert got.shape == (len(points.targets), 9)
    assert fft.apply(f[:, 0]).shape == (len(points.targets),)
    for part, value in ((f.real, got.real), (f.imag, got.imag)):
        assert_fft_close(points, part, value)


@pytest.mark.parametrize("core", [reciprocal, np.cos], ids=["core", "source-factor"])
def test_the_fft_raises_at_the_same_pair_as_dense(core):
    """1 / u is infinite on the diagonal, left out at node 0 only, and the factor of source 7 is infinite, left out at
    target 0: the first pair the sum keeps is (1, 1) with 1 / u and (1, 7) with cos."""
    points = bad("toeplitz")
    right = points.toeplitz.right.copy()
    right[7] = np.inf
    z = replace(points.toeplitz, core=core, right=right)
    points = replace(points, left_out=(np.array([0, 0]), np.array([0, 7])), toeplitz=z)
    with pytest.raises(NotFiniteError) as dense:
        Dense(points)
    with pytest.raises(NotFiniteError) as fft:
        FFT(points)
    assert (fft.value.target, fft.value.source) == (dense.value.target, dense.value.source)


def test_the_fft_rejects_a_factor_y_to_a_power_that_leaves_the_floats():
    """y^3 moves into the terms as e^(3 (j - 299.5)) on 600 nodes, h = 1 apart, which overflows 237 steps from the middle."""
    n = 600
    i = np.arange(n, dtype=float)
    z = Toeplitz(np.cos, np.ones(n), np.ones(n), (), power=3.0)
    points = Points(i, i, np.ones(n), gauss(0.3), NONE, layout=Layout(0.0, 1.0, 0.0), toeplitz=z)
    with pytest.raises(ValueError, match="on this grid of 600 nodes with steps of 1 they leave the floats"):
        FFT(points)


@pytest.mark.parametrize(
    "kernel",
    [
        Kernel(Term(1.0, power(1.5, at=lambda y: y)), support="r < y", homogeneous=1.5),
        Kernel(Term(lambda y, r: (y + r) ** 2), homogeneous=2),
    ],
    ids=["riemann-liouville-2.5", "square-of-the-sum"],
)
def test_the_fft_rejects_a_core_that_grows_toward_the_sums_it_drops(kernel):
    """A homogeneous kernel of degree q > 0 that is not zero at r < y: with y^(q + 1) in the terms, its core grows like
    (y / r)^q with the lag and meets the largest source factors only in the sums off the grid, which the FFT drops.
    Their error spreads to every output, up to 3 times the largest one on 20 e-folds (M6a review)."""
    points = rule(kernel, LOG, 0.25)
    with pytest.raises(ValueError, match="off the grid"):
        FFT(points)


def test_the_fft_rejects_data_whose_sums_off_the_grid_exceed_the_outputs():
    """The core of r / y on r > y grows toward r >> y with y in the terms, and data that fall like r^-3 meet it only
    off the grid: the error of the outputs grows to 5 x 10^4 u, where f = 1 keeps it below 6 u (M6a review)."""
    points = rule(Kernel(Term(lambda y, r: r / y), support="r > y", homogeneous=0), LOG, 0.25)
    fft = FFT(points)
    f = np.ones((LOG.n, 1))
    assert_fft_close(points, f, fft.apply(f))
    with pytest.raises(ValueError, match="for these data"):
        fft.apply(f * (LOG.r[:, None] / LOG.r[0]) ** -3)


WIDE = grids.Log(r0=1e-10, h=0.2, n=500)
DEEP = grids.Log(r0=1e-50, h=1.0, n=231)
PLANNERS = [
    pytest.param("core", marks=pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")),
    "Python",
]


def forms(data: float | None, result: float | None) -> dict[str, Form]:
    """The data and result forms y^power of the given powers."""
    given = {"data": data, "result": result}
    return {name: Form(power(p, at=0)) for name, p in given.items() if p is not None}


@pytest.mark.parametrize("planner", PLANNERS)
@pytest.mark.parametrize("backend", ["fmm", "h2"])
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
def test_outputs_over_hundreds_of_decades_match_the_dense_plan(case, backend, planner, monkeypatch):
    """The factor y of the Abel kernel ranges over up to 108 decades: applied last, it left inf where the outputs near
    1e300 and lost digits where they fall to 1e-300. Factors of 1e-250 to 1e250 keep their own scale: scaled to the
    terms, they left inf, or 0 for the smallest."""
    kernel, grid, options, f = case
    monkeypatch.setattr(stored, "PURE", planner == "Python")
    found, dense = (Conv(kernel, grid, backend=name, eps=1e-10, **options) for name in (backend, "dense"))
    plain = np.abs(vars(dense)["_backend"].matrix) @ np.abs(f)
    want = dense.execute(f)  # mostly corrections on the inverse kernel: an ulp of it exceeds 2e-11 of the plain sums
    assert np.all(np.abs(found.execute(f) - want) <= 2e-11 * plain + 2 * MACHINE * np.abs(want) + TINY)
