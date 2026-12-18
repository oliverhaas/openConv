"""Extra families of the data (spec 9.4): data S (f_0 + R f_1) with R = |r - a|^g log|r - a|^l, summed with mixed
weights, through Conv."""

import itertools

import mpmath as mp
import numpy as np
import pytest

import openconv as oc
from openconv import core
from openconv.kernels import builtin, power
from openconv.weights import mixed

GRID = oc.grids.Uniform(h=0.05, n=21)
FINE = oc.grids.Uniform(h=0.025, n=41)
NODE = float(GRID.r[7])  # 0.35 lies 5.5e-17 off it
EARLY, LATE = float(FINE.r[14]), float(FINE.r[26])  # nodes of FINE at 0.35 and 0.65
P = (0.3, -1.2, 0.8, 2.0, -0.7, 0.4)  # f_0 of degree 5 and f_1 of degree 2: order 6 sums both exactly
Q = (0.5, 0.9, -0.6)
RUNNING = builtin.running_integral()
ABEL = builtin.abel()
RIEMANN = oc.Kernel(oc.Term(1.0, power(-0.5, at=lambda y: y)), support="r < y")
GAUSSIAN = oc.Kernel(oc.Term(lambda y, r: np.exp(-((y - r) ** 2))))


def poly(r, c):
    """By Horner's rule, which in mpf arithmetic takes a third of the time of the powers."""
    out = 0
    for a in reversed(c):
        out = out * r + a
    return out


def family(r, g, a, logs=0):
    """R at an mpf r: infinite on its point for g <= 0, and 0 there for g > 0, whose power cancels the log."""
    d = abs(r - a)
    if d == 0:
        return mp.inf if g <= 0 else mp.mpf(0)
    return d**g * mp.log(d) ** logs


def data(*families):
    """f_0 + R f_1 for each family (g, a) or (g, a, logs), at an mpf r."""
    return lambda r: poly(r, P) + sum(family(r, *f) * poly(r, Q) for f in families)


def declared(g, a, logs=0):
    return power(g, at=a, logs=logs)


def samples(f, grid):
    """f on the nodes at 30 digits, rounded to floats: inf where f is infinite."""
    with mp.workdps(30):
        values = [f(mp.mpf(float(x))) for x in grid.r]
    return np.array([float(v) if mp.isfinite(v) else np.inf for v in values])


def quad(integrand, lo, hi, breaks):
    """The integral at 30 digits, split at the breaks: tanh-sinh nodes that round onto a singular end add nothing."""
    if lo >= hi:
        return 0.0

    def finite(r):
        v = integrand(r)
        return v if mp.isfinite(v) else mp.mpf(0)

    with mp.workdps(30):
        return float(mp.quad(finite, sorted({lo, hi, *(b for b in breaks if lo < b < hi)})))


def running(f, ys, breaks):
    """The integrals from 0 to the outputs, summed piece by piece between them: a piece away from the breaks converges
    at once, where an integral from 0 to each output would start over at each break (9 times the time)."""
    ends = sorted({mp.mpf(0), *(max(0, min(y, 1)) for y in ys)})
    pieces = (mp.mpf(quad(f, lo, hi, breaks)) for lo, hi in itertools.pairwise(ends))
    at = dict(zip(ends, itertools.accumulate(pieces, initial=mp.mpf(0)), strict=True))
    return [float(at[max(0, min(y, 1))]) for y in ys]


def abel(f, y, breaks, hi=1.0):
    return quad(lambda r: 2 * r * f(r) / mp.sqrt(r * r - y * y), y, hi, breaks)


def riemann(f, y, breaks):
    return quad(lambda r: f(r) / mp.sqrt(y - r), 0.0, min(y, 1.0), breaks)


def each(exact):
    """The exact transform at one output, taken at each output in turn."""
    return lambda f, ys, breaks: [exact(f, y, breaks) for y in ys]


def error(conv, x, f, exact, families):
    """The largest error of the plan on the samples x of f, against the exact transform at the outputs, each as an mpf:
    a float y * y would round, and r * r - y * y turn negative near r = y."""
    want = exact(f, [mp.mpf(float(y)) for y in conv.y], [fam[1] for fam in families])
    return max(abs(got - w) for got, w in zip(conv.execute(x), want, strict=True))


@pytest.mark.parametrize(
    ("families", "grid", "bound"),
    [
        ([(0.5, 0.33)], GRID, 1e-13),
        ([(0.5, NODE)], GRID, 1e-13),
        ([(-0.5, NODE)], GRID, 1e-13),
        ([(-0.5, 0.33)], GRID, 1e-13),
        ([(0.5, 0.33, 1)], FINE, 1e-13),  # its log rows take more nodes than GRID has
        ([(0.5, 0.0, 1)], FINE, 1e-8),  # weights up to 5e8 near an end: rounding up to 4e-9, below the warning
        ([(0.5, 0.12, 1)], FINE, 1e-8),
        ([(0.5, 1.0, 1)], FINE, 1e-8),
        ([(0.5, -0.5)], GRID, 1e-13),
        ([(0.5, -0.02)], GRID, 1e-13),
        ([(0.5, 1.3)], GRID, 1e-13),
        ([(0.5, 0.0)], GRID, 1e-13),
        ([(0.5, 1.0)], GRID, 1e-13),
        ([(0.5, 0.33), (-0.5, 0.71)], GRID, 1e-12),
        ([(0.5, 0.33), (0.5, LATE)], FINE, 1e-12),
        ([(-0.5, EARLY), (-0.5, LATE)], FINE, 1e-12),
        ([(0.5, 0.33), (1.5, 0.33)], GRID, 1e-12),
    ],
    ids=[
        "between-nodes",
        "on-a-node",
        "infinite-on-a-node",
        "infinite-between-nodes",
        "with-a-log",
        "with-a-log-at-the-start",
        "with-a-log-near-the-start",
        "with-a-log-at-the-end",
        "behind-the-start",
        "just-behind-the-start",
        "past-the-end",
        "at-the-start",
        "at-the-end",
        "two-points",
        "a-later-one-on-a-node",
        "two-infinite-on-nodes",
        "two-exponents-at-one-point",
    ],
)
def test_order_6_sums_data_with_families_exactly(families, grid, bound):
    """Data f_0 + R f_1 with f_0 of degree 5 and f_1 of degree 2 are exact at order 6 to the rounding, wherever the
    families lie, but x^(1/2) log x near a grid end takes weights whose rounding costs up to 4e-9 (spec 9.4)."""
    f = data(*families)
    conv = oc.Conv(RUNNING, grid, data=oc.Form(extra=[declared(*fam) for fam in families]))
    assert error(conv, samples(f, grid), f, running, families) < bound  # the plain rule misses by 1e-4 or more


@pytest.mark.parametrize(
    ("grid", "fam", "node"),
    [(FINE, (0.5, float(FINE.r[14]), 1), 14), (GRID, (0.1, 0.35), None)],
    ids=["nan-for-zero-times-a-log", "point-snapped-onto-a-node"],
)
def test_samples_on_a_family_that_is_off_zero_there_are_not_read(grid, fam, node):
    """The plan reads a sample on a family only where the family is 0 in floats. It skips a nan for 0 times a log, and
    the 0.023 q that a point 5.5e-17 off the node leaves there, so the sums stay exact."""
    f = data(fam)
    x = samples(f, grid)
    if node is not None:
        x[node] = np.nan
    conv = oc.Conv(RUNNING, grid, data=oc.Form(extra=[declared(*fam)]))
    assert error(conv, x, f, running, [fam]) < 1e-12


@pytest.mark.parametrize(
    ("kernel", "gamma", "order", "parity"),
    [(RUNNING, 6, 6, None), (RUNNING, 0.5, 0, None), (GAUSSIAN, 6, 6, "even")],
    ids=["exponent-of-the-order", "order-0", "full-line"],
)
def test_a_nan_on_a_log_family_that_mixes_no_rows_names_its_node(kernel, gamma, order, parity):
    """Such a family is 0 on its node, where the plan reads the sample: the 0 log 0 = nan of numpy there would make every
    output nan."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 1 + np.abs(GRID.r - NODE) ** gamma * np.log(np.abs(GRID.r - NODE))
    conv = oc.Conv(kernel, GRID, order=order, parity=parity, data=oc.Form(extra=[power(gamma, at=NODE, logs=1)]))
    with pytest.raises(ValueError, match=r"the sample at r = 0\.35 is nan: it lies on an extra family of the data"):
        conv.execute(x)


def test_a_nan_in_a_later_column_of_two_dimensional_samples_is_named():
    """Samples of shape (n, m) take one message for the node: it names the first sample there that is not finite."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 1 + np.abs(GRID.r - NODE) ** 6 * np.log(np.abs(GRID.r - NODE))
    conv = oc.Conv(RUNNING, GRID, data=oc.Form(extra=[power(6, at=NODE, logs=1)]))
    two = np.stack([np.where(np.isnan(x), 1.0, x), x], axis=1)
    with pytest.raises(ValueError, match=r"the sample at r = 0\.35 is nan"):
        conv.execute(two)


def test_a_nan_on_a_log_family_that_mixes_no_rows_is_not_read_on_a_void_node():
    """An infinite family at the same point leaves the node void: the plan reads no sample there, so the nan of 0 log 0
    is no error, and the outputs are those of the plan without the log family."""
    d = np.abs(GRID.r - NODE)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 1 + d**-0.5 + d**6 * np.log(d)
    plans = [
        oc.Conv(RUNNING, GRID, order=6, data=oc.Form(extra=[power(-0.5, at=NODE), *log]))
        for log in ([power(6, at=NODE, logs=1)], [])
    ]
    with_log, without = (conv.execute(x) for conv in plans)
    assert np.all(np.isfinite(with_log))
    np.testing.assert_allclose(with_log, without, rtol=1e-14, atol=0)


def test_execute_leaves_the_callers_samples_alone():
    x = samples(data((-0.5, NODE)), GRID)
    oc.Conv(RUNNING, GRID, data=oc.Form(extra=[power(-0.5, at=NODE)])).execute(x)
    assert np.isinf(x[7])


def test_the_site_on_a_family_it_cannot_read_keeps_the_error_of_the_plain_rule():
    """The output on an infinite family has its site on a node whose sample the plan skips: two more nodes keep the
    error on data without the family within twice that of the plan without it."""
    x = (FINE.r - 0.5) ** 3
    exact = -(0.5**4) / 4  # int_0^0.5 (r - 0.5)^3 dr
    plans = (
        oc.Conv(RUNNING, FINE, order=3, data=oc.Form(extra=[power(-0.5, at=0.5)])),
        oc.Conv(RUNNING, FINE, order=3),
    )
    with_family, plain = (abs(c.execute(x)[20] - exact) for c in plans)
    assert with_family < 2 * plain


def test_an_absorber_without_room_names_the_nodes_of_the_narrowest_width_short_of_them(monkeypatch):
    """At order 6 the absorber at the grid start takes 12 conditions: 18 nodes at the measured width, 12 at the one
    below. 12 fit, but there the system is singular (patched to be), so the message names the 18 (M5b)."""
    monkeypatch.setattr(mixed, "stored_singular", lambda *_args, **_kwargs: True)
    with pytest.raises(ValueError, match=r"whose weights need 18 nodes, but the grid has 12 free ones: a lower order"):
        oc.Conv(RUNNING, oc.grids.Uniform(h=0.05, n=12), order=6, data=oc.Form(extra=[power(0.5, at=0.0)]))


def test_an_absorber_whose_mixed_weights_are_singular_names_itself_and_the_remedies():
    """At order 18 on 81 nodes, the mixed weights of x^(1/2) log x at the grid start amplify the rounding 1.6e41 times,
    while order 16 or 161 nodes plan."""
    data = oc.Form(extra=[power(0.5, at=0.0, logs=1)])
    with pytest.raises(ValueError, match=r"the absorber at r = 0 \(y = .*\) finds no regular stencil: a lower order"):
        oc.Conv(RUNNING, oc.grids.Uniform(h=2.5 / 80, n=81), order=18, data=data)


def test_an_absorber_between_two_nodes_without_room_names_the_nodes_it_needs():
    """The absorber of a family between two nodes takes the nearest free nodes on both sides: at order 8 it needs 14,
    but the grid has 11."""
    data = oc.Form(extra=[power(2, at=0.45, logs=1)])
    with pytest.raises(ValueError, match=r"whose weights need 14 nodes, but the grid has 11 free ones"):
        oc.Conv(GAUSSIAN, oc.grids.Uniform(h=0.1, n=11), order=8, data=data)


@pytest.mark.parametrize(
    ("kernel", "more"),
    [(RUNNING, 29), (GAUSSIAN, 30)],
    ids=["a-set-per-absorber", "one-set-for-all"],
)
def test_mixed_weights_that_lose_digits_to_the_samples_warn_once(kernel, more):
    """At order 12 on 31 nodes the absorbers of a family at the grid start take weights near 1e11 at each output, and
    one warning names the largest and counts the others, also those with the same weights."""
    grid = oc.grids.Uniform(h=1 / 30, n=31)
    with pytest.warns(UserWarning, match=r"absorber at r = 0 \(y = .*\)") as caught:
        oc.Conv(kernel, grid, order=12, data=oc.Form(extra=[power(0.5, at=0.0)]))
    assert len(caught) == 1
    assert f"those of {more} more absorbers" in str(caught[0].message)


@pytest.mark.parametrize("alpha", [5, 30], ids=["weights-past-the-guard", "weights-past-singular"])
def test_mixed_weights_as_large_as_the_moments_they_match_neither_warn_nor_refuse(alpha):
    """A held far point (r + 40)^alpha scales the mixed weights at 0 with the moments they match, to 3e17 and 5e89
    here: about 5e4 times those, they keep their digits."""
    f = data((0.5, 0.0))
    conv = oc.Conv(oc.Kernel(oc.Term(1.0, power(alpha, at=-40.0))), GRID, data=oc.Form(extra=[declared(0.5, 0.0)]))
    exact = quad(lambda r: (r + 40) ** alpha * f(r), 0.0, 1.0, [0.0])
    assert np.abs(conv.execute(samples(f, GRID)) - exact).max() < 1e-12 * exact


@pytest.mark.slow
@pytest.mark.parametrize(
    ("kernel", "exact", "fam", "options"),
    [
        (ABEL, each(abel), (0.5, 0.0), {}),
        (ABEL, each(abel), (0.5, 0.0), {"output_shift": 0.5}),
        (ABEL, each(abel), (0.5, 0.33), {}),
        (RIEMANN, each(riemann), (0.5, 0.4), {"output_shift": 0.5}),
        (RIEMANN, each(riemann), (0.5, float(GRID.r[10])), {}),  # its 1/2 cancels the kernel's -1/2 at y = 0.5
    ],
    ids=["abel-at-zero", "abel-at-zero-shifted", "abel-between-nodes", "riemann-between-nodes", "riemann-on-y"],
)
def test_singular_kernels_sum_data_with_families_exactly(kernel, exact, fam, options):
    """Families where the kernel's points meet, and between nodes, where its sites take them as earlier ones."""
    f = data(fam)
    conv = oc.Conv(kernel, GRID, data=oc.Form(extra=[declared(*fam)]), **options)
    assert error(conv, samples(f, GRID), f, exact, [fam]) < 1e-12


@pytest.mark.parametrize("a", [0.02, 0.3], ids=["inside", "past-the-end"])
def test_abel_sums_data_with_a_family_where_every_kernel_point_holds_an_axis_shape(a):
    """On a Log grid at h = 1/16 every kernel point holds its whole factor, and earlier sites hold the same (M9e)."""
    grid = oc.grids.Log(r0=1e-3, h=1 / 16, n=60)
    f, b = data((-0.5, a)), float(grid.r[-1])
    conv = oc.Conv(ABEL, grid, output_shift=0.5, data=oc.Form(extra=[declared(-0.5, a)]))
    got = conv.execute(samples(f, grid))[::10]
    want = [abel(f, mp.mpf(float(y)), [a], b) for y in conv.y[::10]]
    assert np.max(np.abs(got - want)) < 1e-10


LOG = oc.grids.Log(r0=1e-3, h=1 / 16, n=60)


@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("python", [False, True], ids=["planned", "python"])
@pytest.mark.parametrize(
    ("grid", "shift", "k"),
    [(LOG, 0.0, 5), (LOG, 0.0, 30), (LOG, 0.5, 3), (oc.grids.DoubleExp(r0=0.05, h=1 / 16, n=60), 0.0, 30)],
    ids=["log-node", "log-late-node", "log-output", "doubleexp-node"],
)
def test_abel_sums_data_with_a_family_at_a_kernel_point_below_the_axis_limit(monkeypatch, grid, shift, k, python):
    """A family where an output's kernel point meets it keeps that point plain, as declared data there does (M9e)."""
    if python:
        monkeypatch.setattr(core, "reason", lambda *_, **__: "forced")
    a = float(grid.map.phi(np.array(grid.t0 + (k + shift) * grid.h)))
    f, b = data((0.5, a)), float(grid.r[-1])
    conv = oc.Conv(ABEL, grid, output_shift=shift, data=oc.Form(extra=[declared(0.5, a)]))
    got = conv.execute(samples(f, grid))[::5]
    want = np.array([abel(f, mp.mpf(float(y)), [a], b) for y in conv.y[::5]])
    assert np.max(np.abs(got / want - 1)) < 1e-9
