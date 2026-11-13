"""Later sites (spec Section 9.1): a data point after a kernel point, and a grid end after a kernel point."""

import hashlib
import math
import threading
import time
from fractions import Fraction

import pytest

from openconv.weights import Earlier, Factor, Problem, cache, compute, kinds, moments, prefetch, routes, solve
from openconv.weights.routes import COUNT, CTX, num, value

HALF = Fraction(1, 2)
K = 6


def s_plus(k):
    return list(range(-((k - 1) // 2), k // 2 + 1))


def order(coarse, fine):
    return math.log2(coarse / fine)


def y_stencil(gap, beta):
    """S+ around y; for beta < 0 a node on the data point gives way to the next node out."""
    st = s_plus(K)
    return sorted({*st} - {gap} | {st[0] - 1}) if beta < 0 and gap in st else st


def data_point(beta, gap):
    """The data point |xi|^beta, gap steps right of the kernel point |xi|^(-1/2), both on nodes."""
    return Problem(Factor(beta), 0, (1, -1), earlier=(Earlier(Factor(-HALF, -gap), (1, -1), y_stencil(gap, beta)),))


def riesz_data_error(beta, gap, h):
    """int |y - r|^(-1/2) |r - c|^beta e^(-r^2) dr with c = 1/2 and y = c - gap h: relative error of the rule."""
    c = CTX.mpf(1) / 2
    y = c - gap * h
    power = CTX.mpf(beta) + HALF  # the rule sums in xi = (r - c) / h

    def u(x):
        return CTX.exp(-((c + x * h) ** 2))

    span = int(12 / h)
    t = CTX.fsum(
        abs(x) ** CTX.mpf(beta) * u(x) / CTX.sqrt(abs(x + gap)) for x in range(-span, span) if x not in (0, -gap)
    )
    sty = y_stencil(gap, beta)
    dy = solve(moments(Problem(Factor(-HALF))), sty, 0)
    dc = solve(moments(data_point(beta, gap)), s_plus(K), 0)
    corrections = CTX.fsum(d * abs(j - gap) ** CTX.mpf(beta) * u(j - gap) for d, j in zip(dy, sty, strict=True))
    corrections += CTX.fsum(d * u(j) for d, j in zip(dc, s_plus(K), strict=True))
    rule = h**power * (t + corrections)
    exact = CTX.quad(
        lambda r: abs(y - r) ** -HALF * abs(r - c) ** CTX.mpf(beta) * CTX.exp(-(r**2)),
        [-CTX.inf, y, c, CTX.inf],
    )
    return abs(rule / exact - 1)


@pytest.mark.parametrize("beta", [HALF, -HALF])
def test_data_point_reaches_the_order_of_the_kernel_point(beta):
    prefetch([data_point(beta, 6), data_point(beta, 12)])
    errors = [riesz_data_error(beta, gap, CTX.mpf(1) / steps) for gap, steps in ((6, 64), (12, 128))]
    assert order(*errors) >= K + HALF - 0.3


def abel_far_end(n, steps, *, outside_in_u):
    """The rule and the exact value of int_y^1 r (r^2 - y^2)^(-1/2) e^(-r) dr on the nodes r = i h, y = n h.

    The end's problem holds y's factor and either leaves the outside points in u (spec 9.1) or holds them too.
    """
    h, big_n = CTX.mpf(1) / steps, steps - n

    def w(x):  # the kernel in y's frame, xi = (r - y) / h > 0, over h
        return (x + n) / CTX.sqrt(x * (x + 2 * n))

    def f(x):
        return CTX.exp(-(n + x) * h)

    lin = Problem(Factor(-HALF), 0, (1,), outside=(Factor(1, -n), Factor(-HALF, -2 * n)))
    end_stencil = list(range(1 - K, 1))
    earlier = (Earlier(Factor(-HALF, -big_n), (1,), s_plus(K), outside=[f.moved(big_n) for f in lin.outside]),)
    t = CTX.fsum(w(x) * f(x) for x in range(1, big_n))
    t += CTX.fsum(d * f(j) for d, j in zip(solve(moments(lin), s_plus(K), 0), s_plus(K), strict=True))
    if outside_in_u:
        end = Problem(Factor(0), 0, (-1,), earlier=earlier)
        de = solve(moments(end), end_stencil, 0)
        t += CTX.fsum(
            d * w(big_n + j) * CTX.sqrt(big_n + j) * f(big_n + j) for d, j in zip(de, end_stencil, strict=True)
        )
    else:
        end = Problem(
            Factor(0),
            0,
            (-1,),
            earlier=earlier,
            outside=(Factor(1, -big_n - n), Factor(-HALF, -big_n - 2 * n)),
        )
        de = solve(moments(end), end_stencil, 0)
        t += CTX.fsum(d * f(big_n + j) for d, j in zip(de, end_stencil, strict=True))
    y = n * h
    exact = CTX.quad(lambda s: 2 * (y + s**2) * (2 * y + s**2) ** -HALF * CTX.exp(-y - s**2), [0, CTX.sqrt(1 - y)])
    return h * t, exact


def test_abel_far_end_leaves_the_outside_point_in_u():
    """The far end of Abel's kernel on a Uniform grid, N steps from y and N + 2n from -y (spec 9.1, M2)."""
    runs = {u: [abel_far_end(n, steps, outside_in_u=u) for n, steps in ((8, 32), (16, 64))] for u in (True, False)}
    errors = [abs(rule / exact - 1) for rule, exact in runs[True]]
    assert order(*errors) >= K + HALF - 0.3
    change = [abs(a[0] - b[0]) / b[1] for a, b in zip(runs[True], runs[False], strict=True)]
    assert order(*change) >= K + 1 - 0.3


def test_an_earlier_site_with_its_own_problem_gives_the_moments_of_the_rebuilt_one():
    """The far end of abel_far_end, its earlier site stored (spec 9.4): the later route agrees with the grid end's
    below the order of the earlier site, where its weights are exact."""
    n, big_n = 8, Fraction(24)
    lin = Problem(Factor(-HALF), 0, (1,), outside=(Factor(1, -n), Factor(-HALF, -2 * n)))
    rebuilt = Earlier(Factor(-HALF, -big_n), (1,), s_plus(K), outside=[f.moved(big_n) for f in lin.outside])
    stored = Earlier.of(lin, -big_n, s_plus(K), K)
    outside = [f.moved(big_n) for f in lin.outside]
    plain, kept = (Problem(Factor(0), 0, (-1,), earlier=(e,), outside=outside) for e in (rebuilt, stored))
    assert (plain.kind, kept.kind) == ("boundary", "later")
    a, b = compute(plain)[:K], compute(kept)[:K]
    assert max(abs(x - y) for x, y in zip(a, b, strict=True)) < 1e-30 * max(abs(x) for x in a)


@pytest.mark.slow
@pytest.mark.parametrize("gap", [32, 64])
def test_data_point_series_matches_abel_plana(gap, monkeypatch):
    """Beyond 31 steps the unbounded sides of a data point take the large-gap series (spec 9.3, M2)."""
    problem = data_point(HALF, gap)
    series = compute(problem)
    monkeypatch.setattr(routes, "SERIES_GAP", math.inf)
    plana = compute(problem)
    assert max(abs(a - b) / abs(b) for a, b in zip(series, plana, strict=True)) < 1e-38


def principal_value(gap):
    """The principal value 1 / (r - c) at a later site, gap steps right of the kernel point |xi|^(-1/2)."""
    return Problem(
        Factor(-1, odd=True),
        0,
        (1, -1),
        earlier=(Earlier(Factor(-HALF, -gap), (1, -1), y_stencil(gap, -1)),),
    )


def hilbert_data_error(gap, h):
    """PV int |y - r|^(-1/2) e^(-r^2) / (r - c) dr with c = 1/2 and y = c - gap h: relative error of the rule."""
    c = CTX.mpf(1) / 2
    y = c - gap * h

    def u(x):
        return CTX.exp(-((c + x * h) ** 2))

    def g(r):
        return abs(y - r) ** -HALF * CTX.exp(-(r**2))

    span = int(12 / h)
    t = CTX.fsum(u(x) / x / CTX.sqrt(abs(x + gap)) for x in range(-span, span) if x not in (0, -gap))
    sty = y_stencil(gap, -1)
    dy = solve(moments(Problem(Factor(-HALF))), sty, 0)
    dc = solve(moments(principal_value(gap)), s_plus(K), 0)
    corrections = CTX.fsum(d * u(j - gap) / (j - gap) for d, j in zip(dy, sty, strict=True))
    corrections += CTX.fsum(d * u(j) for d, j in zip(dc, s_plus(K), strict=True))
    rule = h**-HALF * (t + corrections)
    d = (c - y) / 2  # the principal value pairs r = c - s and c + s
    exact = CTX.quad(lambda r: g(r) / (r - c), [-CTX.inf, y, c - d]) + CTX.quad(
        lambda r: g(r) / (r - c),
        [c + d, CTX.inf],
    )
    exact += CTX.quad(lambda s: (g(c + s) - g(c - s)) / s, [0, d])
    return abs(rule / exact - 1)


def test_later_principal_value_reaches_its_order():
    """A principal value after a kernel point, its finite parts from both sides adding up: order k + 1 + alpha = k."""
    prefetch([principal_value(6), principal_value(12)])
    errors = [hilbert_data_error(gap, CTX.mpf(1) / steps) for gap, steps in ((6, 64), (12, 128))]
    assert order(*errors) >= K - 0.3


def log_point(gap, logs=1):
    """The data point log|xi|, or 1 for logs=0, gap steps right of the kernel point |xi|^(-1/2)."""
    return Problem(
        Factor(0, logs=logs),
        0,
        (1, -1),
        earlier=(Earlier(Factor(-HALF, -gap), (1, -1), y_stencil(gap, -1)),),
    )


def log_data_error(gap, h):
    """int |y - r|^(-1/2) log|r - c| e^(-r^2) dr with c = 1/2 and y = c - gap h: relative error of the rule.

    In steps from c, log|r - c| = log|xi| + log h: the site at c takes the weights of both parts.
    """
    c = CTX.mpf(1) / 2
    y = c - gap * h
    lh = CTX.log(h)

    def u(x):
        return CTX.exp(-((c + x * h) ** 2))

    span = int(12 / h)
    t = CTX.fsum(
        (CTX.log(abs(x)) + lh) * u(x) / CTX.sqrt(abs(x + gap)) for x in range(-span, span) if x not in (0, -gap)
    )
    sty = y_stencil(gap, -1)
    dy = solve(moments(Problem(Factor(-HALF))), sty, 0)
    d1, d0 = (solve(moments(log_point(gap, logs)), s_plus(K), 0) for logs in (1, 0))
    corrections = CTX.fsum(d * (CTX.log(abs(j - gap)) + lh) * u(j - gap) for d, j in zip(dy, sty, strict=True))
    corrections += CTX.fsum((a + lh * b) * u(j) for a, b, j in zip(d1, d0, s_plus(K), strict=True))
    rule = h**HALF * (t + corrections)
    exact = CTX.quad(lambda r: abs(y - r) ** -HALF * CTX.log(abs(r - c)) * CTX.exp(-(r**2)), [-CTX.inf, y, c, CTX.inf])
    return abs(rule / exact - 1)


def test_log_data_point_reaches_the_order_of_the_kernel_point():
    """The log's own term h^(k + 1) log h fades slowly (orders 5.2, 6.1, 6.3 from 32 steps): the test starts at 128."""
    prefetch([log_point(gap, logs) for gap in (12, 24) for logs in (1, 0)])
    errors = [log_data_error(gap, CTX.mpf(1) / steps) for gap, steps in ((12, 128), (24, 256))]
    assert order(*errors) >= K + HALF - 0.3


BAD_NODES = {  # an earlier site's node on the data point |xi|^(-1/2) at 0, behind derived problems fast and slow
    "universal": (
        (Earlier(Factor(-HALF, -3), (1, -1), s_plus(K)),),
        (),
        "node 3 of the earlier site at -3 lies on the point 0",
    ),
    "grid end with an outside point": (
        (Earlier(Factor(0, -3), (1,), range(K), outside=(Factor(-HALF, -5),)),),
        (Factor(-HALF, -5),),
        "node 3 of the earlier site at -3 lies on the point 0",
    ),
    "nested later site": (
        (Earlier(Factor(-HALF, -6), (1, -1), s_plus(K)), Earlier(Factor(-HALF, -5 * HALF), (1, -1), s_plus(K))),
        (),
        "node 2 of the earlier site at -5/2 lies on the point 0",
    ),
    "outside point the earlier site leaves in u": (
        (Earlier(Factor(0, -3), (1,), range(1 - K, 1)),),
        (Factor(-HALF, -5),),
        "node -2 of the earlier site at -3 lies on the point -5",
    ),
}


@pytest.mark.parametrize("name", BAD_NODES)
def test_an_earlier_node_on_an_infinite_factor_is_refused(name):
    """A weight there would be infinite: the problem is refused when it is made, before any route runs."""
    earlier, outside, node = BAD_NODES[name]
    with pytest.raises(ValueError, match=f"{node}, where a factor has no finite value"):
        Problem(Factor(-HALF), 0, (1, -1), earlier, outside)


def two_ends(lo, hi, w, w_lo, length):
    """The rule on the nodes 0, ..., length with the problem lo at 0 and hi at length, for f = (1 + r / length)^(K - 2),
    and the exact integral of w f. The end at 0 leaves w / w_lo in u; the end at length holds all of w."""

    def f(x):
        return (1 + CTX.mpf(x) / length) ** (K - 2)

    d0, d1 = solve(moments(lo), range(K), 0), solve(moments(hi), range(1 - K, 1), 0)
    rule = CTX.fsum(w(x) * f(x) for x in range(1, length))
    rule += CTX.fsum(d * w(j) / w_lo(j) * f(j) for d, j in zip(d0, range(K), strict=True))
    rule += CTX.fsum(d * f(length + j) for d, j in zip(d1, range(1 - K, 1), strict=True))
    mid = w(CTX.mpf(length) / 2)  # mpmath's quad stops at an absolute error of eps, so it integrates w / w(mid)
    return rule, mid * CTX.quad(lambda x: w(x) / mid * f(x), [0, length])


def guarded(case, far=None):
    """Range ends at 0 and 8 that hold the points beyond them (spec 9.1). "both": p = -1/2 and q = 17/2, the end at 0
    first, leaving q in u; "right": q or far alone, the end at 8 first, then the end at 0 holds it too."""
    length, p, q = 8, Factor(-HALF, -HALF), far or Factor(-HALF, 17 * HALF)
    shift = Fraction(length)
    if case == "both":
        q = Factor(1, q.at)  # in u at the end at 0: (q - r) f is a polynomial there
        lo = Problem(Factor(0), 0, (1,), outside=(p,))
        first = Earlier(Factor(0, -length), (1,), range(K), outside=(p.moved(shift),))
        hi = Problem(Factor(0), 0, (-1,), earlier=(first,), outside=(p.moved(shift), q.moved(shift)))
        return lo, hi, (p, q), (p,), length
    hi = Problem(Factor(0), 0, (-1,), outside=(q.moved(shift),))
    first = Earlier(Factor(0, length), (-1,), range(1 - K, 1), outside=(q,))
    return Problem(Factor(0), 0, (1,), earlier=(first,), outside=(q,)), hi, (q,), (q,), length


@pytest.mark.parametrize("case", ["both", "right"])
def test_range_ends_that_hold_the_points_beyond_them_are_exact_for_polynomials(case):
    lo, hi, points, held, length = guarded(case)
    rule, exact = two_ends(lo, hi, lambda x: value(points, CTX.mpf(x)), lambda x: value(held, CTX.mpf(x)), length)
    assert abs(rule / exact - 1) < 1e-30


@pytest.mark.parametrize("alpha", [-60, -100])
def test_range_ends_hold_a_pair_with_a_large_exponent_beyond_them(alpha):
    """The right case of guarded with a pair 40 steps past the end at 8 and a step off the axis."""
    lo, hi, points, held, length = guarded("right", Factor(alpha, 48, lift=1))
    rule, exact = two_ends(lo, hi, lambda x: value(points, CTX.mpf(x)), lambda x: value(held, CTX.mpf(x)), length)
    assert abs(rule / exact - 1) < 1e-30


@pytest.mark.parametrize("busy", ["moments", "solve"])
def test_another_thread_leaves_a_later_site_its_digits(tmp_path, monkeypatch, busy):
    """The later site raises the precision (spec 9.2); a thread computing moments or solving for weights meanwhile
    must not lower it. Each computation starts after a pause, in the midst of the other thread's work."""
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    problem = data_point(HALF, 30)
    alone = compute(problem)
    near = moments(Problem(Factor(-HALF), HALF))
    stop = threading.Event()

    def churn():
        i = 0
        while not stop.is_set():
            i += 1
            if busy == "moments":
                moments(Problem(Factor(-HALF), Fraction(i, 2**20)))
            else:
                solve(near, range(-9, 10), HALF)  # wide, so that a solve is in flight when the site starts

    thread = threading.Thread(target=churn)
    thread.start()
    together = []
    try:
        for _ in range(3):
            time.sleep(0.02)
            together.append(compute(problem))
    finally:
        stop.set()
        thread.join()
    assert together == [alone] * 3


F = Fraction
GOLDEN = {
    "shifted": (
        lambda: routes.shifted([(-1) ** i * num(F(1, i + 1)) for i in range(COUNT)], F(-250, 3)),
        "6940458b8a3a1a72",
    ),
    "beta": (
        lambda: kinds.integral([Factor(-HALF, F(-40)), Factor(F(-1, 3), F(0), odd=True)], F(-40), F(0)),
        "9acb38443d2c5e47",
    ),
    "head": (
        lambda: kinds.integral([Factor(-HALF, F(-40), logs=1), Factor(HALF, F(0))], F(-40), F(0)),
        "5dce6dee85d6be59",
    ),
    "correction": (
        lambda: kinds.correction(
            Problem(Factor(HALF), F(1, 3), (1, -1), earlier=(Earlier(Factor(-HALF, F(-40)), (1, -1), s_plus(6)),)),
            0,
        ),
        "7f92541b8d8bcb42",
    ),
    "expansion": (
        lambda: routes.expansion(Factor(F(-1, 3), logs=1, unit=F(7, 2)), num(F(7, 2)), 8),
        "dff1fe8df1fd6bd9",
    ),
}


@pytest.mark.parametrize("name", GOLDEN)
def test_the_mpmath_sums_of_later_problems_keep_their_bits(name):
    """Pure mode and the shipped archive take these sums in mpmath, with the bits of 7b22674."""
    found, want = GOLDEN[name]
    with routes.reference(), CTX.workprec(359):
        bits = repr([CTX.mpf(x)._mpf_ for x in found()])
    assert hashlib.sha256(bits.encode()).hexdigest()[:16] == want
