"""Later sites (spec Section 9.1): a data point after a kernel point, and a grid end after a kernel point."""

import math
import threading
import time
from fractions import Fraction

import pytest

from openconv.weights import Earlier, Factor, Problem, cache, compute, moments, prefetch, routes, solve
from openconv.weights.routes import CTX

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
    earlier = (Earlier(Factor(-HALF, -big_n), (1,), s_plus(K)),)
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


@pytest.mark.slow
@pytest.mark.parametrize("gap", [32, 64])
def test_data_point_series_matches_abel_plana(gap, monkeypatch):
    """Beyond 31 steps the unbounded sides of a data point take the large-gap series (spec 9.3, M2)."""
    problem = data_point(HALF, gap)
    series = compute(problem)
    monkeypatch.setattr(routes, "SERIES_GAP", math.inf)
    plana = compute(problem)
    assert max(abs(a - b) / abs(b) for a, b in zip(series, plana, strict=True)) < 1e-38


def test_later_site_with_a_principal_value_is_not_implemented():
    earlier = (Earlier(Factor(-HALF, -10), (1, -1), s_plus(K)),)
    with pytest.raises(NotImplementedError):
        compute(Problem(Factor(-1, odd=True), 0, (1, -1), earlier=earlier))


BAD_NODES = {  # an earlier site's node on the data point |xi|^(-1/2) at 0, behind derived problems fast and slow
    "universal": ((Earlier(Factor(-HALF, -3), (1, -1), s_plus(K)),), (), "node 3 of the earlier site at -3"),
    "grid end with an outside point": (
        (Earlier(Factor(0, -3), (1,), range(K)),),
        (Factor(-HALF, -5),),
        "node 3 of the earlier site at -3",
    ),
    "nested later site": (
        (Earlier(Factor(-HALF, -6), (1, -1), s_plus(K)), Earlier(Factor(-HALF, -5 * HALF), (1, -1), s_plus(K))),
        (),
        "node 2 of the earlier site at -5/2",
    ),
}


@pytest.mark.parametrize("name", BAD_NODES)
def test_an_earlier_node_on_an_infinite_factor_is_refused(name):
    """A weight there would be infinite: the problem is refused when it is made, before any route runs."""
    earlier, outside, node = BAD_NODES[name]
    with pytest.raises(ValueError, match=f"{node} lies on the point 0, where a factor has no finite value"):
        Problem(Factor(-HALF), 0, (1, -1), earlier, outside)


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
