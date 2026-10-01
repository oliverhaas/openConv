"""The regularized moments of a local problem by its kind (spec Sections 4.1, 9.1 and 9.2)."""

import math
from fractions import Fraction
from itertools import pairwise

from openconv.weights.problem import Factor, Problem, merge
from openconv.weights.routes import COUNT, CTX, LOCK, Mp, extra_digits, first_node, num, side, value
from openconv.weights.solve import solve


def compute(problem: Problem) -> list[Mp]:
    """Z_m, m < COUNT, uncached, at the context's precision."""
    with LOCK:
        if problem.kind == "boundary":
            return boundary(problem)
        if problem.kind == "later":
            with CTX.extradps(extra_digits(max(abs(e.factor.at) for e in problem.earlier))):
                z = later(problem)
            return [+x for x in z]
        parts = [
            side(Fraction(0), s, first_node(problem.theta, s), problem.factor, problem.outside) for s in problem.sides
        ]
        return [CTX.fsum(p[m] for p in parts) for m in range(COUNT)]


def boundary(problem: Problem) -> list[Mp]:
    """A grid end after earlier sites: minus the moments of the complement, less the end's node (spec 9.1)."""
    product = merge(tuple(e.factor for e in problem.earlier))
    s = -problem.sides[0]
    z = [-t for t in side(Fraction(0), s, first_node(problem.theta, s), Factor(0), product)]
    if problem.theta == 0:
        z[0] -= value(product, CTX.zero)
    return z


def later(problem: Problem) -> list[Mp]:
    """A later site: sums between the sites less the integrals, the sides beyond, and the earlier sites' weights."""
    sites = {Fraction(0): problem.factor} | {e.factor.at: e.factor for e in problem.earlier}
    factors = [f for f in (*sites.values(), *problem.outside) if not f.trivial]
    points = sorted(sites)
    parts = [correction(problem, idx) for idx in range(len(problem.earlier))]  # first, as they refuse bad nodes
    parts += [segment(factors, b0, b1, problem.theta) for b0, b1 in pairwise(points)]
    for o, s, bound in zip((points[0], points[-1]), (-1, 1), problem.range, strict=True):
        if math.isinf(bound):
            others = [f for f in factors if f.at != o]
            parts.append(side(o, s, first_node((problem.theta - o) % 1, s), sites[o], others))
    return [CTX.fsum(p[m] for p in parts) for m in range(COUNT)]


def powers(total: list[Mp], w: Mp, x: Mp) -> None:
    """Adds w x^m to total[m]."""
    for m in range(COUNT):
        total[m] += w
        w *= x


def segment(factors: list[Factor], b0: Fraction, b1: Fraction, theta: Fraction) -> list[Mp]:
    """Sum over the nodes strictly between two sites of W xi^m, less the integral between them."""
    total = [CTX.zero] * COUNT
    for j in range(math.floor(b0 - theta) + 1, math.ceil(b1 - theta)):
        x = num(j + theta)
        powers(total, value(factors, x), x)
    return [t - i for t, i in zip(total, integral(factors, b0, b1), strict=True)]


def integral(factors: list[Factor], b0: Fraction, b1: Fraction) -> list[Mp]:
    """int_b0^b1 W xi^m: Beta functions if only the ends hold factors, without logs or principal values, else
    tanh-sinh from each end to the middle."""
    ends = [next((f for f in factors if f.at == b), Factor(0, b)) for b in (b0, b1)]
    if all(f.at in (b0, b1) for f in factors) and not any(f.logs or f.alpha == -1 for f in ends):
        a0, a1 = num(ends[0].alpha), num(ends[1].alpha)
        ln, o = num(b1 - b0), num(b0)
        c = (-1 if ends[1].odd else 1) * ln ** (a0 + a1 + 1)
        beta = [CTX.beta(a0 + i + 1, a1 + 1) * ln**i for i in range(COUNT)]
        return [c * CTX.fsum(math.comb(m, i) * o ** (m - i) * beta[i] for i in range(m + 1)) for m in range(COUNT)]
    halves = [half(factors, end, s, (b1 - b0) / 2) for end, s in zip(ends, (1, -1), strict=True)]
    return [a + b for a, b in zip(*halves, strict=True)]


def half(factors: list[Factor], end: Factor, s: int, length: Fraction) -> list[Mp]:
    """int W xi^m over length steps from the end's point in direction s, with xi = at + s v^q so the end is smooth.

    At a principal value it is the finite part, which drops the powers of log eps as side() does.
    """
    others = [f for f in factors if f.at != end.at]
    sgn, e, a, logs, ln = -1 if end.odd and s < 0 else 1, num(end.at), num(end.alpha), end.logs, num(length)
    if end.alpha == -1:

        def g(v: Mp, m: int) -> Mp:
            x = e + s * v
            return value(others, x) * x**m

        out = []
        for m in range(COUNT):
            g0 = g(CTX.zero, m)
            head = g0 * CTX.log(ln) ** (logs + 1) / (logs + 1)
            rest = CTX.quad(lambda v, m=m, g0=g0: (CTX.log(v) ** logs if logs else 1) * (g(v, m) - g0) / v, [0, ln])
            out.append(sgn * (head + rest))
        return out
    q = 1 / (1 + min(a, 0))

    def f(v: Mp, m: int) -> Mp:
        x = e + s * v**q
        w = q * v ** (q * (1 + a) - 1) * value(others, x) * x**m
        return w * (q * CTX.log(v)) ** logs if logs else w

    return [sgn * CTX.quad(lambda v, m=m: f(v, m), [0, ln ** (1 / q)]) for m in range(COUNT)]


def correction(problem: Problem, idx: int) -> list[Mp]:
    """An earlier site's weights applied to the factors its problem does not hold, times xi^m (spec 9.1)."""
    e = problem.earlier[idx]
    p = e.factor.at
    theta = (problem.theta - p) % 1
    earlier = tuple(x.moved(p) for x in problem.earlier[:idx])
    derived = Problem(e.factor.moved(p), theta, e.sides, earlier, tuple(f.moved(p) for f in problem.outside))
    rest = [problem.factor, *(x.factor for x in problem.earlier[idx + 1 :])]
    total = [CTX.zero] * COUNT
    for d, j in zip(solve(compute(derived), e.stencil, theta, e.k), e.stencil, strict=True):
        x = num(p + j + theta)
        powers(total, d * value(rest, x), x)
    return total
