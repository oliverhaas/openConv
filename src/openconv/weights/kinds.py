"""The regularized moments of a local problem by its kind (spec Sections 4.1, 9.1 and 9.2)."""

import math
from dataclasses import replace
from fractions import Fraction
from itertools import pairwise

from openconv.weights.problem import Factor, Problem
from openconv.weights.routes import COUNT, CTX, LOCK, Mp, extra_digits, first_node, head, num, shifted, side, value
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
        others = (*problem.outside, *problem.lifted)
        parts = [side(Fraction(0), s, first_node(problem.theta, s), problem.factor, others) for s in problem.sides]
        return [CTX.fsum(p[m] for p in parts) for m in range(COUNT)]


def boundary(problem: Problem) -> list[Mp]:
    """A grid end after earlier sites or of far complex points alone: minus the moments of the complement, less the
    end's node (spec 9.1 and 10)."""
    product = problem.product
    s = -problem.sides[0]
    z = [-t for t in side(Fraction(0), s, first_node(problem.theta, s), Factor(0), product)]
    if problem.theta == 0:
        z[0] -= value(product, CTX.zero)
    return z


def later(problem: Problem) -> list[Mp]:
    """A later site: sums between the sites less the integrals, the sides beyond, and the earlier sites' weights."""
    sites = {Fraction(0): problem.factor} | {e.factor.at: e.factor for e in problem.earlier}
    lifted = [*problem.lifted, *(f for e in problem.earlier for f in e.lifted)]
    factors = [f for f in (*sites.values(), *problem.outside, *lifted) if not f.trivial]
    points = sorted(sites)
    parts = [correction(problem, idx) for idx in range(len(problem.earlier))]  # first, as they refuse bad nodes
    parts += [segment(factors, b0, b1, problem.theta) for b0, b1 in pairwise(points)]
    for o, s, bound in zip((points[0], points[-1]), (-1, 1), problem.range, strict=True):
        if math.isinf(bound):
            others = [f for f in factors if f.point != (o, 0)]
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
    """int_b0^b1 W xi^m: Beta functions if only the ends hold factors, without logs, principal values or points off
    the axis, else routes.head from each end to the middle."""
    ends = [next((f for f in factors if f.point == (b, 0)), Factor(0, b)) for b in (b0, b1)]
    plain = all(f.point in ((b0, 0), (b1, 0)) for f in factors)
    if plain and not any(f.logs or f.alpha == -1 for f in ends):
        a0, a1 = num(ends[0].alpha), num(ends[1].alpha)
        ln, o = num(b1 - b0), num(b0)
        c = (-1 if ends[1].odd else 1) * ln ** (a0 + a1 + 1)
        beta = [CTX.beta(a0 + i + 1, a1 + 1) * ln**i for i in range(COUNT)]
        return [c * CTX.fsum(math.comb(m, i) * o ** (m - i) * beta[i] for i in range(m + 1)) for m in range(COUNT)]
    out = [CTX.zero] * COUNT
    for end, s in zip(ends, (1, -1), strict=True):
        rest = [replace(f, at=s * (f.at - end.at)) for f in factors if f.point != end.point]
        v = head(replace(end, at=Fraction(0), odd=False), rest, num(b1 - b0) / 2, s ** sum(f.odd for f in factors))
        out = [a + b for a, b in zip(out, shifted([s**i * x for i, x in enumerate(v)], end.at), strict=True)]
    return out


def correction(problem: Problem, idx: int) -> list[Mp]:
    """An earlier site's weights applied to the factors its problem does not hold, outside points too, times xi^m
    (spec 9.1)."""
    e = problem.earlier[idx]
    p = e.factor.at
    theta = (problem.theta - p) % 1
    earlier = tuple(x.moved(p) for x in problem.earlier[:idx])
    outside, lifted = [f.moved(p) for f in e.outside], [f.moved(p) for f in e.lifted]
    derived = Problem(e.factor.moved(p), theta, e.sides, earlier, outside, lifted=lifted)
    rest = [problem.factor, *problem.lifted, *(f for x in problem.earlier[idx + 1 :] for f in (x.factor, *x.lifted))]
    rest += [f for f in problem.outside if f not in e.outside]
    total = [CTX.zero] * COUNT
    for d, j in zip(solve(compute(derived), e.stencil, theta, e.k), e.stencil, strict=True):
        x = num(p + j + theta)
        powers(total, d * value(rest, x), x)
    return total
