"""The regularized moments of a local problem by its kind (spec Sections 4.1, 9.1 and 9.2)."""

import functools
import math
from dataclasses import replace
from fractions import Fraction
from itertools import pairwise

from openconv.weights.problem import Earlier, Factor, Problem, merge
from openconv.weights.routes import (
    COUNT,
    CTX,
    DPS,
    LOCK,
    Mp,
    extra_digits,
    first_node,
    head,
    num,
    shifted,
    side,
    value,
)
from openconv.weights.solve import mixed, quiet, rows, solve, targets

MAX_STORED = 256  # weights of stored earlier sites kept, by precision: the rows of one absorber reuse them


def compute(problem: Problem) -> list[Mp]:
    """Z_m, m < COUNT, uncached, at the context's precision."""
    with LOCK:
        if problem.kind == "boundary":
            return boundary(problem)
        if problem.kind == "later":
            with CTX.extradps(extra_digits(max(abs(e.factor.at) for e in problem.earlier))):
                z = later(problem)
            return [+x for x in z]
        others = (*problem.outside, *problem.lifted, *problem.families)
        parts = [side(Fraction(0), s, first_node(problem.theta, s), problem.factor, others) for s in problem.sides]
        return [CTX.fsum(p[m] for p in parts) for m in range(COUNT)]


def boundary(problem: Problem) -> list[Mp]:
    """A grid end after earlier sites or of far complex points alone: minus the moments of the complement, less the
    end's node (spec 9.1 and 10)."""
    product = merge([*problem.product, *problem.families])
    s = -problem.sides[0]
    z = [-t for t in side(Fraction(0), s, first_node(problem.theta, s), Factor(0), product)]
    if problem.theta == 0:
        z[0] -= value(product, CTX.zero)
    return z


def later(problem: Problem) -> list[Mp]:
    """A later site: sums between the sites less the integrals, the sides beyond, and the weights of the earlier sites
    it does not carry, whose weights then come into its own."""
    sites = {Fraction(0): problem.factor}
    for e in problem.earlier:  # one at the site itself merges into the site's factor
        sites[e.factor.at] = sites[e.factor.at].merged(e.factor) if e.factor.at in sites else e.factor
    family = [f for f in problem.families if f.at not in sites]  # a family on an earlier site merges into its factor
    for f in (f for f in problem.families if f.at in sites):
        sites[f.at] = sites[f.at].merged(f)
    lifted = [*problem.lifted, *(f for e in problem.earlier for f in e.lifted)]
    factors = [f for f in (*sites.values(), *problem.outside, *lifted, *family) if not f.trivial]
    points = sorted(sites)
    kept = [idx for idx, e in enumerate(problem.earlier) if not e.carried]
    parts = [correction(problem, idx) for idx in kept]  # first, as they refuse bad nodes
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
    if e.problem is None:
        earlier = tuple(replace(x.moved(p), carried=False) for x in problem.earlier[:idx])  # the site carries them
        outside, lifted = [f.moved(p) for f in e.outside], [f.moved(p) for f in e.lifted]
        found = earlier_weights(Problem(e.factor.moved(p), theta, e.sides, earlier, outside, lifted=lifted), e.moved(p))
    else:
        found = stored_weights(e.moved(p), CTX.prec)
    rest = problem.rest(idx)
    total = [CTX.zero] * COUNT
    for d, j in zip(found, e.stencil, strict=True):
        x = num(p + j + theta)
        powers(total, d * value(rest, x), x)
    return total


@functools.lru_cache(maxsize=MAX_STORED)
def stored_weights(e: Earlier, prec: int) -> list[Mp]:
    """The weights of an earlier site from its stored problem, at prec bits, which each row problem of a later site
    takes again."""
    if e.problem is None:
        raise ValueError("the earlier site has no stored problem")
    with CTX.workprec(prec):
        return earlier_weights(e.problem, e)


def earlier_weights(derived: Problem, e: Earlier) -> list[Mp]:
    """An earlier site's weights from its own problem, with e in that problem's frame: mixed where it takes extra
    families, solved with DPS more digits than the moments hold (spec 9.4)."""
    if not e.families and not e.settled:
        return solve(compute(derived), e.stencil, derived.theta, e.k)
    nodes = [j + derived.theta for j in e.stencil]
    conditions = rows([*e.families, *e.settled], e.k, nodes, e.extra)
    zero = quiet(e.settled)
    found: dict[Factor | None, list[Mp]] = {}
    for f, _ in conditions:
        if f not in found:
            found[f] = [CTX.zero] * COUNT if f in zero else compute(derived if f is None else derived.with_family(f))
    with CTX.extradps(DPS):
        out, _ = mixed(targets(found, conditions, e.k), conditions, nodes)
    return [+d for d in out]
