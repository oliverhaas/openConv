"""The regularized moments of a local problem by its kind (spec Sections 4.1, 9.1 and 9.2)."""

from fractions import Fraction

from openconv.weights.problem import Factor, Problem, merge
from openconv.weights.routes import COUNT, CTX, Mp, first_node, side, value


def compute(problem: Problem) -> list[Mp]:
    """Z_m, m < COUNT, uncached, at the context's precision."""
    if problem.kind == "boundary":
        return boundary(problem)
    if problem.kind == "later":
        raise NotImplementedError("later sites")
    parts = [side(Fraction(0), s, first_node(problem.theta, s), problem.factor, problem.outside) for s in problem.sides]
    return [CTX.fsum(p[m] for p in parts) for m in range(COUNT)]


def boundary(problem: Problem) -> list[Mp]:
    """A grid end after earlier sites: minus the moments of the complement, less the end's node (spec 9.1)."""
    product = merge(tuple(e.factor for e in problem.earlier))
    s = -problem.sides[0]
    z = [-t for t in side(Fraction(0), s, first_node(problem.theta, s), Factor(0), product)]
    if problem.theta == 0:
        z[0] -= value(product, CTX.zero)
    return z
