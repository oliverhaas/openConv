"""Limit rows (spec Section 8): where the result form R is infinite at an output, the row is the limit of the local
problem as the output approaches the point of R."""

import cmath
import itertools
import math
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from openconv.forms import Form
from openconv.kernels.sampled import Lattice, LogPart
from openconv.weights.problem import TIE
from openconv.weights.routes import CTX, LOCK, Mp, num

if TYPE_CHECKING:
    from openconv.kernels.terms import Power, Term
    from openconv.trapezoid import Declared, Sites

STEP = 1e-6  # relative: the step of the central differences that give the slopes of the points
SLOPE = 1e-8  # a slope this near a fraction with a denominator up to DENOMINATOR is that fraction
DENOMINATOR = 1000
SIDES = 1e-12  # relative: the limits from below and above an inner output agree this well, or it has none
REMEDY = "an output_shift such as output_shift={} moves the outputs off the points of R"  # ends the errors of rows

type Scaled = tuple[Fraction | complex, Fraction, bool]  # a point in s, its exponent, and whether it is odd
type Range = tuple[Fraction | None, Fraction | None]  # the ends in s, None for an infinite one


class Limit(NamedTuple):
    """An output on a point c of R where R is infinite: R's exponent rho there, and 1/C_R from each side."""

    c: float
    rho: Fraction
    sides: dict[int, float]  # +1 from above, -1 from below: 1/C_R, where R = C_R |y - c|^rho near c


def scale(sites: Sites) -> tuple[np.ndarray, dict[int, Limit]]:
    """1/R at the outputs, 0 at the limit outputs, and the limit outputs; raises where R is zero or not finite."""
    y, result = sites.y, sites.result
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = 1 / result(y)
    found: dict[int, Limit] = {}
    for c in dict.fromkeys(float(f.at) for f in result.factors if isinstance(f.at, int | float)):
        i = output(sites, c)
        if i is None:
            continue
        here = [f for f in result.factors if f.at == c]
        if any(f.logs for f in here):
            raise NotImplementedError(
                f"the result form has a log factor at y = {c:.6g}, an output: limit rows of log factors are not"
                f" implemented, and an output_shift such as output_shift={sites.other} moves the outputs off it",
            )
        rho = sum((Fraction(f.alpha) for f in here), Fraction(0))
        if rho > TIE:
            raise ValueError(
                f"the result form is zero at y = {c:.6g}, an output, where the plan does not take the limit of g/R: an"
                f" output_shift such as output_shift={sites.other} moves the outputs off its points",
            )
        last = len(y) - 1
        sides = {s: 1 / constant(result, c, s) for s in ((1,) if i == 0 else (-1,) if i == last else (1, -1))}
        if rho >= -TIE:
            out[i] = agreed(list(sides.values()), c, sites.other)
        else:
            found[i], out[i] = Limit(c, rho, sides), 0.0
    bad = ~np.isfinite(out) | (out == 0)
    bad[list(found)] = False
    if bad.any():
        raise ValueError(
            f"the result form is zero or not finite at y = {y[bad][0]:.6g}, away from its points, where no limit row"
            " serves: a grid that keeps the outputs off that y avoids it",
        )
    return out, found


def output(sites: Sites, c: float) -> int | None:
    """The output at r = c, if one lies there within the window in which positions snap."""
    grid = sites.grid
    with np.errstate(all="ignore"):
        t = complex(grid.map.inverse(np.array(c)))
    if t.imag or not math.isfinite(t.real):
        return None
    x = (t.real - grid.t0) / grid.h - sites.first - float(sites.shift)
    i = round(x)
    with np.errstate(all="ignore"):
        tol = float(sites.window(np.asarray(t.real), np.asarray(abs(c / float(grid.map.dphi(np.asarray(t.real)))))))
    return i if abs(x - i) <= tol and 0 <= i < len(sites.y) else None


def constant(result: Form, c: float, side: int) -> float:
    """C_R from one side: R's other factors at c, and the signs of its odd factors at c."""
    others = Form(*(f for f in result.factors if f.at != c))
    return float(others(np.asarray(c))) * side ** sum(f.odd for f in result.factors if f.at == c)


def agreed(values: list[float], c: float, other: str) -> float:
    """The one value that the sides of an output agree on; other is the output shift that an error suggests."""
    if max(values) - min(values) > SIDES * max(abs(v) for v in values):
        raise ValueError(
            f"g/R has no limit at y = {c:.6g}: the limits from below and above differ; {REMEDY.format(other)}",
        )
    return values[0]


def rows(sites: Sites) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The outputs, nodes and weights of every limit row, which C holds."""
    found = [(i, j, v) for i in sites.limits for j, v in row(sites, i).items()]
    i, j, v = zip(*found, strict=True) if found else ((), (), ())
    return np.array(i, int), np.array(j, int), np.array(v, float)


def row(sites: Sites, i: int) -> dict[int, float]:
    """The limit row of output i: the masses where declared points meet with 1 + sum alpha = rho, interpolated
    there (spec 8). An inner output takes the same masses from either side."""
    sides = [masses(sites, i, side) for side in sites.limits[i].sides]
    for x in set().union(*sides):
        agreed([m.get(x, 0.0) for m in sides], sites.limits[i].c, sites.other)
    out: dict[int, float] = {}
    at = sites.positions(i)[0]
    owner = {p: "kernel" if p in sites.own else "data" for p in sites.mixing}
    families = {x[0]: owner[p] for p in sites.mixing if (x := at[p]) is not None and not x[1]}
    for x, mass in sides[0].items():
        weights = interpolation(x, sites.grid.n, sites.order)
        near = [f for f in families if weights[0][0] <= f <= weights[-1][0]]
        if near:  # the data, or the kernel's samples, are no polynomial there
            r, a = (float(sites.grid.map.phi(np.array(sites.grid.t0 + float(z) * sites.grid.h))) for z in (x, near[0]))
            raise NotImplementedError(
                f"the limit row at y = {sites.limits[i].c:.6g} interpolates the data at r = {r:.6g}, and an extra"
                f" family of the {families[near[0]]} at r = {a:.6g} lies among its nodes: limit rows near extra"
                f" families are not implemented, and {REMEDY.format(sites.other)}",
            )
        for j, w in weights:
            out[j] = out.get(j, 0.0) + mass * w
    return {j: v for j, v in sorted(out.items()) if v}


def masses(sites: Sites, i: int, side: int) -> dict[Fraction, float]:
    """The masses at the positions in steps where groups of points meet as the output nears c from one side.

    A group meets where its points move apart as y leaves c, the range ends and the support boundary r = y among
    them. With exponents adding up to alpha, it adds |y - c|^(1 + alpha) times a scaled integral to g.
    """
    limit, at, out = sites.limits[i], sites.positions(i)[0], {}
    for term, declared in zip(sites.kernel.terms, sites.declared, strict=True):
        lo, hi = sites.span(term, sites.at(i))
        groups: dict[Fraction, list[Declared]] = {}
        for d in declared:
            point = at[d[0]]
            if point is not None and not point[1] and lo <= point[0] <= hi:
                groups.setdefault(point[0], []).append(d)
        for x, group in groups.items():
            ends, slopes = scaled_range(sites, term, x, sites.at(i), side)
            slopes |= {slope(p, limit.c, sites.other) for p, _ in group}
            alpha = sum((Fraction(p.alpha) for p, _ in group), Fraction(0))
            if len(slopes) == 1 or 1 + alpha > limit.rho + TIE:  # a group that moves as one never meets
                continue
            r = float(sites.grid.map.phi(np.array(sites.grid.t0 + float(x) * sites.grid.h)))
            check(group, alpha, r, limit, sites.other)
            coefficient = float(term.coefficient_at(np.asarray(limit.c), np.asarray(r)))
            if not math.isfinite(coefficient):
                why = (
                    "a Sampled kernel is nan between samples that its polynomials of degree 16 do not hold, and with"
                    " fewer than 17 samples it holds none (spec 6.4)"
                    if isinstance(term.coefficient, (Lattice, LogPart))
                    else "the coefficients must be finite where the rule takes them (spec 13)"
                )
                raise ValueError(
                    f"the limit row at y = {limit.c:.6g} takes the kernel's coefficient at r = {r:.6g}, which is"
                    f" {coefficient}: {why}; {REMEDY.format(sites.other)}",
                )
            weight = coefficient * limit.sides[side]
            for p, _ in (d for d in declared if d not in group):
                weight *= float(p(np.asarray(limit.c), np.asarray(r)))
            points = [(side * slope(p, limit.c, sites.other), Fraction(p.alpha), p.odd) for p, _ in group]
            where = f"at r = {r:.6g} in the limit row at y = {limit.c:.6g}"
            out[x] = out.get(x, 0.0) + weight * scaled(points, *ends, where, sites.other)
    return out


def scaled_range(
    sites: Sites,
    term: Term,
    x: Fraction,
    x_y: Fraction,
    side: int,
) -> tuple[Range, set[Fraction | complex]]:
    """The range in s of a group at x, and the slopes of the range ends and the support boundary that meet there.

    A grid end at x keeps s on its side of 0, and the boundary r = y keeps s beyond side, as y = c + side |y - c|.
    """
    start, end = sites.ends
    lower, upper = (Fraction(0) if x == start else None), (Fraction(0) if x == end else None)
    slopes: set[Fraction | complex] = {Fraction(0)} if x in (start, end) else set()
    support = sites.kernel.support_of(term)
    if support != "all" and x == x_y:
        slopes.add(Fraction(1))
        if support == "r > y":
            lower = Fraction(side) if lower is None else max(lower, Fraction(side))
        else:
            upper = Fraction(side) if upper is None else min(upper, Fraction(side))
    return (lower, upper), slopes


def check(group: list[Declared], alpha: Fraction, r: float, limit: Limit, other: str) -> None:
    """Raises for a group whose exponents make g grow faster than R, or that holds log factors; other is the output
    shift that an error suggests."""
    if any(p.logs for p, _ in group):
        raise NotImplementedError(
            f"points with log factors meet at r = {r:.6g} as y nears {limit.c:.6g}, where R is infinite: limit rows"
            f" of log factors are not implemented, and {REMEDY.format(other)}",
        )
    if 1 + alpha < limit.rho - TIE:
        raise ValueError(
            f"g/R is infinite at y = {limit.c:.6g}: the points that meet at r = {r:.6g} there have exponents adding"
            f" up to {float(alpha):g}, so g grows like |y - c|^{float(1 + alpha):g}, faster than R: R with exponents"
            f" adding up to {float(1 + alpha):g} at y = {limit.c:.6g} takes this growth, or {REMEDY.format(other)}",
        )


def slope(p: Power, c: float, other: str) -> Fraction | complex:
    """d sigma / dy at c, snapped to a fraction where it is one; other is the output shift that an error suggests."""
    if not callable(p.at):
        return Fraction(0)
    step = STEP * max(1.0, abs(c))
    with np.errstate(all="ignore"):
        d = complex((p.point(np.asarray(c + step)) - p.point(np.asarray(c - step))) / (2 * step))
    if not cmath.isfinite(d):
        raise ValueError(
            f"the limit row at y = {c:.6g} takes the slope in y of a point with exponent {p.alpha:g}, which is not"
            f" finite there: {REMEDY.format(other)}",
        )
    if d.imag:
        return d
    near = Fraction(d.real).limit_denominator(DENOMINATOR)
    return near if abs(d.real - near) <= SLOPE * max(1.0, abs(d.real)) else Fraction(d.real)


def scaled(points: list[Scaled], lower: Fraction | None, upper: Fraction | None, where: str, other: str) -> float:
    """int prod |s - z|^alpha, times sign(s - z) if odd, from lower to upper, None for an infinite end (spec 8).

    Pieces with one singular end each, at a real point or a range end, take s - z = v^p with p = 1 / (1 + alpha),
    and beyond the last ones s = 1/u does the same at infinity: tanh-sinh alone loses digits at strong ones.
    """

    def exponent(m: Fraction) -> Fraction:
        return sum((a for z, a, _ in points if z == m), Fraction(0))

    inside = {z for z, _, _ in points if isinstance(z, Fraction) and (lower is None or lower < z)}
    inside = {z for z in inside if upper is None or z < upper}
    marks = sorted(inside | {b for b in (lower, upper) if b is not None}) or [Fraction(0)]
    worst = min(marks, key=exponent)
    if exponent(worst) <= -1 + TIE:
        raise NotImplementedError(
            f"points with exponents adding up to {float(exponent(worst)):g} meet {where}: principal values are not"
            f" implemented there, and {REMEDY.format(other)}",
        )
    with LOCK:

        def f(m: Fraction, d: Mp) -> Mp:
            v = CTX.one
            for z, a, odd in points:
                x = (num(m - z) if isinstance(z, Fraction) else CTX.mpmathify(complex(m) - z)) + d
                v *= abs(x) ** num(a) * (CTX.sign(x) if odd else 1)
            return v

        def piece(m: Fraction, length: Mp) -> Mp:
            """int_0^length f(m, d) dd, which is singular like |d|^e at 0."""
            e, sign = exponent(m), (1 if length > 0 else -1)
            p = 1 / (1 + num(e)) if e < 0 else CTX.one
            return sign * CTX.quad(lambda v: p * v ** (p - 1) * f(m, sign * v**p), [0, abs(length) ** (1 / p)])

        def tail(m: Fraction, sign: int) -> Mp:
            """int_1^inf f(m, sign d) dd = int_0^1 f(m, sign / u) / u^2 du, which is singular like u^beta at 0."""
            beta = -2 - sum((a for _, a, _ in points), Fraction(0))
            q = 1 / (1 + num(beta)) if beta < 0 else CTX.one
            return CTX.quad(lambda v: q * v ** (q - 1) * f(m, sign / v**q) / v ** (2 * q), [0, 1])

        total = CTX.fsum(piece(a, num(b - a) / 2) - piece(b, -num(b - a) / 2) for a, b in itertools.pairwise(marks))
        if upper is None:
            total += piece(marks[-1], CTX.one) + tail(marks[-1], 1)
        if lower is None:
            total += tail(marks[0], -1) - piece(marks[0], -CTX.one)
        return float(total)


def interpolation(x: Fraction, n: int, order: int) -> list[tuple[int, float]]:
    """Lagrange weights at x in steps on the max(order, 1) nodes nearest it."""
    count = min(max(order, 1), n)
    first = min(max(round(x - Fraction(count - 1, 2)), 0), n - count)
    nodes = range(first, first + count)
    return [(j, float(math.prod(Fraction(x - m, j - m) for m in nodes if m != j))) for j in nodes]
