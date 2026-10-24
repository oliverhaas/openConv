"""Meeting points (spec Section 8): the y* where declared points meet as y varies, and the terms |y - y*|^e that the
result can carry there, which summary lists next to the families of the result form."""

import cmath
import itertools
import math
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np

if TYPE_CHECKING:
    from openconv.kernels.terms import Power, Term
    from openconv.trapezoid import Declared, Sites

SAME = 1e-9  # relative to the sizes involved: points this near each other meet, and a fit this near is affine
DENOMINATOR = 1000  # slopes and exponents this near a fraction with a denominator up to DENOMINATOR are that fraction
BOUNDS = ("start", "end", "support")  # the kinds of the points that bound the summed range
NOUNS = ("kernel point", "data point", "grid end", "support")  # the order of the names on a line


class Point(NamedTuple):
    """sigma = a y + b with real a: a declared point, half of a complex one, a range end or the support boundary."""

    a: Fraction
    b: complex
    alpha: Fraction
    logs: int
    side: int  # +1 above the real axis, -1 below it, 0 on it
    kind: str  # kernel point, data point, start, end or support
    name: str
    regular: bool  # its power of r - sigma has an integer exponent, with the sign where that is odd


class Meeting(NamedTuple):
    """What the groups of points that meet at one y* add: their names, and for each its lowest exponent with the logs
    of its points and whether its terms take a log where they hit the regular series."""

    names: dict[tuple[str, str], None]
    families: dict[Fraction, tuple[int, bool]]
    shift: Fraction  # the order of 1/R at y*


def lines(sites: Sites) -> list[str]:
    """The listing of summary: a line per meeting point with the terms the result can carry there (spec 8)."""
    return Listing(sites).lines()


class Listing:
    """The points of the terms of a plan, and where they meet."""

    def __init__(self, sites: Sites) -> None:
        grid = sites.grid
        self.sites = sites
        self.step = float(np.min(np.diff(grid.r))) if grid.n > 1 else 1.0  # the scale of the tolerances near 0
        lo, hi = grid.map.phi(grid.t0 + np.array([float(x) for x in sites.ends]) * grid.h)
        self.lo, self.hi = float(lo), float(hi)

    def lines(self) -> list[str]:
        sites, missed = self.sites, {}
        terms: list[tuple[Term, list[Point]]] = []
        for term, declared in zip(sites.kernel.terms, sites.declared, strict=True):
            points, skipped = self.points(term, declared)
            terms.append((term, points))
            missed |= dict.fromkeys(skipped)
            # extra families of the data and of the kernel: each adds the term times it, each pair the term times both
            data = [[], *(halves(f, Fraction(0), constant(f), "data point") for f in sites.extra)]
            own = [[], *(halves(f, Fraction(1), 0j, "kernel point") for f in sites.own)]
            terms += [(term, points + d + k) for d in data for k in own if d or k]
        found = [self.describe(y, meeting) for y, meeting in self.meetings(terms)]
        missed = [f"  a {kind} is not a y + b with real a, so its meetings are not predicted" for kind in missed]
        if not found and not missed:
            return ["meeting points (spec 8): none"]
        return ["meeting points (spec 8), where the result can carry the terms |y - y*|^e:", *found, *missed]

    def points(self, term: Term, declared: list[Declared]) -> tuple[list[Point], list[str]]:
        """The points of a term, and the kinds of its declared points that are not a y + b with real a."""
        # a folded plan has no start, as its images go on below the first node (spec 7)
        ends = [("start", self.lo), ("end", self.hi)] if self.sites.images is None else [("end", self.hi)]
        out = [Point(Fraction(0), complex(r), Fraction(0), 0, 0, k, number(r), regular=False) for k, r in ends]
        support = self.sites.kernel.support_of(term)
        if support != "all":
            out.append(Point(Fraction(1), 0j, Fraction(0), 0, 0, "support", support, regular=False))
        skipped = []
        for p, kernel in declared:
            kind = "kernel point" if kernel else "data point"
            fit = self.affine(p)
            if fit is None:
                skipped.append(kind)
            else:
                out += halves(p, *fit, kind)
        return out, skipped

    def affine(self, p: Power) -> tuple[Fraction, complex] | None:
        """The slope and intercept of a point that is a y + b with real a at the outputs, or None."""
        if not callable(p.at):
            return Fraction(0), complex(p.at)
        y = self.sites.y if len(self.sites.y) > 1 else np.array([self.sites.y[0], self.sites.y[0] + 1.0])
        sigma = np.asarray(p.point(y), complex)
        largest = float(np.max(np.maximum(np.abs(sigma.real), np.abs(sigma.imag))))
        c = 2.0 ** -max(math.frexp(largest)[1], 0)  # exact: the differences of sigma times c stay finite
        sigma, step = c * sigma, c * self.step
        with np.errstate(all="ignore"):
            a = complex((sigma[-1] - sigma[0]) / (y[-1] - y[0]))
            b = complex(sigma[0] - a * y[0])
            size = np.abs(sigma) + np.abs(a * y) + abs(b) + step
            tiny = SAME * (float(np.max(np.abs(sigma))) + step)  # the rounding of the fit
            b = complex(0.0 if abs(b.real) <= tiny else b.real, 0.0 if abs(b.imag) <= tiny else b.imag)
            if abs(a.imag) > SAME * abs(a) or np.any(np.abs(sigma - (a.real * y + b)) > SAME * size):
                return None
            a, b = a / c, b / c
        return (snap(a.real), b) if cmath.isfinite(a) and cmath.isfinite(b) else None

    def meetings(self, terms: list[tuple[Term, list[Point]]]) -> list[tuple[complex, Meeting]]:
        """The meeting points within a step of the outputs, in the upper half plane, which mirrors the lower one."""
        found: list[complex] = []
        for _, points in terms:
            for p, q in itertools.combinations(points, 2):
                y = None if p.a == q.a else (q.b - p.b) / float(p.a - q.a)
                if y is not None and self.near(y) and not any(self.same(y, z) for z in found):
                    found.append(complex(y.real) if abs(y.imag) <= SAME * (abs(y) + self.step) else y)
        out = []
        for y in sorted(found, key=lambda z: (z.imag, z.real)):
            meeting = Meeting({}, {}, self.order(y))
            for term, points in terms:
                for members in filter(None, (self.joined(term, g, y) for g in self.groups(points, y))):
                    gamma = 1 + sum((p.alpha for p in members), Fraction(0)) + meeting.shift
                    logs, hits = sum(p.logs for p in members), logged(members)
                    old = meeting.families.get(gamma, (0, False))
                    meeting.families[gamma] = (max(old[0], logs), old[1] or hits)
                    meeting.names.update(
                        dict.fromkeys(("grid end" if p.kind in ("start", "end") else p.kind, p.name) for p in members),
                    )
            if meeting.families:
                out.append((y, meeting))
        return out

    def near(self, y: complex) -> bool:
        """Whether y is real and within a step of the outputs in t, or in the upper half plane and as near the outputs
        as to the real axis, where it shapes the result."""
        if abs(y.imag) > SAME * (abs(y) + self.step):
            return y.imag > 0 and self.sites.y[0] - y.imag <= y.real <= self.sites.y[-1] + y.imag
        grid, targets = self.sites.grid, self.sites.targets
        with np.errstate(all="ignore"):
            t = complex(grid.map.inverse(np.array(y.real)))  # complex off the grid, as on a Log grid at y < 0
        return not t.imag and bool(np.isfinite(t.real)) and targets[0] - grid.h <= t.real <= targets[-1] + grid.h

    def same(self, u: complex, v: complex) -> bool:
        return abs(u - v) <= SAME * (abs(u) + abs(v) + self.step)

    def order(self, y: complex) -> Fraction:
        """The order of 1/R at y*: minus the exponents of the factors of R there, halved at complex points (spec 4.3)."""
        total = Fraction(0)
        for f in self.sites.result.factors:
            c = constant(f)
            if not y.imag and not c.imag and self.same(c, y):
                total -= snap(f.alpha)
            elif y.imag and (self.same(c, y) or self.same(c, y.conjugate())):
                total -= snap(f.alpha) / 2
        return total

    def groups(self, points: list[Point], y: complex) -> list[list[Point]]:
        """The points of a term that lie together at y, in groups of two or more."""
        out: list[list[Point]] = []
        for p in points:
            for g in out:
                q = g[0]
                size = abs(float(p.a) * y) + abs(p.b) + abs(float(q.a) * y) + abs(q.b) + self.step
                if abs(float(p.a - q.a) * y + p.b - q.b) <= SAME * size:
                    g.append(p)
                    break
            else:
                out.append([p])
        return [g for g in out if len(g) > 1]

    def joined(self, term: Term, group: list[Point], y: complex) -> list[Point]:
        """The points of a group that meet at y, where the result turns singular; none where it does not.

        At a real y the range ends and the boundary count on a side with outputs where they bound the range; at a
        complex y two halves pinch the real axis from both sides, or one meets an end or a real point inside.
        """
        if y.imag:
            sides = {p.side for p in group if p.side}
            crossed = any(not p.side and p.kind not in BOUNDS and self.inside(term, p, y.real) for p in group)
            meets = sides == {1, -1} or any(p.kind in BOUNDS for p in group) or crossed
            return group if sides and meets and singular(group) else []
        if any(p.side for p in group) or not self.inside(term, group[0], y.real, closed=True):
            return []
        out: dict[Point, None] = {}
        for side in (-1, 1):
            bound = self.active(term, y.real, side)
            members = [p for p in group if p.kind not in BOUNDS or p.kind in (bound or ())]
            if bound is not None and self.outputs(y.real, side) and singular(members):
                out.update(dict.fromkeys(members))
        return list(out)

    def range(self, term: Term, y: float) -> tuple[float, float]:
        """The summed range of a term in r at a real y."""
        support = self.sites.kernel.support_of(term)
        return (
            (max(self.lo, y), self.hi)
            if support == "r > y"
            else (self.lo, min(self.hi, y) if support == "r < y" else self.hi)
        )

    def inside(self, term: Term, p: Point, y: float, *, closed: bool = False) -> bool:
        """Whether a real point lies in the summed range of a term at a real y, with its ends or without them."""
        r = float(p.a) * y + p.b.real
        lo, hi = self.range(term, y)
        tol = SAME * (abs(lo) + abs(hi) + abs(r) + self.step)
        return lo - tol <= r <= hi + tol if closed else lo + tol < r < hi - tol

    def outputs(self, y: float, side: int) -> bool:
        """Whether outputs lie beside y on one side."""
        tol = SAME * (abs(y) + self.step)
        return bool(self.sites.y[0] < y - tol) if side < 0 else bool(self.sites.y[-1] > y + tol)

    def active(self, term: Term, y: float, side: int) -> set[str] | None:
        """The kinds of the points that bound the summed range of a term just beside y, None where it is empty."""
        tie = SAME * (abs(y) + abs(self.lo) + abs(self.hi) + self.step)
        above = y - self.lo > tie or (abs(y - self.lo) <= tie and side > 0)  # y lies above the start there
        below = self.hi - y > tie or (abs(y - self.hi) <= tie and side < 0)
        support = self.sites.kernel.support_of(term)
        if support == "r > y":
            return {"support" if above else "start", "end"} if below else None
        if support == "r < y":
            return {"start", "support" if below else "end"} if above else None
        return {"start", "end"}

    def describe(self, y: complex, meeting: Meeting) -> str:
        """The line of a meeting point: the points that meet, the terms the result can carry and the declared ones.

        A family at a complex y* stands for the conjugate pair, as a data factor there does, so it takes 2 e.
        """
        regular = [meeting.shift] if meeting.shift.denominator > 1 else []  # g_0 / R, where 1/R is no polynomial
        k, low = max(self.sites.order, 1), min([*meeting.families, *regular])
        exponents = sorted({g + m for g in [*meeting.families, *regular] for m in range(k + 1) if g + m < low + k})
        pair = 2 if y.imag else 1
        terms = []
        for e in exponents:
            logs = 0
            for g, (n, hits) in meeting.families.items():
                if e >= g and (e - g).denominator == 1:
                    logs = max(logs, n + (hits and e >= meeting.shift and (e - meeting.shift).denominator == 1))
            terms.append(power(pair * e, logs))
        at = (y, y.conjugate())
        declared = [
            power(snap(f.alpha), f.logs) for f in self.sites.result.extra if any(self.same(constant(f), z) for z in at)
        ]
        names: dict[str, list[str]] = {n: [] for n in NOUNS}
        for kind, name in meeting.names:
            names[kind].append(name)
        points = ", ".join(f"{n}{'s' if len(v) > 1 else ''} {join(v)}" for n, v in names.items() if v)
        text = f"  y* = {number(y)}: {points}; e = {', '.join(terms)}" + (" for the pair" if y.imag else "")
        return text + (f"; declared {', '.join(declared)}" if declared else "; warning: no family declared")


def singular(members: list[Point]) -> bool:
    """Whether points that meet add something singular: they move apart, not all are polynomial, and they are not
    all poles and polynomials on the real axis, whose meetings there cancel."""
    points = [p for p in members if p.kind not in BOUNDS]
    if len({p.a for p in members}) == 1 or all(rational(p) and p.alpha >= 0 for p in points):
        return False
    return len(points) < len(members) or not all(rational(p) and not p.side for p in points)


def logged(members: list[Point]) -> bool:
    """Whether the terms of points that meet take a log where they hit the regular series: they meet a range end or
    are not all rational, and one of them is not a polynomial times logs (notes Section 12.10)."""
    points = [p for p in members if p.kind not in BOUNDS]
    cut = len(points) < len(members) or not all(rational(p) for p in points)
    return cut and any(not p.regular or p.alpha < 0 for p in points)


def rational(p: Point) -> bool:
    return p.regular and not p.logs  # a pole or a polynomial


def constant(f: Power) -> complex:
    return complex(cast("complex", f.at))  # the factors of a form have constant points


def snap(x: float) -> Fraction:
    """x as a fraction, with a small denominator where it is one."""
    near = Fraction(x).limit_denominator(DENOMINATOR)
    return near if abs(x - near) <= SAME * max(1.0, abs(x)) else Fraction(x)


def halves(p: Power, a: Fraction, b: complex, kind: str) -> list[Point]:
    """A real point, or the two halves of a complex one, each with half its exponent (spec 4.3)."""
    alpha = snap(p.alpha)
    if not b.imag:
        regular = alpha.denominator == 1 and alpha.numerator % 2 == p.odd
        return [Point(a, b, alpha, p.logs, 0, kind, line(a, b), regular)]
    half, side = alpha / 2, 1 if b.imag > 0 else -1
    regular = half.denominator == 1
    return [
        Point(a, b, half, p.logs, side, kind, line(a, b), regular),
        Point(a, b.conjugate(), half, p.logs, -side, kind, line(a, b.conjugate()), regular),
    ]


def power(e: Fraction, logs: int) -> str:
    """An exponent with its logs, as the listing prints it."""
    text = str(e) if e.denominator <= DENOMINATOR else f"{float(e):.6g}"
    return text + ("" if not logs else " log" if logs == 1 else f" log^{logs}")


def join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def number(z: complex) -> str:
    """A point as the listing prints it."""
    z = complex(z) + 0.0
    if not z.imag:
        return f"{z.real + 0.0:.6g}"
    if not z.real:
        return f"{z.imag:.6g}j"
    return f"{z.real:.6g}{z.imag:+.6g}j"


def line(a: Fraction, b: complex) -> str:
    """The point a y + b as the listing prints it."""
    if a == 0:
        return number(b)
    text = "y" if a == 1 else "-y" if a == -1 else f"{float(a):.6g}y"
    if b == 0:
        return text
    if not b.imag or not b.real:
        sign = "+" if (b.real or b.imag) > 0 else "-"
        return f"{text} {sign} {number(complex(abs(b.real), abs(b.imag)))}"
    return f"{text} + ({number(b)})"
