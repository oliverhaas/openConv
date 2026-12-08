"""Local problems of the weight engine (spec Section 9.1), in grid units and exact arithmetic."""

import functools
import hashlib
import operator
import os
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from numbers import Rational, Real
from typing import TYPE_CHECKING

import numpy as np

from openconv.checks import count

if TYPE_CHECKING:
    from collections.abc import Sequence

RULE = "trapezoid"
FORMAT = 3
SIDES = ((1,), (-1,), (1, -1))
MAX_LOGS = 10  # log factors at one point: kernels need 1 or 2, and the order test at an end holds up to 12
MAX_LOG_SETS = (MAX_LOGS + 1) ** 2  # weight sets of one site, one for each tuple of log powers: two points at MAX_LOGS
TIE = 1e-9  # exponents and their sums this near each other are equal
type Number = float | Fraction | np.integer | np.floating  # exact() takes each of them exactly
ONE = Fraction(1)
type Shape = tuple[str, Fraction] | tuple[str, Fraction, Fraction] | tuple[str, Fraction, Fraction, Fraction]
SHAPES = {"exp": 2, "de": 4, "expm1": 2, "dem1": 3, "qexpm1": 2, "qdem1": 3}  # the length of each kind's tuple
AXIS = ("expm1", "dem1", "qexpm1", "qdem1")  # shapes of a real point: the whole factor of a map with a root there


def exact(x: object) -> Fraction:
    """A real number as an exact fraction; floats convert exactly."""
    if type(x) is Fraction:  # the planner's own numbers, which the checks below would take 3 us each to pass
        return x
    if isinstance(x, bool):
        raise TypeError("expected a real number, got bool")
    if isinstance(x, Rational):
        return Fraction(int(x.numerator), int(x.denominator))
    if isinstance(x, Real):
        ratio = getattr(x, "as_integer_ratio", None)  # exact for long doubles and mpf too, which float() rounds
        try:
            return Fraction(*ratio()) if ratio else Fraction(float(x))
        except OverflowError, ValueError:
            raise ValueError(f"expected a finite real number, got {x}") from None
    raise TypeError(f"expected a real number, got {type(x).__name__}")


def tied(alpha: Fraction) -> Fraction:
    """alpha, or the integer within TIE of it: the floats -0.3 and -0.7 add up to -1 + 5.6e-17 exactly."""
    if alpha.denominator == 1:
        return alpha
    x = float(alpha)
    return Fraction(round(x)) if abs(x - round(x)) <= TIE else alpha


def sign(x: Fraction) -> int:
    return (x > 0) - (x < 0)


def canonical_sides(sides: Sequence[int]) -> tuple[int, ...]:
    """Sides as one of (1,), (-1,) and (1, -1)."""
    found = tuple(sorted(set(sides), reverse=True))
    if found not in SIDES or len(found) != len(sides):
        raise ValueError(f"sides must be (1,), (-1,) or (1, -1), got {tuple(sides)!r}")
    return found


@dataclass(frozen=True, init=False)
class Factor:
    """|xi - at - i lift|^alpha (log(|xi - at - i lift| / unit))^logs sign(xi - at)^odd, with xi in steps from the site.

    A lift above 0 puts the point lift steps off the axis, as complex points lie. The unit is 1 but in the rows in 1/n.
    A shape makes the factor (1 + e^-g)^(alpha / 2), with g in xi as shape_exponent of routes.py gives it. An axis
    shape makes it the whole weight that shape_size of routes.py gives.
    """

    alpha: Fraction  # tied: sums that miss an integer by rounding take that integer
    at: Fraction
    logs: int
    odd: bool
    unit: Fraction
    lift: Fraction
    shape: Shape | None

    def __init__(  # noqa: PLR0913
        self,
        alpha: Number,
        at: Number = 0,
        logs: int = 0,
        *,
        odd: bool = False,
        unit: Number = 1,
        lift: Number = 0,
        shape: Shape | None = None,
    ) -> None:
        object.__setattr__(self, "alpha", tied(exact(alpha)))
        object.__setattr__(self, "at", exact(at))
        object.__setattr__(self, "logs", count("logs", logs, 0, MAX_LOGS))
        object.__setattr__(self, "odd", bool(odd))
        unit, lift = exact(unit), exact(lift)
        if unit <= 0:
            raise ValueError(f"the unit of a log must be positive, got {unit}")
        if lift < 0 or (lift and odd):
            raise ValueError(f"a lift must be 0 or more, and 0 for an odd factor, got {lift}")
        object.__setattr__(self, "unit", unit if self.logs else Fraction(1))
        object.__setattr__(self, "lift", lift)
        object.__setattr__(self, "shape", checked_shape(shape, self.logs, odd=self.odd, lift=lift, alpha=self.alpha))

    @classmethod
    def of(  # noqa: PLR0913
        cls,
        alpha: Fraction,
        at: Fraction,
        logs: int,
        *,
        odd: bool,
        unit: Fraction,
        lift: Fraction,
        shape: Shape | None = None,
    ) -> Factor:
        """The factor that __init__ makes of exact parts, without converting them: alpha tied, and the unit and the lift
        of a factor that holds them. The planner makes most of its factors so; a log power out of range raises, and so
        do a lift on an odd factor and a shape."""
        if not 0 <= logs <= MAX_LOGS or (odd and lift) or shape is not None:
            return cls(alpha, at, logs, odd=odd, unit=unit, lift=lift, shape=shape)
        self = object.__new__(cls)
        self.__dict__.update(
            alpha=alpha,
            at=at,
            logs=logs,
            odd=bool(odd),
            unit=unit if logs else ONE,
            lift=lift,
            shape=None,
        )
        return self

    def __hash__(self) -> int:
        return self.hashed

    @cached_property
    def hashed(self) -> int:
        """The hash of the fields as dataclass makes it, kept: the planner hashes its factors many times."""
        out = (self.alpha, self.at, self.logs, self.odd, self.unit, self.lift)
        return hash(out if self.shape is None else (*out, self.shape))

    def __repr__(self) -> str:
        out = (
            f"Factor(alpha={self.alpha!r}, at={self.at!r}, logs={self.logs!r}, odd={self.odd!r}, "
            f"unit={self.unit!r}, lift={self.lift!r}"
        )
        return f"{out})" if self.shape is None else f"{out}, shape={self.shape!r})"

    @property
    def trivial(self) -> bool:
        return self.alpha == 0 and self.logs == 0 and not self.odd

    @property
    def singular(self) -> bool:
        """No finite value at its point: a negative exponent, a jump or a log without a power that cancels it."""
        return not self.lift and (self.alpha < 0 or (self.alpha == 0 and (self.odd or self.logs > 0)))

    @property
    def point(self) -> tuple[Fraction, Fraction]:
        return self.at, self.lift

    def moved(self, shift: Fraction) -> Factor:
        """The same factor with xi measured from shift."""
        at = exact(self.at - shift)
        if self.shape is not None:
            return replace(self, at=at)
        return Factor.of(self.alpha, at, self.logs, odd=self.odd, unit=self.unit, lift=self.lift)

    def reflected(self) -> Factor:
        """The factor seen with xi reversed: the step of its shape changes sign; a factor without one stays."""
        if self.shape is None:
            return self
        kind, h, *rest = self.shape
        return replace(self, shape=(kind, -h, *rest))

    def merged(self, other: Factor) -> Factor:
        """The product with a factor at the same point, whose logs have the same unit and whose shape is the same."""
        if self.logs and other.logs and self.unit != other.unit:
            raise ValueError(f"logs with the units {self.unit} and {other.unit} at one point do not merge")
        shape = joined_shape(self, other)
        unit = self.unit if self.logs else other.unit
        alpha, logs = tied(self.alpha + other.alpha), self.logs + other.logs
        return Factor.of(alpha, self.at, logs, odd=self.odd != other.odd, unit=unit, lift=self.lift, shape=shape)

    def canon(self) -> tuple[object, ...]:
        """The parts the moments depend on; the unit and the lift only where they are not 1 and 0, so older keys stay."""
        out: tuple[object, ...] = (str(self.alpha), str(self.at), self.logs, self.odd)
        out = out if self.unit == 1 else (*out, str(self.unit))
        out = out if not self.lift else (*out, ("lift", str(self.lift)))
        return out if self.shape is None else (*out, ("shape", *map(str, self.shape)))


def checked_shape(shape: object, logs: int, *, odd: bool, lift: Fraction, alpha: Fraction) -> Shape | None:
    """A shape of exact parts, on a complex point without logs or an odd version, with a step other than 0; an axis
    shape on a real point without logs, with -1 <= alpha < 0."""
    if shape is None:
        return None
    if not isinstance(shape, tuple) or not shape or SHAPES.get(shape[0]) != len(shape):
        raise ValueError(f"a shape is ('exp', h), ('de', h, t_at, c), ('expm1', h) or ('dem1', h, t_at), got {shape!r}")
    kind, h, *rest = shape
    h = exact(h)
    if kind in AXIS:
        if logs or lift or h == 0 or not -1 <= alpha < 0:
            raise ValueError("an axis shape needs a real point without logs, -1 <= alpha < 0 and a step h other than 0")
        return (kind, h, *map(exact, rest))  # ty: ignore[invalid-explicit-return]
    if logs or odd or not lift or h == 0:
        raise ValueError("a shape needs a complex point without logs or an odd version, and a step h other than 0")
    return (kind, h, *map(exact, rest))  # ty: ignore[invalid-explicit-return]


def axis(f: Factor) -> bool:
    """Whether a factor has an axis shape, whose value holds the map's derivative once."""
    return f.shape is not None and f.shape[0] in AXIS


def joined_shape(a: Factor, b: Factor) -> Shape | None:
    """The shape of a product at one point: a trivial factor takes the other's; others must have the same."""
    if a.shape == b.shape or b.trivial:
        return a.shape
    if a.trivial:
        return b.shape
    raise ValueError("factors of two shapes at one point do not merge")


def check_convergent(factor: Factor, sides: tuple[int, ...]) -> None:
    """The integral near the factor's point must exist, as a principal value for odd factors on both sides."""
    if factor.lift or factor.alpha > -1 or (factor.alpha == -1 and factor.odd and len(sides) == 2):  # noqa: PLR2004
        return
    raise ValueError(f"the local problem diverges: exponent {factor.alpha} at {factor.at} on sides {sides}")


@dataclass(frozen=True, init=False)
class Earlier:
    """An earlier site within reach: its factor (at its position), sides, stencil, order (0: the stencil size), the
    factors of its complex points, lifted off the axis, the outside points its own problem holds, its extra families
    (spec 9.4), the settled ones whose moments vanish, and its own problem where the engine cannot rebuild it."""

    factor: Factor
    sides: tuple[int, ...]
    stencil: tuple[int, ...]
    k: int
    lifted: tuple[Factor, ...]
    outside: tuple[Factor, ...]
    families: tuple[Factor, ...]
    settled: tuple[Factor, ...]
    extra: int  # its rows of xi^m past k, whose moments it takes as zero (spec 9.4)
    problem: Problem | None  # in its own frame: the engine takes its weights from it as they are
    carried: bool  # its weights are part of the site's, on the site's nodes

    def __init__(  # noqa: PLR0913
        self,
        factor: Factor,
        sides: Sequence[int],
        stencil: Sequence[int],
        k: int = 0,
        *,
        lifted: Sequence[Factor] = (),
        outside: Sequence[Factor] = (),
        families: Sequence[Factor] = (),
        settled: Sequence[Factor] = (),
        extra: int = 0,
        problem: Problem | None = None,
        carried: bool = False,
    ) -> None:
        stencil = tuple(operator.index(j) for j in stencil)
        k = k or len(stencil)
        if not 1 <= k <= len(stencil) or len(set(stencil)) != len(stencil):
            raise ValueError(f"an earlier site needs 1 <= k <= {len(stencil)} distinct stencil nodes, got k = {k}")
        if extra < 0 or (extra and not families):
            raise ValueError(f"an earlier site takes extra rows of xi^m only with families of its own, got {extra}")
        if carried and (problem is not None or families or settled):
            raise ValueError("a carried earlier site takes neither a problem of its own nor families")
        object.__setattr__(self, "factor", factor)
        object.__setattr__(self, "sides", canonical_sides(sides))
        object.__setattr__(self, "stencil", stencil)
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "lifted", check_lifted(lifted))
        object.__setattr__(self, "outside", merge(outside))
        object.__setattr__(self, "families", check_families(families))
        object.__setattr__(self, "settled", check_families(settled))
        object.__setattr__(self, "extra", int(extra))
        object.__setattr__(self, "problem", problem)
        object.__setattr__(self, "carried", bool(carried))
        check_convergent(factor, self.sides)
        if problem is not None and (problem.factor.alpha, problem.factor.logs, problem.sides) != (
            factor.alpha,
            factor.logs,
            self.sides,
        ):
            raise ValueError("an earlier site's own problem must have its factor and sides")

    @classmethod
    def of(  # noqa: PLR0913
        cls,
        problem: Problem,
        at: Fraction,
        stencil: Sequence[int],
        k: int,
        *,
        families: Sequence[Factor] = (),
        settled: Sequence[Factor] = (),
        extra: int = 0,
    ) -> Earlier:
        """The earlier site at `at` whose weights come from its own problem, as the planner built it (spec 9.4)."""
        lifted, outside = ([f.moved(-at) for f in fs] for fs in (problem.lifted, problem.outside))
        factor = problem.factor.moved(-at)
        return cls(
            factor,
            problem.sides,
            stencil,
            k,
            lifted=lifted,
            outside=outside,
            families=families,
            settled=settled,
            extra=extra,
            problem=problem,
        )

    def moved(self, shift: Fraction) -> Earlier:
        lifted, outside, families, settled = (
            tuple(f.moved(shift) for f in fs) for fs in (self.lifted, self.outside, self.families, self.settled)
        )
        return Earlier(
            self.factor.moved(shift),
            self.sides,
            self.stencil,
            self.k,
            lifted=lifted,
            outside=outside,
            families=families,
            settled=settled,
            extra=self.extra,
            problem=self.problem,
            carried=self.carried,
        )

    def canon(self) -> tuple[object, ...]:
        out: tuple[object, ...] = (self.factor.canon(), self.sides, self.stencil, self.k)
        out = (*out, tuple(f.canon() for f in self.lifted)) if self.lifted else out
        out = (*out, ("outside", tuple(f.canon() for f in self.outside))) if self.outside else out
        out = (*out, ("families", tuple(f.canon() for f in self.families))) if self.families else out
        out = (*out, ("settled", tuple(f.canon() for f in self.settled))) if self.settled else out
        out = (*out, ("extra", self.extra)) if self.extra else out
        out = (*out, ("carried",)) if self.carried else out
        return (*out, ("problem", self.problem.key)) if self.problem is not None else out


def check_families(factors: Sequence[Factor]) -> tuple[Factor, ...]:
    """Extra families of the data: real points, each one family, in the order given."""
    if any(f.lift or f.trivial or f.odd for f in factors):
        raise ValueError("an extra family needs a real point, no odd version and an exponent or a log")
    return tuple(factors)


def check_lifted(factors: Sequence[Factor]) -> tuple[Factor, ...]:
    """The factors of a site's complex points, merged: each must lie off the axis."""
    if any(not f.lift for f in factors):
        raise ValueError("the factors of complex points need a lift above 0")
    return merge(factors)


def summed(
    sides: Sequence[int],
    earlier: Sequence[tuple[Fraction, Sequence[int]]],
) -> tuple[float | Fraction, float | Fraction]:
    """The range that a site with these sides sums over, cut at the one-sided earlier sites (position, sides)."""
    lo: float | Fraction = -float("inf") if -1 in sides else Fraction(0)
    hi: float | Fraction = float("inf") if 1 in sides else Fraction(0)
    for at, on in earlier:
        if len(on) == 1 and at != 0:  # one at the site itself shares its sides
            lo, hi = (max(lo, at), hi) if at < 0 else (lo, min(hi, at))
    return lo, hi


def merge(factors: Sequence[Factor]) -> tuple[Factor, ...]:
    """Factors at the same point multiplied, trivial ones dropped, sorted by position."""
    if len(factors) <= 1:  # the planner merges single factors often
        return tuple(f for f in factors if not f.trivial)
    at: dict[tuple[Fraction, Fraction], Factor] = {}
    for f in factors:
        at[f.point] = at[f.point].merged(f) if f.point in at else f
    return tuple(at[p] for p in sorted(at) if not at[p].trivial)


def quotient(a: Sequence[Factor], b: Sequence[Factor]) -> list[Factor]:
    """The factors of a over those of b, point by point: b holds no log that a lacks. A point of b that a lacks has a
    trivial factor in a, as where a family cancels the factor of a kernel. An axis shape divides only by itself."""
    mine = {f.point: f for f in merge(a)}
    out = dict(mine)
    for f in merge(b):
        g = mine.get(f.point)
        if axis(f) or (g is not None and axis(g)):
            if g != f:
                raise ValueError(f"an earlier site holds the factor {f} at {f.at}, the site {g}: they do not divide")
            del out[f.point]
            continue
        if g is None:  # merge drops the factors that cancel
            g = Factor(0, f.at, lift=f.lift, shape=f.shape)
        if g.logs < f.logs or (f.logs and g.logs > f.logs and g.unit != f.unit):
            raise ValueError(f"an earlier site holds the factor {f} at {f.at}, which the site does not hold")
        out[f.point] = Factor(
            g.alpha - f.alpha,
            g.at,
            g.logs - f.logs,
            odd=g.odd != f.odd,
            unit=g.unit,
            lift=g.lift,
            shape=joined_shape(g, f),
        )
    return [f for f in out.values() if not f.trivial]


@dataclass(frozen=True, init=False)
class Problem:
    """One site's problem (spec Section 9.1): its factor, node offset theta, sides, earlier sites, outside points and
    the factors of its own complex points. Positions are in steps from the site, and the earlier sites are listed in
    the order they are corrected."""

    factor: Factor
    theta: Fraction
    sides: tuple[int, ...]
    earlier: tuple[Earlier, ...]
    outside: tuple[Factor, ...]
    lifted: tuple[Factor, ...]
    family: Factor | None  # the extra family of a row of mixed weights, at a point other than the site's (spec 9.4)

    def __init__(  # noqa: PLR0913
        self,
        factor: Factor | None = None,
        theta: Number = 0,
        sides: Sequence[int] = (1, -1),
        earlier: Sequence[Earlier] = (),
        outside: Sequence[Factor] = (),
        *,
        lifted: Sequence[Factor] = (),
        family: Factor | None = None,
    ) -> None:
        own = Factor(0) if factor is None else factor
        if own.point != (0, 0):
            raise ValueError("the site's own factor must be at 0, on the axis")
        theta = exact(theta)
        if not 0 <= theta < 1:
            raise ValueError(f"theta must lie in [0, 1), got {theta}")
        merged = merge(outside)
        for f in (f for f in merged if f.point == (0, 0)):
            own = own.merged(f)
        if family is not None and check_families([family]) and family.point == (0, 0):
            own, family = own.merged(family), None  # the problem of a plain site, whose moments it shares
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "factor", own)
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "sides", canonical_sides(sides))
        object.__setattr__(self, "earlier", tuple(earlier))
        object.__setattr__(self, "outside", tuple(f for f in merged if f.point != (0, 0)))
        object.__setattr__(self, "lifted", check_lifted(lifted))
        check_convergent(
            functools.reduce(Factor.merged, (e.factor for e in self.earlier if e.factor.at == 0), own),
            self.sides,
        )
        self.check_positions()
        if self.kind == "later":
            applied = [e for e in self.earlier if e.problem is None and not e.carried]
            if any(f not in self.outside for e in applied for f in e.outside):
                raise ValueError("an earlier site holds an outside point that the site does not hold")
            if any(e.problem.theta != (self.theta - e.factor.at) % 1 for e in self.earlier if e.problem is not None):
                raise ValueError("an earlier site's own problem has other nodes than the site's")
            self.check_nodes()

    def check_nodes(self) -> None:
        for i, e in enumerate(self.earlier):
            p = e.factor.at
            rest = self.rest(i)
            for j in e.stencil:
                x = p + j + (self.theta - p) % 1
                if any(f.at == x and f.singular for f in rest):
                    raise ValueError(
                        f"node {j} of the earlier site at {p} lies on the point {x}, where a factor has no finite value",
                    )

    def check_positions(self) -> None:
        points = [e.factor.at for e in self.earlier]
        groups: dict[Fraction, list[Earlier]] = {}
        for e in self.earlier:
            groups.setdefault(e.factor.at, []).append(e)
        for at, group in groups.items():  # stored sites can share a point, and the site's own, on the same sides
            sides = {e.sides for e in group} | ({self.sides} if at == 0 else set())
            if (len(group) > 1 or at == 0) and (any(e.problem is None for e in group) or len(sides) > 1):
                raise ValueError("earlier sites must be distinct from each other and from the site")
            if sum(not e.factor.trivial for e in group) > 1:
                raise ValueError(f"the earlier sites at {at} hold more than one factor there")
        for e in self.earlier:
            if e.factor.at and -sign(e.factor.at) not in e.sides:
                raise ValueError(f"the site lies outside the support of the earlier site at {e.factor.at}")
        lo, hi = self.range
        if any(not lo <= p <= hi for p in points):
            raise ValueError("an earlier site lies outside the summed range")
        if any(lo <= f.at <= hi for f in self.outside if not f.lift):
            raise ValueError("an outside point lies in the summed range: it is a site of its own")
        if any(lo <= f.at <= hi and f.at not in points for f in self.families):
            raise ValueError("a family lies in the summed range away from the sites: its point is a site of its own")

    @property
    def families(self) -> tuple[Factor, ...]:
        """The family of a row of mixed weights, if any, as a tuple."""
        return () if self.family is None else (self.family,)

    def with_family(self, family: Factor) -> Problem:
        """The problem of a row of mixed weights: the same, times the family (spec 9.4)."""
        return Problem(
            self.factor,
            self.theta,
            self.sides,
            self.earlier,
            self.outside,
            lifted=self.lifted,
            family=family,
        )

    @property
    def range(self) -> tuple[float | Fraction, float | Fraction]:
        """The summed range: the site's sides, cut at the one-sided earlier sites."""
        return summed(self.sides, [(e.factor.at, e.sides) for e in self.earlier])

    @cached_property
    def whole(self) -> tuple[Factor, ...]:
        """All the factors the problem holds: its own, its complex points' and the product, merged."""
        return merge([self.factor, *self.lifted, *self.product])

    def rest(self, idx: int) -> list[Factor]:
        """The factors that the problem holds and the earlier site idx does not, with the family of a row (spec 9.1)."""
        e = self.earlier[idx]
        if e.problem is not None:
            return [*quotient(self.whole, [f.moved(-e.factor.at) for f in e.problem.whole]), *self.families]
        rest = [self.factor, *self.lifted, *(f for x in self.earlier[idx + 1 :] for f in (x.factor, *x.lifted))]
        return rest + [f for f in self.outside if f not in e.outside] + list(self.families)

    @cached_property
    def product(self) -> tuple[Factor, ...]:
        """The factors of the earlier sites, their complex points and the outside points, merged: all that a grid end
        holds."""
        return merge([*(f for e in self.earlier for f in (e.factor, *e.lifted)), *self.outside])

    @cached_property
    def logged(self) -> tuple[Factor, ...]:
        """The factors with logs in the order of the canon, which orders the tuples of log powers of the weights."""
        if self.kind == "boundary":
            factors = list(self.product)
        else:
            factors = [self.factor, *(e.factor for e in self.earlier), *self.outside]
            factors += [*self.lifted, *(f for e in self.earlier for f in e.lifted)]
        return tuple(f for f in factors if f.logs)

    def reduced(self, logs: Sequence[int]) -> Problem:
        """The problem with the log powers of its logged factors set to logs, in the order of logged."""
        if len(logs) != len(self.logged):
            raise ValueError(f"expected {len(self.logged)} log powers, got {len(logs)}")
        return put_logs(self, {f.point: q for f, q in zip(self.logged, logs, strict=True)})

    @cached_property
    def kind(self) -> str:
        """universal, outside (outside points or complex points only), boundary (a grid end holding outside points on
        its summed side only, after earlier sites it does not carry or complex ones far off the axis alone) or later."""
        ahead = all(self.sides[0] * f.at >= 0 for f in (*self.outside, *self.families))  # or straight above the end
        alone = bool(self.outside) and all(f.lift for f in self.outside)
        stored = any(e.problem is not None for e in self.earlier)  # the earlier sites sum over the range alone
        carried = any(e.carried for e in self.earlier)  # the moments of the complement need their own weights
        end = self.factor.trivial and len(self.sides) == 1 and ahead and not self.lifted and not stored and not carried
        if end and (self.earlier or alone):
            return "boundary"
        if not self.earlier:
            return "outside" if self.outside or self.lifted or self.families or self.factor.shape else "universal"
        return "later"

    def canon(self) -> tuple[object, ...]:
        """The parts the moments depend on. A grid end depends only on the product of the earlier factors."""
        family = (("family", self.family.canon()),) if self.family else ()
        if self.kind == "boundary":
            return ("boundary", str(self.theta), self.sides, tuple(f.canon() for f in self.product), *family)
        earlier = tuple(e.canon() for e in self.earlier)
        outside = tuple(f.canon() for f in self.outside)
        out = (self.kind, self.factor.canon(), str(self.theta), self.sides, earlier, outside)
        out = (*out, tuple(f.canon() for f in self.lifted)) if self.lifted else out
        return (*out, *family)

    @cached_property
    def key(self) -> str:
        return hashlib.sha256(repr((RULE, FORMAT, *self.canon())).encode()).hexdigest()


def put_logs(problem: Problem, power: dict[tuple[Fraction, Fraction], int]) -> Problem:
    """The problem with each factor with logs at a point of power taking that log power, in stored problems too."""

    def put(f: Factor) -> Factor:  # a grid end keeps the logs of outside points that only earlier sites hold
        logs = power.get(f.point, f.logs)
        return Factor(f.alpha, f.at, logs, odd=f.odd, unit=f.unit, lift=f.lift) if f.logs else f

    def stored(e: Earlier) -> Problem | None:
        moved = {(a - e.factor.at, lift): q for (a, lift), q in power.items()}
        return None if e.problem is None else put_logs(e.problem, moved)

    earlier = [
        Earlier(
            put(e.factor),
            e.sides,
            e.stencil,
            e.k,
            lifted=list(map(put, e.lifted)),
            outside=list(map(put, e.outside)),
            families=e.families,
            settled=e.settled,
            extra=e.extra,
            problem=stored(e),
            carried=e.carried,
        )
        for e in problem.earlier
    ]
    outside, lifted = [put(f) for f in problem.outside], [put(f) for f in problem.lifted]
    return Problem(
        put(problem.factor),
        problem.theta,
        problem.sides,
        earlier,
        outside,
        lifted=lifted,
        family=problem.family,
    )


if not TYPE_CHECKING and os.environ.get("OPENCONV_PURE") != "1":  # the compiled classes; those above are the reference
    from openconv.weights._problem import (
        Earlier,
        Factor,
        Problem,
        check_convergent,
        check_families,
        check_lifted,
        merge,
    )
