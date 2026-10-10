"""Local problems of the weight engine (spec Section 9.1), in grid units and exact arithmetic."""

import hashlib
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from numbers import Rational, Real
from typing import TYPE_CHECKING

import numpy as np

from openconv.checks import count

if TYPE_CHECKING:
    from collections.abc import Sequence

RULE = "trapezoid"
FORMAT = 2
SIDES = ((1,), (-1,), (1, -1))
MAX_LOGS = 10  # log factors at one point: kernels need 1 or 2, and the order test at an end holds up to 12
MAX_LOG_SETS = (MAX_LOGS + 1) ** 2  # weight sets of one site, one for each tuple of log powers: two points at MAX_LOGS
TIE = 1e-9  # exponents and their sums this near each other are equal
type Number = float | Fraction | np.integer | np.floating  # exact() takes each of them exactly


def exact(x: object) -> Fraction:
    """A real number as an exact fraction; floats convert exactly."""
    if type(x) is Fraction:  # the planner's own numbers, which the checks below would take 3 us each to pass
        return x
    if isinstance(x, bool):
        raise TypeError("expected a real number, got bool")
    if isinstance(x, Rational):
        return Fraction(int(x.numerator), int(x.denominator))
    if isinstance(x, Real):
        return Fraction(float(x))
    raise TypeError(f"expected a real number, got {type(x).__name__}")


def tied(alpha: Fraction) -> Fraction:
    """alpha, or the integer within TIE of it: the floats -0.3 and -0.7 add up to -1 + 5.6e-17 exactly."""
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
    """

    alpha: Fraction  # tied: sums that miss an integer by rounding take that integer
    at: Fraction
    logs: int
    odd: bool
    unit: Fraction
    lift: Fraction

    def __init__(  # noqa: PLR0913
        self,
        alpha: Number,
        at: Number = 0,
        logs: int = 0,
        *,
        odd: bool = False,
        unit: Number = 1,
        lift: Number = 0,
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
        return Factor(self.alpha, self.at - shift, self.logs, odd=self.odd, unit=self.unit, lift=self.lift)

    def merged(self, other: Factor) -> Factor:
        """The product with a factor at the same point, whose logs have the same unit."""
        if self.logs and other.logs and self.unit != other.unit:
            raise ValueError(f"logs with the units {self.unit} and {other.unit} at one point do not merge")
        unit = self.unit if self.logs else other.unit
        alpha, logs = self.alpha + other.alpha, self.logs + other.logs
        return Factor(alpha, self.at, logs, odd=self.odd != other.odd, unit=unit, lift=self.lift)

    def canon(self) -> tuple[object, ...]:
        """The parts the moments depend on; the unit and the lift only where they are not 1 and 0, so older keys stay."""
        out: tuple[object, ...] = (str(self.alpha), str(self.at), self.logs, self.odd)
        out = out if self.unit == 1 else (*out, str(self.unit))
        return out if not self.lift else (*out, ("lift", str(self.lift)))


def check_convergent(factor: Factor, sides: tuple[int, ...]) -> None:
    """The integral near the factor's point must exist, as a principal value for odd factors on both sides."""
    if factor.lift or factor.alpha > -1 or (factor.alpha == -1 and factor.odd and len(sides) == 2):  # noqa: PLR2004
        return
    raise ValueError(f"the local problem diverges: exponent {factor.alpha} at {factor.at} on sides {sides}")


@dataclass(frozen=True, init=False)
class Earlier:
    """An earlier site within reach: its factor (at its position), sides, stencil, order (0: the stencil size), the
    factors of its complex points, lifted off the axis, and the outside points that its own problem holds."""

    factor: Factor
    sides: tuple[int, ...]
    stencil: tuple[int, ...]
    k: int
    lifted: tuple[Factor, ...]
    outside: tuple[Factor, ...]

    def __init__(  # noqa: PLR0913
        self,
        factor: Factor,
        sides: Sequence[int],
        stencil: Sequence[int],
        k: int = 0,
        *,
        lifted: Sequence[Factor] = (),
        outside: Sequence[Factor] = (),
    ) -> None:
        stencil = tuple(int(j) for j in stencil)
        k = k or len(stencil)
        if not 1 <= k <= len(stencil) or len(set(stencil)) != len(stencil):
            raise ValueError(f"an earlier site needs 1 <= k <= {len(stencil)} distinct stencil nodes, got k = {k}")
        object.__setattr__(self, "factor", factor)
        object.__setattr__(self, "sides", canonical_sides(sides))
        object.__setattr__(self, "stencil", stencil)
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "lifted", check_lifted(lifted))
        object.__setattr__(self, "outside", merge(outside))
        check_convergent(factor, self.sides)

    def moved(self, shift: Fraction) -> Earlier:
        lifted, outside = (tuple(f.moved(shift) for f in fs) for fs in (self.lifted, self.outside))
        return Earlier(self.factor.moved(shift), self.sides, self.stencil, self.k, lifted=lifted, outside=outside)

    def canon(self) -> tuple[object, ...]:
        out: tuple[object, ...] = (self.factor.canon(), self.sides, self.stencil, self.k)
        out = (*out, tuple(f.canon() for f in self.lifted)) if self.lifted else out
        return (*out, ("outside", tuple(f.canon() for f in self.outside))) if self.outside else out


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
        if len(on) == 1:
            lo, hi = (max(lo, at), hi) if at < 0 else (lo, min(hi, at))
    return lo, hi


def merge(factors: Sequence[Factor]) -> tuple[Factor, ...]:
    """Factors at the same point multiplied, trivial ones dropped, sorted by position."""
    at: dict[tuple[Fraction, Fraction], Factor] = {}
    for f in factors:
        at[f.point] = at[f.point].merged(f) if f.point in at else f
    return tuple(at[p] for p in sorted(at) if not at[p].trivial)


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

    def __init__(  # noqa: PLR0913
        self,
        factor: Factor | None = None,
        theta: Number = 0,
        sides: Sequence[int] = (1, -1),
        earlier: Sequence[Earlier] = (),
        outside: Sequence[Factor] = (),
        *,
        lifted: Sequence[Factor] = (),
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
        object.__setattr__(self, "factor", own)
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "sides", canonical_sides(sides))
        object.__setattr__(self, "earlier", tuple(earlier))
        object.__setattr__(self, "outside", tuple(f for f in merged if f.point != (0, 0)))
        object.__setattr__(self, "lifted", check_lifted(lifted))
        check_convergent(own, self.sides)
        self.check_positions()
        if self.kind == "later":
            if any(f not in self.outside for e in self.earlier for f in e.outside):
                raise ValueError("an earlier site holds an outside point that the site does not hold")
            self.check_nodes()

    def check_nodes(self) -> None:
        for i, e in enumerate(self.earlier):
            p = e.factor.at
            rest = (self.factor, *(x.factor for x in self.earlier[i + 1 :]))
            rest += tuple(f for f in self.outside if f not in e.outside)
            for j in e.stencil:
                x = p + j + (self.theta - p) % 1
                if any(f.at == x and f.singular for f in rest):
                    raise ValueError(
                        f"node {j} of the earlier site at {p} lies on the point {x}, where a factor has no finite value",
                    )

    def check_positions(self) -> None:
        points = [e.factor.at for e in self.earlier]
        if 0 in points or len(set(points)) != len(points):
            raise ValueError("earlier sites must be distinct from each other and from the site")
        for e in self.earlier:
            if -sign(e.factor.at) not in e.sides:
                raise ValueError(f"the site lies outside the support of the earlier site at {e.factor.at}")
        lo, hi = self.range
        if any(not lo <= p <= hi for p in points):
            raise ValueError("an earlier site lies outside the summed range")
        if any(lo <= f.at <= hi for f in self.outside if not f.lift):
            raise ValueError("an outside point lies in the summed range: it is a site of its own")

    @property
    def range(self) -> tuple[float | Fraction, float | Fraction]:
        """The summed range: the site's sides, cut at the one-sided earlier sites."""
        return summed(self.sides, [(e.factor.at, e.sides) for e in self.earlier])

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
        power = {f.point: q for f, q in zip(self.logged, logs, strict=True)}

        def put(f: Factor) -> Factor:  # a grid end keeps the logs of outside points that only earlier sites hold
            logs = power.get(f.point, f.logs)
            return Factor(f.alpha, f.at, logs, odd=f.odd, unit=f.unit, lift=f.lift) if f.logs else f

        earlier = [
            Earlier(
                put(e.factor),
                e.sides,
                e.stencil,
                e.k,
                lifted=list(map(put, e.lifted)),
                outside=list(map(put, e.outside)),
            )
            for e in self.earlier
        ]
        outside, lifted = [put(f) for f in self.outside], [put(f) for f in self.lifted]
        return Problem(put(self.factor), self.theta, self.sides, earlier, outside, lifted=lifted)

    @cached_property
    def kind(self) -> str:
        """universal, outside (outside points or complex points only), boundary (a grid end holding outside points on
        its summed side only, after earlier sites or complex ones far off the axis alone) or later."""
        ahead = all(self.sides[0] * f.at >= 0 for f in self.outside)  # a complex point can lie straight above the end
        alone = bool(self.outside) and all(f.lift for f in self.outside)
        if self.factor.trivial and len(self.sides) == 1 and ahead and not self.lifted and (self.earlier or alone):
            return "boundary"
        if not self.earlier:
            return "outside" if self.outside or self.lifted else "universal"
        return "later"

    def canon(self) -> tuple[object, ...]:
        """The parts the moments depend on. A grid end depends only on the product of the earlier factors."""
        if self.kind == "boundary":
            return ("boundary", str(self.theta), self.sides, tuple(f.canon() for f in self.product))
        earlier = tuple(e.canon() for e in self.earlier)
        outside = tuple(f.canon() for f in self.outside)
        out = (self.kind, self.factor.canon(), str(self.theta), self.sides, earlier, outside)
        return (*out, tuple(f.canon() for f in self.lifted)) if self.lifted else out

    @cached_property
    def key(self) -> str:
        return hashlib.sha256(repr((RULE, FORMAT, *self.canon())).encode()).hexdigest()
