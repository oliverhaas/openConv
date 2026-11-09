"""Linear solves (spec Sections 4.1 and 4.3): the weights d_j with sum_j d_j (j + theta)^m = -Z_m for m < k, and the
mixed weights, exact for extra families of the data too."""

import functools
import math
from copy import replace
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from mpmath.libmp import from_man_exp

from openconv._core.moments import MAX_PREC, MAX_SYSTEM, System, system
from openconv.weights import routes
from openconv.weights.problem import Factor, Number, exact
from openconv.weights.routes import CTX, LOCK, Mp, num, value

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

MAX_SOLVERS = 64  # factored systems of mixed weights kept: a later site reuses an earlier site's for each of its rows
SINGULAR = 1e30  # from singular systems only: regular ones reach 4e17 in check V and 1e23 in plans
CHECK = 133  # bits: a square system whose determinant moves at this much more precision is singular
MOVED = 1e-3  # relative: singular ones move by 1e39 or more in check U, regular ones by 1e-59 at k <= 7, 4e-16 at 19

type Row = tuple[Factor | None, int]  # xi^m, times a family with one log power where not None


class SingularError(ValueError):
    """A system of mixed weights that is singular at the precision of the solve."""


def solve(moments: Sequence[Mp], stencil: Sequence[int], theta: Number, k: int | None = None) -> list[Mp]:
    """The weights on the stencil, in the context's precision; minimum-norm when k is below the stencil size. In C
    unless routes.COMPILED is off or a limit is passed (core design 8.32)."""
    k = len(stencil) if k is None else k
    if len(set(stencil)) != len(stencil):
        raise ValueError(f"the stencil nodes must be distinct, got {tuple(stencil)}")
    if not 1 <= k <= min(len(stencil), len(moments)):
        raise ValueError(f"k must lie in 1..{min(len(stencil), len(moments))} for this stencil, got {k}")
    theta = exact(theta)
    if fits(k, len(stencil), CTX.prec):
        found = compiled(tuple((None, m) for m in range(k)), tuple(j + theta for j in stencil), CTX.prec, 0)
        if found is None:
            raise ZeroDivisionError("matrix is numerically singular")
        return found(moments[:k])
    with LOCK:  # lu_solve raises the precision while it runs
        a = CTX.matrix([[num(j + theta) ** m for j in stencil] for m in range(k)])
        b = CTX.matrix([-z for z in moments[:k]])
        if k == len(stencil):
            return list(CTX.lu_solve(a, b))
        return list(a.T * CTX.lu_solve(a * a.T, b))


def polynomial(d: Fraction, at: Fraction, nodes: Sequence[Fraction]) -> bool:
    """|xi - at|^d is a polynomial on the nodes: d an even whole number, or a whole one with every node on one side."""
    if d < 0 or d.denominator != 1:
        return False
    return d % 2 == 0 or all(x >= at for x in nodes) or all(x <= at for x in nodes)


def rows(families: Sequence[Factor], k: int, nodes: Sequence[Fraction], extra: int = 0) -> tuple[Row, ...]:
    """The conditions of mixed weights of order k (spec 4.3): xi^m for m < k + extra, and each family with every log
    power up to its own times xi^m for m < k - gamma, but none that other conditions imply on the nodes."""
    single = list(dict.fromkeys(replace(f, logs=i) for f in families for i in range(f.logs + 1)))
    out: list[Row] = [(None, m) for m in range(k + extra)]
    for g in single:  # none that is a polynomial times 1 or times a lower family at its point with its log power
        lower = [h.alpha for h in single if h.point == g.point and h.logs == g.logs and h.alpha < g.alpha]
        if not any(polynomial(g.alpha - a, g.at, nodes) for a in (lower if g.logs else [*lower, Fraction(0)])):
            out += [(g, m) for m in range(math.ceil(k - g.alpha))]
    return tuple(out)


def targets(found: Mapping[Factor | None, Sequence[Mp]], conditions: Sequence[Row], k: int) -> list[Mp]:
    """The moments of the conditions, but zero for xi^m from m = k on: there the weights add nothing to the error of
    the smooth part (spec 9.4)."""
    return [CTX.zero if f is None and m >= k else found[f][m] for f, m in conditions]


def quiet(settled: Sequence[Factor]) -> set[Factor]:
    """The rows of settled families, each log power: earlier sites made the rule exact for them, so their moments
    vanish."""
    return {replace(f, logs=i) for f in settled for i in range(f.logs + 1)}


@dataclass(frozen=True)
class Solver:
    """A system of mixed weights, factored: its rows scaled to their largest entry, and the LU factors of the square
    system or of its Gram matrix. Then each set of moments costs two triangular solves."""

    scaled: Mp  # a CTX matrix, rows by nodes
    scales: tuple[Mp, ...]
    lu: tuple[Mp, list[int]]

    def __call__(self, moments: Sequence[Mp]) -> list[Mp]:
        """The weights for Z of each row, at the precision the solver was built at, as lu_solve and solve()."""
        with CTX.extraprec(10):
            b = CTX.matrix([-z / s for z, s in zip(moments, self.scales, strict=True)])
            y = CTX.U_solve(self.lu[0], CTX.L_solve(self.lu[0], b, self.lu[1]))
        if self.scaled.rows == self.scaled.cols:
            return list(y)
        return list(self.scaled.T * y)


def pair(z: Mp) -> tuple[int, int]:
    """A number as (mantissa, exponent), exactly; ArithmeticError where it is not finite."""
    sign, man, exp, _ = CTX.convert(z)._mpf_
    if not man and exp:
        raise ArithmeticError("a moment of the solve is not finite")
    return -man if sign else man, exp


def number(found: tuple[int, int]) -> Mp:
    """A (mantissa, exponent) pair as an mpf, exactly."""
    return CTX.make_mpf(from_man_exp(*found))


@dataclass(frozen=True)
class Compiled:
    """A system of weights factored in C by moments.system, as Solver: two triangular solves for each set of moments
    (core design 8.32)."""

    system: System
    scales: tuple[Mp, ...]

    def __call__(self, moments: Sequence[Mp]) -> list[Mp]:
        """The weights for Z of each row: at prec + 10 bits for a square system and at prec for others, as Solver."""
        return [number(d) for d in self.system.solve([pair(z) for z in moments])]


def fits(rows: int, nodes: int, prec: int) -> bool:
    """Whether a system of this size and precision is solved in C."""
    return routes.COMPILED and prec <= MAX_PREC and rows <= nodes <= MAX_SYSTEM


@functools.lru_cache(maxsize=MAX_SOLVERS)
def compiled(conditions: tuple[Row, ...], nodes: tuple[Fraction, ...], prec: int, check: int) -> Compiled | None:
    """The system of the conditions on the nodes factored in C at prec bits: scaled and checked as solver where check
    is above 0, as solve where it is 0; None where it is singular."""
    parts = tuple((None if f is None else (f.at, f.alpha, f.logs, f.unit, f.lift, f.odd), m) for f, m in conditions)
    found = system(parts, nodes, prec, check, MOVED)
    if found is None:
        return None
    return Compiled(found, tuple(number(s) for s in found.scales))


def scaled_rows(conditions: tuple[Row, ...], nodes: tuple[Fraction, ...]) -> tuple[Mp, list[Mp]]:
    """The matrix of the conditions on the nodes, each row divided by its largest entry, and those entries."""
    a = CTX.matrix(  # xi^m, times the family, which is 0 on its point for alpha > 0
        [[num(x) ** m * (CTX.one if f is None else value([f], num(x))) for x in nodes] for f, m in conditions],
    )
    scales = []
    for i in range(a.rows):
        s = max(abs(a[i, j]) for j in range(a.cols))
        scales.append(s)
        for j in range(a.cols):
            a[i, j] /= s
    return a, scales


def determinant(a: Mp) -> Mp | None:
    """The absolute determinant of a square matrix from its LU factors, None where LU fails. Unlike a single pivot,
    no tie that rounding breaks between rows changes it."""
    try:
        lu, _ = CTX.LU_decomp(a.copy())
    except ZeroDivisionError:
        return None
    return abs(CTX.fprod(lu[i, i] for i in range(lu.rows)))


def solver(conditions: tuple[Row, ...], nodes: tuple[Fraction, ...], prec: int) -> Solver | Compiled | None:
    """The factored system of the conditions on the nodes at prec bits, or None where it is singular: a square one
    whose determinant moves with the precision (spec 9.4). In C unless routes.COMPILED is off or a limit is passed."""
    if fits(len(conditions), len(nodes), prec):
        return compiled(conditions, nodes, prec, CHECK)
    return factored(conditions, nodes, prec)


@functools.lru_cache(maxsize=MAX_SOLVERS)
def factored(conditions: tuple[Row, ...], nodes: tuple[Fraction, ...], prec: int) -> Solver | None:
    """solver in mpmath; a row of zeros is singular too."""
    with LOCK, CTX.workprec(prec):
        try:
            a, scales = scaled_rows(conditions, nodes)
            g = a if a.rows == a.cols else a * a.T
            with CTX.extraprec(10):
                lu = CTX.LU_decomp(g.copy())
        except ZeroDivisionError:
            return None
        if a.rows == a.cols:
            with CTX.extraprec(CHECK):
                fine = determinant(scaled_rows(conditions, nodes)[0])
            coarse = determinant(a)
            if fine is None or coarse is None or abs(coarse - fine) > MOVED * fine:
                return None
        return Solver(a, tuple(scales), lu)


def mixed(rows_moments: Sequence[Mp], conditions: Sequence[Row], nodes: Sequence[Fraction]) -> tuple[list[Mp], Mp]:
    """Mixed weights on the nodes from Z of each row, at the context's precision, and how many times they amplify the
    rounding of the samples: their largest over the largest scaled Z, or over 1 where all are smaller."""
    found = solver(tuple(conditions), tuple(nodes), CTX.prec)
    if found is None:
        raise SingularError("the system of mixed weights is singular: a wider stencil takes it")
    out = found(rows_moments)
    scaled = (abs(z / s) for z, s in zip(rows_moments, found.scales, strict=True))
    amplification = max(abs(d) for d in out) / max(CTX.one, *scaled)
    if amplification > SINGULAR:
        raise SingularError(
            f"the mixed weights amplify the rounding of the samples {CTX.nstr(amplification, 3)} times: the system is"
            " singular",
        )
    return out, amplification
