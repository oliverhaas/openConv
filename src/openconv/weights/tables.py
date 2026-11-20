"""Weights of a local problem (spec Section 9.3): solved from its moments, from rows in 1/n from 32 c steps on, with c
set by the far factors, or at a grid end after far complex points from a folded series."""

import itertools
import math
import operator
import os
from copy import replace
from fractions import Fraction
from functools import lru_cache, partial
from typing import TYPE_CHECKING

import numpy as np

from openconv._core.keys import encode
from openconv.weights import routes, stored
from openconv.weights.cache import moments
from openconv.weights.problem import FORMAT, RULE, Earlier, Factor, Problem
from openconv.weights.routes import CTX, LOCK, Mp, expansion, first_node, hurwitz, num, value
from openconv.weights.solve import solve

if TYPE_CHECKING:
    from collections.abc import Sequence

ROWS = 35  # rows at x = 1/n = i/(1024 c), i = 0, ..., 34, with c from spacing()
REFERENCE = 1024
DEGREE = 5
FIRST_ROW_GAP = 32  # times c: tables in n run up to n = 32 c - 1
FOLD_GAP = 12  # the least distance of the points whose series a grid end folds, on its summed side or above it
FOLD_TERMS = 40  # Lorentzian terms fall like (m + r)! / (2 pi rho)^(m + r): 2e-21 of the weights at rho = 12, k = 19
FOLD_DIGITS = 25  # the fall of the majorant to term FOLD_TERMS that folds: the weights at k = 19 then keep 1e-20
FOLD_PREC = 128  # bits of the Taylor coefficients whose fall decides the fold of a 'de' shape (M9d4)
MAX_FOLD_SETS = 4096  # fold decisions kept, one per product and summed side
TINY, BIG = np.finfo(float).tiny, np.finfo(float).max  # the normal floats
_ROWS: dict[tuple[str, tuple[int, ...], int], list[list[Mp]]] = {}
_FLOAT_ROWS: dict[bytes, tuple[tuple[int], np.ndarray]] = {}
_BASES: dict[tuple[Fraction, int, tuple[int, ...], int], list[list[Mp]]] = {}
_SPACINGS: dict[bytes, int] = {}
_SPACED: dict[tuple[str | None, tuple[tuple[Fraction, Fraction, int, bool], ...]], int] = {}


def far_points(problem: Problem) -> tuple[Factor, ...]:
    """The points that set the gap of a problem with rows: outside points, or the one factor that a grid end holds.

    Complex points and shapes have no rows.
    """
    if any(f.lift or f.shape for f in (problem.factor, *problem.outside, *problem.lifted, *problem.product)):
        return ()
    if problem.kind == "outside":
        return problem.outside
    if problem.kind == "boundary" and len(problem.product) == 1:
        return problem.product
    return ()


def gap(problem: Problem) -> Fraction:
    """Steps to the nearest far point, 0 without far points."""
    return min((abs(f.at) for f in far_points(problem)), default=Fraction(0))


def row(problem: Problem, x: Fraction) -> Problem:
    """The problem with its far points moved to the gap 1/x; at x = 0 the universal one (spec 9.3). A grid end holds
    its point beyond a range end halfway there.

    Their logs take the moved distance as unit, so that the moments are smooth in x.
    """
    shape = gap(problem)
    moved = tuple(replace(f, at=f.at / shape / x, unit=abs(f.at / shape / x)) for f in far_points(problem)) if x else ()
    if problem.kind == "outside" or not moved:
        return Problem(problem.factor, problem.theta, problem.sides, outside=moved)
    end = Earlier(Factor(0, moved[0].at / 2), (-problem.sides[0],), [0])
    return Problem(Factor(0), problem.theta, problem.sides, (end,), moved)


def first_row(problem: Problem) -> int:
    """1 with a log at a far point, which is 0 at the site in the units of the rows, so that row 0 is 0; else 0."""
    return 1 if any(f.logs for f in far_points(problem)) else 0


def scale(problem: Problem) -> Mp:
    """The far factors at the site without their logs, by which the rows are divided."""
    return value([replace(f, logs=0) for f in far_points(problem)], CTX.zero)


def taylor(problem: Problem) -> list[Mp]:
    """The Taylor coefficients up to the sixth of the far factors in xi / gap, scaled and with logs as in the rows."""
    shape = gap(problem)
    out = [CTX.one] + [CTX.zero] * (DEGREE + 1)
    for f in far_points(problem):
        d = abs(f.at / shape)
        e = expansion(replace(f, unit=d), num(d), DEGREE + 2)
        out = routes.product(out, [(-1) ** r * c for r, c in enumerate(e)] if f.at > 0 else e, DEGREE + 2)
    return out


def spacing(problem: Problem) -> int:
    """The c of the rows: the least c >= 1 with c^6 >= |a_6| for the sixth coefficient a_6 of taylor() of each reduced
    problem with far points. The rows then miss by at most about 1.6e-18 of the largest weight (spec 9.3)."""
    shape = gap(problem)
    return spaced(problem, tuple((f.alpha, f.at / shape, f.logs, f.odd) for f in far_points(problem)))


def spaced(problem: Problem, moved: tuple[tuple[Fraction, Fraction, int, bool], ...]) -> int:
    """spacing() of a problem whose far points over the gap are moved, from the store once per cache folder."""
    memo = (os.environ.get("OPENCONV_CACHE_DIR"), moved)  # cache_dir() takes 5 us where unset, and a plan asks per site
    if memo not in _SPACED:
        key = spacing_key(problem)
        _SPACED[memo] = stored.solved(key, partial(solved_spacing, problem, key))[0][0]
    return _SPACED[memo]


def spacing_key(problem: Problem) -> bytes:
    """The key of the spacing record of a problem in the store of solved weights: its far points over the gap."""
    shape = gap(problem)
    far = tuple((str(f.alpha), str(f.at / shape), f.logs, f.odd) for f in far_points(problem))
    return encode(("spacing", RULE, FORMAT, far))


def solved_spacing(problem: Problem, key: bytes) -> tuple[tuple[int], np.ndarray]:
    """The spacing record: spacing() and no doubles, solved once per process and put into the store of each folder."""
    if key not in _SPACINGS:
        sixth = [abs(taylor(q)[DEGREE + 1]) for q in map(problem.reduced, powers(problem)) if far_points(q)]
        _SPACINGS[key] = max((next(c for c in itertools.count(1) if c ** (DEGREE + 1) >= a) for a in sixth), default=1)
    return (_SPACINGS[key],), np.zeros(0)


def has_rows(problem: Problem) -> bool:
    """Whether the weights of a problem come from rows: its far points lie 32 c steps away or more."""
    return gap(problem) >= FIRST_ROW_GAP * spacing(problem)


def row_problems(problem: Problem) -> list[Problem]:
    """The rows whose moments row_weights() solves: all but row 0 where a far log makes it 0."""
    c = spacing(problem)
    return [row(problem, Fraction(i, REFERENCE * c)) for i in range(first_row(problem), ROWS)]


def row_weights(problem: Problem, stencil: tuple[int, ...], k: int) -> list[list[Mp]]:
    """The weights of the rows, scaled by the far factors at the site so that row 0 holds the universal ones."""
    key = (row(problem, Fraction(1, REFERENCE * spacing(problem))).key, stencil, k)
    if key not in _ROWS:
        _ROWS[key] = [[CTX.zero] * len(stencil)] * first_row(problem) + [
            solve([z / size for z in moments(p)], stencil, problem.theta, k)
            for p in row_problems(problem)
            for size in [scale(p)]
        ]
    return _ROWS[key]


def interpolated(problem: Problem, stencil: tuple[int, ...], k: int) -> list[Mp]:
    """Lagrange interpolation of degree 5 in x = 1/gap on the six rows around x, times the far factors at the site.

    The logs at the far points take their distance as unit, as in the rows.
    """
    c = spacing(problem)
    x = 1 / gap(problem)
    start = min(max(math.floor(REFERENCE * c * x) - 2, 0), ROWS - 1 - DEGREE)
    nodes = [Fraction(start + i, REFERENCE * c) for i in range(DEGREE + 1)]
    basis = [num(math.prod((x - b) / (a - b) for b in nodes if b != a)) for a in nodes]
    rows = row_weights(problem, stencil, k)[start : start + DEGREE + 1]
    size = scale(problem)
    return [size * CTX.fsum(c * r[j] for c, r in zip(basis, rows, strict=True)) for j in range(len(stencil))]


def family(problem: Problem) -> tuple[object, ...] | None:
    """What the weights of a problem with rows depend on besides its gap, None for a problem without rows: the members
    of a family hold the same factors at positions in proportion to the gap."""
    far = far_points(problem)  # has_rows() with the far points and the gap found once: a plan asks for every site
    if not far:
        return None
    shape = min(abs(f.at) for f in far)
    moved = tuple((f.alpha, f.at / shape, f.logs, f.odd) for f in far)
    if shape < FIRST_ROW_GAP * spaced(problem, moved):
        return None
    return (problem.kind, problem.factor, problem.theta, problem.sides, moved)


def float_rows(problem: Problem, stencil: tuple[int, ...], k: int) -> np.ndarray:
    """The rows of row_weights() rounded to double: (row, stencil node), from the store of solved weights."""
    key = rows_key(problem, stencil, k)
    _, rows = stored.solved(key, partial(kept_rows, problem, stencil, k, key))
    return rows.reshape(-1, len(stencil))


def kept_rows(problem: Problem, stencil: tuple[int, ...], k: int, key: bytes) -> tuple[tuple[int], np.ndarray]:
    """solved_rows() once per process, so that the store of each folder gets the record."""
    if key not in _FLOAT_ROWS:
        _FLOAT_ROWS[key] = solved_rows(problem, stencil, k)
    return _FLOAT_ROWS[key]


def weights_key(problem: Problem, stencil: tuple[int, ...], k: int) -> bytes:
    """The key of the weight record of a problem and stencil in the store of solved weights."""
    return encode(("weights", RULE, FORMAT, problem.canon(), stencil, k))


def rows_key(problem: Problem, stencil: tuple[int, ...], k: int) -> bytes:
    """The key of the rows record of a problem: what row_weights() reads, which every member of its family shares."""
    far = tuple((str(f.alpha), str(f.at / gap(problem)), f.logs, f.odd) for f in far_points(problem))
    factor = problem.factor.canon()
    return encode(("rows", RULE, FORMAT, problem.kind, factor, str(problem.theta), problem.sides, far, stencil, k))


def direct_key(problem: Problem, stencil: tuple[int, ...], k: int) -> bytes:
    """The key of the weight record of a family of one site, solved from its own problem in place of its rows."""
    return encode(("direct", RULE, FORMAT, problem.canon(), stencil, k))


def ships(problem: Problem, stencil: tuple[int, ...], k: int) -> bool:
    """Whether the package ships every rows record of a problem with rows."""
    return all(stored.ships(rows_key(q, stencil, k)) for q in far_reduced(problem))


def solved_weights(
    problem: Problem,
    stencil: tuple[int, ...],
    k: int,
    *,
    rows: bool = True,
) -> tuple[tuple[int], np.ndarray]:
    """The weight record: twos, then the sets of rounded() one after another in the order of powers()."""
    sets, twos = rounded(problem, by_powers(problem, stencil, k, rows=rows))
    return (twos,), np.concatenate([sets[p] for p in powers(problem)])


def solved_rows(problem: Problem, stencil: tuple[int, ...], k: int) -> tuple[tuple[int], np.ndarray]:
    """The rows record: spacing(), then the rows of row_weights() rounded to double, one after another."""
    return (spacing(problem),), np.array([[float(w) for w in r] for r in row_weights(problem, stencil, k)]).ravel()


def far_reduced(problem: Problem) -> list[Problem]:
    """The reduced problems of powers() with far points, those whose rows batch() reads."""
    return [q for q in map(problem.reduced, powers(problem)) if far_points(q)]


def near_reduced(problem: Problem) -> list[Problem]:
    """The reduced problems of powers() without far points, whose weights batch() reads from their weight records."""
    return [q for q in map(problem.reduced, powers(problem)) if not far_points(q)]


def normal(x: np.ndarray) -> np.ndarray:
    """Where x is a normal float."""
    return (np.abs(x) >= TINY) & (np.abs(x) <= BIG)


def sizes(far: Sequence[Factor], shape: Fraction, gaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """scale() of the members at the gaps as m 2^e: in double where each factor and partial product stays normal, else
    at 40 digits."""
    m, wide = np.ones(len(gaps)), np.zeros(len(gaps), bool)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for f in far:
            ratio = float(f.at / shape)
            factor = np.abs(ratio * gaps) ** float(f.alpha) * (-np.sign(ratio) if f.odd else 1.0)
            m = m * factor
            wide |= ~normal(factor) | ~normal(m)
    e = np.zeros(len(gaps), int)
    for g in np.flatnonzero(wide):
        member = [replace(f, at=f.at * Fraction(gaps[g]) / shape, logs=0) for f in far]
        mantissa, e[g] = CTX.frexp(value(member, CTX.zero))
        m[g] = float(mantissa)
    return m, e


def batch(
    problem: Problem,
    gaps: np.ndarray,
    stencil: tuple[int, ...],
    k: int,
) -> tuple[dict[tuple[int, ...], np.ndarray], np.ndarray]:
    """weights() of the members of the family of problem at the gaps, all at once: the rows rounded to double and
    interpolated in double, an array (gap, stencil node) per tuple of log powers, times 2^twos per gap (spec 9.3)."""
    shape = gap(problem)
    nodes = np.arange(DEGREE + 1)
    sets, twos = {}, {}
    for p in powers(problem):
        q = problem.reduced(p)
        far = far_points(q)
        if not far:  # the far factors lost their logs and are gone: the same weights at every gap
            found, scale = scaled(q, stencil, k)
            sets[p] = np.tile(found[powers(q)[0]], (len(gaps), 1))
            twos[p] = np.full(len(gaps), scale)
            continue
        x = 1 / (float(gap(q) / shape) * gaps)  # the rows of q, in its own gap: wider where a far log alone is gone
        c = spacing(q)
        start = np.clip(np.floor(REFERENCE * c * x).astype(int) - 2, 0, ROWS - 1 - DEGREE)
        t = REFERENCE * c * x - start
        basis = np.stack([np.prod([(t - b) / (a - b) for b in nodes if b != a], axis=0) for a in nodes], axis=1)
        size, twos[p] = sizes(far, shape, gaps)
        rows = float_rows(q, stencil, k)[start[:, None] + nodes]
        sets[p] = size[:, None] * np.einsum("gn,gns->gs", basis, rows)
    common = np.max(list(twos.values()), axis=0)
    sets = {p: np.ldexp(w, (twos[p] - common)[:, None]) for p, w in sets.items()}
    shift = [np.log(abs(float(f.at / shape)) * gaps) if f.at else None for f in problem.logged]
    out = {}
    for p in sets:
        total = np.zeros((len(gaps), len(stencil)))
        ranges = (range(i + 1) if s is not None else (i,) for i, s in zip(p, shift, strict=True))
        for j in itertools.product(*ranges):
            c = math.prod(math.comb(i, b) * s ** (i - b) for i, b, s in zip(p, j, shift, strict=True) if s is not None)
            total = total + np.reshape(c, (-1, 1)) * sets[j]
        out[p] = total
    top = tuple(f.logs for f in problem.logged)
    sets = {
        p: math.prod(map(math.comb, top, p, strict=True)) * out[tuple(a - b for a, b in zip(top, p, strict=True))]
        for p in powers(problem)
    }
    return sets, common


def folds(problem: Problem) -> bool:
    """Whether a grid end that holds complex points takes the folded series: every point it holds lies on its summed
    side or straight above it, at least FOLD_GAP steps away, and the series falls by FOLD_DIGITS to term FOLD_TERMS."""
    if problem.kind != "boundary" or not any(f.lift for f in problem.product):
        return False
    return folds_at(tuple(problem.product), -problem.sides[0])


@lru_cache(maxsize=MAX_FOLD_SETS)
def folds_at(product: tuple[Factor, ...], s: int) -> bool:
    """folds() for the factors of a grid end summed on side s. A 'de' shape folds by its roots, all behind the end,
    and the fall of the actual Taylor coefficients; other products by their points and the majorant of fall(). Axis
    shapes do not fold (M9e)."""
    if any(routes.axis(f) for f in product):
        return False
    if not any(f.shape is not None and f.shape[0] == "de" for f in product):
        if any(-s * f.at < 0 for f in product):
            return False
        rho = [math.hypot(-s * f.at, f.lift) for f in product]
        return min(rho) >= FOLD_GAP and fall(product, rho) >= FOLD_DIGITS
    far = [(-s * f.at, f if s > 0 else f.reflected()) for f in product]
    rho = []
    for d, f in far:
        if f.shape is not None and f.shape[0] == "de":
            roots = routes.shape_roots(f, d, FOLD_GAP)
            if roots is None or any(x.real >= 0 for x in roots):
                return False
            rho.append(min(map(abs, roots)))
        elif d < 0:
            return False
        else:
            rho.append(math.hypot(d, f.lift))
    return min(rho) >= FOLD_GAP and shaped_fall(far) >= FOLD_DIGITS


def shaped_fall(far: Sequence[tuple[Fraction, Factor]]) -> float:
    """Digits from the first term of the folded series to the largest of its last five to term FOLD_TERMS: the Taylor
    coefficients c_r of the factors at the end times r! / (2 pi)^r of the sums of x^r beyond it (M9d4)."""
    with LOCK, CTX.workprec(FOLD_PREC):
        terms, _ = routes.taylor(far, FOLD_TERMS + 1)
        size = [abs(float(c)) * math.exp(math.lgamma(r + 1) - r * math.log(2 * math.pi)) for r, c in enumerate(terms)]
    last = max(size[-5:])
    return math.log10(size[0] / last) if last else math.inf


def fall(factors: Sequence[Factor], rho: Sequence[float]) -> float:
    """Digits from the first term of the folded series to term FOLD_TERMS of its majorant: prod (1 - t/rho)^-|alpha|
    (|log(rho / unit)| - log(1 - t/rho))^logs of the factors, times r! / (2 pi)^r of the sums of x^r beyond the end."""
    near, count = min(rho), FOLD_TERMS + 1
    c, first = [1.0] + [0.0] * FOLD_TERMS, 1.0
    for f, r in zip(factors, rho, strict=True):
        x, a = near / r, abs(float(f.alpha))
        p = np.cumprod([1.0, *((a + i - 1) / i * x for i in range(1, count))])
        log = abs(math.log(r / f.unit))
        for _ in range(f.logs):
            p = np.convolve(p, [log, *(x**i / i for i in range(1, count))])[:count]
        c, first = np.convolve(c, p)[:count], first * log**f.logs
    tail = math.lgamma(count) - FOLD_TERMS * math.log(2 * math.pi * near)
    return math.log10(first) - math.log10(c[-1]) - tail / math.log(10) if first else 0.0


def bases(theta: Fraction, s: int, stencil: tuple[int, ...], k: int) -> list[list[Mp]]:
    """The weights of the moments s^m zeta(-m - r, a), r < FOLD_TERMS, the sums of x^r beyond a grid end, and last
    those of -1 at m = 0 alone, the end's node."""
    key = (theta, s, stencil, k)
    if key not in _BASES:
        zeta = [hurwitz(CTX.mpf(-j), num(first_node(theta, s)), 0) for j in range(k + FOLD_TERMS)]
        sets = [[s**m * zeta[m + r] for m in range(k)] for r in range(FOLD_TERMS)]
        _BASES[key] = [solve(z, stencil, theta, k) for z in [*sets, [-CTX.one] + [CTX.zero] * (k - 1)]]
    return _BASES[key]


def fold(problem: Problem, stencil: tuple[int, ...], k: int) -> list[Mp]:
    """The weights of a grid end that folds: the Taylor series of the earlier factors at the end, summed term by term
    beyond it as in routes.series, with the weights of each term from bases()."""
    s = -problem.sides[0]
    terms, scale = routes.taylor([(-s * f.at, f if s > 0 else f.reflected()) for f in problem.product], FOLD_TERMS)
    c = -(s ** sum(f.odd for f in problem.product)) * scale
    *by_term, node = bases(problem.theta, s, stencil, k)
    out = [c * CTX.fsum(t * b[j] for t, b in zip(terms, by_term, strict=True)) for j in range(len(stencil))]
    if problem.theta == 0:
        v = value(problem.product, CTX.zero)
        out = [w + v * e for w, e in zip(out, node, strict=True)]
    return out


def powers(problem: Problem) -> list[tuple[int, ...]]:
    """Every tuple of log powers up to those of the logged factors, in the order of Problem.logged."""
    return list(itertools.product(*(range(f.logs + 1) for f in problem.logged)))


def by_rows(problem: Problem, reduced: Problem) -> bool:
    """Rows, decided on the full problem, for the reduced problems that keep far points."""
    return has_rows(problem) and bool(far_points(reduced))


def needed(problem: Problem, *, rows: bool = True) -> list[Problem]:
    """The problems whose moments weights() loads: the rows from 32 c steps on, else one per tuple of log powers that
    does not fold. Without rows, a problem with rows takes its own moments."""
    out = []
    for q in map(problem.reduced, powers(problem)):
        if rows and by_rows(problem, q):
            out += row_problems(q)
        elif not folds(q):
            out.append(q)
    return out


def to_unit_one(problem: Problem, sets: dict[tuple[int, ...], list[Mp]]) -> dict[tuple[int, ...], list[Mp]]:
    """Sets whose far logs take the distance |a| as unit turned into sets with unit 1:

    (log|xi - a|)^i = sum_j binom(i, j) (log|a|)^(i - j) (log(|xi - a| / |a|))^j.
    """
    shift = [CTX.log(abs(num(f.at))) if f.at else None for f in problem.logged]
    out = {}
    for p, own in sets.items():
        total = [CTX.zero] * len(own)
        ranges = (range(i + 1) if s is not None else (i,) for i, s in zip(p, shift, strict=True))
        for j in itertools.product(*ranges):
            c = math.prod(math.comb(i, b) * s ** (i - b) for i, b, s in zip(p, j, shift, strict=True) if s is not None)
            total = [t + c * w for t, w in zip(total, sets[j], strict=True)]
        out[p] = total
    return out


def by_powers(
    problem: Problem,
    stencil: tuple[int, ...],
    k: int,
    *,
    rows: bool = True,
) -> dict[tuple[int, ...], list[Mp]]:
    """The weights of the reduced problems, keyed by their log powers, with logs in unit 1: rows from 32 c steps on,
    unless rows is False."""
    rows = rows and has_rows(problem)
    out = {}
    for p in powers(problem):
        q = problem.reduced(p)
        if rows and far_points(q):
            out[p] = interpolated(q, stencil, k)
        else:
            out[p] = fold(q, stencil, k) if folds(q) else solve(moments(q), stencil, problem.theta, k)
    return to_unit_one(problem, out) if rows else out


def rounded(problem: Problem, sets: dict[tuple[int, ...], list[Mp]]) -> tuple[dict[tuple[int, ...], np.ndarray], int]:
    """The sets by powers times their binomials, rounded to double as set 2^twos: twos is 0 where every weight is a
    normal float, else the binary exponent of the largest, so that no weight leaves the floats for its far factors."""
    top = tuple(f.logs for f in problem.logged)
    out = {}
    for p in powers(problem):
        c = math.prod(map(math.comb, top, p, strict=True))
        out[p] = [c * d for d in sets[tuple(a - b for a, b in zip(top, p, strict=True))]]
    found = [abs(d) for w in out.values() for d in w if d]
    twos = 0 if all(TINY <= d <= BIG for d in found) else max(int(CTX.frexp(d)[1]) for d in found)
    return {p: np.array([float(CTX.ldexp(d, -twos)) for d in w]) for p, w in out.items()}, twos


def scaled(
    problem: Problem,
    stencil: Sequence[int],
    k: int | None = None,
    *,
    direct: bool = False,
) -> tuple[dict[tuple[int, ...], np.ndarray], int]:
    """weights() as sets and a power of 2 apart: the weights are set 2^twos. They come from the store of solved
    weights. A direct problem with rows takes the weights of its own problem in place of its rows."""
    stencil = tuple(operator.index(j) for j in stencil)
    k = len(stencil) if k is None else k
    key = (direct_key if direct else weights_key)(problem, stencil, k)
    (twos,), doubles = stored.solved(key, partial(solved_weights, problem, stencil, k, rows=not direct))
    return dict(zip(powers(problem), doubles.reshape(-1, len(stencil)), strict=True)), twos


def weights(problem: Problem, stencil: Sequence[int], k: int | None = None) -> dict[tuple[int, ...], np.ndarray]:
    """The weights rounded to double, one set per tuple p of powers of the logged factors (spec Section 9.1).

    The planner adds prod_c ell_c^p_c set[p], with ell_c = log(h |r - sigma_c| / |t - tau_c|) per node (Section 10).
    """
    sets, twos = scaled(problem, stencil, k)
    with np.errstate(over="ignore", under="ignore"):
        return {p: np.ldexp(w, twos) for p, w in sets.items()}
