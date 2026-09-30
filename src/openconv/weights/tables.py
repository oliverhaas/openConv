"""Weights of a local problem (spec Section 9.3): solved from its moments, or from rows in 1/n beyond 31 steps."""

import math
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from openconv.weights.cache import moments
from openconv.weights.problem import Earlier, Factor, Problem
from openconv.weights.routes import CTX, Mp, num, value
from openconv.weights.solve import solve

if TYPE_CHECKING:
    from collections.abc import Sequence

ROWS = 35  # rows at x = 1/n = i/1024, i = 0, ..., 34
REFERENCE = 1024
DEGREE = 5
FIRST_ROW_GAP = 32  # tables in n run up to n = 31
_ROWS: dict[tuple[str, tuple[int, ...], int], list[list[Mp]]] = {}


def far_points(problem: Problem) -> tuple[Factor, ...]:
    """The points that set the gap of a problem with rows: outside points, or the one earlier site of a grid end."""
    if problem.kind == "outside":
        return problem.outside
    if problem.kind == "boundary" and len(problem.earlier) == 1:
        return (problem.earlier[0].factor,)
    return ()


def row(problem: Problem, x: Fraction) -> Problem:
    """The problem with its far points moved to the gap 1/x; at x = 0 the universal one (spec 9.3)."""
    far = far_points(problem)
    shape = min(abs(f.at) for f in far)
    moved = tuple(replace(f, at=f.at / shape / x) for f in far) if x else ()
    if problem.kind == "outside":
        return Problem(problem.factor, problem.theta, problem.sides, outside=moved)
    e = problem.earlier[0]
    earlier = tuple(Earlier(f, e.sides, e.stencil, e.k) for f in moved)
    return Problem(Factor(0), problem.theta, problem.sides, earlier)


def row_weights(problem: Problem, stencil: tuple[int, ...], k: int) -> list[list[Mp]]:
    """The weights of the rows, scaled by the far factors at the site so that row 0 holds the universal ones."""
    key = (row(problem, Fraction(1, REFERENCE)).key, stencil, k)
    if key not in _ROWS:
        rows = [row(problem, Fraction(i, REFERENCE)) for i in range(ROWS)]
        scales = [value(far_points(p), CTX.zero) for p in rows]
        _ROWS[key] = [
            solve([z / s for z in moments(p)], stencil, problem.theta, k) for p, s in zip(rows, scales, strict=True)
        ]
    return _ROWS[key]


def interpolated(problem: Problem, stencil: tuple[int, ...], k: int, gap: Fraction) -> list[Mp]:
    """Lagrange interpolation of degree 5 in x = 1/gap on the six rows around x, times the far factors at the site."""
    x = 1 / gap
    start = min(max(math.floor(REFERENCE * x) - 2, 0), ROWS - 1 - DEGREE)
    nodes = [Fraction(start + i, REFERENCE) for i in range(DEGREE + 1)]
    basis = [num(math.prod((x - b) / (a - b) for b in nodes if b != a)) for a in nodes]
    rows = row_weights(problem, stencil, k)[start : start + DEGREE + 1]
    scale = value(far_points(problem), CTX.zero)
    return [scale * CTX.fsum(c * r[j] for c, r in zip(basis, rows, strict=True)) for j in range(len(stencil))]


def needed(problem: Problem) -> list[Problem]:
    """The problems whose moments weights() loads: the rows beyond 31 steps, else one per power of log h."""
    far = far_points(problem)
    if min((abs(f.at) for f in far), default=Fraction(0)) >= FIRST_ROW_GAP:
        return [row(problem, Fraction(i, REFERENCE)) for i in range(ROWS)]
    return [replace(problem, factor=replace(problem.factor, logs=j)) for j in range(problem.factor.logs + 1)]


def weights(problem: Problem, stencil: Sequence[int], k: int | None = None) -> list[np.ndarray]:
    """The weights rounded to double, one set per power of log h: sum_p (log h)^p set[p] (spec Section 9.1)."""
    stencil = tuple(int(j) for j in stencil)
    k = len(stencil) if k is None else k
    far = far_points(problem)
    gap = min((abs(f.at) for f in far), default=Fraction(0))
    if gap >= FIRST_ROW_GAP:
        return [np.array([float(d) for d in interpolated(problem, stencil, k, gap)])]
    q = problem.factor.logs
    sets = [
        solve(moments(replace(problem, factor=replace(problem.factor, logs=j))), stencil, problem.theta, k)
        for j in range(q + 1)
    ]
    return [np.array([float(math.comb(q, p) * d) for d in sets[q - p]]) for p in range(q + 1)]
