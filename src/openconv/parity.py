"""Parity (spec Section 7): data even or odd about r = 0, with the kernel folded onto the grid."""

from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from openconv.grids import Grid, Log
from openconv.kernels.terms import Kernel, Power, Term, inside
from openconv.trapezoid import SNAP

if TYPE_CHECKING:
    from collections.abc import Callable

    from openconv.kernels.terms import Coefficient, Point

PARITIES = {"even": 1, "odd": -1}


def sign(parity: str | None) -> int | None:
    """1 for even data, -1 for odd data, None without parity."""
    if parity is None:
        return None
    if not isinstance(parity, str) or parity not in PARITIES:
        raise ValueError(f"parity must be None, 'even' or 'odd', got {parity!r}")
    return PARITIES[parity]


def start(grid: Grid) -> Fraction:
    """Where r = 0 lies in steps from the first node, 0 or -1/2, and 0 on a Log grid, which has no r = 0 (spec 7)."""
    if isinstance(grid, Log):
        return Fraction(0)
    r = grid.map.phi(grid.t0 + np.array([-0.5, 0.0, 0.5, 1.0]) * grid.h)
    with np.errstate(invalid="ignore"):
        if abs(r[1]) <= SNAP * (r[3] - r[1]):
            return Fraction(0)
        if abs(r[0]) <= SNAP * (r[2] - r[0]):
            return Fraction(-1, 2)
    raise ValueError(
        "parity needs a grid that starts at r = 0 or half a step from it, or a Log grid, got"
        f" {type(grid).__name__} with its first node at r = {grid.r[0]:.6g}",
    )


def folded(kernel: Kernel, parity: int) -> Kernel:
    """K(y, r) + parity K(y, -r) on r >= 0 as terms: each term and its image, whose points lie at -sigma (spec 7).

    The image of a term with support r > y is zero, since -r > y >= 0 holds nowhere.
    """
    terms = [Term(t.coefficient, *t.factors, support=kernel.support_of(t)) for t in kernel.terms]
    images = [image(t, parity) for t in kernel.terms if kernel.support_of(t) != "r > y"]
    if not images:
        return kernel
    value = None if kernel.value is None else _folded_value(kernel.value, kernel.support, parity)
    return Kernel(*terms, *images, value=value, homogeneous=kernel.homogeneous)


def image(term: Term, parity: int) -> Term:
    """The term at -r times parity: its factors at -sigma, and a sign per odd factor (spec 7)."""
    flip = -parity if sum(p.odd for p in term.factors) % 2 else parity
    factors = (Power(p.alpha, _negative(p.at), p.odd, p.logs) for p in term.factors)
    return Term(_at_minus_r(term.coefficient, flip), *factors, support="all")


def _negative(at: Point) -> Point:
    if callable(at):
        return lambda y: -np.asarray(at(y))
    return -at


def _at_minus_r(c: Coefficient, flip: int) -> Coefficient:
    if callable(c):
        return lambda y, r: flip * np.asarray(c(y, -np.asarray(r)))
    return flip * c


def _folded_value(value: Callable, support: str, parity: int) -> Callable:
    def both(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        y, r = np.asarray(y, float), np.asarray(r, float)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            here = np.where(inside(support, y, r), value(y, r), 0.0)
            there = np.where(inside(support, y, -r), value(y, -r), 0.0)
        return here + parity * there

    return both
