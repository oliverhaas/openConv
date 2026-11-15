"""Parity (spec Section 7): data even or odd about r = 0, on the full line where the map is odd, else by a fold."""

from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

from openconv.forms import Form
from openconv.grids import MAX_NODES, DoubleExp, Grid, Log, Sinh, Uniform
from openconv.kernels.terms import FoldedValue, Kernel, Power, Term
from openconv.trapezoid import SNAP

if TYPE_CHECKING:
    from openconv.kernels.terms import Coefficient, Point

PARITIES = {"even": 1, "odd": -1}


@dataclass(frozen=True)
class Parity:
    """How a plan takes parity (spec 7): the grid it sums over, from node first for the outputs and from start in steps
    for the range, the samples on it as mirror @ f with the r of each in sampled, and the sign that folds the kernel."""

    grid: Grid
    first: int = 0
    start: Fraction = Fraction(0)
    mirror: sparse.csr_array | None = None
    sampled: np.ndarray | None = None
    sign: int | None = None

    @property
    def negative(self) -> bool:
        """Whether the plan evaluates the kernel at r < 0: on the full line, or at -r for the images of the fold."""
        return self.mirror is not None or self.sign is not None


def sign(parity: str | None) -> int | None:
    """1 for even data, -1 for odd data, None without parity."""
    if parity is None:
        return None
    if not isinstance(parity, str) or parity not in PARITIES:
        raise ValueError(f"parity must be None, 'even' or 'odd', got {parity!r}")
    return PARITIES[parity]


def resolve(kernel: Kernel, grid: Grid, parity: str | None, data: Form | None) -> Parity:
    """The full line where the map is odd about r = 0 (Uniform and Sinh), else the kernel folded onto the grid. A kernel
    on r > y only never reaches r < 0, and parity leaves it as it is."""
    p = sign(parity)
    if p is None:
        return Parity(grid)
    x0 = start(grid)
    if not reaches(kernel):
        return Parity(grid)
    if isinstance(grid, (Uniform, Sinh)):
        return mirrored(grid, x0, p, data)
    return Parity(grid, start=x0, sign=p)


def start(grid: Grid) -> Fraction:
    """Where r = 0 lies in steps from the first node, 0 or -1/2, and 0 on a Log or DoubleExp grid, which has no r = 0
    (spec 7, 6.8)."""
    if isinstance(grid, (Log, DoubleExp)):
        return Fraction(0)
    r = grid.map.phi(grid.t0 + np.array([-0.5, 0.0, 0.5, 1.0]) * grid.h)
    with np.errstate(invalid="ignore"):
        if abs(r[1]) <= SNAP * (r[3] - r[1]):
            return Fraction(0)
        if abs(r[0]) <= SNAP * (r[2] - r[0]):
            return Fraction(-1, 2)
    raise ValueError(
        "parity needs a grid whose first node lies at r = 0 or half a step past it (start or t0 = h/2), or a Log or"
        f" DoubleExp grid, got {type(grid).__name__} with its first node at r = {grid.r[0]:.6g}",
    )


def reaches(kernel: Kernel) -> bool:
    """Whether the kernel reaches r < 0 from outputs y >= 0: a term on r > y only never does."""
    return any(kernel.support_of(t) != "r > y" for t in kernel.terms)


def mirrored(grid: Grid, x0: Fraction, parity: int, data: Form | None) -> Parity:
    """The grid mirrored about r = 0, with its node first at the first node of the grid, and f on it as mirror @ f."""
    epsilon = samples(parity, data)
    n = grid.n
    first = n - 1 if x0 == 0 else n
    size = first + n
    if size > MAX_NODES:
        raise ValueError(f"parity on this grid doubles its nodes, to {size}, but a grid takes at most {MAX_NODES}")
    t0 = float(-(first + x0) * grid.h)
    full = replace(grid, n=size, start=t0) if isinstance(grid, Uniform) else replace(grid, n=size, t0=t0)
    j = np.arange(n)
    image = first - j if x0 == 0 else first - 1 - j
    own = image == first + j  # the node at r = 0: even samples count once there, odd ones are zero
    rows = np.concatenate([first + j, image[~own]])
    cols = np.concatenate([j, j[~own]])
    values = np.concatenate([np.where(own, (1 + epsilon) / 2, 1.0), np.full(np.count_nonzero(~own), float(epsilon))])
    sampled = np.empty(size)
    sampled[first + j], sampled[image[~own]] = grid.r, -grid.r[~own]  # +-r of the grid, which the full line rounds
    mirror = sparse.csr_array((values, (rows, cols)), shape=(size, n))
    return Parity(full, first=first, mirror=mirror, sampled=sampled)


def samples(parity: int, data: Form | None) -> int:
    """The parity of the samples f / S: that of the data, times -1 per odd factor of the form at r = 0 (spec 8)."""
    factors = () if data is None else data.factors
    have, need = Counter(_key(p, 1) for p in factors), Counter(_key(p, -1) for p in factors)
    if have != need:
        p = next(p for p in factors if have[_key(p, -1)] < need[_key(p, -1)])
        raise ValueError(
            "with parity on a Uniform or Sinh grid the plan sums over the full line, so the data form must be even or"
            f" odd too: its factor at r = {p.at} needs an equal factor at r = {_negative(p.at)}",
        )
    return -parity if sum(p.odd for p in factors if p.at == 0) % 2 else parity


def full(data: Form | None) -> Form | None:
    """The data form on the full line: its extra families with their mirror images, at -a for a family at a."""
    if data is None:
        return None
    images = [Power(p.alpha, _negative(p.at), p.odd, p.logs) for p in data.extra]
    return Form(*data.factors, extra=list(dict.fromkeys([*data.extra, *images])))


def _key(p: Power, side: int) -> tuple[float, bool, int, float, float]:
    """The factor with its point at side times sigma, a complex pair by its real part and |imaginary part|."""
    z = complex(p.point(np.zeros(())))  # a form's points are constant
    return p.alpha, p.odd, p.logs, side * z.real + 0.0, abs(z.imag)


def folded(kernel: Kernel, parity: int) -> Kernel:
    """K(y, r) + parity K(y, -r) on r >= 0 as terms: each term and its image, whose points lie at -sigma (spec 7).

    The image of a term with support r > y is zero, since -r > y >= 0 holds nowhere.
    """
    terms = [Term(t.coefficient, *t.factors, support=kernel.support_of(t)) for t in kernel.terms]
    images = [image(t, parity) for t in kernel.terms if kernel.support_of(t) != "r > y"]
    value = None if kernel.value is None else FoldedValue(kernel.value, kernel.support, parity)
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
