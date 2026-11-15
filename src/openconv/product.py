"""The product route of kernels on a grid of their own: the kernel's interpolant (spec 2026-11-15, Sections 6.1
and 6.2)."""

import math
from typing import TYPE_CHECKING

import numpy as np

from openconv.interpolant import MAX_DEGREE, TAIL, Interpolant

if TYPE_CHECKING:
    from openconv.kernels.sampled import Sampled

MAX_HALF_WIDTH = 16  # nodes on each side of a window's point
MAX_PIECE_NODES = 129  # tanh-sinh nodes on one piece of a window
MAX_WINDOWS = 4  # windows of one output: at r = y, at r = 0 and at the two ends of the data grid
MACHINE = float(np.finfo(float).eps)

__all__ = ["LEBESGUE", "MAX_DEGREE", "MAX_HALF_WIDTH", "MAX_PIECE_NODES", "MAX_WINDOWS", "Kappa", "degree"]


def _lebesgue(p: int) -> float:
    """The Lebesgue constant of p + 1 equispaced nodes at the points between their two central nodes."""
    nodes = np.arange(p + 1)
    u = p // 2 + np.linspace(0.0, 1.0, 1001)
    total = np.zeros(u.size)
    for k in nodes:
        others = nodes[nodes != k]
        total += np.abs(np.prod((u[:, None] - others) / (k - others), axis=1))
    return float(total.max())


LEBESGUE = (1.0, *(_lebesgue(p) for p in range(1, MAX_DEGREE + 1)))  # by degree p: the centered stencils of p + 1 nodes


def degree(order: int) -> int:
    """The degree p = order + 3 of the interpolants of the product route."""
    p = order + 3
    if p > MAX_DEGREE:
        raise ValueError(f"order {order} takes degree {p}, past MAX_DEGREE = {MAX_DEGREE}")
    return p


class Kappa:
    """kappa(x) of a Sampled kernel on its grid W: its form's factors times the interpolant of its samples, by parity at
    x < 0, and past W's ends 0 where the samples decayed below eps times the largest, else NaN. Between two nodes it
    takes log |v| or v, whichever meets degree p + 2 better at the midpoint: logs keep a tail's digits, v a zero's."""

    def __init__(self, kernel: Sampled, degree: int, eps: float) -> None:
        if kernel.grid is None:
            raise ValueError("Kappa takes a Sampled kernel with a grid of its own")
        self.kernel, self.degree, self.eps = kernel, degree, eps
        grid = self.grid = kernel.grid
        self.interpolant = Interpolant(grid, degree, kernel.form)
        v = kernel.values
        largest = float(np.abs(v).max())
        self.decayed = (  # below the first node and past the last
            float(np.abs(v[:TAIL]).max()) < eps * largest,
            float(np.abs(v[-TAIL:]).max()) < eps * largest,
        )
        self._sign = -1.0 if kernel.parity == "odd" else 1.0
        # the error of degree p from degree p + 2, which degree p - 2 overstates next to a family; p - 2 past MAX_DEGREE
        other = Interpolant(grid, degree + 2 if degree + 2 <= MAX_DEGREE else degree - 2, kernel.form)
        self._mid = grid.shifted(0.5).r[:-1]
        plain = np.abs(self.interpolant.values(v, self._mid) - other.values(v, self._mid))
        logged = np.abs(self.interpolant.values(v, self._mid, logs=True) - other.values(v, self._mid, logs=True))
        self._logs = logged < plain
        self._error = np.minimum(plain, logged)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """kappa at the points x, of any shape."""
        x = np.asarray(x, float)
        shape, x = x.shape, x.ravel()
        a = np.abs(x) if self.kernel.parity else x
        low, high = self.interpolant.low, float(self.grid.r[-1])
        out = np.full(a.size, math.nan)
        inside = (a >= low) & (a <= high)
        if inside.any():
            ai = a[inside]
            v = self.interpolant.values(self.kernel.values, ai, logs=self._logs)
            for factor in self.kernel.form.factors:
                v = v * factor.of(ai)
            out[inside] = v
        out[a > high] = 0.0 if self.decayed[1] else math.nan
        out[a < low] = 0.0 if self.decayed[0] else math.nan
        if self.kernel.parity:
            out[x < 0] *= self._sign
        return out.reshape(shape)

    def reach(self) -> tuple[float, float]:
        """The range of x where kappa holds no NaN."""
        high = math.inf if self.decayed[1] else float(self.grid.r[-1])
        if self.kernel.parity:
            return (-high, high)
        return (-math.inf if self.decayed[0] else self.interpolant.low, high)

    def check(self) -> str | None:
        """The warning of spec 6.2 where the interpolant misses eps times the largest sample at W's midpoints."""
        p, v, mid = self.degree, self.kernel.values, self._mid
        rows = self.interpolant.rows(mid)
        rows.data = np.abs(v)[rows.indices]
        stencil = rows.max(axis=1).toarray().ravel()
        excess = self._error - (self.eps * float(np.abs(v).max()) + 4 * MACHINE * LEBESGUE[p] * stencil)
        if not np.any(excess > 0):
            return None
        k = int(np.argmax(excess))
        near = slice(max(k - p, 0), k + p + 1)  # a kink spreads over the p + 1 stencils that hold it: their center
        weight = np.maximum(excess[near], 0.0)
        worst = float(np.sum(weight * mid[near]) / np.sum(weight))
        return (
            f"the samples of the Sampled kernel are not smooth at the steps of its grid W near x = {worst:.6g}: the"
            f" interpolant of degree {p} misses eps times the largest sample there. Causes: a kink, a jump, a family"
            " that the form does not declare, noise in the samples, or steps of W too coarse for eps"
        )
