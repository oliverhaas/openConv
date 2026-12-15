"""The dense backend (spec Section 11): the matrix of w_j K(s_i, t_j), for "auto" up to n = 2000 and as reference."""

from typing import TYPE_CHECKING

import numpy as np

from openconv.kernels.terms import inside

if TYPE_CHECKING:
    from openconv.backends import Points


class NotFiniteError(ValueError):
    """A kernel value that is not finite at a pair the sum keeps."""

    def __init__(self, target: int, source: int) -> None:
        super().__init__(f"the kernel is not finite at target {target} and source {source}")
        self.target = target
        self.source = source


class Dense:
    """T as a dense matrix, built once; apply changes no state."""

    against: str | None = None  # why "auto" took it, for summary

    def __init__(self, points: Points) -> None:
        s, t = np.asarray(points.targets, float), np.asarray(points.sources, float)
        w = np.asarray(points.weights, float)
        keep = np.ones((s.size, t.size), bool)
        keep[:, w == 0] = False
        keep[points.left_out] = False
        keep &= inside(points.support, s[:, None], t[None, :])
        with np.errstate(all="ignore"):
            k = terms(points)
        bad = np.argwhere(keep & ~np.isfinite(k))
        if len(bad):
            raise NotFiniteError(int(bad[0][0]), int(bad[0][1]))
        self.matrix = np.where(keep, k, 0.0)

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        return self.matrix @ f


def terms(points: Points, rows: np.ndarray | None = None) -> np.ndarray:
    """Every term of the sum, or those of some rows, by index difference on a Toeplitz form as the FMM computes them."""
    i = np.arange(len(points.targets)) if rows is None else np.asarray(rows, int)
    z, lay = points.toeplitz, points.layout
    if z is not None and lay is not None:
        j = np.arange(len(z.right))
        u = (j[None, :] - i[:, None] - lay.first - lay.theta) * lay.h
        return z.left[i, None] * np.asarray(z.core(u), float) * z.right
    s, t = np.asarray(points.targets, float)[i], np.asarray(points.sources, float)
    scale = np.ones(s.size) if points.scale is None else np.asarray(points.scale, float)[i]
    return scale[:, None] * np.asarray(points.kernel(s[:, None], t[None, :]), float) * np.asarray(points.weights, float)
