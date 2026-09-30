"""Linear solves (spec Section 4.1): the weights d_j with sum_j d_j (j + theta)^m = -Z_m for m < k."""

from typing import TYPE_CHECKING

from openconv.weights.problem import Number, exact
from openconv.weights.routes import CTX, LOCK, Mp, num

if TYPE_CHECKING:
    from collections.abc import Sequence


def solve(moments: Sequence[Mp], stencil: Sequence[int], theta: Number, k: int | None = None) -> list[Mp]:
    """The weights on the stencil, in the context's precision; minimum-norm when k is below the stencil size."""
    k = len(stencil) if k is None else k
    if len(set(stencil)) != len(stencil):
        raise ValueError(f"the stencil nodes must be distinct, got {tuple(stencil)}")
    if not 1 <= k <= min(len(stencil), len(moments)):
        raise ValueError(f"k must lie in 1..{min(len(stencil), len(moments))} for this stencil, got {k}")
    theta = exact(theta)
    with LOCK:  # lu_solve raises the precision while it runs
        a = CTX.matrix([[num(j + theta) ** m for j in stencil] for m in range(k)])
        b = CTX.matrix([-z for z in moments[:k]])
        if k == len(stencil):
            return list(CTX.lu_solve(a, b))
        return list(a.T * CTX.lu_solve(a * a.T, b))
