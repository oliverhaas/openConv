"""Skeletons of sampled blocks for the H² backend (M10a, Sections 6.3 to 6.5): the generator, two-sided scaling and a
strong rank-revealing QR."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from openconv.backends.fmm import MACHINE, TINY, noise

SEED = np.uint64(0x6F70656E436F6E76)
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
F = 2.0  # each swap multiplies |det R11| by more than this, so the swaps end
MAX_SWAPS = 64
MAX_RANK = 256
MAX_SPREAD = 2.0**256  # largest over smallest nonzero column divisor of a block


def mix(x: np.ndarray | np.integer) -> np.ndarray:
    """SplitMix64 of uint64 values."""
    z = np.asarray(x, np.uint64)
    with np.errstate(over="ignore"):
        z = z + GOLDEN
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def key(*parts: int | np.integer | np.ndarray) -> np.ndarray:
    """The state of a draw: SplitMix64 folded over the parts (level, box, side, role, block, round, use)."""
    h = np.asarray(SEED)
    for part in parts:
        word = np.asarray(part)
        h = mix(h ^ (word if word.dtype == np.uint64 else word.astype(np.int64).astype(np.uint64)))
    return np.asarray(h)


def draw(state: np.ndarray, size: np.ndarray, count: int) -> np.ndarray:
    """Per state, the first `count` distinct of 2 count draws below its size, sorted and padded with -1; all rows of a
    size up to `count`."""
    state = np.asarray(state, np.uint64).reshape(-1)
    size = np.broadcast_to(np.asarray(size, np.int64), state.shape)
    with np.errstate(over="ignore"):
        steps = np.arange(2 * count, dtype=np.uint64) * GOLDEN
        found = mix(state[:, None] + steps) % np.maximum(size, 1).astype(np.uint64)[:, None]
    found = found.astype(np.int64)
    order = np.argsort(found, axis=1, kind="stable")
    ranked = np.take_along_axis(found, order, axis=1)
    fresh = np.ones(ranked.shape, bool)
    fresh[:, 1:] = ranked[:, 1:] != ranked[:, :-1]
    first = np.empty_like(fresh)
    np.put_along_axis(first, order, fresh, axis=1)
    keep = first & (np.cumsum(first, axis=1) <= count)
    last = np.iinfo(np.int64).max
    out = np.sort(np.where(keep, found, last), axis=1)[:, :count]
    out[out == last] = -1
    small = size <= count
    every = np.arange(count)
    out[small] = np.where(every < size[small, None], every, -1)
    return out


def scaled(block: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The block over its row maxima times the row weights, then over its column maxima, and both divisors (0 for zero
    rows and columns); entries below TINY count as zero."""
    a = np.where(np.abs(block) < TINY, 0, block)
    rows = np.abs(a).max(axis=1, initial=0.0)
    m = a / np.where(rows > 0, rows, 1.0)[:, None]
    if weights is not None:
        m = m * weights[:, None]
    cols = np.abs(m).max(axis=0, initial=0.0)
    return m / np.where(cols > 0, cols, 1.0), rows, cols


def _count(r: np.ndarray, tau: float) -> int:
    d = np.abs(np.diag(r))
    return int((d > tau * d[0]).sum()) if d.size else 0


def rank(m: np.ndarray, tau: float) -> int:
    """The diagonal entries of the column-pivoted R above tau times the first."""
    return _count(linalg.qr(m, mode="r", pivoting=True)[0], tau) if m.size else 0


def identify(m: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Skeleton columns J (sorted) and the table Ts with m = m[:, J] Ts to the rank tau sets, every |Ts| at most F; None
    past MAX_SWAPS swaps."""
    if m.size == 0:
        return np.zeros(0, np.intp), np.zeros((0, m.shape[1]), np.result_type(m.dtype, float))
    r, pivots = linalg.qr(m, mode="r", pivoting=True)
    k = _count(r, tau)
    for _ in range(MAX_SWAPS + 1):
        t = linalg.solve_triangular(r[:k, :k], r[:k, k:]) if k else np.zeros((0, m.shape[1]), r.dtype)
        if t.size == 0 or np.abs(t).max() <= F:
            table = np.zeros((k, m.shape[1]), np.result_type(m.dtype, float))
            table[np.arange(k), pivots[:k]] = 1.0
            table[:, pivots[k:]] = t
            order = np.argsort(pivots[:k])
            return pivots[:k][order], table[order]
        i, j = np.unravel_index(np.argmax(np.abs(t)), t.shape)
        pivots[[i, k + j]] = pivots[[k + j, i]]
        r = linalg.qr(m[:, pivots], mode="r")[0]
    return None


def floor(block: np.ndarray, condition: float | np.ndarray) -> np.ndarray:
    """Per row, the rounding of the samples relative to their size: the FMM's noise of the row across the candidates at
    the row's condition, at least 4u; 4u in complex blocks."""
    if np.iscomplexobj(block) or block.size == 0:
        return np.full(len(block), 4 * MACHINE)
    rows = np.broadcast_to(np.asarray(condition, float), (len(block),))
    return np.maximum(4 * MACHINE, noise(block[:, None, :], rows))


def frame(block: np.ndarray, eps: float, condition: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The block as the decomposition takes it, its column divisors and the tolerance: each row over its maximum and
    weighted by the least row tolerance over its own, so that every row's rounding sits at the least."""
    tol = np.maximum(1e-3 * eps, floor(block, condition))
    least = float(tol.min()) if tol.size else max(1e-3 * eps, 4 * MACHINE)
    m, _, cols = scaled(block, least / tol)
    return m, cols, least


@dataclass(frozen=True, eq=False)
class Basis:
    """Skeleton columns of a block and the table with block = block[:, skeleton] table; floor is the least row tolerance
    and bound the largest scaled |Ts|."""

    skeleton: np.ndarray
    table: np.ndarray
    floor: float
    bound: float


def basis(block: np.ndarray, eps: float, condition: float | np.ndarray) -> Basis | str:
    """The basis of the block's columns at eps, each row to its own rounding, or the reason there is none: "not
    finite", "MAX_SPREAD", "MAX_RANK" or "MAX_SWAPS"."""
    if not np.isfinite(block).all():
        return "not finite"
    m, cols, least = frame(block, eps, condition)
    nonzero = cols[cols > 0]
    if nonzero.size and nonzero.max() > MAX_SPREAD * nonzero.min():
        return "MAX_SPREAD"
    found = identify(m, least)
    if found is None:
        return "MAX_SWAPS"
    skeleton, ts = found
    if len(skeleton) > MAX_RANK:
        return "MAX_RANK"
    table = ts * cols / cols[skeleton][:, None]
    return Basis(skeleton, table, least, float(np.abs(ts).max(initial=0.0)))
