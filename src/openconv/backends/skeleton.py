"""Skeletons of sampled blocks for the H² backend (M10a, Sections 6.3 to 6.5): the generator, the scaling, a strong
rank-revealing QR and the checks."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from openconv.backends.fmm import MACHINE, TINY, noise

SEED = np.uint64(0x6F70656E436F6E76)
GOLDEN = np.uint64(0x9E3779B97F4A7C15)
F = 2.0  # each swap multiplies |det R11| by more than this, so the swaps end
MAX_SWAPS = 64
MAX_RANK = 256
SLACK = 10.0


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


def identify(m: np.ndarray, tau: float, scales: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Skeleton columns J (sorted) and the table T with m D = (m D)[:, J] T to the rank tau sets, D the column scales
    (1 without), every |T| at most F; None past MAX_SWAPS swaps."""
    if m.size == 0:
        return np.zeros(0, np.intp), np.zeros((0, m.shape[1]), np.result_type(m.dtype, float))
    r, pivots = linalg.qr(m, mode="r", pivoting=True)
    k = _count(r, tau)
    for _ in range(MAX_SWAPS + 1):
        t = linalg.solve_triangular(r[:k, :k], r[:k, k:]) if k else np.zeros((0, m.shape[1]), r.dtype)
        if scales is not None:
            t = t * scales[pivots[k:]] / scales[pivots[:k]][:, None]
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


def floor(block: np.ndarray, condition: float | np.ndarray, *, lags: bool = False) -> np.ndarray:
    """Per row, the rounding of the samples relative to their size, at least 4u (4u in complex blocks): the FMM's noise
    at the row's condition c, and where c counts lags, on rows not of one sign (4 c D (n - 1) / M + 1) u, with D the
    largest step between neighbouring candidates and M the largest entry, of the entries as scan keeps them."""
    if np.iscomplexobj(block) or block.size == 0:
        return np.full(len(block), 4 * MACHINE)
    rows = np.broadcast_to(np.asarray(condition, float), (len(block),))
    if not lags:
        return np.maximum(4 * MACHINE, noise(block[:, None, :], rows))
    mixed = ~(np.all(block > 0, axis=1) | np.all(block < 0, axis=1))
    with np.errstate(all="ignore"):
        a = np.where(np.isfinite(block) & (np.abs(block) >= TINY), block, 0.0)
        big = np.abs(a).max(axis=1)
        step = np.abs(np.diff(a, axis=1)).max(axis=1, initial=0.0)
        swing = (4 * rows * np.minimum(step / big, 2.0) * (block.shape[1] - 1) + 1) * MACHINE
    swing = np.where(mixed & (big > 0), swing, 0.0)
    return np.maximum(4 * MACHINE, np.maximum(noise(block[:, None, :], rows), swing))


def frame(
    block: np.ndarray,
    eps: float,
    condition: float | np.ndarray,
    *,
    lags: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """The block as the decomposition takes it, its column divisors, the tolerance and the floors: each row over its
    maximum and weighted by the least row tolerance over its own, so that every row's rounding sits at the least."""
    floors = floor(block, condition, lags=lags)
    tol = np.maximum(1e-3 * eps, floors)
    least = float(tol.min()) if tol.size else max(1e-3 * eps, 4 * MACHINE)
    m, _, cols = scaled(block, least / tol)
    return m, cols, least, floors


def hull(a: np.ndarray) -> np.ndarray:
    """Per row, the least function of one peak at or above a: the smaller of its running maxima from either end."""
    return np.minimum(np.maximum.accumulate(a, axis=1), np.maximum.accumulate(a[:, ::-1], axis=1)[:, ::-1])


def swing(e: np.ndarray, x: np.ndarray, beyond: np.ndarray) -> np.ndarray:
    """Per entry, |x de/dx| along the row: |x| times the smallest of the slopes to its two neighbours and between
    them, at the ends to the entries beyond; x holds one more position at either end, and a slope that is not finite
    (no position, no finite value, a step of 0) counts as 0."""
    full = np.concatenate([beyond[:, :1], e, beyond[:, 1:]], axis=1)
    x = np.broadcast_to(x, full.shape)
    with np.errstate(all="ignore"):
        d = np.abs(np.diff(full, axis=1)) / np.abs(np.diff(x, axis=1))
        c = np.abs(full[:, 2:] - full[:, :-2]) / np.abs(x[:, 2:] - x[:, :-2])
        d, c = (np.where(np.isfinite(v), v, 0.0) for v in (d, c))
    return np.abs(x[:, 1:-1]) * np.minimum(np.minimum(d[:, :-1], d[:, 1:]), c)


def misses(
    exact: np.ndarray,
    approx: np.ndarray,
    check: np.ndarray,
    cols: np.ndarray | None = None,
    *,
    along: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per entry, off by more than CHECK_i s_ij + TINY or not finite, and its error past TINY over s_ij, with s_ij the
    norm of Section 6.5; along, the positions in order along each row with one more at either end and the entries past
    those ends (two per row), turns on its hull and swing terms."""
    e = np.where(np.isfinite(exact) & (np.abs(exact) >= TINY), exact, 0)
    r = np.abs(e).max(axis=1, initial=0.0)[:, None]
    with np.errstate(all="ignore"):
        unit = np.where(r > 0, np.abs(e) / np.where(r > 0, r, 1.0), 0.0)
        c = unit.max(axis=0, initial=0.0) if cols is None else np.maximum(cols, unit)
        one = np.isrealobj(exact) & (np.all(exact > 0, axis=1) | np.all(exact < 0, axis=1))
        mixed = r * c
        if along is not None and e.size:
            at, beyond = along
            edge = np.where(np.abs(beyond) < TINY, 0, beyond)
            slope = swing(e, at, np.broadcast_to(edge, (len(e), 2)))
            near = np.maximum(SLACK * hull(np.abs(e)), 10 * MACHINE * slope / np.reshape(check, (-1, 1)))
            mixed = np.minimum(mixed, near)
        scale = np.where(one[:, None], np.abs(e), mixed)
        err = np.abs(e - np.where(np.isfinite(approx), approx, 0))
        ratio = np.where(scale > 0, np.maximum(err - TINY, 0) / np.where(scale > 0, scale, 1.0), 0.0)
        off = err > np.reshape(check, (-1, 1)) * scale + TINY
    return off | ~np.isfinite(exact) | ~np.isfinite(approx), ratio


def compare(
    exact: np.ndarray,
    approx: np.ndarray,
    check: np.ndarray,
    cols: np.ndarray | None = None,
    *,
    along: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Rows with an entry that misses, and the largest scaled error of the other rows."""
    miss, ratio = misses(exact, approx, check, cols, along=along)
    fail = miss.any(axis=1)
    return fail, float(ratio[~fail].max(initial=0.0))


def tolerance(eps: float, rank: int, floor: np.ndarray) -> np.ndarray:
    """CHECK_i: eps / 10, or where larger the floor of the fresh entry and of the skeleton entries and the rounding of
    the rank's products."""
    return np.maximum(eps / 10, 2 * (rank + 1) * MACHINE + 2 * floor)


@dataclass(frozen=True, eq=False)
class Basis:
    """Skeleton columns of a block and the table with block = block[:, skeleton] table; floor is the least row tolerance
    and bound the largest |table|."""

    skeleton: np.ndarray
    table: np.ndarray
    floor: float
    bound: float


def forced(block: np.ndarray, j: np.ndarray, table: np.ndarray, check: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The skeleton and table with each column that misses its check on a sample (misses) in the skeleton, with its
    own unit row."""
    e = np.where(np.abs(block) < TINY, 0, block)
    miss = misses(block, e[:, j] @ table, check)[0].any(axis=0)
    miss[j] = False
    if not miss.any():
        return j, table
    s = np.union1d(j, np.flatnonzero(miss))
    out = np.zeros((len(s), block.shape[1]), table.dtype)
    out[np.searchsorted(s, j)] = table
    out[:, s] = 0
    out[np.arange(len(s)), s] = 1
    return s, out


def basis(block: np.ndarray, eps: float, condition: float | np.ndarray, *, lags: bool = False) -> Basis | str:
    """The basis of the block's columns at eps, each row to its own rounding and the table as it acts on the data, or
    the reason there is none: "not finite", "MAX_RANK" or "MAX_SWAPS"."""
    if not np.isfinite(block).all():
        return "not finite"
    m, cols, least, floors = frame(block, eps, condition, lags=lags)
    found = identify(m, least, cols)
    if found is None:
        return "MAX_SWAPS"
    j, table = forced(block, *found, tolerance(eps, len(found[0]), floors))
    if len(j) > MAX_RANK:
        return "MAX_RANK"
    return Basis(j, table, least, float(np.abs(table).max(initial=0.0)))
