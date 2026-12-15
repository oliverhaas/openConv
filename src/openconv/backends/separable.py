"""Running sums for kernels that are one product u(y) v(r) on each side of r = y (M11, Sections 5.1 and 5.2): the factors
come from kernel values alone, and checks compare them with other kernel values."""

import math
from dataclasses import dataclass
from itertools import zip_longest
from typing import TYPE_CHECKING

import numpy as np

from openconv.backends.dense import NotFiniteError
from openconv.backends.fmm import MACHINE, SPAN, TINY, largest, outer
from openconv.backends.skeleton import draw, key
from openconv.kernels.terms import inside

if TYPE_CHECKING:
    from collections.abc import Iterator

    from openconv._core.kernel import Kern
    from openconv.backends import Points

ROWS = 4  # targets per group and sources per block
DRAWS = 8  # random rows per block in a check
GROWTH = 16.0  # a source this many times larger than the anchor takes its place
REACH = 128.0  # anchors within e^REACH of each other are measured against one
LEAST = 1e-13  # the checks ask for no less
WAVE, CALL = 16, 1024  # blocks of a side in the first call, and at most
MAX_NEAR = 4  # columns next to the diagonal, summed over the groups, per target and source


class NotProductError(ValueError):
    """The kernel is not one product on each side of r = y: at pair, a target and a source, the products miss it by
    error, a share of its value. pair is None where the pairs left out lie away from the diagonal."""

    def __init__(self, pair: tuple[int, int] | None = None, error: float = 0.0) -> None:
        super().__init__(pair, error)
        self.pair, self.error = pair, error

    def __str__(self) -> str:
        return self.at(*("", "") if self.pair is None else (f"target {self.pair[0]}", f"source {self.pair[1]}"))

    def at(self, y: str, r: str) -> str:
        """The message, with the pair as the caller names it."""
        miss = f"miss it by {self.error:.1e} of its value" if math.isfinite(self.error) else "miss it"
        where = f"at {y} and {r} the products {miss}"
        if self.pair is None:
            where = "the plan leaves out pairs away from the diagonal"
        return f"the kernel is not one product u(y) v(r) on each side of r = y: {where}; take another backend"


@dataclass(frozen=True)
class Side:
    """One side of the diagonal: each source's factor, each target's, and per anchor its first source and its carry."""

    into: np.ndarray
    out: np.ndarray
    starts: np.ndarray
    carry: np.ndarray


@dataclass(frozen=True)
class Report:
    """What the checks saw: blocks of sources, rows checked, and the largest error over the kernel's value."""

    blocks: int
    checked: int
    largest: float


class Terms:
    """The kernel at blocks of targets and sources, both sorted, and the factors left and right of it. kern, the
    kernel of a core plan, takes its values in C."""

    def __init__(self, points: Points, kern: Kern | None = None) -> None:
        s, t = np.asarray(points.targets, float), np.asarray(points.sources, float)
        self.points, self.kern = points, kern
        self.rows, self.cols = np.argsort(s, kind="stable"), np.argsort(t, kind="stable")
        self.s, self.t = s[self.rows], t[self.cols]
        left = np.ones(len(s)) if points.scale is None else np.asarray(points.scale, float)
        right = np.asarray(points.weights, float)
        self.live = right[self.cols] != 0
        if points.toeplitz is not None and points.layout is not None:
            left, right = np.asarray(points.toeplitz.left, float), np.asarray(points.toeplitz.right, float)
        bad = outer(left, right, points)
        if bad is not None:
            raise NotFiniteError(*bad)
        size = largest(left), largest(right)
        k = (math.frexp(size[1])[1] - math.frexp(size[0])[1]) // 2  # shared out, so that neither leaves the floats
        self.left, self.right = np.ldexp(left[self.rows], k), np.ldexp(right[self.cols], -k)
        self.tiny = TINY / min(max(size[0] * size[1], 1.0), 1 / MACHINE)  # what the factors lift to TINY

    def at(self, i: np.ndarray, j: np.ndarray, drop: np.ndarray | None = None) -> np.ndarray:
        """The kernel at targets i[q] and sources j[q], of shape (q, rows, columns): zero at zero weights, outside the
        support, where drop holds and below tiny."""
        s, t, points = self.s[i], self.t[j], self.points
        keep = self.live[j][:, None, :] & inside(points.support, s[:, :, None], t[:, None, :])
        if not keep.any():
            return np.zeros(keep.shape)
        with np.errstate(all="ignore"):
            if points.toeplitz is not None and points.layout is not None:
                lay = points.layout
                lag = self.cols[j][:, None, :] - self.rows[i][:, :, None] - lay.first - lay.theta
                v = points.toeplitz.core(lag * lay.h)
            elif self.kern is not None:
                v = self.kern.outer(s, t)
            else:
                v = points.kernel(s[:, :, None], t[:, None, :])
        v = np.broadcast_to(np.asarray(v, float), (*i.shape, j.shape[1]))
        v = np.where(keep if drop is None else keep & ~drop, v, 0.0)
        if not np.isfinite(v).all():
            q, a, b = np.argwhere(~np.isfinite(v))[0]
            raise NotFiniteError(int(self.rows[i[q, a]]), int(self.cols[j[q, b]]))
        return np.where(np.abs(v) < self.tiny, 0.0, v)


class Mirror:
    """Terms with targets and sources in reverse order, where the sources after a target come before it."""

    def __init__(self, terms: Terms) -> None:
        self.terms, self.tiny = terms, terms.tiny
        self.t, self.rows, self.cols = terms.t[::-1], terms.rows[::-1], terms.cols[::-1]

    def at(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return self.terms.at(len(self.rows) - 1 - i, len(self.cols) - 1 - j)


def coarse_first(n: int) -> Iterator[np.ndarray]:
    """The numbers below n in calls that grow, spread over the whole range from the first call on."""
    i = np.arange(n)
    order = np.argsort(np.where(i > 0, -(i & -i), -n), kind="stable")
    lo, size = 0, WAVE
    while lo < n:
        yield order[lo : lo + size]
        lo, size = lo + size, min(4 * size, CALL)


class Sweep:
    """The factors of the sources before the targets, in groups of targets from edges[g] to edges[g + 1] that follow the
    first before[g] sources."""

    def __init__(self, terms: Terms | Mirror, side: int, edges: np.ndarray, before: np.ndarray, tol: float) -> None:
        self.terms, self.edges, self.tol = terms, edges, tol
        since = np.concatenate([[0], before[:-1]])
        count = -(-(before - since) // ROWS)
        self.group = np.repeat(np.arange(len(before)), count)
        self.n = n = len(self.group)
        first = since[self.group] + ROWS * (np.arange(n) - np.repeat(np.cumsum(count) - count, count))
        self.first = first
        self.sources = np.minimum(first[:, None] + np.arange(ROWS), before[self.group][:, None] - 1)
        self.start, self.last, self.side = edges[self.group], int(edges[-1]) - 1, side
        off, far = [*range(ROWS)], ROWS  # all of the first group: a kernel that reaches a few steps is zero past it
        while far < self.last:
            off.append(far)
            far *= 2
        self.off = np.array([*off, self.last])
        self.rows = np.zeros((n, len(self.off) + DRAWS), int)  # filled call by call: most kernels fail the first one
        self.anchor = np.zeros(n, int)
        self.top = np.zeros(n)
        self.column, self.share = np.zeros(self.rows.shape), np.zeros((n, ROWS))
        self.largest = 0.0

    def check(self, b: np.ndarray, exact: np.ndarray, found: np.ndarray, j: np.ndarray) -> None:
        """Raises where found misses exact, values of blocks b at their rows and sources j, by more than tol / 2 plus
        four roundings of the arguments, relative to the value, and the roundings of the smallest values."""
        size, floor = np.abs(exact), ROWS * GROWTH * self.terms.tiny
        with np.errstate(all="ignore"):
            turns = 1 + np.where(size > 0, np.abs(np.log(size / self.top[b][:, None, None])), 0.0)
            error = np.abs(exact - found)
            miss = ~(error <= (self.tol / 2 + 4 * MACHINE * turns) * size + floor)
            share = np.where(size > 0, error / size, np.where(error > floor, np.inf, 0.0))
        if miss.any():
            q, a, c = np.unravel_index(np.argmax(np.where(miss, share, -1.0)), miss.shape)
            pair = int(self.terms.rows[self.rows[b[q], a]]), int(self.terms.cols[j[q, c]])
            raise NotProductError(pair, float(share[q, a, c]))
        self.largest = max(self.largest, float(np.where(np.isfinite(share), share, 0.0).max(initial=0.0)))

    def take(self, b: np.ndarray) -> None:
        """The rows of blocks b, their anchors, the sources of the largest values, and each block's own check."""
        start = self.start[b]
        drawn = np.maximum(draw(key(self.side, b), self.last + 1 - start, DRAWS), 0)
        near = np.minimum(start[:, None] + self.off, self.last)
        self.rows[b] = np.concatenate([near, start[:, None] + drawn], axis=1)
        v = self.terms.at(self.rows[b], self.sources[b])
        q, size = np.arange(len(b)), np.abs(v)
        a = size[q, size.max(2).argmax(1)].argmax(1)
        column = v[q, :, a]
        share = factor(v, column)
        self.anchor[b], self.top[b], self.column[b], self.share[b] = self.sources[b, a], size.max((1, 2)), column, share
        self.check(b, v, column[:, :, None] * share[:, None, :], self.sources[b])

    def column_at(self, b: np.ndarray, source: np.ndarray) -> np.ndarray:
        """The kernel at the rows of blocks b and one source each."""
        out = np.empty((len(b), self.rows.shape[1]))
        for lo in range(0, len(b), CALL):
            q = slice(lo, lo + CALL)
            out[q] = self.terms.at(self.rows[b[q]], source[q, None])[:, :, 0]
        return out

    def finish(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """into, out, starts and carry of the side, checked from end to end through the carries."""
        n, m = len(self.terms.cols), int(self.edges[-1])
        into, out = np.zeros(n), np.zeros(m)
        b = np.flatnonzero(self.top > 0)
        if not len(b):
            return into, out, np.zeros(0, int), np.zeros(0)
        q = np.arange(len(b))
        a, column = self.anchor[b], self.column[b]
        back = self.column_at(b[1:], a[:-1])  # the anchor before, at the rows of a block
        with np.errstate(all="ignore"):
            log = -np.log(np.abs(factor(back, column[1:])))
        size = np.concatenate([[0.0], np.cumsum(np.clip(np.nan_to_num(log, nan=0.0), -800, 800))])  # log |v| at anchors
        most, panels = np.maximum.accumulate(size), [0]
        while (k := int(np.searchsorted(most, size[panels[-1]] + math.log(GROWTH), side="right"))) < len(b):
            panels.append(k)
        p = np.array(panels)
        of = np.searchsorted(p, q, side="right") - 1  # the anchor of each block
        c = a[p]
        unit = factor(column, self.column_at(b, c[of]))
        into[self.sources[b]] = self.share[b] * unit[:, None]
        carry = self.carries(b[p], c, size[p])
        done = np.searchsorted(self.group[b], np.arange(len(self.edges) - 1), side="right")  # blocks before each group
        panel = np.where(done > 0, of[np.maximum(done, 1) - 1], -1)
        for lo in range(0, len(panel), CALL):
            g = np.arange(lo, min(len(panel), lo + CALL))
            g = g[panel[g] >= 0]
            i = np.minimum(self.edges[g][:, None] + np.arange(ROWS), self.edges[g + 1][:, None] - 1)
            if len(g):
                out[i] = self.terms.at(i, c[panel[g]][:, None])[:, :, 0]
        part, power, zeros = cumulative(carry)
        row = self.rows[b]
        to = panel[np.searchsorted(self.edges, row, side="right") - 1]
        with np.errstate(all="ignore"):
            path = np.ldexp(part[to] / part[of][:, None], power[to] - power[of][:, None])
            path = np.where(zeros[to] > zeros[of][:, None], 0.0, path)
            found = out[row] * (path * unit[:, None])
        self.check(b, column[:, :, None], found[:, :, None], a[:, None])
        return into, out, self.first[b[p]], carry

    def carries(self, b: np.ndarray, c: np.ndarray, size: np.ndarray) -> np.ndarray:
        """Each anchor's factor over the next one's, c the anchors, of blocks b. Both are measured against one anchor up
        to e^REACH back, so that the roundings of the kernel do not add up from anchor to anchor."""
        room = np.minimum(np.log(self.top[b]) - math.log(self.terms.tiny) - 1, REACH)
        base = np.zeros(len(b), int)
        for k in range(1, len(b)):
            base[k] = base[k - 1] if size[k] - size[base[k - 1]] < room[k] else k - 1
        over = np.ones(len(b))
        over[1:] = factor(self.column_at(b[1:], c[base[1:]]), self.column[b[1:]])
        with np.errstate(all="ignore"):
            over[1:] /= np.where(base[1:] == np.arange(len(b) - 1), 1.0, over[:-1])
        return over


def factor(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per block, what times b comes nearest to a over the rows in the least squares, 0 where b is all zero."""
    peak = np.abs(b).max(axis=1, keepdims=True)
    w = b / np.where(peak > 0, peak, 1.0)
    size = (b * w).sum(axis=1)
    with np.errstate(all="ignore"):
        return (np.einsum("qi...,qi->q...", a, w).T / np.where(size > 0, size, 1.0)).T


def times(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a b, and zero where a is, even if b is not finite."""
    return np.multiply(a, b, out=np.zeros(len(a)), where=a != 0)


def cumulative(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The running products of x as mantissa and power of 2, zeros left out, and the zeros so far."""
    part, power = np.empty(len(x)), np.zeros(len(x), int)
    m, e = 1.0, 0
    for k, v in enumerate(x.tolist()):
        if v:
            m, d = math.frexp(m * v)
            e += d
        part[k], power[k] = m, e
    return part, power, np.cumsum(x == 0)


class Separable:
    """T by running sums, one product on each side of the diagonal, and direct sums in blocks on it."""

    against: str | None = None  # why "auto" took them, for summary

    def __init__(self, points: Points, eps: float, kern: Kern | None = None) -> None:
        terms = Terms(points, kern)
        nt, ns = len(terms.s), len(terms.t)
        self.targets, self.sources = nt, ns
        self.rows = None if np.array_equal(terms.rows, np.arange(nt)) else terms.rows
        self.cols = None if np.array_equal(terms.cols, np.arange(ns)) else terms.cols
        edges = np.append(np.arange(0, nt, ROWS), nt)
        self.lo, self.hi, drop = diagonal(points, terms, edges)
        tol = max(eps / 10, LEAST)
        mirror = Mirror(terms)
        sweeps = [
            Sweep(terms, 0, edges, self.lo, tol),
            Sweep(mirror, 1, nt - edges[::-1], ns - self.hi[::-1], tol),
        ]
        for pair in zip_longest(*(coarse_first(s.n) for s in sweeps)):
            for sweep, b in zip(sweeps, pair, strict=True):
                if b is not None:
                    sweep.take(b)
        self.near = near(terms, edges, self.lo, self.hi, drop)
        into, out, starts, carry = sweeps[0].finish()
        self.lower = Side(times(into, terms.right), times(out, terms.left), starts, carry)
        into, out, starts, carry = sweeps[1].finish()
        self.upper = Side(times(into[::-1], terms.right), times(out[::-1], terms.left), starts, carry)
        checked = sum(int((s.top > 0).sum()) * s.rows.shape[1] for s in sweeps)
        self.report = Report(sum(s.n for s in sweeps), checked, max(s.largest for s in sweeps))

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        f = np.asarray(f)
        x = f.reshape(len(f), -1)
        if np.iscomplexobj(x):
            x = np.concatenate([x.real, x.imag], axis=1)
        _, e = np.frexp(np.abs(x).max(axis=0))
        k = e - np.clip(e, -SPAN, SPAN)
        x = np.ldexp(x if self.cols is None else x[self.cols], -k)
        got = running(self.lower, x, self.lo)
        got += running(self.upper, x[::-1], self.sources - self.hi[::-1], back=True)
        at = 0
        for g, (lo, hi) in enumerate(zip(self.lo.tolist(), self.hi.tolist(), strict=True)):
            block = self.near[at : at + ROWS * (hi - lo)].reshape(hi - lo, ROWS)
            rows = got[ROWS * g : ROWS * (g + 1)]
            rows += (block.T @ x[lo:hi])[: len(rows)]
            at += block.size
        out = np.empty_like(got)
        out[slice(None) if self.rows is None else self.rows] = np.ldexp(got, k)
        if np.iscomplexobj(f):
            out = out[:, : x.shape[1] // 2] + 1j * out[:, x.shape[1] // 2 :]
        return out.reshape((len(out), *f.shape[1:]))


def diagonal(points: Points, terms: Terms, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Per group of targets the sources summed directly, from lo to hi, and the pairs left out in sorted order: the
    sources before lo come before every target from the group on, and those from hi on after every target up to it."""
    nt, ns = len(terms.s), len(terms.t)
    first, last = np.searchsorted(terms.t, terms.s, "left"), np.searchsorted(terms.t, terms.s, "right")
    back, forth = np.empty(nt, int), np.empty(ns, int)
    back[terms.rows], forth[terms.cols] = np.arange(nt), np.arange(ns)
    i, j = (np.asarray(x, int) for x in points.left_out)
    i, j = back[i], forth[j]
    i, j = i[terms.live[j]], j[terms.live[j]]
    np.minimum.at(first, i, j)
    np.maximum.at(last, i, j + 1)
    lo = np.minimum.accumulate(np.minimum.reduceat(first, edges[:-1])[::-1])[::-1].copy()  # for the core
    hi = np.maximum.accumulate(np.maximum.reduceat(last, edges[:-1]))
    if (hi - lo).sum() > MAX_NEAR * (nt + ns):
        raise NotProductError
    return lo, hi, (i, j)


def near(terms: Terms, edges: np.ndarray, lo: np.ndarray, hi: np.ndarray, drop: tuple) -> np.ndarray:
    """The terms of each group and its sources from lo to hi, column by column, ROWS of them per column."""
    width = hi - lo
    start = np.concatenate([[0], np.cumsum(ROWS * width)])
    out = np.zeros(start[-1])
    i, j = drop
    order = np.argsort(i // ROWS, kind="stable")
    i, j = i[order], j[order]
    held = np.searchsorted(i // ROWS, np.arange(len(lo) + 1))
    for w in np.unique(width[width > 0]):
        mine = np.flatnonzero(width == w)
        for a in range(0, len(mine), call := max(1, CALL * ROWS // int(w))):
            g = mine[a : a + call]
            rows = edges[g][:, None] + np.arange(ROWS)
            cols = lo[g][:, None] + np.arange(w)
            gone = (rows >= len(terms.s))[:, :, None] | ~terms.live[cols][:, None, :]
            n = held[g + 1] - held[g]
            q = np.repeat(np.arange(len(g)), n)
            at = np.repeat(held[g] - np.cumsum(n) + n, n) + np.arange(n.sum())
            gone[q, i[at] - edges[g][q], j[at] - lo[g][q]] = True
            rows = np.minimum(rows, len(terms.s) - 1)
            with np.errstate(over="ignore", invalid="ignore"):  # a factor can be infinite where every pair is left out
                v = terms.left[rows][:, :, None] * terms.at(rows, cols, gone) * terms.right[cols][:, None, :]
            v[gone] = 0.0
            if not np.isfinite(v).all():
                q, row, col = np.argwhere(~np.isfinite(v))[0]
                raise NotFiniteError(int(terms.rows[rows[q, row]]), int(terms.cols[cols[q, col]]))
            out[start[g][:, None] + np.arange(ROWS * w)] = v.transpose(0, 2, 1).reshape(len(g), -1)
    return out


def running(side: Side, x: np.ndarray, before: np.ndarray, *, back: bool = False) -> np.ndarray:
    """The outputs of one side, from data in the order of its sweep."""
    into, out = (side.into[::-1], side.out[::-1]) if back else (side.into, side.out)
    total = np.zeros((len(x) + 1, x.shape[1]))  # over the sources before each, in units of the anchor then
    bounds = [*side.starts.tolist(), len(x)]
    for lo, hi, carry in zip(bounds[:-1], bounds[1:], side.carry.tolist(), strict=True):
        total[lo + 1 : hi + 1] = into[lo:hi, None] * x[lo:hi]
        total[lo + 1] += carry * total[lo]
        np.cumsum(total[lo + 1 : hi + 1], axis=0, out=total[lo + 1 : hi + 1])
    edges = np.arange(0, len(out), ROWS)
    if back:
        edges = np.concatenate([[0], len(out) - edges[:0:-1]])
    at = np.repeat(before, np.diff(np.append(edges, len(out))))
    got = out[:, None] * total[at]
    return got[::-1] if back else got
