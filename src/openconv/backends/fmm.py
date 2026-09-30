"""The FMM backend (spec Section 11): Chebyshev interpolation with an exponential shift, on a tree in t."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from openconv.backends import Curve, Points

MACHINE = float(np.finfo(float).eps)
RHO = 3.7  # a curve keeps outside the Bernstein ellipse of this parameter around a far source box
LIMIT = 20.0  # |rate| w / 2 at most on a far pair, so that the shifts stay well inside float64
SAMPLES = 33  # samples of s over the target box widened by w / 2, for the curves
CHUNK = 4096  # pairs of boxes per batch, to bound the memory of the samples
SPLIT, FAR, DROP = 0, 1, 2

type Pairs = tuple[np.ndarray, np.ndarray]  # target and source boxes, or rows and columns


def order(eps: float) -> int:
    """Chebyshev nodes per box for a relative error eps, as in openAbel."""
    return max(4, int(-0.55 * math.log(2 * eps) + 1))


class Chebyshev:
    """Interpolation at the p Chebyshev nodes of the first kind on [-1, 1]."""

    def __init__(self, p: int) -> None:
        k = np.arange(p)
        angles = (2 * k + 1) * np.pi / (2 * p)
        self.p = p
        self.nodes = np.cos(angles)
        self.bary = (-1.0) ** k * np.sin(angles)
        c = 2 / p * np.cos(np.outer(k, angles))
        c[0] /= 2
        self.coefficients = c  # values at the nodes to the coefficients of T_0 to T_(p-1)
        # children[c][l, k]: polynomial l of the parent at node k of child c, the left child first
        self.children = (self.basis((self.nodes - 1) / 2).T, self.basis((self.nodes + 1) / 2).T)

    def basis(self, x: np.ndarray) -> np.ndarray:
        """The p Lagrange polynomials at x, on a new last axis."""
        d = np.asarray(x, float)[..., None] - self.nodes
        exact = d == 0
        with np.errstate(divide="ignore", invalid="ignore"):
            q = self.bary / d
            out = q / q.sum(-1, keepdims=True)
        hit = exact.any(-1)
        out[hit] = exact[hit]
        return out


@dataclass(frozen=True)
class Tree:
    """Boxes of equal width in t, halved from the root at level 0 down to the leaves at depth."""

    depth: int
    start: float
    width: float
    target_boxes: np.ndarray  # the leaf of each target
    source_boxes: np.ndarray
    size: int | None  # on a layout, the leaf of point k is k // size

    def w(self, level: int) -> float:
        return self.width / 2**level

    def centre(self, level: int, boxes: np.ndarray) -> np.ndarray:
        return self.start + (np.asarray(boxes) + 0.5) * self.w(level)


def tree(points: Points, p: int) -> Tree:
    """About p points per leaf; on a layout the leaves hold whole steps, so that they share their pattern of points."""
    s, t = np.asarray(points.targets, float), np.asarray(points.sources, float)
    n = max(s.size, t.size)
    depth = int(math.log2(n / p)) if n > p else 0
    lay = points.layout
    if lay is not None:
        size = -(-n // 2**depth)
        k = np.arange(n) // size
        return Tree(depth, lay.t0 - (1 - lay.theta) / 2 * lay.h, 2**depth * size * lay.h, k, k, size)
    lo, hi = min(s.min(), t.min()), max(s.max(), t.max())
    span = hi - lo if hi > lo else 1.0
    start, width = lo - 1e-9 * span, span * (1 + 2e-9)
    leaf = width / 2**depth
    return Tree(depth, start, width, _boxes(s, start, leaf, depth), _boxes(t, start, leaf, depth), None)


def _boxes(x: np.ndarray, start: float, leaf: float, depth: int) -> np.ndarray:
    return np.clip(((x - start) // leaf).astype(int), 0, 2**depth - 1)


class General:
    """The kernel on pairs of boxes, from its values at points."""

    def __init__(self, points: Points, tree: Tree) -> None:
        self.kernel = points.kernel
        self.curves: tuple[Curve, ...] = points.curves
        self.targets = np.asarray(points.targets, float)
        self.tree = tree

    def at(self, level: int, pairs: Pairs, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The kernel at s = centre(a) + x and t = centre(b) + y, over the pairs (a, b) on the first axis."""
        a, b = pairs
        s = self.tree.centre(level, a)[:, None, None] + x[:, None]
        t = self.tree.centre(level, b)[:, None, None] + y
        return np.broadcast_to(np.asarray(self.kernel(s, t), float), (len(a), len(x), len(y)))

    def line(self, side: int, u: np.ndarray) -> np.ndarray:
        """The kernel at t = s + u, from the outermost target on the other side."""
        s = self.targets.max() if side < 0 else self.targets.min()
        return np.broadcast_to(np.asarray(self.kernel(np.full_like(u, s), s + u), float), u.shape)

    def clear(self, level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Whether every curve keeps outside the ellipse RHO around box b, for s over box a widened by w / 2."""
        w = self.tree.w(level)
        s = self.tree.centre(level, a)[:, None] + np.linspace(-1, 1, SAMPLES) * w
        cb = self.tree.centre(level, b)[:, None]
        ok = np.ones(len(a), bool)
        for tau in self.curves:
            with np.errstate(all="ignore"):
                z = (np.asarray(tau(s), complex) - cb) / (w / 2)
            finite = np.isfinite(z)
            ok &= np.where(finite, bernstein(np.where(finite, z, 0)), np.inf).min(1) >= RHO
        return ok

    def condition(self, level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The size of the coordinates, in box widths: the kernel's condition number is this times its log spread."""
        w = self.tree.w(level)
        return (np.maximum(np.abs(self.tree.centre(level, a)), np.abs(self.tree.centre(level, b))) + w) / w


def bernstein(z: np.ndarray) -> np.ndarray:
    """The parameter of the Bernstein ellipse around [-1, 1] through z."""
    return np.abs(z + np.sqrt(z - 1) * np.sqrt(z + 1))


def rates(kernel: General, tree: Tree) -> tuple[float, float]:
    """The rate of decay in t on each side, left (t < s) first, from a line fit of log |K| far out."""
    out = []
    bound = 2 * LIMIT / tree.w(tree.depth)
    for side in (-1, 1):
        u = side * tree.width * np.linspace(1 / 256, 1, 256)
        with np.errstate(all="ignore"):
            v = kernel.line(side, u)
        ok = np.flatnonzero(np.isfinite(v) & (v != 0))
        rate = 0.0
        if len(ok):
            x = abs(u[ok[-1]]) * side * np.linspace(0.5, 1, 16)
            with np.errstate(all="ignore"):
                y = np.log(np.abs(kernel.line(side, x)))
            if np.all(np.isfinite(y)):
                fit = np.polynomial.polynomial.polyfit(x, y, 1)
                if np.max(np.abs(np.polynomial.polynomial.polyval(x, fit) - y)) <= 1:
                    rate = -fit[1]
        out.append(float(np.clip(rate, -bound, bound)))
    return out[0], out[1]


def noise(k: np.ndarray, condition: np.ndarray) -> np.ndarray:
    """The float64 noise of samples of one sign, relative to their size; samples with zeros or both signs get none."""
    one = np.all(k > 0, axis=(1, 2)) | np.all(k < 0, axis=(1, 2))
    with np.errstate(divide="ignore"):
        log = np.log(np.abs(k))
    spread = np.where(one, log.max(axis=(1, 2)) - log.min(axis=(1, 2)), 0.0)
    return np.where(one, (condition * spread + 1) * MACHINE, 0.0)


def resolved(chebyshev: Chebyshev, m: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """Whether the last Chebyshev coefficients of m fall below floor times its smallest row, rows of one sign by their least entry."""
    c = chebyshev.coefficients @ m @ chebyshev.coefficients.T
    tail = np.maximum(np.abs(c[:, -2:]).max(axis=(1, 2)), np.abs(c[:, :, -2:]).max(axis=(1, 2)))
    a = np.abs(m)
    one = np.all(m > 0, axis=2) | np.all(m < 0, axis=2)
    size = np.where(one, a.min(2), a.max(2)).min(1)
    return (tail <= floor * size) & (size > 0)


@dataclass(frozen=True)
class Far:
    """The far pairs of one level: target box a, source box b, and the index of the rate and operator of each."""

    a: np.ndarray
    b: np.ndarray
    rate: np.ndarray
    op: np.ndarray
    ops: np.ndarray  # (k, p, p): the shifted kernel at the nodes of the target box (rows) and the source box


class FMM:
    """T by the FMM, set up once; apply changes no state, so that one plan can run in several threads."""

    def __init__(self, points: Points, eps: float) -> None:
        self.p = order(eps)
        self.eps = eps
        self.chebyshev = Chebyshev(self.p)
        self.tree = tree(points, self.p)
        self.kernel = General(points, self.tree)
        left, right = rates(self.kernel, self.tree)
        self.rates = tuple(sorted({left, right}))
        self.sides = (self.rates.index(left), self.rates.index(right))
        self.far, self.near = self.traverse(points.left_out)

    def traverse(self, left_out: Pairs) -> tuple[list[Far], Pairs]:
        """The far pairs of each level, and the near pairs of leaves; pairs that hold a left-out pair split."""
        tree = self.tree
        rows, cols = (np.asarray(x, int) for x in left_out)
        a, b = np.zeros(1, int), np.zeros(1, int)
        far = []
        for level in range(tree.depth + 1):
            shift = tree.depth - level
            targets = np.bincount(tree.target_boxes >> shift, minlength=2**level) > 0
            sources = np.bincount(tree.source_boxes >> shift, minlength=2**level) > 0
            keep = targets[a] & sources[b]
            a, b = a[keep], b[keep]
            held = _key(level, tree.target_boxes[rows] >> shift, tree.source_boxes[cols] >> shift)
            code, level_far = self.admit(level, a, b, np.isin(_key(level, a, b), held))
            far.append(level_far)
            a, b = a[code == SPLIT], b[code == SPLIT]
            if level < tree.depth:
                a = (2 * a[:, None] + np.array([0, 0, 1, 1])).ravel()
                b = (2 * b[:, None] + np.array([0, 1, 0, 1])).ravel()
        return far, (a, b)

    def admit(self, level: int, a: np.ndarray, b: np.ndarray, held: np.ndarray) -> tuple[np.ndarray, Far]:
        """SPLIT, FAR or DROP for each pair, and the far ones with their operators."""
        rate = np.where(b >= a, self.sides[1], self.sides[0])
        lam = np.asarray(self.rates)[rate]
        usable = ~((a == b) & (self.sides[0] != self.sides[1])) & (np.abs(lam) * self.tree.w(level) / 2 <= LIMIT)
        code = np.full(len(a), SPLIT)
        ops = [np.zeros((0, self.p, self.p))]
        todo = np.flatnonzero(~held)
        for lo in range(0, len(todo), CHUNK):
            j = todo[lo : lo + CHUNK]
            code[j], m = self.batch(level, (a[j], b[j]), lam[j], usable[j])
            ops.append(m)
        f = code == FAR
        return code, Far(a[f], b[f], rate[f], np.arange(f.sum()), np.concatenate(ops))

    def batch(self, level: int, pairs: Pairs, lam: np.ndarray, usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Codes of a batch of pairs, and the operators of the far ones in order."""
        a, b = pairs
        code = np.full(len(a), SPLIT)
        clear = np.flatnonzero(self.kernel.clear(level, a, b))
        a, b, lam, usable = a[clear], b[clear], lam[clear], usable[clear]
        x = self.tree.w(level) / 2 * self.chebyshev.nodes
        with np.errstate(all="ignore"):
            k = self.kernel.at(level, (a, b), x, x)
        finite = np.isfinite(k).all(axis=(1, 2))
        zero = finite & (k == 0).all(axis=(1, 2))
        edges = self.tree.w(level) / 2 * np.array([-1.0, 0.0, 1.0])
        with np.errstate(all="ignore"):
            flat = (self.kernel.at(level, (a[zero], b[zero]), edges, edges) == 0).all(axis=(1, 2))
        code[clear[zero][flat]] = DROP
        good = finite & ~zero & usable
        k = k[good]
        m = k * np.exp(lam[good, None, None] * (x[None, :] - x[:, None]))
        floor = np.maximum(max(self.eps, 4 * MACHINE), noise(k, self.kernel.condition(level, a[good], b[good])))
        far = resolved(self.chebyshev, m, floor)
        code[clear[good][far]] = FAR
        return code, m[far]


def _key(level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.astype(np.int64) * 2**level + b
