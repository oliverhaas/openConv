"""The FMM backend (spec Section 11): Chebyshev interpolation with an exponential shift, on a tree in t."""

import math
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse

from openconv.backends.dense import NotFiniteError
from openconv.kernels.terms import inside
from openconv.memory import Budget

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from openconv.backends import Curve, Layout, Points, Toeplitz

MACHINE = float(np.finfo(float).eps)
TINY = float(np.finfo(float).tiny)  # terms below the smallest normal float drop out like zeros
RHO = 3.7  # a curve keeps outside the Bernstein ellipse of this parameter around a far source box
LIMIT = 20.0  # |rate| w / 2 at most on a far pair, so that the shifts stay well inside float64
SAMPLES = 33  # samples of s over the target box widened by w / 2, for the curves
CHUNK = 4096  # pairs of boxes per batch, to bound the memory of the samples
SPLIT, FAR, DROP, OWN = 0, 1, 2, 3
# a batch holds up to about 5 times as many doubles at once, 42 MB, besides two arrays the size of the data
POINTS = 2**20  # points times columns times pairs per batch of pairs that take their own rates
BAD = 2**20  # pairs per batch of the terms of the near blocks that are not finite
APART = 1.0  # a pair takes rates of its own only if one lies further than this from its side's rate, in w / 2
SPAN = 512  # data columns past 2^SPAN or below 2^-SPAN scale by an exact power of 2: their moments stay in float64
NORMAL = -1021  # the exponent of frexp at the smallest normal float, 2^-1022
BEYOND = 4096  # an exponent of 2 past every float, where ldexp gives 0 or inf
HEAD = 64  # bits that level keeps free above the core and right times data: a far field sums up to 2^34 such values
# and shifts them by up to e^LIMIT < 2^29
LN2, LN2_HIGH, LN2_LOW = math.log(2), 6.93147180369123816490e-01, 1.90821492927058770002e-10  # k LN2_HIGH is exact

type Pairs = tuple[np.ndarray, np.ndarray]  # target and source boxes, or rows and columns
type Pair = tuple[int, int]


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
        d = self.nodes[:, None] - self.nodes
        np.fill_diagonal(d, 1.0)
        derivative = self.bary / self.bary[:, None] / d
        np.fill_diagonal(derivative, 0.0)
        np.fill_diagonal(derivative, -derivative.sum(1))
        self.derivative = derivative  # values at the nodes to the derivative at the nodes
        self.extrema = np.cos(np.pi * np.arange(p + 1) / p)  # between the nodes, and the ends
        self.at_extrema = self.basis(self.extrema)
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


def shape(n: int, p: int) -> tuple[int, int]:
    """The depth of the tree for n points, about p per leaf, and the points per leaf on a layout."""
    depth = int(math.log2(n / p)) if n > p else 0
    return depth, -(-n // 2**depth)


def root(layout: Layout, n: int, p: int) -> tuple[float, float]:
    """Where the root box starts in t on a layout of n points, and its width: the kernel is taken within it."""
    depth, size = shape(n, p)
    return layout.t0 - (1 - layout.theta) / 2 * layout.h, 2**depth * size * layout.h


def tree(points: Points, p: int) -> Tree:
    """About p points per leaf; on a layout the leaves hold whole steps, so that they share their pattern of points."""
    s, t = np.asarray(points.targets, float), np.asarray(points.sources, float)
    lay = points.layout
    n = max(s.size + (0 if lay is None else lay.first), t.size)
    depth, size = shape(n, p)
    if lay is not None:
        return Tree(depth, *root(lay, n, p), (lay.first + np.arange(s.size)) // size, np.arange(t.size) // size, size)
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

    def at(self, level: int, pairs: Pairs, x: np.ndarray, y: np.ndarray, dtype: type = float) -> np.ndarray:
        """The kernel at s = centre(a) + x and t = centre(b) + y, over the pairs (a, b) on the first axis."""
        a, b = pairs
        s = self.tree.centre(level, a)[:, None, None] + x[:, None]
        t = self.tree.centre(level, b)[:, None, None] + y
        return np.broadcast_to(np.asarray(self.kernel(s, t), dtype), (len(a), len(x), len(y)))

    def coordinates(self, level: int, pairs: Pairs, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """s and t at the nodes x: criterion 4 weighs dK/ds by |s| and dK/dt by |t|."""
        a, b = pairs
        return self.tree.centre(level, a)[:, None, None] + x[:, None], self.tree.centre(level, b)[:, None, None] + x

    def line(self, side: int, u: np.ndarray) -> np.ndarray:
        """The kernel at t = s + u, from the outermost target on the other side."""
        s = self.targets.max() if side < 0 else self.targets.min()
        return np.broadcast_to(np.asarray(self.kernel(np.full_like(u, s), s + u), float), u.shape)

    def clear(self, level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Whether every curve keeps outside the ellipse RHO around box b, for s over box a widened by w / 2."""
        return clear(self.tree, self.curves, level, a, b)

    def condition(self, level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The size of the coordinates, in box widths: the kernel's condition number is this times its log spread."""
        w = self.tree.w(level)
        return (np.maximum(np.abs(self.tree.centre(level, a)), np.abs(self.tree.centre(level, b))) + w) / w


def clear(tree: Tree, curves: tuple[Curve, ...], level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Whether every curve keeps outside the ellipse RHO around box b, for s over box a widened by w / 2."""
    w = tree.w(level)
    s = tree.centre(level, a)[:, None] + np.linspace(-1, 1, SAMPLES) * w
    cb = tree.centre(level, b)[:, None]
    ok = np.ones(len(a), bool)
    for tau in curves:
        with np.errstate(all="ignore"):
            z = (np.asarray(tau(s), complex) - cb) / (w / 2)
        finite = np.isfinite(z)
        ok &= np.where(finite, bernstein(np.where(finite, z, 0)), np.inf).min(1) >= RHO
    return ok


class Shared:
    """The kernel on pairs of boxes from its Toeplitz form, a function of t - s: the same on pairs at the same b - a."""

    def __init__(self, toeplitz: Toeplitz, tree: Tree) -> None:
        self.core = toeplitz.core
        self.offsets = toeplitz.offsets
        self.tree = tree

    def at(self, level: int, pairs: Pairs, x: np.ndarray, y: np.ndarray, dtype: type = float) -> np.ndarray:
        """The kernel at t - s = (b - a) w + y - x, over the pairs (a, b) on the first axis."""
        a, b = pairs
        u = (b - a)[:, None, None] * self.tree.w(level) + (y - x[:, None])
        return np.broadcast_to(np.asarray(self.core(u), dtype), u.shape)

    def coordinates(self, level: int, pairs: Pairs, x: np.ndarray) -> tuple[None, np.ndarray]:
        """No s, and t - s at the nodes x: criterion 4 weighs the derivative of the core by |t - s|."""
        a, b = pairs
        return None, (b - a)[:, None, None] * self.tree.w(level) + (x - x[:, None])

    def line(self, _side: int, u: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.asarray(self.core(u), float), u.shape)

    def clear(self, level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Whether every curve t = s + u keeps outside the ellipse RHO around box b, for s over box a widened by w / 2."""
        return shared_clear(self.offsets, self.tree.w(level), b - a)

    def condition(self, _level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The size of t - s, in box widths: the kernel's condition number is this times its log spread."""
        return (np.abs(b - a) + 1) / 2


def shared_clear(offsets: Sequence[complex], w: float, d: np.ndarray) -> np.ndarray:
    """Shared.clear of the pairs at b - a = d, on boxes of width w."""
    s = np.linspace(-1, 1, SAMPLES) * w - (d * w)[:, None]  # s - centre(a) - (centre(b) - centre(a))
    ok = np.ones(len(d), bool)
    for u in offsets:
        ok &= bernstein((s + u) / (w / 2)).min(1) >= RHO
    return ok


def bernstein(z: np.ndarray) -> np.ndarray:
    """The parameter of the Bernstein ellipse around [-1, 1] through z."""
    return np.abs(z + np.sqrt(z - 1) * np.sqrt(z + 1))


def negligible(kernel: General | Shared, level: int, pairs: Pairs, k: np.ndarray, size: float) -> np.ndarray:
    """Pairs whose terms lie below TINY at the samples k, at nodes inside the boxes, and at their edges and centres:
    they drop out. size is the largest factor of the terms around the kernel."""
    a, b = pairs
    with np.errstate(all="ignore"):
        zero = (np.abs(k) * size < TINY).all(axis=(1, 2))
    zero &= np.isfinite(k).all(axis=(1, 2))
    edges = kernel.tree.w(level) / 2 * np.array([-1.0, 0.0, 1.0])
    with np.errstate(all="ignore"):
        k = kernel.at(level, (a[zero], b[zero]), edges, edges, k.dtype.type)
        flat = (np.abs(k) * size < TINY).all(axis=(1, 2))
    out = np.zeros(len(a), bool)
    out[np.flatnonzero(zero)[flat]] = True
    return out


def supported(points: Points, tree: Tree) -> Callable[[int, np.ndarray, np.ndarray], np.ndarray]:
    """Whether pairs of boxes at a level hold points inside the support: not where sign t <= sign s at all of them, sign
    1 for r > y and -1 for r < y."""
    sign = {"r > y": 1.0, "r < y": -1.0}.get(points.support)
    if sign is None:
        return lambda _level, a, _b: np.ones(len(a), bool)
    least, most = np.full(2**tree.depth, np.inf), np.full(2**tree.depth, -np.inf)
    np.minimum.at(least, tree.target_boxes, sign * np.asarray(points.targets, float))
    np.maximum.at(most, tree.source_boxes, sign * np.asarray(points.sources, float))

    def inside_support(level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return most.reshape(2**level, -1).max(1)[b] > least.reshape(2**level, -1).min(1)[a]

    return inside_support


def rates(kernel: General | Shared, tree: Tree) -> tuple[float, float]:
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
                fit = np.polynomial.polynomial.polyfit(x / tree.width, y, 1)  # in units of the width, for any unit of t
                if np.max(np.abs(np.polynomial.polynomial.polyval(x / tree.width, fit) - y)) <= 1:
                    rate = -fit[1] / tree.width
        out.append(float(np.clip(rate, -bound, bound)))
    return out[0], out[1]


def noise(k: np.ndarray, condition: np.ndarray) -> np.ndarray:
    """The float64 noise of samples of one sign, relative to their size; samples with zeros or both signs get none."""
    one = np.all(k > 0, axis=(1, 2)) | np.all(k < 0, axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        log = np.log(np.abs(k))
        spread = np.where(one, log.max(axis=(1, 2)) - log.min(axis=(1, 2)), 0.0)
    return np.where(one, (condition * spread + 1) * MACHINE, 0.0)


def slopes(k: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rates of the target box and of the source box that flatten log |k| at the nodes x best, by least squares."""
    unit = float(np.abs(x).max())
    z = x / unit  # in units of the largest node, so that z @ z neither overflows nor underflows at any unit of t
    with np.errstate(divide="ignore", invalid="ignore"):
        log = np.log(np.abs(k))
        return log.mean(2) @ z / (z @ z) / unit, -(log.mean(1) @ z) / (z @ z) / unit


def resolved(
    chebyshev: Chebyshev,
    m: np.ndarray,
    floor: np.ndarray,
    rounding: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Whether m's last Chebyshev coefficients lie below floor times its least entry if it has one sign. Else below
    floor times its largest entry, and below floor times its smallest row or floor |m| + rounding at every node; and
    whether they pass only through the nodes."""
    c = chebyshev.coefficients @ m @ chebyshev.coefficients.T
    tail = np.maximum(np.abs(c[:, -2:]).max(axis=(1, 2)), np.abs(c[:, :, -2:]).max(axis=(1, 2)))
    a = np.abs(m)
    rows = np.all(m > 0, axis=2) | np.all(m < 0, axis=2)
    least = np.where(rows, a.min(2), a.max(2)).min(1)
    one = np.all(m > 0, axis=(1, 2)) | np.all(m < 0, axis=(1, 2))
    nodes = (a + rounding / floor[:, None, None]).min(axis=(1, 2))  # NaN where the derivative overflows: least
    size = np.where(one, least, np.minimum(a.max(axis=(1, 2)), np.fmax(least, nodes)))
    ok = np.isfinite(tail) & (tail <= floor * size) & (size > 0)
    return ok, ok & ~one & ~((tail <= floor * least) & (least > 0))


@dataclass(frozen=True)
class Far:
    """The far pairs of one level, sorted by rate, target box a and source box b, with the operator index of each."""

    a: np.ndarray
    b: np.ndarray
    rate: np.ndarray
    op: np.ndarray
    ops: np.ndarray  # (k, p, p): the shifted kernel at the nodes of the target box (rows) and the source box


@dataclass(frozen=True)
class Own:
    """The far pairs of one level that take their own rates, sorted by target box a, then b."""

    a: np.ndarray
    b: np.ndarray
    lam_a: np.ndarray  # the rate of each pair's target box
    lam_b: np.ndarray  # and of its source box
    ops: np.ndarray  # (k, p, p): the kernel times exp(lam_b y - lam_a x) at the nodes x of box a and y of box b


class FMM:
    """T by the FMM, set up once; apply changes no state, so that one plan can run in several threads."""

    def __init__(self, points: Points, eps: float, budget: int | None = None) -> None:
        self.p = order(eps)
        self.eps = eps
        self.chebyshev = Chebyshev(self.p)
        self.tree = tree(points, self.p)
        points = level(points)
        lay = points.layout
        form = None if lay is None else points.toeplitz  # a Toeplitz form shares operators on a layout only
        self.shared = form is not None
        self.kernel = General(points, self.tree) if form is None else Shared(form, self.tree)
        left, right = rates(self.kernel, self.tree)
        # a one-sided support leaves the kernel zero on the other side, which takes this side's rate
        left, right = {"r > y": (right, right), "r < y": (left, left)}.get(points.support, (left, right))
        self.rates = tuple(sorted({left, right}))
        self.sides = (self.rates.index(left), self.rates.index(right))
        if form is None:
            self.left = np.ones(len(points.targets)) if points.scale is None else np.asarray(points.scale, float)
            self.right = np.asarray(points.weights, float)
        else:
            self.left, self.right = np.asarray(form.left, float), np.asarray(form.right, float)
        self.size = largest(self.left) * largest(self.right)  # the largest factors of the terms around the kernel
        self.far, self.own, self.near = self.traverse(points, Budget(budget))
        del self.kernel  # it serves the setup only, and a method of the planner would keep the planner alive
        self.close: Blocks | Sparse | Diagonals
        self.leaves: Slots | Scattered
        if lay is None:
            self.close, bad = scattered(points, self.tree, self.near)
            self.leaves = Scattered(points, self.tree, self.chebyshev, self.rates, own=any(len(o.a) for o in self.own))
        elif form is None:
            self.close, bad = blocks(points, self.tree, self.near)
            self.leaves = Slots(lay, self.tree, self.chebyshev, self.rates)
        else:
            self.close, bad = diagonals(points, self.tree, self.near)
            self.leaves = Slots(lay, self.tree, self.chebyshev, self.rates)
        found = [x for x in (bad, outer(self.left, self.right, points)) if x is not None]
        if found:
            raise NotFiniteError(*min(found))
        self.groups = [[_group(far, r, shared=self.shared) for r in range(len(self.rates))] for far in self.far]
        used = [[level for level, far in enumerate(self.far) if np.any(far.rate == r)] for r in range(len(self.rates))]
        self.top = [min(levels, default=self.tree.depth + 1) for levels in used]  # the coarsest level with far pairs

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        f = np.asarray(f)
        x = f.reshape(len(f), -1)
        if np.iscomplexobj(x):
            x = np.concatenate([x.real, x.imag], axis=1)
        _, e = np.frexp(np.abs(x).max(axis=0))
        k = e - np.clip(e, -SPAN, SPAN)
        g = self.right[:, None] * np.ldexp(x, -k)
        out = self.close.apply(g)
        for r, lam in enumerate(self.rates):
            if self.top[r] <= self.tree.depth:
                out += self.far_field(r, lam, g)
        for level, own in enumerate(self.own):
            if len(own.a):
                out += self.leaves.own(level, own, g)
        out = np.ldexp(out * self.left[:, None], k)
        if np.iscomplexobj(f):
            out = out[:, : x.shape[1] // 2] + 1j * out[:, x.shape[1] // 2 :]
        return out.reshape((len(out), *f.shape[1:]))

    def far_field(self, r: int, lam: float, g: np.ndarray) -> np.ndarray:
        """The far field of one rate: moments up the tree, far pairs across, local expansions down to the targets."""
        depth, top, p = self.tree.depth, self.top[r], self.p
        left, right = self.chebyshev.children
        mu = {depth: self.leaves.moments(r, g)}
        for level in range(depth - 1, top - 1, -1):
            e = math.exp(lam * self.tree.w(level) / 4)  # the children's centres lie w / 4 left and right
            child = mu[level + 1].reshape(2**level, 2, p, -1)
            mu[level] = (
                e * np.einsum("lk,akm->alm", left, child[:, 0]) + np.einsum("lk,akm->alm", right, child[:, 1]) / e
            )
        loc = np.zeros((2**top, p, g.shape[1]))
        for level in range(top, depth + 1):
            if level > top:
                e = math.exp(lam * self.tree.w(level - 1) / 4)
                loc = np.stack(
                    [np.einsum("lk,alm->akm", left, loc) / e, e * np.einsum("lk,alm->akm", right, loc)],
                    axis=1,
                )
                loc = loc.reshape(2**level, p, -1)
            for group in self.groups[level][r]:
                group.add(loc, mu[level])
        return self.leaves.values(r, loc)

    def traverse(self, points: Points, budget: Budget) -> tuple[list[Far], list[Own], Pairs]:
        """The far pairs of each level, those with own rates, and the near pairs; pairs holding a left-out pair split.

        Pairs outside the support drop: those where sign t <= sign s at all their points, sign 1 for r > y and -1 for r < y.
        OverBudgetError where the operators so far and about the least that the split pairs take pass the budget:
        scattered near terms hold no zero weights.
        """
        tree = self.tree
        counted = tree.source_boxes if points.layout is not None else tree.source_boxes[points.weights != 0]
        rows, cols = (np.asarray(x, int) for x in points.left_out)
        inside_support = supported(points, tree)
        a, b = np.zeros(1, int), np.zeros(1, int)
        far, own = [], []
        for level in range(tree.depth + 1):
            shift = tree.depth - level
            targets = np.bincount(tree.target_boxes >> shift, minlength=2**level)
            sources = np.bincount(tree.source_boxes >> shift, minlength=2**level)
            keep = (targets[a] > 0) & (sources[b] > 0)
            keep[keep] = inside_support(level, a[keep], b[keep])
            a, b = a[keep], b[keep]
            held = pair_key(level, tree.target_boxes[rows] >> shift, tree.source_boxes[cols] >> shift)
            code, level_far, level_own = self.admit(level, a, b, np.isin(pair_key(level, a, b), held), budget)
            far.append(level_far)
            own.append(level_own)
            a, b = a[code == SPLIT], b[code == SPLIT]
            terms = targets[a] * np.bincount(counted >> shift, minlength=2**level)[b]
            budget.reserve(least(terms if level == tree.depth else np.minimum(terms, self.p**2), shared=self.shared))
            if level < tree.depth:
                a = (2 * a[:, None] + np.array([0, 0, 1, 1])).ravel()
                b = (2 * b[:, None] + np.array([0, 1, 0, 1])).ravel()
        return far, own, (a, b)

    def admit(
        self,
        level: int,
        a: np.ndarray,
        b: np.ndarray,
        held: np.ndarray,
        budget: Budget,
    ) -> tuple[np.ndarray, Far, Own]:
        """SPLIT, FAR, OWN or DROP for each pair, and the operators of the pairs that are far or take own rates."""
        rate = np.where(b >= a, self.sides[1], self.sides[0])
        lam = np.asarray(self.rates)[rate]
        usable = ~((a == b) & (self.sides[0] != self.sides[1])) & (np.abs(lam) * self.tree.w(level) / 2 <= LIMIT)
        code, op = np.full(len(a), SPLIT), np.zeros(len(a), int)
        todo = np.flatnonzero(~held)
        if self.shared:  # one operator per b - a and rate
            _, first, inverse = np.unique((b - a)[todo] * 2 + rate[todo], return_index=True, return_inverse=True)
            j = todo[first]
            found, ops, (lam_a, lam_b, own) = self.batches(level, (a[j], b[j]), lam[j], usable[j], budget)
            code[todo], op[todo] = found[inverse], (np.cumsum(found == FAR) - 1)[inverse]
        else:
            pairs = a[todo], b[todo]
            code[todo], ops, (lam_a, lam_b, own) = self.batches(level, pairs, lam[todo], usable[todo], budget)
            op[code == FAR] = np.arange(len(ops))
            op[code == OWN] = np.arange(len(own))
        f = np.flatnonzero(code == FAR)
        f = f[np.lexsort((b[f], a[f], rate[f]))]
        g = np.flatnonzero(code == OWN)
        g = g[np.lexsort((b[g], a[g]))]
        if not self.shared:  # the operators in the order of the pairs
            ops, op[f] = ops[op[f]], np.arange(len(f))
        return code, Far(a[f], b[f], rate[f], op[f], ops), Own(a[g], b[g], lam_a[op[g]], lam_b[op[g]], own[op[g]])

    def batches(
        self,
        level: int,
        pairs: Pairs,
        lam: np.ndarray,
        usable: np.ndarray,
        budget: Budget,
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Codes of the pairs, the operators of the far ones in order, and the rates and operators of those that take
        their own, CHUNK pairs at a time. The operators count against the budget."""
        none = np.zeros((0, self.p, self.p))
        code, ops, own = np.full(len(lam), SPLIT), [none], [(np.zeros(0), np.zeros(0), none)]
        for lo in range(0, len(lam), CHUNK):
            j = slice(lo, lo + CHUNK)
            code[j], m, o = self.batch(level, (pairs[0][j], pairs[1][j]), lam[j], usable[j])
            ops.append(m)
            own.append(o)
            budget.take(m.nbytes + o[2].nbytes)
        lam_a, lam_b, m = (np.concatenate(x) for x in zip(*own, strict=True))
        return code, np.concatenate(ops), (lam_a, lam_b, m)

    def batch(
        self,
        level: int,
        pairs: Pairs,
        lam: np.ndarray,
        usable: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Codes of a batch of pairs, the operators of the far ones in order, and the rates and operators of those that
        take their own: pairs their side's rate leaves unresolved try the rates that flatten their samples."""
        a, b = pairs
        code = np.full(len(a), SPLIT)
        clear = np.flatnonzero(self.kernel.clear(level, a, b))
        a, b, lam, usable = a[clear], b[clear], lam[clear], usable[clear]
        half = self.tree.w(level) / 2
        x = half * self.chebyshev.nodes
        with np.errstate(all="ignore"):
            k = self.kernel.at(level, (a, b), x, x)
            zero = (np.abs(k) * self.size < TINY).all(axis=(1, 2))
        finite = np.isfinite(k).all(axis=(1, 2))
        zero &= finite
        code[clear[negligible(self.kernel, level, (a, b), k, self.size)]] = DROP
        good = finite & ~zero & usable
        k, lam = k[good], lam[good]
        m = k * np.exp(lam[:, None, None] * (x[None, :] - x[:, None]))
        a, b = a[good], b[good]
        floor = np.maximum(max(self.eps, 4 * MACHINE), noise(k, self.kernel.condition(level, a, b)))
        far, lifted = resolved(self.chebyshev, m, floor, self.rounding(level, (a, b), m, (lam, lam)))
        # shared operators make splits cheap, and a near pair of leaves costs less to apply than rates of its own
        rest = np.flatnonzero(~far & (not self.shared) & (level < self.tree.depth))
        far[lifted] = self.between(level, (a[lifted], b[lifted]), (lam[lifted], lam[lifted]), m[lifted])
        code[clear[good][far]] = FAR
        lam_a, lam_b = slopes(k[rest], x)
        apart = np.maximum(np.abs(lam_a - lam[rest]), np.abs(lam_b - lam[rest])) * half > APART
        fits = apart & (np.abs(lam_a) * half <= LIMIT) & (np.abs(lam_b) * half <= LIMIT)
        rest, lam_a, lam_b = rest[fits], lam_a[fits], lam_b[fits]
        tilted = k[rest] * np.exp(lam_b[:, None, None] * x - lam_a[:, None, None] * x[:, None])
        rounding = self.rounding(level, (a[rest], b[rest]), tilted, (lam_a, lam_b))
        own, lifted = resolved(self.chebyshev, tilted, floor[rest], rounding)
        mine = rest[lifted]
        own[lifted] = self.between(level, (a[mine], b[mine]), (lam_a[lifted], lam_b[lifted]), tilted[lifted])
        code[clear[good][rest[own]]] = OWN
        return code, m[far], (lam_a[own], lam_b[own], tilted[own])

    def between(self, level: int, pairs: Pairs, rates: tuple[np.ndarray, np.ndarray], m: np.ndarray) -> np.ndarray:
        """Whether the interpolant of m errs by at most half the bound of criterion 4 at the Chebyshev extrema in both
        variables: samples can hold structure there that the last coefficients do not show."""
        if not len(m):
            return np.ones(0, bool)
        half = self.tree.w(level) / 2
        y = half * self.chebyshev.extrema
        b = self.chebyshev.at_extrema
        d = b @ (self.chebyshev.derivative / half)
        lam_a, lam_b = (r[:, None, None] for r in rates)
        s, t = self.kernel.coordinates(level, pairs, y)
        with np.errstate(all="ignore"):
            k = self.kernel.at(level, pairs, y, y) * np.exp(lam_b * y - lam_a * y[:, None])
            v = b @ m @ b.T
            g = np.abs(t * (b @ m @ d.T - lam_b * v))
            if s is not None:
                g += np.abs(s * (d @ m @ b.T + lam_a * v))
            bound = (10 * self.eps * np.abs(k) + 10 * MACHINE * (np.abs(k) + g)) / 2
            return np.all(np.abs(v - k) <= bound, axis=(1, 2))

    def rounding(self, level: int, pairs: Pairs, m: np.ndarray, rates: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """The rounding term of criterion 4 at the nodes in the units of m = K exp(lam_b y - lam_a x): u (|s dK/ds| +
        |t dK/dt|), or u |(t - s) dK/dt| on a Toeplitz form."""
        half = self.tree.w(level) / 2
        d = self.chebyshev.derivative / half
        s, t = self.kernel.coordinates(level, pairs, half * self.chebyshev.nodes)
        lam_a, lam_b = rates
        with np.errstate(over="ignore", invalid="ignore"):
            g = np.abs(t * (m @ d.T - lam_b[:, None, None] * m))
            if s is not None:
                g += np.abs(s * (d @ m + lam_a[:, None, None] * m))
            return MACHINE * g


def least(terms: np.ndarray, *, shared: bool) -> int:
    """About the least bytes of pairs that split: terms values each, or on shared operators an index of a box."""
    return 8 * (len(terms) if shared else int(terms.sum()))


def largest(x: np.ndarray) -> float:
    """The largest finite size of a factor, 1 where there is none."""
    a = np.abs(x)
    a = a[np.isfinite(a)]
    return float(a.max()) if len(a) else 1.0


def level(points: Points) -> Points:
    """points with y^power of a Toeplitz form moved from left into the core and right, and the three scaled by powers
    of 2: left to at most 1, so that the sums have the size of the outputs (a left of 1e-10 under outputs of 1e300 left
    inf), right to HEAD bits below the floats times data of 2^SPAN, and the core to HEAD bits below the floats. Without
    the move, or as they are, where a nonzero factor would lose digits or a row of left would move away from both 1 and
    where it was, by more than a factor of 4."""
    form, lay = points.toeplitz, points.layout
    m, n = len(points.targets), len(points.sources)
    if form is None or lay is None or not m or not n:
        return points
    left, right = np.asarray(form.left, float), np.asarray(form.right, float)
    lag = np.arange(-(n - 1), m)
    u = (-lag - lay.first - lay.theta) * lay.h  # t - s at each lag
    with np.errstate(all="ignore"):
        core = np.broadcast_to(np.asarray(form.core(u)), u.shape)
    kept = inside(points.support, np.zeros_like(u), u)
    middle = (n - 1) / 2
    factors = (left, core[kept], right)
    seen = [np.isfinite(x) & (x != 0) for x in factors]
    if not all(ok.any() for ok in seen):
        return points
    plain = [exponents(x[ok], 0.0) for x, ok in zip(factors, seen, strict=True)]
    s = 52 - math.frexp(abs(form.power * lay.h) * 2 * (m + n))[1]  # a multiple of 2^-s times |k| <= 2 (m + n) is exact,
    near = math.ldexp(round(math.ldexp(form.power * lay.h, s)), -s)  # so the tilts cancel in each term bit for bit
    for a in dict.fromkeys((near, 0.0)):
        tilts = (-a * (np.arange(m) - middle), a * lag[kept], a * (np.arange(n) - middle))
        sizes = [exponents(x[ok], t[ok]) for x, t, ok in zip(factors, tilts, seen, strict=True)]
        high, wide, room = (int(e.max()) for e in sizes)
        into = min(high + wide, 1023 - SPAN - HEAD - room)  # what right takes of the sizes of left and the core
        shifts = (-high, high - into, into)
        normal = zip(sizes, shifts, plain, strict=True)
        if (
            wide + shifts[1] <= 1023 - HEAD
            and all(np.all(e + k >= np.minimum(was, NORMAL)) for e, k, was in normal)
            and np.all(sizes[0] - high >= np.minimum(plain[0], 1) - 2)
        ):
            tilt = partial(scaled, form.core, a / lay.h, a * (lay.first + lay.theta), shifts[1])
            left, right = tilted(left, tilts[0], shifts[0]), tilted(right, tilts[2], shifts[2])
            z = replace(form, core=tilt, left=left, right=right, power=0.0 if a else form.power)
            return replace(points, toeplitz=z)
    return points


def scaled(core: Curve, power: float, shift: float, e: int, u: np.ndarray) -> np.ndarray:
    """core(u) e^(-power u - shift) 2^e: the core of a form that level tilted."""
    with np.errstate(all="ignore"):
        v = np.asarray(core(u))
    return tilted(v, -power * np.asarray(u) - shift, e)


def tilted(x: np.ndarray, a: np.ndarray, e: int = 0) -> np.ndarray:
    """x e^a 2^e, with e^a split into a power of 2 and a factor near 1, so that neither overflows where x e^a does not;
    exact where a is 0."""
    y, k = apart(x, a)
    with np.errstate(over="ignore"):  # inf where x e^a 2^e leaves the floats, which fft.balanced raises on
        return ldexp(y, np.clip(k + e, -BEYOND, BEYOND).astype(np.intc))


def apart(x: np.ndarray, a: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """y and k with x e^a = y 2^k and |y| from 0.35 to 1.42, where x is nonzero and finite; 0, inf and nan stay."""
    _, e = np.frexp(np.abs(x))
    k = np.rint(np.asarray(a) / LN2)
    with np.errstate(invalid="ignore"):
        y = ldexp(x, -e) * np.exp(a - k * LN2_HIGH - k * LN2_LOW)
    return y, k.astype(np.int64) + e


def exponents(x: np.ndarray, a: np.ndarray | float) -> np.ndarray:
    """The exponent of frexp at each x e^a, for x nonzero and finite."""
    y, k = apart(x, a)
    return np.frexp(np.abs(y))[1] + k


def ldexp(x: np.ndarray, k: np.ndarray | int) -> np.ndarray:
    """x 2^k, by parts where x is complex."""
    if not np.iscomplexobj(x):
        return np.ldexp(x, k)
    out = np.empty(np.shape(x), x.dtype)
    out.real, out.imag = np.ldexp(x.real, k), np.ldexp(x.imag, k)
    return out


def pair_key(level: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.astype(np.int64) * 2**level + b


@dataclass(frozen=True)
class Group:
    """Far pairs of one level and rate, sorted by target box: each adds ops times the moments of its source box."""

    boxes: np.ndarray  # the target boxes, each once
    starts: np.ndarray  # where the pairs of each target box start
    b: np.ndarray
    ops: np.ndarray

    def add(self, loc: np.ndarray, mu: np.ndarray) -> None:
        loc[self.boxes] += np.add.reduceat(np.matmul(self.ops, mu[self.b]), self.starts, axis=0)


@dataclass(frozen=True)
class Diagonal:
    """Far pairs of one level and rate at the same b - a: one operator adds the moments of box a + d to box a."""

    d: int
    a: np.ndarray  # each target box once
    op: np.ndarray

    def add(self, loc: np.ndarray, mu: np.ndarray) -> None:
        loc[self.a] += np.matmul(self.op, mu[self.a + self.d])


def _group(far: Far, r: int, *, shared: bool) -> list[Group] | list[Diagonal]:
    lo, hi = np.searchsorted(far.rate, [r, r + 1])
    if lo == hi:
        return []
    if shared:
        order = lo + np.argsort(far.op[lo:hi], kind="stable")
        ops, starts = np.unique(far.op[order], return_index=True)
        split = np.split(order, starts[1:])
        return [Diagonal(int(far.b[j[0]] - far.a[j[0]]), far.a[j], far.ops[k]) for k, j in zip(ops, split, strict=True)]
    boxes, starts = np.unique(far.a[lo:hi], return_index=True)
    return [Group(boxes, starts, far.b[lo:hi], far.ops[lo:hi])]


class Slots:
    """The leaves on a layout: point k sits at place k % size of leaf k // size, at the same offset in every leaf."""

    def __init__(self, layout: Layout, tree: Tree, chebyshev: Chebyshev, rates: tuple[float, ...]) -> None:
        size = tree.size or 1
        k = np.arange(size)
        dt = (k + (1 - layout.theta) / 2 - size / 2) * layout.h  # from the leaf's centre, exact to one rounding
        ds = (k + (1 + layout.theta) / 2 - size / 2) * layout.h
        half = tree.w(tree.depth) / 2
        up, down = chebyshev.basis(dt / half), chebyshev.basis(ds / half)
        self.up = [up * np.exp(-lam * dt)[:, None] for lam in rates]
        self.down = [down * np.exp(lam * ds)[:, None] for lam in rates]
        self.targets = slice(layout.first, layout.first + len(tree.target_boxes))
        self.size, self.leaves, self.depth = size, 2**tree.depth, tree.depth
        self.h, self.theta, self.chebyshev = layout.h, layout.theta, chebyshev

    def own(self, level: int, pairs: Own, g: np.ndarray) -> np.ndarray:
        """The far field of the pairs of one level that take their own rates, from the points of their boxes."""
        size = self.size << (self.depth - level)  # the points of a box, the same pattern in every box
        t0 = (1 - self.theta) / 2 - size / 2
        s0 = t0 + self.theta
        k = np.arange(size)
        up, down = (self.chebyshev.basis((k + x) * 2 / size) for x in (t0, s0))
        boxes = _pad(g, self.leaves, self.size).reshape(2**level, size, -1)
        out = np.zeros_like(boxes)
        m, p = g.shape[1], self.chebyshev.p
        for table in _batches(pairs.a, np.full(len(pairs.a), (size + p) * m + p * p)):
            ok = table >= 0
            j = np.where(ok, table, table[:, :1])
            x = _tilt(-pairs.lam_b[j], t0, self.h, size)[:, :, None] * boxes[pairs.b[j]].transpose(0, 1, 3, 2)
            mu = (x.reshape(-1, size) @ up).reshape(*j.shape, m, -1)
            loc = np.where(ok[..., None, None], np.matmul(pairs.ops[j], mu.transpose(0, 1, 3, 2)), 0.0)
            v = (loc.transpose(0, 1, 3, 2).reshape(-1, loc.shape[2]) @ down.T).reshape(*j.shape, m, size)
            out[pairs.a[j[:, 0]]] += (_tilt(pairs.lam_a[j], s0, self.h, size)[:, :, None] * v).sum(1).transpose(0, 2, 1)
        return out.reshape(self.leaves * self.size, -1)[self.targets]

    def moments(self, r: int, g: np.ndarray) -> np.ndarray:
        return np.einsum("kl,bkm->blm", self.up[r], _pad(g, self.leaves, self.size))

    def values(self, r: int, loc: np.ndarray) -> np.ndarray:
        return np.einsum("kl,blm->bkm", self.down[r], loc).reshape(self.leaves * self.size, -1)[self.targets]


class Scattered:
    """The leaves off a layout: one sparse map each way between points and the nodes of their leaves, shifts apart."""

    def __init__(
        self,
        points: Points,
        tree: Tree,
        chebyshev: Chebyshev,
        rates: tuple[float, ...],
        *,
        own: bool = False,
    ) -> None:
        p, depth = chebyshev.p, tree.depth
        half = tree.w(depth) / 2
        s, t = np.asarray(points.targets, float), np.asarray(points.sources, float)
        dt = t - tree.centre(depth, tree.source_boxes)
        ds = s - tree.centre(depth, tree.target_boxes)
        self.up = _map(chebyshev.basis(dt / half), tree.source_boxes, p, depth).T
        self.down = _map(chebyshev.basis(ds / half), tree.target_boxes, p, depth)
        self.shift_up = [np.exp(-lam * dt)[:, None] for lam in rates]
        self.shift_down = [np.exp(lam * ds)[:, None] for lam in rates]
        self.p, self.leaves = p, 2**depth
        if own:  # the pairs that take their own rates need the points, sorted by leaf
            self.chebyshev, self.depth, self.start, self.width = chebyshev, depth, tree.start, tree.width
            leaves = np.arange(2**depth + 1)
            self.by_s, self.by_t = (np.argsort(x, kind="stable") for x in (tree.target_boxes, tree.source_boxes))
            self.s, self.t = s[self.by_s], t[self.by_t]
            self.first_s = np.searchsorted(tree.target_boxes[self.by_s], leaves)
            self.first_t = np.searchsorted(tree.source_boxes[self.by_t], leaves)

    def own(self, level: int, pairs: Own, g: np.ndarray) -> np.ndarray:
        """The far field of the pairs of one level that take their own rates, from the points of their boxes: the
        moments by source box, then the values by target box, each box's basis once."""
        shift, m, p = self.depth - level, g.shape[1], self.p
        g = g[self.by_t]
        counts = (np.diff(self.first_t[:: 1 << shift]), np.diff(self.first_s[:: 1 << shift]))
        out = np.zeros((len(self.s), m))
        step = max(1, POINTS // (len(pairs.a) * p))  # columns at a time, for the moments of all pairs
        order = np.argsort(pairs.b, kind="stable")
        for c in range(0, m, step):
            mu = np.empty((len(pairs.a), min(step, m - c), p))
            for table in _batches(pairs.b[order], (counts[0][pairs.b[order]] + p) * mu.shape[1]):
                ok = table >= 0
                j = order[np.where(ok, table, table[:, :1])]
                y, k, present = self._points(self.first_t, self.t, level, pairs.b[j[:, 0]])
                up = self.chebyshev.basis(y)
                data = np.where(present[:, :, None], g[k, c : c + step], 0.0).transpose(0, 2, 1)
                x = np.exp(-pairs.lam_b[j][..., None] * y[:, None] * self._half(level))[:, :, None] * data[:, None]
                mu[j[ok]] = np.matmul(x.reshape(len(j), -1, x.shape[-1]), up).reshape(*j.shape, -1, p)[ok]
            loc = np.matmul(pairs.ops, mu.transpose(0, 2, 1))
            for table in _batches(pairs.a, (counts[1][pairs.a] + p) * mu.shape[1]):
                ok = table >= 0
                j = np.where(ok, table, table[:, :1])
                x, k, present = self._points(self.first_s, self.s, level, pairs.a[j[:, 0]])
                down = self.chebyshev.basis(x)
                part = np.where(ok[..., None, None], loc[j], 0.0)
                v = np.matmul(part.transpose(0, 1, 3, 2).reshape(len(j), -1, p), down.transpose(0, 2, 1))
                w = np.exp(pairs.lam_a[j][..., None] * x[:, None] * self._half(level))
                total = (w[:, :, None] * v.reshape(*j.shape, -1, x.shape[1])).sum(1).transpose(0, 2, 1)
                out[k[present], c : c + step] += total[present]
        result = np.empty_like(out)
        result[self.by_s] = out
        return result

    def _half(self, level: int) -> float:
        return self.width / 2 ** (level + 1)

    def _points(self, first: np.ndarray, x: np.ndarray, level: int, boxes: np.ndarray) -> tuple[np.ndarray, ...]:
        """The points of each box, padded to the most: their offsets from the centre in half widths, their places in
        the sorted points, and which are there."""
        shift = self.depth - level
        lo, hi = first[boxes << shift], first[(boxes + 1) << shift]
        k = lo[:, None] + np.arange((hi - lo).max())
        present = k < hi[:, None]
        k = np.where(present, k, lo[:, None])
        centre = self.start + (boxes + 0.5) * (2 * self._half(level))
        return np.where(present, (x[k] - centre[:, None]) / self._half(level), 0.0), k, present

    def moments(self, r: int, g: np.ndarray) -> np.ndarray:
        return (self.up @ (self.shift_up[r] * g)).reshape(self.leaves, self.p, -1)

    def values(self, r: int, loc: np.ndarray) -> np.ndarray:
        return self.shift_down[r] * (self.down @ loc.reshape(self.leaves * self.p, -1))


def _tilt(rate: np.ndarray, first: float, h: float, size: int) -> np.ndarray:
    """exp(rate (first + k) h) for k < size on a new last axis, as products of the exps at every step-th k and at the
    first steps: a few exps for each rate."""
    step = math.isqrt(size - 1) + 1
    coarse = np.exp(rate[..., None] * ((np.arange(-(-size // step)) * step + first) * h))
    fine = np.exp(rate[..., None] * (np.arange(step) * h))
    return (coarse[..., None] * fine[..., None, :]).reshape(*rate.shape, -1)[..., :size]


def _batches(box: np.ndarray, cost: np.ndarray) -> list[np.ndarray]:
    """Tables of the pairs, from the box of each, sorted, and the cost of each: a row holds pairs of one box, -1 past
    the last, at most POINTS in cost; a table holds rows whose pairs and costs lie within a factor 2, at most POINTS
    in cost when padded. A box whose pairs fill more than a row has a table for each of its rows."""
    start = np.flatnonzero(np.diff(box, prepend=-1))
    count = np.diff(start, append=len(box))
    cap = np.maximum(1, POINTS // cost[start])
    parts = -(-count // cap)
    place = np.arange(parts.sum()) - np.repeat(np.cumsum(parts) - parts, parts)
    first = np.repeat(start, parts) + place * np.repeat(cap, parts)
    n = np.minimum(np.repeat(start + count, parts) - first, np.repeat(cap, parts))
    _, bucket = np.unique(np.frexp(n)[1] * 64 + np.frexp(cost[first])[1], return_inverse=True)
    out = []
    for rows in np.split(np.argsort(bucket, kind="stable"), np.cumsum(np.bincount(bucket))[:-1]):
        step = max(1, POINTS // (n[rows].max() * cost[first[rows]].max()))
        for lo in range(0, len(rows), step):
            r = rows[lo : lo + step]
            q = n[r].max()
            out.append(np.where(np.arange(q) < n[r, None], first[r, None] + np.arange(q), -1))
    return out


def _map(basis: np.ndarray, boxes: np.ndarray, p: int, depth: int) -> sparse.csr_array:
    """Points by the nodes of all leaves: the p values of the basis of a point sit at the nodes of its leaf."""
    n = len(boxes)
    index = _index(n * p, 2**depth * p)
    nodes = (boxes[:, None] * p + np.arange(p)).ravel().astype(index)
    return sparse.csr_array((basis.ravel(), nodes, np.arange(0, n * p + 1, p, dtype=index)), shape=(n, 2**depth * p))


def _index(*sizes: int) -> type[np.signedinteger]:
    """32-bit sparse indices where every size fits, else 64-bit."""
    return np.int32 if max(sizes) < 2**31 else np.int64


def _pad(g: np.ndarray, leaves: int, size: int) -> np.ndarray:
    out = np.zeros((leaves * size, g.shape[1]), g.dtype)
    out[: len(g)] = g
    return out.reshape(leaves, size, -1)


@dataclass(frozen=True)
class Blocks:
    """The near field on a layout: a dense block per near pair of leaves, sorted by target leaf."""

    boxes: np.ndarray  # the target leaves, each once
    starts: np.ndarray
    b: np.ndarray
    values: np.ndarray  # (pairs, size, size)
    leaves: int
    targets: slice  # the places of the targets in the leaves

    def apply(self, g: np.ndarray) -> np.ndarray:
        size = self.values.shape[1]
        out = np.zeros((self.leaves, size, g.shape[1]), np.result_type(self.values, g))
        if len(self.b):
            y = np.matmul(self.values, _pad(g, self.leaves, size)[self.b])
            out[self.boxes] = np.add.reduceat(y, self.starts, axis=0)
        return out.reshape(self.leaves * size, -1)[self.targets]


def blocks(points: Points, tree: Tree, near: Pairs, dtype: type = float) -> tuple[Blocks, Pair | None]:
    """Kernel values on a layout's near pairs, zero at padding, zero weights, left-out pairs and outside the support."""
    order = np.lexsort(near[::-1])
    a, b = near[0][order], near[1][order]
    size, n = tree.size or 1, len(points.sources)
    first, m = (0 if points.layout is None else points.layout.first), len(points.targets)
    s, t, w = (np.asarray(x, float) for x in (points.targets, points.sources, points.weights))
    k = np.arange(size)
    values = np.empty((len(a), size, size), dtype)
    for lo in range(0, len(a), CHUNK):
        i, j = a[lo : lo + CHUNK, None] * size + k - first, b[lo : lo + CHUNK, None] * size + k
        keep = ((i >= 0) & (i < m))[:, :, None] & ((j < n) & (w[np.minimum(j, n - 1)] != 0))[:, None, :]
        i, j = np.clip(i, 0, m - 1), np.minimum(j, n - 1)
        keep &= inside(points.support, s[i][:, :, None], t[j][:, None, :])
        with np.errstate(all="ignore"):
            v = np.asarray(points.kernel(s[i][:, :, None], t[j][:, None, :]), dtype)
        values[lo : lo + CHUNK] = np.where(keep, v, 0.0)
    rows, cols = (np.asarray(x, int) for x in points.left_out)
    keys, held = pair_key(tree.depth, a, b), pair_key(tree.depth, (rows + first) // size, cols // size)
    kept = np.isin(held, keys)  # a pair outside the support drops out, and its terms are zero already
    values[np.searchsorted(keys, held[kept]), (rows[kept] + first) % size, cols[kept] % size] = 0.0
    pair, ii, jj = np.nonzero(~np.isfinite(values))
    boxes, starts = np.unique(a, return_index=True)
    field = Blocks(boxes, starts, b, values, 2**tree.depth, slice(first, first + m))
    return field, _first(a[pair] * size + ii - first, b[pair] * size + jj)


@dataclass(frozen=True)
class Diagonals:
    """The near field of a Toeplitz form: a block per b - a of the near pairs of leaves, and a block of its own, zero at
    the left-out pairs, for each pair that holds some."""

    d: tuple[int, ...]
    a: tuple[np.ndarray, ...]  # the target leaves at each d, each once
    values: tuple[np.ndarray, ...]  # (size, size) at each d
    held: Blocks  # the pairs that hold left-out pairs
    leaves: int
    size: int
    targets: slice  # the places of the targets in the leaves

    def apply(self, g: np.ndarray) -> np.ndarray:
        padded = _pad(g, self.leaves, self.size)
        out = np.zeros(padded.shape, np.result_type(padded, *self.values))
        for d, a, v in zip(self.d, self.a, self.values, strict=True):
            out[a] += np.matmul(v, padded[a + d])
        return out.reshape(self.leaves * self.size, -1)[self.targets] + self.held.apply(g)


def diagonals(points: Points, tree: Tree, near: Pairs, dtype: type = float) -> tuple[Diagonals, Pair | None]:
    """Blocks of the Toeplitz form, zero outside the support and at the left-out pairs; a term that is not finite is
    zero, which needs every pair that has it left out."""
    z, lay = points.toeplitz, points.layout
    if z is None or lay is None:
        raise ValueError("diagonals needs a Toeplitz form and a layout")
    size, n = tree.size or 1, len(points.sources)
    first, m = lay.first, len(points.targets)
    w = np.asarray(points.weights, float)
    left_out = np.unique(np.asarray(points.left_out[0], np.int64) * n + points.left_out[1])  # a pair listed twice once
    rows, cols = left_out // n, left_out % n
    held = np.unique(pair_key(tree.depth, (rows + first) // size, cols // size))
    k = np.arange(size)
    a, d = near[0], near[1] - near[0]
    by = np.argsort(d.astype(np.int64) * 2**tree.depth + a)
    a, d = a[by], d[by]
    offsets = np.unique(d)
    first_bad, kept, values, targets, own = None, [], [], [], []
    for e, lo, hi in zip(offsets, np.searchsorted(d, offsets), np.searchsorted(d, offsets, side="right"), strict=True):
        at = a[lo:hi]
        u = (e * size + k[None, :] - k[:, None] - lay.theta) * lay.h  # t - s, the same at every target leaf
        with np.errstate(all="ignore"):
            v = np.array(np.broadcast_to(z.core(u), (size, size)), dtype)
        v[~inside(points.support, np.zeros_like(u), u)] = 0.0
        bad = np.argwhere(~np.isfinite(v))
        step = max(1, BAD // len(at))
        for start in range(0, len(bad), step):
            i0, j0 = bad[start : start + step, :1], bad[start : start + step, 1:]
            i, j = (at * size + i0 - first).ravel(), ((at + e) * size + j0).ravel()
            on = (i >= 0) & (i < m) & (j < n)
            i, j = i[on], j[on]
            code = (i.astype(np.int64) * n + j)[w[j] != 0]
            if len(left_out):  # sorted and unique, so a code is left out where the next code from it is the same
                code = code[left_out[np.minimum(np.searchsorted(left_out, code), len(left_out) - 1)] != code]
            if len(code) and (first_bad is None or code.min() < first_bad):
                first_bad = int(code.min())  # the first pair in the order of targets, then sources
        v[tuple(bad.T)] = 0.0
        mine = np.isin(pair_key(tree.depth, at, at + e), held)
        own += [(x, x + int(e), v) for x in at[mine].tolist()]
        if not mine.all():
            kept.append(int(e))
            values.append(v)
            targets.append(at[~mine])
    field = Diagonals(
        tuple(kept),
        tuple(targets),
        tuple(values),
        _held(own, (rows + first, cols), tree, slice(first, first + m), dtype),
        2**tree.depth,
        size,
        slice(first, first + m),
    )
    return field, None if first_bad is None else (first_bad // n, first_bad % n)


def _held(own: list[tuple[int, int, np.ndarray]], pairs: Pairs, tree: Tree, targets: slice, dtype: type) -> Blocks:
    """The blocks of the near pairs that hold left-out pairs, given at target slots and source columns, zero there."""
    (slots, cols), depth, size = pairs, tree.depth, tree.size or 1
    own.sort(key=lambda x: x[:2])
    a, b = (np.array([x[i] for x in own], np.int64) for i in (0, 1))
    values = np.array([x[2] for x in own], dtype).reshape(len(own), size, size)
    keys, at = pair_key(depth, a, b), pair_key(depth, slots // size, cols // size)
    found = np.minimum(np.searchsorted(keys, at), max(len(keys) - 1, 0))
    hit = (keys[found] == at) if len(keys) else np.zeros(len(at), bool)  # a pair outside the support drops out
    values[found[hit], slots[hit] % size, cols[hit] % size] = 0.0
    boxes, starts = np.unique(a, return_index=True)
    return Blocks(boxes, starts, b, values, 2**depth, targets)


@dataclass(frozen=True)
class Sparse:
    """The near field off a layout, as a sparse matrix."""

    matrix: sparse.csr_array

    def apply(self, g: np.ndarray) -> np.ndarray:
        return self.matrix @ g


def scattered(points: Points, tree: Tree, near: Pairs, dtype: type = float) -> tuple[Sparse, Pair | None]:
    """Kernel values on the near pairs off a layout, but at zero weights, left-out pairs and pairs outside the support.

    A first pass counts the terms of each row, so that the second writes each value once, in place.
    """
    s, t, w = (np.asarray(x, float) for x in (points.targets, points.sources, points.weights))
    by_target, by_source = np.argsort(tree.target_boxes, kind="stable"), np.argsort(tree.source_boxes, kind="stable")
    leaves = np.arange(2**tree.depth + 1)
    first_target = np.searchsorted(tree.target_boxes[by_target], leaves)
    first_source = np.searchsorted(tree.source_boxes[by_source], leaves)
    rows, cols = (np.asarray(x, int) for x in points.left_out)
    left_out = rows.astype(np.int64) * len(t) + cols

    def terms(lo: int) -> Pairs:
        """The rows and columns of the terms the sum keeps on near pairs lo to lo + CHUNK, sorted by row."""
        a, b = near[0][lo : lo + CHUNK], near[1][lo : lo + CHUNK]
        nt, ns = first_target[a + 1] - first_target[a], first_source[b + 1] - first_source[b]
        pair = np.repeat(np.arange(len(a)), nt * ns)
        e = np.arange(len(pair)) - np.repeat(np.cumsum(nt * ns) - nt * ns, nt * ns)
        i = by_target[first_target[a[pair]] + e // ns[pair]]
        j = by_source[first_source[b[pair]] + e % ns[pair]]
        keep = (w[j] != 0) & ~np.isin(i.astype(np.int64) * len(t) + j, left_out) & inside(points.support, s[i], t[j])
        i, j = i[keep], j[keep]
        order = np.argsort(i, kind="stable")
        return i[order], j[order]

    chunks = range(0, len(near[0]), CHUNK)
    counts = np.zeros(len(s), np.int64)
    for lo in chunks:
        row, n = np.unique(terms(lo)[0], return_counts=True)
        counts[row] += n
    index = _index(int(counts.sum()), len(s), len(t))
    indptr = np.zeros(len(s) + 1, index)
    np.cumsum(counts, out=indptr[1:])
    indices, values = np.empty(indptr[-1], index), np.empty(indptr[-1], dtype)
    cursor, bad = indptr[:-1].astype(np.int64), []
    for lo in chunks:
        i, j = terms(lo)
        with np.errstate(all="ignore"):
            v = np.broadcast_to(np.asarray(points.kernel(s[i], t[j]), dtype), i.shape)
        at = cursor[i] + np.arange(len(i)) - np.searchsorted(i, i)
        indices[at], values[at] = j, v
        row, n = np.unique(i, return_counts=True)
        cursor[row] += n
        bad.append(_first(i[~np.isfinite(v)], j[~np.isfinite(v)]))
    matrix = sparse.csr_array((values, indices, indptr), shape=(len(s), len(t)))
    return Sparse(matrix), min((x for x in bad if x is not None), default=None)


def _first(rows: np.ndarray, cols: np.ndarray) -> Pair | None:
    """The first pair in the order of rows, then columns."""
    if not len(rows):
        return None
    k = np.lexsort((cols, rows))[0]
    return int(rows[k]), int(cols[k])


def outer(left: np.ndarray, right: np.ndarray, points: Points) -> Pair | None:
    """The first pair the sum keeps where the factor of its target or of its source is not finite."""
    rows, cols = (np.asarray(x, int) for x in points.left_out)
    kept = np.flatnonzero(np.asarray(points.weights) != 0)
    found = []
    for i in np.flatnonzero(~np.isfinite(left)):
        free = np.setdiff1d(kept[: np.count_nonzero(rows == i) + 1], cols[rows == i])
        if len(free):
            found.append((int(i), int(free[0])))
            break
    for j in np.flatnonzero(~np.isfinite(right) & (np.asarray(points.weights) != 0)):
        taken = rows[cols == j]
        free = np.setdiff1d(np.arange(min(len(left), len(taken) + 1)), taken)
        if len(free):
            found.append((int(free[0]), int(j)))
            if free[0] == 0:
                break
    return min(found, default=None)
