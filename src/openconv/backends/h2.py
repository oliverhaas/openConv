"""The H² backend (M10a, Section 6): nested bases of the far field from kernel values, checked against exact terms;
pairs that fail split, and at the leaves they are near."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

import numpy as np
from scipy import sparse

from openconv.backends import fmm, skeleton
from openconv.backends.dense import NotFiniteError
from openconv.backends.fmm import SPAN, TINY, Pairs, largest, ldexp, pair_key
from openconv.backends.skeleton import GOLDEN, Basis, basis, compare, draw, frame, key, mix, rank, scaled, tolerance
from openconv.kernels.terms import inside

if TYPE_CHECKING:
    from openconv.backends import Points

Q0 = 4  # first rows of a block
QC = 8  # stratified rows of a box in a pair check
MAX_ROWS = 512
MAX_ROUNDS = 8
CALL = 2**22  # kernel values per call
SOURCE, TARGET = 0, 1
SEPARATED = 2  # far boxes differ by at least this in index, so far pairs start at level 2
EMPTY = np.zeros(0, int)


@dataclass(frozen=True)
class Far:
    """The far pairs of a level that passed their checks, and the CHECK each met."""

    a: np.ndarray
    b: np.ndarray
    check: np.ndarray


@dataclass(frozen=True)
class Report:
    """What the plan found (M10a, Section 6.13); boxes are (level, box, side) whose own basis failed."""

    levels: int
    ranks: tuple[int, int]  # median and largest
    checked: int
    failed: int
    largest: float  # the largest scaled error of a check that passed
    bound: float  # the largest entry of a table
    exact: float  # the share of the terms summed exactly where checks failed or bases are full rank
    boxes: tuple[tuple[int, int, int], ...]
    limits: tuple[str, ...]
    values: int


def warning(report: Report) -> list[str]:
    """The warning of Section 6.6 where more than a quarter of the terms are summed exactly."""
    if report.exact <= 1 / 4:
        return []
    levels = ", ".join(str(x) for x in sorted({level for level, _, _ in report.boxes}))
    where = f"{len(report.boxes)} boxes at levels {levels} without a basis" if levels else "every box has a basis"
    limits = ", ".join(report.limits) or "none"
    message = (
        f"backend h2: {report.exact:.0%} of the terms are summed exactly ({where}; limits: {limits}); time and memory"
        " then grow like n^2. Noise in the samples, float32 rounding, a feature the steps do not resolve or a kernel"
        " that falls by many orders of magnitude across a box, whose every term must meet eps, can cause it; a larger"
        " eps lets the bases hold the noise, and the dense backend suits a kernel that falls so steeply."
    )
    return [message]


@dataclass
class Bases:
    """The bases of one level, role and side: per box its rank (-1 without), skeleton as positions in the role's sorted
    points, table, bound and the table composed down to the box's points."""

    rank: np.ndarray
    skeleton: dict[int, np.ndarray] = field(default_factory=dict)
    table: dict[int, np.ndarray] = field(default_factory=dict)
    bound: dict[int, float] = field(default_factory=dict)
    composed: dict[int, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class Groups:
    """The far rows of one level, role and side by box and block, as pieces of positions in the partner's points."""

    box: np.ndarray
    block: np.ndarray
    size: np.ndarray
    base: np.ndarray  # the row of each group's first piece, counted over all pieces
    first: np.ndarray  # per piece, its first position
    begin: np.ndarray  # per piece, its first row, counted over all pieces
    ends: np.ndarray

    def positions(self, g: int, r: np.ndarray) -> np.ndarray:
        """The positions of the rows r of group g."""
        at = self.base[g] + r
        piece = np.searchsorted(self.ends, at, side="right")
        return self.first[piece] + at - self.begin[piece]


@dataclass
class Work:
    """The bases of one level, role and side while they are built: candidates, groups, samples, bases and failures."""

    level: int
    role: int
    side: int
    groups: Groups
    cands: dict[int, np.ndarray]
    edge: np.ndarray  # per box, the larger size of its two edges
    mine: dict[int, list[int]]
    samples: dict[int, np.ndarray]
    values: dict[int, np.ndarray]
    found: dict[int, Basis] = field(default_factory=dict)
    failed: dict[int, str] = field(default_factory=dict)

    def state(self, groups: np.ndarray, r: int, use: int) -> np.ndarray:
        """The states of the draws of the given groups in round r for the use."""
        return key(self.level, self.groups.box[groups], self.side, self.role, self.groups.block[groups], r, use)


def children(a: np.ndarray, b: np.ndarray) -> Pairs:
    return (2 * a[:, None] + np.array([0, 0, 1, 1])).ravel(), (2 * b[:, None] + np.array([0, 1, 0, 1])).ravel()


def checked(m: int, state: np.ndarray) -> np.ndarray:
    """The rows of a box of m points that a pair check takes: graded from both ends, and QC stratified."""
    if m <= QC:
        return np.arange(m)
    off = [0]
    while 2 * off[-1] < m // 2:
        off.append(max(1, 2 * off[-1]))
    i = np.arange(QC)
    lo, hi = i * m // QC, (i + 1) * m // QC
    with np.errstate(over="ignore"):
        drawn = mix(state + i.astype(np.uint64) * GOLDEN) % (hi - lo).astype(np.uint64)
    graded = np.array(off)
    return np.unique(np.concatenate([graded, m - 1 - graded, lo + drawn.astype(np.int64)]))


def grid(rows: np.ndarray, cols: np.ndarray) -> Pairs:
    return np.repeat(rows, len(cols)), np.tile(cols, len(rows))


def union(lo: np.ndarray, hi: np.ndarray) -> Pairs:
    keep = lo < hi
    order = np.argsort(lo[keep], kind="stable")
    lo, hi = lo[keep][order], hi[keep][order]
    if not len(lo):
        return EMPTY, EMPTY
    reach = np.maximum.accumulate(hi)
    start = np.flatnonzero(np.concatenate([[True], lo[1:] > reach[:-1]]))
    return lo[start], reach[np.concatenate([start[1:], [len(lo)]]) - 1]


def stack(pieces: list[tuple[int, int, np.ndarray]], shape: tuple[int, int], dtype: type) -> sparse.csr_array:
    """A sparse matrix of dense blocks, each at its first row and column."""
    if not pieces:
        return sparse.csr_array(shape, dtype=dtype)
    r = np.concatenate([r0 + np.repeat(np.arange(v.shape[0]), v.shape[1]) for r0, _, v in pieces])
    c = np.concatenate([c0 + np.tile(np.arange(v.shape[1]), v.shape[0]) for _, c0, v in pieces])
    v = np.concatenate([v.ravel() for _, _, v in pieces]).astype(dtype)
    return sparse.csr_array((v, (r, c)), shape=shape)


class Planner:
    """The state of one plan while it is built; H2 keeps only what apply needs."""

    LAGS = False  # whether conditions count lags, which skeleton.floor needs to bound rows of both signs

    def __init__(self, points: Points, eps: float, tree: fmm.Tree) -> None:
        self.points, self.eps, self.tree = points, eps, tree
        self.kernel: fmm.General | fmm.Shared = fmm.General(points, tree)
        self.s, self.t = np.asarray(points.targets, float), np.asarray(points.sources, float)
        self.left = np.ones(len(self.s)) if points.scale is None else np.asarray(points.scale, float)
        self.right = np.asarray(points.weights, float)
        self.size = largest(self.left) * largest(self.right)
        with np.errstate(all="ignore"):
            first = np.asarray(points.kernel(self.s[:1], self.t[:1]))
        self.dtype: type = complex if np.iscomplexobj(first) else float
        self.supported = fmm.supported(points, tree)
        self.nodes = fmm.Chebyshev(fmm.order(eps)).nodes
        leaves = np.arange(2**tree.depth + 1)
        self.order: list[np.ndarray] = []  # per role, the points of nonzero factor sorted by leaf, then coordinate
        self.start: list[np.ndarray] = []  # per role, where each leaf's points start in that order
        for boxes, factor, x in ((tree.source_boxes, self.right, self.t), (tree.target_boxes, self.left, self.s)):
            live = np.flatnonzero(factor != 0)
            ordered = live[np.lexsort((x[live], boxes[live]))]
            self.order.append(ordered)
            self.start.append(np.searchsorted(boxes[ordered], leaves))
        rows, cols = (np.asarray(x, int) for x in points.left_out)
        self.held = (tree.target_boxes[rows], tree.source_boxes[cols])
        self.bases: dict[tuple[int, int, int], Bases] = {}
        self.couplings: dict[int, list[tuple[int, int, int, np.ndarray]]] = {}
        self.values = self.checked = self.failed = 0
        self.largest = 0.0
        self.boxes: set[tuple[int, int, int]] = set()
        self.limits: set[str] = set()

    def value(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """The kernel at targets i and sources j, zero outside the support, CALL values at a time."""
        out = np.empty(len(i), self.dtype)
        for lo in range(0, len(i), CALL):
            s, t = self.s[i[lo : lo + CALL]], self.t[j[lo : lo + CALL]]
            with np.errstate(all="ignore"):
                v = np.broadcast_to(np.asarray(self.points.kernel(s, t), self.dtype), s.shape)
            out[lo : lo + CALL] = np.where(inside(self.points.support, s, t), v, 0)
        self.values += len(i)
        return out

    def entries(self, role: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """The kernel at rows in the partner's sorted points and columns in the role's."""
        if role == SOURCE:
            return self.value(self.order[TARGET][rows], self.order[SOURCE][cols])
        return self.value(self.order[TARGET][cols], self.order[SOURCE][rows])

    def admit(self, level: int, a: np.ndarray, b: np.ndarray) -> tuple[Pairs, Pairs]:
        """The far and the split pairs among those given (M10a, Section 6.1); pairs without points, outside the support
        or negligible drop."""
        if not len(a):
            return (EMPTY, EMPTY), (EMPTY, EMPTY)
        shift = self.tree.depth - level
        targets = np.bincount(self.tree.target_boxes >> shift, minlength=2**level) > 0
        sources = np.bincount(self.tree.source_boxes >> shift, minlength=2**level) > 0
        keep = targets[a] & sources[b]
        keep[keep] = self.supported(level, a[keep], b[keep])
        a, b = a[keep], b[keep]
        held = np.isin(pair_key(level, a, b), pair_key(level, self.held[0] >> shift, self.held[1] >> shift))
        todo = np.flatnonzero(~held)
        clear, drop_todo = self.screen(level, a[todo], b[todo])
        drop, far = np.zeros(len(a), bool), np.zeros(len(a), bool)
        drop[todo] = drop_todo
        far[todo] = clear & (np.abs(a[todo] - b[todo]) >= SEPARATED) & ~drop_todo
        split = ~far & ~drop
        return (a[far], b[far]), (a[split], b[split])

    def screen(self, level: int, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per pair, whether the curves keep clear of it, and whether it is clear and its terms lie below TINY."""
        clear, drop = self.kernel.clear(level, a, b), np.zeros(len(a), bool)
        todo = np.flatnonzero(clear)
        x = self.tree.w(level) / 2 * self.nodes
        for lo in range(0, len(todo), fmm.CHUNK):
            j = todo[lo : lo + fmm.CHUNK]
            with np.errstate(all="ignore"):
                k = self.kernel.at(level, (a[j], b[j]), x, x, self.dtype)
            self.values += k.size
            drop[j] = fmm.negligible(self.kernel, level, (a[j], b[j]), k, self.size)
        return clear, drop

    def count(self, level: int) -> int:
        return 2**level

    def basis_of(self, boxes: np.ndarray) -> np.ndarray:
        return boxes

    @staticmethod
    def owners(x: int, _rows: tuple[np.ndarray, ...], /) -> list[int]:
        return [x]

    def live(self, level: int, role: int, boxes: np.ndarray) -> np.ndarray:
        """The points of the role with a nonzero factor in each box of the level."""
        m = 2 ** (self.tree.depth - level)
        return self.start[role][(boxes + 1) * m] - self.start[role][boxes * m]

    def structure(self) -> tuple[list[Pairs], Pairs]:
        """The far pairs of every level and the near pairs, from admission alone."""
        far, a, b = [], np.zeros(1, int), np.zeros(1, int)
        for level in range(self.tree.depth + 1):
            pairs, (a, b) = self.admit(level, a, b)
            far.append(pairs)
            if level < self.tree.depth:
                a, b = children(a, b)
        return far, (a, b)

    def far_rows(self, far: list[Pairs]) -> dict[tuple[int, int, int], tuple[np.ndarray, ...]]:
        """Per (level, role, side), the leaf ranges (box, lo, hi) of the partners of the far pairs of each box and of its
        ancestors (M10a, Section 6.2); side 0 holds the partners before the box."""
        depth = self.tree.depth
        out = {}
        prev = {(role, side): (EMPTY, EMPTY, EMPTY) for role in (SOURCE, TARGET) for side in (0, 1)}
        for level in range(depth + 1):
            m = 2 ** (depth - level)
            a, b = far[level]
            for role in (SOURCE, TARGET):
                box, partner = (b, a) if role == SOURCE else (a, b)
                for side in (0, 1):
                    x, lo, hi = prev[role, side]
                    new = partner < box if side == 0 else partner > box
                    x = np.concatenate([2 * x, 2 * x + 1, box[new]])
                    lo = np.concatenate([lo, lo, partner[new] * m])
                    hi = np.concatenate([hi, hi, (partner[new] + 1) * m])
                    order = np.lexsort((lo, x))
                    prev[role, side] = out[level, role, side] = (x[order], lo[order], hi[order])
        return out

    def groups(self, level: int, role: int, side: int, rows: tuple[np.ndarray, ...]) -> Groups:
        """The far rows by block: block m holds the partners 2^m to 2^(m+1) box widths past the box's edge."""
        m = 2 ** (self.tree.depth - level)
        start = self.start[1 - role]
        x, lo, hi = rows
        found = []
        for block in range(level + 1):
            near, far = 2**block, 2 ** (block + 1)
            edges = ((x - far) * m, (x - near) * m) if side == 0 else ((x + 1 + near) * m, (x + 1 + far) * m)
            first, last = np.maximum(lo, edges[0]), np.minimum(hi, edges[1])
            ok = first < last
            found.append((x[ok], np.full(ok.sum(), block), start[first[ok]], start[last[ok]]))
        box, blocks, first, last = (np.concatenate(f) for f in zip(*found, strict=True))
        keep = np.flatnonzero(last > first)
        order = keep[np.lexsort((first[keep], blocks[keep], box[keep]))]
        box, blocks, first, last = box[order], blocks[order], first[order], last[order]
        ends = np.cumsum(last - first)
        begin = ends - (last - first)
        _, at = np.unique(box * (level + 2) + blocks, return_index=True)
        size = np.add.reduceat(last - first, at) if len(at) else EMPTY
        return Groups(box[at], blocks[at], size, begin[at], first, begin, ends)

    def edges(self, level: int) -> np.ndarray:
        """Per box of the level, the larger size of its two edges."""
        leaf, m = self.tree.w(self.tree.depth), 2 ** (self.tree.depth - level)
        boxes = np.arange(2**level)
        return np.maximum(np.abs(self.tree.start + boxes * m * leaf), np.abs(self.tree.start + (boxes + 1) * m * leaf))

    def conditions(self, w: Work, g: int, rows: np.ndarray) -> np.ndarray:
        """Per row of group g, the size of the coordinates in box widths: the larger of the box's edges and the row's
        point, plus a width, over a width."""
        partner = self.order[1 - w.role][w.groups.positions(g, rows)]
        coords = self.s[partner] if w.role == SOURCE else self.t[partner]
        width = self.tree.w(w.level)
        return (np.maximum(w.edge[w.groups.box[g]], np.abs(coords)) + width) / width

    def evaluate(self, w: Work, wanted: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        """The rows wanted of each group against its box's candidates, from one batch of kernel values."""
        gs = [g for g, r in wanted.items() if len(r)]
        if not gs:
            return {}
        rows = [w.groups.positions(g, wanted[g]) for g in gs]
        cols = [w.cands[int(w.groups.box[g])] for g in gs]
        pairs = [grid(r, c) for r, c in zip(rows, cols, strict=True)]
        v = self.entries(w.role, np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs]))
        out, at = {}, 0
        for g, r, c in zip(gs, rows, cols, strict=True):
            out[g] = v[at : at + len(r) * len(c)].reshape(len(r), len(c))
            at += len(r) * len(c)
        return out

    def build(self, far: list[Pairs]) -> None:
        """The bases of every level, role and side, from the leaves up to level 2."""
        rows = self.far_rows(far)
        for level in range(self.tree.depth, 1, -1):
            for role in (SOURCE, TARGET):
                for side in (0, 1):
                    below = self.bases.get((level + 1, role, side))
                    self.bases[level, role, side] = self.level(level, role, side, rows[level, role, side], below)

    def level(self, level: int, role: int, side: int, rows: tuple[np.ndarray, ...], below: Bases | None) -> Bases:
        """The bases of one level, role and side from samples and block checks (M10a, Sections 6.3 to 6.6); a box
        whose child has no basis has none."""
        taken = self.sampled(level, role, rows)
        cands = self.candidates(role, taken, below)
        if not cands:
            return Bases(np.full(self.count(level), -1))
        groups = self.groups(level, role, side, taken)
        mine: dict[int, list[int]] = {x: [] for x in cands}
        for g, x in enumerate(groups.box.tolist()):
            if x in mine:
                mine[x].append(g)
        samples = {g: EMPTY for gx in mine.values() for g in gx}
        values = {g: np.zeros((0, len(cands[int(groups.box[g])])), self.dtype) for g in samples}
        w = Work(level, role, side, groups, cands, self.edges(level), mine, samples, values)
        self.sample(w)
        for x in cands:
            if x not in w.failed:
                self.decompose(w, x)
        pending = [x for x in w.found if x not in w.failed]
        for r in range(1, MAX_ROUNDS + 1):
            if not pending:
                break
            pending = self.block_checks(w, r, pending)
        return self.finish(w, below, rows)

    def sampled(self, _level: int, _role: int, rows: tuple[np.ndarray, ...], /) -> tuple[np.ndarray, ...]:
        """The far rows the samples take: all of them."""
        return rows

    def candidates(self, role: int, rows: tuple[np.ndarray, ...], below: Bases | None) -> dict[int, np.ndarray]:
        """Per box with far rows, its points at the leaves and above them its children's skeletons where both have
        bases."""
        start = self.start[role]
        cands = {}
        for x in np.unique(rows[0]).tolist():
            if below is None:
                cands[x] = np.arange(start[x], start[x + 1])
            elif below.rank[2 * x] >= 0 and below.rank[2 * x + 1] >= 0:
                cands[x] = np.concatenate([below.skeleton[2 * x], below.skeleton[2 * x + 1]])
        return cands

    def finish(self, w: Work, below: Bases | None, rows: tuple[np.ndarray, ...]) -> Bases:
        """The bases that passed, with their tables composed down to the points; the failures go to the report."""
        out = Bases(np.full(self.count(w.level), -1))
        for x, reason in w.failed.items():
            self.boxes.update((w.level, box, w.side) for box in self.owners(x, rows))
            if reason.startswith("MAX_"):
                self.limits.add(reason)
        for x, b in w.found.items():
            if x in w.failed:
                continue
            out.rank[x] = len(b.skeleton)
            out.skeleton[x] = w.cands[x][b.skeleton]
            out.table[x], out.bound[x] = b.table, b.bound
            if below is None:
                out.composed[x] = b.table
            else:
                c0, c1 = self.basis_of(np.array([2 * x, 2 * x + 1])).tolist()
                k0 = below.rank[c0]
                out.composed[x] = np.hstack(
                    [b.table[:, :k0] @ below.composed[c0], b.table[:, k0:] @ below.composed[c1]],
                )
        return out

    def sample(self, w: Work) -> None:
        """Q0 rows per block, doubled while the block's rows alone have rank at least rows - 1, up to MAX_ROWS."""
        count, active = Q0, np.array(sorted(w.samples), int)
        while len(active):
            drawn = draw(w.state(active, 0, 0), w.groups.size[active], count)
            new = {g: np.setdiff1d(d[d >= 0], w.samples[g]) for g, d in zip(active.tolist(), drawn, strict=True)}
            self.merge(w, self.evaluate(w, new), new)
            more = []
            for g in active.tolist():
                x, block = int(w.groups.box[g]), w.values[g]
                if w.groups.size[g] <= count or x in w.failed or not np.isfinite(block).all():
                    continue
                m, _, least, _ = frame(block, self.eps, self.conditions(w, g, w.samples[g]), lags=self.LAGS)
                if rank(m, least) >= len(block) - 1:
                    if 2 * count > MAX_ROWS:
                        w.failed[x] = "MAX_ROWS"
                    else:
                        more.append(g)
            active, count = np.array(more, int), 2 * count

    @staticmethod
    def merge(w: Work, found: dict[int, np.ndarray], new: dict[int, np.ndarray]) -> None:
        """New rows join their groups' samples, in the order of their rows."""
        for g, block in found.items():
            rows = np.concatenate([w.samples[g], new[g]])
            order = np.argsort(rows, kind="stable")
            w.samples[g], w.values[g] = rows[order], np.concatenate([w.values[g], block])[order]

    def decompose(self, w: Work, x: int) -> None:
        """The basis of box x from its samples, or the reason it has none."""
        parts = [w.values[g] for g in w.mine[x]]
        block = np.concatenate(parts) if parts else np.zeros((0, len(w.cands[x])), self.dtype)
        conds = [self.conditions(w, g, w.samples[g]) for g in w.mine[x]]
        b = basis(block, self.eps, np.concatenate(conds) if conds else np.zeros(0), lags=self.LAGS)
        if isinstance(b, str):
            w.failed[x] = b
        else:
            w.found[x] = b

    def block_checks(self, w: Work, r: int, pending: list[int]) -> list[int]:
        """Round r of the checks: a fresh row per block; a box with a failed row takes it into its samples and decomposes
        again, and after MAX_ROUNDS rounds has no basis. The boxes to check again."""
        gs = np.array([g for x in pending for g in w.mine[x] if w.groups.size[g] > len(w.samples[g])], int)
        wanted = {}
        if len(gs):
            rest = w.groups.size[gs] - np.array([len(w.samples[g]) for g in gs.tolist()])
            drawn = draw(w.state(gs, r, 1), rest, 1)[:, 0]
            for g, d in zip(gs.tolist(), drawn.tolist(), strict=True):
                taken = w.samples[g]
                wanted[g] = np.array([d + np.searchsorted(taken - np.arange(len(taken)), d, side="right")])
        rows = self.evaluate(w, wanted)
        again = []
        for x in pending:
            mine = [g for g in w.mine[x] if g in rows]
            if not mine:
                continue
            e = np.concatenate([rows[g] for g in mine])
            b = w.found[x]
            cols = scaled(np.concatenate([w.values[g] for g in w.mine[x]]))[2]
            e0 = np.where(np.isfinite(e) & (np.abs(e) >= TINY), e, 0)
            conds = np.concatenate([self.conditions(w, g, wanted[g]) for g in mine])
            check = tolerance(self.eps, len(b.skeleton), skeleton.floor(e, conds, lags=self.LAGS))
            fail, worst = compare(e, e0[:, b.skeleton] @ b.table, check, cols)
            self.checked += len(e)
            self.failed += int(fail.sum())
            if not fail.any():
                self.largest = max(self.largest, worst)
            elif r == MAX_ROUNDS:
                w.failed[x] = "MAX_ROUNDS"
            else:
                bad = [g for g, f in zip(mine, fail.tolist(), strict=True) if f]
                self.merge(w, {g: rows[g] for g in bad}, {g: wanted[g] for g in bad})
                self.decompose(w, x)
                if x not in w.failed:
                    again.append(x)
        return again

    def descend(self, far: list[Pairs]) -> tuple[list[Far], Pairs]:
        """Every far pair checked through the composed tables, top down (M10a, Section 6.5): a pair that fails or whose
        box has no basis splits, and at the leaves it is near."""
        depth = self.tree.depth
        out, extra = [], (EMPTY, EMPTY)
        near: Pairs = (EMPTY, EMPTY)
        for level in range(depth + 1):
            (fa, fb), (sa, sb) = self.admit(level, *extra)
            a, b = np.concatenate([far[level][0], fa]), np.concatenate([far[level][1], fb])
            passed, check = self.check_pairs(level, a, b)
            order = np.lexsort((b[passed], a[passed]))
            out.append(Far(a[passed][order], b[passed][order], check[passed][order]))
            split = np.concatenate([a[~passed], sa]), np.concatenate([b[~passed], sb])
            if level == depth:
                near = split
            else:
                extra = children(*split)
        return out, near

    def check_pairs(self, level: int, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Which pairs pass the checks of their rows against all points of the source box and of their columns against
        all points of the target box, and their CHECK; keeps the couplings of those that pass."""
        passed, check = np.zeros(len(a), bool), np.zeros(len(a))
        self.couplings[level] = []
        if not len(a):
            return passed, check
        m = 2 ** (self.tree.depth - level)
        side_b = (a > b).astype(int)
        side_a = 1 - side_b
        tb = [self.bases[level, TARGET, side] for side in (0, 1)]
        sb = [self.bases[level, SOURCE, side] for side in (0, 1)]
        ra = np.where(side_a == 0, tb[0].rank[a], tb[1].rank[a])
        rb = np.where(side_b == 0, sb[0].rank[b], sb[1].rank[b])
        cond = self.kernel.condition(level, a, b)
        st, ss = self.start[TARGET], self.start[SOURCE]
        nt, ns = len(self.order[TARGET]), len(self.order[SOURCE])
        x_t = np.concatenate([[np.nan], self.s[self.order[TARGET]], [np.nan]])
        x_s = np.concatenate([[np.nan], self.t[self.order[SOURCE]], [np.nan]])
        jobs, ti, sj = [], [], []
        for p in np.flatnonzero((ra >= 0) & (rb >= 0)).tolist():
            x, y, u, v = int(a[p]), int(b[p]), int(side_a[p]), int(side_b[p])
            lo_a, hi_a, lo_b, hi_b = int(st[x * m]), int(st[(x + 1) * m]), int(ss[y * m]), int(ss[(y + 1) * m])
            rows = checked(hi_a - lo_a, key(level, x, u, TARGET, y, 0, 2))
            cols = checked(hi_b - lo_b, key(level, y, v, SOURCE, x, 0, 2))
            for i, j in (
                grid(tb[u].skeleton[x], sb[v].skeleton[y]),
                grid(lo_a + rows, np.arange(lo_b, hi_b)),
                grid(np.arange(lo_a, hi_a), lo_b + cols),
                grid(lo_a + rows, np.clip([lo_b - 1, hi_b], 0, ns - 1)),
                grid(np.clip([lo_a - 1, hi_a], 0, nt - 1), lo_b + cols),
            ):
                ti.append(i)
                sj.append(j)
            jobs.append((p, x, y, u, v, rows, cols, lo_a, hi_a, lo_b, hi_b))
        if not jobs:
            return passed, check
        values = self.value(self.order[TARGET][np.concatenate(ti)], self.order[SOURCE][np.concatenate(sj)])
        at = 0
        for p, x, y, u, v, rows, cols, lo_a, hi_a, lo_b, hi_b in jobs:
            ua, vb = tb[u].composed[x].T, sb[v].composed[y]
            ka, kb, na, nb = ua.shape[1], vb.shape[0], ua.shape[0], vb.shape[1]
            c = values[at : at + ka * kb].reshape(ka, kb)
            e_rows = values[at + ka * kb : at + ka * kb + len(rows) * nb].reshape(len(rows), nb)
            at += ka * kb + len(rows) * nb
            e_cols = values[at : at + na * len(cols)].reshape(na, len(cols)).T
            at += na * len(cols)
            edge_r = values[at : at + 2 * len(rows)].reshape(len(rows), 2)
            edge_c = values[at + 2 * len(rows) : at + 2 * len(rows) + 2 * len(cols)].reshape(2, len(cols)).T
            at += 2 * len(rows) + 2 * len(cols)
            check_r = tolerance(self.eps, max(ka, kb), skeleton.floor(e_rows, cond[p]))
            check_c = tolerance(self.eps, max(ka, kb), skeleton.floor(e_cols, cond[p]))
            check[p] = max(check_r.max(initial=0.0), check_c.max(initial=0.0))
            if not np.isfinite(c).all():
                continue
            fail_r, worst_r = compare(e_rows, ua[rows] @ c @ vb, check_r, along=(x_s[lo_b : hi_b + 2], edge_r))
            fail_c, worst_c = compare(e_cols, (ua @ c @ vb[:, cols]).T, check_c, along=(x_t[lo_a : hi_a + 2], edge_c))
            self.checked += len(rows) + len(cols)
            self.failed += int(fail_r.sum() + fail_c.sum())
            if not (fail_r.any() or fail_c.any()):
                passed[p] = True
                self.largest = max(self.largest, worst_r, worst_c)
                self.couplings[level].append((x, y, v, c))
        return passed, check


class SharedPlanner(Planner):
    """The planner on a Toeplitz form (M10a, Section 6.7): one basis per level, role and side in slots relative to the
    box, with source j in slot j and target i in slot first + i; one check and coupling per b - a."""

    LAGS = True

    def __init__(self, points: Points, eps: float, tree: fmm.Tree) -> None:
        super().__init__(points, eps, tree)
        form, lay = points.toeplitz, points.layout
        if form is None or lay is None:
            raise ValueError("shared bases need a Toeplitz form and a layout")
        self.form, self.h, self.theta, self.leaf = form, lay.h, lay.theta, tree.size or 1
        self.kernel = fmm.Shared(form, tree)
        self.left, self.right = np.asarray(form.left, float), np.asarray(form.right, float)
        self.size = largest(self.left) * largest(self.right)
        with np.errstate(all="ignore"):
            if np.iscomplexobj(np.asarray(form.core(np.array([lay.h])))):
                self.dtype = complex
        self.extent = ((0, len(self.t)), (lay.first, lay.first + len(self.s)))  # the slots of each role's points
        self.shifts: dict[int, list[tuple[np.ndarray, int, int, np.ndarray]]] = {}

    def slots(self, level: int) -> int:
        return self.leaf * 2 ** (self.tree.depth - level)

    @override
    def count(self, level: int) -> int:
        return 1

    @override
    def basis_of(self, boxes: np.ndarray) -> np.ndarray:
        return np.zeros_like(boxes)

    @staticmethod
    @override
    def owners(_x: int, rows: tuple[np.ndarray, ...], /) -> list[int]:
        return np.unique(rows[0]).tolist()

    @override
    def live(self, level: int, role: int, boxes: np.ndarray) -> np.ndarray:
        return np.full(len(boxes), self.slots(level))

    @override
    def screen(self, level: int, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Planner.screen once per b - a, on which the curves and the terms alone depend."""
        _, first, inverse = np.unique(b - a, return_index=True, return_inverse=True)
        clear, drop = super().screen(level, a[first], b[first])
        return clear[inverse], drop[inverse]

    def core(self, lag: np.ndarray) -> np.ndarray:
        """The core at J - I = lag slots, zero outside the support, CALL values at a time."""
        out = np.empty(len(lag), self.dtype)
        for lo in range(0, len(lag), CALL):
            u = (lag[lo : lo + CALL] - self.theta) * self.h
            with np.errstate(all="ignore"):
                v = np.broadcast_to(np.asarray(self.form.core(u), self.dtype), u.shape)
            out[lo : lo + CALL] = np.where(inside(self.points.support, np.zeros_like(u), u), v, 0)
        self.values += len(lag)
        return out

    @override
    def entries(self, role: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """The core at rows in the partner's slots and columns in the box's, both relative to the box."""
        return self.core(cols - rows if role == SOURCE else rows - cols)

    @override
    def conditions(self, w: Work, g: int, rows: np.ndarray) -> np.ndarray:
        """Per row of group g, as fmm.Shared.condition: its larger offset from the box's edges in box widths, plus one,
        over two."""
        d, m = w.groups.positions(g, rows), self.slots(w.level)
        return (np.maximum(np.abs(d), np.abs(d - m)) / m + 1) / 2

    @override
    def candidates(self, role: int, rows: tuple[np.ndarray, ...], below: Bases | None) -> dict[int, np.ndarray]:
        """The slots of a leaf, and above the leaves both children's skeleton where they have a basis."""
        if not len(rows[0]):
            return {}
        if below is None:
            return {0: np.arange(self.leaf)}
        if below.rank[0] < 0:
            return {}
        half = below.composed[0].shape[1]
        return {0: np.concatenate([below.skeleton[0], below.skeleton[0] + half])}

    @override
    def groups(self, level: int, role: int, side: int, rows: tuple[np.ndarray, ...]) -> Groups:
        """The far rows by block, in slots relative to the box: the union over the boxes of their partners' slots
        that hold points."""
        m, (lo_p, hi_p) = self.slots(level), self.extent[1 - role]
        x, lo, hi = rows
        lo, hi = np.maximum(lo * self.leaf, lo_p) - x * m, np.minimum(hi * self.leaf, hi_p) - x * m
        found = []
        for block in range(level + 1):
            near, far = 2**block * m, 2 ** (block + 1) * m
            edges = (-far, -near) if side == 0 else (m + near, m + far)
            first, last = union(np.maximum(lo, edges[0]), np.minimum(hi, edges[1]))
            found.append((np.full(len(first), block), first, last))
        blocks, first, last = (np.concatenate(f) for f in zip(*found, strict=True))
        ends = np.cumsum(last - first)
        begin = ends - (last - first)
        _, at = np.unique(blocks, return_index=True)
        size = np.add.reduceat(last - first, at) if len(at) else EMPTY
        return Groups(np.zeros(len(at), int), blocks[at], size, begin[at], first, begin, ends)

    @override
    def sampled(self, level: int, role: int, rows: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
        """The far rows of the boxes whose slots all hold points of the role, so that the samples read the core only at
        lags between points; the other boxes take the same basis, and their pairs pass or split by the pair checks."""
        m, (lo, hi) = self.slots(level), self.extent[role]
        keep = (rows[0] * m >= lo) & ((rows[0] + 1) * m <= hi)
        return tuple(r[keep] for r in rows)

    def existing(self, level: int, role: int, boxes: np.ndarray) -> np.ndarray:
        """The slots of a box of the level at which at least one of the boxes holds a point of the role."""
        m, (lo, hi) = self.slots(level), self.extent[role]
        count = np.zeros(m + 1, int)
        np.add.at(count, np.clip(lo - boxes * m, 0, m), 1)
        np.add.at(count, np.clip(hi - boxes * m, 0, m), -1)
        return np.flatnonzero(np.cumsum(count)[:m] > 0)

    @override
    def check_pairs(self, level: int, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Planner.check_pairs once per b - a, on the slots where some pair at that offset holds points; keeps the
        coupling and the target boxes of each offset that passes."""
        passed, check = np.zeros(len(a), bool), np.zeros(len(a))
        self.shifts[level] = []
        m, d = self.slots(level), b - a
        for delta in np.unique(d).tolist():
            u, v = (1, 0) if delta > 0 else (0, 1)
            tb, sb = self.bases[level, TARGET, u], self.bases[level, SOURCE, v]
            if tb.rank[0] < 0 or sb.rank[0] < 0:
                continue
            at = np.flatnonzero(d == delta)
            ti, sj = self.existing(level, TARGET, a[at]), self.existing(level, SOURCE, b[at])
            rows = ti[checked(len(ti), key(level, 0, u, TARGET, delta, 0, 2))]
            cols = sj[checked(len(sj), key(level, 0, v, SOURCE, delta, 0, 2))]
            beyond = [np.concatenate([x[:1] - 1, x, x[-1:] + 1]) for x in (sj, ti)]
            lags = [
                delta * m + q[None, :] - p[:, None]
                for p, q in ((tb.skeleton[0], sb.skeleton[0]), (rows, beyond[0]), (beyond[1], cols))
            ]
            values = np.split(
                self.core(np.concatenate([x.ravel() for x in lags])),
                np.cumsum([x.size for x in lags])[:-1],
            )
            c, full_r, full_c = (x.reshape(lag.shape) for x, lag in zip(values, lags, strict=True))
            full_c = full_c.T
            e_rows, e_cols = full_r[:, 1:-1], full_c[:, 1:-1]
            along_r = (lags[1] - self.theta, full_r[:, [0, -1]]) if full_r.size else None
            along_c = (lags[2].T - self.theta, full_c[:, [0, -1]]) if full_c.size else None
            ua, vb = tb.composed[0].T, sb.composed[0]
            cond = float(self.kernel.condition(level, a[at[:1]], b[at[:1]])[0])
            check_r = tolerance(self.eps, max(c.shape), skeleton.floor(e_rows, cond, lags=True))
            check_c = tolerance(self.eps, max(c.shape), skeleton.floor(e_cols, cond, lags=True))
            check[at] = max(check_r.max(initial=0.0), check_c.max(initial=0.0))
            if not np.isfinite(c).all():
                continue
            fail_r, worst_r = compare(e_rows, ua[rows] @ c @ vb[:, sj], check_r, along=along_r)
            fail_c, worst_c = compare(e_cols, (ua[ti] @ c @ vb[:, cols]).T, check_c, along=along_c)
            self.checked += len(rows) + len(cols)
            self.failed += int(fail_r.sum() + fail_c.sum())
            if not (fail_r.any() or fail_c.any()):
                passed[at] = True
                self.largest = max(self.largest, worst_r, worst_c)
                self.shifts[level].append((a[at], delta, v, c))
        return passed, check


@dataclass(frozen=True)
class Shifts:
    """The far field of a Toeplitz form: the shared table of each level, role and side, and per level the couplings by
    b - a with their target boxes and source side."""

    tables: dict[tuple[int, int, int], np.ndarray]
    couplings: dict[int, list[tuple[np.ndarray, int, int, np.ndarray]]]
    depth: int
    leaf: int
    targets: slice

    def apply(self, g: np.ndarray, dtype: type) -> np.ndarray:
        """Up the source tables by reshaped products, across the couplings per offset, down the target tables."""
        c = g.shape[1]
        x = np.zeros((2**self.depth * self.leaf, c), np.result_type(dtype, g))
        x[: len(g)] = g
        moments = self.up(x)
        out = np.zeros_like(x)
        for side in (0, 1):
            loc = self.down(side, moments, c, x.dtype)
            if loc is not None:
                out += np.matmul(self.tables[self.depth, TARGET, side].T, loc).reshape(-1, c)
        return out[self.targets]

    def up(self, x: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
        """The moments of each level and source side, (boxes, rank, columns), where the level has a basis."""
        moments = {}
        for side in (0, 1):
            mu = x.reshape(2**self.depth, self.leaf, -1)
            for level in range(self.depth, 1, -1):
                table = self.tables.get((level, SOURCE, side))
                if table is None:
                    break
                mu = np.matmul(table, mu.reshape(2**level, -1, x.shape[1]))
                moments[level, side] = mu
        return moments

    def down(self, side: int, moments: dict, c: int, dtype: np.dtype) -> np.ndarray | None:
        """The local coefficients of the target side at the leaves, from the couplings of every level above."""
        loc = None
        for level in range(SEPARATED, self.depth + 1):
            table = self.tables.get((level, TARGET, side))
            if table is None:
                continue
            if loc is None:
                loc = np.zeros((2**level, table.shape[0], c), dtype)
            else:
                loc = np.matmul(self.tables[level - 1, TARGET, side].T, loc).reshape(2**level, -1, c)
            for a, delta, v, coupling in self.couplings.get(level, []):
                if v != side:
                    loc[a] += np.matmul(coupling, moments[level, v][a + delta])
        return loc


class H2:
    """T by the H² (M10a, Section 6), set up once; apply changes no state."""

    def __init__(self, points: Points, eps: float) -> None:
        self.eps = eps
        self.tree = fmm.tree(points, fmm.order(eps))
        points = fmm.level(points)
        self.shared = points.layout is not None and points.toeplitz is not None
        plan = (SharedPlanner if self.shared else Planner)(points, eps, self.tree)
        structure, near = plan.structure()
        plan.build(structure)
        self.far, failed = plan.descend(structure)
        self.near = (np.concatenate([near[0], failed[0]]), np.concatenate([near[1], failed[1]]))
        self.dtype = plan.dtype
        self.left, self.right = plan.left, plan.right
        self.close: fmm.Blocks | fmm.Sparse | fmm.Diagonals
        if self.shared:
            self.close, bad = fmm.diagonals(points, self.tree, self.near, self.dtype)
        elif points.layout is None:
            self.close, bad = fmm.scattered(points, self.tree, self.near, self.dtype)
        else:
            self.close, bad = fmm.blocks(points, self.tree, self.near, self.dtype)
        found = [x for x in (bad, fmm.outer(self.left, self.right, points)) if x is not None]
        if found:
            raise NotFiniteError(*min(found))
        self.targets, self.sources = plan.order[TARGET], plan.order[SOURCE]
        self.ranks = {
            (level, side, role): plan.bases[level, role, side].rank.copy()
            for level in range(2, self.tree.depth + 1)
            for side in (0, 1)
            for role in (SOURCE, TARGET)
        }
        if isinstance(plan, SharedPlanner):
            tables = {k: b.table[0] for k, b in plan.bases.items() if b.rank[0] >= 0}
            self.shifts = Shifts(tables, plan.shifts, self.tree.depth, plan.leaf, slice(*plan.extent[TARGET]))
        else:
            self.up, self.down, self.across = self.operators(plan)
        self.report = self.summary(plan, failed)
        self.messages = warning(self.report)

    def operators(self, plan: Planner) -> tuple[dict, dict, dict]:
        """The tables of each role and side per level as block-diagonal matrices, and the couplings per level and
        source side."""
        depth, dtype = self.tree.depth, self.dtype
        offsets, tables = {}, {}
        for level in range(depth, 1, -1):
            for role in (SOURCE, TARGET):
                for side in (0, 1):
                    bases = plan.bases[level, role, side]
                    off = np.concatenate([[0], np.cumsum(np.maximum(bases.rank, 0))])
                    offsets[level, role, side] = off
                    if level == depth:
                        width, col = len(plan.order[role]), plan.start[role]
                    else:
                        below = offsets[level + 1, role, side]
                        width, col = int(below[-1]), below[::2]
                    pieces = [(int(off[x]), int(col[x]), t) for x, t in bases.table.items()]
                    tables[level, role, side] = stack(pieces, (int(off[-1]), width), dtype)
        up = {k: m for k, m in tables.items() if k[1] == SOURCE}
        down = {k: m.T.tocsr() for k, m in tables.items() if k[1] == TARGET}
        across = {}
        for level in range(2, depth + 1):
            for v in (0, 1):
                rows, cols = offsets[level, TARGET, 1 - v], offsets[level, SOURCE, v]
                pieces = [(int(rows[x]), int(cols[y]), c) for x, y, w, c in plan.couplings[level] if w == v]
                across[level, v] = stack(pieces, (int(rows[-1]), int(cols[-1])), dtype)
        return up, down, across

    def summary(self, plan: Planner, failed: Pairs) -> Report:
        """The report, with the terms of the near pairs whose far parents failed and of far pairs of full rank."""
        depth = self.tree.depth
        targets = np.bincount(self.tree.target_boxes, minlength=2**depth)
        sources = np.bincount(self.tree.source_boxes, minlength=2**depth)
        near = int((targets[self.near[0]] * sources[self.near[1]]).sum())
        exact = int((targets[failed[0]] * sources[failed[1]]).sum())
        for level, far in enumerate(self.far):
            if not len(far.a):
                continue
            t0, t1 = (plan.bases[level, TARGET, side].rank[plan.basis_of(far.a)] for side in (0, 1))
            s0, s1 = (plan.bases[level, SOURCE, side].rank[plan.basis_of(far.b)] for side in (0, 1))
            source_side = far.a > far.b
            ra, rb = np.where(source_side, t0, t1), np.where(source_side, s1, s0)
            live_a, live_b = plan.live(level, TARGET, far.a), plan.live(level, SOURCE, far.b)
            full = (ra == live_a) & (rb == live_b) & (ra > 0) & (rb > 0)
            terms = targets.reshape(2**level, -1).sum(1)[far.a] * sources.reshape(2**level, -1).sum(1)[far.b]
            exact += int(terms[full].sum())
        ranks = np.concatenate([r[r >= 0] for r in self.ranks.values()] or [EMPTY])
        bound = max((v for bases in plan.bases.values() for v in bases.bound.values()), default=0.0)
        return Report(
            levels=depth,
            ranks=(int(np.median(ranks)), int(ranks.max())) if len(ranks) else (0, 0),
            checked=plan.checked,
            failed=plan.failed,
            largest=plan.largest,
            bound=bound,
            exact=exact / max(1, len(plan.s) * len(plan.t)),
            boxes=tuple(sorted(plan.boxes)),
            limits=tuple(sorted(plan.limits)),
            values=plan.values + near,
        )

    def apply(self, f: np.ndarray) -> np.ndarray:
        """T f for f of shape (n,) or (n, m), real or complex."""
        f = np.asarray(f)
        x = f.reshape(len(f), -1)
        if np.iscomplexobj(x):
            x = np.concatenate([x.real, x.imag], axis=1)
        _, e = np.frexp(np.abs(x).max(axis=0))
        k = e - np.clip(e, -SPAN, SPAN)
        g = self.right[:, None] * np.ldexp(x, -k)
        out = self.close.apply(g) + self.far_field(g)
        out = ldexp(out * self.left[:, None], k)
        if np.iscomplexobj(f):
            out = out[:, : x.shape[1] // 2] + 1j * out[:, x.shape[1] // 2 :]
        return out.reshape((len(out), *f.shape[1:]))

    def far_field(self, g: np.ndarray) -> np.ndarray:
        """Up the tables of the sources, across the couplings, down the tables of the targets (M10a, Section 6.10)."""
        depth = self.tree.depth
        if self.shared:
            return self.shifts.apply(g, self.dtype)
        out = np.zeros((len(self.left), g.shape[1]), np.result_type(self.dtype, g))
        if depth < SEPARATED:
            return out
        moments = {}
        for side in (0, 1):
            m = g[self.sources]
            for level in range(depth, 1, -1):
                m = self.up[level, SOURCE, side] @ m
                moments[level, side] = m
        for side in (0, 1):
            loc = self.across[2, 1 - side] @ moments[2, 1 - side]
            for level in range(3, depth + 1):
                loc = self.down[level - 1, TARGET, side] @ loc + self.across[level, 1 - side] @ moments[level, 1 - side]
            out[self.targets] += self.down[depth, TARGET, side] @ loc
        return out
