# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The FMM of a core plan in C (core design of 2026-11-01, Sections 6.6 and 6.7): its pairs, operators and near blocks.

backends/fmm.py is the reference: the same tree, rates, admissibility and operators, on the General kernel and Slots,
and on the Shared kernel of a Toeplitz form with its Diagonals.
"""

import math

from libc.math cimport INFINITY, exp, fabs, frexp, isfinite, ldexp, log, sqrt
from libc.stdint cimport int64_t, uint8_t
from libc.string cimport memset
from scipy.linalg.cython_blas cimport dgemm

import numpy as np

from openconv._core import Fallback
from openconv._core.dense import join, split
from openconv.backends import fmm as python
from openconv.memory import Budget

from openconv._core.apply cimport csr_add
from openconv._core.kernel cimport Kern, curves_t

cdef double MACHINE = python.MACHINE
cdef double TINY = python.TINY
cdef double RHO = python.RHO
cdef double LIMIT = python.LIMIT
cdef double APART = python.APART
cdef int SAMPLES = python.SAMPLES
cdef int SPAN = python.SPAN
MAX_BLAS = 2**31 - 1  # the sizes of a dgemm call are C ints
CHUNK = python.CHUNK
SIGNS = {"r > y": 1.0, "r < y": -1.0}
EDGES = np.array([-1.0, 0.0, 1.0])  # the flat test of a zero pair, in half widths

cdef enum:  # the codes of backends.fmm
    SPLIT = 0
    FAR = 1
    DROP = 2
    OWN = 3


class Line:
    """The kernel on a line t = s + u from the outermost target on the other side, for fmm.rates."""

    def __init__(self, kern, targets):
        self.kern, self.targets = kern, targets

    def line(self, side, u):
        s = self.targets.max() if side < 0 else self.targets.min()
        u = np.asarray(u, float)
        return self.kern.outer(np.full((1, 1), s), (s + u).reshape(1, -1)).reshape(u.shape)


def setup(Kern kern, points, double eps, budget=None):
    """The tree, rates, far pairs with their operators and near blocks of a core plan, as the attributes of CoreFMM;
    OverBudgetError where they would hold more bytes than budget."""
    p = python.order(eps)
    chebyshev = python.Chebyshev(p)
    tree = python.tree(points, p)
    if 2**tree.depth * max(tree.size, p) > MAX_BLAS:
        raise Fallback("a tree past the ints of BLAS")
    lay, form = points.layout, points.toeplitz
    shared = form is not None
    targets = np.asarray(points.targets, float)
    left_rate, right_rate = python.rates(python.Shared(form, tree) if shared else Line(kern, targets), tree)
    # a one-sided support leaves the kernel zero on the other side, which takes this side's rate
    left_rate, right_rate = {"r > y": (right_rate, right_rate), "r < y": (left_rate, left_rate)}.get(
        points.support,
        (left_rate, right_rate),
    )
    rates = tuple(sorted({left_rate, right_rate}))
    sides = (rates.index(left_rate), rates.index(right_rate))
    if shared:
        left, right = np.asarray(form.left, float), np.asarray(form.right, float)
    else:
        left = np.ones(len(targets)) if points.scale is None else np.asarray(points.scale, float)
        right = np.asarray(points.weights, float)
    if python.outer(left, right, points) is not None:
        raise Fallback("a term that is not finite")
    size = python.largest(left) * python.largest(right)
    far, own, near = traverse(kern, points, tree, chebyshev, rates, sides, size, eps, Budget(budget))
    field, held = diagonals(points, tree, near) if shared else (blocks(kern, points, tree, near), None)
    slots = python.Slots(lay, tree, chebyshev, rates)
    used = [[level for level, groups in enumerate(far) if len(groups[r]["ops"])] for r in range(len(rates))]
    top = [min(levels, default=tree.depth + 1) for levels in used]
    return {
        "p": p,
        "depth": tree.depth,
        "size": tree.size,
        "first": lay.first,
        "targets": len(targets),
        "sources": len(points.sources),
        "rates": rates,
        "top": top,
        "left": left,
        "right": right,
        "up": slots.up,
        "down": slots.down,
        "children": np.array(chebyshev.children),
        "steps": [steps(chebyshev, tree, lam, level) for lam, level in zip(rates, top)],
        "far": far,
        "near": field,
        "held": held,
        "shared": shared,
        "own": own,
        "bases": [bases(chebyshev, tree, lay, level) if len(pairs.a) else None for level, pairs in enumerate(own)],
        "h": lay.h,
        "theta": lay.theta,
    }


def bases(chebyshev, tree, lay, int level):
    """The Lagrange bases at the sources and at the targets of a box of the level, as Slots.own takes them."""
    size = tree.size << (tree.depth - level)
    t0 = (1 - lay.theta) / 2 - size / 2
    k = np.arange(size)
    return tuple(np.ascontiguousarray(chebyshev.basis((k + x) * 2 / size)) for x in (t0, t0 + lay.theta))


def steps(chebyshev, tree, double lam, int top):
    """The steps up and down from each parent level from top on, as FMM.far_field takes them, by columns.

    [level, 0] is the p x 2p step up [e L | R / e], [level, 1] the 2p x p step down [L^T / e; e R^T]: e = exp(lam w / 4)
    """
    left, right = (np.asarray(c, float) for c in chebyshev.children)
    out = np.zeros((tree.depth, 2, 2 * chebyshev.p**2))
    for level in range(top, tree.depth):
        e = exp(lam * tree.w(level) / 4)  # the children's centres lie w / 4 left and right
        out[level, 0] = np.hstack([e * left, right / e]).T.ravel()
        out[level, 1] = np.hstack([left / e, e * right]).ravel()
    return out


def traverse(Kern kern, points, tree, chebyshev, rates, sides, double size, double eps, budget):
    """The far pairs of each level as groups per rate, those at rates of their own, and the near pairs of leaves, as
    FMM.traverse."""
    depth = tree.depth
    tb, sb = (np.asarray(x, np.int64) for x in (tree.target_boxes, tree.source_boxes))
    rows, cols = (np.asarray(x, np.int64) for x in points.left_out)
    leaf = np.unique((tb[rows] << depth) + sb[cols])  # the pairs of leaves that hold a left-out pair
    la, lb = leaf >> depth, leaf & ((1 << depth) - 1)
    sign = SIGNS.get(points.support)
    least, most = np.full(2**depth, np.inf), np.full(2**depth, -np.inf)
    if sign is not None:  # the least sign s of each target leaf and the largest sign t of each source leaf
        np.minimum.at(least, tb, sign * np.asarray(points.targets, float))
        np.maximum.at(most, sb, sign * np.asarray(points.sources, float))
    a, b = np.zeros(1, np.int64), np.zeros(1, np.int64)
    far, own = [], []
    for level in range(depth + 1):
        shift = depth - level
        targets = np.bincount(tb >> shift, minlength=2**level)
        sources = np.bincount(sb >> shift, minlength=2**level)
        keep = (targets[a] > 0) & (sources[b] > 0)
        if sign is not None:
            keep &= most.reshape(2**level, -1).max(1)[b] > least.reshape(2**level, -1).min(1)[a]
        a, b = a[keep], b[keep]
        held = np.isin((a << level) + b, np.unique(((la >> shift) << level) + (lb >> shift)))
        form = points.toeplitz
        code, groups, pairs = admit(kern, tree, chebyshev, rates, sides, size, eps, level, a, b, held, budget, form)
        far.append(groups)
        own.append(pairs)
        a, b = a[code == SPLIT], b[code == SPLIT]
        terms = targets[a] * sources[b]
        terms = terms if level == depth else np.minimum(terms, chebyshev.p**2)
        budget.reserve(python.least(terms, shared=form is not None))
        if level < depth:
            a = ((a[:, None] << 1) + np.array([0, 0, 1, 1])).ravel()
            b = ((b[:, None] << 1) + np.array([0, 1, 0, 1])).ravel()
    return far, own, (a, b)


def admit(Kern kern, tree, chebyshev, rates, sides, size, eps, int level, a, b, held, budget, form=None):
    """The code of each pair, its far pairs per rate as FMM.admit and _group (boxes, starts, b and the operators), and
    those at rates of their own as an Own. On a Toeplitz form the groups are diagonals: d, starts, a and ops."""
    p = chebyshev.p
    rate = np.where(b >= a, sides[1], sides[0]).astype(np.int64)
    lam = np.asarray(rates)[rate]
    w = tree.w(level)
    usable = ~((a == b) & (sides[0] != sides[1])) & (np.abs(lam) * w / 2 <= LIMIT)
    code = np.full(len(a), SPLIT, np.int8)
    todo = np.flatnonzero(~held)
    x = w / 2 * chebyshev.nodes
    with np.errstate(over="ignore"):  # rates past LIMIT overflow here; usable leaves their pairs out
        shifts = np.array([np.exp(r * (x[None, :] - x[:, None])) for r in rates])  # [i, j]: exp(lam (x_j - x_i))
    if form is not None:
        code, groups = admit_shared(
            form, chebyshev, size, eps, level, w, x, shifts, rates, a, b, rate, usable, todo, budget,
        )
        return code, groups, python.Own(a[:0], b[:0], np.zeros(0), np.zeros(0), np.zeros((0, p, p)))
    ops = [np.zeros((0, p, p))]
    owned = [(np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros((0, p, p)))]
    for lo in range(0, len(todo), CHUNK):
        j = todo[lo : lo + CHUNK]
        general = python.clear(tree, kern.general, level, a[j], b[j]) if kern.general else np.ones(len(j), bool)
        found, m, (index, lam_a, lam_b, tilted) = batch(
            kern,
            tree.start,
            w,
            depth=tree.depth,
            level=level,
            size=size,
            eps=eps,
            x=x,
            coefficients=chebyshev.coefficients,
            derivative=chebyshev.derivative / (w / 2),
            y=w / 2 * chebyshev.extrema,
            basis=chebyshev.at_extrema,
            slope=chebyshev.at_extrema @ (chebyshev.derivative / (w / 2)),
            shifts=shifts,
            rates=np.asarray(rates, float),
            a=np.ascontiguousarray(a[j]),
            b=np.ascontiguousarray(b[j]),
            rate=rate[j],
            usable=usable[j].view(np.uint8),
            general=general.view(np.uint8),
        )
        code[j] = found
        ops.append(m)
        owned.append((j[index], lam_a, lam_b, tilted))
        budget.take(m.nbytes + tilted.nbytes)
    ops = np.concatenate(ops)
    f = np.flatnonzero(code == FAR)
    order = np.lexsort((b[f], a[f], rate[f]))
    f, ops = f[order], ops[order]
    groups = []
    for r in range(len(rates)):
        lo, hi = np.searchsorted(rate[f], [r, r + 1])
        boxes, starts = np.unique(a[f[lo:hi]], return_index=True)
        groups.append({"boxes": boxes, "starts": starts.astype(np.int64), "b": b[f[lo:hi]], "ops": ops[lo:hi]})
    g, lam_a, lam_b, tilted = (np.concatenate(x) for x in zip(*owned, strict=True))
    order = np.lexsort((b[g], a[g]))
    g, lam_a, lam_b, tilted = g[order], lam_a[order], lam_b[order], tilted[order]
    return code, groups, python.Own(a[g], b[g], lam_a, lam_b, np.ascontiguousarray(tilted))


def admit_shared(form, chebyshev, size, eps, int level, double w, x, shifts, rates, a, b, rate, usable, todo, budget):
    """admit on a Toeplitz form: one pair per key (b - a) 2 + rate goes to shared_batch, and its code to all of them."""
    p = chebyshev.p
    d = b - a
    _, first, inverse = np.unique(d[todo] * 2 + rate[todo], return_index=True, return_inverse=True)
    j = todo[first]
    offsets = np.array([complex(u).real for u in form.offsets])
    pairs = any(complex(u).imag != 0 for u in form.offsets)  # then NumPy's test of Shared.clear takes each chunk
    found, ops = [np.zeros(0, np.int8)], [np.zeros((0, p, p))]
    for lo in range(0, len(j), CHUNK):
        k = j[lo : lo + CHUNK]
        c, m = shared_batch(
            form.core,
            w,
            level=level,
            size=size,
            eps=eps,
            x=x,
            coefficients=chebyshev.coefficients,
            derivative=chebyshev.derivative / (w / 2),
            y=w / 2 * chebyshev.extrema,
            basis=chebyshev.at_extrema,
            slope=chebyshev.at_extrema @ (chebyshev.derivative / (w / 2)),
            shifts=shifts,
            rates=np.asarray(rates, float),
            offsets=offsets,
            d=np.ascontiguousarray(d[k]),
            rate=rate[k],
            usable=usable[k].view(np.uint8),
            cleared=python.shared_clear(form.offsets, w, d[k]).view(np.uint8) if pairs else np.zeros(0, np.uint8),
        )
        found.append(c)
        ops.append(m)
        budget.take(m.nbytes)
    found, ops = np.concatenate(found), np.concatenate(ops)
    code, op = np.full(len(a), SPLIT, np.int8), np.zeros(len(a), np.int64)
    code[todo], op[todo] = found[inverse], (np.cumsum(found == FAR) - 1)[inverse]
    f = np.flatnonzero(code == FAR)
    f = f[np.lexsort((b[f], a[f], rate[f]))]
    groups = []
    for r in range(len(rates)):
        lo, hi = np.searchsorted(rate[f], [r, r + 1])
        g = f[lo:hi][np.argsort(op[f[lo:hi]], kind="stable")]
        k, starts = np.unique(op[g], return_index=True)
        groups.append(
            {
                "d": np.ascontiguousarray(d[g[starts]], np.int64),
                "starts": starts.astype(np.int64),
                "a": np.ascontiguousarray(a[g], np.int64),
                "ops": np.ascontiguousarray(ops[k]),
            },
        )
    return code, groups


cdef bint clear(const curves_t *C, double ca, double cb, double w) noexcept nogil:
    """Whether every curve keeps outside the ellipse RHO around box b, for s over box a widened by w / 2."""
    cdef int c, k
    cdef double s, z, least
    for c in range(C.count):
        least = INFINITY
        for k in range(SAMPLES):
            s = ca + (-1.0 + 2.0 * k / (SAMPLES - 1)) * w
            z = fabs((C.a[c] * s + C.b[c] - cb) / (w / 2))
            if isfinite(z):  # fmm.bernstein at real z, as NumPy rounds it
                least = min(least, 1.0 if z <= 1 else z + sqrt(z - 1) * sqrt(z + 1))
        if not least >= RHO:
            return False
    return True


cdef int resolved(
    int p,
    const double *C,
    const double *D,
    const double *m,
    double floor,
    const double *x,
    double ca,
    double cb,
    bint lag,
    double la,
    double lb,
    double *work,
) noexcept nogil:
    """fmm.resolved of one operator as 0, 1, or 2 where it resolves only through the nodes, from the last two rows and
    columns of C m C^T, with FMM.rounding at s = ca + x_i and t = cb + x_j, or at t - s = cb + x_j - x_i where lag."""
    cdef int r, i, j, k
    cdef double v, tail = 0.0, lo = INFINITY, hi = 0.0, least = INFINITY, nodes = INFINITY, row_lo, row_hi, ds, dt, g
    cdef bint pos = True, neg = True, row_pos, row_neg, bad = False
    cdef double *R = work  # rows p - 2 and p - 1 of C m
    cdef double *Q = work + 2 * p  # m times rows p - 2 and p - 1 of C
    for r in range(2):
        for j in range(p):
            v = 0.0
            for k in range(p):
                v = v + C[(p - 2 + r) * p + k] * m[k * p + j]
            R[r * p + j] = v
        for i in range(p):
            v = 0.0
            for j in range(p):
                v = v + m[i * p + j] * C[(p - 2 + r) * p + j]
            Q[r * p + i] = v
    for r in range(2):
        for k in range(p):
            v = 0.0
            for j in range(p):
                v = v + R[r * p + j] * C[k * p + j]
            if not isfinite(v):
                return False
            tail = max(tail, fabs(v))
            v = 0.0
            for i in range(p):
                v = v + C[k * p + i] * Q[r * p + i]
            if not isfinite(v):
                return False
            tail = max(tail, fabs(v))
    for i in range(p):
        row_pos, row_neg, row_lo, row_hi = True, True, INFINITY, 0.0
        for j in range(p):
            v = m[i * p + j]
            row_pos, row_neg = row_pos and v > 0, row_neg and v < 0
            row_lo, row_hi = min(row_lo, fabs(v)), max(row_hi, fabs(v))
        pos, neg = pos and row_pos, neg and row_neg
        lo, hi = min(lo, row_lo), max(hi, row_hi)
        least = min(least, row_lo if row_pos or row_neg else row_hi)
    if pos or neg:
        return tail <= floor * lo
    if least > 0 and tail <= floor * least:
        return 1
    if not tail <= floor * hi:
        return 0
    for i in range(p):
        for j in range(p):
            ds, dt = 0.0, 0.0
            for k in range(p):
                ds = ds + D[i * p + k] * m[k * p + j]
                dt = dt + m[i * p + k] * D[j * p + k]
            ds, dt = ds + la * m[i * p + j], dt - lb * m[i * p + j]
            if lag:
                g = fabs((cb + (x[j] - x[i])) * dt)
            else:
                g = fabs((ca + x[i]) * ds) + fabs((cb + x[j]) * dt)
            v = fabs(m[i * p + j]) + MACHINE * g / floor
            bad = bad or v != v
            nodes = min(nodes, v)
    if bad:  # a derivative that overflows: the smallest row alone, as np.fmax
        nodes = 0.0
    v = min(hi, max(least, nodes))
    return 2 if tail <= floor * v and v > 0 else 0


cdef bint between(
    int p,
    const double *B,
    const double *E,
    const double *m,
    Py_ssize_t si,
    Py_ssize_t sj,
    const double *k,
    const double *y,
    double ca,
    double cb,
    bint lag,
    double la,
    double lb,
    double eps,
    double *work,
) noexcept nogil:
    """FMM.between of one operator, m[i si + j sj], from the kernel k at the p + 1 places y in both variables, B the
    Lagrange polynomials there and E their derivatives, with s, t and lag as in resolved."""
    cdef int q = p + 1, a, b, i, j
    cdef double v, z, ds, dt, g, mc
    cdef double *T = work  # B m
    cdef double *U = work + q * p  # E m
    for a in range(q):
        for j in range(p):
            v, z = 0.0, 0.0
            for i in range(p):
                v = v + B[a * p + i] * m[i * si + j * sj]
                z = z + E[a * p + i] * m[i * si + j * sj]
            T[a * p + j], U[a * p + j] = v, z
    for a in range(q):
        for b in range(q):
            v, ds, dt = 0.0, 0.0, 0.0
            for j in range(p):
                v = v + T[a * p + j] * B[b * p + j]
                dt = dt + T[a * p + j] * E[b * p + j]
                ds = ds + U[a * p + j] * B[b * p + j]
            mc = k[a * q + b] * exp(lb * y[b] - la * y[a])
            ds, dt = ds + la * v, dt - lb * v
            if lag:
                g = fabs((cb + (y[b] - y[a])) * dt)
            else:
                g = fabs((ca + y[a]) * ds) + fabs((cb + y[b]) * dt)
            if not fabs(v - mc) <= (10 * eps * fabs(mc) + 10 * MACHINE * (fabs(mc) + g)) / 2:
                return False
    return True


cdef double noise(int p, const double *k, double condition) noexcept nogil:
    """fmm.noise of one pair: the float64 noise of samples of one sign, relative to their size, else 0."""
    cdef int e
    cdef bint pos = True, neg = True
    cdef double lo = INFINITY, hi = 0.0
    for e in range(p * p):
        pos, neg = pos and k[e] > 0, neg and k[e] < 0
        lo, hi = min(lo, fabs(k[e])), max(hi, fabs(k[e]))
    if not (pos or neg):
        return 0.0
    return (condition * (log(hi) - log(lo)) + 1) * MACHINE


cdef int own(
    int p,
    const double *k,
    const double *x,
    double lam,
    double half,
    double floor,
    const double *C,
    const double *D,
    double ca,
    double cb,
    double *tilted,
    double *work,
    double *rate_a,
    double *rate_b,
) noexcept nogil:
    """resolved of a pair its side's rate leaves unresolved, at the rates that flatten its samples (fmm.slopes), with
    those rates in rate_a and rate_b and the tilted kernel in tilted, row by row."""
    cdef int i, j
    cdef double unit = 0.0, zz = 0.0, za = 0.0, zb = 0.0, row, col, lam_a, lam_b, d1, d2
    for i in range(p):
        unit = max(unit, fabs(x[i]))
    for i in range(p):
        zz = zz + (x[i] / unit) * (x[i] / unit)
    for i in range(p):
        row, col = 0.0, 0.0
        for j in range(p):
            row = row + log(fabs(k[i * p + j]))
            col = col + log(fabs(k[j * p + i]))
        za = za + row / p * (x[i] / unit)
        zb = zb + col / p * (x[i] / unit)
    lam_a, lam_b = za / zz / unit, -zb / zz / unit
    rate_a[0], rate_b[0] = lam_a, lam_b
    d1, d2 = fabs(lam_a - lam), fabs(lam_b - lam)
    if not (d1 == d1 and d2 == d2 and max(d1, d2) * half > APART):
        return 0
    if not (fabs(lam_a) * half <= LIMIT and fabs(lam_b) * half <= LIMIT):
        return 0
    for i in range(p):
        for j in range(p):
            tilted[i * p + j] = k[i * p + j] * exp(lam_b * x[j] - lam_a * x[i])
    return resolved(p, C, D, tilted, floor, x, ca, cb, False, lam_a, lam_b, work)


cdef bint shared_clear(Py_ssize_t count, const double *offsets, const double *lin, double d, double w) noexcept nogil:
    """Shared.clear of a pair at b - a = d: every curve t = s + u keeps outside the ellipse RHO, as NumPy rounds it."""
    cdef Py_ssize_t c
    cdef int k
    cdef double z, least, inverse = 1.0 / (w / 2)  # NumPy divides a complex by a real as times its inverse
    for c in range(count):
        least = INFINITY
        for k in range(SAMPLES):
            z = fabs(((lin[k] * w - d * w) + offsets[c]) * inverse)
            least = min(least, 1.0 if z <= 1 else z + sqrt(z - 1) * sqrt(z + 1))
        if not least >= RHO:
            return False
    return True


def shared_batch(
    core,
    double w,
    *,
    int level,
    double size,
    double eps,
    const double[::1] x,
    const double[:, ::1] coefficients,
    const double[:, ::1] derivative,
    const double[::1] y,
    const double[:, ::1] basis,
    const double[:, ::1] slope,
    const double[:, :, ::1] shifts,
    const double[::1] rates,
    const double[::1] offsets,
    const int64_t[::1] d,
    const int64_t[::1] rate,
    const uint8_t[::1] usable,
    const uint8_t[::1] cleared,
):
    """The codes of a batch of pairs at b - a = d as FMM.batch on the Shared kernel, and the operators of the far ones
    in order, each stored by columns: the kernel at the nodes is the core at d w + x_j - x_i. cleared, where not
    empty, holds Shared.clear of each pair, which complex offsets take from NumPy. y, basis and slope: FMM.between."""
    cdef Py_ssize_t count = d.shape[0], nc = 0, ng = 0, q, e, i, j, c
    cdef int p = x.shape[0]
    cdef double half = w / 2, floor, lam, span, least = max(eps, 4 * MACHINE)
    cdef bint finite, zero, ok, given = cleared.shape[0] > 0
    cdef const double[::1] lin = np.linspace(-1, 1, SAMPLES)
    code = np.full(count, SPLIT, np.int8)
    cdef signed char[::1] codes = code
    picked = np.empty(count, np.int64)
    cdef int64_t[::1] cl = picked
    with nogil:
        for q in range(count):
            if given:
                ok = cleared[q] != 0
            else:
                ok = shared_clear(offsets.shape[0], &offsets[0] if offsets.shape[0] else NULL, &lin[0], <double> d[q], w)
            if ok:
                cl[nc] = q
                nc += 1
    picked = picked[:nc]
    lag, nodes = np.asarray(d)[picked], np.asarray(x)
    with np.errstate(all="ignore"):
        u = lag[:, None, None] * w + (nodes - nodes[:, None])
        K = np.ascontiguousarray(np.broadcast_to(np.asarray(core(u), float), u.shape))
    cdef const double[:, :, ::1] Kv = K
    state = np.zeros(nc, np.int8)  # 1 for a zero pair, 2 for a good one
    cdef signed char[::1] st = state
    with nogil:
        for q in range(nc):
            finite, zero = True, True
            for e in range(p * p):
                finite = finite and isfinite((&Kv[q, 0, 0])[e])
                zero = zero and fabs((&Kv[q, 0, 0])[e]) * size < TINY
            if finite and zero:
                st[q] = 1
            elif finite and usable[cl[q]]:
                st[q] = 2
    zeros = np.flatnonzero(state == 1)
    if len(zeros):
        edges = half * EDGES
        with np.errstate(all="ignore"):
            u = lag[zeros, None, None] * w + (edges - edges[:, None])
            flat = (np.abs(np.broadcast_to(np.asarray(core(u), float), u.shape)) * size < TINY).all(axis=(1, 2))
        code[picked[zeros[flat]]] = DROP
    good = np.count_nonzero(state == 2)
    ops, kept, where = np.empty((good, p, p)), np.zeros(good, np.int8), np.empty(good, np.int64)
    cdef double[:, :, ::1] O = ops
    cdef signed char[::1] kp = kept  # resolved of each good pair
    cdef int64_t[::1] wh = where
    m, work = np.empty((p, p)), np.empty(2 * (p + 1) * p)
    cdef double[:, ::1] M = m
    cdef double[::1] W = work
    cdef const double[:, ::1] C = coefficients, D = derivative
    with nogil:
        for q in range(nc):
            if st[q] != 2:
                continue
            for i in range(p):
                for j in range(p):
                    M[i, j] = Kv[q, i, j] * shifts[rate[cl[q]], i, j]
            floor = max(least, noise(p, &Kv[q, 0, 0], (fabs(<double> d[cl[q]]) + 1) / 2))
            lam, span = rates[rate[cl[q]]], <double> d[cl[q]] * w
            kp[ng] = resolved(p, &C[0, 0], &D[0, 0], &M[0, 0], floor, &x[0], 0.0, span, True, lam, lam, &W[0])
            if kp[ng] == 1:
                codes[cl[q]] = FAR
            if kp[ng]:
                for i in range(p):
                    for j in range(p):
                        O[ng, j, i] = M[i, j]
            wh[ng] = q
            ng += 1
    check = np.flatnonzero(kept == 2)
    cdef const int64_t[::1] ck = check
    cdef const double[:, :, ::1] Kc
    cdef const double[:, ::1] B = basis, E = slope
    if len(check):
        with np.errstate(all="ignore"):
            u = lag[where[check], None, None] * w + (np.asarray(y) - np.asarray(y)[:, None])
            Kc = np.ascontiguousarray(np.broadcast_to(np.asarray(core(u), float), u.shape))
        with nogil:
            for c in range(ck.shape[0]):
                q = wh[ck[c]]
                lam, span = rates[rate[cl[q]]], <double> d[cl[q]] * w
                if between(p, &B[0, 0], &E[0, 0], &O[ck[c], 0, 0], 1, p, &Kc[c, 0, 0], &y[0], 0.0, span, True, lam,
                           lam, eps, &W[0]):
                    kp[ck[c]] = 1
                    codes[cl[q]] = FAR
    return code, ops[kept == 1]


def batch(
    Kern kern,
    double start,
    double w,
    *,
    int depth,
    int level,
    double size,
    double eps,
    const double[::1] x,
    const double[:, ::1] coefficients,
    const double[:, ::1] derivative,
    const double[::1] y,
    const double[:, ::1] basis,
    const double[:, ::1] slope,
    const double[:, :, ::1] shifts,
    const double[::1] rates,
    const int64_t[::1] a,
    const int64_t[::1] b,
    const int64_t[::1] rate,
    const uint8_t[::1] usable,
    const uint8_t[::1] general,
):
    """The codes of a batch of pairs as FMM.batch, the operators of the far ones in order, each stored by columns, and
    the places, rates and tilted operators of those at rates of their own, row by row. y, basis and slope:
    FMM.between."""
    cdef Py_ssize_t count = a.shape[0], nc = 0, ng = 0, no = 0, q, e, i, j, c, o, nk
    cdef int p = x.shape[0]
    cdef double half = w / 2, ca, cb, floor, lam, least = max(eps, 4 * MACHINE)
    cdef bint finite, zero
    code = np.full(count, SPLIT, np.int8)
    cdef signed char[::1] codes = code
    picked = np.empty(count, np.int64)
    cdef int64_t[::1] cl = picked
    with nogil:
        for q in range(count):
            ca, cb = start + (<double> a[q] + 0.5) * w, start + (<double> b[q] + 0.5) * w
            if general[q] and clear(&kern.C, ca, cb, w):  # general: the curves of the table factors
                cl[nc] = q
                nc += 1
    picked = picked[:nc]
    centre_a = start + (np.asarray(a)[picked] + 0.5) * w
    centre_b = start + (np.asarray(b)[picked] + 0.5) * w
    K = kern.outer(centre_a[:, None] + np.asarray(x), centre_b[:, None] + np.asarray(x))
    cdef const double[:, :, ::1] Kv = K
    state = np.zeros(nc, np.int8)  # 1 for a zero pair, 2 for a good one
    cdef signed char[::1] st = state
    with nogil:
        for q in range(nc):
            finite, zero = True, True
            for e in range(p * p):
                finite = finite and isfinite((&Kv[q, 0, 0])[e])
                zero = zero and fabs((&Kv[q, 0, 0])[e]) * size < TINY
            if finite and zero:
                st[q] = 1
            elif finite and usable[cl[q]]:
                st[q] = 2
    zeros = np.flatnonzero(state == 1)
    if len(zeros):
        edges = half * EDGES
        with np.errstate(all="ignore"):
            k3 = kern.outer(centre_a[zeros, None] + edges, centre_b[zeros, None] + edges)
            flat = (np.abs(k3) * size < TINY).all(axis=(1, 2))
        code[picked[zeros[flat]]] = DROP
    good = np.count_nonzero(state == 2)
    ops, owned = np.empty((good, p, p)), np.empty((good, p, p))
    index, rate_a, rate_b = np.empty(good, np.int64), np.empty(good), np.empty(good)
    kept, held = np.zeros(good, np.int8), np.zeros(good, np.int8)  # resolved of each good pair and own pair
    where, owner = np.empty(good, np.int64), np.empty(good, np.int64)
    cdef double[:, :, ::1] O = ops, Ow = owned
    cdef int64_t[::1] Ix = index, wh = where, ow = owner
    cdef signed char[::1] kp = kept, hd = held
    cdef double[::1] La = rate_a, Lb = rate_b
    m, work = np.empty((p, p)), np.empty(2 * (p + 1) * p)
    cdef double[:, ::1] M = m
    cdef double[::1] W = work
    cdef const double[:, ::1] C = coefficients, D = derivative
    with nogil:
        for q in range(nc):
            if st[q] != 2:
                continue
            ca, cb = start + (<double> a[cl[q]] + 0.5) * w, start + (<double> b[cl[q]] + 0.5) * w
            for i in range(p):
                for j in range(p):
                    M[i, j] = Kv[q, i, j] * shifts[rate[cl[q]], i, j]
            floor = max(least, noise(p, &Kv[q, 0, 0], (max(fabs(ca), fabs(cb)) + w) / w))
            lam = rates[rate[cl[q]]]
            kp[ng] = resolved(p, &C[0, 0], &D[0, 0], &M[0, 0], floor, &x[0], ca, cb, False, lam, lam, &W[0])
            if kp[ng] == 1:
                codes[cl[q]] = FAR
            if kp[ng]:
                for i in range(p):
                    for j in range(p):
                        O[ng, j, i] = M[i, j]
            elif level < depth:
                hd[no] = own(
                    p, &Kv[q, 0, 0], &x[0], lam, half, floor, &C[0, 0], &D[0, 0], ca, cb, &Ow[no, 0, 0], &W[0],
                    &La[no], &Lb[no],
                )
                if hd[no] == 1:
                    codes[cl[q]] = OWN
                if hd[no]:
                    Ix[no], ow[no] = cl[q], q
                    no += 1
            wh[ng] = q
            ng += 1
    check, mine = np.flatnonzero(kept == 2), np.flatnonzero(held[:no] == 2)
    cdef const int64_t[::1] ck = check, mn = mine
    cdef const double[:, :, ::1] Kc
    cdef const double[:, ::1] B = basis, E = slope
    if len(check) or len(mine):
        q2 = np.concatenate((where[check], owner[mine]))
        with np.errstate(all="ignore"):
            Kc = np.ascontiguousarray(kern.outer(centre_a[q2, None] + np.asarray(y), centre_b[q2, None] + np.asarray(y)))
        nk = len(check)
        with nogil:
            for c in range(nk):
                q = wh[ck[c]]
                ca, cb = start + (<double> a[cl[q]] + 0.5) * w, start + (<double> b[cl[q]] + 0.5) * w
                lam = rates[rate[cl[q]]]
                if between(p, &B[0, 0], &E[0, 0], &O[ck[c], 0, 0], 1, p, &Kc[c, 0, 0], &y[0], ca, cb, False, lam,
                           lam, eps, &W[0]):
                    kp[ck[c]] = 1
                    codes[cl[q]] = FAR
            for c in range(mn.shape[0]):
                o = mn[c]
                q = ow[o]
                ca, cb = start + (<double> a[cl[q]] + 0.5) * w, start + (<double> b[cl[q]] + 0.5) * w
                if between(p, &B[0, 0], &E[0, 0], &Ow[o, 0, 0], p, 1, &Kc[nk + c, 0, 0], &y[0], ca, cb, False, La[o],
                           Lb[o], eps, &W[0]):
                    hd[o] = 1
                    codes[cl[q]] = OWN
    done = held[:no] == 1
    return code, ops[kept == 1], (index[:no][done], rate_a[:no][done], rate_b[:no][done], owned[:no][done])


def blocks(Kern kern, points, tree, near):
    """The near blocks of the leaves as fmm.blocks, sorted by target leaf, then source leaf, each stored by columns:
    the kernel, zero at padding, zero weights, left-out pairs and outside the support."""
    order = np.lexsort(near[::-1])
    a, b = (np.ascontiguousarray(x[order], np.int64) for x in near)
    cdef Py_ssize_t size = tree.size, n = len(points.sources), m = len(points.targets), first = points.layout.first
    cdef Py_ssize_t count = len(a), lo, hi, q, i, j, ii, jj
    s = kern.mapped(np.asarray(points.targets, float))  # in r, once for every block
    t = kern.mapped(np.asarray(points.sources, float))
    cdef const double[::1] wt = np.ascontiguousarray(points.weights, float)
    cdef const int64_t[::1] av = a, bv = b
    values = np.zeros((count, size, size))
    cdef double[:, :, ::1] out = values
    cdef const double[:, :, ::1] V
    k = np.arange(size)
    for lo in range(0, count, CHUNK):
        hi = min(count, lo + CHUNK)
        rows = np.clip(a[lo:hi, None] * size + k - first, 0, m - 1)
        cols = np.minimum(b[lo:hi, None] * size + k, n - 1)
        V = kern.in_r(s[rows], t[cols])
        with nogil:
            for q in range(hi - lo):
                for i in range(size):
                    ii = av[lo + q] * size + i - first
                    if ii < 0 or ii >= m:
                        continue
                    for j in range(size):
                        jj = bv[lo + q] * size + j
                        if jj < n and wt[jj] != 0:
                            out[lo + q, j, i] = V[q, i, j]
    rows, cols = (np.asarray(x, np.int64) for x in points.left_out)
    keys, held = (a << tree.depth) + b, (((rows + first) // size) << tree.depth) + cols // size
    at = np.minimum(np.searchsorted(keys, held), max(count - 1, 0))
    kept = (keys[at] == held) if count else np.zeros(len(held), bool)
    values[at[kept], cols[kept] % size, (rows[kept] + first) % size] = 0.0
    if not np.isfinite(values).all():
        raise Fallback("a term that is not finite")
    boxes, starts = np.unique(a, return_index=True)
    return {"boxes": boxes, "starts": starts.astype(np.int64), "b": b, "values": values}


def diagonals(points, tree, near):
    """The near field of a Toeplitz form as fmm.diagonals: d, starts, a and the blocks at each d, stored by columns, and
    the held blocks as blocks gives them; Fallback at a kept term that is not finite."""
    field, bad = python.diagonals(points, tree, near)
    if bad is not None:
        raise Fallback("a term that is not finite")
    lengths = np.array([len(a) for a in field.a], np.int64)
    held = field.held
    return {
        "d": np.array(field.d, np.int64),
        "starts": np.cumsum(lengths) - lengths,
        "a": np.concatenate([np.zeros(0, np.int64), *field.a]).astype(np.int64),
        "values": np.ascontiguousarray(np.array([v.T for v in field.values]).reshape(-1, field.size, field.size)),
    }, {
        "boxes": np.asarray(held.boxes, np.int64),
        "starts": np.asarray(held.starts, np.int64),
        "b": np.asarray(held.b, np.int64),
        "values": np.ascontiguousarray(held.values.transpose(0, 2, 1), float),
    }


cdef void runs(
    int rows,
    int cols,
    Py_ssize_t boxes,
    const int64_t *a,
    const int64_t *starts,
    Py_ssize_t count,
    const int64_t *b,
    const double *blocks,
    const double *src,
    int lds,
    double *dst,
    int ldd,
) noexcept nogil:
    """dst += the blocks times src for the pairs of each target box, one product per run of consecutive source boxes.

    Box j holds rows j rows to (j + 1) rows - 1 of src and of dst; the block of pair q is rows x rows, by columns.
    """
    cdef Py_ssize_t t, q, r, hi
    cdef int k
    cdef double one = 1.0
    cdef char no = b"N"
    for t in range(boxes):
        q, hi = starts[t], starts[t + 1] if t + 1 < boxes else count
        while q < hi:
            r = q + 1
            while r < hi and b[r] == b[r - 1] + 1:
                r += 1
            k = <int> ((r - q) * rows)
            dgemm(
                &no, &no, &rows, &cols, &k, &one, <double *> blocks + q * rows * rows, &rows,
                <double *> src + b[q] * rows, &lds, &one, dst + a[t] * rows, &ldd,
            )
            q = r


cdef void diagonal(
    int rows,
    int cols,
    Py_ssize_t count,
    const int64_t *d,
    const int64_t *starts,
    Py_ssize_t pairs,
    const int64_t *a,
    const double *blocks,
    const double *src,
    int lds,
    double *dst,
    int ldd,
) noexcept nogil:
    """dst at box a += block q times src at box a + d[q], for the boxes a of each diagonal q, one product per run of
    consecutive boxes and column: box j holds rows j rows to (j + 1) rows - 1 of each column."""
    cdef Py_ssize_t q, i, r, hi, c
    cdef int k
    cdef double one = 1.0
    cdef char no = b"N"
    for q in range(count):
        i, hi = starts[q], starts[q + 1] if q + 1 < count else pairs
        while i < hi:
            r = i + 1
            while r < hi and a[r] == a[r - 1] + 1:
                r += 1
            k = <int> (r - i)
            for c in range(cols):
                dgemm(
                    &no, &no, &rows, &k, &rows, &one, <double *> blocks + q * rows * rows, &rows,
                    <double *> src + c * lds + (a[i] + d[q]) * rows, &rows, &one, dst + c * ldd + a[i] * rows, &rows,
                )
            i = r


cdef void group(dict pairs, int rows, int cols, const double *src, int lds, double *dst, int ldd) except *:
    """runs over the pairs of a near or far group (boxes, starts, b and their blocks), or diagonal over its diagonals
    (d, starts, a and their blocks), without the GIL."""
    cdef const int64_t[::1] a, b, d, starts = pairs["starts"]
    cdef const double[:, :, ::1] V = pairs["values"] if "values" in pairs else pairs["ops"]
    if "d" in pairs:
        d, a = pairs["d"], pairs["a"]
        if a.shape[0] == 0:
            return
        with nogil:
            diagonal(rows, cols, d.shape[0], &d[0], &starts[0], a.shape[0], &a[0], &V[0, 0, 0], src, lds, dst, ldd)
        return
    a, b = pairs["boxes"], pairs["b"]
    if b.shape[0] == 0:
        return
    with nogil:
        runs(rows, cols, a.shape[0], &a[0], &starts[0], b.shape[0], &b[0], &V[0, 0, 0], src, lds, dst, ldd)


cdef void tilt(double rate, double first, double h, Py_ssize_t size, Py_ssize_t step, double *fine, double *out) noexcept nogil:
    """fmm._tilt at one rate: exp(rate (first + k) h) for k < size, the exps at every step-th k times those of the steps."""
    cdef Py_ssize_t c = 0, f
    cdef double coarse
    for f in range(step):
        fine[f] = exp(rate * (<double> f * h))
    while c < size:
        coarse = exp(rate * ((<double> c + first) * h))
        for f in range(min(step, size - c)):
            out[c + f] = coarse * fine[f]
        c += step


cdef void owns(
    int p,
    int size,
    int cols,
    Py_ssize_t count,
    const int64_t *a,
    const int64_t *b,
    const double *lam_a,
    const double *lam_b,
    const double *ops,
    const double *up,
    const double *down,
    double t0,
    double s0,
    double h,
    Py_ssize_t step,
    const double *src,
    Py_ssize_t lds,
    double *dst,
    Py_ssize_t ldd,
    double *work,
) noexcept nogil:
    """Slots.own over the pairs of one level, size points a box: dst at box a += tilt(lam_a, s0) down ops up^T tilt(-lam_b,
    t0) src at box b. work holds size cols + 2 p cols + 2 size + step doubles."""
    cdef Py_ssize_t q, c, k
    cdef double one = 1.0, zero = 0.0
    cdef char no = b"N", yes = b"T"
    cdef double *X = work
    cdef double *mu = X + <Py_ssize_t> size * cols
    cdef double *loc = mu + <Py_ssize_t> p * cols
    cdef double *ta = loc + <Py_ssize_t> p * cols
    cdef double *tb = ta + size
    cdef double *fine = tb + size
    for q in range(count):
        tilt(-lam_b[q], t0, h, size, step, fine, tb)
        tilt(lam_a[q], s0, h, size, step, fine, ta)
        for c in range(cols):
            for k in range(size):
                X[c * size + k] = tb[k] * src[c * lds + b[q] * size + k]
        dgemm(&no, &no, &p, &cols, &size, &one, <double *> up, &p, X, &size, &zero, mu, &p)
        dgemm(&yes, &no, &p, &cols, &p, &one, <double *> ops + q * p * p, &p, mu, &p, &zero, loc, &p)
        dgemm(&yes, &no, &size, &cols, &p, &one, <double *> down, &p, loc, &p, &zero, X, &size)
        for c in range(cols):
            for k in range(size):
                dst[c * ldd + a[q] * size + k] += ta[k] * X[c * size + k]


cdef void exponents(const double[::1, :] X, int[::1] k) noexcept nogil:
    """Per column of X, the power of 2 that brings its largest |value| within 2^SPAN, as FMM.apply; 0 where it is not
    finite."""
    cdef Py_ssize_t c, j
    cdef double v, most
    for c in range(X.shape[1]):
        most = 0.0
        for j in range(X.shape[0]):
            v = fabs(X[j, c])
            if v > most or v != v:
                most = v
        k[c] = 0
        if isfinite(most):
            frexp(most, &k[c])
        k[c] = k[c] - min(max(k[c], -SPAN), SPAN)


def run(backend, f, corrections):
    """T f, plus C f where corrections is given, for f of shape (n,) or (n, m), real or complex: FMM.apply in C.

    Each column is scaled by its own power of 2 within 2^SPAN, as FMM.apply; columns go in chunks that BLAS can count.
    """
    x, complex_, shape = split(f)
    cdef Py_ssize_t n = backend.sources, m = backend.targets, kc = x.shape[1]
    if x.shape[0] != n:
        raise ValueError(f"f must have {n} rows, got {x.shape[0]}")
    if corrections is not None and corrections.shape != (m, n):
        raise ValueError(f"the corrections must have shape {(m, n)}, got {corrections.shape}")
    out = np.zeros((m, kc), order="F")
    if m == 0 or kc == 0:
        return join(out, complex_, shape)
    cdef const double[::1, :] X = x
    cdef double[::1, :] R = out
    cdef const double[::1] left = np.ascontiguousarray(backend.left, float)
    cdef const double[::1] right = np.ascontiguousarray(backend.right, float)
    cdef int p = backend.p, size = backend.size, depth = backend.depth, top, level, high = 2 * p, ld, wide, cols
    cdef Py_ssize_t leaves = 1 << depth, N = leaves * size, first = backend.first, c0, c, i, j, B
    cdef Py_ssize_t chunk = max(1, min(kc, MAX_BLAS // leaves)), ch
    cdef double one = 1.0, zero = 0.0
    cdef char no = b"N", yes = b"T"
    ld = <int> N
    scale = np.zeros(kc, np.intc)
    cdef int[::1] k = scale
    with nogil:
        exponents(X, k)
    used = [rate for rate in range(len(backend.rates)) if backend.top[rate] <= depth]
    cdef double[::1] G = np.zeros(N * chunk), O = np.empty(N * chunk)
    cdef double[::1] Mu = np.empty(p * chunk * (2 * leaves - 1) if used else 1), Loc = np.empty_like(Mu)
    cdef const double[:, ::1] U, D
    cdef const double[:, :, ::1] S
    cdef Py_ssize_t step
    cdef int box
    cdef double t0, s0, h = backend.h, theta = backend.theta
    cdef const int64_t[::1] oa, ob
    cdef const double[::1] ola, olb
    cdef const double[:, :, ::1] oops
    cdef const double[:, ::1] oup, odown
    cdef double[::1] owork
    levels = [level for level, pairs in enumerate(backend.own) if len(pairs.a)]
    for c0 in range(0, kc, chunk):
        ch = min(chunk, kc - c0)
        cols = <int> ch
        with nogil:
            for c in range(ch):
                for j in range(n):
                    G[c * N + j] = right[j] * ldexp(X[j, c0 + c], -k[c0 + c])
            memset(&O[0], 0, N * ch * sizeof(double))
        group(backend.near, size, cols, &G[0], ld, &O[0], ld)
        if backend.held is not None:
            group(backend.held, size, cols, &G[0], ld, &O[0], ld)
        for rate in used:
            top = backend.top[rate]
            U = backend.up[rate]
            D = backend.down[rate]
            S = backend.steps[rate]
            with nogil:  # the moments at the leaves, then up to top
                wide = <int> (leaves * ch)
                dgemm(
                    &no, &no, &p, &wide, &size, &one, <double *> &U[0, 0], &p, &G[0], &size,
                    &zero, &Mu[p * ch * (leaves - 1)], &p,
                )
                for level in range(depth - 1, top - 1, -1):
                    B = 1 << level
                    wide = <int> (B * ch)
                    dgemm(
                        &no, &no, &p, &wide, &high, &one, <double *> &S[level, 0, 0], &p,
                        &Mu[p * ch * (2 * B - 1)], &high, &zero, &Mu[p * ch * (B - 1)], &p,
                    )
                B = 1 << top
                memset(&Loc[p * ch * (B - 1)], 0, p * ch * B * sizeof(double))
            for level in range(top, depth + 1):
                B = 1 << level
                with nogil:  # the local expansions down from the parents, before this level's far pairs add theirs
                    if level > top:
                        wide = <int> (B // 2 * ch)
                        dgemm(
                            &no, &no, &high, &wide, &p, &one, <double *> &S[level - 1, 1, 0], &high,
                            &Loc[p * ch * (B // 2 - 1)], &p, &zero, &Loc[p * ch * (B - 1)], &high,
                        )
                wide = <int> (p * B)
                group(backend.far[level][rate], p, cols, &Mu[p * ch * (B - 1)], wide, &Loc[p * ch * (B - 1)], wide)
            with nogil:
                wide = <int> (leaves * ch)
                dgemm(
                    &yes, &no, &size, &wide, &p, &one, <double *> &D[0, 0], &p, &Loc[p * ch * (leaves - 1)], &p,
                    &one, &O[0], &size,
                )
        for level in levels:
            pairs = backend.own[level]
            oa, ob, ola, olb, oops = pairs.a, pairs.b, pairs.lam_a, pairs.lam_b, pairs.ops
            oup, odown = backend.bases[level]
            box = size << (depth - level)
            step = math.isqrt(box - 1) + 1
            t0 = (1 - theta) / 2 - box / 2.0
            s0 = t0 + theta
            owork = np.empty(box * ch + 2 * p * ch + 2 * box + step)
            with nogil:
                owns(
                    p, box, cols, oa.shape[0], &oa[0], &ob[0], &ola[0], &olb[0], &oops[0, 0, 0], &oup[0, 0],
                    &odown[0, 0], t0, s0, h, step, &G[0], N, &O[0], N, &owork[0],
                )
        with nogil:
            for c in range(ch):
                for i in range(m):
                    R[i, c0 + c] = ldexp(O[c * N + first + i] * left[i], k[c0 + c])
    cdef const int64_t[::1] indptr, indices
    cdef const double[::1] data
    if corrections is not None and corrections.nnz:
        indptr = np.ascontiguousarray(corrections.indptr, np.int64)
        indices = np.ascontiguousarray(corrections.indices, np.int64)
        data = np.ascontiguousarray(corrections.data, float)
        with nogil:
            csr_add(m, &indptr[0], &indices[0], &data[0], &X[0, 0], n, kc, &R[0, 0], m)
    return join(out, complex_, shape)
