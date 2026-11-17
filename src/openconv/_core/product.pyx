# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The product route in C (spec 2026-11-15, Section 8, M8c): kappa of a Sampled kernel and the kernel of T."""

from libc.math cimport NAN, exp, fabs, isfinite
from libc.stdlib cimport qsort

from functools import partial

import numpy as np
from scipy import sparse

from openconv._core.interp cimport (
    CHEB,
    FIT_SCRATCH,
    GAP_FIT,
    MAX_FAMILIES,
    MAX_FIT,
    MAX_STENCIL,
    PAST,
    STENCIL,
    ZONE_LEFT,
    Interp,
    classify,
    classify_near,
    fit_row,
    fit_solve,
    fit_t,
    interp_t,
    interval,
    map_dphi,
    map_phi,
    map_quotient,
    map_t,
    power_of,
    power_t,
    sign_of,
    stencil,
)
from openconv._core.kernel cimport Kern

from openconv._core.interp import map_of
from openconv.grids import Uniform


ctypedef struct kappa_t:
    const interp_t *I
    const double *v  # the samples
    const double *logv  # log |v|
    const unsigned char *flag  # per interval of W: its stencil takes log |v|
    const double *zone_qv  # Q^T of the samples on the nodes of each fit
    const double *left_qv
    const double *gap_qv
    int nfactors
    power_t factors[MAX_FAMILIES]
    double own  # -1 for an odd kernel, else 1
    bint parity
    bint below  # decayed below the first node of W
    bint past  # decayed past its last node
    double low
    double high


cdef inline double fit_value(
    const interp_t *I,
    const fit_t *F,
    double x,
    double r,
    const double *qv,
    double *scratch,
) noexcept nogil:
    """The fit of the samples at x (r): the basis solved with R^T, as Fit.at, times Q^T of the samples on its nodes."""
    cdef const double *y = scratch + CHEB + MAX_FIT
    cdef double acc = 0.0
    cdef int i
    fit_solve(I, F, x, r, scratch)
    for i in range(F.k):
        acc += y[i] * qv[i]
    return acc


cdef double kappa_at(const kappa_t *K, double x, double *scratch) noexcept nogil:
    """Kappa.__call__ at one point."""
    cdef const interp_t *I = K.I
    cdef double a = fabs(x) if K.parity else x, out, t = 0.0, acc = 0.0
    cdef double w[MAX_STENCIL]
    cdef Py_ssize_t start
    cdef int cls, k
    if x != x:
        return x
    if a > K.high:
        out = 0.0 if K.past else NAN
    elif a < K.low or (K.below and a < I.r_first):  # Kappa.__call__: 0 below W where its first samples decayed
        out = 0.0 if K.below else NAN
    else:
        cls = classify(I, a, &t)
        if cls == STENCIL:
            start = stencil(I, t, w)
            if K.flag[interval(I, t)]:
                for k in range(I.p + 1):
                    acc += w[k] * K.logv[start + k]
                out = sign_of(K.v[start]) * exp(acc)
            else:
                for k in range(I.p + 1):
                    acc += w[k] * K.v[start + k]
                out = acc
        elif cls == GAP_FIT:
            out = fit_value(I, &I.gap_fit, a, a, K.gap_qv, scratch)
        elif cls == ZONE_LEFT:
            out = fit_value(I, &I.left_fit, t, a, K.left_qv, scratch)
        else:  # a zone fit: a <= r_last leaves no point past W
            out = fit_value(I, &I.zone_fit, t, a, K.zone_qv, scratch)
        for k in range(K.nfactors):
            out = out * power_of(&K.factors[k], a)
    if K.parity and x < 0:
        out = out * K.own
    return out


cdef inline double folded_of(const kappa_t *K, bint folded, double sign, double minus, double plus, double *scratch) noexcept nogil:
    """Folded.of: kappa(y - r), plus sign kappa(y + r) under parity."""
    cdef double out = kappa_at(K, minus, scratch)
    if folded:
        out = out + sign * kappa_at(K, plus, scratch)
    return out


cdef inline int data_row(
    const interp_t *I,
    double r,
    double t,
    bint given,
    double *row,
    Py_ssize_t *first,
    Py_ssize_t *stride,
    double *scratch,
) noexcept nogil:
    """The row of the interpolant at r (t of the map where given) as Interpolant.rows: its first node and the step
    between its nodes in first and stride, its weights in row; returns their count, 0 past the last node or below
    low."""
    cdef double tt = t
    cdef int cls = classify_near(I, r, t) if given else classify(I, r, &tt)
    cdef const fit_t *F
    if cls < 0 or cls == PAST:
        return 0
    if cls == STENCIL:
        first[0], stride[0] = stencil(I, tt, row), 1
        return I.p + 1
    if cls == GAP_FIT:
        F = &I.gap_fit
        fit_row(I, F, r, r, scratch, row)
    else:
        F = &I.left_fit if cls == ZONE_LEFT else &I.zone_fit
        fit_row(I, F, tt, r, scratch, row)
    first[0], stride[0] = F.first, F.stride
    return F.m


cdef int ascending(const void *a, const void *b) noexcept nogil:
    cdef Py_ssize_t x = (<const Py_ssize_t *> a)[0], y = (<const Py_ssize_t *> b)[0]
    return (x > y) - (x < y)


cdef class ProductKern(Kern):
    """K(y, r) = kappa(y - r) + sign kappa(y + r) of the product route, for the core's dense and FMM backends."""

    cdef kappa_t k
    cdef double sign
    cdef bint folded
    cdef Interp interp
    cdef object arrays

    cdef int values(
        self,
        Py_ssize_t pairs,
        Py_ssize_t rows,
        Py_ssize_t cols,
        const double *s,
        const double *t,
        double *out,
    ) except -1:
        cdef Py_ssize_t q, i, j
        cdef double y, r, v
        cdef double scratch[FIT_SCRATCH + MAX_FIT]
        with nogil:
            for q in range(pairs):
                for i in range(rows):
                    y = s[q * rows + i]
                    for j in range(cols):
                        r = t[q * cols + j]
                        v = kappa_at(&self.k, y - r, scratch)
                        if self.folded:
                            v = v + self.sign * kappa_at(&self.k, y + r, scratch)
                        out[(q * rows + i) * cols + j] = v
        return 0


def kern(kappa, sign, grid):
    """The kernel of T on the data grid: kappa(y - r), plus sign kappa(y + r) under parity (sign 1 or -1)."""
    cdef ProductKern out = ProductKern.__new__(ProductKern)
    cdef kappa_t *K = &out.k
    cdef const double[::1] v
    cdef const double[::1] logv
    cdef const unsigned char[::1] flag
    cdef const double[::1] zq
    cdef const double[::1] lq
    cdef const double[::1] gq
    map_of(grid)
    interpolant, kernel = kappa.interpolant, kappa.kernel
    out.interp = Interp(interpolant)
    K.I = &out.interp.c
    n, p = interpolant.grid.n, interpolant.degree
    values = np.ascontiguousarray(kernel.values, float)
    with np.errstate(divide="ignore"):
        logs = np.log(np.abs(values))
    start = np.clip(np.arange(n - 1) - p // 2, 0, n - p - 1)
    window = values[start[:, None] + np.arange(p + 1)]
    one = np.all(window > 0, axis=1) | np.all(window < 0, axis=1)
    v, logv, flag = values, logs, (np.asarray(kappa._logs, bool) & one).astype(np.uint8)
    zq, lq, gq = (
        np.zeros(1) if fit is None else np.ascontiguousarray(np.asarray(fit.qt, float) @ values[fit.nodes])
        for fit in (interpolant._zone, interpolant._left, interpolant._gap)
    )
    out.arrays = [v, logv, flag, zq, lq, gq]
    K.v, K.logv, K.flag = &v[0], &logv[0], &flag[0]
    K.zone_qv, K.left_qv, K.gap_qv = &zq[0], &lq[0], &gq[0]
    factors = kernel.form.factors
    if len(factors) > MAX_FAMILIES:
        raise ValueError(f"{len(factors)} kernel factors, past MAX_FAMILIES = {MAX_FAMILIES}")
    K.nfactors = len(factors)
    for k, f in enumerate(factors):
        K.factors[k].alpha, K.factors[k].odd, K.factors[k].logs = float(f.alpha), bool(f.odd), int(f.logs)
    K.own = -1.0 if kernel.parity == "odd" else 1.0
    K.parity = bool(kernel.parity)
    K.below, K.past = bool(kappa.decayed[0]), bool(kappa.decayed[1])
    K.low, K.high = float(interpolant.low), float(interpolant.grid.r[n - 1])
    out.folded = sign is not None
    out.sign = float(sign) if sign is not None else 0.0
    out.phi = None if type(grid) is Uniform else grid.map.phi
    out.C.count, out.C.a[0], out.C.b[0] = 1, 1.0, 0.0
    from openconv import product as python  # openconv.product imports this module
    out.general = (partial(python._image, grid.map),) if sign is not None else ()
    return out


cdef class Windows:
    """The rows of C of the product route as product._Assembly builds them: per output, its windows' integrals by
    tanh-sinh minus their trapezoids and Euler-Maclaurin terms, times the rows of the data's interpolant (spec 6.3)."""

    cdef ProductKern kern
    cdef Interp data
    cdef const double[::1] tau
    cdef const double[::1] y
    cdef const double[::1] r
    cdef const double[::1] jac
    cdef const double[::1] t
    cdef const double[::1] lower
    cdef const double[::1] upper
    cdef const double[::1] dw
    cdef const double[::1] em
    cdef int nfactors
    cdef power_t factors[MAX_FAMILIES]
    cdef int s
    cdef Py_ssize_t n
    cdef Py_ssize_t nq
    cdef double h
    cdef double zero  # t of r = 0 where the windows cut there (no parity, a grid that holds 0 inside), else NaN
    cdef double gap  # the first node under parity on a grid that starts past 0, else 0

    def __init__(self, ProductKern kern, data, form, rule, em, s, tau, y, r, jac, grid):
        self.kern, self.data = kern, Interp(data)
        self.tau = np.ascontiguousarray(tau, float)
        self.y = np.ascontiguousarray(y, float)
        self.r = np.ascontiguousarray(r, float)
        self.jac = np.ascontiguousarray(jac, float)
        self.t = np.ascontiguousarray(grid.t, float)
        self.lower = np.ascontiguousarray(rule[0], float)
        self.upper = np.ascontiguousarray(rule[1], float)
        self.dw = np.ascontiguousarray(rule[2], float)
        self.em = np.ascontiguousarray(em, float)
        self.s, self.n, self.nq, self.h = int(s), int(grid.n), self.dw.shape[0], float(grid.h)
        factors = () if form is None else form.factors
        if len(factors) > MAX_FAMILIES:
            raise ValueError(f"{len(factors)} data factors, past MAX_FAMILIES = {MAX_FAMILIES}")
        self.nfactors = len(factors)
        for k, f in enumerate(factors):
            self.factors[k].alpha, self.factors[k].odd, self.factors[k].logs = float(f.alpha), bool(f.odd), int(f.logs)
        first, last = self.r[0], self.r[self.n - 1]
        inside = not kern.folded and first < 0 < last
        self.zero = float(np.real(grid.map.inverse(np.array(0.0)))) if inside else NAN
        self.gap = first if kern.folded and first > 0 else 0.0

    def rows(self, outputs, spans):
        """The rows of C of these outputs, from their windows."""
        cdef const long long[::1] o = np.ascontiguousarray(outputs, np.int64)
        cdef Py_ssize_t count = o.shape[0], k, c, j, m, nnz = 0, cap
        cdef double v
        if len(spans) != count:
            raise ValueError(f"{len(spans)} lists of windows for {count} outputs")
        sizes = np.array([len(w) for w in spans], np.int64)
        flat = np.array([w for ws in spans for w in ws], np.int64).reshape(-1, 2)
        cdef const long long[::1] starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        cdef const long long[::1] a = np.ascontiguousarray(flat[:, 0])
        cdef const long long[::1] b = np.ascontiguousarray(flat[:, 1])
        cdef double[::1] ex = np.zeros(self.n)
        cdef double[::1] sm = np.zeros(self.n)
        cdef unsigned char[::1] mark = np.zeros(self.n, np.uint8)
        cdef Py_ssize_t[::1] touched = np.empty(self.n, np.intp)
        cdef long long[::1] indptr = np.zeros(count + 1, np.int64)
        cap = max(64, 32 * count)
        index_buffer, value_buffer = np.empty(cap, np.int64), np.empty(cap)
        cdef long long[::1] index = index_buffer
        cdef double[::1] value = value_buffer
        cdef double scratch[FIT_SCRATCH + MAX_FIT]
        cdef double row[MAX_FIT]
        for k in range(count):
            if starts[k + 1] == starts[k]:
                indptr[k + 1] = nnz
                continue
            m = self.one(
                o[k], &a[starts[k]], &b[starts[k]], starts[k + 1] - starts[k], &ex[0], &sm[0], &mark[0], &touched[0],
                scratch, row,
            )
            if nnz + m > cap:
                cap = max(2 * cap, nnz + m)
                index_buffer, value_buffer = np.resize(index_buffer, cap), np.resize(value_buffer, cap)
                index, value = index_buffer, value_buffer
            for c in range(m):
                j = touched[c]
                v = ex[j] - sm[j]
                ex[j], sm[j], mark[j] = 0.0, 0.0, 0
                if v != 0:
                    index[nnz], value[nnz] = j, v
                    nnz += 1
            indptr[k + 1] = nnz
        return sparse.csr_array((value_buffer[:nnz].copy(), index_buffer[:nnz].copy(), np.asarray(indptr)),
                                shape=(count, self.n))

    cdef Py_ssize_t one(
        self,
        Py_ssize_t i,
        const long long *a,
        const long long *b,
        Py_ssize_t windows,
        double *ex,
        double *sm,
        unsigned char *mark,
        Py_ssize_t *touched,
        double *scratch,
        double *row,
    ) noexcept nogil:
        """The exact and smooth parts of output i into ex and sm; returns the count of the nodes it touched, sorted
        into touched."""
        cdef Py_ssize_t count = 0, w, node, end, last = self.n - 1
        cdef int q, e, cuts, piece
        cdef double h = self.h, yi = self.y[i], ti = self.tau[i], sign
        cdef double cut[4]
        for w in range(windows):  # the trapezoid on each window, half weights at its ends
            for node in range(a[w], b[w] + 1):
                count = self.smooth(i, node, h / 2 if node == a[w] or node == b[w] else h, sm, mark, touched, count,
                                    scratch)
        for e in range(2):  # the Euler-Maclaurin terms at inner ends: lower ends, then upper ends
            sign = 1.0 if e == 0 else -1.0
            for w in range(windows):
                end = a[w] if e == 0 else b[w]
                if end != 0 and end != last:
                    for q in range(2 * self.s + 1):
                        count = self.smooth(i, end - self.s + q, sign * h * self.em[q], sm, mark, touched, count,
                                            scratch)
        for w in range(windows):  # each window by tanh-sinh on its pieces, cut at r = y and at r = 0
            cuts = 0
            cut[cuts] = self.t[a[w]]
            cuts += 1
            if cut[0] < ti < self.t[b[w]]:
                cut[cuts] = ti
                cuts += 1
            if isfinite(self.zero) and cut[0] < self.zero < self.t[b[w]] and self.zero != ti:
                if cuts == 2 and self.zero < ti:
                    cut[1], cut[2] = self.zero, ti
                else:
                    cut[cuts] = self.zero
                cuts += 1
            cut[cuts] = self.t[b[w]]
            cuts += 1
            for piece in range(cuts - 1):
                count = self.piece(i, cut[piece], cut[piece + 1], ex, mark, touched, count, scratch, row)
        if self.gap > 0:  # under parity on a grid that starts past 0: from r = 0 to its first node
            for w in range(windows):
                if a[w] == 0:
                    count = self.gap_piece(i, ex, mark, touched, count, scratch, row)
        qsort(touched, count, sizeof(Py_ssize_t), ascending)
        return count

    cdef inline Py_ssize_t smooth(
        self,
        Py_ssize_t i,
        Py_ssize_t node,
        double coefficient,
        double *sm,
        unsigned char *mark,
        Py_ssize_t *touched,
        Py_ssize_t count,
        double *scratch,
    ) noexcept nogil:
        cdef double k = folded_of(&self.kern.k, self.kern.folded, self.kern.sign, self.y[i] - self.r[node],
                                  self.y[i] + self.r[node], scratch)
        if node == i and self.tau[i] == self.t[node] and not isfinite(k):  # a left-out pair
            k = 0.0
        if not mark[node]:
            mark[node] = 1
            touched[count] = node
            count += 1
        sm[node] += coefficient * self.jac[node] * k
        return count

    cdef inline double factor(self, double r) noexcept nogil:
        """The data factors S at r, 0 where S is not finite."""
        cdef double out = 1.0
        cdef int k
        if self.nfactors == 0:
            return 1.0
        for k in range(self.nfactors):
            out = out * power_of(&self.factors[k], r)
        return out if isfinite(out) else 0.0

    cdef inline Py_ssize_t spread(
        self,
        double weight,
        double r,
        double t,
        bint given,
        double *ex,
        unsigned char *mark,
        Py_ssize_t *touched,
        Py_ssize_t count,
        double *scratch,
        double *row,
    ) noexcept nogil:
        """weight times the row of the data's interpolant at r into ex."""
        cdef Py_ssize_t first = 0, stride = 1, j
        cdef int m = data_row(&self.data.c, r, t, given, row, &first, &stride, scratch), c
        for c in range(m):
            j = first + c * stride
            if not mark[j]:
                mark[j] = 1
                touched[count] = j
                count += 1
            ex[j] += weight * row[c]
        return count

    cdef Py_ssize_t piece(
        self,
        Py_ssize_t i,
        double lo,
        double hi,
        double *ex,
        unsigned char *mark,
        Py_ssize_t *touched,
        Py_ssize_t count,
        double *scratch,
        double *row,
    ) noexcept nogil:
        """The tanh-sinh points of one piece in t, with y - r from the quotient of the map where they near r = y."""
        cdef const map_t *M = &self.data.c.map
        cdef double length = hi - lo, ti = self.tau[i], yi = self.y[i], tq, offset, minus, rq, weight
        cdef double low = self.r[0], high = self.r[self.n - 1]
        cdef Py_ssize_t q
        for q in range(self.nq):
            tq = lo + length * self.lower[q] if self.lower[q] < 0.5 else hi - length * self.upper[q]
            if hi == ti:
                offset = length * self.upper[q]
            elif lo == ti:
                offset = -length * self.lower[q]
            else:
                offset = ti - tq
            minus = map_quotient(M, tq, ti) * offset
            rq = map_phi(M, tq)
            rq = low if rq < low else (high if rq > high else rq)
            weight = length * self.dw[q] * map_dphi(M, tq) * folded_of(
                &self.kern.k, self.kern.folded, self.kern.sign, minus, yi + rq, scratch,
            )
            if self.nfactors:
                weight = weight * self.factor(rq)
            count = self.spread(weight, rq, tq, True, ex, mark, touched, count, scratch, row)
        return count

    cdef Py_ssize_t gap_piece(
        self,
        Py_ssize_t i,
        double *ex,
        unsigned char *mark,
        Py_ssize_t *touched,
        Py_ssize_t count,
        double *scratch,
        double *row,
    ) noexcept nogil:
        """The piece from r = 0 to the first node, in r, with y - r from y - r0 by the quotient of the map."""
        cdef const map_t *M = &self.data.c.map
        cdef double r0 = self.gap, tf = self.t[0], ti = self.tau[i], base, rg, weight
        cdef Py_ssize_t q
        base = map_quotient(M, tf, ti) * (ti - tf)
        for q in range(self.nq):
            rg = r0 * self.lower[q] if self.lower[q] < 0.5 else r0 - r0 * self.upper[q]
            weight = r0 * self.dw[q] * folded_of(
                &self.kern.k, self.kern.folded, self.kern.sign, base + r0 * self.upper[q], self.y[i] + rg, scratch,
            )
            if self.nfactors:
                weight = weight * self.factor(rg)
            count = self.spread(weight, rg, NAN, False, ex, mark, touched, count, scratch, row)
        return count
