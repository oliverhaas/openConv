# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The product route in C (spec 2026-11-15, Section 8, M8c): kappa of a Sampled kernel and the kernel of T."""

from libc.math cimport NAN, exp, fabs

from functools import partial

import numpy as np

from openconv._core.interp cimport (
    FIT_SCRATCH,
    GAP_FIT,
    MAX_FAMILIES,
    MAX_FIT,
    MAX_STENCIL,
    STENCIL,
    ZONE_LEFT,
    Interp,
    classify,
    fit_row,
    fit_t,
    interp_t,
    interval,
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
    const double *v,
    double *scratch,
) noexcept nogil:
    """The fit of the samples at x (r): its row, as Fit.at, times the samples on its nodes."""
    cdef double *row = scratch + FIT_SCRATCH
    cdef double acc = 0.0
    cdef int c
    fit_row(I, F, x, r, scratch, row)
    for c in range(F.m):
        acc += row[c] * v[F.first + c]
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
    elif a < K.low:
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
            out = fit_value(I, &I.gap_fit, a, a, K.v, scratch)
        elif cls == ZONE_LEFT:
            out = fit_value(I, &I.left_fit, t, a, K.v, scratch)
        else:  # a zone fit: a <= r_last leaves no point past W
            out = fit_value(I, &I.zone_fit, t, a, K.v, scratch)
        for k in range(K.nfactors):
            out = out * power_of(&K.factors[k], a)
    if K.parity and x < 0:
        out = out * K.own
    return out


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
    out.arrays = [v, logv, flag]
    K.v, K.logv, K.flag = &v[0], &logv[0], &flag[0]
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
