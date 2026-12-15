# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The running sums of a core plan in C (M11, Section 5.1): T f + C f, down the targets and up again."""

from libc.math cimport ldexp
from libc.stdint cimport int64_t

import numpy as np

from openconv._core.dense import join, split

from openconv._core.apply cimport csr_add
from openconv._core.fmm cimport exponents

cdef enum:
    ROWS = 4  # backends.separable.ROWS


cdef struct side_t:
    const double *into
    const double *out
    const int64_t *starts
    const double *carry
    Py_ssize_t panels


cdef inline double dot(const double *a, const double *b, Py_ssize_t n) noexcept nogil:
    cdef double s0 = 0, s1 = 0, s2 = 0, s3 = 0
    cdef Py_ssize_t i = 0
    while i + 4 <= n:
        s0 += a[i] * b[i]
        s1 += a[i + 1] * b[i + 1]
        s2 += a[i + 2] * b[i + 2]
        s3 += a[i + 3] * b[i + 3]
        i += 4
    while i < n:
        s0 += a[i] * b[i]
        i += 1
    return (s0 + s1) + (s2 + s3)


cdef inline void block(const double *a, const double *x, Py_ssize_t cols, double *y) noexcept nogil:
    """y = A x for ROWS rows of A stored column by column."""
    cdef double y0 = 0, y1 = 0, y2 = 0, y3 = 0, v
    cdef Py_ssize_t j
    for j in range(cols):
        v = x[j]
        y0 += a[0] * v
        y1 += a[1] * v
        y2 += a[2] * v
        y3 += a[3] * v
        a += ROWS
    y[0], y[1], y[2], y[3] = y0, y1, y2, y3


cdef void down(
    side_t s, const double *near, const int64_t *lo, const int64_t *hi, Py_ssize_t m, const double *x, double *y
) noexcept nogil:
    """y = the sums of the sources before lo, in units of the anchor so far, plus the blocks next to the diagonal."""
    cdef Py_ssize_t g, i, rows, stop, j = 0, p = 0
    cdef double total = 0
    cdef double part[ROWS]
    for g in range((m + ROWS - 1) // ROWS):
        while j < lo[g]:
            stop = lo[g]
            if p < s.panels and s.starts[p] == j:
                total *= s.carry[p]
                p += 1
            if p < s.panels and s.starts[p] < stop:
                stop = s.starts[p]
            total += dot(s.into + j, x + j, stop - j)
            j = stop
        block(near, x + lo[g], hi[g] - lo[g], part)
        near += ROWS * (hi[g] - lo[g])
        rows = min(ROWS, m - g * ROWS)
        for i in range(rows):
            y[g * ROWS + i] = s.out[g * ROWS + i] * total + part[i]


cdef void up(side_t s, const int64_t *hi, Py_ssize_t m, Py_ssize_t n, const double *x, double *y) noexcept nogil:
    """y += the sums of the sources from hi on, from the last one back."""
    cdef Py_ssize_t g, i, stop, j = 0, p = 0
    cdef double total = 0
    for g in range((m + ROWS - 1) // ROWS - 1, -1, -1):
        while j < n - hi[g]:
            stop = n - hi[g]
            if p < s.panels and s.starts[p] == j:
                total *= s.carry[p]
                p += 1
            if p < s.panels and s.starts[p] < stop:
                stop = s.starts[p]
            total += dot(s.into + n - stop, x + n - stop, stop - j)
            j = stop
        for i in range(g * ROWS, min(m, (g + 1) * ROWS)):
            y[i] += s.out[i] * total


cdef const double *reals(const double[::1] x) noexcept:
    return &x[0] if x.shape[0] else NULL


cdef const int64_t *ints(const int64_t[::1] x) noexcept:
    return &x[0] if x.shape[0] else NULL


cdef side_t side(s):
    cdef side_t out
    out.into, out.out, out.carry = reals(s.into), reals(s.out), reals(s.carry)
    out.starts, out.panels = ints(s.starts), len(s.starts)
    return out


def run(backend, f, corrections):
    """T f, plus C f where corrections is given, for f of shape (n,) or (n, m), real or complex: Separable.apply in C,
    each column scaled by its own power of 2 within 2^SPAN, as in fmm.run."""
    x, complex_, shape = split(f)
    cdef Py_ssize_t n = backend.sources, m = backend.targets, kc = x.shape[1], c, i, j
    if x.shape[0] != n:
        raise ValueError(f"f must have {n} rows, got {x.shape[0]}")
    if corrections is not None and corrections.shape != (m, n):
        raise ValueError(f"the corrections must have shape {(m, n)}, got {corrections.shape}")
    out = np.zeros((m, kc), order="F")
    if m == 0 or kc == 0:
        return join(out, complex_, shape)
    cdef const double[::1, :] X = x
    cdef double[::1, :] R = out
    cdef side_t lower = side(backend.lower), upper = side(backend.upper)
    cdef const double *near = reals(backend.near)
    cdef const double *column
    cdef const int64_t *lo = ints(backend.lo)
    cdef const int64_t *hi = ints(backend.hi)
    scale = np.zeros(kc, np.intc)
    cdef int[::1] k = scale
    cdef double[::1] G = np.empty(n if n else 1)
    with nogil:
        exponents(X, k)
        for c in range(kc):
            column = &X[0, c]
            if k[c]:
                for j in range(n):
                    G[j] = ldexp(X[j, c], -k[c])
                column = &G[0]
            down(lower, near, lo, hi, m, column, &R[0, c])
            up(upper, hi, m, n, column, &R[0, c])
            if k[c]:
                for i in range(m):
                    R[i, c] = ldexp(R[i, c], k[c])
    cdef const int64_t[::1] indptr, indices
    cdef const double[::1] data
    if corrections is not None and corrections.nnz:
        indptr = np.ascontiguousarray(corrections.indptr, np.int64)
        indices = np.ascontiguousarray(corrections.indices, np.int64)
        data = np.ascontiguousarray(corrections.data, float)
        with nogil:
            csr_add(m, &indptr[0], &indices[0], &data[0], &X[0, 0], n, kc, &R[0, 0], m)
    return join(out, complex_, shape)
