# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The dense backend of a core plan in C (core design of 2026-11-01, Sections 6.6 and 6.7): T as a matrix, T f + C f."""

from libc.math cimport isfinite
from libc.stdint cimport int64_t
from scipy.linalg.cython_blas cimport dgemm

import numpy as np

from openconv._core import Fallback
from openconv._core.kernel import SUPPORTS

from openconv._core.apply cimport csr_add
from openconv._core.kernel cimport ABOVE, BELOW, Kern

CHUNK = 4096  # rows of the matrix at a time, as backends.fmm.CHUNK


def split(f):
    """The real columns of f as one Fortran-ordered (n, k) array, whether f was complex, and its trailing shape."""
    f = np.asarray(f)
    shape = f.shape[1:]
    g = f.reshape(f.shape[0], int(np.prod(shape, dtype=np.int64)))
    complex_ = bool(np.iscomplexobj(g))
    if complex_:
        g = np.concatenate([g.real, g.imag], axis=1)
    return np.asfortranarray(g, float), complex_, shape


def join(out, complex_, shape):
    """The result of split's columns in the shape of f: real and imaginary halves put back together."""
    if complex_:
        k = out.shape[1] // 2
        both = np.empty((out.shape[0], k), complex)
        both.real, both.imag = out[:, :k], out[:, k:]
        out = both
    return out.reshape(out.shape[0], *shape)


cdef Py_ssize_t keep(
    Py_ssize_t rows,
    Py_ssize_t cols,
    Py_ssize_t first,
    const double *scale,
    const double *w,
    const int64_t *starts,
    const int64_t *dropped,
    unsigned char *drop,
    double *out,
) noexcept nogil:
    """scale K w on the kept pairs of rows from first, 0 elsewhere; the flat index of the first kept term not finite, or -1."""
    cdef Py_ssize_t i, j, k
    cdef double v
    cdef double *row
    for i in range(rows):
        row = out + i * cols
        for k in range(starts[first + i], starts[first + i + 1]):
            drop[dropped[k]] = 1
        for j in range(cols):
            if w[j] == 0 or drop[j]:
                row[j] = 0.0
                continue
            v = (scale[first + i] * row[j]) * w[j]
            if not isfinite(v):
                return i * cols + j
            row[j] = v
        for k in range(starts[first + i], starts[first + i + 1]):
            drop[dropped[k]] = 0
    return -1


cdef void lags(
    Py_ssize_t rows,
    Py_ssize_t cols,
    Py_ssize_t first,
    Py_ssize_t n,
    const double *c,
    const double *s,
    const double *t,
    int support,
    double *out,
) noexcept nogil:
    """Rows from first of the core at the lags j - i, from c over j - i + n - 1, and 0 outside the support."""
    cdef Py_ssize_t i, j
    cdef const double *base
    cdef double *row
    cdef double si
    for i in range(rows):
        row, base, si = out + i * cols, c + (n - 1 - first - i), s[first + i]
        for j in range(cols):
            row[j] = base[j]
        if support == ABOVE:
            for j in range(cols):
                if not t[j] > si:
                    row[j] = 0.0
        elif support == BELOW:
            for j in range(cols):
                if not t[j] < si:
                    row[j] = 0.0


def matrix(Kern kern, points):
    """The matrix of Dense, where(keep, scale K w, 0), or Fallback at a kept term that is not finite.

    On a Toeplitz form the terms are left[i] core(u) right[j] with the core called once on the lags, as Dense takes them."""
    s = np.ascontiguousarray(points.targets, float)
    t = np.ascontiguousarray(points.sources, float)
    cdef Py_ssize_t n = s.size, cols = t.size, first, rows, bad
    z, lay = points.toeplitz, points.layout
    form = z is not None and lay is not None
    cdef const double[::1] C
    cdef int support = SUPPORTS[points.support]
    if form:
        scale = np.ascontiguousarray(z.left, float)
        weights = np.ascontiguousarray(z.right, float)
        with np.errstate(all="ignore"):
            C = np.ascontiguousarray(z.core((np.arange(-(n - 1), cols) - lay.first - lay.theta) * lay.h), float)
    else:
        scale = np.ones(n) if points.scale is None else np.ascontiguousarray(points.scale, float)
        weights = np.ascontiguousarray(points.weights, float)
        s, t = kern.mapped(s), kern.mapped(t)  # the terms take r; the lags of a form keep t
    lo_rows, lo_cols = (np.asarray(x, np.int64) for x in points.left_out)
    order = np.lexsort((lo_cols, lo_rows))
    cdef const int64_t[::1] dropped = np.ascontiguousarray(lo_cols[order])
    cdef const int64_t[::1] starts = np.searchsorted(lo_rows[order], np.arange(n + 1)).astype(np.int64)
    cdef const double[::1] S = s, T = t, W = weights, A = scale
    cdef unsigned char[::1] drop = np.zeros(cols + 1, np.uint8)
    out = np.empty((n, cols))
    if out.size == 0:
        return out
    cdef double[:, ::1] O = out
    for first in range(0, n, CHUNK):
        rows = min(CHUNK, n - first)
        if form:
            with nogil:
                lags(rows, cols, first, n, &C[0], &S[0], &T[0], support, &O[first, 0])
        else:
            kern.values(1, rows, cols, &S[first], &T[0], &O[first, 0])
        with nogil:
            bad = keep(rows, cols, first, &A[0], &W[0], &starts[0], &dropped[0] if dropped.shape[0] else NULL, &drop[0], &O[first, 0])
        if bad >= 0:
            raise Fallback("a term that is not finite")
    return out


def execute(matrix, corrections, f):
    """matrix @ f + corrections @ f in C, for f of shape (n,) or (n, m), real or complex."""
    x, complex_, shape = split(f)
    cdef const double[:, ::1] M = np.ascontiguousarray(matrix, float)
    if x.shape[0] != M.shape[1]:
        raise ValueError(f"f must have {M.shape[1]} rows, got {x.shape[0]}")
    if corrections is not None and corrections.shape != (M.shape[0], M.shape[1]):
        raise ValueError(f"the corrections must have shape {(M.shape[0], M.shape[1])}, got {corrections.shape}")
    cdef int rows = M.shape[0], cols = M.shape[1], k = x.shape[1], ld = max(cols, 1), ldo = max(rows, 1)
    cdef double one = 1.0, zero = 0.0
    cdef char ta = b"T", tb = b"N"
    out = np.zeros((rows, k), order="F")
    if rows == 0 or k == 0:
        return join(out, complex_, shape)
    cdef double[::1, :] O = out
    cdef const double[::1, :] X = x
    if cols:
        with nogil:
            dgemm(&ta, &tb, &rows, &k, &cols, &one, <double *> &M[0, 0], &ld, <double *> &X[0, 0], &ld, &zero, &O[0, 0], &ldo)
    cdef const int64_t[::1] indptr, indices
    cdef const double[::1] data
    if corrections is not None and corrections.nnz:
        indptr = np.ascontiguousarray(corrections.indptr, np.int64)
        indices = np.ascontiguousarray(corrections.indices, np.int64)
        data = np.ascontiguousarray(corrections.data, float)
        with nogil:
            csr_add(rows, &indptr[0], &indices[0], &data[0], &X[0, 0], ld, k, &O[0, 0], ldo)
    return join(out, complex_, shape)
