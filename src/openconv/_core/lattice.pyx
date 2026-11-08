# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The equidistant polynomials of Sampled kernels between their samples in C (core design of 2026-11-01, 8.24)."""

from libc.math cimport fabs, isnan
from libc.stdint cimport int8_t, int64_t

import numpy as np

cdef enum:
    CAP = 64

MAX_WEIGHTS = CAP  # the weights of one polynomial, its degree plus 1, which size the arrays of a point


cdef inline double pairwise(const double *x, Py_ssize_t m) noexcept nogil:
    """NumPy's pairwise sum of m <= 128 values: eight accumulators, their tree, then the rest in order."""
    cdef double r[8]
    cdef double res
    cdef Py_ssize_t i, j
    if m < 8:
        res = 0.0
        for i in range(m):
            res += x[i]
        return res
    for j in range(8):
        r[j] = x[j]
    i = 8
    while i < m - m % 8:
        for j in range(8):
            r[j] += x[i + j]
        i += 8
    res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
    while i < m:
        res += x[i]
        i += 1
    return res


def polynomial(
    const double[::1] samples,
    const double[::1] logs,
    const int8_t[::1] scale,
    const double[::1] s,
    const int64_t[::1] c,
    const double[::1] weights,
):
    """At s off the samples, the polynomial through the len(weights) samples around sample c, clamped to the samples,
    in the scale of c (logs where scale is not 0); its Lebesgue constant; and the largest |value| it takes there.
    Bit for bit with NumPy's arrays of rows, whose reductions sum from 0.0."""
    cdef Py_ssize_t n = samples.shape[0], m = weights.shape[0], count = s.shape[0], i, k
    if not 1 <= m <= CAP:
        raise ValueError(f"the polynomial takes 1 to {CAP} weights, got {m}")
    if n < m:
        raise ValueError(f"the polynomial of {m} weights needs as many samples, got {n}")
    if logs.shape[0] != n or scale.shape[0] != n:
        raise ValueError(f"the polynomial needs logs and scale of {n} entries, one per sample")
    if c.shape[0] != count:
        raise ValueError(f"the polynomial needs a sample c per point s, got {c.shape[0]} for {count}")
    cdef Py_ssize_t bad = -1
    with nogil:
        for i in range(count):
            if c[i] < 0 or c[i] >= n:
                bad = i
                break
    if bad >= 0:
        raise ValueError(f"the polynomial at point {bad} takes sample {c[bad]}, past the {n} samples")
    p, lebesgue, size = np.empty(count), np.empty(count), np.empty(count)
    cdef double[::1] P = p, L = lebesgue, Z = size
    cdef double q[CAP]
    cdef double v[CAP]
    cdef double t[CAP]
    cdef int64_t lo, half = (m - 1) // 2, top = n - m
    cdef double total, a, big
    with nogil:
        for i in range(count):
            lo = min(max(c[i] - half, 0), top)
            for k in range(m):
                q[k] = weights[k] / (s[i] - <double>(lo + k))
                v[k] = logs[lo + k] if scale[c[i]] != 0 else samples[lo + k]
            total = 0.0 + pairwise(q, m)
            for k in range(m):
                t[k] = q[k] * v[k]
            P[i] = (0.0 + pairwise(t, m)) / total
            for k in range(m):
                t[k] = fabs(q[k])
            L[i] = (0.0 + pairwise(t, m)) / fabs(total)
            big = fabs(v[0])
            for k in range(1, m):
                a = fabs(v[k])
                if a > big or isnan(a):
                    big = a
            Z[i] = big
    return p, lebesgue, size
