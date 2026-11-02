from libc.stdint cimport int64_t


cdef inline void csr_add(
    Py_ssize_t rows,
    const int64_t *indptr,
    const int64_t *indices,
    const double *data,
    const double *x,
    Py_ssize_t ldx,
    Py_ssize_t m,
    double *out,
    Py_ssize_t ldo,
) noexcept nogil:
    """out += C x over m columns stored apart by ldx and ldo, each row summed onto out as scipy's csr_matvec does."""
    cdef Py_ssize_t i, k, c
    cdef double v
    cdef const double *xc
    cdef double *oc
    for c in range(m):
        xc, oc = x + c * ldx, out + c * ldo
        for i in range(rows):
            v = oc[i]
            for k in range(indptr[i], indptr[i + 1]):
                v = v + data[k] * xc[indices[k]]
            oc[i] = v
