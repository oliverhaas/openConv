from openconv._core.kernel cimport curves_t


cdef bint clear(const curves_t *C, double ca, double cb, double w) noexcept nogil
cdef void group(dict pairs, int rows, int cols, const double *src, int lds, double *dst, int ldd) except *
