from libc.math cimport fabs, isfinite
from libc.stdint cimport int64_t, uint64_t


ctypedef struct limits_t:  # backends.skeleton: F, MAX_SWAPS, MAX_RANK
    double F
    int max_swaps
    int max_rank


cdef enum:  # the outcomes of basis_into
    FOUND = 0
    NOT_FINITE = 1
    SWAPS = 2
    RANK = 3


cdef uint64_t mix64(uint64_t x) noexcept nogil
cdef uint64_t key64(const int64_t *parts, int count) noexcept nogil
cdef int draw_into(uint64_t state, int64_t size, int count, int64_t *out) noexcept nogil
cdef int checked_into(int64_t m, uint64_t state, int qc, int64_t *out) noexcept nogil
cdef double swing(double condition, double step, double big, int n) noexcept nogil
cdef void floors(
    const double *block, int rows, int cols, const double *conditions, bint lags, double *out,
) noexcept nogil
cdef Py_ssize_t work_size(int rows, int cols) noexcept nogil
cdef void scale_into(
    const double *block, int rows, int cols, const double *weights, double *mF, double *rd, double *D,
) noexcept nogil
cdef int rank_into(
    const double *block, int rows, int cols, double eps, const double *conditions, bint lags, double *work,
) noexcept nogil
cdef int basis_into(
    const double *block,
    int rows,
    int cols,
    double eps,
    const double *conditions,
    bint lags,
    const limits_t *limits,
    int64_t *skeleton,
    double *table,
    int *rank,
    double *floor,
    double *bound,
    double *work,
) except -1 nogil
cdef int compare_into(
    const double *exact,
    const double *approx,
    int rows,
    int cols,
    const double *check,
    const double *colscale,
    const double *positions,
    Py_ssize_t stride,
    const double *beyond,
    bint *fail,
    double *largest,
) except -1 nogil
cdef double tolerance_of(double eps, int rank, double floor) noexcept nogil


cdef inline double secant(double a, double b, double xa, double xb) noexcept nogil:
    """skeleton.swing's slope from a at xa to b at xb: 0 where it is not finite."""
    cdef double dx = fabs(xb - xa), d
    if not dx > 0:
        return 0.0
    d = fabs(b - a) / dx
    return d if isfinite(d) else 0.0
