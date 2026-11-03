cdef enum:
    MAX_TERM_FACTORS = 16  # kernels.terms.MAX_FACTORS
    MAX_CURVES = 64  # the curves of every term, and the diagonal where a support ends at y

cdef enum:  # how a factor takes |d|^alpha, as NumPy does for the exponents it computes apart
    POW = 0
    ONE = 1
    TWO = 2
    SQRT = 3
    RSQRT = 4
    INV = 5

cdef enum:  # the coefficient
    CONSTANT = 0
    CORMACK = 1
    CALLABLE = 2

cdef enum:  # the support
    ALL = 0
    ABOVE = 1
    BELOW = 2


ctypedef struct factor_t:
    double alpha
    double a  # the point a s + b
    double b
    int kind
    bint odd


ctypedef struct kern_t:  # one term
    int coefficient
    double constant
    int m  # of a Cormack coefficient
    int support
    int count
    factor_t factors[MAX_TERM_FACTORS]


ctypedef struct curves_t:  # the points where the kernel is not smooth in t, as a s + b
    int count
    double a[MAX_CURVES]
    double b[MAX_CURVES]


cdef void kern_outer(
    const kern_t *K,
    Py_ssize_t pairs,
    Py_ssize_t rows,
    Py_ssize_t cols,
    const double *s,
    const double *t,
    const double *coef,
    double *out,
) noexcept nogil


cdef class Kern:
    cdef kern_t *K  # one per term
    cdef int nterms
    cdef curves_t C  # the curves of every term
    cdef object terms  # whose coefficients a CALLABLE term calls
    cdef object value  # the kernel where it has a value, else None
    cdef int values(
        self,
        Py_ssize_t pairs,
        Py_ssize_t rows,
        Py_ssize_t cols,
        const double *s,
        const double *t,
        double *out,
    ) except -1
    cdef int term(
        self,
        int k,
        Py_ssize_t pairs,
        Py_ssize_t rows,
        Py_ssize_t cols,
        const double *s,
        const double *t,
        double *out,
    ) except -1
