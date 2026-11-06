from libc.math cimport pow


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

cdef enum:
    SERIES_TERMS = 64  # the series of i_l takes at most 52 terms where |x| <= 40

cdef enum:  # the support
    ALL = 0
    ABOVE = 1
    BELOW = 2


ctypedef struct factor_t:
    double alpha
    double a  # the point a s + b
    double b
    int table  # the row of the point in the table of a block, or -1 at a s + b
    int itable  # the row of the imaginary part of a complex point, or -1 at a real one
    int kind
    bint odd
    int logs


ctypedef struct kern_t:  # one term
    int coefficient
    double constant
    int m  # of a Cormack coefficient
    int support
    int count
    int ntable  # the factors whose points a table holds
    factor_t factors[MAX_TERM_FACTORS]


ctypedef struct curves_t:  # the points where the kernel is not smooth in t, as a s + b
    int count
    double a[MAX_CURVES]
    double b[MAX_CURVES]


cdef inline double npow(double x, int k) noexcept nogil:
    """x^k as NumPy takes an array to an integer power: 1, x, x * x, else pow."""
    if k == 0:
        return 1.0
    if k == 1:
        return x
    if k == 2:
        return x * x
    return pow(x, k)


cdef void kern_outer(
    const kern_t *K,
    Py_ssize_t pairs,
    Py_ssize_t rows,
    Py_ssize_t cols,
    const double *s,
    const double *t,
    const double *coef,
    const double *points,
    double *out,
) noexcept nogil


cdef class Kern:
    cdef kern_t *K  # one per term
    cdef int nterms
    cdef curves_t C  # the curves of every term
    cdef object terms  # whose coefficients a CALLABLE term calls
    cdef object tables  # per term, the powers of its table factors
    cdef readonly tuple general  # tau of each table factor that is no polynomial, as Sites.curves
    cdef object phi  # the map of a mapped grid, else None
    cdef object value  # the kernel where it has a value, else None
    cdef int screened  # l where the value is kernel 19's, else -1
    cdef double kappa  # of kernel 19
    cdef double logdf  # the log of (2l + 1)!!
    cdef double series[SERIES_TERMS]  # 1 / ((l + 1/2 + k) k), the step of the series of i_l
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
