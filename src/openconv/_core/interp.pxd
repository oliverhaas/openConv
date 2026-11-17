cimport cython
from libc.float cimport DBL_EPSILON
from libc.math cimport INFINITY, NAN, asinh, cosh, exp, expm1, fabs, floor, log, log1p, pow, sinh, sqrt

from openconv._core.kernel cimport npow


cdef enum:  # the map of a grid
    LINEAR = 0
    EXPONENTIAL = 1
    HYPERBOLIC = 2
    SHIFTED = 3
    DOUBLE = 4

cdef enum:  # the point classes of interpolant.py
    STENCIL = 0
    ZONE_FIT = 1
    GAP_FIT = 2
    PAST = 3
    ZONE_LEFT = 4

cdef enum:
    MAX_STENCIL = 16  # nodes of a stencil: interpolant.MAX_DEGREE + 1
    MAX_FIT = 64  # interpolant.MAX_FIT
    MAX_FAMILIES = 16  # kernels.terms.MAX_FACTORS
    CHEB = 32  # Chebyshev polynomials up to degree 2 MAX_DEGREE + 1, as a fit under parity takes them
    FIT_SCRATCH = 160  # CHEB + 2 MAX_FIT
    ZONE = 1  # interpolant.ZONE
    NEWTON = 60  # steps of the inverse of the DoubleExp map at most


ctypedef struct map_t:
    int kind
    double r0


ctypedef struct power_t:
    double alpha
    bint odd
    int logs


ctypedef struct fit_t:  # basis = Q R on the nodes first, first + stride, .. first + (m - 1) stride, row-major
    Py_ssize_t first
    Py_ssize_t stride
    int m
    double lo
    double hi
    int degree
    int family_degree
    int parity  # 0 without
    int k
    int cols[MAX_FIT]
    const double *upper  # k x k
    const double *qt  # k x m


ctypedef struct interp_t:
    map_t map
    Py_ssize_t n
    int p
    double t0
    double h
    double low
    double r_first
    double r_last
    double u0  # NaN without a zone
    double weights[MAX_STENCIL]
    int nfamilies
    power_t families[MAX_FAMILIES]
    bint zone
    bint left
    bint gap
    fit_t zone_fit
    fit_t left_fit
    fit_t gap_fit


cdef class Interp:
    cdef interp_t c
    cdef object keep  # the arrays that the pointers of the fits read


@cython.cdivision(True)
cdef inline double sign_of(double d) noexcept nogil:
    """np.sign: nan at nan."""
    if d != d:
        return d
    return 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)


@cython.cdivision(True)
cdef inline double exprel(double x) noexcept nogil:
    """(e^x - 1) / x as scipy.special.exprel."""
    if fabs(x) < DBL_EPSILON:
        return 1.0
    if x > 717.0:
        return INFINITY
    return expm1(x) / x


@cython.cdivision(True)
cdef inline double double_inverse(double r0, double r) noexcept nogil:
    """t with r0 exp(t - e^-t) = r by Newton on t - e^-t = log(r / r0), from the left of the root, where it rises."""
    cdef double s, t, e, step
    cdef int k
    if r == 0:
        return -INFINITY
    if not r > 0:
        return NAN
    s = log(r / r0)
    t = s if s >= 0 else -log1p(-s)
    for k in range(NEWTON):
        e = exp(-t)
        step = (t - e - s) / (1 + e)
        t -= step
        if fabs(step) < 4 * DBL_EPSILON * (fabs(t) if fabs(t) > 1 else 1.0):
            break
    return t


@cython.cdivision(True)
cdef inline double map_phi(const map_t *m, double t) noexcept nogil:
    if m.kind == LINEAR:
        return t
    if m.kind == EXPONENTIAL:
        return m.r0 * exp(t)
    if m.kind == HYPERBOLIC:
        return m.r0 * sinh(t)
    if m.kind == SHIFTED:
        return m.r0 * expm1(t)
    return m.r0 * exp(t - exp(-t))


@cython.cdivision(True)
cdef inline double map_dphi(const map_t *m, double t) noexcept nogil:
    if m.kind == LINEAR:
        return 1.0
    if m.kind == EXPONENTIAL or m.kind == SHIFTED:
        return m.r0 * exp(t)
    if m.kind == HYPERBOLIC:
        return m.r0 * cosh(t)
    return map_phi(m, t) * (1 + exp(-t))


@cython.cdivision(True)
cdef inline double map_inverse(const map_t *m, double r) noexcept nogil:
    """The real part of the inverse at a real r."""
    cdef double z
    if m.kind == LINEAR:
        return r
    if m.kind == EXPONENTIAL:
        return log(fabs(r / m.r0))
    if m.kind == HYPERBOLIC:
        return asinh(r / m.r0)
    if m.kind == SHIFTED:
        z = r / m.r0
        return log1p(z) if z >= -1 else log(fabs(1 + z))
    return double_inverse(m.r0, r)


@cython.cdivision(True)
cdef inline double map_quotient(const map_t *m, double t, double tau) noexcept nogil:
    """(phi(t) - phi(tau)) / (t - tau) as Map.quotient at real points."""
    cdef double d, q
    if m.kind == LINEAR:
        return 1.0
    if m.kind == EXPONENTIAL or m.kind == SHIFTED:
        return m.r0 * exp(tau) * exprel(t - tau)
    if m.kind == HYPERBOLIC:
        d = (t - tau) / 2
        return m.r0 * cosh((t + tau) / 2) * ((exprel(d) + exprel(-d)) / 2)
    d = t - tau
    if fabs(d) <= 1:
        q = 1 + exp(-tau) * exprel(-d)
        return map_phi(m, tau) * exprel(d * q) * q
    return (map_phi(m, t) - map_phi(m, tau)) / d


@cython.cdivision(True)
cdef inline double power_of(const power_t *f, double d) noexcept nogil:
    """Power.of at d, by the operation NumPy takes for the exponent."""
    cdef double size = fabs(d), out
    if f.alpha == 1.0:
        out = size
    elif f.alpha == 2.0:
        out = size * size
    elif f.alpha == 0.5:
        out = sqrt(size)
    elif f.alpha == -0.5:
        out = 1.0 / sqrt(size)
    elif f.alpha == -1.0:
        out = 1.0 / size
    else:
        out = pow(size, f.alpha)
    if f.odd:
        out = out * sign_of(d)
    if f.logs:
        out = out * npow(log(size), f.logs)
        if f.alpha > 0 and size == 0:
            out = 0.0
    return out


@cython.cdivision(True)
cdef inline int classify(const interp_t *I, double r, double *t) noexcept nogil:
    """The class of the point r, -1 below low; t = the real inverse at r where the class takes it."""
    cdef double u
    if not r >= I.low:
        return -1
    if r > I.r_last:
        return PAST
    if I.gap and r < I.r_first:
        return GAP_FIT
    t[0] = map_inverse(&I.map, r)
    if I.zone:
        u = (t[0] - I.t0) / I.h
        if fabs(u - I.u0) <= I.p + ZONE:
            return ZONE_LEFT if I.left and u < I.u0 else ZONE_FIT
    return STENCIL


@cython.cdivision(True)
cdef inline int classify_near(const interp_t *I, double r, double t) noexcept nogil:
    """classify at r where t, the inverse at r up to rounding, is known: the inverse only within a node of the zone's
    edges, where the two could part."""
    cdef double u = (t - I.t0) / I.h, ignored
    if I.zone and (fabs(fabs(u - I.u0) - (I.p + ZONE)) <= 1 or (I.left and fabs(u - I.u0) <= 1)):
        return classify(I, r, &ignored)
    if not r >= I.low:
        return -1
    if r > I.r_last:
        return PAST
    if I.gap and r < I.r_first:
        return GAP_FIT
    if I.zone and fabs(u - I.u0) <= I.p + ZONE:
        return ZONE_LEFT if I.left and u < I.u0 else ZONE_FIT
    return STENCIL


@cython.cdivision(True)
cdef inline Py_ssize_t stencil(const interp_t *I, double t, double *w) noexcept nogil:
    """The first node of the stencil at t and its p + 1 barycentric weights."""
    cdef double u = (t - I.t0) / I.h, d, total = 0.0
    cdef Py_ssize_t start = <Py_ssize_t> floor(u) - I.p // 2
    cdef int k, on = -1
    if start > I.n - I.p - 1:
        start = I.n - I.p - 1
    if start < 0:
        start = 0
    for k in range(I.p + 1):
        d = (u - <double> start) - k
        if d == 0:
            on = k
        w[k] = I.weights[k] / d
        total += w[k]
    if on >= 0:
        for k in range(I.p + 1):
            w[k] = 1.0 if k == on else 0.0
        return start
    for k in range(I.p + 1):
        w[k] = w[k] / total
    return start


@cython.cdivision(True)
cdef inline Py_ssize_t interval(const interp_t *I, double t) noexcept nogil:
    """The interval between nodes that holds t, clipped to the grid."""
    cdef Py_ssize_t j = <Py_ssize_t> floor((t - I.t0) / I.h)
    if j > I.n - 2:
        j = I.n - 2
    return j if j > 0 else 0


@cython.cdivision(True)
cdef inline int fit_solve(const interp_t *I, const fit_t *F, double x, double r, double *scratch) noexcept nogil:
    """The basis of the fit at x (r) solved with R^T into scratch[CHEB + MAX_FIT ..]: the k values y of
    basis R^-1."""
    cdef double *cheb = scratch
    cdef double *full = scratch + CHEB
    cdef double *y = scratch + CHEB + MAX_FIT
    cdef double z = (2 * x - F.lo - F.hi) / (F.hi - F.lo), z2 = 2 * z, v, acc
    cdef int top = 2 * F.degree + 1 if F.parity else F.degree, c = 0, j, f, i, parity
    cheb[0] = 1.0
    if top >= 1:
        cheb[1] = z
    for j in range(2, top + 1):
        cheb[j] = cheb[j - 1] * z2 - cheb[j - 2]
    for j in range(F.degree + 1):
        full[c] = cheb[j] if F.parity == 0 else (cheb[2 * j] if F.parity > 0 else cheb[2 * j + 1])
        c += 1
    for f in range(I.nfamilies):  # under parity the smooth part whose product with the family has it
        v = power_of(&I.families[f], r)
        parity = -F.parity if I.families[f].odd else F.parity
        for j in range(F.family_degree + 1):
            full[c] = v * (cheb[j] if parity == 0 else (cheb[2 * j] if parity > 0 else cheb[2 * j + 1]))
            c += 1
    for i in range(F.k):
        acc = full[F.cols[i]]
        for j in range(i):
            acc -= F.upper[j * F.k + i] * y[j]
        y[i] = acc / F.upper[i * F.k + i]
    return 0


@cython.cdivision(True)
cdef inline void fit_row(
    const interp_t *I,
    const fit_t *F,
    double x,
    double r,
    double *scratch,
    double *row,
) noexcept nogil:
    """The m weights of Fit.at at one point over the fit's nodes; scratch holds FIT_SCRATCH doubles."""
    cdef const double *y = scratch + CHEB + MAX_FIT
    cdef int i, c
    cdef double acc
    fit_solve(I, F, x, r, scratch)
    for c in range(F.m):
        acc = 0.0
        for i in range(F.k):
            acc += y[i] * F.qt[i * F.m + c]
        row[c] = acc
