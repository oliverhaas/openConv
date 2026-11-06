# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The kernel of a plan of the slice in C (core design of 2026-11-01, Section 6.4): its terms on blocks of pairs."""

from libc.math cimport exp, fabs, frexp, hypot, isfinite, ldexp, log, pow, sqrt
from libc.stdlib cimport calloc, free
from libc.string cimport memcpy, memset

import math
from functools import partial

import numpy as np

from openconv._core import Fallback
from openconv.kernels.builtin import RESCALE, Cormack, Screened
from openconv.kernels.terms import BIG, TINY
from openconv.trapezoid import curve, polynomial

cdef double C_TINY = TINY
cdef double C_BIG = BIG
cdef double C_RESCALE = RESCALE
cdef double SERIES = 40.0  # up to this |x|, 0F1 of i_l sums in at most about 60 positive terms
cdef double LAST = 1.0 / 72057594037927936.0  # 2^-56: the series stops at a term this far below its sum
cdef double DIRECT = 700.0  # e^-x stays a normal float up to this x
ROUNDING = 8 * float(np.finfo(float).eps)  # a fitted point lies within this of the point, relative
PROBES = (-2.0, -1.0, 2.0, 4.0)  # off the outputs, in lengths of the grid from its start: the FMM reads points there
KINDS = {1.0: ONE, 2.0: TWO, 0.5: SQRT, -0.5: RSQRT, -1.0: INV}
SUPPORTS = {"all": ALL, "r > y": ABOVE, "r < y": BELOW}

cdef enum:
    TILE = 256  # columns of a row at a time


cdef inline double sign(double d) noexcept nogil:
    """np.sign: nan at nan."""
    if d != d:
        return d
    return 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)


cdef inline double magnitude(const factor_t *f, double size) noexcept nogil:
    """size^alpha, by the operation NumPy takes for the exponent."""
    if f.kind == ONE:
        return size
    if f.kind == TWO:
        return size * size
    if f.kind == SQRT:
        return sqrt(size)
    if f.kind == RSQRT:
        return 1.0 / sqrt(size)
    if f.kind == INV:
        return 1.0 / size
    return pow(size, f.alpha)


cdef inline double factor(const factor_t *f, double d) noexcept nogil:
    """Power.of at r - sigma = d."""
    cdef double out = magnitude(f, fabs(d))
    if f.odd:
        out = out * sign(d)
    if f.logs:
        out = out * npow(log(fabs(d)), f.logs)
        if f.alpha > 0 and fabs(d) == 0:
            out = 0.0
    return out


cdef inline double pair(const factor_t *f, double size) noexcept nogil:
    """Power.of at a complex r - sigma of size |r - sigma|: a factor at a complex point has no odd version."""
    cdef double out = magnitude(f, size)
    if f.logs:
        out = out * npow(log(size), f.logs)
        if f.alpha > 0 and size == 0:
            out = 0.0
    return out


cdef inline double factor_at(const factor_t *f, double d, double im) noexcept nogil:
    """Power.of at r - sigma = d - i im."""
    return factor(f, d) if im == 0.0 else pair(f, hypot(d, im))


cdef inline double cormack(int m, double s, double t) noexcept nogil:
    """builtin.Cormack: P_0 = 1, P_1 = s and P_j = 2 s P_(j-1) - t^2 P_(j-2), times 2."""
    cdef double before = 1.0, now = s, after
    cdef int j
    for j in range(m - 1):
        after = (2.0 * s) * now - (t * t) * before
        before = now
        now = after
    return 2.0 * (now if m else before)


cdef inline double coefficient(const kern_t *K, double s, double t, const double *coef, Py_ssize_t e) noexcept nogil:
    if K.coefficient == CONSTANT:
        return K.constant
    if K.coefficient == CORMACK:
        return cormack(K.m, s, t)
    return coef[e]


cdef double wide(const kern_t *K, double c, double t, const double *point, const double *ipoint) noexcept nogil:
    """terms.wide_product of the coefficient and the factors: the exponents summed apart."""
    cdef int e, fe, f
    cdef double m = frexp(c, &e)
    for f in range(K.count):
        m = m * frexp(factor_at(&K.factors[f], t - point[f], ipoint[f]), &fe)
        e = e + fe
    return ldexp(m, e)


cdef void multiply(
    const factor_t *f, double point, double im, Py_ssize_t n, const double *t, double *row, double *low,
) noexcept nogil:
    """row times the factor at t - point - i im, and the least size of each partial product into low.

    low takes a select, not a branch, so that GCC vectorizes the loops of sqrt and 1 / sqrt."""
    cdef Py_ssize_t j
    cdef double x
    if im != 0.0:
        for j in range(n):
            x = row[j] * pair(f, hypot(t[j] - point, im))
            row[j] = x
            low[j] = fabs(x) if fabs(x) < low[j] else low[j]
    elif f.odd or f.logs or f.kind == POW:
        for j in range(n):
            x = row[j] * factor(f, t[j] - point)
            row[j] = x
            low[j] = fabs(x) if fabs(x) < low[j] else low[j]
    elif f.kind == RSQRT:
        for j in range(n):
            x = row[j] * (1.0 / sqrt(fabs(t[j] - point)))
            row[j] = x
            low[j] = fabs(x) if fabs(x) < low[j] else low[j]
    elif f.kind == SQRT:
        for j in range(n):
            x = row[j] * sqrt(fabs(t[j] - point))
            row[j] = x
            low[j] = fabs(x) if fabs(x) < low[j] else low[j]
    else:
        for j in range(n):
            x = row[j] * magnitude(f, fabs(t[j] - point))
            row[j] = x
            low[j] = fabs(x) if fabs(x) < low[j] else low[j]


cdef inline bint outside(const kern_t *K, double si, const double *tr, Py_ssize_t n) noexcept nogil:
    """True where the support holds none of the n columns, by the comparison of its mask."""
    cdef Py_ssize_t j
    if K.support == ABOVE:
        for j in range(n):
            if tr[j] > si:
                return False
        return True
    if K.support == BELOW:
        for j in range(n):
            if tr[j] < si:
                return False
        return True
    return False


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
) noexcept nogil:
    """out[q, i, j] = K(s[q, i], t[q, j]) as Kernel.by_terms: the coefficient, the factors in order with the checks of
    Term.__call__, and 0 outside the support; coef holds the coefficient where it is CALLABLE, points the table."""
    cdef Py_ssize_t q, i, j, j0, n, e
    cdef int f
    cdef double si
    cdef double point[MAX_TERM_FACTORS]
    cdef double ipoint[MAX_TERM_FACTORS]
    cdef double low[TILE]
    cdef double *row
    cdef const double *tr
    for q in range(pairs):
        for i in range(rows):
            si = s[q * rows + i]
            for f in range(K.count):
                if K.factors[f].table < 0:
                    point[f] = K.factors[f].a * si + K.factors[f].b
                else:
                    point[f] = points[(K.factors[f].table * pairs + q) * rows + i]
                ipoint[f] = 0.0 if K.factors[f].itable < 0 else points[(K.factors[f].itable * pairs + q) * rows + i]
            for j0 in range(0, cols, 256):  # TILE
                n = min(<Py_ssize_t>TILE, cols - j0)
                e = (q * rows + i) * cols + j0
                row, tr = out + e, t + q * cols + j0
                if outside(K, si, tr, n):
                    for j in range(n):
                        row[j] = 0.0
                    continue
                for j in range(n):
                    row[j] = coefficient(K, si, tr[j], coef, e + j)
                    low[j] = fabs(row[j])
                for f in range(K.count):
                    multiply(&K.factors[f], point[f], ipoint[f], n, tr, row, low)
                for j in range(n):
                    if not (low[j] >= C_TINY and fabs(row[j]) <= C_BIG):
                        row[j] = wide(K, coefficient(K, si, tr[j], coef, e + j), tr[j], point, ipoint)
                if K.support == ABOVE:
                    for j in range(n):
                        if not tr[j] > si:
                            row[j] = 0.0
                elif K.support == BELOW:
                    for j in range(n):
                        if not tr[j] < si:
                            row[j] = 0.0


cdef double poly_k(int m, double x, double *scale) noexcept nogil:
    """The polynomial of _log_k of kernels.builtin at one x, rescaled past RESCALE; scale[0] takes the log of that."""
    cdef double before = 1.0, now = 1.0 + x, s
    cdef int j
    scale[0] = 0.0
    for j in range(1, m):
        before, now = now, now + x * x * before / <double> ((2 * j + 1) * (2 * j - 1))
        if now > C_RESCALE:
            s = now
            before, now, scale[0] = before / s, now / s, scale[0] + log(s)
    return now if m else before


cdef double sum_i(int m, double x, const double *series) noexcept nogil:
    """0F1(; m + 3/2; x^2 / 4) for |x| <= SERIES, a sum of positive terms."""
    cdef double term = 1.0, total = 1.0, z = x * x / 4
    cdef int k = 0
    while term > LAST * total and k < SERIES_TERMS - 1:
        k += 1
        term = term * (z * series[k])
        total += term
    return total


cdef inline bint closed(int m, double x) noexcept nogil:
    """Whether the closed form of i_m holds at x."""
    return x >= SERIES and x >= <double> m * (m + 1)


cdef double log_i(int m, double x, double logdf, const double *series, bint *rest) noexcept nogil:
    """_log_i at one x by the series of 0F1 or the closed form of i_m, else rest[0] = True and 0.

    The closed form drops the term of e^-2x, below 1e-34 from x = 40, and its terms fall by half from x = m (m + 1)."""
    cdef double term = 1.0, total = 1.0
    cdef int k
    if fabs(x) <= SERIES:
        return log(sum_i(m, x, series)) - x
    if closed(m, x):
        for k in range(1, m + 1):
            term = -term * <double> ((m + k) * (m - k + 1)) / (2.0 * k * x)
            total += term
        return logdf - (m + 1) * log(x) - log(2.0) + log(total)
    rest[0] = True
    return 0.0


cdef double screened_value(
    int m, double kappa, double logdf, const double *series, double y, double r, bint *rest,
) noexcept nogil:
    """Screened(m, kappa)(y, r), or rest[0] = True where log_i or a position cannot.

    In the series region the bessels are the sum times the polynomial times e^-(kappa hi) where all stay normal."""
    cdef double lo = y if y <= r else r, hi = y if y >= r else r, a, b, p, scale
    if not (isfinite(kappa * lo) and isfinite(kappa * hi) and isfinite(kappa * (hi - lo))):
        rest[0] = True
        return 0.0
    a, b = kappa * lo, kappa * hi
    if not (fabs(a) <= SERIES or closed(m, a)):  # before the polynomial, which costs m terms
        rest[0] = True
        return 0.0
    p = poly_k(m, b, &scale)
    if fabs(a) <= SERIES and scale == 0 and p > 0 and b <= DIRECT:
        return npow(lo / hi, m) / hi * (sum_i(m, a, series) * p * exp(-b))
    a = log_i(m, a, logdf, series, rest) + (log(p) + scale) - kappa * (hi - lo)
    if rest[0]:
        return 0.0
    return npow(lo / hi, m) / hi * exp(a)


cdef class Kern:
    """The terms of a slice kernel in C, from describe(), or its value."""

    def __cinit__(self):
        self.screened = -1

    def __dealloc__(self):
        free(self.K)

    cdef int values(
        self,
        Py_ssize_t pairs,
        Py_ssize_t rows,
        Py_ssize_t cols,
        const double *s,
        const double *t,
        double *out,
    ) except -1:
        """The value on the block where the kernel has one, else the terms added in order as Kernel.by_terms."""
        cdef Py_ssize_t size = pairs * rows * cols, e, q, i, j, n = 0
        cdef const double[::1] v
        cdef double[::1] scratch
        cdef Py_ssize_t[::1] where
        cdef int k
        cdef bint rest
        if size == 0:
            return 0
        if self.screened >= 0:
            where = np.empty(size, np.intp)
            with nogil:
                for q in range(pairs):
                    for i in range(rows):
                        for j in range(cols):
                            e, rest = (q * rows + i) * cols + j, False
                            out[e] = screened_value(
                                self.screened, self.kappa, self.logdf, self.series,
                                s[q * rows + i], t[q * cols + j], &rest,
                            )
                            if rest:
                                where[n] = e
                                n += 1
            if n:
                at = np.asarray(where[:n])
                y = np.array(<double[:pairs * rows]> <double *> s)[at // cols]
                r = np.array(<double[:pairs * cols]> <double *> t)[at // (rows * cols) * cols + at % cols]
                with np.errstate(all="ignore"):
                    v = np.ascontiguousarray(self.value(y, r), float)
                for e in range(n):
                    out[where[e]] = v[e]
            return 0
        if self.value is not None:
            y = np.array(<double[:pairs * rows]> <double *> s).reshape(pairs, rows, 1)
            r = np.array(<double[:pairs * cols]> <double *> t).reshape(pairs, 1, cols)
            with np.errstate(all="ignore"):
                v = np.ascontiguousarray(self.value(y, r), float).ravel()
            memcpy(out, &v[0], size * sizeof(double))
            return 0
        if self.nterms == 1:
            return self.term(0, pairs, rows, cols, s, t, out)
        scratch = np.empty(size)
        memset(out, 0, size * sizeof(double))
        for k in range(self.nterms):
            self.term(k, pairs, rows, cols, s, t, &scratch[0])
            with nogil:
                for e in range(size):
                    out[e] += scratch[e]
        return 0

    cdef int term(
        self,
        int k,
        Py_ssize_t pairs,
        Py_ssize_t rows,
        Py_ssize_t cols,
        const double *s,
        const double *t,
        double *out,
    ) except -1:
        """kern_outer of term k, with its coefficient called once on the block where it is a callable and the points of
        its table factors taken once per row."""
        cdef const double[::1] c
        cdef const double[:, ::1] table
        cdef const double *coef = NULL
        cdef const double *points = NULL
        if self.K[k].coefficient != CALLABLE and self.K[k].ntable == 0:
            with nogil:
                kern_outer(&self.K[k], pairs, rows, cols, s, t, NULL, NULL, out)
            return 0
        y = np.array(<double[:pairs * rows]> <double *> s)
        if self.K[k].coefficient == CALLABLE:
            r = np.array(<double[:pairs * cols]> <double *> t).reshape(pairs, 1, cols)
            with np.errstate(all="ignore"):
                c = np.ascontiguousarray(self.terms[k].coefficient_at(y.reshape(pairs, rows, 1), r), float).ravel()
            coef = &c[0]
        if self.K[k].ntable:
            x = np.empty((self.K[k].ntable, pairs * rows))
            for f, (power, im) in enumerate(self.tables[k]):
                with np.errstate(all="ignore"):
                    sigma = power.point(y)
                if im >= 0:
                    x[im] = np.imag(sigma)
                elif np.iscomplexobj(sigma) and np.any(np.imag(sigma) != 0):
                    raise Fallback("a complex point")  # describe() found it real at every output
                x[f] = np.real(sigma)
            table = x
            points = &table[0, 0]
        with nogil:
            kern_outer(&self.K[k], pairs, rows, cols, s, t, coef, points, out)
        return 0

    def mapped(self, x):
        """phi(x) as contiguous floats on a mapped grid, else x."""
        if self.phi is None:
            return x
        with np.errstate(all="ignore"):
            return np.ascontiguousarray(self.phi(x), float)

    def outer(self, s, t):
        """The kernel at s[q, i] and t[q, j] in t, of shape (pairs, rows, cols)."""
        return self.in_r(self.mapped(s), self.mapped(t))

    def in_r(self, y, r):
        """The kernel at y[q, i] and r[q, j] in r, of shape (pairs, rows, cols)."""
        cdef const double[:, ::1] S = np.ascontiguousarray(y, float)
        cdef const double[:, ::1] T = np.ascontiguousarray(r, float)
        out = np.empty((S.shape[0], S.shape[1], T.shape[1]))
        cdef double[:, :, ::1] O = out
        if out.size:
            self.values(S.shape[0], S.shape[1], T.shape[1], &S[0, 0], &T[0, 0], &O[0, 0, 0])
        return out

    def curves(self):
        """The (a, b) of the curves a s + b where the kernel is not smooth in t."""
        return [(self.C.a[c], self.C.b[c]) for c in range(self.C.count)]


def affine(power, y):
    """a and b with a y + b the point of the factor at y, or None where no such doubles reproduce it or the callable
    raises at a probe off the outputs, which Python never calls there; and whether a point is complex."""
    try:
        with np.errstate(all="ignore"):
            x = power.point(y)
    except Exception:  # noqa: BLE001
        return None, False
    if np.iscomplexobj(x) and np.any(np.imag(x) != 0):
        return None, True
    x = np.asarray(np.real(x), float)
    if not np.all(np.isfinite(x)):
        return None, False
    lo, hi = int(np.argmin(y)), int(np.argmax(y))
    a = float((x[hi] - x[lo]) / (y[hi] - y[lo]))
    if abs(a - round(a)) <= ROUNDING * max(abs(a), 1.0):
        a = float(round(a))
    b = float(x[0] - a * y[0])
    if abs(b) <= ROUNDING * float(np.abs(x).max()):
        b = 0.0
    with np.errstate(all="ignore"):
        fit = a * y + b
        size = np.maximum(np.maximum(np.abs(x), np.abs(a * y)), abs(b))
    if not np.all(np.abs(x - fit) <= ROUNDING * size):
        return None, False
    return (a, b), False


def describe(sites):
    """The kernel of a plan of the slice as a Kern: each term's coefficient, factors and support. A factor at a point
    that is not affine in y takes its points from a table on each block."""
    cdef Kern out = Kern.__new__(Kern)
    cdef kern_t *K
    cdef int f, k
    kernel = sites.kernel
    grid = sites.grid
    out.phi = None if sites.affine else grid.map.phi
    with np.errstate(all="ignore"):
        targets = np.asarray(out.mapped(np.asarray(sites.targets, float)), float)
        probes = np.asarray(out.mapped(grid.t0 + grid.n * grid.h * np.array(PROBES)), float)
    if not np.isfinite(targets).all() or (out.phi is None and not np.isfinite(probes).all()):
        raise Fallback("a grid near the largest float")
    y = np.concatenate([targets, probes[np.isfinite(probes)]])  # a map can take a probe past the doubles
    out.terms, out.value = kernel.terms, kernel if kernel.value is not None else None
    if isinstance(kernel.value, Screened) and kernel.support == "all":
        out.screened, out.kappa = kernel.value.m, kernel.value.kappa
        out.logdf = math.log(math.prod(range(1, 2 * out.screened + 2, 2)))
        for f in range(1, SERIES_TERMS):
            out.series[f] = 1 / ((out.screened + 0.5 + f) * f)
    out.K = <kern_t *> calloc(len(kernel.terms), sizeof(kern_t))
    if out.K == NULL:
        raise MemoryError
    out.nterms = len(kernel.terms)
    curves, general, out.tables = {}, {}, []
    for k, term in enumerate(kernel.terms):
        K = &out.K[k]
        if isinstance(term.coefficient, Cormack):
            K.coefficient, K.m = CORMACK, term.coefficient.m
        elif callable(term.coefficient):
            K.coefficient = CALLABLE
        else:
            K.coefficient, K.constant = CONSTANT, float(term.coefficient)
        K.support, K.count = SUPPORTS[kernel.support_of(term)], len(term.factors)
        tables, pairs = [], []
        for f, power in enumerate(term.factors):
            fit, complex_ = affine(power, y)
            if complex_ and power.odd:
                raise Fallback("a complex point")  # Term.__call__ raises
            alpha = float(power.alpha)
            K.factors[f].alpha, K.factors[f].table, K.factors[f].itable = alpha, -1, -1
            K.factors[f].kind, K.factors[f].odd = KINDS.get(alpha, POW), bool(power.odd)
            K.factors[f].logs = power.logs
            if fit is None:
                K.factors[f].table = len(tables)
                tables.append(power)
                if complex_:
                    pairs.append(f)
            else:
                K.factors[f].a, K.factors[f].b = fit
            if not polynomial(power):
                if fit is None or out.phi is not None:  # tau is a s + b in t only where r is affine in t
                    general.setdefault(power)
                else:
                    curves.setdefault(fit)
        rows = {K.factors[f].table: len(tables) + j for j, f in enumerate(pairs)}  # imaginary rows after the real ones
        for f in pairs:
            K.factors[f].itable = rows[K.factors[f].table]
        K.ntable = len(tables) + len(pairs)
        out.tables.append(tuple((power, rows.get(f, -1)) for f, power in enumerate(tables)))
    found = list(curves) + [(1.0, 0.0)] * any(out.K[k].support != ALL for k in range(out.nterms))
    if len(found) + len(general) > MAX_CURVES:
        raise Fallback("a kernel past MAX_CURVES curves")
    out.general = tuple(partial(curve, grid.map, p) for p in general)
    out.C.count = len(found)
    for k, (a, b) in enumerate(found):
        out.C.a[k], out.C.b[k] = a, b
    return out
