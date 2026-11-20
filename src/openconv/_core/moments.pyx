# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The sums of Abel-Plana of routes.abel_plana, the integrals of routes.head and the series of routes.series on FLINT's
Arb, with mpmath's tanh-sinh rule (core design 8.25 to 8.27), and the linear systems of solve.solve and solve.solver
on its arf numbers (8.32)."""

import math
import threading
from fractions import Fraction
from itertools import pairwise

from libc.math cimport ceil, log, log2, log10, pow

cdef extern from "flint/flint.h" nogil:
    ctypedef long slong
    ctypedef unsigned long ulong
    void *flint_malloc(size_t)
    void *flint_realloc(void *, size_t)
    void flint_free(void *)

cdef extern from "flint/fmpz.h" nogil:
    ctypedef slong fmpz
    ctypedef fmpz fmpz_t[1]
    void fmpz_init(fmpz_t)
    void fmpz_clear(fmpz_t)
    int fmpz_set_str(fmpz_t, const char *, int)
    char *fmpz_get_str(char *, int, const fmpz_t)
    void fmpz_set(fmpz_t, const fmpz_t)
    void fmpz_set_ui(fmpz_t, ulong)
    void fmpz_add(fmpz_t, const fmpz_t, const fmpz_t)
    void fmpz_sub(fmpz_t, const fmpz_t, const fmpz_t)
    void fmpz_mul(fmpz_t, const fmpz_t, const fmpz_t)
    void fmpz_mul_ui(fmpz_t, const fmpz_t, ulong)
    void fmpz_fdiv_r(fmpz_t, const fmpz_t, const fmpz_t)
    int fmpz_is_zero(const fmpz_t)
    int fmpz_cmp(const fmpz_t, const fmpz_t)
    void fmpz_pow_ui(fmpz_t, const fmpz_t, ulong)

cdef extern from "flint/fmpz_vec.h" nogil:
    fmpz *_fmpz_vec_init(slong)
    void _fmpz_vec_clear(fmpz *, slong)

cdef extern from "flint/mag.h" nogil:
    ctypedef struct mag_struct:
        pass
    ctypedef mag_struct mag_t[1]
    ctypedef mag_struct *mag_ptr
    mag_ptr _mag_vec_init(slong)
    void _mag_vec_clear(mag_ptr, slong)
    void mag_add(mag_t, const mag_t, const mag_t)
    void mag_mul(mag_t, const mag_t, const mag_t)
    void mag_mul_2exp_si(mag_t, const mag_t, slong)
    int mag_cmp(const mag_t, const mag_t)
    void mag_zero(mag_t)
    void mag_init(mag_t)
    void mag_clear(mag_t)

cdef extern from "flint/arf.h" nogil:
    ctypedef struct arf_struct:
        pass
    ctypedef arf_struct arf_t[1]
    ctypedef arf_struct *arf_ptr
    ctypedef const arf_struct *arf_srcptr
    ctypedef enum arf_rnd_t:
        ARF_RND_DOWN
        ARF_RND_NEAR
    const slong ARF_PREC_EXACT
    void arf_get_fmpz_2exp(fmpz_t, fmpz_t, const arf_t)
    double arf_get_d(const arf_t, arf_rnd_t)
    int arf_is_zero(const arf_t)
    int arf_sgn(const arf_t)
    int arf_is_finite(const arf_t)
    int arf_cmp(const arf_t, const arf_t)
    int arf_set_round(arf_t, const arf_t, slong, arf_rnd_t)
    void arf_init(arf_t)
    void arf_clear(arf_t)
    void arf_abs(arf_t, const arf_t)
    void arf_set_mag(arf_t, const mag_t)
    void arf_mul_2exp_si(arf_t, const arf_t, slong)
    int arf_cmpabs(const arf_t, const arf_t)
    void arf_set(arf_t, const arf_t)
    void arf_pos_inf(arf_t)
    int arf_mul_ui(arf_t, const arf_t, ulong, slong, arf_rnd_t)
    arf_ptr _arf_vec_init(slong)
    void _arf_vec_clear(arf_ptr, slong)
    void arf_zero(arf_t)
    void arf_one(arf_t)
    void arf_swap(arf_t, arf_t)
    void arf_neg(arf_t, const arf_t)
    void arf_set_d(arf_t, double)
    void arf_set_fmpz_2exp(arf_t, const fmpz_t, const fmpz_t)
    int arf_sub(arf_t, const arf_t, const arf_t, slong, arf_rnd_t)
    int arf_mul(arf_t, const arf_t, const arf_t, slong, arf_rnd_t)
    int arf_div(arf_t, const arf_t, const arf_t, slong, arf_rnd_t)
    int arf_ui_div(arf_t, ulong, const arf_t, slong, arf_rnd_t)
    int arf_fmpz_div_fmpz(arf_t, const fmpz_t, const fmpz_t, slong, arf_rnd_t)
    int arf_sum(arf_t, arf_srcptr, slong, slong, arf_rnd_t)

cdef extern from "flint/arb.h" nogil:
    ctypedef struct arb_struct:
        arf_struct mid
    ctypedef arb_struct arb_t[1]
    ctypedef arb_struct *arb_ptr
    arf_struct *arb_midref(const arb_t)
    mag_struct *arb_radref(const arb_t)
    void arb_init(arb_t)
    void arb_clear(arb_t)
    arb_ptr _arb_vec_init(slong)
    void _arb_vec_clear(arb_ptr, slong)
    void arb_set(arb_t, const arb_t)
    void arb_set_si(arb_t, slong)
    void arb_add_si(arb_t, const arb_t, slong, slong)
    void arb_zero(arb_t)
    void arb_one(arb_t)
    void arb_neg(arb_t, const arb_t)
    void arb_add(arb_t, const arb_t, const arb_t, slong)
    void arb_sub(arb_t, const arb_t, const arb_t, slong)
    void arb_add_ui(arb_t, const arb_t, ulong, slong)
    void arb_sub_ui(arb_t, const arb_t, ulong, slong)
    void arb_mul(arb_t, const arb_t, const arb_t, slong)
    void arb_mul_si(arb_t, const arb_t, slong, slong)
    void arb_div(arb_t, const arb_t, const arb_t, slong)
    void arb_inv(arb_t, const arb_t, slong)
    void arb_div_ui(arb_t, const arb_t, ulong, slong)
    void arb_ui_div(arb_t, ulong, const arb_t, slong)
    void arb_abs(arb_t, const arb_t)
    void arb_mul_2exp_si(arb_t, const arb_t, slong)
    void arb_exp(arb_t, const arb_t, slong)
    void arb_expm1(arb_t, const arb_t, slong)
    void arb_log(arb_t, const arb_t, slong)
    void arb_log_ui(arb_t, ulong, slong)
    void arb_pow_ui(arb_t, const arb_t, ulong, slong)
    void arb_sqrt(arb_t, const arb_t, slong)
    void arb_root_ui(arb_t, const arb_t, ulong, slong)
    void arb_const_pi(arb_t, slong)
    void arb_fmpz_div_fmpz(arb_t, const fmpz_t, const fmpz_t, slong)
    void arb_get_mid_arb(arb_t, const arb_t)
    void arb_set_round(arb_t, const arb_t, slong)
    void arb_add_error_mag(arb_t, const mag_t)
    void arb_addmul(arb_t, const arb_t, const arb_t, slong)
    void arb_submul(arb_t, const arb_t, const arb_t, slong)
    void arb_get_mag(mag_t, const arb_t)
    void arb_get_mag_lower(mag_t, const arb_t)
    int arb_is_zero(const arb_t)
    int arb_contains_zero(const arb_t)
    void arb_add_error(arb_t, const arb_t)
    void arb_gamma(arb_t, const arb_t, slong)
    void arb_rgamma(arb_t, const arb_t, slong)
    void arb_pow(arb_t, const arb_t, const arb_t, slong)
    void arb_fac_ui(arb_t, ulong, slong)
    void arb_sin_cos_pi(arb_t, arb_t, const arb_t, slong)
    void arb_sin_cos(arb_t, arb_t, const arb_t, slong)
    void arb_hypot(arb_t, const arb_t, const arb_t, slong)
    void arb_atan2(arb_t, const arb_t, const arb_t, slong)
    void arb_hurwitz_zeta(arb_t, const arb_t, const arb_t, slong)
    void arb_bernoulli_ui(arb_t, ulong, slong)
    void arb_dot(arb_t, arb_ptr, int, arb_ptr, slong, arb_ptr, slong, slong, slong)
    void _arb_vec_set(arb_ptr, arb_ptr, slong)
    void _arb_vec_scalar_mul(arb_ptr, arb_ptr, slong, const arb_t, slong)

cdef extern from "flint/arb_poly.h" nogil:
    void _arb_poly_zeta_series(arb_ptr, arb_ptr, slong, const arb_t, int, slong, slong)
    void _arb_poly_gamma_series(arb_ptr, arb_ptr, slong, slong, slong)
    void _arb_poly_mullow(arb_ptr, arb_ptr, slong, arb_ptr, slong, slong, slong)
    void _arb_poly_exp_series(arb_ptr, arb_ptr, slong, slong, slong)
    void _arb_poly_pow_arb_series(arb_ptr, arb_ptr, slong, const arb_t, slong, slong)

cdef extern from "flint/acb.h" nogil:
    ctypedef struct acb_struct:
        arb_struct real
        arb_struct imag
    ctypedef acb_struct acb_t[1]
    ctypedef acb_struct *acb_ptr
    acb_ptr _acb_vec_init(slong)
    void _acb_vec_clear(acb_ptr, slong)
    void acb_set(acb_t, const acb_t)
    void acb_mul_onei(acb_t, const acb_t)
    void acb_div_ui(acb_t, const acb_t, ulong, slong)
    arb_ptr acb_realref(const acb_t)
    arb_ptr acb_imagref(const acb_t)
    void acb_init(acb_t)
    void acb_clear(acb_t)
    void acb_set_arb_arb(acb_t, const arb_t, const arb_t)
    void acb_one(acb_t)
    void acb_zero(acb_t)
    void acb_neg(acb_t, const acb_t)
    void acb_add_arb(acb_t, const acb_t, const arb_t, slong)
    void acb_sub_arb(acb_t, const acb_t, const arb_t, slong)
    void acb_mul(acb_t, const acb_t, const acb_t, slong)
    void acb_mul_si(acb_t, const acb_t, slong, slong)
    void acb_mul_arb(acb_t, const acb_t, const arb_t, slong)
    void acb_addmul_arb(acb_t, const acb_t, const arb_t, slong)
    void acb_div_arb(acb_t, const acb_t, const arb_t, slong)
    void acb_pow_ui(acb_t, const acb_t, ulong, slong)
    void acb_log(acb_t, const acb_t, slong)
    void acb_exp(acb_t, const acb_t, slong)

cdef extern from "flint/arb_hypgeom.h" nogil:
    void arb_hypgeom_legendre_p_ui_root(arb_t, arb_t, ulong, ulong, slong)

cdef extern from "flint/acb_dirichlet.h" nogil:
    void acb_dirichlet_stieltjes(acb_t, const fmpz_t, const acb_t, slong)

cdef enum:
    COUNT = 20  # moments m < 20, as routes.COUNT
    GUARD = 20  # the extra bits of routes.quad, mpmath's extraprec(20)
    TOP = 64  # the last octave of routes.TAIL, past which the tail runs in u = 64 / t
    OCTAVES = 10  # the points 0 and 2^-2 .. 2^6 of routes.TAIL
    DEGREES = 16  # tanh-sinh degrees: guess_degree(2048) + 2 is 12
    TERMS = 200  # the terms of the large-gap series, routes.SERIES_TERMS
    FIRST_TERMS = 64  # the first pass of a series with a shape, whose Taylor products cost most (M9d4)
    VALUES = TERMS + COUNT - 1  # the zeta values one series takes
    FORMULA = 4096  # the most terms of Hurwitz's formula
    EXTRA = 4096  # the most extra bits of a zeta value from Arb
    MIN_TERMS = 4  # routes.MIN_TERMS
    HUMP = 10000  # 10^routes.CANCEL: the hump of a cut sum may cancel this much

cdef enum:  # the rules of Nodes
    TANH_SINH = 0
    LEGENDRE = 1

cdef enum:  # the kinds of a factor of head
    LIFTED = 1
    ODD = 2
    SINGULAR = 4
    POSITIVE = 8
    SHAPED = 16  # a factor whose value is the whole factor of a shape

MAX_PREC = 2048  # bits: 616 digits, far past the 40 of the moments and the guard digits of later problems
MAX_PARTS = 256  # far factors of one sum
MAX_DEGREES = DEGREES
MAX_LEGENDRE = 9  # Gauss-Legendre degrees: 768 nodes, mpmath's guess_degree of 309 bits
ROOT_BITS = 64  # node sets of both rules are built at prec rounded up to this, so nearby precisions share one
MAX_GRADES = 64  # the tail's first point 2^-m, m <= 64, for first nodes a down to 2^-65
MAX_LOGS = 64  # the power of one log
MAX_POINTS = 4096  # the cuts of one head integral
MAX_NODES = 2**20  # the nodes of one node sum
MAX_ROOT = 8  # the largest common denominator of the exponents whose weight takes a root
MAX_ROOT_POWERS = 64  # the largest sum of their numerators, past which the products cost more than logs
MAX_NODE_SETS = 16  # node sets kept, one per precision and degree
MAX_ZETA_SETS = 64  # zeta sets kept, one per exponent, first node, logs and precision
MAX_SYSTEM = 2048  # rows or nodes of one linear system of weights
MAX_HEAD_TERMS = 1024  # terms of the Taylor series of one head integral, past which tanh-sinh takes it
MAX_HEAD_WORK = 4  # products of full-length series times (terms / (prec + 32))^2 in one head; tanh-sinh is faster past it
MAX_EM_TERMS = 4096  # Bernoulli terms of one Euler-Maclaurin tail; 616 digits take about 720
MAX_TAYLOR_TERMS = 1024  # Taylor coefficients of one product of far factors; a folded range end takes 40
ZETAS = VALUES

_LOCK = threading.Lock()
_NODES = {}  # (rule, degrees, prec): Nodes, built under _LOCK and never changed after
_ZETAS = {}  # (alpha, a, logs, P): ZetaSet, stored under _LOCK and never changed after


cdef class Nodes:
    """The nodes x >= 0 and weights per degree of mpmath's TanhSinh.calc_nodes (TANH_SINH) or of Gauss-Legendre with
    3 2^(d - 1) nodes at degree d, as mpmath's GaussLegendre (LEGENDRE), as midpoints rounded to prec + 20."""

    cdef arb_ptr x
    cdef arb_ptr w
    cdef slong count
    cdef slong cap
    cdef slong start[DEGREES + 2]  # degree d holds the nodes start[d] to start[d + 1]
    cdef int degrees

    def __cinit__(self, int rule, int degrees, slong prec):
        self.degrees = degrees
        if rule == LEGENDRE:
            self.legendre(degrees, prec)
        else:
            self.tanh_sinh(degrees, prec)
        self.start[degrees + 1] = self.count

    cdef int legendre(self, int degrees, slong prec) except -1:
        """The roots x >= 0 of P_n, n = 3 2^(d - 1), and their weights from Arb at prec + 40 bits."""
        cdef arb_t x, w
        cdef ulong n, k
        cdef int d
        arb_init(x); arb_init(w)
        try:
            for d in range(1, degrees + 1):
                self.start[d] = self.count
                n = 3 << (d - 1)
                for k in range((n + 1) // 2):
                    arb_hypgeom_legendre_p_ui_root(x, w, n, k, prec + 2 * GUARD)
                    if 2 * k + 1 == n:
                        arb_zero(x)
                    self.push(x, w, prec)
        finally:
            arb_clear(x); arb_clear(w)
        return 0

    cdef int tanh_sinh(self, int degrees, slong prec) except -1:
        """mpmath's TanhSinh.calc_nodes at prec + 40 bits."""
        cdef slong wp = prec + 2 * GUARD, k
        cdef int d
        cdef arb_t pi4, t0, h, a, b, ud, urd, c, ic, co, si, x, tmp, tol
        arb_init(pi4); arb_init(t0); arb_init(h); arb_init(a); arb_init(b); arb_init(ud); arb_init(urd)
        arb_init(c); arb_init(ic); arb_init(co); arb_init(si); arb_init(x); arb_init(tmp); arb_init(tol)
        try:
            arb_one(tol)
            arb_mul_2exp_si(tol, tol, -prec - 10)
            arb_const_pi(pi4, wp)
            arb_mul_2exp_si(pi4, pi4, -2)
            for d in range(1, degrees + 1):
                self.start[d] = self.count
                arb_one(t0)
                arb_mul_2exp_si(t0, t0, -d)
                if d == 1:
                    arb_zero(x)
                    arb_mul_2exp_si(tmp, pi4, 1)
                    self.push(x, tmp, prec)
                    arb_set(h, t0)
                else:
                    arb_mul_2exp_si(h, t0, 1)
                arb_exp(tmp, t0, wp)
                arb_mul(a, pi4, tmp, wp)
                arb_div(b, pi4, tmp, wp)
                arb_exp(ud, h, wp)
                arb_ui_div(urd, 1, ud, wp)
                for k in range(20 * (1 << d) + 1):
                    arb_sub(tmp, a, b, wp)
                    arb_exp(c, tmp, wp)
                    arb_ui_div(ic, 1, c, wp)
                    arb_add(co, c, ic, wp)
                    arb_mul_2exp_si(co, co, -1)
                    arb_sub(si, c, ic, wp)
                    arb_mul_2exp_si(si, si, -1)
                    arb_div(x, si, co, wp)
                    arb_one(tmp)
                    arb_sub(tmp, x, tmp, wp)
                    arb_abs(tmp, tmp)
                    if arf_cmp(arb_midref(tmp), arb_midref(tol)) <= 0:
                        break
                    arb_add(tmp, a, b, wp)
                    arb_mul(ic, co, co, wp)
                    arb_div(tmp, tmp, ic, wp)
                    self.push(x, tmp, prec)
                    arb_mul(a, a, ud, wp)
                    arb_mul(b, b, urd, wp)
        finally:
            arb_clear(pi4); arb_clear(t0); arb_clear(h); arb_clear(a); arb_clear(b); arb_clear(ud); arb_clear(urd)
            arb_clear(c); arb_clear(ic); arb_clear(co); arb_clear(si); arb_clear(x); arb_clear(tmp); arb_clear(tol)
        return 0

    cdef int push(self, const arb_t x, const arb_t w, slong prec) except -1:
        """Appends a node and its weight as midpoints rounded to prec + 20 bits, doubling the arrays when full."""
        cdef slong cap, i
        cdef void *nx
        cdef void *nw
        if self.count == self.cap:
            cap = max(1024, 2 * self.cap)
            nx = flint_realloc(self.x, cap * sizeof(arb_struct)) if self.cap else flint_malloc(cap * sizeof(arb_struct))
            if nx == NULL:
                raise MemoryError
            self.x = <arb_ptr>nx
            nw = flint_realloc(self.w, cap * sizeof(arb_struct)) if self.cap else flint_malloc(cap * sizeof(arb_struct))
            if nw == NULL:
                raise MemoryError
            self.w = <arb_ptr>nw
            for i in range(self.cap, cap):
                arb_init(self.x + i)
                arb_init(self.w + i)
            self.cap = cap
        arb_set(self.x + self.count, x)
        nearest(self.x + self.count, prec + GUARD)
        arb_set(self.w + self.count, w)
        nearest(self.w + self.count, prec + GUARD)
        self.count += 1
        return 0

    def __dealloc__(self):
        if self.cap:
            _arb_vec_clear(self.x, self.cap)
            _arb_vec_clear(self.w, self.cap)


cdef struct Sum:
    slong prec  # the working precision, prec + 20
    int nparts
    arb_ptr d  # the gaps of the far factors; in head the squared lifts
    arb_ptr e  # their exponents; in head half the exponent of a lifted factor
    arb_ptr logunit
    int *logs
    int own  # the power of log x
    int s
    int sgn
    arb_struct a
    arb_struct alpha
    arb_struct origin
    arb_struct q  # 1 / (1 + alpha) of the head
    arb_struct twopi
    arb_ptr lead  # origin^l G(0) of the finite part at alpha = -1
    arb_ptr at  # the points of the factors of head
    int *kind  # their LIFTED, ODD, SINGULAR, POSITIVE and SHAPED flags
    int *shape  # the kind of a shape: 1 'exp', 2 'de', 3 'expm1', 4 'dem1', 5 'qexpm1', 6 'qdem1'
    arb_ptr sh  # its step h
    arb_ptr st  # its t_at
    arb_ptr sc  # its c
    int hit  # 1 + the index of a factor whose point a node of head hit, else 0
    arb_ptr gap  # scratch: the gaps x - at of weight
    int root  # D where each exponent is an integer over D, see set_root; 0 for one exp of the logs
    int *pw  # D times each exponent where root is set, else 0
    int qn, qd, an, ad, qan, qad  # q, alpha and qa as small, or a denominator 0 where they are not small
    bint ownmode  # head's own factor is not trivial
    bint qone  # q is 1
    arb_struct ownlog  # the log of its unit
    arb_struct qa  # q (1 + alpha) - 1
    arb_struct g0  # G(0) of the finite part, rounded to prec
    acb_ptr cz  # scratch of tail: 5 complex
    arb_ptr rz  # scratch of tail: 3 real, then u = origin + s a, 2 u and u^2


ctypedef void (*Integrand)(Sum *, const arb_t, arb_struct *, arb_ptr) noexcept nogil  # x, the node's weight, out


cdef inline void root(arb_t x, int d, slong p) noexcept nogil:
    """x^(1 / d) for x > 0: square roots for d = 2, 4 and 8, else arb_root_ui."""
    if d == 2 or d == 4 or d == 8:
        while d > 1:
            arb_sqrt(x, x, p)
            d >>= 1
    elif d > 1:
        arb_root_ui(x, x, d, p)


cdef inline void raise_into(arb_t top, arb_t bot, const arb_t b, int k, arb_t z, slong p) noexcept nogil:
    """top times b^k for k > 0, bot times b^-k for k < 0; z is scratch."""
    if k == 1:
        arb_mul(top, top, b, p)
    elif k == -1:
        arb_mul(bot, bot, b, p)
    elif k > 0:
        arb_pow_ui(z, b, k, p)
        arb_mul(top, top, z, p)
    elif k < 0:
        arb_pow_ui(z, b, -k, p)
        arb_mul(bot, bot, z, p)


cdef inline void settle(Sum *S, arb_t g, const arb_t L, const arb_t top, const arb_t bot, slong p) noexcept nogil:
    """g = (top / bot)^(1 / S.root), or exp(L) where S.root is 0."""
    if S.root:
        arb_div(g, top, bot, p)
        root(g, S.root, p)
    else:
        arb_exp(g, L, p)


cdef inline void rational_power(arb_t out, const arb_t x, int n, int d, slong p) noexcept nogil:
    """x^(n / d) for x > 0 by a power and a root."""
    if n >= 0:
        arb_pow_ui(out, x, n, p)
    else:
        arb_pow_ui(out, x, -n, p)
        arb_inv(out, out, p)
    root(out, d, p)


cdef void far(Sum *S, const arb_t x, arb_t g) noexcept nogil:
    """G(x) = sgn prod_j (x + d_j)^e_j (log(x + d_j) - log unit_j)^logs_j for real x >= 0, by one root or one exp."""
    cdef arb_t z, L, P, top, bot, t
    cdef slong p = S.prec
    cdef int j
    arb_init(z); arb_init(L); arb_init(P); arb_init(top); arb_init(bot); arb_init(t)
    arb_zero(L)
    arb_one(P); arb_one(top); arb_one(bot)
    for j in range(S.nparts):
        arb_add(z, x, S.d + j, p)
        if S.root:
            raise_into(top, bot, z, S.pw[j], t, p)
            if not S.logs[j]:
                continue
        arb_log(z, z, p)
        if not S.root:
            arb_addmul(L, z, S.e + j, p)
        if S.logs[j]:
            arb_sub(z, z, S.logunit + j, p)
            arb_pow_ui(z, z, S.logs[j], p)
            arb_mul(P, P, z, p)
    settle(S, g, L, top, bot, p)
    arb_mul(g, g, P, p)
    if S.sgn < 0:
        arb_neg(g, g)
    arb_clear(z); arb_clear(L); arb_clear(P); arb_clear(top); arb_clear(bot); arb_clear(t)


cdef void powers(Sum *S, const arb_t y, const arb_t x, arb_struct *w, arb_ptr out) noexcept nogil:
    """out[l] = y w (origin + s x)^l, w NULL for 1."""
    cdef arb_t z
    cdef int l
    arb_init(z)
    arb_mul_si(z, x, S.s, S.prec)
    arb_add(z, z, &S.origin, S.prec)
    if w != NULL:
        arb_mul(out, y, w, S.prec)
    else:
        arb_set(out, y)
    for l in range(1, COUNT):
        arb_mul(out + l, out + l - 1, z, S.prec)
    arb_clear(z)


cdef void tail(Sum *S, const arb_t t, arb_struct *w, arb_ptr out) noexcept nogil:
    """w Im of (origin + s x)^l x^alpha (log x)^own G(x) / expm1(2 pi t) at x = a + i t, with one complex exp."""
    cdef acb_ptr x = S.cz
    cdef acb_ptr L = S.cz + 1
    cdef acb_ptr P = S.cz + 2
    cdef acb_ptr z = S.cz + 3
    cdef acb_ptr lz = S.cz + 4
    cdef arb_ptr r = S.rz
    cdef arb_ptr q = S.rz + 1
    cdef arb_ptr n2 = S.rz + 2
    cdef slong p = S.prec
    cdef int j, l
    cdef bint more = False
    acb_set_arb_arb(x, &S.a, t)
    if S.own or not arb_is_zero(&S.alpha):
        acb_log(lz, x, p)
        acb_mul_arb(L, lz, &S.alpha, p)
        if S.own:
            acb_pow_ui(P, lz, S.own, p)
            more = True
    else:
        acb_zero(L)
    for j in range(S.nparts):
        acb_add_arb(z, x, S.d + j, p)
        acb_log(lz, z, p)
        acb_addmul_arb(L, lz, S.e + j, p)
        if S.logs[j]:
            acb_sub_arb(lz, lz, S.logunit + j, p)
            acb_pow_ui(lz, lz, S.logs[j], p)
            if more:
                acb_mul(P, P, lz, p)
            else:
                acb_set(P, lz)
                more = True
    arb_mul(r, &S.twopi, t, p)
    arb_get_mid_arb(r, r)
    arb_sub(acb_realref(L), acb_realref(L), r, p)
    acb_exp(L, L, p)
    if more:
        acb_mul(L, L, P, p)
    arb_neg(r, r)
    arb_expm1(q, r, p)
    if w != NULL:
        arb_div(q, w, q, p)
    else:
        arb_inv(q, q, p)
    if S.sgn > 0:
        arb_neg(q, q)
    acb_mul_arb(L, L, q, p)
    arb_set(out, acb_imagref(L))
    arb_mul_si(r, t, S.s, p)
    arb_mul(out + 1, acb_realref(L), r, p)
    arb_addmul(out + 1, acb_imagref(L), S.rz + 3, p)
    arb_mul(n2, t, t, p)
    arb_add(n2, n2, S.rz + 5, p)
    for l in range(2, COUNT):
        arb_mul(out + l, out + l - 1, S.rz + 4, p)
        arb_submul(out + l, out + l - 2, n2, p)


cdef void far_tail(Sum *S, const arb_t u, arb_struct *w, arb_ptr out) noexcept nogil:
    """64 / u^2 times the tail at t = 64 / u."""
    cdef arb_t t, f
    arb_init(t); arb_init(f)
    arb_set_si(t, TOP)
    arb_div(t, t, u, S.prec)
    arb_get_mid_arb(t, t)
    arb_set_si(f, TOP)
    arb_div(f, f, u, S.prec)
    arb_div(f, f, u, S.prec)
    if w != NULL:
        arb_mul(f, f, w, S.prec)
    tail(S, t, f, out)
    arb_clear(t); arb_clear(f)


cdef void head_power(Sum *S, const arb_t v, arb_struct *w, arb_ptr out) noexcept nogil:
    """(origin + s X)^l q (q log v)^own G(X) at X = v^q, the head for alpha > -1."""
    cdef arb_t lv, X, y, z
    cdef slong p = S.prec
    arb_init(lv); arb_init(X); arb_init(y); arb_init(z)
    if S.qd:
        rational_power(X, v, S.qn, S.qd, p)
        if S.own:
            arb_log(lv, X, p)
    else:
        arb_log(lv, v, p)
        arb_mul(lv, lv, &S.q, p)
        arb_exp(X, lv, p)
    far(S, X, y)
    arb_mul(y, y, &S.q, p)
    if S.own:
        arb_pow_ui(z, lv, S.own, p)
        arb_mul(y, y, z, p)
    powers(S, y, X, w, out)
    arb_clear(lv); arb_clear(X); arb_clear(y); arb_clear(z)


cdef void head_finite(Sum *S, const arb_t x, arb_struct *w, arb_ptr out) noexcept nogil:
    """w (log x)^own ((origin + s x)^l G(x) - lead[l]) / x, the finite part of the head at alpha = -1."""
    cdef arb_t y, lg
    cdef slong p = S.prec
    cdef int l
    arb_init(y); arb_init(lg)
    far(S, x, y)
    powers(S, y, x, NULL, out)
    if S.own:
        arb_log(lg, x, p)
        arb_pow_ui(lg, lg, S.own, p)
        arb_div(lg, lg, x, p)
    else:
        arb_inv(lg, x, p)
    if w != NULL:
        arb_mul(lg, lg, w, p)
    for l in range(COUNT):
        arb_sub(out + l, out + l, S.lead + l, p)
        arb_mul(out + l, out + l, lg, p)
    arb_clear(y); arb_clear(lg)


cdef bint weight(Sum *S, const arb_t x, arb_t g) noexcept nogil:
    """sgn routes.value of head's factors at a real x, in one exp; False where x hits a singular point, which S.hit
    names."""
    cdef int j
    for j in range(S.nparts):
        arb_sub(S.gap + j, x, S.at + j, S.prec)
        arb_get_mid_arb(S.gap + j, S.gap + j)
    return gap_weight(S, S.gap, g)


cdef void minus_g(arb_t out, const arb_t d, int kind, const arb_t h, const arb_t tat, const arb_t c,
                  slong p) noexcept nogil:
    """-g(d) of a shape: -h d for kind 1, e^-t + c - t at t = t_at + h d for kind 2."""
    cdef arb_t m
    arb_mul(out, h, d, p)
    if kind == 2:
        arb_init(m)
        arb_add(out, out, tat, p)
        arb_neg(m, out)
        arb_exp(m, m, p)
        arb_sub(out, out, m, p)
        arb_sub(out, out, c, p)
        arb_clear(m)
    arb_neg(out, out)


cdef void shape_z(arb_t z, const arb_t d, int kind, const arb_t h, const arb_t tat, const arb_t c,
                  slong p) noexcept nogil:
    """z = 1 + e^-g(d) of a shape, whose weight is z^(alpha / 2)."""
    minus_g(z, d, kind, h, tat, c, p)
    arb_exp(z, z, p)
    arb_add_ui(z, z, 1, p)


cdef void axis_g(arb_t g, arb_t q, const arb_t d, int kind, const arb_t h, const arb_t tat, slong p) noexcept nogil:
    """g of an axis shape at d: h d, or h d - E expm1(-h d) with E = e^-t_at, and then q = E e^-(h d) (M9e)."""
    cdef arb_t m, E
    arb_mul(g, h, d, p)
    if kind == 4 or kind == 6:
        arb_init(m); arb_init(E)
        arb_neg(m, g)
        arb_sub(q, m, tat, p)
        arb_exp(q, q, p)
        arb_expm1(m, m, p)
        arb_neg(E, tat)
        arb_exp(E, E, p)
        arb_submul(g, E, m, p)
        arb_clear(m); arb_clear(E)


cdef void axis_log(arb_t out, const arb_t d, int kind, const arb_t h, const arb_t tat, const arb_t e,
                   slong p) noexcept nogil:
    """log W(d) of an axis shape, g + log J + e (log |expm1(g)| - log |g'(0)|), as routes.axis_size; a q kind takes
    g'(0) d there and is 0 at d = 0 (M9e)."""
    cdef arb_t g, q, z, s
    if kind >= 5 and arb_is_zero(d):
        arb_zero(out)
        return
    arb_init(g); arb_init(q); arb_init(z); arb_init(s)
    axis_g(g, q, d, kind, h, tat, p)
    arb_expm1(z, g, p)
    arb_abs(z, z)
    arb_log(z, z, p)
    arb_abs(s, h)
    if kind == 4 or kind == 6:  # g'(0) = h (1 + E) and J = (1 + q) / (1 + E)
        arb_neg(out, tat)
        arb_exp(out, out, p)
        arb_add_ui(out, out, 1, p)
        arb_mul(s, s, out, p)
        arb_add_ui(q, q, 1, p)
        arb_div(q, q, out, p)
        arb_log(q, q, p)
        arb_add(g, g, q, p)
    if kind >= 5:
        arb_mul(s, s, d, p)
        arb_abs(s, s)
    arb_log(s, s, p)
    arb_sub(z, z, s, p)
    arb_mul(z, z, e, p)
    arb_add(out, g, z, p)
    arb_clear(g); arb_clear(q); arb_clear(z); arb_clear(s)


cdef void axis_expansion(arb_ptr b, arb_t t, slong n, const arb_t d, const arb_t e, int kind, const arb_t h,
                         const arb_t tat, slong p) noexcept nogil:
    """shaped_expansion of an axis shape, as routes.axis_expansion: the series of g and of e^g, expm1(g)^e by
    Arb's power series, times e^g, J on 'dem1' kinds, and (1 + x / d)^-e on a q kind away from 0 (M9e)."""
    cdef bint dem = kind == 4 or kind == 6, zero = kind >= 5 and arb_is_zero(d)
    cdef slong r, glen = n + 1 if dem else 2
    cdef arb_ptr G = _arb_vec_init(n + 1)
    cdef arb_ptr B = _arb_vec_init(n + 1)
    cdef arb_ptr Z = _arb_vec_init(n)
    cdef arb_ptr T = _arb_vec_init(n)
    cdef arb_t q, a, m
    arb_init(q); arb_init(a); arb_init(m)
    axis_g(G, q, d, kind, h, tat, p)
    arb_set(G + 1, h)
    if dem:  # g_r = -q (-h)^r / r! past the constant, plus h at r = 1
        arb_neg(a, q)
        for r in range(1, n + 1):
            arb_mul(a, a, h, p)
            arb_neg(a, a)
            arb_div_ui(a, a, r, p)
            if r == 1:
                arb_add(G + 1, G + 1, a, p)
            else:
                arb_set(G + r, a)
    _arb_poly_exp_series(B, G, glen, n + 1, p)
    if zero:  # expm1(g) / x, as g(0) = 0
        _arb_vec_set(Z, B + 1, n)
    else:
        _arb_vec_set(Z, B, n)
        arb_expm1(Z, G, p)
    arb_inv(m, Z, p)
    _arb_vec_scalar_mul(Z, Z, n, m, p)
    _arb_poly_pow_arb_series(b, Z, n, e, n, p)
    arb_inv(m, B, p)
    _arb_vec_scalar_mul(Z, B, n, m, p)
    _arb_poly_mullow(T, b, n, Z, n, n, p)
    _arb_vec_set(b, T, n)
    if dem:  # J(d + x) / J(d) = 1 + q / (1 + q) (e^(-h x) - 1)
        arb_one(Z)
        arb_add_ui(m, q, 1, p)
        arb_div(a, q, m, p)
        for r in range(1, n):
            arb_mul(a, a, h, p)
            arb_neg(a, a)
            arb_div_ui(a, a, r, p)
            arb_set(Z + r, a)
        _arb_poly_mullow(T, b, n, Z, n, n, p)
        _arb_vec_set(b, T, n)
    if kind >= 5 and not zero and n > 1:
        arb_one(G)
        arb_inv(G + 1, d, p)
        arb_neg(a, e)
        _arb_poly_pow_arb_series(Z, G, 2, a, n, p)
        _arb_poly_mullow(T, b, n, Z, n, n, p)
        _arb_vec_set(b, T, n)
    axis_log(t, d, kind, h, tat, e, p)
    arb_div(t, t, e, p)
    _arb_vec_clear(G, n + 1); _arb_vec_clear(B, n + 1); _arb_vec_clear(Z, n); _arb_vec_clear(T, n)
    arb_clear(q); arb_clear(a); arb_clear(m)


cdef void shaped_expansion(arb_ptr b, arb_ptr G, arb_ptr E, arb_t t, slong n, const arb_t d, const arb_t e, int kind,
                           const arb_t h, const arb_t tat, const arb_t c, slong p) noexcept nogil:
    """The Taylor coefficients in x of W(d + x) / W(d), W = (1 + e^-g)^(e / 2), to n terms, as routes.shape_expansion,
    and t with e t = log W(d); G and E are scratch of n terms. Axis kinds take axis_expansion."""
    cdef slong r, glen = 2 if kind == 1 else n
    cdef arb_t m, a
    if kind >= 3:
        axis_expansion(b, t, n, d, e, kind, h, tat, p)
        return
    arb_init(m); arb_init(a)
    minus_g(G, d, kind, h, tat, c, p)
    if n > 1:
        arb_neg(G + 1, h)
    if kind == 2:  # -g = e^-t + c - t: m = e^-t0 gives -g_1 = -h (1 + m), -g_r = m (-h)^r / r! for r > 1
        arb_mul(m, h, d, p)
        arb_add(m, m, tat, p)
        arb_neg(m, m)
        arb_exp(m, m, p)
        if n > 1:
            arb_mul(a, m, h, p)
            arb_sub(G + 1, G + 1, a, p)
        arb_set(a, m)
        for r in range(1, n):
            arb_mul(a, a, h, p)
            arb_neg(a, a)
            arb_div_ui(a, a, r, p)
            if r > 1:
                arb_set(G + r, a)
    _arb_poly_exp_series(E, G, min(glen, n), n, p)
    arb_add_ui(E, E, 1, p)
    arb_log(t, E, p)
    arb_mul_2exp_si(t, t, -1)
    arb_mul_2exp_si(a, e, -1)
    _arb_poly_pow_arb_series(b, E, n, a, n, p)
    arb_inv(m, b, p)
    _arb_vec_scalar_mul(b, b, n, m, p)
    arb_clear(m); arb_clear(a)


cdef void far_expansion(arb_ptr b, arb_ptr L, arb_ptr rev, arb_ptr out, arb_t t, slong n, const arb_t d,
                        const arb_t lift, const arb_t e, arb_t logdu, const arb_t unit, int logs, int kind,
                        const arb_t h, const arb_t tat, const arb_t c, slong p) noexcept nogil:
    """The Taylor coefficients in x of a far factor at d + x over its value at d, to n terms, and t with e t the log
    of that value: a shape of kind 1 or 2, lifted, or on the axis, where logdu holds d / unit and turns into its log."""
    if kind:
        shaped_expansion(b, L, rev, t, n, d, e, kind, h, tat, c, p)
    elif arb_is_zero(lift):
        arb_log(logdu, logdu, p)
        expansion(b, L, rev, out, n, d, e, logdu, logs, p)
        arb_log(t, d, p)
    else:
        lifted_expansion(b, L, rev, out, n, d, lift, e, unit, logs, p)
        arb_hypot(t, d, lift, p)
        arb_log(t, t, p)


cdef bint gap_weight(Sum *S, arb_ptr gaps, arb_t g) noexcept nogil:
    """weight from the gaps x - at of the factors, which it spends."""
    cdef arb_struct *d
    cdef arb_t z, L, P, top, bot, t
    cdef slong p = S.prec
    cdef int j, k
    cdef bint neg = S.sgn < 0, ok = True
    arb_init(z); arb_init(L); arb_init(P); arb_init(top); arb_init(bot); arb_init(t)
    arb_zero(L)
    arb_one(P); arb_one(top); arb_one(bot)
    for j in range(S.nparts):
        k = S.kind[j]
        d = gaps + j
        if k & SHAPED and not k & LIFTED:  # an axis shape adds log W to L
            if k & SINGULAR and arf_is_zero(arb_midref(d)):
                S.hit = j + 1
                ok = False
                arb_zero(P)
                break
            if k & ODD and arf_sgn(arb_midref(d)) < 0:
                neg = not neg
            axis_log(z, d, S.shape[j], S.sh + j, S.st + j, S.e + j, p)
            arb_add(L, L, z, p)
            continue
        if k & LIFTED:
            if k & SHAPED:
                shape_z(z, d, S.shape[j], S.sh + j, S.st + j, S.sc + j, p)
            else:
                arb_mul(z, d, d, p)
                arb_add(z, z, S.d + j, p)
            if S.root:
                raise_into(top, bot, z, S.pw[j], t, p)
                if not S.logs[j]:
                    continue
            arb_log(z, z, p)
            if not S.root:
                arb_addmul(L, z, S.e + j, p)
            if S.logs[j]:
                arb_mul_2exp_si(z, z, -1)
                arb_sub(z, z, S.logunit + j, p)
                arb_pow_ui(z, z, S.logs[j], p)
                arb_mul(P, P, z, p)
            continue
        if arf_is_zero(arb_midref(d)):
            if k & SINGULAR:
                S.hit = j + 1
                ok = False
                arb_zero(P)
                break
            if k & POSITIVE:
                arb_zero(P)
                break
            continue
        if arf_sgn(arb_midref(d)) < 0:
            arb_neg(d, d)
            if k & ODD:
                neg = not neg
        if S.root:
            raise_into(top, bot, d, S.pw[j], t, p)
            if not S.logs[j]:
                continue
        arb_log(z, d, p)
        if not S.root:
            arb_addmul(L, z, S.e + j, p)
        if S.logs[j]:
            arb_sub(z, z, S.logunit + j, p)
            arb_pow_ui(z, z, S.logs[j], p)
            arb_mul(P, P, z, p)
    settle(S, g, L, top, bot, p)
    arb_mul(g, g, P, p)
    if neg:
        arb_neg(g, g)
    arb_clear(z); arb_clear(L); arb_clear(P); arb_clear(top); arb_clear(bot); arb_clear(t)
    return ok


cdef void own_log(Sum *S, const arb_t lx, arb_t y) noexcept nogil:
    """y times (lx - log unit)^logs of head's own factor."""
    cdef arb_t z
    if S.own:
        arb_init(z)
        arb_sub(z, lx, &S.ownlog, S.prec)
        arb_pow_ui(z, z, S.own, S.prec)
        arb_mul(y, y, z, S.prec)
        arb_clear(z)


cdef void whole(Sum *S, const arb_t x, arb_struct *w, arb_ptr out) noexcept nogil:
    """x^l G(x), times x^alpha (log x - log unit)^logs where head's own factor is not trivial."""
    cdef arb_t y, lx, z
    cdef slong p = S.prec
    arb_init(y); arb_init(lx); arb_init(z)
    weight(S, x, y)
    if S.ownmode and S.ad:
        if S.own:
            arb_log(lx, x, p)
            own_log(S, lx, y)
        rational_power(z, x, S.an, S.ad, p)
        arb_mul(y, y, z, p)
    elif S.ownmode:
        arb_log(lx, x, p)
        own_log(S, lx, y)
        arb_mul(z, lx, &S.alpha, p)
        arb_exp(z, z, p)
        arb_mul(y, y, z, p)
    powers(S, y, x, w, out)
    arb_clear(y); arb_clear(lx); arb_clear(z)


cdef void near_power(Sum *S, const arb_t v, arb_struct *w, arb_ptr out) noexcept nogil:
    """X^l q v^qa G(X) (q log v - log unit)^logs at X = v^q: head's own factor near 0 for alpha > -1."""
    cdef arb_t lv, X, y, z
    cdef slong p = S.prec
    arb_init(lv); arb_init(X); arb_init(y); arb_init(z)
    if S.qd and S.qad:
        rational_power(X, v, S.qn, S.qd, p)
        if S.own:
            arb_log(lv, X, p)
        weight(S, X, y)
        if not S.qone:
            arb_mul(y, y, &S.q, p)
        if S.qan:
            rational_power(z, v, S.qan, S.qad, p)
            arb_mul(y, y, z, p)
        own_log(S, lv, y)
        powers(S, y, X, w, out)
        arb_clear(lv); arb_clear(X); arb_clear(y); arb_clear(z)
        return
    arb_log(lv, v, p)
    if S.qone:
        arb_set(X, v)
    else:
        arb_mul(lv, lv, &S.q, p)
        arb_exp(X, lv, p)
    weight(S, X, y)
    if not S.qone:
        arb_mul(y, y, &S.q, p)
    if not arb_is_zero(&S.qa):  # only where q is 1, so lv is log v
        arb_mul(z, lv, &S.qa, p)
        arb_exp(z, z, p)
        arb_mul(y, y, z, p)
    own_log(S, lv, y)
    powers(S, y, X, w, out)
    arb_clear(lv); arb_clear(X); arb_clear(y); arb_clear(z)


cdef void near_finite(Sum *S, const arb_t x, arb_struct *w, arb_ptr out) noexcept nogil:
    """w (log x - log unit)^logs (G(x) - g0) / x, then w x^l (log x - log unit)^logs G(x): head's own 1 / x near 0."""
    cdef arb_t y, lg, z
    cdef slong p = S.prec
    cdef int l
    arb_init(y); arb_init(lg); arb_init(z)
    weight(S, x, y)
    arb_one(lg)
    if S.own:
        arb_log(z, x, p)
        own_log(S, z, lg)
    if w != NULL:
        arb_mul(lg, lg, w, p)
    arb_sub(z, y, &S.g0, p)
    arb_mul(z, z, lg, p)
    arb_div(out, z, x, p)
    arb_mul(y, y, lg, p)
    for l in range(1, COUNT):
        arb_set(out + l, y)
        arb_mul(y, y, x, p)
    arb_clear(y); arb_clear(lg); arb_clear(z)


cdef bint converged(const arb_t r1, const arb_t r2, const arb_t r3, const arb_t size, slong p) noexcept nogil:
    """routes.converged with eps = 2^(1 - p): mpmath's estimate from the last three degrees, relative to size."""
    cdef arb_t d1, d2, tmp
    cdef double e1, e2
    cdef bint ok
    arb_init(d1); arb_init(d2); arb_init(tmp)
    arb_sub(d1, r1, r2, p)
    arb_abs(d1, d1)
    arb_sub(d2, r1, r3, p)
    arb_abs(d2, d2)
    arb_mul_2exp_si(tmp, size, 1 - p)
    if arf_cmp(arb_midref(d1), arb_midref(tmp)) <= 0:
        ok = True
    elif arf_is_zero(arb_midref(d2)) or arf_is_zero(arb_midref(size)):
        ok = False
    else:
        e1 = decimal(d1, size, p)
        e2 = decimal(d2, size, p)
        ok = min(0.0, max(e1 * e1 / e2, 2 * e1)) <= (1 - p) * log10(2.0)
    arb_clear(d1); arb_clear(d2); arb_clear(tmp)
    return ok


cdef double decimal(const arb_t x, const arb_t size, slong p) noexcept nogil:
    """log10(x / size) of the midpoints, taken in Arb, as a double.

    A ball of x would hold 0 once the change of a degree sinks into its radius, and its log is NaN.
    """
    cdef arb_t y, ten
    cdef double out
    arb_init(y); arb_init(ten)
    arb_get_mid_arb(y, x)
    arb_get_mid_arb(ten, size)
    arb_div(y, y, ten, p)
    arb_log(y, y, p)
    arb_log_ui(ten, 10, p)
    arb_div(y, y, ten, p)
    out = arf_get_d(arb_midref(y), ARF_RND_NEAR)
    arb_clear(y); arb_clear(ten)
    return out


cdef struct Rule:
    arb_ptr x
    arb_ptr w
    slong *start
    int degrees


cdef void ts_interval(
    Sum *S, Integrand f, Rule *rule, const arb_t lo, const arb_t hi, arb_ptr out, arb_ptr cum
) noexcept nogil:
    """routes.quad's tanh-sinh on [lo, hi] at p = prec + 20 into out; with cum, adds the mass of its last degree there."""
    cdef slong p = S.prec, j
    cdef int k, degree, last = 0
    cdef bint ok
    cdef arb_ptr raw = _arb_vec_init(COUNT)
    cdef mag_ptr mass = _mag_vec_init(COUNT)
    cdef arb_ptr y = _arb_vec_init(COUNT)
    cdef arb_ptr res = _arb_vec_init(COUNT * rule.degrees)
    cdef arb_t half, mid, at, step, tmp
    arb_init(half); arb_init(mid); arb_init(at); arb_init(step); arb_init(tmp)
    arb_sub(half, hi, lo, p)
    arb_mul_2exp_si(half, half, -1)
    arb_add(mid, hi, lo, p)
    arb_mul_2exp_si(mid, mid, -1)
    for degree in range(1, rule.degrees + 1):
        for j in range(rule.start[degree], rule.start[degree + 1]):
            arb_mul(at, half, rule.x + j, p)
            arb_add(at, mid, at, p)
            arb_get_mid_arb(at, at)
            f(S, at, rule.w + j, y)
            gather(raw, mass, y, p)
            if not arb_is_zero(rule.x + j):
                arb_mul(at, half, rule.x + j, p)
                arb_sub(at, mid, at, p)
                arb_get_mid_arb(at, at)
                f(S, at, rule.w + j, y)
                gather(raw, mass, y, p)
        arb_mul_2exp_si(step, half, -degree)
        last = degree - 1
        for k in range(COUNT):
            arb_mul(res + COUNT * last + k, step, raw + k, p)
        if degree > 2:
            ok = True
            for k in range(COUNT):
                mass_arb(tmp, step, mass + k, p)
                if not converged(
                    res + COUNT * last + k, res + COUNT * (last - 1) + k, res + COUNT * (last - 2) + k, tmp, p
                ):
                    ok = False
                    break
            if ok:
                break
    for k in range(COUNT):
        arb_set(out + k, res + COUNT * last + k)
        if cum != NULL:
            mass_arb(tmp, step, mass + k, p)
            arb_add(cum + k, cum + k, tmp, p)
    _arb_vec_clear(raw, COUNT); _mag_vec_clear(mass, COUNT); _arb_vec_clear(y, COUNT)
    _arb_vec_clear(res, COUNT * rule.degrees)
    arb_clear(half); arb_clear(mid); arb_clear(at); arb_clear(step); arb_clear(tmp)


cdef void quad(Sum *S, Integrand f, Rule *rule, arb_ptr points, int npoints, slong prec, arb_ptr total) noexcept nogil:
    """routes.quad: tanh-sinh on each interval between points, at p = prec + 20, the sum rounded to prec."""
    cdef int i, k
    cdef arb_ptr part = _arb_vec_init(COUNT)
    for k in range(COUNT):
        arb_zero(total + k)
    for i in range(npoints - 1):
        ts_interval(S, f, rule, points + i, points + i + 1, part, NULL)
        for k in range(COUNT):
            arb_add(total + k, total + k, part + k, S.prec)
    for k in range(COUNT):
        nearest(total + k, prec)
    _arb_vec_clear(part, COUNT)


cdef void gauss(
    Sum *S, Integrand f, Rule *gl, Rule *ts, arb_ptr points, int npoints, slong prec, arb_ptr total, arb_ptr cum
) noexcept nogil:
    """quad with Gauss-Legendre: each interval takes degrees of gl until converged holds for every moment against cum
    plus its own mass, which cum then takes, or else the tanh-sinh of ts; the sum rounded to prec."""
    cdef slong p = S.prec, j
    cdef int i, k, degree, last = 0
    cdef bint ok
    cdef arb_ptr raw = _arb_vec_init(COUNT)
    cdef mag_ptr mass = _mag_vec_init(COUNT)
    cdef arb_ptr y = _arb_vec_init(COUNT)
    cdef arb_ptr own = _arb_vec_init(COUNT)
    cdef arb_ptr res = _arb_vec_init(3 * COUNT)  # the last three degrees, degree d at (d - 1) % 3
    cdef arb_t half, mid, at, tmp
    arb_init(half); arb_init(mid); arb_init(at); arb_init(tmp)
    for k in range(COUNT):
        arb_zero(total + k)
    for i in range(npoints - 1):
        arb_sub(half, points + i + 1, points + i, p)
        arb_mul_2exp_si(half, half, -1)
        arb_add(mid, points + i + 1, points + i, p)
        arb_mul_2exp_si(mid, mid, -1)
        ok = False
        for degree in range(1, gl.degrees + 1):
            for k in range(COUNT):
                arb_zero(raw + k)
                mag_zero(mass + k)
            for j in range(gl.start[degree], gl.start[degree + 1]):
                arb_mul(at, half, gl.x + j, p)
                arb_add(at, mid, at, p)
                arb_get_mid_arb(at, at)
                f(S, at, gl.w + j, y)
                gather(raw, mass, y, p)
                if not arb_is_zero(gl.x + j):
                    arb_mul(at, half, gl.x + j, p)
                    arb_sub(at, mid, at, p)
                    arb_get_mid_arb(at, at)
                    f(S, at, gl.w + j, y)
                    gather(raw, mass, y, p)
            last = (degree - 1) % 3
            for k in range(COUNT):
                arb_mul(res + COUNT * last + k, half, raw + k, p)
                mass_arb(own + k, half, mass + k, p)
            if degree > 2:
                ok = True
                for k in range(COUNT):
                    arb_add(tmp, cum + k, own + k, p)
                    if not converged(
                        res + COUNT * last + k,
                        res + COUNT * ((degree - 2) % 3) + k,
                        res + COUNT * ((degree - 3) % 3) + k,
                        tmp,
                        p,
                    ):
                        ok = False
                        break
                if ok:
                    break
        if ok:
            for k in range(COUNT):
                arb_add(total + k, total + k, res + COUNT * last + k, p)
                arb_add(cum + k, cum + k, own + k, p)
        else:
            ts_interval(S, f, ts, points + i, points + i + 1, own, cum)
            for k in range(COUNT):
                arb_add(total + k, total + k, own + k, p)
    for k in range(COUNT):
        nearest(total + k, prec)
    _arb_vec_clear(raw, COUNT); _mag_vec_clear(mass, COUNT); _arb_vec_clear(y, COUNT); _arb_vec_clear(own, COUNT)
    _arb_vec_clear(res, 3 * COUNT)
    arb_clear(half); arb_clear(mid); arb_clear(at); arb_clear(tmp)


cdef inline void gather(arb_ptr raw, mag_ptr mass, arb_ptr y, slong p) noexcept nogil:
    """raw[l] += y[l] and mass[l] += |y[l]|, y already weighted by the node."""
    cdef int k
    cdef mag_t m
    mag_init(m)
    for k in range(COUNT):
        arb_add(raw + k, raw + k, y + k, p)
        arb_get_mag(m, y + k)
        mag_add(mass + k, mass + k, m)
    mag_clear(m)


cdef inline void mass_arb(arb_t out, const arb_t h, mag_ptr m, slong p) noexcept nogil:
    """out = h m."""
    arb_zero(out)
    arf_set_mag(arb_midref(out), m)
    arb_mul(out, out, h, p)


cdef inline void nearest(arb_t x, slong prec) noexcept nogil:
    """The midpoint of x rounded to nearest at prec bits, as mpmath rounds; Arb's own rounding truncates."""
    arb_get_mid_arb(x, x)
    arf_set_round(arb_midref(x), arb_midref(x), prec, ARF_RND_NEAR)


cdef inline void store(arb_t out, const arb_t v, slong prec) noexcept nogil:
    """v rounded to nearest at prec bits, or 0 where its ball holds 0, as mpmath gives exact zeros."""
    if arb_contains_zero(v):
        arb_zero(out)
    else:
        arb_set(out, v)
        nearest(out, prec)


cdef void exact(arb_t out, x, slong prec) except *:
    """A Fraction as the quotient of its numerator and denominator at prec bits."""
    cdef fmpz_t num, den
    fmpz_init(num); fmpz_init(den)
    fmpz_set_str(num, str(x.numerator).encode(), 10)
    fmpz_set_str(den, str(x.denominator).encode(), 10)
    arb_fmpz_div_fmpz(out, num, den, prec)
    fmpz_clear(num); fmpz_clear(den)


cdef object pair(const arb_t x):
    """The midpoint of x as (mantissa, exponent)."""
    if not arf_is_finite(arb_midref(x)):
        raise ArithmeticError("a value of the moments is not finite")
    return arf_pair(arb_midref(x))


cdef object arf_pair(const arf_t x):
    """x as (mantissa, exponent)."""
    cdef fmpz_t man, exp
    cdef char *sm
    cdef char *se
    fmpz_init(man); fmpz_init(exp)
    arf_get_fmpz_2exp(man, exp, x)
    sm = fmpz_get_str(NULL, 16, man)
    se = fmpz_get_str(NULL, 10, exp)
    out = (int(sm.decode(), 16), int(se.decode()))
    flint_free(sm); flint_free(se)
    fmpz_clear(man); fmpz_clear(exp)
    return out


cdef Nodes node_set(int rule, int degrees, slong prec):
    """The node set of (rule, degrees, prec), built once; past MAX_NODE_SETS the oldest goes."""
    key = (rule, degrees, prec)
    with _LOCK:
        nodes = _NODES.get(key)
        if nodes is None:
            nodes = Nodes(rule, degrees, prec)
            if len(_NODES) >= MAX_NODE_SETS:
                del _NODES[next(iter(_NODES))]
            _NODES[key] = nodes
    return nodes


cdef tuple checked(parts, a, alpha, logs, origin, s, sgn, prec, degrees, legendre):
    """The inputs as Fractions and ints, or ValueError where they leave the rule."""
    parts = [(Fraction(d), Fraction(e), int(lg), Fraction(unit)) for d, e, lg, unit in parts]
    a, alpha, origin = Fraction(a), Fraction(alpha), Fraction(origin)
    if not 2 <= prec <= MAX_PREC:
        raise ValueError(f"precision {prec} bits outside 2 to {MAX_PREC}")
    if not 1 <= degrees <= MAX_DEGREES:
        raise ValueError(f"{degrees} tanh-sinh degrees outside 1 to {MAX_DEGREES}")
    if not 0 <= legendre <= MAX_LEGENDRE:
        raise ValueError(f"{legendre} Gauss-Legendre degrees outside 0 to {MAX_LEGENDRE}")
    if len(parts) > MAX_PARTS:
        raise ValueError(f"{len(parts)} far factors, past MAX_PARTS = {MAX_PARTS}")
    if not all(0 <= lg <= MAX_LOGS for lg in (logs, *(part[2] for part in parts))):
        raise ValueError(f"a power of a log outside 0 to {MAX_LOGS}")
    if s not in {1, -1} or sgn not in {1, -1}:
        raise ValueError(f"s = {s} and sgn = {sgn} must be 1 or -1")
    if alpha < -1 or a <= 0:
        raise ValueError(f"the sum of x^{alpha} from {a} needs alpha >= -1 and a > 0")
    if any(d <= 0 or unit <= 0 for d, _, _, unit in parts):
        raise ValueError("a far factor needs d > 0 and unit > 0")
    return parts, a, alpha, int(logs), origin, int(s), int(sgn), int(prec), int(degrees), int(legendre)


def abel_plana(parts, a, alpha, logs, origin, s, sgn, prec, degrees, legendre):
    """reg[sum_{i >= 0} F(a + i) - int_0^inf F], m < 20, as routes.abel_plana, as (mantissa, exponent) pairs.

    F = x^alpha (log x)^logs G(x) (origin + s x)^m, G the far factors (d, e, logs, unit) times sgn.
    """
    parts, a, alpha, logs, origin, s, sgn, prec, degrees, legendre = checked(
        parts, a, alpha, logs, origin, s, sgn, prec, degrees, legendre
    )
    cdef Nodes nodes = node_set(TANH_SINH, degrees, -(-prec // ROOT_BITS) * ROOT_BITS)
    cdef Nodes roots = node_set(LEGENDRE, legendre, -(-prec // ROOT_BITS) * ROOT_BITS)
    cdef Rule rule, gl
    cdef Sum S
    cdef slong p = prec + GUARD, bits = prec
    cdef int j, l, n = len(parts)
    cdef arb_ptr near = _arb_vec_init(COUNT)
    cdef arb_ptr tails = _arb_vec_init(COUNT)
    cdef arb_ptr head = _arb_vec_init(COUNT)
    cdef arb_ptr ends = _arb_vec_init(COUNT)
    cdef arb_ptr lead = _arb_vec_init(COUNT)
    m = 2
    while m < MAX_GRADES and Fraction(1, 2**m) > 2 * a:
        m += 1
    cdef int grades = m
    cdef int npoints = OCTAVES + grades - 2
    cdef arb_ptr octaves = _arb_vec_init(npoints)
    cdef arb_ptr unit = _arb_vec_init(2)
    cdef arb_ptr span = _arb_vec_init(2)
    cdef arb_ptr cum = _arb_vec_init(COUNT)
    cdef arb_t g, part, tmp
    cdef bint finite = alpha == -1
    rule.x, rule.w, rule.start, rule.degrees = nodes.x, nodes.w, nodes.start, nodes.degrees
    gl.x, gl.w, gl.start, gl.degrees = roots.x, roots.w, roots.start, roots.degrees
    S.prec, S.nparts, S.own, S.s, S.sgn, S.lead = p, n, logs, s, sgn, lead
    S.d = _arb_vec_init(n)
    S.e = _arb_vec_init(n)
    S.logunit = _arb_vec_init(n)
    S.logs = <int *>flint_malloc(max(1, n) * sizeof(int))
    S.pw = <int *>flint_malloc(max(1, n) * sizeof(int))
    S.qn = S.qd = S.an = S.ad = S.qan = S.qad = 0
    arb_init(&S.a); arb_init(&S.alpha); arb_init(&S.origin); arb_init(&S.q); arb_init(&S.twopi)
    S.cz = _acb_vec_init(5)
    S.rz = _arb_vec_init(6)
    arb_init(g); arb_init(part); arb_init(tmp)
    try:
        for j, (d, e, lg, u) in enumerate(parts):
            exact(S.d + j, d, p)
            exact(S.e + j, e, p)
            exact(tmp, u, p)
            arb_log(S.logunit + j, tmp, p)
            S.logs[j] = lg
        set_root(&S, [e for _, e, _, _ in parts])
        exact(&S.a, a, p)
        exact(&S.alpha, alpha, p)
        exact(&S.origin, origin, p)
        exact(&S.q, 1 / (1 + alpha) if not finite else Fraction(0), p)
        S.qn, S.qd = (0, 0) if finite else small(1 / (1 + alpha))
        arb_const_pi(&S.twopi, p)
        arb_mul_2exp_si(&S.twopi, &S.twopi, 1)
        arb_mul_si(S.rz + 3, &S.a, s, p)
        arb_add(S.rz + 3, S.rz + 3, &S.origin, p)
        arb_mul_2exp_si(S.rz + 4, S.rz + 3, 1)
        arb_mul(S.rz + 5, S.rz + 3, S.rz + 3, p)
        for j in range(1, npoints):
            arb_one(octaves + j)
            arb_mul_2exp_si(octaves + j, octaves + j, j - 1 - grades)
        arb_one(unit + 1)
        if finite:
            arb_zero(tmp)
            far(&S, tmp, g)
            nearest(g, bits)
            arb_set(part, &S.origin)
            nearest(part, bits)
            for l in range(COUNT):
                arb_set(lead + l, g)
                arb_mul(g, g, part, p)
                nearest(g, bits)
            arb_set(span + 1, &S.a)
        else:
            arb_log(tmp, &S.a, p)
            exact(part, 1 + alpha, p)
            arb_mul(tmp, tmp, part, p)
            arb_exp(span + 1, tmp, p)
            nearest(span + 1, bits)
        with nogil:
            gauss(&S, tail, &gl, &rule, octaves, npoints, bits, near, cum)
            gauss(&S, far_tail, &gl, &rule, unit, 2, bits, tails, cum)
            quad(&S, head_finite if finite else head_power, &rule, span, 2, bits, head)
        if finite:
            arb_log(part, &S.a, p)
            arb_pow_ui(part, part, logs + 1, p)
            arb_div_ui(part, part, logs + 1, p)
            for l in range(COUNT):
                arb_addmul(head + l, lead + l, part, p)
                nearest(head + l, bits)
        far(&S, &S.a, g)
        arb_log(tmp, &S.a, p)
        if logs:
            arb_pow_ui(part, tmp, logs, p)
            arb_mul(g, g, part, p)
        arb_mul(tmp, tmp, &S.alpha, p)
        arb_exp(tmp, tmp, p)
        arb_mul(g, g, tmp, p)
        powers(&S, g, &S.a, NULL, ends)
        out = []
        for l in range(COUNT):
            nearest(ends + l, bits)
            arb_mul_2exp_si(ends + l, ends + l, -1)
            arb_add(tmp, near + l, tails + l, p)
            arb_mul_2exp_si(tmp, tmp, 1)
            arb_sub(tmp, ends + l, tmp, p)
            arb_sub(tmp, tmp, head + l, p)
            nearest(tmp, bits)
            out.append(pair(tmp))
        return out
    finally:
        _arb_vec_clear(near, COUNT); _arb_vec_clear(tails, COUNT); _arb_vec_clear(head, COUNT)
        _arb_vec_clear(ends, COUNT); _arb_vec_clear(lead, COUNT); _arb_vec_clear(octaves, npoints)
        _arb_vec_clear(unit, 2); _arb_vec_clear(span, 2); _arb_vec_clear(cum, COUNT)
        _arb_vec_clear(S.d, n); _arb_vec_clear(S.e, n); _arb_vec_clear(S.logunit, n)
        flint_free(S.logs); flint_free(S.pw)
        arb_clear(&S.a); arb_clear(&S.alpha); arb_clear(&S.origin); arb_clear(&S.q); arb_clear(&S.twopi)
        arb_clear(g); arb_clear(part); arb_clear(tmp)
        _acb_vec_clear(S.cz, 5); _arb_vec_clear(S.rz, 6)


cdef tuple small(x):
    """(numerator, denominator) of a Fraction over at most MAX_ROOT with a numerator of at most MAX_ROOT_POWERS in
    absolute value, else (0, 0)."""
    x = Fraction(x)
    if x.denominator <= MAX_ROOT and abs(x.numerator) <= MAX_ROOT_POWERS:
        return x.numerator, x.denominator
    return 0, 0


cdef void set_root(Sum *S, list exponents) except *:
    """S.root = D and S.pw[j] = D e_j where the exponents are integers over one D <= MAX_ROOT whose numerators sum to
    at most MAX_ROOT_POWERS in absolute value; else 0, and the weight takes logs."""
    D = math.lcm(1, *(Fraction(e).denominator for e in exponents))
    pw = [int(Fraction(e) * D) for e in exponents] if D <= MAX_ROOT else []
    S.root = D if D <= MAX_ROOT and sum(abs(k) for k in pw) <= MAX_ROOT_POWERS else 0
    for j in range(len(exponents)):
        S.pw[j] = pw[j] if S.root else 0


cdef void check_log(lg, unit) except *:
    """ValueError where a power of a log or its unit leaves the rule."""
    if not 0 <= lg <= MAX_LOGS:
        raise ValueError(f"a power of a log outside 0 to {MAX_LOGS}")
    if unit <= 0:
        raise ValueError("a unit must be above 0")


cdef object checked_shape(shape, e, lg, lift):
    """A shape (kind, h, t_at, c) as an int and Fractions, None for None, or ValueError where it leaves the rule: a
    step other than 0 on a lifted factor with alpha < 0 and no logs for kinds 1 'exp' and 2 'de'; on a factor on the
    axis with -1 <= alpha < 0 and no logs for the axis kinds 3 to 6 (M9e)."""
    if shape is None:
        return None
    kind, h, tat, c = shape
    kind, h, tat, c = int(kind), Fraction(h), Fraction(tat), Fraction(c)
    if kind in {3, 4, 5, 6}:
        if not h or lg or lift or not -1 <= e < 0:
            raise ValueError("an axis shape needs a step other than 0, no logs, no lift and -1 <= alpha < 0")
        return kind, h, tat, c
    if kind not in {1, 2} or not h:
        raise ValueError(f"a shape needs kind 1 or 2 and a step other than 0, got kind {kind} and step {h}")
    if e >= 0 or lg or lift <= 0:
        raise ValueError("a shape needs alpha < 0, no logs and a lift above 0")
    return kind, h, tat, c


cdef tuple split_shape(part, slong size):
    """A tuple of size entries and an optional shape last, as (entries, shape or None)."""
    part = tuple(part)
    if not size <= len(part) <= size + 1:
        raise ValueError(f"a factor of {len(part)} entries, not {size} or {size + 1}")
    return part[:size], part[size] if len(part) > size else None


cdef list checked_rest(rest):
    """The factors (at, alpha, logs, unit, lift, odd[, shape]) of head and node_sums as Fractions, ints and bools with
    the shape of checked_shape last, or ValueError where they leave the rule."""
    if len(rest) > MAX_PARTS:
        raise ValueError(f"{len(rest)} factors, past MAX_PARTS = {MAX_PARTS}")
    out = []
    for part in rest:
        (at, e, lg, u, lift, odd), shape = split_shape(part, 6)
        at, e, lg, u, lift, odd = Fraction(at), Fraction(e), int(lg), Fraction(u), Fraction(lift), bool(odd)
        check_log(lg, u)
        if lift < 0 or (lift and odd):
            raise ValueError("a lift must be 0 or more, and 0 for an odd factor")
        out.append((at, e, lg, u, lift, odd, checked_shape(shape, e, lg, lift)))
    return out


cdef void open_rest(Sum *S, int n) noexcept:
    """The arrays of n factors in S, without the scratch of tail, which only abel_plana allocates."""
    S.nparts = n
    S.cz = NULL
    S.rz = NULL
    S.at = _arb_vec_init(n)
    S.d = _arb_vec_init(n)
    S.e = _arb_vec_init(n)
    S.logunit = _arb_vec_init(n)
    S.gap = _arb_vec_init(n)
    S.logs = <int *>flint_malloc(max(1, n) * sizeof(int))
    S.kind = <int *>flint_malloc(max(1, n) * sizeof(int))
    S.pw = <int *>flint_malloc(max(1, n) * sizeof(int))
    S.shape = <int *>flint_malloc(max(1, n) * sizeof(int))
    S.sh = _arb_vec_init(n)
    S.st = _arb_vec_init(n)
    S.sc = _arb_vec_init(n)


cdef void fill_rest(Sum *S, list rest, slong p) except *:
    """The factors of checked_rest into the arrays of open_rest at p bits."""
    cdef arb_t tmp
    cdef int j
    arb_init(tmp)
    for j, (at, e, lg, u, lift, odd, shape) in enumerate(rest):
        exact(S.at + j, at, p)
        exact(S.e + j, e / 2 if lift else e, p)
        exact(S.d + j, lift * lift, p)
        exact(tmp, u, p)
        arb_log(S.logunit + j, tmp, p)
        S.logs[j] = lg
        quotient = shape is not None and shape[0] >= 5
        singular = not lift and not quotient and (e < 0 or (e == 0 and (odd or lg > 0)))
        S.kind[j] = (LIFTED if lift else 0) | (ODD if odd else 0) | (SINGULAR if singular else 0)
        S.kind[j] |= POSITIVE if e > 0 else 0
        S.shape[j] = 0
        if shape is not None:
            S.kind[j] |= SHAPED
            S.shape[j] = shape[0]
            exact(S.sh + j, shape[1], p)
            exact(S.st + j, shape[2], p)
            exact(S.sc + j, shape[3], p)
    set_root(S, [e / 2 if lift else e for _, e, _, _, lift, _, _ in rest])
    if any(shape is not None and shape[0] >= 3 for *_, shape in rest):
        S.root = 0
        for j in range(len(rest)):
            S.pw[j] = 0
    arb_clear(tmp)


cdef void clear_rest(Sum *S) noexcept:
    """Frees the arrays of open_rest."""
    cdef int n = S.nparts
    _arb_vec_clear(S.at, n); _arb_vec_clear(S.d, n); _arb_vec_clear(S.e, n); _arb_vec_clear(S.logunit, n)
    _arb_vec_clear(S.gap, n); _arb_vec_clear(S.sh, n); _arb_vec_clear(S.st, n); _arb_vec_clear(S.sc, n)
    flint_free(S.logs); flint_free(S.kind); flint_free(S.pw); flint_free(S.shape)


cdef tuple checked_head(own, rest, points, sgn, prec, degrees):
    """The inputs of head as Fractions and ints, or ValueError where they leave the rule."""
    if not 2 <= prec <= MAX_PREC:
        raise ValueError(f"precision {prec} bits outside 2 to {MAX_PREC}")
    if not 1 <= degrees <= MAX_DEGREES:
        raise ValueError(f"{degrees} tanh-sinh degrees outside 1 to {MAX_DEGREES}")
    rest = checked_rest(rest)
    if not 2 <= len(points) <= MAX_POINTS:
        raise ValueError(f"{len(points)} points outside 2 to {MAX_POINTS}")
    if sgn not in {1, -1}:
        raise ValueError(f"sgn = {sgn} must be 1 or -1")
    points = [Fraction(x) for x in points]
    if points[0] != 0 or any(a >= b for a, b in pairwise(points)):
        raise ValueError("the points must rise from 0")
    if own is not None:
        own = (Fraction(own[0]), int(own[1]), Fraction(own[2]))
        if own[0] < -1:
            raise ValueError(f"the own factor x^{own[0]} needs alpha >= -1")
        check_log(own[1], own[2])
    return own, rest, points, int(sgn), int(prec), int(degrees)


def head(own, rest, points, sgn, prec, degrees):
    """int_0^end W x^l, l < 20, as routes.head past its closed form, as (mantissa, exponent) pairs rounded to prec bits.

    own is (alpha, logs, unit) of the factor at 0, None where it is trivial; rest holds (at, alpha, logs, unit, lift,
    odd) of the others.
    """
    own, rest, points, sgn, prec, degrees = checked_head(own, rest, points, sgn, prec, degrees)
    cdef Nodes nodes = node_set(TANH_SINH, degrees, -(-prec // ROOT_BITS) * ROOT_BITS)
    cdef Rule rule
    cdef Sum S
    cdef slong p = prec + GUARD, bits = prec
    cdef int j, l, n = len(rest), npoints = len(points), logs = 0 if own is None else own[1]
    cdef bint finite = own is not None and own[0] == -1
    cdef arb_ptr pts = _arb_vec_init(npoints)
    cdef arb_ptr near = _arb_vec_init(COUNT)
    cdef arb_ptr tail = _arb_vec_init(COUNT)
    cdef arb_ptr span = _arb_vec_init(2)
    cdef arb_t part, tmp
    rule.x, rule.w, rule.start, rule.degrees = nodes.x, nodes.w, nodes.start, nodes.degrees
    S.prec, S.own, S.s, S.sgn, S.hit, S.ownmode, S.qone = p, logs, 1, sgn, 0, own is not None, True
    S.qn = S.qd = S.an = S.ad = S.qan = S.qad = 0
    open_rest(&S, n)
    arb_init(&S.alpha); arb_init(&S.origin); arb_init(&S.q); arb_init(&S.qa); arb_init(&S.ownlog); arb_init(&S.g0)
    arb_init(part); arb_init(tmp)
    try:
        fill_rest(&S, rest, p)
        for j, x in enumerate(points):
            exact(pts + j, x, p)
            nearest(pts + j, bits)
        arb_zero(&S.origin)
        if own is not None:
            q = Fraction(0) if finite else Fraction(1) / (1 + min(own[0], 0))
            exact(&S.alpha, own[0], p)
            exact(tmp, own[2], p)
            arb_log(&S.ownlog, tmp, p)
            exact(&S.q, q, p)
            exact(&S.qa, 0 if finite else q * (1 + own[0]) - 1, p)
            S.qone = q == 1
            S.qn, S.qd = small(q)
            S.an, S.ad = small(own[0])
            S.qan, S.qad = small(0 if finite else q * (1 + own[0]) - 1)
        if finite:
            arb_zero(tmp)
            weight(&S, tmp, &S.g0)
            nearest(&S.g0, bits)
        arb_set(span + 1, pts + 1)
        if own is not None and not finite and not S.qone:
            arb_log(tmp, pts + 1, p)
            exact(part, 1 + own[0], p)
            arb_mul(tmp, tmp, part, p)
            arb_exp(span + 1, tmp, p)
            nearest(span + 1, bits)
        with nogil:
            if not S.ownmode:
                quad(&S, whole, &rule, pts, npoints, bits, tail)
            else:
                quad(&S, whole, &rule, pts + 1, npoints - 1, bits, tail)
                quad(&S, near_finite if finite else near_power, &rule, span, 2, bits, near)
        if S.hit:
            at, e = rest[S.hit - 1][:2]
            raise ValueError(f"a node at {at} lies on a point with exponent {e}, where the weight is infinite")
        if finite:
            arb_log(part, pts + 1, p)
            arb_sub(part, part, &S.ownlog, p)
            arb_pow_ui(part, part, logs + 1, p)
            arb_div_ui(part, part, logs + 1, p)
            arb_mul(part, part, &S.g0, p)
            nearest(part, bits)
            arb_add(near, near, part, p)
            nearest(near, bits)
        out = []
        for l in range(COUNT):
            if S.ownmode:
                arb_add(tail + l, tail + l, near + l, p)
                nearest(tail + l, bits)
            out.append(pair(tail + l))
        return out
    finally:
        _arb_vec_clear(pts, npoints); _arb_vec_clear(near, COUNT); _arb_vec_clear(tail, COUNT)
        _arb_vec_clear(span, 2)
        clear_rest(&S)
        arb_clear(&S.alpha); arb_clear(&S.origin); arb_clear(&S.q); arb_clear(&S.qa); arb_clear(&S.ownlog)
        arb_clear(&S.g0); arb_clear(part); arb_clear(tmp)


cdef void times(arb_ptr *P, arb_ptr *Q, arb_ptr B, slong length, slong n, bint *one, slong p) noexcept nogil:
    """*P = *P B to n terms, B of length terms, by Arb's product into *Q and a swap; a copy where *P is still 1."""
    cdef arb_ptr swap
    if one[0]:
        _arb_vec_set(P[0], B, length)
        one[0] = False
        return
    _arb_poly_mullow(Q[0], P[0], n, B, length, n, p)
    swap = P[0]
    P[0] = Q[0]
    Q[0] = swap


cdef void recurrence(arb_ptr R, arb_ptr d, arb_ptr e, slong K, slong N, slong w, arb_ptr cf) noexcept nogil:
    """R = the first N coefficients of the product of K powers (1 - a t)^alpha from D P' = E P, D = sum d_i t^i with
    d_0 = 1 and E = sum e_i t^i, m P_m = sum_(i <= K) (e_(i-1) - (m - i) d_i) P_(m-i), in midpoint arithmetic at w bits:
    Arb's radii would grow through the recurrence like its absolute values (spec 8.37)."""
    cdef slong m, i, k
    arb_one(R)
    for m in range(1, N):
        k = min(K, m)
        for i in range(1, k + 1):
            arb_mul_si(cf + i - 1, d + i, m - i, w)
            arb_sub(cf + i - 1, e + i - 1, cf + i - 1, w)
        arb_dot(R + m, NULL, 0, cf, 1, R + m - 1, -1, k, w)
        arb_div_ui(R + m, R + m, m, w)
        mag_zero(arb_radref(R + m))


def head_series(own, rest, end, sgn, prec):
    """head's int_0^end W x^l, l < 20, from the Taylor series of the factors of rest about 0, as (mantissa, exponent)
    pairs rounded to prec bits (spec 8.37); None where the series does not serve: a factor with a lift, a polynomial
    or a sign within end, the nearest other point within end, more than MAX_HEAD_TERMS terms, more full-length
    products than MAX_HEAD_WORK (prec + 32)^2 / terms^2, last terms past 2^-(prec + 20) of the value or a radius past
    2^-(prec + 4) of it. Two or more powers that are not
    polynomials multiply by their recurrence, run twice, at w and w / 2 bits, whose difference sets the radii."""
    own, rest, points, sgn, prec, _ = checked_head(own, rest, [0, end], sgn, prec, 1)
    h = points[1]
    alpha, logs, unit = own if own is not None else (Fraction(0), 0, Fraction(1))
    polynomial = [f for f in rest if f[1].denominator == 1 and f[1] >= 0 and not f[2] and (f[1] or f[5])]
    singular = [f for f in rest if f[1].denominator != 1 or f[1] < 0 or f[2]]
    if any(f[4] or f[6] is not None for f in rest) or any(abs(f[0]) <= h for f in polynomial):
        return None
    degree = sum(int(f[1]) for f in polynomial)
    terms = degree + 1
    if singular:
        ratio = min(abs(f[0]) for f in singular) / h
        bits = math.log2(ratio.numerator) - math.log2(ratio.denominator) if ratio > 1 else 0.0
        if bits * MAX_HEAD_TERMS <= prec + 32:
            return None
        growth = float(sum(max(0, -f[1] - 1) + f[2] for f in singular))
        terms += math.ceil((prec + 32 + growth * math.log2(max(2.0, (prec + 32) / bits))) / bits) + 15
    if terms > MAX_HEAD_TERMS:
        return None
    factors = [*polynomial, *singular]
    chain = [bool(f[1]) and not (f[1].denominator == 1 and f[1] > 0) for f in factors]
    full = (1 if sum(chain) >= 2 else sum(chain)) + sum(f[2] for f in factors)  # the first is a copy into P = 1
    first = sum(chain) >= 2 or not any(f[1] for f in polynomial)
    if (full - (first and full > 0)) * terms * terms > MAX_HEAD_WORK * (prec + 32) ** 2:
        return None
    cdef slong N = terms, M = terms + COUNT - 1, bits_out = prec, k, n
    cdef slong p = prec + GUARD + <slong>math.ceil(math.log2(M))
    cdef slong K = sum(chain) if sum(chain) >= 2 else 0, w = p + 16, w_lo = max(64, (p + 16) // 2), kk = 0
    cdef int nf = len(factors), j, i, m, l = logs, declined = 0
    cdef bint one = True, finite = alpha == -1, cut = bool(singular)
    cdef arb_ptr av = _arb_vec_init(max(1, nf))
    cdef arb_ptr ev = _arb_vec_init(max(1, nf))
    cdef arb_ptr lv = _arb_vec_init(max(1, nf))
    cdef slong *lens = <slong *>flint_malloc(max(1, nf) * sizeof(slong))
    cdef int *lgs = <int *>flint_malloc(max(1, nf) * sizeof(int))
    cdef int *joined = <int *>flint_malloc(max(1, nf) * sizeof(int))
    cdef arb_ptr dp = _arb_vec_init(K + 1)
    cdef arb_ptr ep = _arb_vec_init(max(1, K))
    cdef arb_ptr Lp = _arb_vec_init(max(1, K))
    cdef arb_ptr cf = _arb_vec_init(max(1, K))
    cdef arb_ptr RH = _arb_vec_init(N if K else 1)
    cdef arb_ptr RL = _arb_vec_init(N if K else 1)
    cdef arb_ptr P = _arb_vec_init(N)
    cdef arb_ptr Q = _arb_vec_init(N)
    cdef arb_ptr B = _arb_vec_init(N)
    cdef arb_ptr I = _arb_vec_init(M)
    cdef arb_ptr c = _arb_vec_init(l + 1)
    cdef arb_ptr out = _arb_vec_init(COUNT)
    cdef arb_t ta, tb, sc, hh, hp, lam, own_e, beta, inv, z, acc, total
    cdef mag_t bound, lim, t1, t2
    arb_init(ta); arb_init(tb); arb_init(sc); arb_init(hh); arb_init(hp); arb_init(lam); arb_init(own_e)
    arb_init(beta); arb_init(inv); arb_init(z); arb_init(acc); arb_init(total)
    mag_init(bound); mag_init(lim); mag_init(t1); mag_init(t2)
    try:
        arb_set_si(sc, sgn)
        for j, (at, e, lg, u, _, odd, _) in enumerate(factors):
            exact(av + j, h / at, w)
            exact(ev + j, e, w)
            lens[j] = min(N, int(e) + 1) if e.denominator == 1 and e >= 0 else N
            lgs[j] = lg
            joined[j] = K > 0 and chain[j]
            if lg:
                exact(ta, abs(at) / u, p)
                arb_log(lv + j, ta, p)
            if e:
                exact(ta, abs(at), p)
                exact(tb, e, p)
                arb_pow(ta, ta, tb, p)
                arb_mul(sc, sc, ta, p)
            if odd and at > 0:
                arb_neg(sc, sc)
        exact(hh, h, p)
        exact(own_e, alpha, p)
        if finite:
            arb_one(hp)
        else:
            exact(tb, alpha + 1, p)
            arb_pow(hp, hh, tb, p)
        if l or finite:
            exact(ta, h / unit, p)
            arb_log(lam, ta, p)
        with nogil:
            if K:  # D = prod (1 - a_j t), E = D sum -e_j a_j / (1 - a_j t) = sum_k t^k sum_(i <= k) d_i L_(k-i)
                arb_one(dp)
                for j in range(nf):
                    if joined[j]:
                        kk += 1
                        for i in range(kk, 0, -1):
                            arb_submul(dp + i, av + j, dp + i - 1, w)
                        arb_set(ta, av + j)
                        for n in range(K):  # L_n = -sum_j e_j a_j^(n + 1)
                            arb_mul(tb, ev + j, ta, w)
                            arb_sub(Lp + n, Lp + n, tb, w)
                            arb_mul(ta, ta, av + j, w)
                for k in range(K):
                    for i in range(k + 1):
                        arb_addmul(ep + k, dp + i, Lp + k - i, w)
                for i in range(K + 1):
                    arb_get_mid_arb(dp + i, dp + i)
                for i in range(K):
                    arb_get_mid_arb(ep + i, ep + i)
                recurrence(RH, dp, ep, K, N, w, cf)
                for i in range(K + 1):
                    arb_set_round(dp + i, dp + i, w_lo)
                    arb_get_mid_arb(dp + i, dp + i)
                for i in range(K):
                    arb_set_round(ep + i, ep + i, w_lo)
                    arb_get_mid_arb(ep + i, ep + i)
                recurrence(RL, dp, ep, K, N, w_lo, cf)
                for n in range(N):  # the error of RH is about 2^(w_lo - w) that of RL, which their difference shows
                    arb_sub(ta, RH + n, RL + n, w)
                    arb_get_mag(t1, ta)
                    arb_get_mag(t2, RH + n)
                    mag_mul_2exp_si(t2, t2, -w_lo)
                    mag_add(t1, t1, t2)
                    mag_mul_2exp_si(t1, t1, w_lo - w + 8)
                    arb_add_error_mag(RH + n, t1)
                times(&P, &Q, RH, N, N, &one, p)
            for j in range(nf):  # the coefficients of the rest in t = x / end
                if not arb_is_zero(ev + j) and not joined[j]:  # (1 - a t)^e
                    arb_one(B)
                    for n in range(1, lens[j]):
                        arb_sub_ui(ta, ev + j, n - 1, p)
                        arb_mul(B + n, B + n - 1, ta, p)
                        arb_mul(B + n, B + n, av + j, p)
                        arb_div_ui(B + n, B + n, n, p)
                        arb_neg(B + n, B + n)
                    times(&P, &Q, B, lens[j], N, &one, p)
                if lgs[j]:  # log(|at| / unit) + log(1 - a t)
                    arb_set(B, lv + j)
                    arb_set(tb, av + j)
                    for n in range(1, N):
                        arb_div_ui(B + n, tb, n, p)
                        arb_neg(B + n, B + n)
                        arb_mul(tb, tb, av + j, p)
                    for i in range(lgs[j]):
                        times(&P, &Q, B, N, N, &one, p)
            if one:
                arb_one(P)
            arb_fac_ui(c + l, l, p)  # c_i = l! / (l - i)! lam^(l - i)
            for i in range(l - 1, -1, -1):
                arb_mul(c + i, c + i + 1, lam, p)
                arb_div_ui(c + i, c + i, l - i, p)
            for n in range(M):  # I_n = int_0^1 t^(alpha + n) (lam + log t)^l, its finite part at alpha + n = -1
                if finite and n == 0:
                    arb_pow_ui(I, lam, l + 1, p)
                    arb_div_ui(I, I, l + 1, p)
                    continue
                arb_add_ui(beta, own_e, n + 1, p)
                arb_inv(inv, beta, p)
                arb_neg(z, inv)
                arb_set(acc, c + l)
                for i in range(l - 1, -1, -1):
                    arb_mul(acc, acc, z, p)
                    arb_add(acc, acc, c + i, p)
                arb_mul(I + n, acc, inv, p)
            arb_mul(sc, sc, hp, p)
            for m in range(COUNT):
                arb_dot(total, NULL, 0, P, 1, I + m, 1, N, p)
                arb_get_mag_lower(bound, total)
                mag_mul_2exp_si(lim, bound, -bits_out - 4)
                if mag_cmp(arb_radref(total), lim) > 0:
                    declined = 1
                    break
                if cut:
                    mag_mul_2exp_si(lim, bound, -bits_out - 20)
                    for k in range(N - 4, N):
                        arb_get_mag(t1, P + k)
                        arb_get_mag(t2, I + k + m)
                        mag_mul(t1, t1, t2)
                        if mag_cmp(t1, lim) > 0:
                            declined = 1
                    if declined:
                        break
                arb_mul(out + m, total, sc, p)
                nearest(out + m, bits_out)
                arb_mul(sc, sc, hh, p)
        if declined:
            return None
        return [pair(out + m) for m in range(COUNT)]
    finally:
        _arb_vec_clear(av, max(1, nf)); _arb_vec_clear(ev, max(1, nf)); _arb_vec_clear(lv, max(1, nf))
        flint_free(lens); flint_free(lgs); flint_free(joined)
        _arb_vec_clear(dp, K + 1); _arb_vec_clear(ep, max(1, K)); _arb_vec_clear(Lp, max(1, K))
        _arb_vec_clear(cf, max(1, K)); _arb_vec_clear(RH, N if K else 1); _arb_vec_clear(RL, N if K else 1)
        _arb_vec_clear(P, N); _arb_vec_clear(Q, N); _arb_vec_clear(B, N)
        _arb_vec_clear(I, M); _arb_vec_clear(c, l + 1); _arb_vec_clear(out, COUNT)
        arb_clear(ta); arb_clear(tb); arb_clear(sc); arb_clear(hh); arb_clear(hp); arb_clear(lam); arb_clear(own_e)
        arb_clear(beta); arb_clear(inv); arb_clear(z); arb_clear(acc); arb_clear(total)
        mag_clear(bound); mag_clear(lim); mag_clear(t1); mag_clear(t2)


cdef tuple checked_nodes(rest, theta, j0, j1, prec):
    """The inputs of node_sums as Fractions and ints, or ValueError where they leave the rule."""
    if not 2 <= prec <= MAX_PREC:
        raise ValueError(f"precision {prec} bits outside 2 to {MAX_PREC}")
    rest = checked_rest(rest)
    j0, j1 = int(j0), int(j1)
    if not 0 <= j1 - j0 <= MAX_NODES:
        raise ValueError(f"{j1 - j0} nodes outside 0 to {MAX_NODES}")
    return rest, Fraction(theta), j0, j1, int(prec)


cdef void set_int(fmpz_t out, x) except *:
    """A Python int into an fmpz."""
    fmpz_set_str(out, str(x).encode(), 10)


def node_sums(rest, theta, j0, j1, prec):
    """sum_{j0 <= j < j1} W(x) x^m, m < 20, x = j + theta, with W the product of routes.value over rest, the tuples
    (at, alpha, logs, unit, lift, odd) of head, as (mantissa, exponent) pairs rounded to prec bits.

    The gaps x - at come from integers and are rounded once; the terms run at prec + 20 bits.
    """
    rest, theta, j0, j1, prec = checked_nodes(rest, theta, j0, j1, prec)
    cdef Sum S
    cdef slong p = prec + GUARD, bits = prec, count = j1 - j0, k, hit = -1
    cdef int i, l, n = len(rest)
    cdef fmpz *top = _fmpz_vec_init(max(1, n))  # the numerators of the gaps x - at at the next node
    cdef fmpz *den = _fmpz_vec_init(max(1, n))  # their denominators, which each node adds to them
    cdef fmpz_t xtop, xden
    cdef arb_ptr sums = _arb_vec_init(COUNT)
    cdef arb_t x, w
    S.prec, S.sgn, S.hit = p, 1, 0
    open_rest(&S, n)
    fmpz_init(xtop); fmpz_init(xden)
    arb_init(x); arb_init(w)
    try:
        fill_rest(&S, rest, p)
        for i, part in enumerate(rest):
            g = theta - part[0]
            set_int(den + i, g.denominator)
            set_int(top + i, j0 * g.denominator + g.numerator)
        set_int(xden, theta.denominator)
        set_int(xtop, j0 * theta.denominator + theta.numerator)
        with nogil:
            for k in range(count):
                for i in range(n):
                    if fmpz_is_zero(top + i):
                        arb_zero(S.gap + i)
                    else:
                        arb_fmpz_div_fmpz(S.gap + i, top + i, den + i, p)
                        arb_get_mid_arb(S.gap + i, S.gap + i)
                    fmpz_add(top + i, top + i, den + i)
                arb_fmpz_div_fmpz(x, xtop, xden, p)
                arb_get_mid_arb(x, x)
                fmpz_add(xtop, xtop, xden)
                if not gap_weight(&S, S.gap, w):
                    hit = k
                    break
                for l in range(COUNT):
                    arb_add(sums + l, sums + l, w, p)
                    arb_mul(w, w, x, p)
        if hit >= 0:
            e = rest[S.hit - 1][1]
            raise ValueError(f"a node at {j0 + hit + theta} lies on a point with exponent {e}, where the weight is infinite")
        out = []
        for l in range(COUNT):
            nearest(sums + l, bits)
            out.append(pair(sums + l))
        return out
    finally:
        clear_rest(&S)
        _fmpz_vec_clear(top, max(1, n)); _fmpz_vec_clear(den, max(1, n))
        fmpz_clear(xtop); fmpz_clear(xden)
        _arb_vec_clear(sums, COUNT)
        arb_clear(x); arb_clear(w)


def weighted_sums(rest, xs, weights, prec):
    """sum_k w_k W(x_k) x_k^m, m < 20, with W as in node_sums at the nodes xs and the weights w_k given as (mantissa,
    exponent) pairs, as pairs rounded to prec bits. The gaps x_k - at are exact Fractions rounded once."""
    if not 2 <= prec <= MAX_PREC:
        raise ValueError(f"precision {prec} bits outside 2 to {MAX_PREC}")
    rest = checked_rest(rest)
    xs = [Fraction(z) for z in xs]
    if len(xs) != len(weights):
        raise ValueError(f"{len(xs)} nodes and {len(weights)} weights")
    if len(xs) > MAX_NODES:
        raise ValueError(f"{len(xs)} nodes, past MAX_NODES = {MAX_NODES}")
    cdef Sum S
    cdef slong p = prec + GUARD, bits = prec
    cdef int i, l, n = len(rest)
    cdef bint ok
    cdef arb_ptr sums = _arb_vec_init(COUNT)
    cdef arb_t x, w, v
    S.prec, S.sgn, S.hit = p, 1, 0
    open_rest(&S, n)
    arb_init(x); arb_init(w); arb_init(v)
    try:
        fill_rest(&S, rest, p)
        for xk, wk in zip(xs, weights, strict=True):
            for i, part in enumerate(rest):
                exact(S.gap + i, xk - part[0], p)
                arb_get_mid_arb(S.gap + i, S.gap + i)
            exact(x, xk, p)
            set_pair(arb_midref(v), wk)
            with nogil:
                arb_get_mid_arb(x, x)
                ok = gap_weight(&S, S.gap, w)
                if ok:
                    arb_mul(w, w, v, p)
                    for l in range(COUNT):
                        arb_add(sums + l, sums + l, w, p)
                        arb_mul(w, w, x, p)
            if not ok:
                e = rest[S.hit - 1][1]
                raise ValueError(f"a node at {xk} lies on a point with exponent {e}, where the weight is infinite")
        out = []
        for l in range(COUNT):
            nearest(sums + l, bits)
            out.append(pair(sums + l))
        return out
    finally:
        clear_rest(&S)
        _arb_vec_clear(sums, COUNT)
        arb_clear(x); arb_clear(w); arb_clear(v)


def shifted(values, origin, prec):
    """sum_{i <= m} binom(m, i) origin^(m - i) t_i, m < len(values), of the (mantissa, exponent) pairs t_i, as pairs
    rounded to prec bits: routes.shifted at prec + 20 bits, the powers of the origin taken once."""
    if not 2 <= prec <= MAX_PREC:
        raise ValueError(f"precision {prec} bits outside 2 to {MAX_PREC}")
    if len(values) > COUNT:
        raise ValueError(f"{len(values)} values, past {COUNT}")
    cdef slong p = prec + GUARD, bits = prec, c
    cdef int n = len(values), m, i
    cdef arb_ptr t = _arb_vec_init(max(1, n))
    cdef arb_ptr o = _arb_vec_init(max(1, n))  # origin^k
    cdef arb_ptr out = _arb_vec_init(max(1, n))
    cdef arb_t y
    arb_init(y)
    try:
        for i, z in enumerate(values):
            set_pair(arb_midref(t + i), z)
        if n > 1:
            exact(o + 1, Fraction(origin), p)
        with nogil:
            arb_one(o)
            for i in range(2, n):
                arb_mul(o + i, o + i - 1, o + 1, p)
            for m in range(n):
                c = 1
                for i in range(m + 1):
                    arb_mul_si(y, o + m - i, c, p)
                    arb_addmul(out + m, y, t + i, p)
                    c = c * (m - i) // (i + 1)
        found = []
        for m in range(n):
            nearest(out + m, bits)
            found.append(pair(out + m))
        return found
    finally:
        _arb_vec_clear(t, max(1, n)); _arb_vec_clear(o, max(1, n)); _arb_vec_clear(out, max(1, n))
        arb_clear(y)


def beta(a0, a1, length, prec):
    """L^(a0 + a1 + 1 + i) B(a0 + 1 + i, a1 + 1), i < 20, of a segment of length L, as pairs rounded to prec bits:
    B(a0 + 1, a1 + 1) from gamma functions, then B(x + 1, y) = B(x, y) x / (x + y). ArithmeticError where a value is
    not finite, as at a pole of a gamma function or past one of the recurrence."""
    a0, a1, length = Fraction(a0), Fraction(a1), Fraction(length)
    if not 2 <= prec <= MAX_PREC:
        raise ValueError(f"precision {prec} bits outside 2 to {MAX_PREC}")
    if length <= 0:
        raise ValueError(f"a segment of length {length}, where it must be above 0")
    cdef slong p = prec + GUARD, bits = prec
    cdef int i
    cdef arb_ptr out = _arb_vec_init(COUNT)
    cdef arb_t A0, S, B, L, P, g
    arb_init(A0); arb_init(S); arb_init(B); arb_init(L); arb_init(P); arb_init(g)
    try:
        exact(A0, a0 + 1, p)
        exact(S, a0 + a1 + 2, p)
        exact(L, length, p)
        exact(P, a0 + a1 + 1, p)
        exact(g, a1 + 1, p)
        with nogil:
            arb_gamma(g, g, p)
            arb_gamma(B, A0, p)
            arb_mul(B, B, g, p)
            arb_rgamma(g, S, p)
            arb_mul(B, B, g, p)
            arb_pow(P, L, P, p)
            for i in range(COUNT):
                arb_mul(out + i, P, B, p)
                arb_mul(P, P, L, p)
                arb_mul(B, B, A0, p)
                arb_div(B, B, S, p)
                arb_one(g)
                arb_add(A0, A0, g, p)
                arb_add(S, S, g, p)
        found = []
        for i in range(COUNT):
            nearest(out + i, bits)
            found.append(pair(out + i))
        return found
    finally:
        _arb_vec_clear(out, COUNT)
        arb_clear(A0); arb_clear(S); arb_clear(B); arb_clear(L); arb_clear(P); arb_clear(g)


cdef class ZetaSet:
    """The zeta values hurwitz(-alpha - m, a, logs), m < VALUES, of one key, as midpoints rounded to P bits."""

    cdef arb_ptr v

    def __cinit__(self):
        self.v = _arb_vec_init(VALUES)

    def __dealloc__(self):
        if self.v != NULL:
            _arb_vec_clear(self.v, VALUES)


cdef bint small_radius(const arb_t v, const arb_t size, slong P) noexcept nogil:
    """The radius of v at most 2^(10 - P) times the larger of |mid v| and |mid size|."""
    cdef arf_t r, b
    cdef bint ok
    arf_init(r); arf_init(b)
    arf_set_mag(r, arb_radref(v))
    if arf_cmpabs(arb_midref(v), arb_midref(size)) >= 0:
        arf_abs(b, arb_midref(v))
    else:
        arf_abs(b, arb_midref(size))
    arf_mul_2exp_si(b, b, 10 - P)
    ok = arf_is_finite(arb_midref(v)) and arf_cmp(r, b) <= 0
    arf_clear(r); arf_clear(b)
    return ok


cdef slong formula_terms(double sigma, int logs, slong W) noexcept nogil:
    """The least N >= 2 with 2 N^-sigma (ln N + 2)^logs / sigma at most 2^-W, or FORMULA + 1 past FORMULA."""
    cdef double guess
    cdef slong N
    if sigma <= 0:
        return FORMULA + 1
    guess = (W + 1 - log2(sigma)) / sigma
    if guess > 13:
        return FORMULA + 1
    N = max(2, <slong>ceil(pow(2.0, guess)))
    while 1 - sigma * log2(<double>N) + logs * log2(log(<double>N) + 2) - log2(sigma) > -W:
        N += 1 + N // 16
        if N > FORMULA:
            return FORMULA + 1
    return N


cdef void zeta_size(arb_t size, const fmpz_t sn, const fmpz_t pd, slong prec) noexcept nogil:
    """2 Gamma(s) (2 pi)^-s for s = sn / pd > 1, else 1."""
    cdef arb_t s, t
    if fmpz_cmp(sn, pd) <= 0:
        arb_one(size)
        return
    arb_init(s); arb_init(t)
    arb_fmpz_div_fmpz(s, sn, pd, prec)
    arb_gamma(size, s, prec)
    arb_const_pi(t, prec)
    arb_mul_2exp_si(t, t, 1)
    arb_log(t, t, prec)
    arb_mul(t, t, s, prec)
    arb_neg(t, t)
    arb_exp(t, t, prec)
    arb_mul(size, size, t, prec)
    arb_mul_2exp_si(size, size, 1)
    arb_clear(s); arb_clear(t)


cdef void arb_value(arb_t v, const fmpz_t spn, const fmpz_t pd, const fmpz_t an, const fmpz_t ad, int logs,
                    slong prec) noexcept nogil:
    """hurwitz(s', a, logs) from Arb at prec bits, s' = spn / pd, its inputs exact at prec: Stieltjes's constant
    at s' = 1, else (-1)^logs zeta^(logs)(s', a)."""
    cdef arb_t a
    cdef arb_ptr h
    cdef acb_t z, za
    cdef fmpz_t n
    arb_init(a)
    arb_fmpz_div_fmpz(a, an, ad, prec)
    if fmpz_cmp(spn, pd) == 0:
        acb_init(z); acb_init(za); fmpz_init(n)
        fmpz_set_ui(n, logs)
        arb_set(acb_realref(za), a)
        acb_dirichlet_stieltjes(z, n, za, prec)
        arb_set(v, acb_realref(z))
        acb_clear(z); acb_clear(za); fmpz_clear(n)
    elif logs == 0:
        h = _arb_vec_init(1)
        arb_fmpz_div_fmpz(h, spn, pd, prec)
        arb_hurwitz_zeta(v, h, a, prec)
        _arb_vec_clear(h, 1)
    else:
        h = _arb_vec_init(2 + logs + 1)
        arb_fmpz_div_fmpz(h, spn, pd, prec)
        arb_one(h + 1)
        _arb_poly_zeta_series(h + 2, h, 2, a, 0, logs + 1, prec)
        arb_fac_ui(a, logs, prec)
        arb_mul(v, h + 2 + logs, a, prec)
        if logs % 2:
            arb_neg(v, v)
        _arb_vec_clear(h, 2 + logs + 1)
    arb_clear(a)


cdef slong zetas(arb_ptr out, const fmpz_t pn, const fmpz_t pd, const fmpz_t an, const fmpz_t ad, double alpha,
                 int logs, slong P) noexcept nogil:
    """hurwitz(-alpha - m, a, logs), m < VALUES, as midpoints rounded to P bits (core design 8.27): Arb below
    sigma = alpha + m = max(P / 8, logs), Hurwitz's formula past it; -1, or the m whose value misses its radius."""
    cdef slong W = P + 32, extra = 32, m = 0, N, top, n, j, k
    cdef fmpz_t sn, spn, t, den, span, r
    cdef arb_t v, size, s, sigma, tmp, pi, lntwopi
    cdef arb_ptr G, S, logn, gam
    cdef acb_ptr u
    cdef acb_t cur, w, term
    cdef double sig
    fmpz_init(sn); fmpz_init(spn); fmpz_init(t); fmpz_init(den); fmpz_init(span); fmpz_init(r)
    arb_init(v); arb_init(size); arb_init(s); arb_init(sigma); arb_init(tmp); arb_init(pi); arb_init(lntwopi)
    try:
        while m < VALUES:
            fmpz_mul_ui(sn, pd, 1 + m)
            fmpz_add(sn, sn, pn)
            fmpz_sub(spn, pd, sn)
            sig = alpha + m
            if not fmpz_is_zero(sn) and sig >= max(P / 8.0, <double>logs) and formula_terms(sig, logs, W) <= FORMULA:
                break
            zeta_size(size, sn, pd, P + 64)
            while True:
                arb_value(v, spn, pd, an, ad, logs, P + extra)
                if small_radius(v, size, P):
                    break
                extra *= 2
                if extra > EXTRA:
                    return m
            store(out + m, v, P)
            m += 1
        if m == VALUES:
            return -1
        N = top = formula_terms(alpha + m, logs, W)
        G = _arb_vec_init(logs + 1)
        S = _arb_vec_init(logs + 1)
        gam = _arb_vec_init(2 + logs + 1)
        logn = _arb_vec_init(top + 1)
        u = _acb_vec_init(top + 1)
        acb_init(cur); acb_init(w); acb_init(term)
        try:
            arb_const_pi(pi, W)
            arb_mul_2exp_si(lntwopi, pi, 1)
            arb_log(lntwopi, lntwopi, W)
            arb_fmpz_div_fmpz(s, sn, pd, W)
            fmpz_mul(spn, sn, ad)
            fmpz_mul(t, an, pd)
            fmpz_mul_ui(t, t, 4)
            fmpz_mul(den, pd, ad)
            fmpz_mul_ui(span, den, 4)
            fmpz_mul_ui(den, den, 2)
            for n in range(1, N + 1):
                arb_log_ui(logn + n, n, W)
                fmpz_sub(spn, spn, t)
                fmpz_fdiv_r(r, spn, span)
                arb_fmpz_div_fmpz(tmp, r, den, W)
                arb_sin_cos_pi(acb_imagref(cur), acb_realref(cur), tmp, W)
                arb_mul(tmp, logn + n, s, W)
                arb_neg(tmp, tmp)
                arb_exp(tmp, tmp, W)
                acb_mul_arb(u + n, cur, tmp, W)
            arb_set(gam, s)
            arb_one(gam + 1)
            _arb_poly_gamma_series(gam + 2, gam, 2, logs + 1, W)
            arb_mul(tmp, lntwopi, s, W)
            arb_neg(tmp, tmp)
            arb_exp(tmp, tmp, W)
            arb_mul_2exp_si(tmp, tmp, 1)
            for j in range(logs + 1):
                arb_zero(G + j)
                arb_one(v)
                for k in range(j + 1):
                    arb_addmul(G + j, gam + 2 + j - k, v, W)
                    arb_mul(v, v, lntwopi, W)
                    arb_div_ui(v, v, k + 1, W)
                    arb_neg(v, v)
                arb_mul(G + j, G + j, tmp, W)
            while m < VALUES:
                for j in range(logs + 1):
                    arb_zero(S + j)
                arb_mul_2exp_si(acb_imagref(w), pi, -1)
                for n in range(1, N + 1):
                    acb_set(term, u + n)
                    arb_neg(acb_realref(w), logn + n)
                    for j in range(logs + 1):
                        arb_add(S + j, S + j, acb_realref(term), W)
                        if j < logs:
                            acb_mul(term, term, w, W)
                fmpz_mul_ui(sn, pd, 1 + m)
                fmpz_add(sn, sn, pn)
                fmpz_sub(t, sn, pd)
                arb_fmpz_div_fmpz(sigma, t, pd, W)
                arb_log_ui(size, N, W)
                arb_mul(tmp, size, sigma, W)
                arb_neg(tmp, tmp)
                arb_exp(tmp, tmp, W)
                arb_div(tmp, tmp, sigma, W)
                arb_mul_2exp_si(tmp, tmp, 1)
                arb_set_si(v, 2)
                arb_add(size, size, v, W)
                arb_zero(v)
                for j in range(logs + 1):
                    if j:
                        arb_mul(tmp, tmp, size, W)
                        arb_div_ui(tmp, tmp, j, W)
                        arb_fac_ui(sigma, j, W)
                        arb_div(S + j, S + j, sigma, W)
                    arb_add_error(S + j, tmp)
                    arb_addmul(v, G + logs - j, S + j, W)
                arb_fac_ui(tmp, logs, W)
                arb_mul(v, v, tmp, W)
                if not small_radius(v, G, P):
                    return m
                store(out + m, v, P)
                m += 1
                if m == VALUES:
                    break
                N = min(N, formula_terms(alpha + m, logs, W))
                for n in range(1, N + 1):
                    acb_mul_onei(u + n, u + n)
                    acb_div_ui(u + n, u + n, n, W)
                for j in range(logs, -1, -1):
                    arb_mul(G + j, G + j, s, W)
                    if j:
                        arb_add(G + j, G + j, G + j - 1, W)
                    arb_mul_2exp_si(tmp, pi, 1)
                    arb_div(G + j, G + j, tmp, W)
                fmpz_mul_ui(sn, pd, 1 + m)
                fmpz_add(sn, sn, pn)
                arb_fmpz_div_fmpz(s, sn, pd, W)
            return -1
        finally:
            _arb_vec_clear(G, logs + 1); _arb_vec_clear(S, logs + 1); _arb_vec_clear(gam, 2 + logs + 1)
            _arb_vec_clear(logn, top + 1); _acb_vec_clear(u, top + 1)
            acb_clear(cur); acb_clear(w); acb_clear(term)
    finally:
        fmpz_clear(sn); fmpz_clear(spn); fmpz_clear(t); fmpz_clear(den); fmpz_clear(span); fmpz_clear(r)
        arb_clear(v); arb_clear(size); arb_clear(s); arb_clear(sigma); arb_clear(tmp); arb_clear(pi)
        arb_clear(lntwopi)


cdef ZetaSet zeta_set(alpha, a, int logs, slong P):
    """The zeta set of (alpha, a, logs, P), built once outside the lock; past MAX_ZETA_SETS the oldest goes."""
    key = (alpha, a, logs, P)
    with _LOCK:
        found = _ZETAS.get(key)
    if found is not None:
        return found
    cdef ZetaSet out = ZetaSet()
    cdef fmpz_t pn, pd, an, ad
    cdef double al = float(alpha)
    cdef slong failed
    fmpz_init(pn); fmpz_init(pd); fmpz_init(an); fmpz_init(ad)
    try:
        fmpz_set_str(pn, str(alpha.numerator).encode(), 10)
        fmpz_set_str(pd, str(alpha.denominator).encode(), 10)
        fmpz_set_str(an, str(a.numerator).encode(), 10)
        fmpz_set_str(ad, str(a.denominator).encode(), 10)
        with nogil:
            failed = zetas(out.v, pn, pd, an, ad, al, logs, P)
    finally:
        fmpz_clear(pn); fmpz_clear(pd); fmpz_clear(an); fmpz_clear(ad)
    if failed >= 0:
        raise ArithmeticError(
            f"the zeta value at {-alpha - failed} from {a} with {logs} logs has no digits at {P} bits"
        )
    with _LOCK:
        found = _ZETAS.get(key)
        if found is not None:
            return found
        if len(_ZETAS) >= MAX_ZETA_SETS:
            del _ZETAS[next(iter(_ZETAS))]
        _ZETAS[key] = out
    return out


cdef tuple checked_zeta(alpha, a, logs, prec):
    """The inputs as Fractions and ints, or ValueError where they leave the rule."""
    alpha, a, logs, prec = Fraction(alpha), Fraction(a), int(logs), int(prec)
    if not 2 <= prec <= MAX_PREC:
        raise ValueError(f"precision {prec} bits outside 2 to {MAX_PREC}")
    if not 0 <= logs <= MAX_LOGS:
        raise ValueError(f"a power of a log outside 0 to {MAX_LOGS}")
    if alpha < -1 or not 0 < a <= 1:
        raise ValueError(f"the zeta values of x^{alpha} from {a} need alpha >= -1 and 0 < a <= 1")
    return alpha, a, logs, prec


def hurwitz(alpha, a, logs, prec):
    """hurwitz(-alpha - m, a, logs), m < ZETAS, rounded to prec bits, as (mantissa, exponent) pairs."""
    alpha, a, logs, prec = checked_zeta(alpha, a, logs, prec)
    cdef ZetaSet z = zeta_set(alpha, a, logs, ((prec + GUARD + 63) // 64) * 64)
    cdef arb_t x
    cdef int m
    arb_init(x)
    try:
        out = []
        for m in range(VALUES):
            arb_set(x, z.v + m)
            nearest(x, prec)
            out.append(pair(x))
        return out
    finally:
        arb_clear(x)


cdef void product(arb_ptr c, arb_ptr x, arb_ptr rev, arb_ptr out, slong n, slong p) noexcept nogil:
    """c <- c x to n terms, each by arb_dot over the reversed copy rev of x."""
    cdef slong r
    for r in range(n):
        arb_set(rev + n - 1 - r, x + r)
    for r in range(n):
        arb_dot(out + r, NULL, 0, c, 1, rev + n - 1 - r, 1, r + 1, p)
    _arb_vec_set(c, out, n)


cdef void expansion(arb_ptr b, arb_ptr L, arb_ptr rev, arb_ptr out, slong n, const arb_t d, const arb_t e,
                    const arb_t logdu, int logs, slong p) noexcept nogil:
    """The Taylor coefficients in x of (1 + x / d)^e (log((d + x) / unit))^logs to n terms, as routes.expansion on the
    axis."""
    cdef slong r
    cdef arb_t t
    arb_init(t)
    arb_one(b)
    arb_set(t, e)
    for r in range(1, n):
        arb_mul(b + r, b + r - 1, t, p)
        arb_div_ui(b + r, b + r, r, p)
        arb_sub_ui(t, t, 1, p)
    if logs:
        arb_set(L, logdu)
        for r in range(1, n):
            arb_one(L + r)
            arb_div_ui(L + r, L + r, r, p)
            if r % 2 == 0:
                arb_neg(L + r, L + r)
        for r in range(logs):
            product(b, L, rev, out, n, p)
    arb_ui_div(t, 1, d, p)
    arb_one(L)
    for r in range(1, n):
        arb_mul(L, L, t, p)
        arb_mul(b + r, b + r, L, p)
    arb_clear(t)


cdef void lifted_expansion(arb_ptr b, arb_ptr L, arb_ptr rev, arb_ptr out, slong n, const arb_t d, const arb_t lift,
                           const arb_t e, const arb_t unit, int logs, slong p) noexcept nogil:
    """The Taylor coefficients in x of |1 + x / (d + i lift)|^e (log(|x + d + i lift| / unit))^logs to n terms, as
    routes.expansion off the axis: Gegenbauer polynomials C_r^(-e/2)(cos phi), phi = arg(d + i lift)."""
    cdef slong r
    cdef arb_t rho, c, mu, t, u
    arb_init(rho); arb_init(c); arb_init(mu); arb_init(t); arb_init(u)
    arb_hypot(rho, d, lift, p)
    arb_div(c, d, rho, p)
    arb_mul_2exp_si(mu, e, -1)
    arb_neg(mu, mu)
    arb_one(b)
    if n > 1:
        arb_mul(b + 1, mu, c, p)
        arb_mul_si(b + 1, b + 1, -2, p)
    for r in range(2, n):  # r b_r = -(2 cos (r + mu - 1) b_{r-1} + (r + 2 mu - 2) b_{r-2})
        arb_set_si(t, r - 1)
        arb_add(t, t, mu, p)
        arb_mul(t, t, c, p)
        arb_mul_2exp_si(t, t, 1)
        arb_mul(t, t, b + r - 1, p)
        arb_mul_2exp_si(u, mu, 1)
        arb_add_si(u, u, r - 2, p)
        arb_mul(u, u, b + r - 2, p)
        arb_add(t, t, u, p)
        arb_neg(t, t)
        arb_div_ui(b + r, t, r, p)
    if logs:
        arb_div(t, rho, unit, p)
        arb_log(L, t, p)
        arb_atan2(c, lift, d, p)
        for r in range(1, n):  # (-1)^(r + 1) cos(r phi) / r
            arb_mul_si(t, c, r, p)
            arb_sin_cos(u, L + r, t, p)
            arb_div_ui(L + r, L + r, r, p)
            if r % 2 == 0:
                arb_neg(L + r, L + r)
        for r in range(logs):
            product(b, L, rev, out, n, p)
    arb_inv(t, rho, p)
    arb_one(u)
    for r in range(1, n):
        arb_mul(u, u, t, p)
        arb_mul(b + r, b + r, u, p)
    arb_clear(rho); arb_clear(c); arb_clear(mu); arb_clear(t); arb_clear(u)


cdef bint cut_sum(arb_t total, arb_ptr c, arb_ptr v, slong length, slong prec, slong p) noexcept nogil:
    """routes.cut_sum over t_r = c_r v_r, r < length, every test on midpoints: True with the sum in total, False where
    routes.cut_sum gives None."""
    cdef arb_t t, last
    cdef arf_t e, envelope, peak, bound
    cdef bint falling = False, found = False
    cdef slong r
    arb_init(t); arb_init(last); arf_init(e); arf_init(envelope); arf_init(peak); arf_init(bound)
    arb_zero(total)
    arf_pos_inf(envelope)
    for r in range(length):
        arb_mul(t, c + r, v + r, p)
        if arf_cmpabs(arb_midref(t), arb_midref(last)) >= 0:
            arf_abs(e, arb_midref(t))
        else:
            arf_abs(e, arb_midref(last))
        arf_abs(bound, arb_midref(total))
        arf_mul_2exp_si(bound, bound, 1 - prec)
        if r >= MIN_TERMS and arf_cmp(e, bound) <= 0:
            if arf_cmp(e, envelope) <= 0:
                arb_add(total, total, t, p)
            arf_abs(bound, arb_midref(total))
            arf_mul_ui(bound, bound, HUMP, ARF_PREC_EXACT, ARF_RND_DOWN)
            found = arf_cmp(peak, bound) <= 0
            break
        if r >= MIN_TERMS and falling and arf_cmp(e, envelope) > 0:
            break
        falling = falling or (r > 1 and arf_cmp(e, envelope) < 0)
        arb_add(total, total, t, p)
        arb_set(last, t)
        if arf_cmpabs(arb_midref(t), peak) > 0:
            arf_abs(peak, arb_midref(t))
        if falling:
            if arf_cmp(e, envelope) < 0:
                arf_set(envelope, e)
        elif r:
            arf_set(envelope, e)
    arb_clear(t); arb_clear(last); arf_clear(e); arf_clear(envelope); arf_clear(peak); arf_clear(bound)
    return found


cdef list fractions_of(parts):
    """The far factors (d, e, logs, unit, lift[, shape]) as Fractions and ints, with the shape of checked_shape last."""
    out = []
    for part in parts:
        (d, e, lg, unit, lift), shape = split_shape(part, 5)
        d, e, lg, unit, lift = Fraction(d), Fraction(e), int(lg), Fraction(unit), Fraction(lift)
        out.append((d, e, lg, unit, lift, checked_shape(shape, e, lg, lift)))
    return out


cdef list checked_parts(parts):
    """The far factors (d, e, logs, unit, lift[, shape]) as fractions_of gives them, or ValueError where they leave the
    rule."""
    parts = fractions_of(parts)
    if len(parts) > MAX_PARTS:
        raise ValueError(f"{len(parts)} far factors, past MAX_PARTS = {MAX_PARTS}")
    if not all(0 <= part[2] <= MAX_LOGS for part in parts):
        raise ValueError(f"a power of a log outside 0 to {MAX_LOGS}")
    if any(part[4] < 0 for part in parts):
        raise ValueError("a far factor needs lift >= 0")
    if any((d <= 0 and not lift) or unit <= 0 for d, _, _, unit, lift, _ in parts):
        raise ValueError("a far factor needs unit > 0, and d > 0 on the axis")
    return parts


cdef tuple checked_series(parts, a, alpha, logs, sgn, prec):
    """The inputs as Fractions and ints, or ValueError where they leave the rule."""
    parts = checked_parts(parts)
    alpha, a, logs, prec = checked_zeta(alpha, a, logs, prec)
    if sgn not in {1, -1}:
        raise ValueError(f"sgn = {sgn} must be 1 or -1")
    return parts, alpha, a, logs, int(sgn), prec


cdef bint at_unit(d, lift, unit):
    """Whether |d + i lift| equals the unit exactly, where the log series of a far factor starts at x^1."""
    return d * d + lift * lift == unit * unit if lift else d == unit


def series(parts, a, alpha, logs, sgn, prec):
    """T_l, l < 20, of routes.series for the far factors (d, e, logs, unit, lift[, shape]), as (mantissa, exponent)
    pairs, None where the cut sum finds none."""
    parts, alpha, a, logs, sgn, prec = checked_series(parts, a, alpha, logs, sgn, prec)
    cdef int lead = sum(lg for d, _, lg, unit, lift, _ in parts if at_unit(d, lift, unit))
    if lead >= TERMS:
        return [None] * COUNT
    cdef ZetaSet z = zeta_set(alpha, a, logs, ((prec + GUARD + 63) // 64) * 64)
    cdef arb_ptr v = z.v
    cdef slong p = prec + GUARD, bits = prec, sg = sgn
    cdef int j, i, n = len(parts)
    cdef bint found[COUNT]
    cdef bint missing
    cdef slong length = FIRST_TERMS if lead < FIRST_TERMS and any(part[5] is not None for part in parts) else TERMS
    cdef int *lg = <int *> flint_malloc((n + 1) * sizeof(int))
    cdef arb_ptr d = _arb_vec_init(n + 1)
    cdef arb_ptr e = _arb_vec_init(n + 1)
    cdef arb_ptr logq = _arb_vec_init(n + 1)
    cdef arb_ptr logdu = _arb_vec_init(n + 1)
    cdef arb_ptr lift = _arb_vec_init(n + 1)
    cdef arb_ptr units = _arb_vec_init(n + 1)
    cdef int *kinds = <int *> flint_malloc((n + 1) * sizeof(int))
    cdef arb_ptr sh = _arb_vec_init(n + 1)
    cdef arb_ptr st = _arb_vec_init(n + 1)
    cdef arb_ptr sc = _arb_vec_init(n + 1)
    cdef arb_ptr c = _arb_vec_init(TERMS)
    cdef arb_ptr b = _arb_vec_init(TERMS)
    cdef arb_ptr L = _arb_vec_init(TERMS)
    cdef arb_ptr rev = _arb_vec_init(TERMS)
    cdef arb_ptr out = _arb_vec_init(TERMS)
    cdef arb_ptr sums = _arb_vec_init(COUNT)
    cdef arb_t scale, t
    arb_init(scale); arb_init(t)
    try:
        for j, (dd, ee, ll, unit, lf, shape) in enumerate(parts):
            exact(d + j, dd, p)
            exact(e + j, ee, p)
            exact(lift + j, lf, p)
            exact(units + j, unit, p)
            if not lf:
                exact(logq + j, dd / unit, p)
            lg[j] = ll
            kinds[j] = 0 if shape is None else shape[0]
            if shape is not None:
                exact(sh + j, shape[1], p)
                exact(st + j, shape[2], p)
                exact(sc + j, shape[3], p)
        for i in range(COUNT):
            found[i] = False
        with nogil:
            while True:
                # A sum found within the first terms decides from them alone, as it would at TERMS (M9d4, Section 8.41).
                _arb_vec_set(logdu, logq, n)
                for i in range(1, length):
                    arb_zero(c + i)
                arb_one(c)
                arb_one(scale)
                for j in range(n):
                    far_expansion(b, L, rev, out, t, length, d + j, lift + j, e + j, logdu + j, units + j, lg[j],
                                  kinds[j], sh + j, st + j, sc + j, p)
                    product(c, b, rev, out, length, p)
                    arb_mul(t, t, e + j, p)
                    arb_exp(t, t, p)
                    arb_mul(scale, scale, t, p)
                arb_mul_si(scale, scale, sg, p)
                missing = False
                for i in range(COUNT):
                    if not found[i]:
                        found[i] = cut_sum(sums + i, c + lead, v + i + lead, length - lead, bits, p)
                        arb_mul(sums + i, sums + i, scale, p)
                        nearest(sums + i, bits)
                        missing = missing or not found[i]
                if not missing or length == TERMS:
                    break
                length = TERMS
        return [pair(sums + i) if found[i] else None for i in range(COUNT)]
    finally:
        flint_free(lg); flint_free(kinds)
        _arb_vec_clear(d, n + 1); _arb_vec_clear(e, n + 1); _arb_vec_clear(logdu, n + 1); _arb_vec_clear(logq, n + 1)
        _arb_vec_clear(lift, n + 1); _arb_vec_clear(units, n + 1)
        _arb_vec_clear(sh, n + 1); _arb_vec_clear(st, n + 1); _arb_vec_clear(sc, n + 1)
        _arb_vec_clear(c, TERMS); _arb_vec_clear(b, TERMS); _arb_vec_clear(L, TERMS); _arb_vec_clear(rev, TERMS)
        _arb_vec_clear(out, TERMS); _arb_vec_clear(sums, COUNT)
        arb_clear(scale); arb_clear(t)


def taylor(parts, count, prec):
    """The first count Taylor coefficients in x of prod |1 + x / (d + i lift)|^e (log(|x + d + i lift| / unit))^logs over
    the far factors (d, e, logs, unit, lift[, shape]), a shape's of routes.shape_expansion, and the product of their
    values at d, as (mantissa, exponent) pairs rounded to prec bits: routes.taylor in Arb."""
    parts = checked_parts(parts)
    if not 1 <= count <= MAX_TAYLOR_TERMS:
        raise ValueError(f"{count} Taylor coefficients outside 1 to MAX_TAYLOR_TERMS = {MAX_TAYLOR_TERMS}")
    if not 2 <= prec <= MAX_PREC:
        raise ValueError(f"precision {prec} bits outside 2 to {MAX_PREC}")
    cdef slong p = prec + GUARD, bits = prec, n = count
    cdef int j, m = len(parts)
    cdef int *lg = <int *> flint_malloc((m + 1) * sizeof(int))
    cdef arb_ptr d = _arb_vec_init(m + 1)
    cdef arb_ptr e = _arb_vec_init(m + 1)
    cdef arb_ptr logdu = _arb_vec_init(m + 1)
    cdef arb_ptr lift = _arb_vec_init(m + 1)
    cdef arb_ptr units = _arb_vec_init(m + 1)
    cdef int *kinds = <int *> flint_malloc((m + 1) * sizeof(int))
    cdef arb_ptr sh = _arb_vec_init(m + 1)
    cdef arb_ptr st = _arb_vec_init(m + 1)
    cdef arb_ptr sc = _arb_vec_init(m + 1)
    cdef arb_ptr c = _arb_vec_init(n)
    cdef arb_ptr b = _arb_vec_init(n)
    cdef arb_ptr L = _arb_vec_init(n)
    cdef arb_ptr rev = _arb_vec_init(n)
    cdef arb_ptr out = _arb_vec_init(n)
    cdef arb_t scale, t
    arb_init(scale); arb_init(t)
    try:
        for j, (dd, ee, ll, unit, lf, shape) in enumerate(parts):
            exact(d + j, dd, p)
            exact(e + j, ee, p)
            exact(lift + j, lf, p)
            exact(units + j, unit, p)
            if not lf:
                exact(logdu + j, dd / unit, p)
            lg[j] = ll
            kinds[j] = 0 if shape is None else shape[0]
            if shape is not None:
                exact(sh + j, shape[1], p)
                exact(st + j, shape[2], p)
                exact(sc + j, shape[3], p)
        with nogil:
            arb_one(c)
            arb_one(scale)
            for j in range(m):
                far_expansion(b, L, rev, out, t, n, d + j, lift + j, e + j, logdu + j, units + j, lg[j], kinds[j],
                              sh + j, st + j, sc + j, p)
                product(c, b, rev, out, n, p)
                arb_mul(t, t, e + j, p)
                arb_exp(t, t, p)
                arb_mul(scale, scale, t, p)
            for j in range(n):
                nearest(c + j, bits)
            nearest(scale, bits)
        return [pair(c + j) for j in range(n)], pair(scale)
    finally:
        flint_free(lg); flint_free(kinds)
        _arb_vec_clear(d, m + 1); _arb_vec_clear(e, m + 1); _arb_vec_clear(logdu, m + 1)
        _arb_vec_clear(lift, m + 1); _arb_vec_clear(units, m + 1)
        _arb_vec_clear(sh, m + 1); _arb_vec_clear(st, m + 1); _arb_vec_clear(sc, m + 1)
        _arb_vec_clear(c, n); _arb_vec_clear(b, n); _arb_vec_clear(L, n); _arb_vec_clear(rev, n)
        _arb_vec_clear(out, n)
        arb_clear(scale); arb_clear(t)

cdef tuple checked_em(parts, terms, sgn, prec):
    """The inputs as Fractions and ints, or ValueError where they leave the rule."""
    parts = fractions_of(parts)
    if not 2 <= prec <= MAX_PREC:
        raise ValueError(f"precision {prec} bits outside 2 to {MAX_PREC}")
    if not 1 <= terms <= MAX_EM_TERMS:
        raise ValueError(f"{terms} terms outside 1 to MAX_EM_TERMS = {MAX_EM_TERMS}")
    if sgn not in {1, -1}:
        raise ValueError(f"sgn = {sgn} must be 1 or -1")
    if len(parts) > MAX_PARTS:
        raise ValueError(f"{len(parts)} factors, past MAX_PARTS = {MAX_PARTS}")
    if not all(0 <= part[2] <= MAX_LOGS for part in parts):
        raise ValueError(f"a power of a log outside 0 to {MAX_LOGS}")
    if any(part[4] < 0 for part in parts):
        raise ValueError("a factor needs lift >= 0")
    if any((d <= 0 and not lift) or unit <= 0 for d, _, _, unit, lift, _ in parts):
        raise ValueError("a factor needs unit > 0, and dist > 0 on the axis")
    return parts, int(terms), int(sgn), int(prec)


def em_tail(parts, terms, sgn, prec):
    """Tail_i, i < COUNT, of routes.euler_maclaurin: sgn S ((c_0 / 2 if i = 0) - sum_k B_2k / (2 k) c_(2k-1-i)), c the
    Taylor series at x0 of the factors (dist, e, logs, unit, lift[, shape]), dist = x0 - at, over S the product of their
    values at dist."""
    parts, terms, sgn, prec = checked_em(parts, terms, sgn, prec)
    cdef slong p = prec + GUARD, bits = prec, sg = sgn, K = terms, n = 2 * terms, k
    cdef int j, i, m = len(parts)
    cdef int *lg = <int *> flint_malloc((m + 1) * sizeof(int))
    cdef arb_ptr d = _arb_vec_init(m + 1)
    cdef arb_ptr e = _arb_vec_init(m + 1)
    cdef arb_ptr logdu = _arb_vec_init(m + 1)
    cdef arb_ptr lift = _arb_vec_init(m + 1)
    cdef arb_ptr units = _arb_vec_init(m + 1)
    cdef int *kinds = <int *> flint_malloc((m + 1) * sizeof(int))
    cdef arb_ptr sh = _arb_vec_init(m + 1)
    cdef arb_ptr st = _arb_vec_init(m + 1)
    cdef arb_ptr sc = _arb_vec_init(m + 1)
    cdef arb_ptr c = _arb_vec_init(n)
    cdef arb_ptr b = _arb_vec_init(n)
    cdef arb_ptr L = _arb_vec_init(n)
    cdef arb_ptr rev = _arb_vec_init(n)
    cdef arb_ptr out = _arb_vec_init(n)
    cdef arb_ptr bern = _arb_vec_init(K)
    cdef arb_ptr sums = _arb_vec_init(COUNT)
    cdef arb_t scale, t
    cdef arf_t tol, size, last
    arb_init(scale); arb_init(t); arf_init(tol); arf_init(size); arf_init(last)
    try:
        for j, (dd, ee, ll, unit, lf, shape) in enumerate(parts):
            exact(d + j, dd, p)
            exact(e + j, ee, p)
            exact(lift + j, lf, p)
            exact(units + j, unit, p)
            if not lf:
                exact(logdu + j, dd / unit, p)
            lg[j] = ll
            kinds[j] = 0 if shape is None else shape[0]
            if shape is not None:
                exact(sh + j, shape[1], p)
                exact(st + j, shape[2], p)
                exact(sc + j, shape[3], p)
        with nogil:
            arb_one(c)
            arb_one(scale)
            for j in range(m):
                far_expansion(b, L, rev, out, t, n, d + j, lift + j, e + j, logdu + j, units + j, lg[j], kinds[j],
                              sh + j, st + j, sc + j, p)
                if j:
                    _arb_poly_mullow(out, c, n, b, n, n, p)
                    _arb_vec_set(c, out, n)
                else:
                    _arb_vec_set(c, b, n)
                arb_mul(t, t, e + j, p)
                arb_exp(t, t, p)
                arb_mul(scale, scale, t, p)
            arb_mul_si(scale, scale, sg, p)
            for k in range(1, K + 1):
                arb_bernoulli_ui(bern + k - 1, 2 * k, p)
                arb_div_ui(bern + k - 1, bern + k - 1, 2 * k, p)
            arf_abs(tol, arb_midref(c))
            arf_mul_2exp_si(tol, tol, 1 - bits)
            for i in range(COUNT):  # stop after two terms below eps |w_0|, as routes.euler_maclaurin
                if i == 0:
                    arb_mul_2exp_si(sums, c, -1)
                arf_pos_inf(last)
                for k in range(max(1, (i + 2) // 2), K + 1):
                    arb_mul(t, bern + k - 1, c + 2 * k - 1 - i, p)
                    arb_sub(sums + i, sums + i, t, p)
                    arf_abs(size, arb_midref(t))
                    if arf_cmp(size, tol) < 0 and arf_cmp(last, tol) < 0:
                        break
                    arf_set(last, size)
                arb_mul(sums + i, sums + i, scale, p)
                nearest(sums + i, bits)
        return [pair(sums + i) for i in range(COUNT)]
    finally:
        flint_free(lg); flint_free(kinds)
        _arb_vec_clear(d, m + 1); _arb_vec_clear(e, m + 1); _arb_vec_clear(logdu, m + 1)
        _arb_vec_clear(lift, m + 1); _arb_vec_clear(units, m + 1)
        _arb_vec_clear(sh, m + 1); _arb_vec_clear(st, m + 1); _arb_vec_clear(sc, m + 1)
        _arb_vec_clear(c, n); _arb_vec_clear(b, n); _arb_vec_clear(L, n); _arb_vec_clear(rev, n); _arb_vec_clear(out, n)
        _arb_vec_clear(bern, K); _arb_vec_clear(sums, COUNT)
        arb_clear(scale); arb_clear(t); arf_clear(tol); arf_clear(size); arf_clear(last)


cdef void set_pair(arf_t out, z) except *:
    """A (mantissa, exponent) pair into an arf, exactly."""
    cdef fmpz_t man, exp
    fmpz_init(man); fmpz_init(exp)
    try:
        set_int(man, int(z[0]))
        set_int(exp, int(z[1]))
        arf_set_fmpz_2exp(out, man, exp)
    finally:
        fmpz_clear(man); fmpz_clear(exp)


cdef bint lu(arf_ptr a, slong n, slong *piv, slong p) noexcept nogil:
    """mpmath's LU_decomp of the n by n matrix a in place at p bits, rounded to nearest: its tolerance, the first of
    the largest scaled pivots, False where mpmath calls it numerically singular, and the last pivot checked for every n.
    """
    cdef arf_ptr t = _arf_vec_init(n)
    cdef arf_t tol, s, cur, best, f
    cdef slong i, j, k, l, at
    cdef bint ok = True
    arf_init(tol); arf_init(s); arf_init(cur); arf_init(best); arf_init(f)
    arf_zero(tol)
    for j in range(n):  # mnorm(A, 1) eps
        for i in range(n):
            arf_abs(t + i, a + i * n + j)
        arf_sum(s, t, n, p, ARF_RND_NEAR)
        if arf_cmp(s, tol) > 0:
            arf_set(tol, s)
    arf_mul_2exp_si(tol, tol, 1 - p)
    for j in range(n - 1):
        arf_zero(best)
        at = -1
        for k in range(j, n):
            for l in range(j, n):
                arf_abs(t + l - j, a + k * n + l)
            arf_sum(s, t, n - j, p, ARF_RND_NEAR)
            if arf_cmp(s, tol) <= 0:
                ok = False
                break
            arf_ui_div(cur, 1, s, p, ARF_RND_NEAR)
            arf_abs(f, a + k * n + j)
            arf_mul(cur, cur, f, p, ARF_RND_NEAR)
            if arf_cmp(cur, best) > 0:
                arf_set(best, cur)
                at = k
        if not ok or at < 0:
            ok = False
            break
        piv[j] = at
        if at != j:
            for l in range(n):
                arf_swap(a + j * n + l, a + at * n + l)
        arf_abs(f, a + j * n + j)
        if arf_cmp(f, tol) <= 0:
            ok = False
            break
        for i in range(j + 1, n):
            arf_div(a + i * n + j, a + i * n + j, a + j * n + j, p, ARF_RND_NEAR)
            for k in range(j + 1, n):
                arf_mul(f, a + i * n + j, a + j * n + k, p, ARF_RND_NEAR)
                arf_sub(a + i * n + k, a + i * n + k, f, p, ARF_RND_NEAR)
    if ok:
        arf_abs(f, a + n * n - 1)
        ok = arf_cmp(f, tol) > 0
    _arf_vec_clear(t, n)
    arf_clear(tol); arf_clear(s); arf_clear(cur); arf_clear(best); arf_clear(f)
    return ok


cdef void determinant(arf_t out, arf_ptr a, slong n, slong p) noexcept nogil:
    """|prod a_ii| of LU factors, each product rounded to nearest at p bits, as fprod."""
    cdef slong i
    arf_one(out)
    for i in range(n):
        arf_mul(out, out, a + i * n + i, p, ARF_RND_NEAR)
    arf_abs(out, out)


cdef void forward(arf_ptr b, arf_ptr a, slong *piv, slong n, slong p) noexcept nogil:
    """mpmath's L_solve: b swapped by the pivots, then b_i -= L_ij b_j at p bits."""
    cdef arf_t t
    cdef slong i, j
    arf_init(t)
    for i in range(n - 1):
        if piv[i] != i:
            arf_swap(b + i, b + piv[i])
    for i in range(1, n):
        for j in range(i):
            arf_mul(t, a + i * n + j, b + j, p, ARF_RND_NEAR)
            arf_sub(b + i, b + i, t, p, ARF_RND_NEAR)
    arf_clear(t)


cdef void backward(arf_ptr x, arf_ptr a, slong n, slong p) noexcept nogil:
    """mpmath's U_solve: x_i -= U_ij x_j, then x_i /= U_ii, at p bits."""
    cdef arf_t t
    cdef slong i, j
    arf_init(t)
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n):
            arf_mul(t, a + i * n + j, x + j, p, ARF_RND_NEAR)
            arf_sub(x + i, x + i, t, p, ARF_RND_NEAR)
        arf_div(x + i, x + i, a + i * n + i, p, ARF_RND_NEAR)
    arf_clear(t)


cdef void gram(arf_ptr g, arf_ptr a, slong r, slong c, slong p) noexcept nogil:
    """A A^T of the r by c matrix a, each entry an exact dot product rounded once to nearest at p bits, as fdot."""
    cdef arf_ptr t = _arf_vec_init(c)
    cdef slong i, j, k
    for i in range(r):
        for k in range(i, r):
            for j in range(c):
                arf_mul(t + j, a + i * c + j, a + k * c + j, ARF_PREC_EXACT, ARF_RND_DOWN)
            arf_sum(g + i * r + k, t, c, p, ARF_RND_NEAR)
            if k != i:
                arf_set(g + k * r + i, g + i * r + k)
    _arf_vec_clear(t, c)


cdef void transposed(arf_ptr out, arf_ptr a, arf_ptr y, slong r, slong c, slong p) noexcept nogil:
    """A^T y of the r by c matrix a, each an exact dot product rounded once to nearest at p bits."""
    cdef arf_ptr t = _arf_vec_init(r)
    cdef slong i, j
    for j in range(c):
        for i in range(r):
            arf_mul(t + i, a + i * c + j, y + i, ARF_PREC_EXACT, ARF_RND_DOWN)
        arf_sum(out + j, t, r, p, ARF_RND_NEAR)
    _arf_vec_clear(t, r)


cdef bint scale(arf_ptr a, arf_ptr s, slong r, slong c, slong p) noexcept nogil:
    """Each row of a divided by its largest absolute entry, which s keeps, rounded to nearest at p bits; False where a
    row is zero."""
    cdef slong i, j
    for i in range(r):
        arf_zero(s + i)
        for j in range(c):
            if arf_cmpabs(a + i * c + j, s + i) > 0:
                arf_abs(s + i, a + i * c + j)
        if arf_is_zero(s + i):
            return False
        for j in range(c):
            arf_div(a + i * c + j, a + i * c + j, s + i, p, ARF_RND_NEAR)
    return True


cdef void entries(arf_ptr a, list rows, list nodes, list kinds, slong bits) except *:
    """x^m times routes.value of the row's factor at each node x, each rounded once to nearest at bits, for rows
    (index into kinds or -1, m); the factors' weights run at bits + 20 from the exact gaps x - at."""
    cdef slong r = len(rows), c = len(nodes), i, j, k, hit = -1, p = bits + GUARD
    cdef Sum S
    cdef fmpz *xn = _fmpz_vec_init(c)
    cdef fmpz *xd = _fmpz_vec_init(c)
    cdef fmpz *gn = _fmpz_vec_init(c)
    cdef fmpz *gd = _fmpz_vec_init(c)
    cdef arb_ptr w = _arb_vec_init(max(1, len(kinds) * c))  # each factor's weight at each node
    cdef slong *which = <slong *>flint_malloc(r * sizeof(slong))
    cdef ulong *power = <ulong *>flint_malloc(r * sizeof(ulong))
    cdef fmpz_t tn, td
    cdef arb_t v
    fmpz_init(tn); fmpz_init(td); arb_init(v)
    try:
        for j, x in enumerate(nodes):
            set_int(xn + j, x.numerator)
            set_int(xd + j, x.denominator)
        for i, (kind, m) in enumerate(rows):
            which[i], power[i] = kind, m
        for k, part in enumerate(kinds):
            S.prec, S.sgn, S.hit = p, 1, 0
            open_rest(&S, 1)
            try:
                fill_rest(&S, [part], p)
                for j, x in enumerate(nodes):
                    g = x - part[0]
                    set_int(gn + j, g.numerator)
                    set_int(gd + j, g.denominator)
                with nogil:
                    for j in range(c):
                        if fmpz_is_zero(gn + j):
                            arb_zero(S.gap)
                        else:
                            arb_fmpz_div_fmpz(S.gap, gn + j, gd + j, p)
                            arb_get_mid_arb(S.gap, S.gap)
                        if not gap_weight(&S, S.gap, w + k * c + j):
                            hit = j
                            break
            finally:
                clear_rest(&S)
            if hit >= 0:
                raise ValueError(
                    f"a node at {nodes[hit]} lies on a point with exponent {part[1]}, where the weight is infinite",
                )
        with nogil:
            for i in range(r):
                for j in range(c):
                    fmpz_pow_ui(tn, xn + j, power[i])
                    fmpz_pow_ui(td, xd + j, power[i])
                    if which[i] < 0:
                        arf_fmpz_div_fmpz(a + i * c + j, tn, td, bits, ARF_RND_NEAR)
                        continue
                    arb_fmpz_div_fmpz(v, tn, td, p)
                    arb_mul(v, v, w + which[i] * c + j, p)
                    nearest(v, bits)
                    arf_set(a + i * c + j, arb_midref(v))
    finally:
        _fmpz_vec_clear(xn, c); _fmpz_vec_clear(xd, c); _fmpz_vec_clear(gn, c); _fmpz_vec_clear(gd, c)
        _arb_vec_clear(w, max(1, len(kinds) * c))
        flint_free(which); flint_free(power)
        fmpz_clear(tn); fmpz_clear(td); arb_clear(v)


cdef class System:
    """A linear system of weights from system, factored: its entries at prec bits, scaled or not, the LU factors of
    the square system or of its Gram matrix at prec + 10 bits, and the scales of its rows."""

    cdef slong r, c, prec
    cdef bint scaled
    cdef arf_ptr a
    cdef arf_ptr lu
    cdef arf_ptr s
    cdef slong *piv

    def __dealloc__(self):
        if self.a != NULL:
            _arf_vec_clear(self.a, self.r * self.c)
        if self.lu != NULL:
            _arf_vec_clear(self.lu, self.r * self.r)
        if self.s != NULL:
            _arf_vec_clear(self.s, self.r)
        if self.piv != NULL:
            flint_free(self.piv)

    @property
    def scales(self):
        """The largest absolute entry of each row as (mantissa, exponent) pairs, 1 where the rows are not scaled."""
        return [arf_pair(self.s + i) if self.scaled else (1, 0) for i in range(self.r)]

    def solve(self, z):
        """The weights for the moments z of each row as (mantissa, exponent) pairs: at prec + 10 bits for a square
        system and at prec for others, as mpmath's lu_solve and its minimum-norm product."""
        z = list(z)
        if len(z) != self.r:
            raise ValueError(f"{len(z)} pairs for {self.r} rows")
        cdef slong n = self.r, i, q = self.prec + 10
        cdef arf_ptr b = _arf_vec_init(n)
        cdef arf_ptr out = NULL
        try:
            for i in range(n):
                set_pair(b + i, z[i])
            with nogil:
                for i in range(n):
                    arf_neg(b + i, b + i)
                    if self.scaled:
                        arf_set_round(b + i, b + i, q, ARF_RND_NEAR)
                        arf_div(b + i, b + i, self.s + i, q, ARF_RND_NEAR)
                    else:
                        arf_set_round(b + i, b + i, self.prec, ARF_RND_NEAR)
                forward(b, self.lu, self.piv, n, q)
                backward(b, self.lu, n, q)
            if self.r == self.c:
                return [arf_pair(b + i) for i in range(n)]
            out = _arf_vec_init(self.c)
            with nogil:
                transposed(out, self.a, b, self.r, self.c, self.prec)
            return [arf_pair(out + i) for i in range(self.c)]
        finally:
            _arf_vec_clear(b, n)
            if out != NULL:
                _arf_vec_clear(out, self.c)


cdef tuple checked_system(rows, nodes, prec, check, moved):
    """The inputs of system: rows as (index of their factor or -1, m), the nodes as Fractions, the distinct factors as
    checked_rest gives them, or ValueError where they leave the rule."""
    if not 2 <= prec <= MAX_PREC:
        raise ValueError(f"precision {prec} bits outside 2 to {MAX_PREC}")
    if not 0 <= check <= MAX_PREC:
        raise ValueError(f"a check of {check} bits outside 0 to {MAX_PREC}")
    moved = float(moved)
    if not 0 <= moved < math.inf:
        raise ValueError(f"a relative move of {moved} outside 0 to inf")
    nodes = [Fraction(x) for x in nodes]
    if not 1 <= len(nodes) <= MAX_SYSTEM:
        raise ValueError(f"{len(nodes)} nodes outside 1 to MAX_SYSTEM = {MAX_SYSTEM}")
    rows = list(rows)
    if not 1 <= len(rows) <= len(nodes):
        raise ValueError(f"{len(rows)} rows outside 1 to the {len(nodes)} nodes")
    kinds, index, out = [], {}, []
    for part, m in rows:
        m = int(m)
        if not 0 <= m <= MAX_SYSTEM:
            raise ValueError(f"a power {m} outside 0 to {MAX_SYSTEM}")
        if part is None:
            out.append((-1, m))
            continue
        key = tuple(part)
        if key not in index:
            index[key] = len(kinds)
            kinds.append(checked_rest([key])[0])
        out.append((index[key], m))
    return out, nodes, kinds, int(prec), int(check), moved


def system(rows, nodes, prec, check, moved):
    """The linear system of the rows (part, m) on the nodes, factored, or None where it is singular: x^m, times
    routes.value of part where not None, a tuple (at, alpha, logs, unit, lift, odd) of head.

    With check > 0 the rows are scaled by their largest entry, and a square system whose determinant moves by more
    than moved relative at prec + check bits is singular, as solve.solver; with check 0 they are not, as solve.solve.
    """
    rows, nodes, kinds, prec, check, moved = checked_system(rows, nodes, prec, check, moved)
    cdef slong r = len(rows), c = len(nodes), i, P = prec, C = check
    cdef double mv = moved
    cdef bint ok
    cdef System out = System.__new__(System)
    out.r, out.c, out.prec, out.scaled = r, c, P, C > 0
    out.a = _arf_vec_init(r * c)
    out.lu = _arf_vec_init(r * r)
    out.s = _arf_vec_init(r)
    out.piv = <slong *>flint_malloc(r * sizeof(slong))
    entries(out.a, rows, nodes, kinds, P)
    with nogil:
        ok = C == 0 or scale(out.a, out.s, r, c, P)
        if ok:
            if r == c:
                for i in range(r * r):
                    arf_set(out.lu + i, out.a + i)
            else:
                gram(out.lu, out.a, r, c, P)
            ok = lu(out.lu, r, out.piv, P + 10)
    if ok and r == c and C > 0:
        ok = moves_little(out, rows, nodes, kinds, C, mv)
    return out if ok else None


cdef bint moves_little(System out, list rows, list nodes, list kinds, slong C, double mv) except -1:
    """Whether the determinant of a square scaled system moves by at most mv relative at C more bits (spec 9.4)."""
    cdef slong n = out.r, P = out.prec, i
    cdef arf_ptr fine_a = _arf_vec_init(n * n)
    cdef arf_ptr coarse_a = _arf_vec_init(n * n)
    cdef arf_ptr s = _arf_vec_init(n)
    cdef slong *piv = <slong *>flint_malloc(n * sizeof(slong))
    cdef arf_t fine, coarse, bound
    cdef bint ok
    arf_init(fine); arf_init(coarse); arf_init(bound)
    try:
        entries(fine_a, rows, nodes, kinds, P + C)
        with nogil:
            ok = scale(fine_a, s, n, n, P + C) and lu(fine_a, n, piv, P + C)
            if ok:
                determinant(fine, fine_a, n, P + C)
                for i in range(n * n):
                    arf_set(coarse_a + i, out.a + i)
                ok = lu(coarse_a, n, piv, P)
            if ok:
                determinant(coarse, coarse_a, n, P)
                arf_sub(coarse, coarse, fine, P, ARF_RND_NEAR)
                arf_abs(coarse, coarse)
                arf_set_d(bound, mv)
                arf_mul(bound, bound, fine, P, ARF_RND_NEAR)
                ok = arf_cmp(coarse, bound) <= 0
        return ok
    finally:
        _arf_vec_clear(fine_a, n * n); _arf_vec_clear(coarse_a, n * n); _arf_vec_clear(s, n)
        flint_free(piv)
        arf_clear(fine); arf_clear(coarse); arf_clear(bound)
