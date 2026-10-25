from libc.stdint cimport int64_t

cdef extern from *:
    """
    #include <stdint.h>
    /* n/d in lowest terms with d > 0; d == 0 marks a value past int64, which the Fraction holds. */
    typedef struct { int64_t n; int64_t d; } q_t;
    #define Q_MAX ((__int128)INT64_MAX)
    static inline __int128 q_gcd(__int128 a, __int128 b) {
        if (a < 0) a = -a;
        while (b) { __int128 t = a % b; a = b; b = t; }
        return a;
    }
    static inline q_t q_norm(__int128 n, __int128 d) {  /* d > 0 */
        q_t out = {0, 0};
        __int128 g = q_gcd(n, d);
        if (g > 1) { n /= g; d /= g; }
        if (n > Q_MAX || n < -Q_MAX || d > Q_MAX) return out;
        out.n = (int64_t)n; out.d = (int64_t)d;
        return out;
    }
    static inline q_t q_add(q_t a, q_t b) {
        q_t bad = {0, 0};
        if (!a.d || !b.d) return bad;
        if (a.d == b.d) return q_norm((__int128)a.n + b.n, a.d);
        return q_norm((__int128)a.n * b.d + (__int128)b.n * a.d, (__int128)a.d * b.d);
    }
    static inline q_t q_neg(q_t a) { a.n = -a.n; return a; }  /* n is never INT64_MIN */
    static inline int q_cmp(q_t a, q_t b) {  /* a.d and b.d nonzero */
        __int128 l = (__int128)a.n * b.d, r = (__int128)b.n * a.d;
        return (l > r) - (l < r);
    }
    static inline Py_hash_t h_load(Py_hash_t *p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
    static inline void h_store(Py_hash_t *p, Py_hash_t h) { __atomic_store_n(p, h, __ATOMIC_RELAXED); }
    """
    ctypedef struct q_t:
        int64_t n
        int64_t d
    q_t q_add(q_t a, q_t b) noexcept nogil
    q_t q_neg(q_t a) noexcept nogil
    int q_cmp(q_t a, q_t b) noexcept nogil
    Py_hash_t h_load(Py_hash_t *p) noexcept nogil
    void h_store(Py_hash_t *p, Py_hash_t h) noexcept nogil


cdef class Factor:
    cdef readonly object alpha, at, unit, lift
    cdef readonly int logs
    cdef readonly bint odd
    cdef q_t qa, qat, qu, ql
    cdef Py_hash_t hashed  # 0 until hashed


cdef class Problem


cdef class Earlier:
    cdef readonly Factor factor
    cdef readonly tuple sides, stencil, lifted, outside, families, settled
    cdef readonly Py_ssize_t k, extra
    cdef readonly Problem problem
    cdef readonly bint carried


cdef class Problem:
    cdef readonly Factor factor, family
    cdef readonly object theta
    cdef readonly tuple sides, earlier, outside, lifted
    cdef readonly str kind
    cdef tuple whole_, product_, logged_
    cdef str key_
    cdef tuple whole_get(self)
    cdef tuple product_get(self)
    cdef tuple logged_get(self)
    cdef str key_get(self)
    cdef str compute_kind(self)


cpdef check_convergent(factor, sides)
cpdef tuple check_families(factors)
cpdef tuple check_lifted(factors)
cpdef tuple merge(factors)
