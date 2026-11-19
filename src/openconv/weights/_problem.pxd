from openconv._core.ratio cimport q_add, q_cmp, q_neg, q_t


cdef extern from *:
    """
    static inline Py_hash_t h_load(Py_hash_t *p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
    static inline void h_store(Py_hash_t *p, Py_hash_t h) { __atomic_store_n(p, h, __ATOMIC_RELAXED); }
    """
    Py_hash_t h_load(Py_hash_t *p) noexcept nogil
    void h_store(Py_hash_t *p, Py_hash_t h) noexcept nogil


cdef class Factor:
    cdef readonly object alpha, at, unit, lift, shape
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
