

from .helper cimport shared_ptr


########################################################################################################################
# In principle these MPFR functions are directly exposed when cimporting this *.pxd,
# but it's not recommended to use them, rather the defined functions below them.
cdef extern from "mpfr.h":
    ctypedef struct __mpfr_struct:
        pass
    ctypedef int mpfr_rnd_t
    ctypedef int mpfr_prec_t
    
ctypedef __mpfr_struct mpf

cdef mpfr_prec_t get_prec(const mpf* x) nogil
cdef void set_prec(mpf* x, mpfr_prec_t prec) nogil
cdef void init2(mpf* x, mpfr_prec_t prec) nogil

cdef void set(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef void set_d(mpf* rop, double op, mpfr_rnd_t rnd = ?) nogil
cdef void set_si(mpf* rop, long int op, mpfr_rnd_t rnd = ?) nogil
cdef void set_zero(mpf* rop, int sign) nogil
cdef void set_inf(mpf* rop, int sign) nogil

cdef void add(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = ?) nogil
cdef void add_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd = ?) nogil
cdef void sub(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = ?) nogil
cdef void sub_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd = ?) nogil
cdef void mul(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = ?) nogil
cdef void mul_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd = ?) nogil
cdef void mul_d(mpf* rop, const mpf* op1, double op2, mpfr_rnd_t rnd = ?) nogil
cdef void div(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = ?) nogil
cdef void div_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd = ?) nogil

cdef int min(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = ?) nogil
cdef int max(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = ?) nogil
cdef int clamp(mpf* rop, const mpf* op1, const mpf* op2, const mpf* op3, mpfr_rnd_t rnd = ?) nogil

cdef void abs(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef void sqr(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef void sqrt(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef int cos(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef int exp(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef int expm1(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef int sinh(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef int cosh(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef int tanh(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef int log(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef int log2(mpf* rop, const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef int fac_ui(mpf* rop, unsigned long int op, mpfr_rnd_t rnd = ?) nogil
cdef int pow(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = ?) nogil
cdef int pow_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd = ?) nogil
cdef int fma(mpf* rop, const mpf* op1, const mpf* op2, const mpf* op3, mpfr_rnd_t rnd = ?) nogil

cdef int cmp(mpf* op1, mpf* op2) nogil
cdef int zero_p(const mpf* op) nogil
cdef int number_p(const mpf* op) nogil

cdef int const_pi(mpf* rop, mpfr_rnd_t rnd = ?) nogil

cdef double get_d(const mpf* op, mpfr_rnd_t rnd = ?) nogil
cdef void clear(mpf* x) nogil

cdef mpf* malloc_init2_arr(size_t nn, mpfr_prec_t prec) nogil
cdef int clear_free_arr(mpf* arr, size_t nn) nogil
cdef int set_prec_arr(mpf* arr, size_t nn, mpfr_prec_t prec) nogil

cdef int prec_sum_gtd(const mpf* terms, size_t nn, mpf* sumOut = ?) nogil
cdef int eval_poly(const mpf* coeffs, size_t nn, const mpf* xx, mpf* res, int pow0 = ?) nogil
cdef int prec_poly_gtd(const mpf* terms, size_t nn, const mpf* xx, mpf* resOut = ?) nogil

cdef mpf* copy_arr(const mpf* terms, size_t nn, mpfr_prec_t prec = ?, mpfr_rnd_t rnd = ?) nogil
cdef int copyTo_arr(size_t nn, const mpf* arr1, int inc1, mpf* arr2, int inc2, mpfr_rnd_t rnd = ?) nogil
cdef int sum(mpf* out, const mpf* terms, size_t nn, mpfr_rnd_t rnd = ?) nogil
cdef int asum(mpf* out, const mpf* terms, size_t nn, mpfr_rnd_t rnd = ?) nogil


cdef shared_ptr[mpf] sp_mpf_empty(size_t nn, mpfr_prec_t prec) nogil
cdef shared_ptr[mpf] mpf_ptr_to_sp(mpf* ptr, size_t nn) nogil



########################################################################################################################
# Complex functions

cdef extern from "mpc.h":
    ctypedef struct __mpc_struct:
        pass
    ctypedef int mpc_rnd_t
    
ctypedef __mpc_struct mpc



