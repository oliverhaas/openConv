
from openChargeState.utility.helper cimport malloc, free, log2 as cmath_log2, co



cdef extern from "mpfr.h":
    mpfr_prec_t MPFR_PREC_MIN
    mpfr_rnd_t MPFR_RNDN
    
    mpfr_prec_t mpfr_get_prec(const mpf* x) nogil
    void mpfr_set_prec(mpf* x, mpfr_prec_t prec) nogil
    void mpfr_init2(mpf* x, mpfr_prec_t prec) nogil
    void mpfr_inits2(mpfr_prec_t prec, mpf* x, ...) nogil
    
    void mpfr_set(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    void mpfr_set_d(mpf* rop, double op, mpfr_rnd_t rnd) nogil
    void mpfr_set_si(mpf* rop, long int op, mpfr_rnd_t rnd) nogil
    void mpfr_set_zero(mpf* rop, int sign) nogil
    void mpfr_set_inf(mpf* rop, int sign) nogil
    
    void mpfr_add(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd) nogil
    void mpfr_add_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd) nogil
    void mpfr_sub(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd) nogil
    void mpfr_sub_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd) nogil
    void mpfr_mul(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd) nogil
    void mpfr_mul_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd) nogil
    void mpfr_mul_d(mpf* rop, const mpf* op1, double op2, mpfr_rnd_t rnd) nogil
    void mpfr_div(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd) nogil
    void mpfr_div_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd) nogil

    int mpfr_min(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd) nogil
    int mpfr_max(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd) nogil
    void mpfr_abs(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    void mpfr_sqr(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    void mpfr_sqrt(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    int mpfr_cos(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    int mpfr_exp(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    int mpfr_expm1(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    int mpfr_sinh(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    int mpfr_cosh(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    int mpfr_tanh(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    int mpfr_log(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    int mpfr_log2(mpf* rop, const mpf* op, mpfr_rnd_t rnd) nogil
    int mpfr_fac_ui(mpf* rop, unsigned long int op, mpfr_rnd_t rnd) nogil
    int mpfr_pow(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd) nogil
    int mpfr_pow_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd) nogil
    int mpfr_sum(mpf* rop, const mpf* tab[], unsigned long int n, mpfr_rnd_t rnd) nogil
    int mpfr_fma(mpf* rop, const mpf* op1, const mpf* op2, const mpf* op3, mpfr_rnd_t rnd) nogil
    
    int mpfr_const_pi(mpf* rop, mpfr_rnd_t rnd) nogil

    int mpfr_cmp(mpf* op1, mpf* op2) nogil
    int mpfr_zero_p(const mpf* op) nogil
    int mpfr_number_p(const mpf* op) nogil
    
    double mpfr_get_d(const mpf* op, mpfr_rnd_t rnd) nogil
    void mpfr_clear(mpf* x) nogil
    void mpfr_clears(mpf* x, ...) nogil

cdef extern from "mpc.h":
    ctypedef __mpc_struct* mpc_ptr
    mpc_rnd_t MPC_RNDNN
    
    void mpc_real(mpf* rop, const mpc_ptr op, mpfr_rnd_t rnd) nogil
    void mpc_imag(mpf* rop, const mpc_ptr op, mpfr_rnd_t rnd) nogil

    void mpc_add(mpc_ptr rop, const mpc_ptr op1, const mpc_ptr op2, mpc_rnd_t rnd) nogil
    void mpc_sub(mpc_ptr rop, const mpc_ptr op1, const mpc_ptr op2, mpc_rnd_t rnd) nogil
    void mpc_mul(mpc_ptr rop, const mpc_ptr op1, const mpc_ptr op2, mpc_rnd_t rnd) nogil
########################################################################################################################
# Whole lotta wrapper functions

# NOTE regarding data type mpf, mpfr_t, __struct_mpfr:
# By my current knowledge MPFR is really unclean/weird regarding the data type
# definitions (e.g. docs use mpfr_t in a lot of places when the header says mpf*).
# I use slightly altered definitions (mpf is __mpfr_struct, etc.) which maybe are
# more tedious to use at a first glance, but much cleaner.

# NOTE regarding inits2 and clears:
# I don't expose those functions since they are somewhat problematic
# with the varargs. I often use arrays of mpf/__struct_mpfr anyway; see below.
# I sometimes use them inside this module though.
# I don't import init, inits and set_default_prec either, since I wanna
# avoid doing thread unsafe stuff (as I understand the matter, anyway).
# Just use init2 (or maybe inits2 in this module) with explicit precision as parameter.

# NOTE regarding rounding:
# I just simplified stuff by assuming nearest rounding as default; I never use anything else anyway.

cdef mpfr_prec_t get_prec(const mpf* x) nogil:
    return mpfr_get_prec(x)

cdef void set_prec(mpf* x, mpfr_prec_t prec) nogil:
    mpfr_set_prec(x, prec)

cdef void init2(mpf* x, mpfr_prec_t prec) nogil:
    mpfr_init2(x, prec)

cdef void set(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_set(rop, op, rnd)
    
cdef void set_d(mpf* rop, double op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_set_d(rop, op, rnd)
    
cdef void set_si(mpf* rop, long int op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_set_si(rop, op, rnd)
    
cdef void set_zero(mpf* rop, int sign) nogil:
    mpfr_set_zero(rop, sign)

cdef void set_inf(mpf* rop, int sign) nogil:
    mpfr_set_inf(rop, sign)

cdef void add(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_add(rop, op1, op2, rnd)

cdef void add_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_add_si(rop, op1, op2, rnd)
    
cdef void sub(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_sub(rop, op1, op2, rnd)

cdef void sub_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_sub_si(rop, op1, op2, rnd)

cdef void mul(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_mul(rop, op1, op2, rnd)
    
cdef void mul_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_mul_si(rop, op1, op2, rnd)
    
cdef void mul_d(mpf* rop, const mpf* op1, double op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_mul_d(rop, op1, op2, rnd)
    
cdef void div(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_div(rop, op1, op2, rnd)

cdef void div_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_div_si(rop, op1, op2, rnd)

cdef int min(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_min(rop, op1, op2, rnd)
    
cdef int max(mpf* rop, const mpf* op1, const mpf* op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_max(rop, op1, op2, rnd)
    
cdef void abs(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_abs(rop, op, rnd)
    
cdef void sqr(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_sqr(rop, op, rnd)

cdef void sqrt(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_sqrt(rop, op, rnd)

cdef int cos(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_cos(rop, op, rnd)
    
cdef int exp(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_exp(rop, op, rnd)
    
cdef int expm1(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_expm1(rop, op, rnd)

cdef int sinh(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_sinh(rop, op, rnd)
    
cdef int cosh(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_cosh(rop, op, rnd)

cdef int tanh(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_tanh(rop, op, rnd)

cdef int log(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_log(rop, op, rnd)

cdef int log2(mpf* rop, const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_log2(rop, op, rnd)

cdef int fac_ui(mpf* rop, unsigned long int op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_fac_ui(rop, op, rnd)

cdef int pow(mpf* rop, const mpf* op1, const mpf*  op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_pow(rop, op1, op2, rnd)

cdef int pow_si(mpf* rop, const mpf* op1, long int op2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_pow_si(rop, op1, op2, rnd)

cdef int fma(mpf* rop, const mpf* op1, const mpf* op2, const mpf* op3, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_fma(rop, op1, op2, op3, rnd)

cdef int const_pi(mpf* rop, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_const_pi(rop, rnd)

cdef int cmp(mpf* op1, mpf* op2) nogil:
    return mpfr_cmp(op1, op2)

cdef int zero_p(const mpf* op) nogil:
    return mpfr_zero_p(op)

cdef int number_p(const mpf* op) nogil:
    return mpfr_number_p(op)

cdef double get_d(const mpf* op, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    return mpfr_get_d(op, rnd)

cdef void clear(mpf* x) nogil:
    mpfr_clear(x)




########################################################################################################################

# Note that I assume same precision for the whole array for simplicity, always.
cdef mpf* malloc_init2_arr(size_t nn, mpfr_prec_t prec) nogil:

    cdef int ii
    cdef mpf* ret
        
    ret = <mpf*> malloc(nn*sizeof(mpf))
    for ii in range(nn):
        mpfr_init2(&ret[ii], prec)
    
    return ret


cdef int clear_free_arr(mpf* arr, size_t nn) nogil:

    cdef int ii
        
    for ii in range(nn):
        mpfr_clear(&arr[ii])
    free(arr)
    
    return co.success


# Copy array.
cdef mpf* copy_arr(const mpf* terms, size_t nn, mpfr_prec_t prec = 0, mpfr_rnd_t rnd = MPFR_RNDN) nogil:

    cdef:
        mpf* arrCpy
        int ii
    
    # Zero precision assumes we want same precision.
    # Assumes array has same precision for all entries.
    if prec == 0:
        prec = mpfr_get_prec(&terms[0])
    
    arrCpy = malloc_init2_arr(nn, prec)
    for ii in range(nn):
        mpfr_set(&arrCpy[ii], &terms[ii], rnd)
    
    return arrCpy


# I don't use the same conventions as BLAS for negative increments here, for now.
# If I start using negative increments I should decide how I want to do it. TODO.
cdef int copyTo_arr(size_t nn, const mpf* arr1, int inc1, mpf* arr2, int inc2, mpfr_rnd_t rnd = MPFR_RNDN) nogil:

    cdef int ii
    
    for ii in range(nn):
        mpfr_set(&arr2[ii*inc2], &arr1[ii*inc1], rnd)
    
    return co.success

# Calculate sum of an array.
# I don't expose the MPFR one directly since it's kinda inconvenient in my opinion
# This one can deal with "normal" pointers to data (mpf*).
cdef int sum(mpf* out, const mpf* terms, size_t nn, mpfr_rnd_t rnd = MPFR_RNDN) nogil:

    cdef:
        mpf** ptrs      # TODO should be const, but not sure how to do it properly for now.
        int ii
    
    ptrs = <mpf**> malloc(nn*sizeof(mpf*))
    mpfr_set_zero(out, 1)
    for ii in range(nn):
        ptrs[ii] = <mpf*> &terms[ii]
    mpfr_sum(out, ptrs, nn, rnd)
    
    # Free all variables
    free(ptrs)
    
    return co.success


# Calculate absolute sum of an array.
cdef int asum(mpf* out, const mpf* terms, size_t nn, mpfr_rnd_t rnd = MPFR_RNDN) nogil:

    cdef mpf tmp
    cdef int ii
    
    mpfr_set_zero(out, 1)
    if nn == 0:
        return co.success
    mpfr_init2(&tmp, mpfr_get_prec(out))
    
    # Sum the absolute value of the terms
    for ii in range(nn):
        mpfr_abs(&tmp, &terms[ii], rnd)
        mpfr_add(out, out, &tmp, rnd)
    
    # Free all variables
    mpfr_clear(&tmp)
    
    return co.success


cdef int set_prec_arr(mpf* arr, size_t nn, mpfr_prec_t prec) nogil:
    cdef int ii
    for ii in range(nn):
        set_prec(&arr[ii], prec)
    return co.success


# Calculate guaranteed precision of a sum.
# Note that this is inefficient somewhat, since we do a lot of steps can often
# be done when the sum is evaluated anyway. But this way it's more convenient.
# Optionally the sum can be returned to alleviate that.
cdef int prec_sum_gtd(const mpf* terms, size_t nn, mpf* sumOut = NULL) nogil:

    cdef:
        mpf sumMP, sumMPAbs, tmp
        int ii, precIn, precOut
    
    if nn == 0:
        return co.INT_MAX
    
    precIn = mpfr_get_prec(&terms[0])
    for ii in range(1, nn):
        precIn = precIn if mpfr_get_prec(&terms[ii]) > precIn else mpfr_get_prec(&terms[ii])
    
    mpfr_inits2(precIn, &sumMP, &sumMPAbs, &tmp, <mpf*> NULL)
    
    # Sum the terms.
    sum(&sumMP, terms, nn, MPFR_RNDN)
    
    # Sum the absolute value of the terms.
    asum(&sumMPAbs, terms, nn, MPFR_RNDN)
    
    mpfr_div(&tmp, &sumMPAbs, &sumMP, MPFR_RNDN)
    mpfr_abs(&tmp, &tmp, MPFR_RNDN)
    mpfr_log2(&tmp, &tmp, MPFR_RNDN)
    
    # Depending on how the sum above is exactly done internally it might be better scaling than nn-1,
    # but just use nn-1 this for safety.
    precOut = <int> (precIn - mpfr_get_d(&tmp, MPFR_RNDN) - cmath_log2(nn-1))
    
    # Return sum if demanded
    if not NULL == sumOut:
        mpfr_set(sumOut, &sumMP, MPFR_RNDN)
    
    # Free all variables
    mpfr_clears(&sumMP, &sumMPAbs, &tmp, <mpf*> NULL)
    
    return precOut


cdef int eval_poly(const mpf* coeffs, size_t nn, const mpf* xx, mpf* res, int pow0 = 0) nogil:

    cdef mpf tmp
    cdef unsigned int prec
    cdef int ii
    
    if nn == 0:
        set_zero(res, 1)
        return co.success
    prec = get_prec(coeffs)     # Assumes coefficients have desired precision
    set_prec(res, prec)
    set(res, &coeffs[nn-1])
    for ii in range(nn-2, -1, -1):
        fma(res, res, xx, &coeffs[ii])
    if not pow0 == 0:
        init2(&tmp, prec)
        pow_si(&tmp, xx, pow0)
        mul(res, res, &tmp)
        clear(&tmp)
    
    return co.success
    

# Calculate guaranteed precision of the evaluation of a polynomial in monomial form.
# Note that this is inefficient somewhat, since we do a lot of steps which can often
# be done when the polynomial is evaluated anyway. But this way it's more convenient.
cdef int prec_poly_gtd(const mpf* terms, size_t nn, const mpf* xx, mpf* resOut = NULL) nogil:

    cdef:
        mpf tmp
        int ii, precIn, precOut
        mpf* termsCpy
    
    if nn == 0:
        return co.fail
    
    precIn = mpfr_get_prec(xx)
    for ii in range(nn):
        precIn = precIn if mpfr_get_prec(&terms[ii]) > precIn else mpfr_get_prec(&terms[ii])
    
    termsCpy = malloc_init2_arr(nn, precIn)
    for ii in range(nn):
        mpfr_set(&termsCpy[ii], &terms[ii], MPFR_RNDN)
    mpfr_init2(&tmp, precIn)
    
    # Calculate the monomial terms each
    mpfr_set_si(&tmp, 1, MPFR_RNDN)
    for ii in range(1, nn):
        mpfr_mul(&tmp, &tmp, xx, MPFR_RNDN)
        mpfr_mul(&termsCpy[ii], &termsCpy[ii], &tmp, MPFR_RNDN)
    
    # Error of the sum. 
    precOut = prec_sum_gtd(termsCpy, nn, sumOut = resOut)
    
    # Free all variables
    clear_free_arr(termsCpy, nn)
    mpfr_clear(&tmp)
    
    return precOut


cdef int clamp(mpf* rop, const mpf* op1, const mpf* op2, const mpf* op3, mpfr_rnd_t rnd = MPFR_RNDN) nogil:
    mpfr_min(rop, op1, op3, rnd)
    mpfr_max(rop, rop, op2, rnd)    
    return co.success


######################
### Shared pointers for mpf
cdef extern from '_shared_ptr_wrap.cpp' nogil:
    shared_ptr[mpf] mpf_ptr_to_sp_cpp "ptr_to_sp"(mpf* ptr, size_t nn, void (*free_ptr)(mpf*, size_t) nogil)

cdef void free_mpf_ptr(mpf* ptr, size_t nn) nogil:
    clear_free_arr(ptr, nn)

cdef shared_ptr[mpf] sp_mpf_empty(size_t nn, mpfr_prec_t prec) nogil:
    return mpf_ptr_to_sp_cpp(malloc_init2_arr(nn, prec), nn, &free_mpf_ptr)

cdef shared_ptr[mpf] mpf_ptr_to_sp(mpf* ptr, size_t nn) nogil:
    return mpf_ptr_to_sp_cpp(ptr, nn, &free_mpf_ptr)




