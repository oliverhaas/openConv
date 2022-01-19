import mpmath

cimport openConv.utility.numInt as ni
cimport openConv.utility.mpfr as mp

from openConv.utility.helper cimport *
from openConv.utility.helper import *
import helper_unittests as he


#####################################################################################################################################


cdef int constant(double* xx, void* params, double* out) nogil:
    out[0] = 1.
    return co.success

@he.cytest
def test_tanhsinh_constant():
    global constant
    cdef double val, err, absAcc = 1.e-300, relAcc = 1.e-12
    
    assert ni.integrate_tanhsinh(constant, constant, NULL, &val, &err, absAcc, relAcc) == co.success
    assert fabs(val - 1.) < relAcc*1.
  

cdef int pol_l(double* xx, void* params, double* out) nogil:
    out[0] = 11.3-22.8*xx[0]+14.5*xx[0]**2-0.4*xx[0]**3-1.5*xx[0]**4
    return co.success

cdef int pol_r(double* xx, void* params, double* out) nogil:
    out[0] = 1.1+xx[0]+4.3*xx[0]**2+6.4*xx[0]**3-1.5*xx[0]**4
    return co.success

@he.cytest
def test_tanhsinh_polynomial():
    global pol_l, pol_r
    cdef double val, err, absAcc = 1.e-300, relAcc = 1.e-12
    
    assert ni.integrate_tanhsinh(pol_l, pol_r, NULL, &val, &err, absAcc, relAcc) == co.success
    assert fabs(val - 4.33333333333333333) < relAcc*4.33333333333333333


cdef int invSqrt_l(double* xx, void* params, double* out) nogil:
    out[0] = 1./sqrt(xx[0])
    return co.success

cdef int invSqrt_r(double* xx, void* params, double* out) nogil:
    out[0] = 1./sqrt(1-xx[0])
    return co.success

@he.cytest
def test_tanhsinh_invSqrt():
    global invSqrt_l, invSqrt_r
    cdef double val, err, absAcc = 1.e-300, relAcc = 1.e-12
    
    assert ni.integrate_tanhsinh(invSqrt_l, invSqrt_r, NULL, &val, &err, absAcc, relAcc) == co.success
    assert fabs(val - 2.) < relAcc*2.


cdef int strongSing_l(double* xx, void* params, double* out) nogil:
    out[0] = 1./xx[0]**0.95
    return co.success

cdef int strongSing_r(double* xx, void* params, double* out) nogil:
    out[0] = 1./(1-xx[0])**0.95
    return co.success

@he.cytest
def test_tanhsinh_strongSing():
    global strongSing_l, strongSing_r
    cdef double val, err, absAcc = 1.e-300, relAcc = 1.e-12
    
    assert ni.integrate_tanhsinh(strongSing_l, strongSing_r, NULL, &val, &err, absAcc, relAcc) == co.success
    assert fabs(val - 20.) < relAcc*20., str(val)


cdef int strongSingAndPol_l(double* xx, void* params, double* out) nogil:
    out[0] = 1./xx[0]**0.95 + 5. + xx[0]**2 + 8.*xx[0]**7
    return co.success

cdef int strongSingAndPol_r(double* xx, void* params, double* out) nogil:
    out[0] = 1./(1-xx[0])**0.95 + 5. + (1-xx[0])**2 + 8.*(1-xx[0])**7
    return co.success

@he.cytest
def test_tanhsinh_strongSingAndPol():
    global strongSingAndPol_l, strongSingAndPol_r
    cdef double val, err, absAcc = 1.e-300, relAcc = 1.e-12
    
    assert ni.integrate_tanhsinh(strongSingAndPol_l, strongSingAndPol_r, NULL, &val, &err, absAcc, relAcc) == co.success
    assert fabs(val - 26.333333333333333) < relAcc*26.333333333333333, str(val)
#####################################################################################################################################


cdef int constantMpf(mp.mpf* xx, void* params, mp.mpf* out) nogil:
    mp.set_si(out, 1)
    return co.success

@he.cytest
def test_tanhsinhMpf_constant():
    global constantMpfr
    cdef mp.mpf val, err, absAcc, relAcc
    cdef int prec = 100
    
    mp.init2(&val, prec)
    mp.init2(&err, prec)
    mp.init2(&absAcc, prec)
    mp.init2(&relAcc, prec)
    
    mp.set_d(&relAcc, 1.e-25)
    mp.set_d(&absAcc, 1.e-300)
    assert ni.integrate_tanhsinhMpf(constantMpf, constantMpf, NULL, &val, &err, &absAcc, &relAcc) \
        == co.success
    mp.sub_si(&val, &val, 1)
    mp.abs(&val, &val)
    assert mp.cmp(&val, &relAcc) == -1
  
    mp.clear(&val)
    mp.clear(&err)
    mp.clear(&absAcc)
    mp.clear(&relAcc)

######

cdef int strongSingAndPolMpf_l(mp.mpf* xx, void* params, mp.mpf* out) nogil:
    cdef mp.mpf tmp, tmp2
    cdef int prec = mp.get_prec(out)
    mp.init2(&tmp, prec)
    mp.init2(&tmp2, prec)
    
    mp.set_si(&tmp, 95)
    mp.div_si(&tmp, &tmp, 100)
    mp.pow(&tmp, xx, &tmp)
    mp.set_si(&tmp2, 1)
    mp.div(&tmp, &tmp2, &tmp)
    mp.pow_si(&tmp2, xx, 2)
    mp.mul_si(&tmp2, &tmp2, 5)
    mp.add(out, &tmp, &tmp2)

    mp.clear(&tmp)
    mp.clear(&tmp2)
    return co.success

cdef int strongSingAndPolMpf_r(mp.mpf* xx, void* params, mp.mpf* out) nogil:
    cdef mp.mpf tmp, tmp2, tmp3
    cdef int prec = mp.get_prec(out)
    mp.init2(&tmp, prec)
    mp.init2(&tmp2, prec)
    mp.init2(&tmp3, prec)
    
    mp.set_si(&tmp3, 1)
    mp.sub(&tmp3, &tmp3, xx)
    mp.set_si(&tmp, 95)
    mp.div_si(&tmp, &tmp, 100)
    mp.pow(&tmp, &tmp3, &tmp)
    mp.set_si(&tmp2, 1)
    mp.div(&tmp, &tmp2, &tmp)
    mp.pow_si(&tmp2, &tmp3, 2)
    mp.mul_si(&tmp2, &tmp2, 5)
    mp.add(out, &tmp, &tmp2)

    mp.clear(&tmp)
    mp.clear(&tmp2)
    mp.clear(&tmp3)
    return co.success

@he.cytest
def test_tanhsinh_strongSingAndPolMpf():
    global strongSingAndPolMpf_l, strongSingAndPolMpf_r
    cdef mp.mpf val, err, absAcc, relAcc
    cdef int prec = 100
    
    mp.init2(&val, prec)
    mp.init2(&err, prec)
    mp.init2(&absAcc, prec)
    mp.init2(&relAcc, prec)
    
    mp.set_d(&relAcc, 1.e-12)
    mp.set_d(&absAcc, 1.e-300)    
    assert ni.integrate_tanhsinhMpf(strongSingAndPolMpf_l, strongSingAndPolMpf_r, NULL, &val, &err, &absAcc, &relAcc) \
        == co.success
    mp.set_si(&err, 65)
    mp.div_si(&err, &err, 3)
    mp.sub(&val, &val, &err)
    mp.abs(&val, &val)
    assert mp.cmp(&val, &relAcc) == -1, str(mp.get_d(&val))

    mp.clear(&val)
    mp.clear(&err)
    mp.clear(&absAcc)
    mp.clear(&relAcc)



