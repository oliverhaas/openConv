

####################################################################################################
## Finite Difference coefficients
## Much more efficient implementation than everything out there I think.
## Uses annoying Taylor series method instead of solving linear equation system.
## Computational complexity O(nStencil^2*deriv) I think (instead of O(nStencil^3*deriv)).
## Only trade off that it works only for 0 <= ss < nStencil (for now, not sure if this can be extended).

## This one just a leftover for debugging, might remove later.
## Double precision is quickly not sufficient.
#cdef int _coeffsD_(int nStencil, int ss, int deriv, double* out) nogil:

#    cdef:
#        int ii, jj, kk, nn = nStencil - 1
#        (double*) coeffsA, coeffsB, coeffsC
#        double biFac
#    
#    if nn <= 0 or deriv <= 0 or ss < 0 or ss > nn or nn < deriv:
#        critical('utility.finDiff.coeffsD_', 'Input values are either wrong or not implemented.')
#            
#    coeffsA = <double*> malloc(nStencil*sizeof(double))
#    coeffsA[0] = 0.
#    for ii in range(1, nStencil):
#        coeffsA[ii] = (-1.)**(ii-1)/ii
#            
#    coeffsB = <double*> malloc(nStencil*sizeof(double))
#    for ii in range(nStencil):
#        coeffsB[ii] = coeffsA[ii]
#    for kk in range(deriv-1):
#        for ii in range(nStencil-1, -1, -1):
#            coeffsB[ii] *= coeffsA[0]
#            for jj in range(1, ii+1):
#                coeffsB[ii] += coeffsB[ii-jj]*coeffsA[jj]
#        
#    coeffsC = coeffsB
#    coeffsB = coeffsA
#    coeffsA = coeffsC
#                
#    # coeffsA is intermediate result
#    memset(coeffsB, 0, nStencil*sizeof(double))

#    biFac = 1.
#    for ii in range(nStencil):
#        coeffsB[ii] += biFac*coeffsA[ii]
#    kk = ss
#    for jj in range(1, ss+1):
#        biFac *= kk
#        kk -= 1
#        biFac /= jj
#        for ii in range(jj, nStencil):
#            coeffsB[ii] += biFac*coeffsA[ii-jj]
#    
#    # coeffsB is intermediate result
#    memset(coeffsA, 0, nStencil*sizeof(double))
#    coeffsA[0] = coeffsB[0]
#    for ii in range(1, nStencil):
#        biFac = 1.
#        coeffsA[0] += biFac*(-1.)**ii*coeffsB[ii]
#        kk = ii
#        for jj in range(1,ii+1):
#            biFac *= kk
#            kk -= 1
#            biFac /= jj
#            coeffsA[jj] += biFac*(-1.)**(ii-jj)*coeffsB[ii]
#    
#    for ii in range(nStencil):
#        out[ii] = coeffsA[ii]
#    
#    free(coeffsA)
#    free(coeffsB)

#    if nStencil % 2 == 1 and ss == (nStencil-1)/2 and deriv % 2 == 1:
#        out[ss] = 0.
#    
#    return 0


#cdef int _coeffsD(int nStencil, int ss, int deriv, double* out) nogil:

#    cdef (mp.mpf*) outMpf
#    cdef shared_ptr[mp.mpf] outMpfSp
#    cdef int ii
#        
#    outMpfSp = coeffsMpf(nStencil, ss, deriv, 53)  # Take cache coefficients
#    outMpf = outMpfSp.get()
#    for ii in range(nStencil):
#        out[ii] = mp.get_d(&outMpf[ii])

#    return co.success


## Same as above just with multiple precision. 
## Multiple precision is required basically always if final result has to have double precision.
#cdef int _coeffsMpf(int nStencil, int ss, int deriv, mp.mpf* out) nogil:

#    cdef:
#        int ii, jj, kk, nn = nStencil - 1, prec
#        (mp.mpf*) coeffsA, coeffsB, coeffsC
#        mp.mpf biFacMpf, iMpf, tempMpf0
#    
#    if nn <= 0 or deriv <= 0 or ss < 0 or ss > nn or nn < deriv or NULL == out:
#        critical('utility.finDiff.coeffsMpf', 'Input values are either wrong or not implemented.')

#    prec = mp.get_prec(out) + <int> (20 + 1.35*nStencil + 1.31*deriv)    # Empircally tested
#    
#    mp.init2(&biFacMpf, prec)
#    mp.init2(&iMpf, prec)
#    mp.init2(&tempMpf0, prec)
#    coeffsA = mp.malloc_init2_arr(nStencil, prec)
#    coeffsB = mp.malloc_init2_arr(nStencil, prec)
#        
#    mp.set_si(&coeffsA[0], 0)
#    for ii in range(1, nStencil):
#        mp.set_si(&coeffsA[ii], (-1)**((ii-1)%2))
#        mp.div_si(&coeffsA[ii], &coeffsA[ii], ii)

#    for ii in range(nStencil):
#        mp.set(&coeffsB[ii], &coeffsA[ii])
#    for kk in range(deriv-1):
#        for ii in range(nStencil-1, -1, -1):
#            mp.mul(&coeffsB[ii], &coeffsB[ii], &coeffsA[0])
#            for jj in range(1, ii+1):
#                mp.mul(&tempMpf0, &coeffsB[ii-jj], &coeffsA[jj])
#                mp.add(&coeffsB[ii], &coeffsB[ii], &tempMpf0)

#    coeffsC = coeffsB
#    coeffsB = coeffsA
#    coeffsA = coeffsC

#    # coeffsA is intermediate result
#    for ii in range(nStencil):
#        mp.set(&coeffsB[ii], &coeffsA[ii])
#    mp.set_si(&biFacMpf, 1)
#    kk = ss
#    for jj in range(1, ss+1):
#        mp.mul_si(&biFacMpf, &biFacMpf, kk)
#        kk -= 1
#        mp.div_si(&biFacMpf, &biFacMpf, jj)
#        for ii in range(jj, nStencil):
#            mp.mul(&tempMpf0, &biFacMpf, &coeffsA[ii-jj])
#            mp.add(&coeffsB[ii], &coeffsB[ii], &tempMpf0)
#    
#    # coeffsB is intermediate result
#    mp.set(&coeffsA[0], &coeffsB[0])
#    for ii in range(1, nStencil):
#        mp.set_si(&coeffsA[ii], 0)
#    for ii in range(1, nStencil):
#        mp.set_si(&biFacMpf, 1)
#        mp.mul(&tempMpf0, &biFacMpf, &coeffsB[ii])
#        mp.mul_si(&tempMpf0, &tempMpf0, (-1)**(ii%2))
#        mp.add(&coeffsA[0], &coeffsA[0], &tempMpf0)
#        kk = ii
#        for jj in range(1,ii+1):
#            mp.mul_si(&biFacMpf, &biFacMpf, kk)
#            kk -= 1
#            mp.div_si(&biFacMpf, &biFacMpf, jj)
#            mp.mul(&tempMpf0, &biFacMpf, &coeffsB[ii])
#            mp.mul_si(&tempMpf0, &tempMpf0, (-1)**((ii-jj)%2))
#            mp.add(&coeffsA[jj], &coeffsA[jj], &tempMpf0)

#    for ii in range(nStencil):
#        mp.set(&out[ii], &coeffsA[ii])
#    if nStencil % 2 == 1 and ss == (nStencil-1)/2 and deriv % 2 == 1:
#        mp.set_zero(&out[ss], 1)
#        
#    # Free all variables
#    mp.clear_free_arr(coeffsA, nStencil)
#    mp.clear_free_arr(coeffsB, nStencil)
#    mp.clear(&biFacMpf)
#    mp.clear(&iMpf)
#    mp.clear(&tempMpf0)

#    return 0


#######################################################################################################################
## Here are methods to cache the finite difference coefficients.

## Double precision first
#cdef long long derivMax = 1000000
#cdef long long ssMax = derivMax

#cdef inline void _keyToParams(long long key, int* nStencil, int* ss, int* deriv) nogil:
#    cdef long long temp
#    nStencil[0] = key/(derivMax*ssMax)
#    temp = key % (derivMax*ssMax)
#    ss[0] = temp/derivMax
#    deriv[0] = temp % derivMax
#    # TODO error checking or not
#    if nStencil[0] <= 0:
#        critical('utility.finDiff._keyToParams', 
#            "The stencil can't have negative length.")
#    if ss[0] < 0 or ss[0] >= nStencil[0] or deriv[0] < 0 or deriv[0] >= nStencil[0]:
#        critical('utility.finDiff._keyToParams', 
#            "Function not implemented for requested parameters or nonsensical.")
#    return

#cdef class FinDiffCache(ca.SpDblCache):
#    
#    cdef shared_ptr[double] calc(FinDiffCache self, long long key) nogil:
#        global derivMax, ssMax
#        cdef int nStencil, ss, deriv
#        cdef shared_ptr[double] val
#        _keyToParams(key, &nStencil, &ss, &deriv)
#        val = sp_d_empty(nStencil)
#        _coeffsD(nStencil, ss, deriv, val.get())
#        return val

#    cdef size_t memSize(FinDiffCache self, long long key) nogil:
#        global derivMax, ssMax
#        return key/(derivMax*ssMax)

#cdef FinDiffCache fndffCch = FinDiffCache(1000, 1024**2)  # At most 1Mib, roughly anyway


#cdef shared_ptr[double] coeffsD(int nStencil, int ss, int deriv) nogil:
#    global derivMax, ssMax
#    cdef long long key = derivMax*ssMax*nStencil + derivMax*ss + deriv
#    return fndffCch.get(key)

## Just an alias
#cdef shared_ptr[double] coeffs(int nStencil, int ss, int deriv) nogil:
#    return coeffsD(nStencil, ss, deriv)

#    
#cdef class FinDiffCacheMpf(ca.SpMpfCache):
#    
#    cdef shared_ptr[mp.mpf] calc(FinDiffCacheMpf self, long long key, unsigned int prec) nogil:
#        cdef int nStencil, ss, deriv
#        cdef shared_ptr[mp.mpf] val
#        _keyToParams(key, &nStencil, &ss, &deriv)
#        val = mp.sp_mpf_empty(nStencil, prec)
#        _coeffsMpf(nStencil, ss, deriv, val.get())
#        return val

#    cdef size_t memSize(FinDiffCacheMpf self, long long key, unsigned int prec) nogil:
#        global derivMax, ssMax
#        return <size_t> (key/(derivMax*ssMax))*(2*prec)/8

#    
#cdef FinDiffCacheMpf fndffCchMpf = FinDiffCacheMpf(1000, 10*1024**2)  # At most 10Mib, roughly anyway

#cdef shared_ptr[mp.mpf] coeffsMpf(int nStencil, int ss, int deriv, unsigned int minPrec) nogil:
#    global derivMax, ssMax
#    cdef long long key = derivMax*ssMax*nStencil + derivMax*ss + deriv
#    return fndffCchMpf.get(key, minPrec)
#######################################################################################################################


### TODO
##cdef int calcDeriv(double* vals, unsigned int deriv = 1) nogil: 
##    return 0
#    





