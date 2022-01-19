
#from .helper cimport *

#from . cimport matrix as mat
#from . cimport fft as fft




#############################################################################################################################################
#### One main reference is Trefethen: Approximation Theory and Approximation Practice 2018
#### The other is knowledge from Tausch: Fast Nyström Methods for Parabolic Boundary Integral Equations 2012
#############################################################################################################################################


###############################################################
#### Chebyshev roots
#cdef void _chebRoots(int order, double* roots) nogil:
#    cdef int ii
#    for ii in range(order):
#        # Numerically more stable version than cos(0.5*co.pi*(2.*ii+1.)/order)
#        roots[ii] = sin((order-2*ii-1)*co.pi/(2*order)) 
#    return
#    
#cdef shared_ptr[double] chebRoots(int order) nogil:
#    return chbRtsCch.get(order)

## Cache interface for repeated uses
#cdef class ChebRootsCache(ca.SpDblCache):
#    
#    cdef shared_ptr[double] calc(ChebRootsCache self, long long key) nogil:
#        cdef shared_ptr[double] val = sp_d_empty(key)
#        _chebRoots(key, val.get())
#        return val

#    cdef size_t memSize(ChebRootsCache self, long long key) nogil:
#        return key
#        
#cdef ChebRootsCache chbRtsCch = ChebRootsCache(1000, 1024**2)  # At most 1Mib

#    
###############################################################
#### Chebyshev weights
#cdef void _chebWeights(int order, double* weights) nogil:
#    cdef int ii
#    for ii in range(order):
#        weights[ii] = (-1.)**ii*sin(0.5*co.pi*(2.*ii+1.)/order)
#    return

#cdef shared_ptr[double] chebWeights(int order) nogil:
#    return chbWgthsCch.get(order)

## Cache interface for repeated uses
#cdef class ChebWeightsCache(ca.SpDblCache):
#    
#    cdef shared_ptr[double] calc(ChebWeightsCache self, long long key) nogil:
#        cdef shared_ptr[double] val = sp_d_empty(key)
#        _chebWeights(key, val.get())
#        return val

#    cdef size_t memSize(ChebWeightsCache self, long long key) nogil:
#        return key
#        
#cdef ChebWeightsCache chbWgthsCch = ChebWeightsCache(1000, 1024**2)  # At most 1Mib

#    

###############################################################

## Barycentric interpolation for inside real interval (sometimes called second kind, but it's the "default one")
## See https://people.maths.ox.ac.uk/trefethen/barystab.pdf
#cdef cFloating bary(cFloating xx, double* funvals, double* nodes, double* weights, int order) nogil:

#    cdef int ii
#    cdef cFloating num, denom, temp
#    
#    num = 0
#    denom = 0
#    for ii in range(order):
#        temp = xx - nodes[ii]
#        if temp == 0: 
#            return funvals[ii]
#        temp = weights[ii]/temp
#        num += funvals[ii]*temp
#        denom += temp
#    
#    return num/denom

## Clenshaw algorithm for Chebyshev first kind
## Inspired by https://github.com/chebfun/chebfun/blob/088a03440aa7d4936f9d242b84a6b976b8099ddc/%40chebtech/clenshaw.m
#cdef cFloating clenshaw(cFloating xx, double* coeffs, int order) nogil:

#    cdef int ii
#    cdef cFloating bk1, bk2, tmp
#    
#    bk1 = bk2 = 0
#    xx *= 2
#    for ii in range(0, order-2, 2):
#        bk2 = coeffs[order-1-ii] + xx*bk1 - bk2
#        bk1 = coeffs[order-2-ii] + xx*bk2 - bk1
#    if order % 2 == 0:
#        tmp = bk1
#        bk1 = coeffs[1] + xx*bk1 - bk2
#        bk2 = tmp
#    
#    return coeffs[0] + 0.5*xx*bk1 - bk2


## Chebyshev first kind
#cdef cFloating chebyt(int order, cFloating xx) nogil:

#    cdef int ii
#    cdef cFloating bk1, bk2, tmp
#    
#    bk1 = bk2 = 0
#    xx *= 2
#    for ii in range(0, order-2, 2):
#        bk2 = xx*bk1 - bk2
#        bk1 = xx*bk2 - bk1
#    if order % 2 == 0:
#        tmp = bk1
#        bk1 = xx*bk1 - bk2
#        bk2 = tmp
#    
#    return 0.5*xx*bk1 - bk2


## Barycentric interpolation for multiple precision floats
#cdef int baryMpf(mp.mpf* xx, mp.mpf* funvals, mp.mpf* nodes, mp.mpf* weights, int order, mp.mpf* out) nogil:

#    cdef int ii
#    cdef unsigned int prec
#    cdef mp.mpf num, denom, temp

#    prec = max(mp.get_prec(out), mp.get_prec(&funvals[0])) + 5  # TODO log2(order) ?
#    mp.init2(&num, prec)
#    mp.init2(&denom, prec)
#    mp.init2(&temp, prec)
#    mp.set_zero(&num, 1)
#    mp.set_zero(&denom, 1)
#    for ii in range(order):
#        mp.sub(&temp, xx, &nodes[ii])
#        if mp.zero_p(&temp) != 0:
#            mp.set(out, &funvals[ii])
#            mp.clear(&num)
#            mp.clear(&denom)
#            mp.clear(&temp) 
#            return co.success
#        mp.div(&temp, &weights[ii], &temp)
#        mp.fma(&num, &funvals[ii], &temp, &num)
#        mp.add(&denom, &denom, &temp)

#    mp.div(out, &num, &denom)
#    mp.clear(&num)
#    mp.clear(&denom)
#    mp.clear(&temp)    
#    
#    return co.success


#cdef int baryMpc(mp.mpf* xx, mp.mpf* funvals, mp.mpf* nodes, mp.mpf* weights, int order, mp.mpf* out) nogil:

#    critical('cheb.baryMpc', 'Not implemented.') 
#    
#    return co.fail

###############################################################


#cdef inline void _evalFunMapped(double x0h, double dxh, double cr, funPtr fun, void* funPar, double* out) nogil:
#    cdef double xx = x0h + dxh*cr
#    fun(&xx, funPar, out)
#    return


#cdef int estimateOrderCheb(funPtr fun, void* funPar, double aa, double bb, double epsRel,
#                           int nTriplingMax = 9, int n0 = 27, double epsAbs = co.doubleMin*1.e30,
#                           int noiseTest = 0) nogil except -1:

#    cdef (double*) funVals, funValsTmp, chebCoeffs, chebCoeffsTmp, env, chebRts
#    cdef shared_ptr[double] chebRts_sp
#    cdef int ii, jj, kk, nn, nOld, plateauPoint, cutoff, nRMS = 5, noiseTestCount = 0
#    cdef double x0h, dxh, epsRelNew
#    cdef ChebFunSngltt* cf
#    
#    nn = max(n0/3, 2)
#    x0h = 0.5*(bb + aa)
#    dxh = 0.5*(bb - aa)
#    # Chose reasonable best precision
#    epsRel = max(co.machineEpsilon, epsRel)
#    epsAbs = max(co.doubleMin*1.e30, epsAbs)
#    
#    funVals = <double*> malloc(nn*sizeof(double))
#    chebRts_sp = chebRoots(nn)
#    chebRts = chebRts_sp.get()
#    for ii in range(nn):
#        _evalFunMapped(x0h, dxh, chebRts[ii], fun, funPar, &funVals[ii])
#    funValsTmp = funVals
#    
#    for ii in range(nTriplingMax):
#        nOld = nn
#        nn = 3*nOld
#        # Allocate stuff
#        chebCoeffs = <double*> malloc(nn*sizeof(double))
#        funVals = <double*> malloc(nn*sizeof(double))
#        env = <double*> malloc(nn*sizeof(double))
#        chebRts_sp = chebRoots(nn)
#        chebRts = chebRts_sp.get()
#            
#        # Copy and fill in funVals
#        for kk in range(nOld):
#            funVals[1+3*kk] = funValsTmp[kk]
#        free(funValsTmp)
#        _evalFunMapped(x0h, dxh, chebRts[0], fun, funPar, &funVals[0])
#        for kk in range(nOld-1):
#            for jj in range(2):
#                _evalFunMapped(x0h, dxh, chebRts[3*kk+jj+2], fun, funPar, &funVals[3*kk+jj+2])
#        _evalFunMapped(x0h, dxh, chebRts[nn-1], fun, funPar, &funVals[nn-1])
#        
#        fft.dct(nn, funVals, chebCoeffs, 2)
#                
#        # Calculate envelope
#        _calcEnv(nn, chebCoeffs, env, epsAbs)
#        
#        # We do the standard chop and some noise checking.
#        # TODO noise check correct? Guess so.
#        # TODO val check?
#        if not noiseTest == -1:
#            if _noiseTest(nn, env, nOld, nRMS) == 0:
#                noiseTestCount += 1     # Increase count if noise detected
#            else:
#                noiseTestCount = 0      # Reset if no noise detected.
#            if noiseTestCount >= 2:
#                if noiseTest == 1:
#                    with gil:
#                        raise ValueError('Chebyshev approximation coruction did not converge due to noise.')
#                    return NULL
#                elif noiseTest == 0:
#                    epsRelNew = mat.dRMS(nRMS, &env[nn-nRMS], 1)
#                    warning('cheb', 'Detected noise. coructing with reduced precision.')
#                    epsRel = epsRelNew
#        _standardChop(nn, env, epsRel, &plateauPoint, &cutoff)

##        with gil:
##            import matplotlib.pyplot as mpl
##            mpl.semilogy(np.arange(nn), <double[:nn]> env)
##            if plateauPoint < nn:
##                mpl.semilogy([plateauPoint], [env[plateauPoint]], 'or')
##                mpl.semilogy([cutoff], [env[cutoff]], 'ok')
##            mpl.show()
#    
#        free(env)

#        funValsTmp = funVals
#        if cutoff < nn:
#            free(chebCoeffs)
#            free(funValsTmp)
#            break
#        else:
#            free(chebCoeffs)
#    free(funValsTmp)  
#    if ii >= nTriplingMax:
#        with gil:
#            raise ValueError('Chebyshev approximation coruction did not converge.')

#    return cutoff + 1


## Chopping reference https://arxiv.org/pdf/1512.01803.pdf
#cdef double[::1] makeDivFxdDgr(funPtr fun, void* funPar, double aa, double bb, double epsRel, int dgr,
#                               double dx = -1., double epsAbs = co.doubleMin*1.e50, double facMag = 1.e4,
#                               double dxMinRel = 1.e-9) nogil:

#    cdef:
#        (double*) funVals, chebCoeffs, env, funValsShrt, chebRtsShrt, chebWghtsShrt
#        int ii, jj, nn, sucCurr, sucOld, nNoiseTest = 2*dgr, sizeMax = 10000000, nFac = 8
#        int valTest, coeffTest, noiseTest
#        double xx, dxOld, dxCurr, dxNxt, dxMin, funMin, funMax
#        vector[double] divs
#        double[::1] chebRts, retArr
#        int plateauPoint, cutoff
#            
##    nn = nFac*dgr + 1
##    dxMin = dxMinRel*(bb-aa)*dgr
##    epsRel = max(co.machineEpsilon*3., epsRel)
##    epsAbs = max(co.doubleMin*1.e30, epsAbs)
##    
##    chebRts = <double*> malloc(nn*sizeof(double))
##    funVals = <double*> malloc(nn*sizeof(double))
##    funValsShrt = <double*> malloc((dgr+1)*sizeof(double))
##    chebRtsShrt = <double*> malloc((dgr+1)*sizeof(double))
##    chebWghtsShrt = <double*> malloc((dgr+1)*sizeof(double))
##    chebCoeffs = <double*> malloc(nn*sizeof(double))
##    env = <double*> malloc(nn*sizeof(double))

##    
##    cheb2ndRoots(nn, chebRts)
##    cheb2ndRoots(dgr+1, chebRtsShrt)
##    cheb2ndRedWeights(dgr+1, chebWghtsShrt)
##    
##    divs.push_back(aa)
##    dxOld = -1.; dxCurr = -1;
##    dxNxt = dx if (dx > 0) else (bb - aa);
##    sucCurr = 0; sucOld = 0;
##    while True:
##    
##        if divs.size() > sizeMax:
##            with gil:
##                raise ValueError('Too many sections. Something wrong or might need to change code.')
##                return None

##        dxOld = dxCurr; sucOld = sucCurr;
##        dxCurr = min(dxNxt, (bb-aa)-divs.back());
##        
##        # Failsafe when interval gets really small
##        if dxCurr <= dxMin:
##            divs.push_back(divs.back()+dxMin)
##            dxNxt = dxMin*2.; sucCurr = 0; dxCurr = -1.;
##            continue

##        for ii in range(nn):
##            xx = 0.5*(1.+chebRts[ii])*dxCurr + divs.back()
##            fun(&xx, funPar, &funVals[ii])

##        funMax = 0.
##        funMin = co.doubleMax
##        for ii in range(nn):
##            funMax = max(abs(funVals[ii]), funMax)
##            funMin = min(abs(funVals[ii]), funMin)
##        funMin = max(epsAbs, funMin)
##        if funMax > facMag*funMin:
##            if dxOld > 0. and sucOld == 1:
##                divs.push_back(divs.back()+dxOld)
##                dxNxt = dxOld; dxCurr = -1.; sucCurr = 0;
##            else:
##                dxNxt = dxCurr*0.5; sucCurr = 0;
##            continue
##        fft.dct(nn, funVals, chebCoeffs, 1)
##        
##        # Calculate envelope
##        _calcEnv(nn, chebCoeffs, env, epsAbs)
##        
##        # Prepare checking specific function values
##        fft.dct(dgr+1, chebCoeffs, funValsShrt, 1)
##        mat.dscal(dgr+1, 1./(2*(nFac*dgr)), funValsShrt, 1)

##        # We check function values of approximation and convergence of Chebyshev coefficients. 
##        # If either fails we check if there is noise. If there is noise there is not much we can do.
##        valTest = _valTest(dgr+1, funValsShrt, chebRtsShrt, chebWghtsShrt, max(funMax*epsRel, epsAbs), nn, chebRts, funVals)
##        coeffTest = _standardChopFxd(nn, env, epsRel, dgr+1)
##        noiseTest = _noiseTest(nn, env, dgr+1, nNoiseTest)
##        sucCurr = 1 if (valTest + coeffTest + noiseTest <= 1) else 0

##        if sucCurr == 1 and dxCurr > 0. and divs.back() + dxCurr >= bb:
##            break

##        if dxOld > 0.:  # Only if two tests have been done
##            if sucCurr == 1:    # More recent test was successfull
##                if sucOld == 1: # Older test was successfull
##                    dxNxt = dxCurr*2.   # We might find larger interval
##                else:
##                    divs.push_back(divs.back()+dxCurr)  # We split the interval recently and found the "sweet" spot of interval length
##                    dxNxt = 2.*dxCurr
##                    dxCurr = -1.
##                    sucCurr = 0
##            else: # More recent test was not successfull
##                if sucOld == 1: # We just extended the interval and found the sweet spot of intervall length
##                    divs.push_back(divs.back()+dxOld)
##                    dxNxt = 2.*dxOld
##                    dxCurr = -1.
##                    sucCurr = 0
##                else: # Both tests failed, have to split
##                    dxNxt = dxCurr*0.5
##        elif dxCurr > 0.:
##            if sucCurr == 1:
##                dxNxt = dxCurr*2.   # We might find larger intervall
##            else:
##                dxNxt = dxCurr*0.5  # We have to split

##    divs.push_back(bb)
##    
##    # Copy to numpy array/memory view for return, need gil for that
##    with gil:
##        retArr = np.empty(divs.size(), dtype=np.double)
##    mat.dcopy(divs.size(), &divs[0], 1, &retArr[0], 1)
##    
##    # Free everything
##    free(chebRts)
##    free(env)
##    free(chebRtsShrt)
##    free(chebWghtsShrt)
##    free(funValsShrt)
##    free(funVals)
##    free(chebCoeffs)
#    
#    return retArr


#cdef ChebFunSngltt* makeChebFunSngltt(funPtr fun, void* funPar, double aa, double bb, double epsRel,
#                                      int nTriplingMax = 9, int n0 = 27, double epsAbs = co.doubleMin*1.e30,
#                                      int noiseTest = 0) nogil:

#    cdef (double*) funVals, funValsTmp, chebCoeffs, chebCoeffsTmp, env, chebRts
#    cdef shared_ptr[double] chebRts_sp
#    cdef int ii, jj, kk, nn, nOld, plateauPoint, cutoff, nRMS = 5, noiseTestCount = 0
#    cdef double x0h, dxh, epsRelNew
#    cdef ChebFunSngltt* cf
#    
#    nn = max(n0/3, 2)
#    x0h = 0.5*(bb + aa)
#    dxh = 0.5*(bb - aa)
#    # Chose reasonable best precision
#    epsRel = max(co.machineEpsilon, epsRel)
#    epsAbs = max(co.doubleMin*1.e30, epsAbs)
#    
#    funVals = <double*> malloc(nn*sizeof(double))
#    chebRts_sp = chebRoots(nn)
#    chebRts = chebRts_sp.get()
#    for ii in range(nn):
#        _evalFunMapped(x0h, dxh, chebRts[ii], fun, funPar, &funVals[ii])
#    funValsTmp = funVals
#    
#    for ii in range(nTriplingMax):
#        nOld = nn
#        nn = 3*nOld
#        # Allocate stuff
#        chebCoeffs = <double*> malloc(nn*sizeof(double))
#        funVals = <double*> malloc(nn*sizeof(double))
#        env = <double*> malloc(nn*sizeof(double))
#        chebRts_sp = chebRoots(nn)
#        chebRts = chebRts_sp.get()
#        
#        # Copy and fill in funVals
#        for kk in range(nOld):
#            funVals[1+3*kk] = funValsTmp[kk]
#        free(funValsTmp)
#        _evalFunMapped(x0h, dxh, chebRts[0], fun, funPar, &funVals[0])
#        for kk in range(nOld-1):
#            for jj in range(2):
#                _evalFunMapped(x0h, dxh, chebRts[3*kk+jj+2], fun, funPar, &funVals[3*kk+jj+2])
#        _evalFunMapped(x0h, dxh, chebRts[nn-1], fun, funPar, &funVals[nn-1])
#        
#        fft.dct(nn, funVals, chebCoeffs, 2)
#                
#        # Calculate envelope
#        _calcEnv(nn, chebCoeffs, env, epsAbs)
#        
#        # We do the standard chop and some noise checking.
#        # TODO noise check correct? Guess so.
#        # TODO val check?
#        if not noiseTest == -1:
#            if _noiseTest(nn, env, nOld, nRMS) == 0:
#                noiseTestCount += 1     # Increase count if noise detected
#            else:
#                noiseTestCount = 0      # Reset if no noise detected.
#            if noiseTestCount >= 2:
#                if noiseTest == 1:
#                    with gil:
#                        raise ValueError('Chebyshev approximation coruction did not converge due to noise.')
#                    return NULL
#                elif noiseTest == 0:
#                    epsRelNew = mat.dRMS(nRMS, &env[nn-nRMS], 1)
#                    warning('cheb', 'Detected noise. coructing with reduced precision.')
#                    epsRel = epsRelNew
#        _standardChop(nn, env, epsRel, &plateauPoint, &cutoff)

##        with gil:
##            import matplotlib.pyplot as mpl
##            mpl.semilogy(np.arange(nn), <double[:nn]> env)
##            if plateauPoint < nn:
##                mpl.semilogy([plateauPoint], [env[plateauPoint]], 'or')
##                mpl.semilogy([cutoff], [env[cutoff]], 'ok')
##            mpl.show()
#    
#        free(env)

#        funValsTmp = funVals
#        if cutoff < nn:
#            free(funValsTmp)
#            break
#        else:
#            free(chebCoeffs)
#            
#    if ii >= nTriplingMax:
#        free(funValsTmp)
#        with gil:
#            raise ValueError('Chebyshev approximation coruction did not converge.')
#        return NULL

#    cf = <ChebFunSngltt*> malloc(sizeof(ChebFunSngltt))
#    cf.nn = cutoff + 1
#    cf.funVals = <double*> malloc(cf.nn*sizeof(double))
#    cf.aa = aa
#    cf.bb = bb

#    fft.dct(cf.nn, chebCoeffs, cf.funVals, 3)
#    free(chebCoeffs)
#    
#    return cf


## Calculate the envelope of the given Chebyshev coefficients
#cdef int _calcEnv(int nn, double* chebCoeffs, double* env, double epsAbs) nogil:
#    
#    cdef:
#        int ii
#        double chebCoeffsMax

#    chebCoeffsMax = 0.
#    for ii in range(nn-1, -1, -1):
#        chebCoeffsMax = max(chebCoeffsMax, abs(chebCoeffs[ii]))
#        env[ii] = chebCoeffsMax
#    
#    for ii in range(nn-1, -1, -1):
#        if env[ii] > epsAbs:
#            break
#        else:
#            env[ii] = 0.
#    if env[0] > 0.: 
#        mat.dscal(nn, 1./env[0], env, 1)

#    return 0


## Chebyshev coefficient chopping method from https://arxiv.org/pdf/1512.01803.pdf
## Strictly speaking this is only step 2 and 3 in the reference. Used by chebfun afaik.
## Only detects a plateau which satisfies the epsRel requested.
## TODO Not absolutely sure about indexing, since reference paper uses matlab (1-indexing). Seems fine now though.
#cdef int _standardChop(int nn, double* envIn, double epsRel, int* plateauPoint, int* cutoff) nogil:

#    cdef:
#        int ii, jj, indCMin, j2, j3
#        double cc, cMin, rr
#        double* env

#    env = <double*> malloc(nn*sizeof(double))
#    mat.dcopy(nn, envIn, 1, env, 1)
#    
#    if env[0] == 0.:
#        plateauPoint[0] = 0
#        cutoff[0] = 0
#        return 0

#    plateauPoint[0] = nn
#    cutoff[0] = nn
#    for jj in range(1, nn):
#        j2 = <int> (1.25*jj + 5.75) # Different due to 0-indexing
#        if j2 >= nn:
#            free(env)
#            return 1
#        if env[jj] == 0.:
#            plateauPoint[0] = jj - 1
#            break
#        rr = 3.*(1. - log(env[jj])/log(epsRel))
#        if rr <= env[j2]/env[jj]:
#            plateauPoint[0] = jj - 1
#            break
#    if env[plateauPoint[0]] == 0.:
#        cutoff[0] = plateauPoint[0]
#    else:
#        for j3 in range(nn-1):
#            if env[j3] < epsRel**(7./6.):
#                break
#        if j3 < j2:
#            j2 = j3 + 1
#            env[j2] = epsRel**(7./6.)
#        cMin = co.doubleMax
#        for jj in range(j2+1):
#            cc = log10(env[jj]) + 1.*jj/j2*(-1./3.)*log10(epsRel)
#            if cc < cMin:
#                cMin = cc
#                indCMin = jj
#        cutoff[0] = max(indCMin, 0)
#    
#    free(env)
#    
#    return 0


## Same as standard chop, just for fixed order nFxd.
#cdef int _standardChopFxd(int nn, double* env, double epsRel, int nFxd) nogil except -1:

#    cdef:
#        int res, plateauPoint, cutoff

#    res = _standardChop(nn, env, epsRel, &plateauPoint, &cutoff)
#    if cutoff <= nFxd:
#        return 0
#    return 1


## Test some values compared to Chebyshev approximation.
#cdef int _valTest(int nn, double* chebVals, double* chebRts, double* chebWghts, double eps,
#                  int nPts, double* pts, double* funVals) nogil except -1:

#    cdef:
#        int ii
#        double rms = 0.

#    for ii in range(nPts):
#        rms += (bary(pts[ii], chebVals, chebRts, chebWghts, nn) - funVals[ii])**2

#    return (0 if (sqrt(rms/nPts) < eps) else 1)


## Test if there is noise and Chebyshev approximation can't really converge.
## It's important that nn >> nFxd, so it's really clear that
## the plateau is due to no noise and not just still converging.
#cdef int _noiseTest(int nn, double* env, int nFxd, int nRMS) nogil except -1:

#    cdef:
#        int ii
#        double rms

#    rms = mat.dRMS(nRMS, &env[nn-nRMS], 1)
#    return 0 if rms == 0. else _standardChopFxd(nn, env, rms, nFxd)


##cdef double[::1] chebCoeffsTurbo() nogil:
##    # TODO
##    return







