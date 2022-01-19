

from openChargeState.utility.helper cimport *
cimport openChargeState.utility.matrix as mx
cimport openChargeState.utility.specFun as sf


####################################################################################################################################
#### Cubature / N-dimensional numerical integration. ####
# Based on cubature library. or more accurately I just import it here.
# http://ab-initio.mit.edu/wiki/index.php/Cubature

cdef struct fwrapstruct_cubature:
    void* fparams
    intFun f

cdef extern from "extlibs/cubature/hcubature.c":
    ctypedef int (*integrand_cubature) (unsigned ndim, const double* x, void* args, unsigned fdim, double* fval) nogil
    ctypedef enum error_norm:
        pass
    int hcubature(int fdim, integrand_cubature f, void *fdata, int dim, const double *xmin, const double *xmax, 
        size_t maxEval, double reqAbsError, double reqRelError, error_norm norm, double *val, double *err) nogil

cdef int fwrap_cubature(unsigned ndim, const double* x, void* args, unsigned fdim, double* fval) nogil:

    cdef:
        fwrapstruct_cubature* args2 = <fwrapstruct_cubature*> args
        void* fparams = args2.fparams
        intFun f
        int ret

    f = args2.f
    ret = f(<double*> x, fparams, fval)
    
    # Error code of cubature is 1 == FAILURE and 0 == SUCCESS
    return 1 if ret < 0 else 0


cdef int integrate_cubature(intFun f, double* a, double* b, void* fparams, int ndim, int fdim, 
    double* val, double* err, double absAcc, double relAcc, int maxEval, int errNorm) nogil:

    cdef fwrapstruct_cubature fws

    fws.fparams = fparams
    fws.f = f

    return hcubature(fdim, &fwrap_cubature, &fws, ndim, a, b, maxEval, absAcc, relAcc, <error_norm> errNorm, val, err)


####################################################################################################################################
#### Cuba / N-dimensional numerical integration. ####
# It just gets imported here.
# http://www.feynarts.de/cuba/

#ctypedef int (*integrand_t)(const int *ndim, const double x[],
#                            const int *ncomp, double f[], void *userdata) nogil
#ctypedef void (*peakfinder_t)(const int *ndim, const double b[],
#                              int *n, double x[], void *userdata) nogil

#ctypedef double cubareal

#cdef extern from "cuba.h":
#    void Cuhre(const int ndim, const int ncomp,
#               integrand_t integrand, void *userdata, const int nvec,
#               const cubareal epsrel, const cubareal epsabs,
#               const int flags, const int mineval, const int maxeval,
#               const int key,
#               const char *statefile, void *spin,
#               int *nregions, int *neval, int *fail,
#               cubareal integral[], cubareal error[], cubareal prob[]) nogil
#    void Vegas(const int ndim, const int ncomp,
#               integrand_t integrand, void *userdata, const int nvec,
#               const cubareal epsrel, const cubareal epsabs,
#               const int flags, const int seed,
#               const int mineval, const int maxeval,
#               const int nstart, const int nincrease, const int nbatch,
#               const int gridno, const char *statefile, void *spin,
#               int *neval, int *fail,
#               cubareal integral[], cubareal error[], cubareal prob[]) nogil
#    void Suave(const int ndim, const int ncomp,
#               integrand_t integrand, void *userdata, const int nvec,
#               const cubareal epsrel, const cubareal epsabs,
#               const int flags, const int seed,
#               const int mineval, const int maxeval,
#               const int nnew, const int nmin,
#               const cubareal flatness, const char *statefile, void *spin,
#               int *nregions, int *neval, int *fail,
#               cubareal integral[], cubareal error[], cubareal prob[]) nogil
#    void Divonne(const int ndim, const int ncomp,
#                 integrand_t integrand, void *userdata, const int nvec,
#                 const cubareal epsrel, const cubareal epsabs,
#                 const int flags, const int seed,
#                 const int mineval, const int maxeval,
#                 const int key1, const int key2, const int key3, const int maxpass,
#                 const cubareal border, const cubareal maxchisq, const cubareal mindeviation,
#                 const int ngiven, const int ldxgiven, cubareal xgiven[],
#                 const int nextra, peakfinder_t peakfinder,
#                 const char *statefile, void *spin,
#                 int *nregions, int *neval, int *fail,
#                 cubareal integral[], cubareal error[], cubareal prob[]) nogil
#    void cubacores(const int n, const int p) nogil


#cdef struct fwrapstruct_cuba:
#    void* fparams
#    intFun f
#    double* a
#    double* b


#cdef int fwrap_cuba(const int *ndim, const double x[], const int *ncomp, double fval[], void *userdata) nogil:

#    cdef:
#        fwrapstruct_cuba* args = <fwrapstruct_cuba*> userdata
#        double* xMapped = <double*> malloc(ndim[0] * sizeof(double))
#        int ret
#        double diff, jacobian = 1.
#        int ii

#    for ii in range(ndim[0]):
#        diff = (args.b[ii] - args.a[ii])
#        jacobian *= diff
#        xMapped[ii] = args.a[ii] + x[ii]*diff

#    ret = args.f(xMapped, args.fparams, fval)
#    
#    for ii in range(ncomp[0]):
#        fval[ii] *= jacobian
#    
#    free(xMapped)

#    return ret


#cdef int integrate_cuhre(intFun f, double* a, double* b, void* fparams, 
#                         int ndim, int fdim, double* val, double* err, double relAcc, 
#                         int maxEval) nogil:

#    cdef:
#        fwrapstruct_cuba fws
#        int fail, neval, nregions
#        double chi2

#    fws.fparams = fparams
#    fws.f = f
#    fws.a = a
#    fws.b = b

#    if maxEval < 1:
#        maxEval = 1000000000
#            
#    if ndim > 10:
#        with gil:
#            print 'WARNING: Very high number of dimensions for Cuhre method (' + str(ndim) + ').'
#            
#    Cuhre(ndim, fdim, fwrap_cuba, &fws, 1, relAcc, 0., 0, 10, maxEval, 7, NULL, NULL, &nregions, &neval, &fail, val, err, &chi2)

#    if fail == 0:
#        return 1
#    else:
#        return 0


#cdef int integrate_vegas(intFun f, double* a, double* b, void* fparams, 
#                         int ndim, int fdim, double* val, double* err, double relAcc, 
#                         int maxEval, int nCores = 0, int nstart = 1000, int nincrease = 1000,
#                         int nbatch = 1000, int seed = 1) nogil:

#    cdef:
#        
#        fwrapstruct_cuba fws
#        int fail, neval
#        double chi2

#    if nCores > 0:
#        cubacores(nCores, 10000)

#    fws.fparams = fparams
#    fws.f = f
#    fws.a = a
#    fws.b = b

#    if maxEval < 1:
#        maxEval = 1000000000
#    
#    if relAcc < 1.e-6:
#        with gil:
#            print 'WARNING: Very low tolerance for VEGAS method (' + str(relAcc) + ').'
#    
#    Vegas(ndim, fdim, fwrap_cuba, &fws, 1, relAcc, 0., 0, seed, 1, maxEval, 
#          nstart, nincrease, nbatch, 0, NULL, NULL, &neval, &fail, val, err, &chi2)

#    if fail < 0:
#        with gil:
#            print 'WARNING: Error in Vegas integration.'
#    if fail == 0:
#        return 1
#    else:
#        return 0


#cdef int integrate_suave(intFun f, double* a, double* b, void* fparams, 
#                                  int ndim, int fdim, double* val, double* err, double relAcc, 
#                                  int maxEval, int nCores = 0) nogil:

#    cdef:
#        
#        fwrapstruct_cuba fws
#        int fail, nnew, nmin, neval, nregions
#        double chi2, flatness
#        int seed = 0    # Sobol quasi random

#    if nCores > 0:
#        cubacores(nCores, 10000)

#    fws.fparams = fparams
#    fws.f = f
#    fws.a = a
#    fws.b = b

#    nnew = 1000
#    nmin = 2
#    flatness = 25.
#    
#    if maxEval < 1:
#        maxEval = 1000000000
#    
#    if relAcc < 1.e-6:
#        with gil:
#            print 'WARNING: Very low tolerance for SUAVE method (' + str(relAcc) + ').'
#            
#    Suave(ndim, fdim, fwrap_cuba, &fws, 1, relAcc, 0., 0, seed, 1, maxEval, 
#          nnew, nmin, flatness, NULL, NULL, &nregions, &neval, &fail, val, err, &chi2)

#    if fail == 0:
#        return 1
#    else:
#        return 0

#               
#cdef int integrate_divonne(intFun f, double* a, double* b, void* fparams, 
#                                    int ndim,int fdim, double* val, double* err, double relAcc, 
#                                    int maxEval, int nPeakPoints = 0, double* peakPoints = NULL,
#                                    int nCores = 0) nogil:

#    cdef:
#        fwrapstruct_cuba fws
#        int fail, neval, nregions, key1, key2, key3, maxpass
#        double chi2, border, maxchisq, mindeviation
#        double diffi
#        double* peakPointsMapped
#        int ii, jj

#    if nCores > 0:
#        cubacores(nCores, 10000)

#    fws.fparams = fparams
#    fws.f = f
#    fws.a = a
#    fws.b = b

#    key1 = 47
#    key2 = 1
#    key3 = 1
#    maxpass = 5
#    border = 0.
#    maxchisq = 10.
#    mindeviation = 0.25
#    
#    if maxEval < 1:
#        maxEval = 1000000000
#    
#    if relAcc < 1.e-6:
#        with gil:
#            print 'WARNING: Very low tolerance for DIVONNE method (' + str(relAcc) + ').'

#    peakPointsMapped = <double*> malloc(ndim*nPeakPoints * sizeof(double))
#    for jj in range(ndim):
#        diffi = 1./(b[jj] - a[jj])
#        for ii in range(nPeakPoints):
#            peakPointsMapped[ndim*ii+jj] = (peakPoints[ndim*ii+jj] - a[jj])*diffi

#    Divonne(ndim, fdim, fwrap_cuba, &fws, 1, relAcc, 0., 0, 0, 1, maxEval, 
#            key1, key2, key3, maxpass, border, maxchisq, mindeviation, nPeakPoints, ndim, peakPointsMapped, 0, NULL,
#            NULL, NULL, &nregions, &neval, &fail, val, err, &chi2)

#    free(peakPointsMapped)
#    
#    if fail == 0:
#        return 1
#    else:
#        return 0


########################################################################################################################
### Tanh-Sinh quadrature from here on
# I defined the nodes slightly different tahn usual; as "distance to nearest endpoint" [0,1/2] rather than [-1,1].
# Integrand has to be given as two functions in that sense. The full interval of integration is [0,1] then
# (instead of [-1,1]), and transforms have to be done before using this integrator. This aproach increases accuracy 
# significantly if there is a large feature (e.g. singularity) at either endpoints.
ctypedef (int, int, shared_ptr[double], shared_ptr[double]) ruleTS

cdef shared_ptr[ruleTS] ruleTS_strd = make_shared[ruleTS]()
ruleTS_strd.get()[0][0] = 1     # Cython syntax makes this a little bit redundant (the first "[0]"), but whatever
ruleTS_strd.get()[0][1] = 0
ruleTS_strd.get()[0][2] = sp_d_empty(1)
ruleTS_strd.get()[0][3] = sp_d_empty(1)
ruleTS_strd.get()[0][2].get()[0] = 0.5
ruleTS_strd.get()[0][3].get()[0] = co.pihalf


cdef shared_ptr[ruleTS] calcRuleTanhSinh(int nTotal, int nIter, shared_ptr[ruleTS] ruleOld) nogil:
    
    cdef ruleTS* roptr = ruleOld.get()
    cdef shared_ptr[ruleTS] ruleNew = make_shared[ruleTS]()
    cdef ruleTS* rnptr = ruleNew.get()
    cdef int ii, jj, inc
    cdef (double*) no, wo, nn, wn
    cdef double hh
    
    # Hard limit for size of rule.
    
    if nTotal > 1e7:
        critical('utility.numInt.calcRuleTanhSinh', 
            'Requested rule is really large, probably some error somewhere.')
    # Don't wanna throw away data during same run and rest of code below assumes this stays.
    rnptr[0][1] = max(nIter, roptr[0][1])       
    rnptr[0][0] = max(nTotal, (roptr[0][0]-1)*2**(rnptr[0][1]-roptr[0][1])+1)
    
    rnptr[0][2] = sp_d_empty(rnptr[0][0])     # new nodes
    rnptr[0][3] = sp_d_empty(rnptr[0][0])     # new weights
    
    inc = 2**(rnptr[0][1]-roptr[0][1])
    hh = 0.5**rnptr[0][1]                     # h_0 = 1
    no = roptr[0][2].get()
    wo = roptr[0][3].get()
    nn = rnptr[0][2].get()
    wn = rnptr[0][3].get()
    mx.dcopy(roptr[0][0], no, 1, &nn[rnptr[0][0]-1-(roptr[0][0]-1)*inc], inc)
    mx.dcopy(roptr[0][0], wo, 1, &wn[rnptr[0][0]-1-(roptr[0][0]-1)*inc], inc)
    for ii in range(roptr[0][0]-1):
        for jj in range(1, inc):
            nn[rnptr[0][0]-1-ii*inc-jj] = nTS(-hh*(ii*inc+jj))
            wn[rnptr[0][0]-1-ii*inc-jj] = wTS(-hh*(ii*inc+jj))
    for ii in range((roptr[0][0]-1)*inc, rnptr[0][0]):
        nn[rnptr[0][0]-1-ii] = nTS(-hh*ii)
        wn[rnptr[0][0]-1-ii] = wTS(-hh*ii)

    return ruleNew


cdef double nTS(double tt) nogil:
    return 1./(1.+exp(-co.pi*sinh(tt)))
    
cdef double wTS(double tt) nogil:
    return co.pihalf*cosh(tt)/cosh(co.pihalf*sinh(tt))**2
    
cdef shared_ptr[ruleTS] getRuleTanhSinh(int nTotal, int nIter) nogil:
    global ruleTS_strd
    if nIter > ruleTS_strd.get()[0][1] or \
        (nTotal-1)*2**ruleTS_strd.get()[0][1] > (ruleTS_strd.get()[0][0]-1)*2**nIter:
        ruleTS_strd = calcRuleTanhSinh(nTotal, nIter, ruleTS_strd)
    return ruleTS_strd

# Approximate guess for somewhat well behaved integrands.
cdef double _guessTMaxTS(double eps) nogil:
    return -log(eps/co.pi) - sf.lambertw0d(co.pisq*0.5/eps)

# Empirical, inspired from mpmath.quad.
cdef int _guessNIterTS(double eps) nogil:
    return <int> (1.5*log(-co.pihalf*log(eps)) + 1)


cdef int integrate_tanhsinh(intFun fl, intFun fr, void* fparams, double* val, double* err, double absAcc, 
    double relAcc, int nIterMax = 12) nogil:

    cdef int nIter, nTotal, ii, ci, inc, ret, nCenL, nCenR
    cdef shared_ptr[ruleTS] rule
    cdef ruleTS* rptr
    cdef double res, tailErrL, tailErrR, absSumRes, resOld, resOldOld, errTmp
    
    relAcc = sf.clamp(relAcc, co.machineEpsilon, 10.**(-3))
    
    nIter = max(_guessNIterTS(relAcc)+2, 5)
    nTotal = (<int> _guessTMaxTS(relAcc) + 2)*2**nIter + 1

    rule = getRuleTanhSinh(nTotal, nIter)
    rptr = rule.get()
    
    # First approximation
    inc = 2**(rptr[0][1]-nIter+4)
    fl(&rptr[0][2].get()[rptr[0][0]-1], fparams, &res)
    res *= co.pihalf
    absSumRes = fabs(res)
    nCenL = nCenR = 0
    tailErrL = tailErrR = INFINITY
    _extendTail(fl, fparams, rptr, inc, &nCenL, &res, relAcc, &tailErrL, &absSumRes)
    _extendTail(fr, fparams, rptr, inc, &nCenR, &res, relAcc, &tailErrR, &absSumRes)
    resOld = INFINITY
    
    # Refine and extent loop
    for ci in range(nIter-3, nIterMax+1):
        rule = getRuleTanhSinh((max(nCenL,nCenR)*4 + 1), ci)
        rptr = rule.get()        
        inc = 2**(rptr[0][1]-ci)
        resOldOld = 2.*resOld
        resOld = 2.*res
        _refineCenter(fl, fparams, rptr, inc, &nCenL, &res, &absSumRes)
        _refineCenter(fr, fparams, rptr, inc, &nCenR, &res, &absSumRes)
        while True:
            rule = getRuleTanhSinh((max(nCenL,nCenR)*2 + 11), ci)
            rptr = rule.get()        
            inc = 2**(rptr[0][1]-ci)
            _extendTail(fl, fparams, rptr, inc, &nCenL, &res, 0.1*relAcc, &tailErrL, &absSumRes)
            _extendTail(fr, fparams, rptr, inc, &nCenR, &res, 0.1*relAcc, &tailErrR, &absSumRes)
            if max(nCenL,nCenR)*2 + 7 < rptr[0][0]:
                break
        # Error estimates were initially inspired/taken from
        # Bailey, https://www.davidhbailey.com/dhbpapers/dhb-tanh-sinh.pdf
        # But these make more sense to me and seem to work better than the reference. See inside _extendTail as well.
        errTmp = max(tailErrL, tailErrR, fabs(res-resOld), fabs(res-resOldOld))
        if errTmp < relAcc*fabs(res) + absAcc:
            val[0] = res/2**(ci+1.)
            err[0] = errTmp
            return co.success
    
    # Did not achieve accuracy, but we can log if we can see what probably went wrong.
    error('utility.numInt.integrate_tanhsinh',
        'Did not achieve requested accuracy after maximum iterations.')
    if errTmp < co.machineEpsilon*absSumRes*sqrt(nCenL+nCenR):
        error('utility.numInt.integrate_tanhsinh',
            'One reason might be rounding errors.')
    if tailErrL >= max(tailErrR, fabs(res-resOld), fabs(res-resOldOld)):
        error('utility.numInt.integrate_tanhsinh',
            'Likely reason is badly behaved integrand at the left end.')
    elif tailErrR >= max(tailErrL, fabs(res-resOld), fabs(res-resOldOld)):
        error('utility.numInt.integrate_tanhsinh',
            'Likely reason is badly behaved integrand at the right end.')
    else:
        error('utility.numInt.integrate_tanhsinh',
            'Likely reason is slow convergence of badly behaved integrand.')
        
    # Return last value anyway, but return warning integer as well.
    val[0] = res/2**(ci+1.)
    err[0] = errTmp
    return co.warn


cdef inline void _extendTail(intFun ff, void* fparams, ruleTS* rptr, int inc, int* nCen, double* resAdd, double relAcc, 
    double* tailErr, double* resAddAbs) nogil:

    cdef double val, valOld, endBehavior, tmp
    cdef (double*) nds, wghts
    cdef int ii, jj, nTotalM1
    cdef double endBehaviorPower = 1. # TODO what is necessary at all?
    
    nTotalM1 = rptr[0][0]-1
    nds = rptr[0][2].get()
    wghts = rptr[0][3].get()

    if ff(&nds[nTotalM1-nCen[0]*inc], fparams, &val) == co.success and isfinite(val):
        val *= wghts[nTotalM1-nCen[0]*inc]
        for jj in range(nCen[0]+1, rptr[0][0]//inc):   
            valOld = val
            ii = jj*inc
            # This here catches some evaluation errors reported by the function, but not all.
            # Need this because we approach end points of interval very aggressively, and this is a common error.
            if not (ff(&nds[nTotalM1-ii], fparams, &val) == co.success and isfinite(val)):
                break
            val *= wghts[nTotalM1-ii]
            tmp = log(nds[nTotalM1-ii]/nds[nTotalM1-(ii-inc)])
            tmp = (tmp-log(fabs(valOld/val)*wghts[nTotalM1-ii]/wghts[nTotalM1-(ii-inc)]))/tmp
            endBehavior = sf.clamp(tmp, 100*co.machineEpsilon, 1.)
            nCen[0] = jj
            resAdd[0] += val
            resAddAbs[0] += fabs(val)
            tailErr[0] = fabs(val)/endBehavior**endBehaviorPower
            if wghts[nTotalM1-ii] < relAcc*wghts[nTotalM1] and \
                fabs(val) < endBehavior**endBehaviorPower*relAcc*fabs(resAdd[0]):  
                break
    return

cdef inline void _refineCenter(intFun ff, void* fparams, ruleTS* rptr, int inc, int* nCen, double* resAdd, 
    double* resAddAbs) nogil:

    cdef double tmp
    cdef (double*) nds, wghts
    cdef int ii, jj, nTotalM1
    
    nTotalM1 = rptr[0][0]-1
    nds = rptr[0][2].get()
    wghts = rptr[0][3].get()
    for jj in range(nCen[0]):
        ii = (2*jj+1)*inc
        ff(&nds[nTotalM1-ii], fparams, &tmp)
        tmp *= wghts[nTotalM1-ii]
        resAdd[0] += tmp
        resAddAbs[0] += fabs(tmp)
    nCen[0] *= 2
    return


cdef struct fwrapstruct_tanhsinh:
    void* fparams
    intFun ff
    double* a
    double* b
    double dab


cdef int flwrap_tanhsinh(double* xx, void* params, double* out) nogil:

    cdef:
        fwrapstruct_tanhsinh* ss = <fwrapstruct_tanhsinh*> params
        double xsca
        int ret
    xsca = ss[0].dab*xx[0] + ss[0].a[0]
    ret = ss[0].ff(&xsca, ss[0].fparams, out)
    out[0] *= ss[0].dab
    return ret


cdef int frwrap_tanhsinh(double* xx, void* params, double* out) nogil:

    cdef:
        fwrapstruct_tanhsinh* ss = <fwrapstruct_tanhsinh*> params
        double xsca
        int ret
    xsca = ss[0].b[0] - ss[0].dab*xx[0]
    ret = ss[0].ff(&xsca, ss[0].fparams, out)
    out[0] *= ss[0].dab
    return ret
    

########################################################################################################################
#### Final exposed integration function with method selection.

cdef int integrate(intFun f, double* a, double* b, void* fparams, int ndim, int fdim, double* val, 
    double* errIn = <double*> NULL, double absAcc = 0., double relAcc = 1.e-12, int maxEval = 0, int errNorm = 0, 
    int method = 0) nogil:

    cdef:
        double* err
        int ret
        fwrapstruct_tanhsinh ss_tanhsinh
            
    err = <double*> malloc(fdim*sizeof(double)) if NULL == errIn else errIn
    maxEval = co.INT_MAX if maxEval == 0 else maxEval
    
    if method == 0:
        ret = integrate_cubature(f, a, b, fparams, ndim, fdim, val, err, absAcc, relAcc, maxEval, errNorm)
    # TODO Decide what to do with Monte Carlo integration routines from Cuba.
#    elif method == 1 and ndim > 1:
#        ret = integrate_cuhre(f, a, b, fparams, ndim, fdim, val, err, relAcc, maxEval)
#    elif method == 2:
#        ret = integrate_vegas(f, a, b, fparams, ndim, fdim, val, err, relAcc, maxEval)
#    elif method == 3:
#        ret = integrate_suave(f, a, b, fparams, ndim, fdim, val, err, relAcc, maxEval)
#    elif method == 4:
#        ret = integrate_divonne(f, a, b, fparams, ndim, fdim, val, err, relAcc, maxEval)
    elif method == 5 and ndim == 1 and fdim == 1:   # Could be easily extended to fdim > 1 if needed.
        ss_tanhsinh.a = a
        ss_tanhsinh.b = b
        ss_tanhsinh.dab = b[0] - a[0]
        ss_tanhsinh.ff = f
        ss_tanhsinh.fparams = fparams
        ret = integrate_tanhsinh(&flwrap_tanhsinh, &frwrap_tanhsinh, &ss_tanhsinh, val, err, absAcc, relAcc, 
            nIterMax = <int> (log2(maxEval)-1.) )
    else:
        critical('utility.numInt.integrate', 
            'Numerical integration method not implemented for given parameters.')

    if errIn == <double*> NULL:
        free(err)
    
    return ret



######################################################################################################################## 
###                                                                                         ###
######################################################################################################################## 


#cdef int integrateMpf(intFunMpf f, mp.mpf* a, mp.mpf* b, void* fparams, nt ndim, int fdim, mp.mpf* val, 
#    mp.mpf* errIn = <mp.mpf*> NULL, mp.mpf* absAcc = NULL, mp.mpf* relAcc = NULL, int maxEval = 0, int errNorm = 0, 
#    int method = 0) nogil:

#    cdef:
#        mp.mpf* err
#        int ret
#        unsigned int prec
#    
#    
#    # TODO NULL check etc.
#    
#    prec = mp.get_prec(val) + 10    # TODO extra precision what sensible?
#            
#    if errIn == <mp.mpf*> NULL:
#        err = mp.malloc_init2_arr(fdim, prec)
#    else:
#        err = errIn

#    if method == 0:
#        ret = integrate_tanhsinhMpf(f, a, b, fparams, ndim, fdim, val, err, absAcc, relAcc, maxEval, errNorm)
#    else:
#        he.critical('integrateMpf', 'Numerical integration method (' + str(method) + ') not implemented.')

#    if errIn == <mp.mpf*> NULL:
#        free(err)
#    
#    return ret
    
    
########################################################################################################################
### Tanh-Sinh quadrature for multiple precision.
# Otherwise same as double implementation above.
ctypedef (int, int, shared_ptr[mp.mpf], shared_ptr[mp.mpf]) ruleTSMpf

cdef shared_ptr[ruleTSMpf] ruleTSMpf_strd = make_shared[ruleTSMpf]()
ruleTSMpf_strd.get()[0][0] = 1
ruleTSMpf_strd.get()[0][1] = 0
ruleTSMpf_strd.get()[0][2] = mp.sp_mpf_empty(1, 100)
ruleTSMpf_strd.get()[0][3] = mp.sp_mpf_empty(1, 100)
mp.set_si(ruleTSMpf_strd.get()[0][2].get(), 1)
mp.div_si(ruleTSMpf_strd.get()[0][2].get(), ruleTSMpf_strd.get()[0][2].get(), 2)
mp.const_pi(ruleTSMpf_strd.get()[0][3].get())
mp.div_si(ruleTSMpf_strd.get()[0][3].get(), ruleTSMpf_strd.get()[0][3].get(), 2)


cdef shared_ptr[ruleTSMpf] calcRuleTanhSinhMpf(int nTotal, int nIter, shared_ptr[ruleTSMpf] ruleOld, int prec) nogil:
    
    cdef ruleTSMpf* roptr = ruleOld.get()
    cdef shared_ptr[ruleTSMpf] ruleNew = make_shared[ruleTSMpf]()
    cdef ruleTSMpf* rnptr = ruleNew.get()
    cdef int ii, jj, inc
    cdef (mp.mpf*) no, wo, nn, wn
    cdef mp.mpf hh, tmp
    
    # Don't wanna throw away data during same run and rest of code below assumes this stays.
    rnptr[0][1] = max(nIter, roptr[0][1])       
    rnptr[0][0] = max(nTotal, (roptr[0][0]-1)*2**(rnptr[0][1]-roptr[0][1])+1)
    
    rnptr[0][2] = mp.sp_mpf_empty(rnptr[0][0], prec)     # new nodes
    rnptr[0][3] = mp.sp_mpf_empty(rnptr[0][0], prec)     # new weights
    
    inc = 2**(rnptr[0][1]-roptr[0][1])
    mp.init2(&tmp, prec)
    mp.init2(&hh, prec)
    mp.set_si(&hh, 1)
    mp.div_si(&hh, &hh, 2)
    mp.pow_si(&hh, &hh, rnptr[0][1])    # h_0 = 1
    if prec <= mp.get_prec(rnptr[0][2].get()):
        no = roptr[0][2].get()
        wo = roptr[0][3].get()
        nn = rnptr[0][2].get()
        wn = rnptr[0][3].get()
        mp.copyTo_arr(roptr[0][0], no, 1, &nn[rnptr[0][0]-1-(roptr[0][0]-1)*inc], inc)
        mp.copyTo_arr(roptr[0][0], wo, 1, &wn[rnptr[0][0]-1-(roptr[0][0]-1)*inc], inc)
        for ii in range(roptr[0][0]-1):
            for jj in range(1, inc):
                mp.mul_si(&tmp, &hh, -(ii*inc+jj))
                nTSMpf(&tmp, &nn[rnptr[0][0]-1-ii*inc-jj])
                wTSMpf(&tmp, &wn[rnptr[0][0]-1-ii*inc-jj])
        for ii in range((roptr[0][0]-1)*inc, rnptr[0][0]):
            mp.mul_si(&tmp, &hh, -ii)
            nTSMpf(&tmp, &nn[rnptr[0][0]-1-ii])
            wTSMpf(&tmp, &wn[rnptr[0][0]-1-ii])
    else:
        # Have to do all
        for ii in range(rnptr[0][0]):
            mp.mul_si(&tmp, &hh, -ii)
            nTSMpf(&tmp, &nn[rnptr[0][0]-1-ii])
            wTSMpf(&tmp, &wn[rnptr[0][0]-1-ii])
    mp.clear(&hh)
    mp.clear(&tmp)
    return ruleNew


cdef void nTSMpf(const mp.mpf* tt, mp.mpf* out) nogil:
    cdef mp.mpf tmp, tmp2
    cdef int prec = mp.get_prec(out)
    mp.init2(&tmp, prec+10)
    mp.init2(&tmp2, prec+10)
    mp.sinh(&tmp, tt)
    mp.const_pi(&tmp2)
    mp.mul(&tmp, &tmp, &tmp2)
    mp.mul_si(&tmp, &tmp, -1)
    mp.exp(&tmp, &tmp)
    mp.add_si(&tmp, &tmp, 1)
    mp.set_si(&tmp2, 1)
    mp.div(out, &tmp2, &tmp)
    mp.clear(&tmp)
    mp.clear(&tmp2)
    return
    
cdef void wTSMpf(const mp.mpf* tt, mp.mpf* out) nogil:
    cdef mp.mpf tmp, tmp2
    cdef int prec = mp.get_prec(out)
    mp.init2(&tmp, prec+10)
    mp.init2(&tmp2, prec+10)
    mp.sinh(&tmp, tt)
    mp.const_pi(&tmp2)
    mp.mul(&tmp, &tmp, &tmp2)
    mp.div_si(&tmp, &tmp, 2)
    mp.cosh(&tmp, &tmp)
    mp.sqr(&tmp, &tmp)
    mp.cosh(&tmp2, tt)
    mp.div(&tmp, &tmp2, &tmp)
    mp.const_pi(&tmp2)
    mp.mul(&tmp, &tmp, &tmp2)
    mp.div_si(out, &tmp, 2)
    return
    
cdef shared_ptr[ruleTSMpf] getRuleTanhSinhMpf(int nTotal, int nIter, int prec) nogil:
    global ruleTSMpf_strd
    if nIter > ruleTSMpf_strd.get()[0][1] or \
        (nTotal-1)*2**ruleTSMpf_strd.get()[0][1] > (ruleTSMpf_strd.get()[0][0]-1)*2**nIter or \
        prec > mp.get_prec(ruleTSMpf_strd.get()[0][2].get()):
        ruleTSMpf_strd = calcRuleTanhSinhMpf(nTotal, nIter, ruleTSMpf_strd, prec)
    return ruleTSMpf_strd


cdef int integrate_tanhsinhMpf(intFunMpf fl, intFunMpf fr, void* fparams, mp.mpf* val, mp.mpf* err, mp.mpf* absAccIn, 
    mp.mpf* relAccIn, int nIterMax = 15) nogil:

    cdef int nIter, nTotal, ii, ci, inc, ret, nCenL, nCenR, prec, wprec
    cdef shared_ptr[ruleTSMpf] rule
    cdef ruleTSMpf* rptr
    cdef mp.mpf res, resOld, resOldOld, tailErrL, tailErrR, absSumRes, relAcc, absAcc, tmp, tmp2, meps
    
    prec = mp.get_prec(val)
    wprec = prec + 10
    
    mp.init2(&relAcc, wprec)
    mp.init2(&absAcc, wprec)
    mp.init2(&meps, wprec)
    mp.init2(&tmp, wprec)
    mp.init2(&tmp2, wprec)
    mp.init2(&res, wprec)
    mp.init2(&resOld, wprec)
    mp.init2(&resOldOld, wprec)
    mp.init2(&tailErrL, wprec)
    mp.init2(&tailErrR, wprec)
    mp.init2(&absSumRes, wprec)
    
    mp.set_si(&meps, 2)
    mp.pow_si(&meps, &meps, -prec+1)
    mp.set_si(&tmp, 2)
    mp.pow_si(&tmp, &tmp, -10)
    mp.clamp(&relAcc, relAccIn, &meps, &tmp)

    mp.set(&absAcc, absAccIn)   # TODO Clamp somehow?
    
    nIter = max(_guessNIterTS(mp.get_d(&relAcc))+2, 5)
    nTotal = (<int> _guessTMaxTS(mp.get_d(&relAcc)) + 2)*2**nIter + 1

    rule = getRuleTanhSinhMpf(nTotal, nIter, wprec)
    rptr = rule.get()
    
    # First approximation
    inc = 2**(rptr[0][1]-nIter+4)
    fl(&rptr[0][2].get()[rptr[0][0]-1], fparams, &res)
    mp.const_pi(&tmp)
    mp.mul(&res, &res, &tmp)
    mp.div_si(&res, &res, 2)
    mp.abs(&absSumRes, &res)
    nCenL = nCenR = 0
    
    mp.set_inf(&tailErrL, 1)
    mp.set_inf(&tailErrR, 1)
    _extendTailMpf(fl, fparams, rptr, inc, &nCenL, &res, &relAcc, &tailErrL, &absSumRes)
    _extendTailMpf(fr, fparams, rptr, inc, &nCenR, &res, &relAcc, &tailErrR, &absSumRes)
    mp.set_inf(&resOld, 1)
    
    # Refine and extent loop
    mp.div_si(&relAcc, &relAcc, 10)     # Safety
    for ci in range(nIter-3, nIterMax+1):
        rule = getRuleTanhSinhMpf((max(nCenL,nCenR)*4 + 1), ci, wprec)
        rptr = rule.get()        
        inc = 2**(rptr[0][1]-ci)
        mp.mul_si(&resOldOld, &resOld, 2)
        mp.mul_si(&resOld, &res, 2)
        _refineCenterMpf(fl, fparams, rptr, inc, &nCenL, &res, &absSumRes)
        _refineCenterMpf(fr, fparams, rptr, inc, &nCenR, &res, &absSumRes)
        while True:
            rule = getRuleTanhSinhMpf(max(nCenL,nCenR)*2 + 11, ci, wprec)
            rptr = rule.get()        
            inc = 2**(rptr[0][1]-ci)
            _extendTailMpf(fl, fparams, rptr, inc, &nCenL, &res, &relAcc, &tailErrL, &absSumRes)
            _extendTailMpf(fr, fparams, rptr, inc, &nCenR, &res, &relAcc, &tailErrR, &absSumRes)
            if max(nCenL,nCenR)*2 + 7 < rptr[0][0]:
                break
        mp.sub(&tmp, &res, &resOld)
        mp.abs(&tmp, &tmp)
        mp.sub(&tmp2, &res, &resOldOld)
        mp.abs(&tmp2, &tmp2)
        mp.max(&tmp, &tmp, &tmp2)
        mp.max(&tmp, &tmp, &tailErrL)
        mp.max(&tmp, &tmp, &tailErrR)
        mp.abs(&tmp2, &res)
        mp.mul(&tmp2, &tmp2, &relAcc)
        mp.add(&tmp2, &tmp2, &absAcc)
        if mp.cmp(&tmp, &tmp2) == -1:
            mp.set_si(&tmp2, 2)
            mp.pow_si(&tmp2, &tmp2, ci+1)
            mp.div(val, &res, &tmp2)
            mp.set(err, &tmp)
            
            mp.clear(&relAcc)
            mp.clear(&absAcc)
            mp.clear(&meps)
            mp.clear(&tmp)
            mp.clear(&tmp2)
            mp.clear(&res)
            mp.clear(&resOld)
            mp.clear(&resOldOld)
            mp.clear(&tailErrL)
            mp.clear(&tailErrR)
            mp.clear(&absSumRes)
            return co.success
    
    # Did not achieve accuracy, but we can log if we can see what probably went wrong.
    error('utility.numInt.integrate_tanhsinhMpf',
        'Did not achieve requested accuracy after maximum iterations.')
    mp.set_si(&tmp2, nCenL+nCenR)
    mp.sqrt(&tmp2, &tmp2)
    mp.mul(&tmp2, &tmp2, &absSumRes)
    mp.mul(&tmp2, &tmp2, &meps)
    if mp.cmp(&tmp, &tmp2) == -1:
        error('utility.numInt.integrate_tanhsinh',
            'One reason might be rounding errors.')
    if mp.cmp(&tailErrL, &tmp) >= 0:
        error('utility.numInt.integrate_tanhsinhMpf',
            'Likely reason is badly behaved integrand at the left end.')
    elif mp.cmp(&tailErrR, &tmp) >= 0:
        error('utility.numInt.integrate_tanhsinhMpf',
            'Likely reason is badly behaved integrand at the right end.')
    else:
        error('utility.numInt.integrate_tanhsinhMpf',
            'Likely reason is slow convergence of badly behaved integrand.')
        
    # Return last value anyway
    mp.set_si(&tmp2, 2)
    mp.pow_si(&tmp2, &tmp2, ci+1)
    mp.div(val, &res, &tmp2)
    mp.set(err, &tmp)
    
    mp.clear(&relAcc)
    mp.clear(&absAcc)
    mp.clear(&meps)
    mp.clear(&tmp)
    mp.clear(&tmp2)
    mp.clear(&res)
    mp.clear(&resOld)
    mp.clear(&resOldOld)
    mp.clear(&tailErrL)
    mp.clear(&tailErrR)
    mp.clear(&absSumRes)
    return co.warn


cdef inline void _extendTailMpf(intFunMpf ff, void* fparams, ruleTSMpf* rptr, int inc, int* nCen, 
    mp.mpf* resAdd, mp.mpf* relAcc, mp.mpf* tailErr, mp.mpf* resAddAbs) nogil:

    cdef mp.mpf val, valOld, endBehavior, tmp, tmp2, tmp3, meps
    cdef (mp.mpf*) nds, wghts
    cdef int ii, jj, nTotalM1, prec
    cdef int endBehaviorPower = 1   # TODO For now. What is necessary?
    
    nTotalM1 = rptr[0][0]-1
    nds = rptr[0][2].get()
    wghts = rptr[0][3].get()
    prec = mp.get_prec(resAdd)

    mp.init2(&val, prec)
    mp.init2(&valOld, prec)
    mp.init2(&tmp, prec)
    mp.init2(&tmp2, prec)
    mp.init2(&tmp3, prec)
    mp.init2(&endBehavior, prec)
    mp.init2(&meps, prec)
    
    mp.set_si(&meps, 2)
    mp.pow_si(&meps, &meps, -prec+1)
    # Tail left
    if ff(&nds[nTotalM1-nCen[0]*inc], fparams, &val) == co.success and mp.number_p(&val) != 0:
        mp.mul(&val, &val, &wghts[nTotalM1-nCen[0]*inc])
        for jj in range(nCen[0]+1, rptr[0][0]//inc):   
            mp.set(&valOld, &val)
            ii = jj*inc
            # This here catches some evaluation errors reported by the function, but not all.
            # Need this because we approach end points of interval very aggressively, and this is a common error.
            if not (ff(&nds[nTotalM1-ii], fparams, &val) == co.success and mp.number_p(&val) != 0):
                break
            mp.mul(&val, &val, &wghts[nTotalM1-ii])
            mp.div(&tmp, &nds[nTotalM1-ii], &nds[nTotalM1-(ii-inc)])
            mp.log(&tmp, &tmp)
            mp.div(&tmp2, &valOld, &val)
            mp.abs(&tmp2, &tmp2)
            mp.mul(&tmp2, &tmp2, &wghts[nTotalM1-ii])
            mp.div(&tmp2, &tmp2, &wghts[nTotalM1-(ii-inc)])
            mp.log(&tmp2, &tmp2)
            mp.sub(&tmp2, &tmp, &tmp2)
            mp.div(&endBehavior, &tmp2, &tmp)
            
            mp.mul_si(&tmp, &meps, 100)
            mp.set_si(&tmp2, 1)
            mp.clamp(&endBehavior, &endBehavior, &tmp, &tmp2)
            mp.pow_si(&endBehavior, &endBehavior, endBehaviorPower)
            mp.mul(&tmp, &wghts[nTotalM1], relAcc)
            mp.abs(&tmp2, &val)
            mp.abs(&tmp3, resAdd)
            mp.mul(&tmp3, &tmp3, &endBehavior)
            mp.mul(&tmp3, &tmp3, relAcc)
            nCen[0] = jj
            mp.add(resAdd, resAdd, &val)
            mp.div(tailErr, &val, &endBehavior)
            mp.abs(tailErr, tailErr)
            if mp.cmp(&wghts[nTotalM1-ii], &tmp) == -1 and mp.cmp(&tmp2, &tmp3) == -1:
                break
    mp.clear(&val)
    mp.clear(&valOld)
    mp.clear(&tmp)
    mp.clear(&tmp2)
    mp.clear(&tmp3)
    mp.clear(&endBehavior)
    mp.clear(&meps)
    return


cdef inline void _refineCenterMpf(intFunMpf ff, void* fparams, ruleTSMpf* rptr, int inc, int* nCen, 
    mp.mpf* resAdd, mp.mpf* resAddAbs) nogil:

    cdef mp.mpf tmp
    cdef (mp.mpf*) nds, wghts
    cdef int ii, jj, nTotalM1
    
    nTotalM1 = rptr[0][0]-1
    nds = rptr[0][2].get()
    wghts = rptr[0][3].get()
    mp.init2(&tmp, mp.get_prec(resAdd))
    for jj in range(nCen[0]):
        ii = (2*jj+1)*inc
        ff(&nds[nTotalM1-ii], fparams, &tmp)
        mp.mul(&tmp, &tmp, &wghts[nTotalM1-ii])
        mp.add(resAdd, resAdd, &tmp)
        mp.abs(&tmp, &tmp)
        mp.add(resAddAbs, resAddAbs, &tmp)
    nCen[0] *= 2
    mp.clear(&tmp)
    return



