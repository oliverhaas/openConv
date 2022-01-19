

from .helper cimport *
from . cimport matrix as mat


########################################################################################################################
# Polynomial inter-/extrapolation on equidistant grid
cdef double polInt(double* data, int nData, double xx) nogil:

    cdef:
        int ii, mm, ns
        double* cc = NULL
        double* dd = NULL
        double den, res

    cc = <double*> malloc(nData*sizeof(double))
    dd = <double*> malloc(nData*sizeof(double))
    ns = <int> (xx+0.5)
    ns = min(max(ns,0),nData-1)
    for ii in range(nData):
        cc[ii] = data[ii]
        dd[ii] = data[ii]

    res = data[ns]
    ns -= 1
    for mm in range(1,nData):
        for ii in range(nData-mm):
            den = (dd[ii]-cc[ii+1])/mm
            dd[ii] = (ii+mm-xx)*den
            cc[ii]= (ii-xx)*den
        if 2*(ns+1) < nData-mm:
            res += cc[ns+1]
        else:
            res += dd[ns]
            ns -= 1
    free(cc)
    free(dd)

    return res



########################################################################################################################

cdef:
    int one = 1

ctypedef struct splEqHlpr:
    double xMin, xMax, dx, dxi
    int nx, nc, nt, dgr, dgrM1Hlf, nFillL, nFillR
    (double*) cc, tt

# Inspired by numerical recipes, scipy bspline
cdef Interpolator* SplEq(double* yy, double xMin, double xMax, int nx, int dgr = 3, int nDersL = 0,
    int* derOrdsL = NULL, double* derValsL = NULL, int nDersR = 0, int* derOrdsR = NULL, double* derValsR = NULL) nogil:

    cdef:
        Interpolator* interp
        splEqHlpr* he
        int ii, jj, kk, ll, kl, ku, ldab
        (double*) ab, bSpStncl
        int* ipiv

    # Check inputs
    if dgr <= 2 or dgr % 2 == 0:
        critical('utility.interpolate.SplEq',
            'Only odd dgr bigger or equal 3 supported for now.')
    if nx + nDersL + nDersR < dgr+1:
        critical('utility.interpolate.SplEq',
            'Not enough points and/or boundary derivative values.')
    # Is there too much or not enough additional information at the boundaries?
    if nDersL > (dgr-1)//2 or nDersR > (dgr-1)//2:
        critical('utility.interpolate.SplEq',
            'Not right number of boundary information.')

    interp = <Interpolator*> malloc(sizeof(Interpolator))
    he = <splEqHlpr*> malloc(sizeof(splEqHlpr))

    interp.helper = he
    interp.interpolate = _interpolate_SplEq
    interp.interpolateD = _interpolateD_SplEq
    interp.free = _free_SplEq

    he.xMin = xMin
    he.xMax = xMax
    he.nx = nx
    he.dgr = dgr
    he.dgrM1Hlf = (he.dgr-1)/2
    he.dx = (xMax-xMin)/(he.nx-1)
    he.dxi = 1./he.dx
    
    # Number of not-a-knot conditions which have to be filled
    he.nFillL = he.dgrM1Hlf - nDersL
    he.nFillR = he.dgrM1Hlf - nDersR

    he.nc = he.nx + nDersL + nDersR
    he.cc = <double*> malloc(he.nc*sizeof(double))
    he.nt = he.nx + 2*he.dgr - he.nFillL - he.nFillR
    he.tt = <double*> malloc(he.nt*sizeof(double))
    for ii in range(he.dgr+1):
        he.tt[ii] = 0.
    for ii in range(he.dgr+1):
        he.tt[he.nt-1-ii] = he.nx-1.
    for ii in range(he.dgr+1, he.nt-he.dgr-1):
        he.tt[ii] = ii-he.dgr+he.nFillL

    kl = dgr
    ku = dgr
    ldab = 2*kl+ku+1
    ab = <double*> calloc(ldab*he.nc, sizeof(double))

    bSpStncl = <double*> malloc(2*(he.dgr+1)*sizeof(double))

    _deBoor_D(he.tt, 0, he.dgr, he.dgr, 0, bSpStncl)
    he.cc[0] = yy[0]
    mat.dcopy(he.dgr+1, bSpStncl, 1, &ab[kl+ku], ldab-1)
            
    for ii in range(nDersL):
        _deBoor_D(he.tt, 0, he.dgr, he.dgr, derOrdsL[ii], bSpStncl)
        he.cc[1+ii] = derValsL[ii]
        mat.dcopy(he.dgr+1, bSpStncl, 1, &ab[kl+ku+1+ii], ldab-1)
        
    for ii in range(1,he.nFillL+1):
        _deBoor_D(he.tt, ii, he.dgr, he.dgr, 0, bSpStncl)
        he.cc[nDersL+ii] = yy[ii]
        mat.dcopy(he.dgr+1, bSpStncl, 1, &ab[(kl+ku+nDersL+ii)], ldab-1)
    
    for ii in range(he.nFillL+1,min(2*he.dgr,(he.nx-1)//2)):
        _deBoor_D(he.tt, ii, he.dgr, he.dgr+ii-he.nFillL, 0, bSpStncl)
        he.cc[nDersL+ii] = yy[ii]
        mat.dcopy(he.dgr, bSpStncl, 1, &ab[ldab*(ii-he.nFillL)+(kl+ku)+he.dgrM1Hlf], ldab-1)

    if he.nx-4*he.dgr > 0:
        _deBoor_D(he.tt, he.dgr+he.nFillL-nDersL, he.dgr, 2*he.dgr-nDersL, 0, bSpStncl)
        for ii in range(2*he.dgr,he.nx-2*he.dgr):
            mat.dcopy(he.dgr, bSpStncl, 1, &ab[ldab*(ii-he.nFillL)+(kl+ku)+he.dgrM1Hlf], ldab-1)
            he.cc[nDersL+ii] = yy[ii]
            
    for ii in range(max(he.nx-(2*he.dgr),(he.nx-1)//2), he.nx-(he.nFillR+1)):
        _deBoor_D(he.tt, ii, he.dgr, he.dgr+ii-he.nFillL, 0, bSpStncl)
        mat.dcopy(he.dgr, bSpStncl, 1, &ab[ldab*(ii-he.nFillL)+(kl+ku)+he.dgrM1Hlf], ldab-1)
        he.cc[nDersL+ii] = yy[ii]
        
    for ii in range(he.nx-(he.nFillR+1), he.nx-1):
        _deBoor_D(he.tt, ii, he.dgr, he.nt-he.dgr-2, 0, bSpStncl)
        mat.dcopy(he.dgr+1, bSpStncl, 1, 
            &ab[ldab*(he.nx-he.nFillR-he.nFillL-2)+(kl+ku)+he.dgrM1Hlf+2+ii-he.nx+he.nFillR], ldab-1)
        he.cc[nDersL+ii] = yy[ii]

    for ii in range(nDersR):
        _deBoor_D(he.tt, he.nx-1, he.dgr, he.nt-he.dgr-2, derOrdsR[ii], bSpStncl)
        he.cc[he.nc-2-ii] = derValsR[ii]
        mat.dcopy(he.dgr+1, bSpStncl, 1, &ab[ldab*(he.nc-1-he.dgr)+(kl+ku)+he.dgr-1-ii], ldab-1)
        
    _deBoor_D(he.tt, he.nx-1, he.dgr, he.nt-he.dgr-2, 0, bSpStncl)
    mat.dcopy(he.dgr+1, bSpStncl, 1, &ab[ldab*(he.nc-1-he.dgr)+(kl+ku)+he.dgr], ldab-1)
    he.cc[he.nc-1] = yy[he.nx-1]

    free(bSpStncl)
    ipiv = <int*> malloc(he.nc*sizeof(int))
    mat.dgbsv(&he.nc, &kl, &ku, &one, ab, &ldab, ipiv, he.cc, &he.nc)
    free(ab)
    free(ipiv)          

    return interp


cdef int _interpolate_SplEq(Interpolator* me, double* xx, double* out) nogil:
    return me.interpolateD(me, xx, out, 0)
    

cdef int _interpolateD_SplEq(Interpolator* me, double* xx, double* out, int deriv) nogil:

    cdef:
        splEqHlpr* he = <splEqHlpr*> me.helper
        double* bsplVals = <double*> malloc(2*(he.dgr+1)*sizeof(double))
        int ind, jj
        double xred

    xred = (xx[0]-he.xMin)*he.dxi
    ind = min(max(<int> xred - he.nFillL,0)+he.dgr, he.nc-1)
    _deBoor_D(he.tt, xred, he.dgr, ind, deriv, bsplVals)
    out[0] = 0.    
    for jj in range(he.dgr+1):
        out[0] += he.cc[ind-he.dgr+jj]*bsplVals[jj]
    free(bsplVals)

    return 0


cdef void _free_SplEq(Interpolator* me) nogil:

    cdef splEqHlpr* helper = <splEqHlpr*> me.helper

    free(helper.cc)
    free(helper)
    free(me)

    return


# Inspired by scipy/fitpack.
# Output array result has to have size 2*(kk+1).
cdef int _deBoor_D(double* tt, double xx, int kk, int ell, int mm, double* result) nogil:

    cdef:
        double* h2 = result + kk + 1
        double* h1 = result
        double xa, xb, ww
        int ind, jj, nn

    result[0] = 1.
    for jj in range(1, kk-mm+1):
        memcpy(h2, h1, jj*sizeof(double))
        h1[0] = 0.
        for nn in range(1, jj+1):
            ind = ell+nn
            xb = tt[ind]
            xa = tt[ind-jj]
            if xb == xa:
                h1[nn] = 0.
                continue
            ww = h2[nn-1]/(xb-xa)
            h1[nn-1] += ww*(xb-xx)
            h1[nn] = ww*(xx-xa)
    for jj in range(kk-mm+1,kk+1):
        memcpy(h2, h1, jj*sizeof(double))
        h1[0] = 0.
        for nn in range(1,jj+1):
            ind = ell+nn
            xb = tt[ind]
            xa = tt[ind-jj]
            if xb == xa:
                h1[mm] = 0.
                continue
            ww = jj*h2[nn-1]/(xb-xa)
            h1[nn-1] -= ww
            h1[nn] = ww

    return co.success



########################################################################################################################

#ctypedef struct flHoEqHlpr:
#    double xMin, xMax, dx, dxi
#    int nx, dgr, nStencil
#    (double*) data, weights
#    shared_ptr[double] weights_sp

#### Floater Hormann weights
#cdef void _flHoEqWeights(int nn, int dd, double* wghts) nogil:
#    cdef int ii, jj, kk
#    cdef long double prod, sm
#    for kk in range(dd+2):    # weights keep repeating after this
#        sm = 0
#        for ii in range(max(0,dd-kk), dd+1):
#            prod = 1
#            for jj in range(dd-ii):
#                prod *= dd+1+ii-jj
#            for jj in range(dd-ii, dd+1):
#                prod *= dd+1+ii-jj
#            sm += (-1)**(kk-dd+ii) / prod
#        wghts[kk] = sm
#    # wghts[dd] = 2**dd
#    return

## Cache interface for repeated uses
#cdef int flHoEqDgrMax = 1000
#cdef shared_ptr[double] flHoEqWeights(int nn, int dd) nogil:
#    global flHoEqDgrMax
#    if dd >= flHoEqDgrMax:
#        critical('utility.interpolate.flHoEqWeights', 'Degree too large for cache implementation.')
#    return flHoEqWghtsCch.get(nn*flHoEqDgrMax+dd)

#cdef class FlHoEqWeightsCache(ca.SpDblCache):
#    
#    cdef shared_ptr[double] calc(FlHoEqWeightsCache self, long long key) nogil:
#        global flHoEqDgrMax
#        cdef shared_ptr[double] val = sp_d_empty(key)
#        _flHoEqWeights(key//flHoEqDgrMax, key % flHoEqDgrMax, val.get())
#        return val

#    cdef size_t memSize(FlHoEqWeightsCache self, long long key) nogil:
#        global flHoEqDgrMax
#        return key//flHoEqDgrMax*8
#        
#cdef FlHoEqWeightsCache flHoEqWghtsCch = FlHoEqWeightsCache(1000, 1024**2)  # At most 1Mib

## Floater Hormann interpolator
#cdef Interpolator* FlHoEq(double* yy, double xMin, double xMax, int nx, int dgr = 3, int nStencil = 0) nogil:

#    cdef:
#        Interpolator* interp
#        flHoEqHlpr* he
#        int ii, jj
#    
#    # Check inputs
#    if dgr <= 0 or nx < dgr+1 or nStencil > nx or xMin > xMax:
#        critical('utility.interpolate.FlHoEq', 'Input parameter wrong or not supported.')

#    interp = <Interpolator*> malloc(sizeof(Interpolator))
#    he = <flHoEqHlpr*> malloc(sizeof(flHoEqHlpr))

#    interp.helper = he
#    interp.interpolate = _interpolate_FlHoEq
#    interp.interpolateD = _interpolateD_FlHoEq
#    interp.free = _free_FlHoEq

#    he.xMin = xMin
#    he.xMax = xMax
#    # TODO swap if necessary
#    he.nx = nx
#    he.dgr = dgr
#    he.dx = (xMax-xMin)/(he.nx-1)
#    he.dxi = 1./he.dx
#    he.nStencil = nStencil if nStencil > 0 else nx
#    he.weights_sp = flHoEqWeights(he.nStencil, he.dgr)
#    he.weights = he.weights_sp.get()
#    he.data = <double*> calloc(he.nx, sizeof(double))
#    mat.dcopy(nx, yy, 1, he.data, 1)
#    return interp


#cdef int _interpolate_FlHoEq(Interpolator* me, double* xx, double* out) nogil:
#    return me.interpolateD(me, xx, out, 0)
#    

#cdef int _interpolateD_FlHoEq(Interpolator* me, double* xx, double* out, int deriv) nogil:

#    cdef:
#        flHoEqHlpr* he = <flHoEqHlpr*> me.helper
##        int ind, jj
##        double xred

#    if deriv != 0:
#        critical('utility.interpolate._interpolateD_FlHoEq', 'Derivatives not implemented.')
##    xred = (xx[0]-he.xMin)*he.dxi
##    ind = min(max(<int> xred - he.nFillL,0)+he.dgr, he.nc-1)
##    _deBoor_D(he.tt, xred, he.dgr, ind, deriv, bsplVals)
##    out[0] = 0.    
##    for jj in range(he.dgr+1):
##        out[0] += he.cc[ind-he.dgr+jj]*bsplVals[jj]

#    return co.success


#cdef void _free_FlHoEq(Interpolator* me) nogil:

#    cdef flHoEqHlpr* helper = <flHoEqHlpr*> me.helper

#    free(helper.data)
#    free(helper)
#    free(me)

#    return
#    
#    










