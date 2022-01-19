
#cimport scipy.linalg.cython_blas as blas

##import openConv.abel.coeffs as coeffs

#from ..utility.helper cimport *
#from .base cimport abel_plan


#########################################################################################################################
##### Fast Abel transforms based on trapezoidal                                                                       ###
#########################################################################################################################


#########################################################################################################################
#### Trapezoidal rule with end corrections                                                                            ###


#ctypedef struct methodData_EndCorr:
#    double* coeffsSing
#    double* coeffsNonsing
#    double* coeffsFilter
#    int order
#    int orderFilter


## Plan desingularized quadrature trapezoidal
#cdef int plan_fat_trapEndCorr(abel_plan* pl) nogil:
##    cdef:
##        methodData_EndCorr* md
##        double[:,::1] coeffs_nonsing_sqrt_small_mv
##        double[:,::1] coeffs_nonsing_sqrt_large_mv
##        double[:,::1] coeffs_sing_small_mv
##        double[:,::1] coeffs_sing_large_mv
##        double[:,::1] coeffs_ext_small_mv
##        double[:,::1] coeffs_ext_large_mv
##        double[::1] coeffs_filter_mv
##        int ii, jj, ll
##        double nInvSca, yInvSca
##        int nCross, nLarge, nInvScaInt, yCross, yLarge, yInvScaInt
##        int orderM1Half, orderFilterM1Half, orderM1HalfInner

##    # Input check
##    if NULL == pl or order <= 0:
##        with gil:
##            raise ValueError('Illegal input argument.')   

##    # Main method struct
##    md = <methodData_EndCorr*> malloc(sizeof(methodData_EndCorr))
##    md.coeffsSing = NULL
##    md.coeffsNonsing = NULL
##    md.coeffsFilter = NULL
##    pl.methodData = <void*> md

##    # Small data set
##    if pl.nData < order+2:
##        destroy_fat_trapEndCorr(pl)
##        with gil:
##            raise ValueError('Not enough data points for given parameters.')

##    # Load and prepare end correction coefficients
##    md.order = order
##    orderM1Half = <int> ((md.order-1)/2)
##    orderM1HalfInner = <int> (md.order/2)
##    md.coeffsSing = <double*> malloc(md.order*(pl.nData-1)*sizeof(double))
##    md.coeffsNonsing = <double*> malloc(md.order*(pl.nData-1)*sizeof(double))
##    if pl.forwardBackward == -1:    # Forward transform
##        with gil:
##            try:
##                coeffs_sing_large_mv = coeffs.getCoeffs('coeffs_invSqrtDiffSqLin_sing_large', order)
##                coeffs_nonsing_sqrt_small_mv = coeffs.getCoeffs('coeffs_invSqrt_nonsing_small', order)
##                coeffs_nonsing_sqrt_large_mv = coeffs.getCoeffs('coeffs_invSqrt_nonsing_large', order)
##                if pl.shift == 0.:
##                    coeffs_sing_small_mv = coeffs.getCoeffs('coeffs_invSqrtDiffSqLin_sing_small', order)
##                elif pl.shift == 0.5:
##                    coeffs_sing_small_mv = coeffs.getCoeffs('coeffs_invSqrtDiffSqLin_sing_small_halfShift', order)
##                else:
##                    raise NotImplementedError('Method not implemented for given parameters.')
##            except:
##                destroy_fat_trapEndCorr(pl)
##                raise
##        yCross = coeffs_sing_small_mv.shape[0]
##        yLarge = coeffs_sing_large_mv.shape[0]
##        for ii in range(min(yCross,pl.nData-1)):
##            for jj in range(md.order):
##                md.coeffsSing[md.order*ii+jj] = coeffs_sing_small_mv[ii,jj]
##        for ii in range(yCross, pl.nData-1):
##            yInvSca = pl.stepSize/pl.grid[ii]*(yCross-1)*(yLarge-1)
##            yInvScaInt = <int> fmax(fmin(yInvSca,yLarge-3),1)
##            for jj in range(md.order):
##                md.coeffsSing[md.order*ii+jj] = interpCubic(yInvSca-yInvScaInt, md.order, 
##                                                            &coeffs_sing_large_mv[yInvScaInt-1,jj]) * \
##                                                sqrt(pl.grid[ii]/2./pl.stepSize)
##        nCross = coeffs_nonsing_sqrt_small_mv.shape[0]            
##        for ii in range(max(pl.nData-1-nCross,0),pl.nData-1):
##            for jj in range(md.order):
##                md.coeffsNonsing[md.order*ii+jj] = coeffs_nonsing_sqrt_small_mv[pl.nData-2-ii,jj] * \
##                                                   (pl.grid[pl.nData-1]+(jj-orderM1HalfInner)*pl.stepSize) / \
##                                                   sqrt((pl.grid[pl.nData-1] + \
##                                                            (jj-orderM1HalfInner)*pl.stepSize+pl.grid[ii]) * \
##                                                           (pl.grid[pl.nData-1]-pl.grid[ii]))
##        nLarge = coeffs_nonsing_sqrt_large_mv.shape[0]      
##        for ii in range(max(pl.nData-1-nCross,0)):
##            nInvSca = pl.stepSize/(pl.grid[pl.nData-1]-pl.grid[ii])*nCross*(nLarge-1)
##            nInvScaInt = <int> fmax(fmin(nInvSca,nLarge-3),1)
##            for jj in range(md.order):
##                md.coeffsNonsing[md.order*ii+jj] = interpCubic(nInvSca-nInvScaInt, md.order,
##                                                               &coeffs_nonsing_sqrt_large_mv[nInvScaInt-1,jj]) * \
##                                                   (pl.grid[pl.nData-1]+(jj-orderM1HalfInner)*pl.stepSize) / \
##                                                   sqrt((pl.grid[pl.nData-1] + \
##                                                            (jj-orderM1HalfInner)*pl.stepSize+pl.grid[ii]) * \
##                                                           (pl.grid[pl.nData-1]-pl.grid[ii]))
##        for ii in range(pl.nData-1):
##            md.coeffsNonsing[md.order*ii+orderM1HalfInner] -= 0.5*pl.grid[pl.nData-1] / \
##                                                              sqrt(pl.grid[pl.nData-1]**2-pl.grid[ii]**2)

##    elif pl.forwardBackward == 1 or pl.forwardBackward == 2:    # Backward transform
##        with gil:
##            try:
##                coeffs_sing_large_mv = coeffs.getCoeffs('coeffs_invSqrtDiffSq_sing_large', order)
##                coeffs_nonsing_sqrt_small_mv = coeffs.getCoeffs('coeffs_invSqrt_nonsing_small', order)
##                coeffs_nonsing_sqrt_large_mv = coeffs.getCoeffs('coeffs_invSqrt_nonsing_large', order)
##                if pl.shift == 0.:
##                    coeffs_sing_small_mv = coeffs.getCoeffs('coeffs_invSqrtDiffSq_sing_small', order)
##                elif pl.shift == 0.5:
##                    coeffs_sing_small_mv = coeffs.getCoeffs('coeffs_invSqrtDiffSq_sing_small_halfShift', order)
##                else:
##                    raise NotImplementedError('Method not implemented for given parameters.')
##            except:
##                destroy_fat_trapEndCorr(pl)
##                raise
##        yCross = coeffs_sing_small_mv.shape[0]
##        yLarge = coeffs_sing_large_mv.shape[0]
##        for ii in range(min(yCross,pl.nData-1)):
##            for jj in range(md.order):
##                md.coeffsSing[md.order*ii+jj] = coeffs_sing_small_mv[ii,jj]/pl.stepSize
##        for ii in range(yCross, pl.nData-1):
##            yInvSca = pl.stepSize/pl.grid[ii]*(yCross-1)*(yLarge-1)
##            yInvScaInt = <int> fmax(fmin(yInvSca,yLarge-3),1)
##            for jj in range(md.order):
##                md.coeffsSing[md.order*ii+jj] = interpCubic(yInvSca-yInvScaInt, md.order,
##                                                            &coeffs_sing_large_mv[yInvScaInt-1,jj]) / \
##                                                sqrt(pl.grid[ii]*2.*pl.stepSize)
##        nCross = coeffs_nonsing_sqrt_small_mv.shape[0]            
##        for ii in range(max(pl.nData-1-nCross,0),pl.nData-1):
##            for jj in range(md.order):
##                md.coeffsNonsing[md.order*ii+jj] = coeffs_nonsing_sqrt_small_mv[pl.nData-2-ii,jj] / \
##                                                   sqrt((pl.grid[pl.nData-1] + \
##                                                            (jj-orderM1HalfInner)*pl.stepSize+pl.grid[ii]) * \
##                                                           (pl.grid[pl.nData-1]-pl.grid[ii]))
##        nLarge = coeffs_nonsing_sqrt_large_mv.shape[0]      
##        for ii in range(max(pl.nData-1-nCross,0)):
##            nInvSca = pl.stepSize/(pl.grid[pl.nData-1]-pl.grid[ii])*nCross*(nLarge-1)
##            nInvScaInt = <int> fmax(fmin(nInvSca,nLarge-3),1)
##            for jj in range(md.order):
##                md.coeffsNonsing[md.order*ii+jj] = interpCubic(nInvSca-nInvScaInt, md.order,
##                                                               &coeffs_nonsing_sqrt_large_mv[nInvScaInt-1,jj]) / \
##                                                   sqrt((pl.grid[pl.nData-1] + \
##                                                            (jj-orderM1HalfInner)*pl.stepSize+pl.grid[ii]) * \
##                                                           (pl.grid[pl.nData-1]-pl.grid[ii]))
##        for ii in range(pl.nData-1):
##            md.coeffsNonsing[md.order*ii+orderM1HalfInner] -= 0.5/sqrt(pl.grid[pl.nData-1]**2-pl.grid[ii]**2)

##    elif pl.forwardBackward == -2:    # Modified forward transform for 1/r^2 singular functions
##        with gil:
##            try:
##                coeffs_sing_large_mv = coeffs.getCoeffs('coeffs_invSqrtDiffSqY2OR2_sing_large', order)
##                coeffs_nonsing_sqrt_small_mv = coeffs.getCoeffs('coeffs_invSqrt_nonsing_small', order)
##                coeffs_nonsing_sqrt_large_mv = coeffs.getCoeffs('coeffs_invSqrt_nonsing_large', order)
##                if pl.shift == 0.:
##                    coeffs_sing_small_mv = coeffs.getCoeffs('coeffs_invSqrtDiffSqY2OR2_sing_small', order)
##                elif pl.shift == 0.5:
##                    coeffs_sing_small_mv = coeffs.getCoeffs('coeffs_invSqrtDiffSqY2OR2_sing_small_halfShift_', order)
##                else:
##                    raise NotImplementedError('Method not implemented for given parameters.')
##            except:
##                destroy_fat_trapEndCorr(pl)
##                raise
##        yCross = coeffs_sing_small_mv.shape[0]
##        yLarge = coeffs_sing_large_mv.shape[0]
##        for ii in range(min(yCross,pl.nData-1)):
##            for jj in range(md.order):
##                md.coeffsSing[md.order*ii+jj] = coeffs_sing_small_mv[ii,jj]/pl.stepSize
##        for ii in range(yCross, pl.nData-1):
##            yInvSca = pl.stepSize/pl.grid[ii]*(yCross-1)*(yLarge-1)
##            yInvScaInt = <int> fmax(fmin(yInvSca,yLarge-3),1)
##            for jj in range(md.order):
##                md.coeffsSing[md.order*ii+jj] = interpCubic(yInvSca-yInvScaInt, md.order, 
##                                                            &coeffs_sing_large_mv[yInvScaInt-1,jj]) / \
##                                                sqrt(pl.grid[ii]*2.*pl.stepSize)
##        nCross = coeffs_nonsing_sqrt_small_mv.shape[0]            
##        for ii in range(max(pl.nData-1-nCross,0),pl.nData-1):
##            for jj in range(md.order):
##                md.coeffsNonsing[md.order*ii+jj] = coeffs_nonsing_sqrt_small_mv[pl.nData-2-ii,jj] * \
##                                                   (pl.grid[ii]/(pl.grid[pl.nData-1]+(jj-orderM1HalfInner)*pl.stepSize))**2 / \
##                                                   sqrt( (pl.grid[pl.nData-1]+(jj-orderM1HalfInner)*pl.stepSize+pl.grid[ii]) *
##                                                                 (pl.grid[pl.nData-1]-pl.grid[ii]) )
##        nLarge = coeffs_nonsing_sqrt_large_mv.shape[0]      
##        for ii in range(max(pl.nData-1-nCross,0)):
##            nInvSca = pl.stepSize/(pl.grid[pl.nData-1]-pl.grid[ii])*nCross*(nLarge-1)
##            nInvScaInt = <int> fmax(fmin(nInvSca,nLarge-3),1)
##            for jj in range(md.order):
##                md.coeffsNonsing[md.order*ii+jj] = interpCubic(nInvSca-nInvScaInt, md.order, &coeffs_nonsing_sqrt_large_mv[nInvScaInt-1,jj]) * \
##                                                   (pl.grid[ii]/(pl.grid[pl.nData-1]+(jj-orderM1HalfInner)*pl.stepSize))**2 / \
##                                                   sqrt( (pl.grid[pl.nData-1]+(jj-orderM1HalfInner)*pl.stepSize+pl.grid[ii]) *
##                                                                 (pl.grid[pl.nData-1]-pl.grid[ii]) )
##        for ii in range(pl.nData-1):
##            md.coeffsNonsing[md.order*ii+orderM1HalfInner] -= 0.5*(pl.grid[ii]/pl.grid[pl.nData-1])**2/sqrt(pl.grid[pl.nData-1]**2-pl.grid[ii]**2)

##    else:
##        destroy_fat_trapEndCorr(pl)
##        with gil:
##            raise NotImplementedError('Method not implemented for given parameters.')

##    # Input modification filter
##    if pl.forwardBackward == 1:
##        md.orderFilter = md.order+1 + (md.order % 2)
##        md.coeffsFilter = <double*> malloc(md.orderFilter*sizeof(double))
##        with gil:
##            try:
##                coeffs_filter_mv = coeffs.getCoeffs('coeffs_deriv_smooth', md.orderFilter-1)
##            except:
##                destroy_fat_trapEndCorr(pl)
##                raise
##        for ii in range(md.orderFilter):
##            md.coeffsFilter[ii] = coeffs_filter_mv[ii]*(-co.piinv)
##    elif pl.forwardBackward == 2 or pl.forwardBackward == -1 or pl.forwardBackward == -2:
##        md.orderFilter = 1
##        md.coeffsFilter = <double*> malloc(1*sizeof(double))
##        if pl.forwardBackward == 2:            
##            md.coeffsFilter[0] = -co.piinv*pl.stepSize
##        else:
##            md.coeffsFilter[0] = 2.*pl.stepSize
##    else:
##        destroy_fat_trapEndCorr(pl)
##        with gil:
##            raise NotImplementedError('Method not implemented for given parameters.')

#    return co.success


## Execute end-corrected trapezoidal
#cdef int execute_fat_trapEndCorr(abel_plan* pl, double* dataIn, double* dataOut, int leftBoundary, 
#    int rightBoundary) nogil:

##    cdef:
##        int ii, jj, nn
##        methodData_EndCorr* md
##        double* dataInTemp0 = NULL
##        double* dataInTemp1 = NULL
##        int orderM1Half, orderFilterM1Half, orderM1HalfInner
##        int nLeftExt, nRightExt

##    md = <methodData_EndCorr*> pl.methodData
##    orderM1Half = <int> ((md.order-1)/2)
##    orderM1HalfInner = <int> (md.order/2)
##    orderFilterM1Half = (md.orderFilter-1)/2

##    # Allocate temporary data arrays
##    dataInTemp0 = <double*> malloc((pl.nData+md.order+md.orderFilter-2)*sizeof(double))
##    dataInTemp1 = <double*> malloc((pl.nData+md.order-1)*sizeof(double))
##    
##    # Left boundary handling
##    if leftBoundary == 0 or leftBoundary == 1 or leftBoundary == 2:
##        nLeftExt = orderM1Half + orderFilterM1Half
##    elif leftBoundary == 3:
##        nLeftExt = 0
##    else:
##        with gil:
##            raise NotImplementedError('Method not implemented for given parameters.')
##    # Right boundary handling
##    if rightBoundary == 0: # TODO or rightBoundary == 1 or rightBoundary == 2:
##        nRightExt = orderM1Half + orderFilterM1Half
##    elif rightBoundary == 3:
##        nRightExt = 0
##    else:
##        free(dataInTemp0)
##        free(dataInTemp1)
##        with gil:
##            raise NotImplementedError('Method not implemented for given parameters.')           
##    # Copy and extend data if necessary
##    nn = max(md.order, md.orderFilter-1)
##    for ii in range(pl.nData+md.order+md.orderFilter-2-nLeftExt-nRightExt):
##        dataInTemp0[nLeftExt+ii] = dataIn[ii]
##    if leftBoundary == 0:
##        for ii in range(nLeftExt):
##            dataInTemp0[ii] = polint(&dataInTemp0[nLeftExt], nn, ii-nLeftExt)
##    elif leftBoundary == 1:
##        if pl.shift == 0.:
##            for ii in range(nLeftExt):
##                dataInTemp0[nLeftExt-1-ii] = -dataInTemp0[nLeftExt+1+ii]
##        elif pl.shift == 0.5:
##            for ii in range(nLeftExt):
##                dataInTemp0[nLeftExt-1-ii] = -dataInTemp0[nLeftExt+ii]
##        else:
##            free(dataInTemp0)
##            free(dataInTemp1)
##            with gil:
##                raise NotImplementedError('Method not implemented for given parameters.')
##    elif leftBoundary == 2:
##        if pl.shift == 0.:
##            for ii in range(nLeftExt):
##                dataInTemp0[nLeftExt-1-ii] = dataInTemp0[nLeftExt+1+ii]
##        elif pl.shift == 0.5:
##            for ii in range(nLeftExt):
##                dataInTemp0[nLeftExt-1-ii] = dataInTemp0[nLeftExt+ii]
##        else:
##            free(dataInTemp0)
##            free(dataInTemp1)
##            with gil:
##                raise NotImplementedError('Method not implemented for given parameters.')
##    elif leftBoundary == 3:
##        pass
##    else:
##        free(dataInTemp0)
##        free(dataInTemp1)
##        with gil:
##            raise NotImplementedError('Method not implemented for given parameters.')
##    if rightBoundary == 0:
##        for ii in range(nRightExt):
##            dataInTemp0[pl.nData+orderM1Half+orderFilterM1Half+ii] = polint(&dataInTemp0[pl.nData+orderM1Half+orderFilterM1Half-nn], nn, ii+nn)
##    elif rightBoundary == 3:
##        pass
##    else:
##        free(dataInTemp0)
##        free(dataInTemp1)
##        with gil:
##            raise NotImplementedError('Method not implemented for given parameters.')

##    # Do scaling or numerical derivative
##    convolve(dataInTemp0, pl.nData+md.order-1, dataInTemp1, md.orderFilter, md.coeffsFilter)
##    free(dataInTemp0)
##    
##    # Main trapezoidal rule
##    memset(dataOut, 0, pl.nData*sizeof(double))
##    if pl.forwardBackward == -1:
##        for ii in range(pl.nData-1):
##            for jj in range(ii+1, pl.nData):
##                dataOut[ii] += dataInTemp1[orderM1Half+jj]*pl.grid[jj]/sqrt(pl.grid[jj]**2-pl.grid[ii]**2)
##    elif pl.forwardBackward == 1 or pl.forwardBackward == 2:
##        for ii in range(pl.nData-1):
##            for jj in range(ii+1, pl.nData):
##                dataOut[ii] += dataInTemp1[orderM1Half+jj]/sqrt(pl.grid[jj]**2-pl.grid[ii]**2)
##    elif pl.forwardBackward == -2:
##        for ii in range(pl.nData-1):
##            for jj in range(ii+1, pl.nData):
##                dataOut[ii] += dataInTemp1[orderM1Half+jj]*(pl.grid[ii]/pl.grid[jj])**2/sqrt(pl.grid[jj]**2-pl.grid[ii]**2)
##    else:
##        free(dataInTemp1)
##        with gil:
##            raise NotImplementedError('Method not implemented for given parameters.')

##    # End correction right fairly smooth end
##    for ii in range(pl.nData-1):
##        for nn in range(md.order):
##            jj = pl.nData-1+nn-orderM1HalfInner+orderM1Half
##            dataOut[ii] += md.coeffsNonsing[md.order*ii+nn]*dataInTemp1[jj]

##    # End correction left singular end
##    for ii in range(pl.nData-1):
##        for nn in range(md.order):
##            dataOut[ii] += md.coeffsSing[md.order*ii+nn]*dataInTemp1[ii+nn]

##    free(dataInTemp1)

#    return co.success


#cdef int destroy_fat_trapEndCorr(abel_plan* pl) nogil:

##    cdef:
##        methodData_EndCorr* md

##    md = <methodData_EndCorr*> pl.methodData
##    free(md.coeffsSing)
##    free(md.coeffsNonsing)
##    free(md.coeffsFilter)
##    free(md)

#    return co.success

##	


##########################################################################################################################
### Cubic interpolation
##cdef inline double interpCubic(double x, int incx, double* p) nogil:

##    return p[1*incx] + 0.5 * x*(p[2*incx] - p[0*incx] + 
##                                x*(2.0*p[0*incx] - 5.0*p[1*incx] + 4.0*p[2*incx] - p[3*incx] + 
##                                   x*(3.0*(p[1*incx] - p[2*incx]) + p[3*incx] - p[0*incx])))


### Polynomial inter-/extrapolation on equidistant grid
##cdef double polint(double* data, int nData, double xx) nogil:

##    cdef:
##        int ii, mm, ns
##        double* cc = NULL
##        double* dd = NULL
##        double den, res

##    cc = <double*> malloc(nData*sizeof(double))
##    dd = <double*> malloc(nData*sizeof(double))
##    ns = <int> (xx+0.5)
##    ns = min(max(ns,0),nData-1)
##    for ii in range(nData):
##        cc[ii] = data[ii]
##        dd[ii] = data[ii]

##    res = data[ns]
##    ns -= 1
##    for mm in range(1,nData):
##        for ii in range(nData-mm):
##            den = (dd[ii]-cc[ii+1])/mm
##            dd[ii] = (ii+mm-xx)*den
##            cc[ii]= (ii-xx)*den
##        if 2*(ns+1) < nData-mm:
##            res += cc[ns+1]
##        else:
##            res += dd[ns]
##            ns -= 1
##    free(cc)
##    free(dd)

##    return res


### Apply filter; possibly just numerical derivative
##cdef int convolve(double* dataIn, int nData, double* dataOut, int order, double* coeffs) nogil:

##    cdef:
##        int ii, jj

##    memset(dataOut, 0, nData*sizeof(double))
##    # TODO Maybe DGEMM or FFT here
##    for ii in range(nData):
##        for jj in range(order):
##            dataOut[ii] += coeffs[jj]*dataIn[ii+jj]

##    return 0


##########################################################################################################################








