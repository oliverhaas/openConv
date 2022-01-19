

#from .trap cimport plan_fat_trapEndCorr, execute_fat_trapEndCorr, destroy_fat_trapEndCorr
#from .fmm cimport plan_fat_fmmTrapEndCorr, execute_fat_fmmTrapEndCorr, destroy_fat_fmmTrapEndCorr

#from ..utility cimport cheb as ch


#########################################################################################################################
#### Fast Abel transforms                                                                                             ###
#########################################################################################################################


## Create plan for Abel transform
## shift is in units of stepSize
#cdef abel_plan* plan_fat(int nData, int forwardBackward, double shift, double stepSize, int kernelOrder = 0,
#    int method = 1, int convergenceOrder = -1, double eps = -1.) nogil:

#    cdef abel_plan* pl
#    cdef int ii

#    pl = <abel_plan*> malloc(sizeof(abel_plan))
#    pl.methodData = NULL
#    pl.nData = nData
#    pl.forwardBackward = forwardBackward
#    pl.shift = shift    
#    pl.stepSize = stepSize
#    pl.method = method
#    pl.kernelOrder = kernelOrder
#    pl.convergenceOrder = convergenceOrder
#    pl.eps = eps
#    pl.grid = <double*> malloc(nData*sizeof(double))
#    for ii in range(nData):
#        pl.grid[ii] = (ii+shift)*stepSize

#    if pl.method == 0:
#        plan_fat_trapEndCorr(pl)
#    elif pl.method == 1:
#        plan_fat_fmmTrapEndCorr(pl)
#    else:
#        critical('abel.base.plan_fat', 'Method not implemented for given parameters.')
#    free(pl.grid)
#    free(pl)

#    return pl


## Execute given plan for Abel transform
#cdef int execute_fat(abel_plan* pl, double* dataIn, double* dataOut, int leftBoundary = 0, int rightBoundary = 0,
#    int derivativeInput = 0) nogil:

#    if NULL == pl:
#        warning('abel.base.execute_fat', 'Input plan is NULL.')
#        return co.warn

#    if pl.method == 0:
#        execute_fat_trapEndCorr(pl, dataIn, dataOut, leftBoundary, rightBoundary)
#    elif pl.method == 1:
#        execute_fat_fmmTrapEndCorr(pl, dataIn, dataOut, leftBoundary, rightBoundary)
#    # Plan wasn't created if a method didn't exist, no need to check here again.

#    return co.success


## Destroy given plan for Abel transform
#cdef int destroy_fat(abel_plan* pl) nogil:

#    if NULL == pl:
#        warning('abel.base.destroy_fat', 'Input plan is NULL.')
#        return co.warn

#    if pl.method == 0:
#        destroy_fat_trapEndCorr(pl)
#    elif pl.method == 1:
#        destroy_fat_fmmTrapEndCorr(pl)
#    # Plan wasn't created if a method didn't exist, no need to check here again.

#    free(pl.grid)
#    free(pl)    

#    return co.success



# The different Abel kernels
# This function isn't perfectly efficient, but every other way I tried didn't really work or was unnecessarily long.
# Python lambda is slow, Cython lambda doesn't exist, C++ lambda doesn't work, dynamic code generation is slow and
# long... This is good enough so it doesn't _really_ matter.
cdef double kern(double aa, double bb, int nn, int forwardBackward) nogil:
    cdef double fac
    if forwardBackward < 0: # Forward kernels
        forwardBackward = -forwardBackward
        fac = aa
    else:   # Backward kernels
        fac = 1.
    if aa <= bb:    # Should make this fail safe
        if nn % 2 == 1:
            return 0.
        else:
            return (-1)**(nn//2)
    if nn == 0:
        return fac/sqrt(aa**2-bb**2)
    else:
        if forwardBackward == 1:
            return ch.chebyt(nn, bb/aa)*fac/sqrt(aa**2-bb**2)
        else:
            return ch.chebyt(nn, bb/aa)*(bb/aa)**(forwardBackward-1)*fac/sqrt(aa**2-bb**2)


#cdef double kernMp(double aa, double bb, int nn, int forwardBackward) nogil:
#    cdef double fac
#    if forwardBackward < 0: # Forward kernels
#        forwardBackward = -forwardBackward
#        fac = aa
#    else:   # Backward kernels
#        fac = 1.
#    if aa <= bb:    # Should make this fail safe
#        if nn % 2 == 1:
#            return 0.
#        else:
#            return (-1)**(nn//2)
#    if nn == 0:
#        return fac/sqrt(aa**2-bb**2)
#    else:
#        if forwardBackward == 1:
#            return ch.chebyt(nn, bb/aa)*fac/sqrt(aa**2-bb**2)
#        else:
#            return ch.chebyt(nn, bb/aa)*(bb/aa)**(forwardBackward-1)*fac/sqrt(aa**2-bb**2)

#       
#       
## at startup: check coefficients on disk
## get coefficients
## atexit: save coefficients where possible






