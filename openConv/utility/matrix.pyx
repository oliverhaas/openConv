
from .helper cimport *

cimport scipy.linalg.cython_blas as blas
cimport scipy.linalg.cython_lapack as lp


########################################################################################################################
# BLAS (and -like) functions. Look at BLAS documentation for definitions.
# I might go away from blas functions in the future, since usually my array sizes are faster with simple loops
# and automatic compiler optimizations. Maybe if-conditions... But these will stay.


cdef void dswap(int nn, double* dx, int incx, double* dy, int incy) nogil:
    blas.dswap(&nn, dx, &incx, dy, &incy)

cdef void dcopy(int nn, double* dx, int incx, double* dy, int incy) nogil:
    blas.dcopy(&nn, dx, &incx, dy, &incy)

cdef void dscal(int nn, double da, double* dx, int incx, double* dy = NULL, int incy = 1) nogil:
    if NULL == dy:
        blas.dscal(&nn, &da, dx, &incx)
    else:
        blas.dcopy(&nn, dx, &incx, dy, &incy)
        blas.dscal(&nn, &da, dy, &incy)

cdef double dnrm2(int nn, double* dx, int incx) nogil:
    return blas.dnrm2(&nn, dx, &incx)

cdef void daxpy(int nn, double da, double* dx, int incx, double* dy, int incy, double* dz = NULL, int incz = 1) nogil:
    if NULL == dz:
        blas.daxpy(&nn, &da, dx, &incx, dy, &incy)
    else:
        blas.dcopy(&nn, dy, &incy, dz, &incz)
        blas.daxpy(&nn, &da, dx, &incx, dz, &incz)

cdef double ddot(int nn, double* dx, int incx, double* dy, int incy) nogil:
    return blas.ddot(&nn, dx, &incx, dy, &incy)

# Matrix copy routine
# BLAS doesn't have this, LAPACK dlacpy isn't flexible enough
cdef double dcopy2(int mm, int nn, double* aa, int inca0, int inca1, double* bb, int incb0, int incb1) nogil:
    cdef int ii
    for ii in range(mm):
        blas.dcopy(&nn, &aa[ii*inca0], &inca1, &bb[ii*incb0], &incb1)


# Search sorted array
# TODO test?
cdef int dSearchSorted(int nn, double* arr, int inc, double val) nogil:

    cdef int ii

    if nn <= 64:    # Empirical guess
        return dLinSearchSorted(nn, arr, inc, val)    
    else:
        return dBinSearchSorted(nn, arr, inc, val)


cdef int dLinSearchSorted(int nn, double* arr, int inc, double val) nogil:

    cdef int ind

    for ind in range(nn):
        if val < arr[inc*ind]:
            break

    return ind


cdef int dBinSearchSorted(int nn, double* arr, int inc, double val) nogil:

    cdef int low, mid, high

    low = 0
    high = nn - 1
    mid = (low + high)/2
    while low < high:
        if arr[inc*mid] < val:
            low = mid
        else:
            high = mid
        mid = (low + high)/2

    return low


cdef double dRMS(int nn, double* arr, int inc) nogil:
    
    cdef double ret = 0.
    cdef int ii
    
    for ii in range(nn):
        ret += arr[inc*ii]**2
    
    return sqrt(ret/nn)


cdef double done = 1.
cdef void dadd(int nn, double* dx, int incx, double* dy, int incy, double* dz = NULL, int incz = 1) nogil:
    if NULL == dz:
        blas.daxpy(&nn, &done, dx, &incx, dy, &incy)
    else:
        blas.dcopy(&nn, dy, &incy, dz, &incz)
        blas.daxpy(&nn, &done, dx, &incx, dz, &incz)


cdef double dmone = -1.
cdef void dsub(int nn, double* dx, int incx, double* dy, int incy, double* dz = NULL, int incz = 1) nogil:
    if NULL == dz:
        blas.daxpy(&nn, &dmone, dx, &incx, dy, &incy)
    else:
        blas.dcopy(&nn, dy, &incy, dz, &incz)
        blas.daxpy(&nn, &dmone, dx, &incx, dz, &incz)


cdef double dmax(int nn, double* dx, int incx) nogil:
    cdef int ii
    cdef double res = -INFINITY
    if nn == 0:
        return NAN
    for ii in range(nn):
        res = max(res, dx[incx*ii])
    return res


cdef double dsum(int nn, double* dx, int incx) nogil:
    cdef int ii
    cdef double res = 0.
    for ii in range(nn):
        res += dx[incx*ii]
    return res


cdef double dnrm2sq(int nn, double* dx, int incx) nogil:
    return dnrm2(nn, dx, incx)**2


cdef double ddist(int nn, double* dx, int incx, double* dy, int incy) nogil:
    cdef double* dz
    cdef double res
    if nn == 0:
        return NAN
    else:
        dz = <double*> malloc(nn*sizeof(double))
        dsub(nn, dx, incx, dy, incy, dz = dz, incz = 1)
        res = dnrm2(nn, dz, 1)
        free(dz)
        return res


########################################################################################################################
# LAPACK
# Solve banded matrix
cdef void dgbsv(int* nn, int* kl, int* ku, int* nrhs, double* ab, int* ldab, int* ipiv, double* bb, int* ldb, 
    int* infoIn = NULL) nogil:
    cdef int info
    cdef int* info_ptr
    info_ptr = &info if NULL == infoIn else infoIn
    lp.dgbsv(nn, kl, ku, nrhs, ab, ldab, ipiv, bb, ldb, info_ptr)
    return

# For debugging
# TODO needed?
cdef int prntgb(double* gb, int ldab, int nCols, int kl, int ku, int mm, int nn) nogil:
    cdef int ii, jj
    with gil:
        for ii in range(mm):
            for jj in range(nn):
                if ii-jj > kl:
                    print('%.2e' % 0., end = ' ')
                elif jj-ii > ku:
                    print('%.2e' % 0., end = ' ')
                else:
                    print('%.2e' % gb[jj*ldab+(kl+ku+ii-jj)], end = ' ')
            print('')           
    return 0


