

from . cimport cache as ca
from . cimport mpfr as mp


########################################################################################################################

ctypedef int (*interpFun)(double* xx, void* params, double* out) nogil

ctypedef struct Interpolator:
    void* helper
    int (*interpolate)(Interpolator* me, double* xx, double* out) nogil
    int (*interpolateD)(Interpolator* me, double* xx, double* out, int deriv) nogil
    void (*free)(Interpolator* me) nogil


cdef double polInt(double* data, int nData, double xx) nogil

cdef Interpolator* SplEq(double* yy, double xMin, double xMax, int nx, int dgr = ?, int nDersL = ?, int* derOrdsL = ?, 
    double* derValsL = ?, int nDersR = ?, int* derOrdsR = ?, double* derValsR = ?) nogil
