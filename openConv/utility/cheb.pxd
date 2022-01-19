

#from .helper cimport *
#from . cimport cache as ca
#from . cimport mpfr as mp


#########################################################################################################################

#ctypedef int (*funPtr)(double*, void*, double*) nogil   # Importing does not work for some reason, so redefine here

#cdef shared_ptr[double] chebRoots(int order) nogil
#cdef shared_ptr[double] chebWeights(int order) nogil

#cdef int estimateOrderCheb(funPtr fun, void* funPar, double aa, double bb, double epsRel,
#    int nTriplingMax = ?, int n0 = ?, double epsAbs = ?, int noiseTest = ?) nogil except -1
#                           

#cdef double[::1] makeDivFxdDgr(funPtr fun, void* funPar, double aa, double bb, double epsRel, int dgr,
#    double dx = ?, double epsAbs = ?, double facMag = ?, double dxMinRel = ?) nogil

#ctypedef struct ChebFunSngltt:
#    double* funVals
#    int nn
#    double aa, bb
#cdef ChebFunSngltt* makeChebFunSngltt(funPtr fun, void* funPar, double aa, double bb, double epsRel,
#    int nTriplingMax = ?, int n0 = ?, double epsAbs = ?, int noiseTest = ?) nogil

#cdef cFloating bary(cFloating xx, double* funvals, double* nodes, double* weights, int order) nogil
#cdef cFloating clenshaw(cFloating xx, double* coeffs, int order) nogil

#cdef cFloating chebyt(int order, cFloating xx) nogil
