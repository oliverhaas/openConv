
#from ..utility.helper cimport *

#from ..utility cimport cache as ca


ctypedef struct abel_plan:
    int nData, forwardBackward, kernelOrder, method, convergenceOrder, singPow, logSingPow
    double shift, stepSize, eps
    double* grid
    void* methodData

#cdef abel_plan* plan_fat(int nData, int forwardBackward, double shift, double stepSize, int kernelOrder = ?,
#    int method = ?, int convergenceOrder = ?, double eps = ?) nogil
#cdef int execute_fat(abel_plan* plan, double* dataIn, double* dataOut, int leftBoundary = ?,
#    int rightBoundary = ?, int derivativeInput = ?) nogil
#cdef int destroy_fat(abel_plan* plan) nogil

