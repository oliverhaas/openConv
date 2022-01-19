

from openChargeState.utility.helper cimport *
cimport openChargeState.utility.mpfr as mp

########################################################################################################################

ctypedef int (*intFun)(double* xx, void* params, double* out) nogil

cdef int integrate(intFun f, double* a, double* b, void* fparams, int ndim, int fdim, double* val, double* errIn = ?,
    double absAcc = ?, double relAcc = ?, int maxEval = ?, int errNorm = ?, int method = ?) nogil

cdef int integrate_cubature(intFun f, double* a, double* b, void* fparams, int ndim, int fdim, double* val, 
    double* err, double absAcc, double relAcc, int maxEval, int errNorm) nogil
#cdef int integrate_cuhre(intFun f, double* a, double* b, void* fparams, 
#                         int ndim, int fdim, double* val, double* err, double relAcc, 
#                         int maxEval) nogil
#cdef int integrate_vegas(intFun f, double* a, double* b, void* fparams, 
#                         int ndim, int fdim, double* val, double* err, double relAcc, 
#                         int maxEval, int nCores = ?, int nstart = ?, int nincrease = ?,
#                         int nbatch = ?, int seed = ?) nogil
#cdef int integrate_suave(intFun f, double* a, double* b, void* fparams, 
#                                  int ndim, int fdim, double* val, double* err, double relAcc, 
#                                  int maxEval, int nCores = ?) nogil
#cdef int integrate_divonne(intFun f, double* a, double* b, void* fparams, 
#                                    int ndim,int fdim, double* val, double* err, double relAcc, 
#                                    int maxEval, int nPeakPoints = ?, double* peakPoints = ?,
#                                    int nCores = ?) nogil
                                    
                                    
cdef int integrate_tanhsinh(intFun fl, intFun fr, void* fparams, double* val, double* err, 
    double absAcc, double relAcc, int nIterMax = ?) nogil






########################################################################################################################
ctypedef int (*intFunMpf)(mp.mpf* xx, void* params, mp.mpf* out) nogil

cdef int integrate_tanhsinhMpf(intFunMpf fl, intFunMpf fr, void* fparams, mp.mpf* val, mp.mpf* err, 
    mp.mpf* absAcc, mp.mpf* relAcc, int nIterMax = ?) nogil
