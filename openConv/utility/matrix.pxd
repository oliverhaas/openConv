

# Basically just exposed BLAS functions, sometimes with slight additions as keyword arguments
cdef void dswap(int nn, double* dx, int incx, double* dy, int incy) nogil
cdef void dcopy(int nn, double* dx, int incx, double* dy, int incy) nogil
cdef void dscal(int nn, double da, double* dx, int incx, double* dy = ?, int incy = ?) nogil
cdef double dnrm2(int nn, double* dx, int incx) nogil
cdef void daxpy(int nn, double da, double* dx, int incx, double* dy, int incy, double* dz = ?, int incz = ?) nogil
cdef double ddot(int nn, double* dx, int incx, double* dy, int incy) nogil
cdef double dcopy2(int mm, int nn, double* aa, int inca0, int inca1, double* bb, int incb0, int incb1) nogil

# Some of my own functions, usually close to the BLAS syntax.
cdef void dadd(int nn, double* dx, int incx, double* dy, int incy, double* dz = ?, int incz = ?) nogil
cdef void dsub(int nn, double* dx, int incx, double* dy, int incy, double* dz = ?, int incz = ?) nogil
cdef double dRMS(int nn, double* arr, int inc) nogil
cdef double dmax(int nn, double* dx, int incx) nogil
cdef double dsum(int nn, double* dx, int incx) nogil
cdef double dnrm2sq(int nn, double* dx, int incx) nogil

# LAPACK
cdef void dgbsv(int* nn, int* kl, int* ku, int* nrhs, double* ab, int* ldab, int* ipiv, double* bb, int* ldb, 
    int* infoIn = ?) nogil
