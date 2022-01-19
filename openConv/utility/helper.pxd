

from cython cimport floating, integral, numeric
from libc.string cimport memset, memcpy
from libc.stdlib cimport free
from libcpp cimport bool
from libcpp.memory cimport shared_ptr, make_shared
from libcpp.vector cimport vector
from libcpp.unordered_map cimport unordered_map
from libcpp.list cimport list as cpp_list
from libc.math cimport sin, cos, tan, sinh, cosh, tanh, asin, acos, atan, atan2, ceil, floor, \
                       sqrt, log, log10, log2, tgamma, lgamma, exp, expm1, erf, \
                       M_PI, M_E, NAN, INFINITY, \
                       isnan, isfinite, fabs
cdef extern from "<mutex>" namespace "std" nogil:
    cdef cppclass recursive_mutex:
        pass
    cdef cppclass lock_guard[T]:
        lock_guard(recursive_mutex mm)

from . cimport constants as co


########################################################################################################################
ctypedef fused cFloating:
    double complex
    double
    float complex
    float
    long double
    long double complex

ctypedef fused intflaot:
    floating
    integral
    long double

########################################################################################################################
# Memory allocation with null checking and memory alignment.
cdef void* malloc(size_t MemSize, size_t alignment = ?) nogil
cdef void* calloc(size_t nn, size_t size, size_t alignment = ?) nogil


########################################################################################################################
# Logging
# Added some identifiers here to know which function actually logged. No better way to do in Cython afaik.
cdef void info(char* ident, char* txt) nogil
cdef void debug(char* ident, char* txt) nogil
cdef void warning(char* ident, char* txt) nogil
cdef void error(char* ident, char* txt) nogil
cdef void critical(char* ident, char* txt) nogil


########################################################################################################################
# Efficient memory view and shared pointer allocation and conversion.
cdef double[::1] mv_d_empty(size_t nn) nogil
cdef double[::1] mv_d_zeros(size_t nn) nogil

cdef shared_ptr[double] sp_d_empty(size_t nn) nogil
cdef shared_ptr[double] sp_d_zeros(size_t nn) nogil

cdef shared_ptr[double] d_ptr_to_sp(double* ptr, size_t nn) nogil


########################################################################################################################
# Some helper functions I use for debugging
cdef void plot_d(int nn, double* vals, int inc = ?) nogil
cdef void semilogy_d(int nn, double* vals, int inc = ?) nogil




