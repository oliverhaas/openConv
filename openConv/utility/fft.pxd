

from .helper cimport *
from . cimport mpfr as mp


########################################################################################################################

cdef void c2c(size_t nn, complex* inData, complex* outData, bint forward, ptrdiff_t inc_in = ?, 
              ptrdiff_t inc_out = ?) nogil
cdef void dct(size_t nn, double* inData, double* outData, int kind, ptrdiff_t inc_in = ?, ptrdiff_t inc_out = ?) nogil
cdef void dst(size_t nn, double* inData, double* outData, int kind, ptrdiff_t inc_in = ?, ptrdiff_t inc_out = ?) nogil


cdef void dctMpf(unsigned int nn, mp.mpf* inData, mp.mpf* outData, int kind, int inc_in = ?, int inc_out = ?) nogil
