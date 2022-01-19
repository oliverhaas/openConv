

import sys
import os
import pathlib

import numpy as np
import scipy as sp
import matplotlib.pyplot as mpl
import datetime
import atexit
import sys
import h5py

cdef extern from "stdlib.h":
    void* aligned_alloc(size_t alignment, size_t size) nogil
from cpython.array cimport array, clone


# Modified malloc with null check, kind of a simple "hacky" solution not to have to do null check every time manually.
# Good enough for me and saves a lot of lines.
# Just cimport this to replace normal malloc
# https://stackoverflow.com/questions/26831981/should-i-check-if-malloc-was-successful/26844703
# I decided to force alignment for up to AVX512 here, since it's usually worth it and not much lost if not.
# Might change this in the future. So for critical cases alignment should be chosen manually anyway.

cdef size_t stdAlgn = max(sizeof(void*), 64)     # Ensures that nothing will completely break in the future (I hope).

cdef void* malloc(size_t MemSize, size_t alignment = stdAlgn) nogil:
    cdef void* AllocMem 
    if MemSize == 0:
        return NULL
    AllocMem = aligned_alloc(alignment, MemSize)
    if NULL == AllocMem:
        critical('utility.helper.malloc', 
            'Returned NULL pointer, probably not enough memory or wrong user input alignment.')
    return AllocMem


cdef void* calloc(size_t nn, size_t size, size_t alignment = stdAlgn) nogil:
    cdef void* AllocMem 
    if nn*size == 0:
        return NULL
    AllocMem = aligned_alloc(alignment, nn*size)
    if NULL == AllocMem:
        critical('utility.helper.calloc', 
            'Returned NULL pointer, probably not enough memory or wrong user input alignment.')
    memset(AllocMem, 0, nn*size)
    return AllocMem


########################################################################################################################
import logging
import colorlog

logger = logging.getLogger('root')

handler = colorlog.StreamHandler()
handler.setFormatter(colorlog.ColoredFormatter('%(log_color)s%(asctime)s (%(levelname)s) %(message)s'))
logger.addHandler(handler)

libName = pathlib.Path(__file__).parents[1].name    # This assumes a specific folder naming scheme that I normally use

cdef void info(char* ident, char* txt) nogil:
    global logger
    with gil:
        logger.info('[' + libName + '.' + str(ident, 'utf-8') + ']: ' + str(txt, 'utf-8'))

cdef void debug(char* ident, char* txt) nogil:
    global logger
    with gil:
        logger.debug('[' + libName + '.' + str(ident, 'utf-8') + ']: ' + str(txt, 'utf-8'))

cdef void warning(char* ident, char* txt) nogil:
    global logger
    with gil:
        logger.warning('[' + libName + '.' + str(ident, 'utf-8') + ']: ' + str(txt, 'utf-8'))

cdef void error(char* ident, char* txt) nogil:
    global logger
    with gil:
        logger.error('[' + libName + '.' + str(ident, 'utf-8') + ']: ' + str(txt, 'utf-8'))

cdef void critical(char* ident, char* txt) nogil:
    global logger
    with gil:
        logger.critical('[' + libName + '.' + str(ident, 'utf-8') + ']: ' + str(txt, 'utf-8'))
        exit(-1)    # Rather exit here since critical errors in c code can be disastrous.

########################################################################################################################
cdef double[::1] mv_d_empty(size_t nn) nogil:
    cdef double[::1] mv
    with gil:
        mv = clone(array('d'), nn, False)
    return mv


cdef double[::1] mv_d_zeros(size_t nn) nogil:
    cdef double[::1] mv
    with gil:
        mv = clone(array('d'), nn, True)
    return mv


########################################################################################################################
cdef extern from "_shared_ptr_wrap.cpp":
    shared_ptr[double] d_ptr_to_sp_cpp "ptr_to_sp"(double* ptr, size_t nn, void (*free_ptr)(double*, size_t) nogil) nogil


cdef void free_d_ptr(double* ptr, size_t nn) nogil:
    free(ptr)


cdef shared_ptr[double] sp_d_empty(size_t nn) nogil:
    return d_ptr_to_sp_cpp(<double*> malloc(nn*sizeof(double)), nn, &free_d_ptr)

cdef shared_ptr[double] sp_d_zeros(size_t nn) nogil:
    return d_ptr_to_sp_cpp(<double*> calloc(nn, sizeof(double)), nn, &free_d_ptr)

cdef shared_ptr[double] d_ptr_to_sp(double* ptr, size_t nn) nogil:
    return d_ptr_to_sp_cpp(ptr, nn, &free_d_ptr)


########################################################################################################################
# Some helper functions I use for debugging
cdef void plot_d(int nn, double* vals, int inc = 1) nogil:
    with gil:
        vals_np = np.empty(nn)
        for ii in range(nn):
            vals_np[ii] = vals[ii*inc]
        mpl.plot(vals_np)
        mpl.show()

cdef void semilogy_d(int nn, double* vals, int inc = 1) nogil:
    with gil:
        vals_np = np.empty(nn)
        for ii in range(nn):
            vals_np[ii] = vals[ii*inc]
        mpl.semilogy(np.arange(nn)[vals_np>0], vals_np[vals_np>0])
        mpl.semilogy(np.arange(nn)[vals_np<0], vals_np[vals_np<0])
        mpl.show()




