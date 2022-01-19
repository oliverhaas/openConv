

from .helper cimport *
from . cimport mpfr as mp


########################################################################################################################
cdef class Cache:

    cdef:
        size_t maxSize, maxMemSize, currentMemSize

########################################################################################################################

cdef class PyCache(Cache):

    cdef:
        dict hmap
        list que
        
    cdef void add(PyCache self, object key, object val)
    cdef void shrink(PyCache self)
    cdef object get(PyCache self, object key)
    cdef object calc(PyCache self, object key)
    cdef size_t memSize(PyCache self, object key, object val)
    
########################################################################################################################

cdef class SpDblCache(Cache):

    cdef:
        unordered_map[long long, shared_ptr[double]] hmap
        cpp_list[long long] que
        recursive_mutex mtx
        
    cdef void add(SpDblCache self, long long key, shared_ptr[double] ptr) nogil
    cdef void shrink(SpDblCache self) nogil
    cdef shared_ptr[double] get(SpDblCache self, long long key) nogil
    cdef shared_ptr[double] calc(SpDblCache self, long long key) nogil
    cdef size_t memSize(SpDblCache self, long long key) nogil


####################################################
ctypedef (int, shared_ptr[double]) intSpDbl

cdef class IntSpDblCache(Cache):

    cdef:
        unordered_map[long long, shared_ptr[intSpDbl]] hmap
        cpp_list[long long] que
        recursive_mutex mtx
    
    cdef void add(IntSpDblCache self, long long key, shared_ptr[intSpDbl] ptr) nogil
    cdef void shrink(IntSpDblCache self) nogil
    cdef shared_ptr[intSpDbl] calc(IntSpDblCache self, long long key) nogil
    cdef size_t memSize(IntSpDblCache self, long long key) nogil
    cdef shared_ptr[intSpDbl] get(IntSpDblCache self, long long key) nogil

########################################################################################################################

cdef class SpMpfCache(Cache):

    cdef:
        unordered_map[long long, shared_ptr[mp.mpf]] hmap
        cpp_list[long long] que
        recursive_mutex mtx
        
    cdef void add(SpMpfCache self, long long key, shared_ptr[mp.mpf] ptr) nogil
    cdef void shrink(SpMpfCache self) nogil
    cdef shared_ptr[mp.mpf] get(SpMpfCache self, long long key, unsigned int minPrec) nogil
    cdef shared_ptr[mp.mpf] calc(SpMpfCache self, long long key, unsigned int prec) nogil
    cdef size_t memSize(SpMpfCache self, long long key, unsigned int prec) nogil


