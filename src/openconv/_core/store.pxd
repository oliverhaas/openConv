cimport cython
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t


cdef struct entry_t:
    uint64_t h1
    uint64_t h2
    size_t offset
    uint8_t origin


ctypedef struct record_t:
    uint32_t ints
    uint32_t doubles
    int64_t *i
    double *d


cdef void record_free(record_t *record) noexcept nogil


@cython.final
cdef class Store:
    cdef cython.pymutex lock
    cdef uint8_t *arena
    cdef size_t used, size
    cdef entry_t *table
    cdef size_t capacity, count
    cdef object folder, path, ident, head
    cdef Py_ssize_t offset, limit, memory, last, tail
    cdef bint memory_only, warned_file, warned_memory

    cdef int reserve(self, size_t extra) noexcept nogil
    cdef Py_ssize_t slot(self, const uint8_t *key, size_t length) noexcept nogil
    cdef const uint8_t *find(self, const uint8_t *key, uint32_t length) noexcept nogil
    cdef bint ships(self, const uint8_t *key, size_t length) noexcept
    cdef int index(self, uint64_t offset, uint8_t origin) noexcept nogil
    cdef int append(self, const uint8_t *record, size_t size, uint8_t origin) noexcept nogil
    cdef keep(self, bytes record)
    cdef Py_ssize_t take(self, bytes data, Py_ssize_t start, uint8_t origin) except -1
    cdef void clear(self) noexcept nogil
    cdef load(self, path)
    cdef sync(self, int fd, bint writing)
    cdef refresh(self)
    cdef write_file(self, bytes key, bytes record, list messages)
    cdef int fetch(self, const uint8_t *key, size_t length, record_t *out) except -1
