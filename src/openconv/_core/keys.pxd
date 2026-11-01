from libc.stdint cimport int64_t, uint8_t, uint32_t

from openconv._core.ratio cimport q_t


ctypedef struct buf_t:
    uint8_t *data
    size_t used
    size_t size


cdef int buf_tuple(buf_t *b, uint32_t count) except -1 nogil
cdef int buf_str(buf_t *b, const char *s, size_t length) except -1 nogil
cdef int buf_int(buf_t *b, int64_t value) except -1 nogil
cdef int buf_bool(buf_t *b, bint value) except -1 nogil
cdef int buf_ratio(buf_t *b, q_t value) except -1 nogil
cdef int buf_raw(buf_t *b, const uint8_t *data, size_t length) except -1 nogil
cdef void buf_free(buf_t *b) noexcept nogil
