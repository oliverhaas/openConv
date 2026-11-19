from libc.math cimport fabs, frexp, ldexp
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t
from libc.stdlib cimport free, realloc
from libc.string cimport memcpy

from openconv._core.ratio cimport q_mark, q_str, q_strlen, q_t


ctypedef struct buf_t:
    uint8_t *data
    size_t used
    size_t size


cdef enum:
    KEY_LIMIT = 65536  # MAX_KEY of keys.pyx: the writers below are inline in every module that cimports them


cdef inline int regrow(buf_t *b, size_t extra) except -1 nogil:
    """Room for extra bytes at the end of b; a ValueError where b would pass MAX_KEY."""
    cdef size_t size
    cdef uint8_t *grown
    if extra > KEY_LIMIT - b.used:
        with gil:
            raise ValueError("a key takes more than MAX_KEY = 65,536 bytes")
    size = max(2 * b.size, b.used + extra, 64)
    grown = <uint8_t *>realloc(b.data, size)
    if grown == NULL:
        with gil:
            raise MemoryError
    b.data, b.size = grown, size
    return 0


cdef inline int grow(buf_t *b, size_t extra) except -1 nogil:
    if b.used + extra <= b.size and extra <= KEY_LIMIT - b.used:
        return 0
    return regrow(b, extra)


cdef inline void put32(uint8_t *p, uint32_t value) noexcept nogil:
    cdef int i
    for i in range(4):
        p[i] = (value >> (8 * i)) & 0xFF


cdef inline int buf_tuple(buf_t *b, uint32_t count) except -1 nogil:
    grow(b, 5)
    b.data[b.used] = 0x01
    put32(b.data + b.used + 1, count)
    b.used += 5
    return 0


cdef inline int buf_str(buf_t *b, const char *s, size_t length) except -1 nogil:
    grow(b, 5 + length)
    b.data[b.used] = 0x02
    put32(b.data + b.used + 1, <uint32_t>length)
    memcpy(b.data + b.used + 5, s, length)
    b.used += 5 + length
    return 0


cdef inline int buf_int(buf_t *b, int64_t value) except -1 nogil:
    cdef int i
    cdef uint64_t bits = <uint64_t>value
    grow(b, 9)
    b.data[b.used] = 0x03
    for i in range(8):
        b.data[b.used + 1 + i] = (bits >> (8 * i)) & 0xFF
    b.used += 9
    return 0


cdef inline int buf_bool(buf_t *b, bint value) except -1 nogil:
    grow(b, 2)
    b.data[b.used], b.data[b.used + 1] = 0x04, 1 if value else 0
    b.used += 2
    return 0


cdef inline char *digits(char *end, uint64_t value) noexcept nogil:
    """The decimal digits of value, written backwards to end just before end; returns the first."""
    while True:
        end -= 1
        end[0] = <char>(c'0' + value % 10)
        value //= 10
        if value == 0:
            return end


cdef inline int buf_ratio(buf_t *b, q_t value) except -1 nogil:
    """The str of the Fraction: "n" for an integer, else "n/d"."""
    cdef char text[48]
    cdef char *start = text + 48
    cdef size_t length
    if value.d == 0:  # a big value: GMP writes its digits into the key
        grow(b, 5 + q_strlen(value))
        length = q_str(value, <char *>b.data + b.used + 5)
        if length == 0:
            q_mark()
            return 0
        b.data[b.used] = 0x02
        put32(b.data + b.used + 1, <uint32_t>length)
        b.used += 5 + length
        return 0
    if value.d != 1:
        start = digits(start, <uint64_t>value.d)
        start -= 1
        start[0] = c'/'
    start = digits(start, <uint64_t>value.n if value.n >= 0 else 0 - <uint64_t>value.n)
    if value.n < 0:
        start -= 1
        start[0] = c'-'
    return buf_str(b, start, <size_t>(text + 48 - start))


cdef inline int doubled(uint8_t *digit, int count, int times) noexcept nogil:
    """The decimal digits digit[:count], least first, doubled times times in place; returns their new count."""
    cdef int t, k, v, carry
    for t in range(times):
        carry = 0
        for k in range(count):
            v = 2 * digit[k] + carry
            digit[k], carry = v % 10, v // 10
        if carry:
            digit[count] = carry
            count += 1
    return count


cdef inline int buf_dyadic(buf_t *b, double x) except -1 nogil:
    """The str of Fraction(x) for a finite x, which is m 2^e with m odd."""
    cdef uint8_t num[400]
    cdef uint8_t den[400]
    cdef char text[809]
    cdef int e, k, nn = 0, nd = 1, used = 0
    cdef uint64_t m = <uint64_t>ldexp(frexp(fabs(x), &e), 53)
    e -= 53
    if m == 0:
        return buf_str(b, "0", 1)
    while m % 2 == 0:
        m //= 2
        e += 1
    while m:
        num[nn] = m % 10
        m //= 10
        nn += 1
    den[0] = 1
    if x < 0:
        text[0] = c'-'
        used = 1
    if e > 0:
        nn = doubled(num, nn, e)
    elif e < 0:
        nd = doubled(den, 1, -e)
    for k in range(nn - 1, -1, -1):
        text[used] = <char>(c'0' + num[k])
        used += 1
    if e < 0:
        text[used] = c'/'
        used += 1
        for k in range(nd - 1, -1, -1):
            text[used] = <char>(c'0' + den[k])
            used += 1
    return buf_str(b, text, used)


cdef inline int buf_raw(buf_t *b, const uint8_t *data, size_t length) except -1 nogil:
    grow(b, length)
    memcpy(b.data + b.used, data, length)
    b.used += length
    return 0


cdef inline void buf_free(buf_t *b) noexcept nogil:
    free(b.data)
    b.data, b.used, b.size = NULL, 0, 0
