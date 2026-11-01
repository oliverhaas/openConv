"""The keys of the core: tuples of str, int and bool as tagged bytes, and their 128-bit MurmurHash3."""

from libc.stdint cimport uint64_t
from libc.stdio cimport snprintf
from libc.stdlib cimport free, realloc
from libc.string cimport memcpy

from openconv._core.murmur cimport murmur3_128

MAX_KEY = 2**16

cdef size_t C_MAX_KEY = MAX_KEY


cdef int grow(buf_t *b, size_t extra) except -1 nogil:
    """Room for extra bytes at the end of b; a ValueError where b would pass MAX_KEY."""
    cdef size_t size
    cdef uint8_t *grown
    if extra > C_MAX_KEY - b.used:
        with gil:
            raise ValueError(f"a key takes more than MAX_KEY = {MAX_KEY:,} bytes")
    if b.used + extra > b.size:
        size = max(2 * b.size, b.used + extra, 64)
        grown = <uint8_t *>realloc(b.data, size)
        if grown == NULL:
            with gil:
                raise MemoryError
        b.data, b.size = grown, size
    return 0


cdef inline void put32(uint8_t *p, uint32_t value) noexcept nogil:
    cdef int i
    for i in range(4):
        p[i] = (value >> (8 * i)) & 0xFF


cdef int buf_tuple(buf_t *b, uint32_t count) except -1 nogil:
    grow(b, 5)
    b.data[b.used] = 0x01
    put32(b.data + b.used + 1, count)
    b.used += 5
    return 0


cdef int buf_str(buf_t *b, const char *s, size_t length) except -1 nogil:
    grow(b, 5 + length)
    b.data[b.used] = 0x02
    put32(b.data + b.used + 1, <uint32_t>length)
    memcpy(b.data + b.used + 5, s, length)
    b.used += 5 + length
    return 0


cdef int buf_int(buf_t *b, int64_t value) except -1 nogil:
    cdef int i
    cdef uint64_t bits = <uint64_t>value
    grow(b, 9)
    b.data[b.used] = 0x03
    for i in range(8):
        b.data[b.used + 1 + i] = (bits >> (8 * i)) & 0xFF
    b.used += 9
    return 0


cdef int buf_bool(buf_t *b, bint value) except -1 nogil:
    grow(b, 2)
    b.data[b.used], b.data[b.used + 1] = 0x04, 1 if value else 0
    b.used += 2
    return 0


cdef int buf_ratio(buf_t *b, q_t value) except -1 nogil:
    """The str of the Fraction: "n" for an integer, else "n/d"."""
    cdef char text[48]
    cdef int length
    if value.d == 0:
        with gil:
            raise ValueError("a key holds ratios of int64 only")
    if value.d == 1:
        length = snprintf(text, sizeof(text), "%lld", <long long>value.n)
    else:
        length = snprintf(text, sizeof(text), "%lld/%lld", <long long>value.n, <long long>value.d)
    return buf_str(b, text, length)


cdef int buf_raw(buf_t *b, const uint8_t *data, size_t length) except -1 nogil:
    grow(b, length)
    memcpy(b.data + b.used, data, length)
    b.used += length
    return 0


cdef void buf_free(buf_t *b) noexcept nogil:
    free(b.data)
    b.data, b.used, b.size = NULL, 0, 0


cdef int walk(buf_t *b, object value) except -1:
    cdef int64_t number
    if isinstance(value, bool):
        buf_bool(b, value)
    elif isinstance(value, tuple):
        if len(value) > C_MAX_KEY:
            raise ValueError(f"a key takes more than MAX_KEY = {MAX_KEY:,} bytes")
        buf_tuple(b, len(value))
        for item in value:
            walk(b, item)
    elif isinstance(value, str):
        data = value.encode()
        buf_str(b, data, len(data))
    elif isinstance(value, int):
        try:
            number = value
        except OverflowError:
            raise ValueError(f"a key holds integers of int64 only, not {value}") from None
        buf_int(b, number)
    else:
        raise TypeError(f"a key cannot hold {type(value).__name__}")
    return 0


def encode(value):
    """The bytes of a key: a tag per value, counts and lengths as u32 and integers as i64, little-endian."""
    cdef buf_t b = buf_t(NULL, 0, 0)
    try:
        walk(&b, value)
        return (<char *>b.data)[:b.used]
    finally:
        buf_free(&b)


def hash128(bytes data not None, seed=0):
    """MurmurHash3_x64_128 of data with a uint32 seed, as (h1, h2)."""
    cdef uint64_t out[2]
    if not 0 <= seed < 2**32:
        raise ValueError(f"the seed {seed} is not a uint32")
    murmur3_128(<const char *>data, len(data), <uint32_t>seed, out)
    return out[0], out[1]
