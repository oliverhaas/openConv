"""The keys of the core: tuples of str, int and bool as tagged bytes, and their 128-bit MurmurHash3."""

from libc.stdint cimport uint64_t

from openconv._core.murmur cimport murmur3_128

MAX_KEY = KEY_LIMIT


cdef int walk(buf_t *b, object value) except -1:
    cdef int64_t number
    if isinstance(value, bool):
        buf_bool(b, value)
    elif isinstance(value, tuple):
        if len(value) > KEY_LIMIT:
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
