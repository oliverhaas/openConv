"""The keys of the core: tuples of str, int and bool as tagged bytes, and their 128-bit MurmurHash3."""

from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t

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


cdef object read(const uint8_t *data, size_t length, size_t *at):
    """The value at data[at[0]], moving at[0] past it."""
    cdef uint8_t tag
    cdef uint32_t count = 0
    cdef uint64_t bits = 0
    cdef int i
    if at[0] >= length:
        raise ValueError("not the bytes of a key: they end within a value")
    tag = data[at[0]]
    at[0] += 1
    if tag == 0x01 or tag == 0x02:
        if length - at[0] < 4:
            raise ValueError("not the bytes of a key: they end within a count")
        for i in range(4):
            count |= (<uint32_t>data[at[0] + i]) << (8 * i)
        at[0] += 4
        if tag == 0x01:
            return tuple([read(data, length, at) for _ in range(count)])
        if length - at[0] < count:
            raise ValueError("not the bytes of a key: they end within a str")
        at[0] += count
        return (<const char *>data)[at[0] - count:at[0]].decode()
    if tag == 0x03:
        if length - at[0] < 8:
            raise ValueError("not the bytes of a key: they end within an integer")
        for i in range(8):
            bits |= (<uint64_t>data[at[0] + i]) << (8 * i)
        at[0] += 8
        return <int64_t>bits
    if tag == 0x04 and at[0] < length and data[at[0]] <= 1:
        at[0] += 1
        return data[at[0] - 1] == 1
    raise ValueError(f"not the bytes of a key: tag {tag}")


def decode(const uint8_t[::1] data not None):
    """The value of the bytes that encode() writes; ValueError on other bytes."""
    cdef size_t at = 0, length = data.shape[0]
    if length > KEY_LIMIT:
        raise ValueError(f"not the bytes of a key: more than MAX_KEY = {MAX_KEY:,} bytes")
    if length == 0:
        raise ValueError("not the bytes of a key: none")
    value = read(&data[0], length, &at)
    if at != length:
        raise ValueError("not the bytes of a key: more bytes after the value")
    return value


def hash128(bytes data not None, seed=0):
    """MurmurHash3_x64_128 of data with a uint32 seed, as (h1, h2)."""
    cdef uint64_t out[2]
    if not 0 <= seed < 2**32:
        raise ValueError(f"the seed {seed} is not a uint32")
    murmur3_128(<const char *>data, len(data), <uint32_t>seed, out)
    return out[0], out[1]
