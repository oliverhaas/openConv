"""The keys of the core: tuples of str, int and bool as tagged bytes, and their 128-bit MurmurHash3."""

from libc.stdint cimport uint32_t, uint64_t

from openconv._core.murmur cimport murmur3_128

MAX_KEY = 2**16


cdef int write(bytearray out, object value) except -1:
    if isinstance(value, bool):
        out += b"\x04\x01" if value else b"\x04\x00"
    elif isinstance(value, tuple):
        out += b"\x01" + len(value).to_bytes(4, "little")
        for item in value:
            write(out, item)
    elif isinstance(value, str):
        data = value.encode()
        out += b"\x02" + len(data).to_bytes(4, "little") + data
    elif isinstance(value, int):
        try:
            out += b"\x03" + value.to_bytes(8, "little", signed=True)
        except OverflowError:
            raise ValueError(f"a key holds integers of int64 only, not {value}") from None
    else:
        raise TypeError(f"a key cannot hold {type(value).__name__}")
    return 0


def encode(value):
    """The bytes of a key: a tag per value, counts and lengths as u32 and integers as i64, little-endian."""
    out = bytearray()
    write(out, value)
    if len(out) > MAX_KEY:
        raise ValueError(f"a key takes {len(out):,} bytes, past MAX_KEY = {MAX_KEY:,}")
    return bytes(out)


def hash128(bytes data not None, seed=0):
    """MurmurHash3_x64_128 of data with a uint32 seed, as (h1, h2)."""
    cdef uint64_t out[2]
    if not 0 <= seed < 2**32:
        raise ValueError(f"the seed {seed} is not a uint32")
    murmur3_128(<const char *>data, len(data), <uint32_t>seed, out)
    return out[0], out[1]
