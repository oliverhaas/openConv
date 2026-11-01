from libc.stdint cimport uint32_t, uint64_t

cdef extern from *:
    """
    #include <stdint.h>
    #include <string.h>
    /* MurmurHash3_x64_128 of Austin Appleby (public domain), as in SMHasher, with h1 = h2 = seed. */
    static inline uint64_t mm_rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
    static inline uint64_t mm_fmix(uint64_t k) {
        k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
        return k;
    }
    static inline uint64_t mm_block(const uint8_t *p) {  /* unaligned and little-endian on any host */
        uint64_t k;
        memcpy(&k, p, 8);
    #if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        k = __builtin_bswap64(k);
    #endif
        return k;
    }
    static inline void murmur3_128(const void *key, size_t len, uint32_t seed, uint64_t out[2]) {
        const uint8_t *data = (const uint8_t *)key, *tail = data + (len / 16) * 16;
        const uint64_t c1 = 0x87c37b91114253d5ULL, c2 = 0x4cf5ad432745937fULL;
        uint64_t h1 = seed, h2 = seed, k1 = 0, k2 = 0;
        for (const uint8_t *p = data; p < tail; p += 16) {
            k1 = mm_block(p); k2 = mm_block(p + 8);
            k1 *= c1; k1 = mm_rotl(k1, 31); k1 *= c2; h1 ^= k1;
            h1 = mm_rotl(h1, 27); h1 += h2; h1 = h1 * 5 + 0x52dce729;
            k2 *= c2; k2 = mm_rotl(k2, 33); k2 *= c1; h2 ^= k2;
            h2 = mm_rotl(h2, 31); h2 += h1; h2 = h2 * 5 + 0x38495ab5;
        }
        k1 = 0; k2 = 0;
        switch (len & 15) {
        case 15: k2 ^= (uint64_t)tail[14] << 48; /* fall through */
        case 14: k2 ^= (uint64_t)tail[13] << 40; /* fall through */
        case 13: k2 ^= (uint64_t)tail[12] << 32; /* fall through */
        case 12: k2 ^= (uint64_t)tail[11] << 24; /* fall through */
        case 11: k2 ^= (uint64_t)tail[10] << 16; /* fall through */
        case 10: k2 ^= (uint64_t)tail[9] << 8; /* fall through */
        case 9: k2 ^= (uint64_t)tail[8];
            k2 *= c2; k2 = mm_rotl(k2, 33); k2 *= c1; h2 ^= k2; /* fall through */
        case 8: k1 ^= (uint64_t)tail[7] << 56; /* fall through */
        case 7: k1 ^= (uint64_t)tail[6] << 48; /* fall through */
        case 6: k1 ^= (uint64_t)tail[5] << 40; /* fall through */
        case 5: k1 ^= (uint64_t)tail[4] << 32; /* fall through */
        case 4: k1 ^= (uint64_t)tail[3] << 24; /* fall through */
        case 3: k1 ^= (uint64_t)tail[2] << 16; /* fall through */
        case 2: k1 ^= (uint64_t)tail[1] << 8; /* fall through */
        case 1: k1 ^= (uint64_t)tail[0];
            k1 *= c1; k1 = mm_rotl(k1, 31); k1 *= c2; h1 ^= k1;
        }
        h1 ^= (uint64_t)len; h2 ^= (uint64_t)len;
        h1 += h2; h2 += h1;
        h1 = mm_fmix(h1); h2 = mm_fmix(h2);
        h1 += h2; h2 += h1;
        out[0] = h1; out[1] = h2;
    }
    """
    void murmur3_128(const void *key, size_t length, uint32_t seed, uint64_t out[2]) noexcept nogil
