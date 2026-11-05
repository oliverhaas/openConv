from libc.stdint cimport int64_t

cdef extern from *:
    """
    #include <stdint.h>
    #include <math.h>
    /* n/d in lowest terms with d > 0; d == 0 marks a value past int64, which the Fraction holds. */
    typedef struct { int64_t n; int64_t d; } q_t;
    #define Q_MAX ((__int128)INT64_MAX)
    #define Q_EXACT ((int64_t)1 << 53)  /* every integer up to 2^53 is a double */
    /* Set where a ratio left int64 in this thread: the core then stops, as the Fraction holds what q_t cannot. */
    static _Thread_local int q_past = 0;
    static inline void q_mark(void) { q_past = 1; }
    static inline void q_clear(void) { q_past = 0; }
    /* Whether a ratio left int64 since the last call or q_clear; clears the flag. */
    static inline int q_overflowed(void) { int out = q_past; q_past = 0; return out; }
    static inline __int128 q_gcd(__int128 a, __int128 b) {
        if (a < 0) a = -a;
        while (b) { __int128 t = a % b; a = b; b = t; }
        return a;
    }
    /* gcd(a, b) for b > 0, binary: no division, so no call into the 128-bit division of libgcc either. */
    static inline uint64_t q_gcd64(uint64_t a, uint64_t b) {
        if (!a) return b;
        int shift = __builtin_ctzll(a | b);
        a >>= __builtin_ctzll(a);
        do {
            b >>= __builtin_ctzll(b);
            if (a > b) { uint64_t t = a; a = b; b = t; }
            b -= a;
        } while (b);
        return a << shift;
    }
    static inline q_t q_norm(__int128 n, __int128 d) {  /* d > 0 */
        q_t out = {0, 0};
        if (n >= -Q_MAX && n <= Q_MAX && d <= Q_MAX) {
            int64_t a = (int64_t)n, b = (int64_t)d;
            int64_t g = (int64_t)q_gcd64(a < 0 ? (uint64_t)(-a) : (uint64_t)a, (uint64_t)b);
            if (g > 1) { a /= g; b /= g; }
            out.n = a; out.d = b;
            return out;
        }
        __int128 g = q_gcd(n, d);
        if (g > 1) { n /= g; d /= g; }
        if (n > Q_MAX || n < -Q_MAX || d > Q_MAX) { q_past = 1; return out; }
        out.n = (int64_t)n; out.d = (int64_t)d;
        return out;
    }
    static inline q_t q_of(int64_t n, int64_t d) {
        q_t bad = {0, 0};
        if (!d) return bad;
        if (d < 0) return q_norm(-(__int128)n, -(__int128)d);
        return q_norm(n, d);
    }
    static inline q_t q_add(q_t a, q_t b) {
        q_t bad = {0, 0};
        if (!a.d || !b.d) return bad;
        if (a.d == b.d) return q_norm((__int128)a.n + b.n, a.d);
        return q_norm((__int128)a.n * b.d + (__int128)b.n * a.d, (__int128)a.d * b.d);
    }
    static inline q_t q_neg(q_t a) { a.n = -a.n; return a; }  /* n is never INT64_MIN */
    static inline q_t q_sub(q_t a, q_t b) { return q_add(a, q_neg(b)); }
    static inline q_t q_mul(q_t a, q_t b) {
        q_t bad = {0, 0};
        if (!a.d || !b.d) return bad;
        return q_norm((__int128)a.n * b.n, (__int128)a.d * b.d);
    }
    static inline int q_cmp(q_t a, q_t b) {  /* a 0 denominator marks the flag and compares equal */
        if (!a.d || !b.d) { q_past = 1; return 0; }
        __int128 l = (__int128)a.n * b.d, r = (__int128)b.n * a.d;
        return (l > r) - (l < r);
    }
    static inline int64_t q_floor(q_t a) {  /* a 0 denominator marks the flag and gives 0 */
        if (!a.d) { q_past = 1; return 0; }
        __int128 n = a.n, d = a.d;
        return (int64_t)(n >= 0 ? n / d : -((-n + d - 1) / d));
    }
    static inline int64_t q_ceil(q_t a) { return -q_floor(q_neg(a)); }
    /* n/d rounded once to nearest, ties to even, as float(Fraction): 54 bits of the quotient and a sticky bit. */
    static inline double q_to_double(q_t a) {
        if (!a.d) { q_past = 1; return NAN; }
        if (a.d == 1) return (double)a.n;
        if (a.n <= Q_EXACT && a.n >= -Q_EXACT && a.d <= Q_EXACT) return (double)a.n / (double)a.d;  /* one rounding */
        int neg = a.n < 0, k = 0, sticky;
        unsigned __int128 n = neg ? (unsigned __int128)(-(__int128)a.n) : (unsigned __int128)a.n;
        unsigned __int128 d = (unsigned __int128)a.d, q = n / d, r = n % d;
        const unsigned __int128 low = (unsigned __int128)1 << 53, high = (unsigned __int128)1 << 54;
        if (q >= high) {
            int j = 0;
            while ((q >> j) >= high) j++;
            sticky = r != 0 || (q & (((unsigned __int128)1 << j) - 1)) != 0;
            q >>= j;
            k = -j;
        } else {
            while (q < low) {
                r <<= 1;
                q <<= 1;
                if (r >= d) { q |= 1; r -= d; }
                k++;
            }
            sticky = r != 0;
        }
        uint64_t m = (uint64_t)(q >> 1);
        if ((q & 1) && (sticky || (m & 1))) m++;
        double out = ldexp((double)m, 1 - k);
        return neg ? -out : out;
    }
    /* x exactly, as Fraction(float); d == 0 where x is not finite or n or d passes int64. */
    static inline q_t q_of_double(double x) {
        q_t bad = {0, 0}, zero = {0, 1};
        int e;
        if (!isfinite(x)) return bad;
        if (x == 0) return zero;
        double f = frexp(x, &e);
        int64_t m = (int64_t)ldexp(f, 53);
        e -= 53;
        while (e < 0 && (m & 1) == 0) { m /= 2; e++; }
        if (e >= 0) {
            if (e > 62) return bad;
            __int128 n = (__int128)m << e;
            if (n > Q_MAX || n < -Q_MAX) return bad;
            q_t out = {(int64_t)n, 1};
            return out;
        }
        if (-e > 62) return bad;
        q_t out = {m, (int64_t)1 << -e};
        return out;
    }
    /* problem.tied: a, or the integer within TIE = 1e-9 of it. */
    static inline q_t q_tied(q_t a) {
        if (a.d == 1 || !a.d) return a;
        double x = q_to_double(a), r = nearbyint(x);
        if (fabs(x - r) <= 1e-9) { q_t out = {(int64_t)r, 1}; return out; }
        return a;
    }
    """
    ctypedef struct q_t:
        int64_t n
        int64_t d
    q_t q_of(int64_t n, int64_t d) noexcept nogil
    q_t q_add(q_t a, q_t b) noexcept nogil
    q_t q_neg(q_t a) noexcept nogil
    q_t q_sub(q_t a, q_t b) noexcept nogil
    q_t q_mul(q_t a, q_t b) noexcept nogil
    int q_cmp(q_t a, q_t b) noexcept nogil
    int64_t q_floor(q_t a) noexcept nogil
    int64_t q_ceil(q_t a) noexcept nogil
    double q_to_double(q_t a) noexcept nogil
    q_t q_of_double(double x) noexcept nogil
    q_t q_tied(q_t a) noexcept nogil
    void q_mark() noexcept nogil
    void q_clear() noexcept nogil
    int q_overflowed() noexcept nogil
