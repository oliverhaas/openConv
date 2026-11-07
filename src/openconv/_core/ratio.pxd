from libc.stdint cimport int64_t

cdef extern from *:
    """
    #include <stdint.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    #include <math.h>
    #include <gmp.h>
    #include <mpfr.h>
    /* n/d in lowest terms with d > 0; d == 0 marks a big value by its handle n, or an invalid one where n == 0. */
    typedef struct { int64_t n; int64_t d; } q_t;
    #define Q_MAX ((__int128)INT64_MAX)
    #define Q_EXACT ((int64_t)1 << 53)  /* every integer up to 2^53 is a double */
    #define Q_GENS ((1u << 30) - 1)  /* generations of the scratch region, from 1; the kept region is 0 */
    /* Set where a ratio left int64 in this thread: the core then stops, as the Fraction holds what q_t cannot. */
    static _Thread_local int q_past = 0;
    static inline void q_mark(void) { q_past = 1; }
    static inline void q_clear(void) { q_past = 0; }
    /* Whether a ratio left int64 since the last call or q_clear; clears the flag. */
    static inline int q_overflowed(void) { int out = q_past; q_past = 0; return out; }
    /* The big values of one analyse in this thread: a handle is (generation << 32) | (slot + 1), signed as its value. */
    typedef struct { mpq_t *slot; size_t used, ready, room; } q_region;
    typedef struct {
        q_region kept, scratch;
        int scratching, capped;  /* capped: 1 past MAX_CORE_RATIOS, 2 past MAX_RATIO_BITS, 3 out of memory */
        uint32_t gen;
        size_t ratios, bits;
        mpq_t a, b, c;
        mpfr_t f;
    } q_arena;
    static _Thread_local q_arena *q_big = NULL;
    /* v as q_t: small where it fits, else a new slot of the arena; marks the flag where it cannot. */
    static inline q_t q_put(mpq_srcptr v) {
        q_t out = {0, 0};
        mpz_srcptr num = mpq_numref(v), den = mpq_denref(v);
        if (mpz_sizeinbase(num, 2) <= 63 && mpz_sizeinbase(den, 2) <= 63) {
            out.n = mpz_get_si(num); out.d = mpz_get_si(den);
            return out;
        }
        q_arena *A = q_big;
        if (!A) { q_past = 1; return out; }
        if (mpz_sizeinbase(num, 2) > A->bits || mpz_sizeinbase(den, 2) > A->bits) { A->capped = 2; q_past = 1; return out; }
        q_region *r = A->scratching ? &A->scratch : &A->kept;
        if (r->used >= A->ratios) { A->capped = 1; q_past = 1; return out; }
        if (r->used == r->room) {
            size_t room = r->room ? 2 * r->room : 64;
            mpq_t *grown = (mpq_t *)realloc(r->slot, room * sizeof(mpq_t));
            if (!grown) { A->capped = 3; q_past = 1; return out; }
            r->slot = grown; r->room = room;
        }
        if (r->used == r->ready) { mpq_init(r->slot[r->used]); r->ready++; }
        mpq_abs(r->slot[r->used], v);
        int64_t handle = ((int64_t)(A->scratching ? A->gen : 0) << 32) | (int64_t)(r->used + 1);
        r->used++;
        out.n = mpq_sgn(v) < 0 ? -handle : handle;
        return out;
    }
    /* a into out; -1 and the flag where a is invalid or stale. */
    static inline int q_load(q_t a, mpq_ptr out) {
        if (a.d) { mpz_set_si(mpq_numref(out), a.n); mpz_set_si(mpq_denref(out), a.d); return 0; }
        q_arena *A = q_big;
        uint64_t handle = a.n < 0 ? (uint64_t)0 - (uint64_t)a.n : (uint64_t)a.n;
        uint32_t gen = (uint32_t)(handle >> 32);
        size_t slot = (size_t)(handle & 0xFFFFFFFFu);
        q_region *r = A ? (gen ? &A->scratch : &A->kept) : NULL;
        if (!r || !slot || slot > r->used || (gen && gen != A->gen)) { q_past = 1; mpq_set_ui(out, 0, 1); return -1; }
        if (a.n < 0) mpq_neg(out, r->slot[slot - 1]); else mpq_set(out, r->slot[slot - 1]);
        return 0;
    }
    static inline void q_set128(mpz_ptr z, __int128 v) {
        unsigned __int128 u = v < 0 ? (unsigned __int128)0 - (unsigned __int128)v : (unsigned __int128)v;
        mpz_set_ui(z, (unsigned long)(uint64_t)(u >> 64));
        mpz_mul_2exp(z, z, 64);
        mpz_add_ui(z, z, (unsigned long)(uint64_t)u);
        if (v < 0) mpz_neg(z, z);
    }
    static inline q_t q_wide(__int128 n, __int128 d) {  /* d > 0 */
        q_t bad = {0, 0};
        q_arena *A = q_big;
        if (!A) { q_past = 1; return bad; }
        q_set128(mpq_numref(A->c), n);
        q_set128(mpq_denref(A->c), d);
        mpq_canonicalize(A->c);
        return q_put(A->c);
    }
    static inline int q_valid(q_t a) { return a.d != 0 || a.n != 0; }
    static inline q_t q_big_op(q_t a, q_t b, int mul) {
        q_t bad = {0, 0};
        q_arena *A = q_big;
        if (!A || !q_valid(a) || !q_valid(b)) return bad;  /* an invalid value stays invalid, as before the arena */
        if (q_load(a, A->a) || q_load(b, A->b)) return bad;
        if (mul) mpq_mul(A->c, A->a, A->b); else mpq_add(A->c, A->a, A->b);
        return q_put(A->c);
    }
    static inline int q_big_cmp(q_t a, q_t b) {
        q_arena *A = q_big;
        if (!A || q_load(a, A->a) || q_load(b, A->b)) { q_past = 1; return 0; }
        int c = mpq_cmp(A->a, A->b);
        return (c > 0) - (c < 0);
    }
    static inline int64_t q_big_floor(q_t a) {
        q_arena *A = q_big;
        if (!A || q_load(a, A->a)) { q_past = 1; return 0; }
        mpz_fdiv_q(mpq_numref(A->c), mpq_numref(A->a), mpq_denref(A->a));
        if (mpz_sizeinbase(mpq_numref(A->c), 2) > 63) { q_past = 1; return 0; }
        return mpz_get_si(mpq_numref(A->c));
    }
    static inline double q_big_double(q_t a) {  /* one rounding to nearest: mpfr_set_q at 53 bits */
        q_arena *A = q_big;
        if (!A || q_load(a, A->a)) { q_past = 1; return NAN; }
        mpfr_set_q(A->f, A->a, MPFR_RNDN);
        return mpfr_get_d(A->f, MPFR_RNDN);
    }
    static inline q_t q_exact_double(double x) {  /* Fraction(x) past int64 */
        q_t bad = {0, 0};
        q_arena *A = q_big;
        if (!A) return bad;
        mpq_set_d(A->c, x);
        mpq_canonicalize(A->c);
        return q_put(A->c);
    }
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
        if (n > Q_MAX || n < -Q_MAX || d > Q_MAX) return q_wide(n, d);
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
        if (!a.d || !b.d) return q_big_op(a, b, 0);
        if (a.d == b.d) return q_norm((__int128)a.n + b.n, a.d);
        return q_norm((__int128)a.n * b.d + (__int128)b.n * a.d, (__int128)a.d * b.d);
    }
    static inline q_t q_neg(q_t a) { a.n = -a.n; return a; }  /* n is never INT64_MIN; a handle's sign is its value's */
    static inline q_t q_sub(q_t a, q_t b) { return q_add(a, q_neg(b)); }
    static inline q_t q_mul(q_t a, q_t b) {
        if (!a.d || !b.d) return q_big_op(a, b, 1);
        return q_norm((__int128)a.n * b.n, (__int128)a.d * b.d);
    }
    static inline int q_cmp(q_t a, q_t b) {  /* an invalid or stale value marks the flag and compares equal */
        if (!a.d || !b.d) return q_big_cmp(a, b);
        __int128 l = (__int128)a.n * b.d, r = (__int128)b.n * a.d;
        return (l > r) - (l < r);
    }
    static inline int64_t q_floor(q_t a) {  /* an invalid value, or a floor past int64, marks the flag and gives 0 */
        if (!a.d) return q_big_floor(a);
        __int128 n = a.n, d = a.d;
        return (int64_t)(n >= 0 ? n / d : -((-n + d - 1) / d));
    }
    static inline int64_t q_ceil(q_t a) { return -q_floor(q_neg(a)); }
    /* n/d rounded once to nearest, ties to even, as float(Fraction): 54 bits of the quotient and a sticky bit. */
    static inline double q_to_double(q_t a) {
        if (!a.d) return q_big_double(a);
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
    /* x exactly, as Fraction(float); big past int64 where an arena is open, else invalid as where x is not finite. */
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
            if (e > 62) return q_exact_double(x);
            __int128 n = (__int128)m << e;
            if (n > Q_MAX || n < -Q_MAX) return q_exact_double(x);
            q_t out = {(int64_t)n, 1};
            return out;
        }
        if (-e > 62) return q_exact_double(x);
        q_t out = {m, (int64_t)1 << -e};
        return out;
    }
    /* problem.tied: a, or the integer within TIE = 1e-9 of it. */
    static inline q_t q_tied(q_t a) {
        if (a.d == 1 || (!a.d && !a.n)) return a;
        if (!a.d) {
            q_arena *A = q_big;
            if (!A || q_load(a, A->a) || !mpz_cmp_ui(mpq_denref(A->a), 1)) return a;
        }
        double x = q_to_double(a), r = nearbyint(x);
        if (fabs(x - r) <= 1e-9) return a.d ? (q_t){(int64_t)r, 1} : q_of_double(r);
        return a;
    }
    static inline int q_eq(q_t a, q_t b) {  /* by value: a big value never fits int64 */
        if (a.d || b.d || !a.n || !b.n) return a.n == b.n && a.d == b.d;
        q_arena *A = q_big;
        if (!A || q_load(a, A->a) || q_load(b, A->b)) return 0;
        return mpq_equal(A->a, A->b) != 0;
    }
    static inline q_t q_inv(q_t a) {  /* 1 / a, invalid at 0 */
        if (a.d) return q_of(a.d, a.n);
        q_t bad = {0, 0};
        q_arena *A = q_big;
        if (!A || q_load(a, A->a)) return bad;
        mpq_inv(A->c, A->a);
        return q_put(A->c);
    }
    static inline int q_den_gt(q_t a, int64_t bound) {
        if (a.d || !a.n) return a.d > bound;
        q_arena *A = q_big;
        if (!A || q_load(a, A->a)) return 0;
        return mpz_cmp_si(mpq_denref(A->a), bound) > 0;
    }
    /* Room for the str of a's Fraction and its NUL; q_str writes it and gives its length. */
    static inline size_t q_strlen(q_t a) {
        q_arena *A = q_big;
        if (a.d || !A || q_load(a, A->a)) return 42;
        return mpz_sizeinbase(mpq_numref(A->a), 10) + mpz_sizeinbase(mpq_denref(A->a), 10) + 3;
    }
    static inline size_t q_str(q_t a, char *out) {
        if (a.d == 1) return (size_t)sprintf(out, "%lld", (long long)a.n);
        if (a.d) return (size_t)sprintf(out, "%lld/%lld", (long long)a.n, (long long)a.d);
        q_arena *A = q_big;
        if (!A || q_load(a, A->a)) { out[0] = 0; return 0; }
        mpq_get_str(out, 10, A->a);
        return strlen(out);
    }
    static inline q_t q_of_text(const char *text) {  /* "n/d" in base 16 */
        q_t bad = {0, 0};
        q_arena *A = q_big;
        if (!A) { q_past = 1; return bad; }
        if (mpq_set_str(A->c, text, 16) || !mpz_sgn(mpq_denref(A->c))) { q_past = 1; return bad; }
        mpq_canonicalize(A->c);
        return q_put(A->c);
    }
    static inline int q_arena_open(size_t ratios, size_t bits, void **previous) {
        q_arena *A = (q_arena *)calloc(1, sizeof(q_arena));
        if (!A) return -1;
        A->ratios = ratios < 0xFFFFFFFEu ? ratios : 0xFFFFFFFEu;
        A->bits = bits;
        mpq_init(A->a); mpq_init(A->b); mpq_init(A->c);
        mpfr_init2(A->f, 53);
        *previous = q_big;
        q_big = A;
        return 0;
    }
    static inline void q_region_free(q_region *r) {
        for (size_t i = 0; i < r->ready; i++) mpq_clear(r->slot[i]);
        free(r->slot);
    }
    static inline void q_arena_close(void *previous) {
        q_arena *A = q_big;
        if (A) {
            q_region_free(&A->kept);
            q_region_free(&A->scratch);
            mpq_clear(A->a); mpq_clear(A->b); mpq_clear(A->c);
            mpfr_clear(A->f);
            free(A);
        }
        q_big = (q_arena *)previous;
    }
    static inline void q_arena_output(void) {  /* the next output: its scratch values replace the last output's */
        q_arena *A = q_big;
        if (!A) return;
        A->scratching = 1;
        A->scratch.used = 0;
        A->gen = A->gen % Q_GENS + 1;
    }
    static inline int q_capped(void) { q_arena *A = q_big; int out = A ? A->capped : 0; if (A) A->capped = 0; return out; }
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
    bint q_valid(q_t a) noexcept nogil
    bint q_eq(q_t a, q_t b) noexcept nogil
    q_t q_inv(q_t a) noexcept nogil
    bint q_den_gt(q_t a, int64_t bound) noexcept nogil
    size_t q_strlen(q_t a) noexcept nogil
    size_t q_str(q_t a, char *out) noexcept nogil
    q_t q_of_text(const char *text) noexcept nogil
    int q_arena_open(size_t ratios, size_t bits, void **previous) noexcept nogil
    void q_arena_close(void *previous) noexcept nogil
    void q_arena_output() noexcept nogil
    int q_capped() noexcept nogil
    void q_mark() noexcept nogil
    void q_clear() noexcept nogil
    int q_overflowed() noexcept nogil
