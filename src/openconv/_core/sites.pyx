# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The sites of a plan of the slice in C (core design of 2026-11-01, Section 6): Sites.output of trapezoid, ported."""

from cpython.bytes cimport PyBytes_FromStringAndSize
from cpython.ref cimport PyObject
from libc.math cimport INFINITY, M_E, M_PI, ceil, fabs, hypot, isfinite, log, log10, nearbyint, pow
from libc.stdint cimport int64_t, uint8_t, uint64_t
from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memcmp, memcpy, memset

import hashlib
import math
from fractions import Fraction

import numpy as np

from openconv._core import Fallback
from openconv._core.keys import decode
from openconv._core.keys cimport buf_bool, buf_dyadic, buf_free, buf_int, buf_raw, buf_ratio, buf_str, buf_t, buf_tuple
from openconv._core.murmur cimport murmur3_128
from openconv._core.ratio cimport (
    q_add,
    q_arena_close,
    q_arena_open,
    q_arena_output,
    q_capped,
    q_ceil,
    q_clear,
    q_cmp,
    q_den_gt,
    q_eq,
    q_floor,
    q_inv,
    q_mul,
    q_neg,
    q_of,
    q_of_double,
    q_of_text,
    q_overflowed,
    q_str,
    q_strlen,
    q_sub,
    q_t,
    q_tied,
    q_to_double,
    q_valid,
)
from openconv._core.store cimport Store, record_free, record_t

from openconv.grids import Atomic, DoubleExp, Log
from openconv.trapezoid import CARRY, DENOMINATOR, KINK_REACH, LEAVE, family
from openconv.weights import mixed, stored
from openconv.weights.problem import FORMAT, MAX_LOG_SETS, MAX_LOGS, RULE, Factor
from openconv.weights.routes import COUNT
from openconv.weights.tables import FIRST_ROW_GAP, FOLD_DIGITS, FOLD_GAP, FOLD_TERMS, folds_at

MAX_CORE_SITES = 2**26  # sites of a plan: their numbers, outputs, nodes and points take 8 bytes each
MAX_CORE_GROUPS = 2**20
MAX_CORE_POINTS = 2**12  # located powers and declared factors: kernels declare a few
MAX_CORE_RATIOS = 2**16  # exact numbers past int64 that one analyse or one output holds in GMP
MAX_RATIO_BITS = 2**12  # the bits of the numerator or the denominator of each

cdef size_t C_MAX_SITES = MAX_CORE_SITES
cdef size_t C_MAX_GROUPS = MAX_CORE_GROUPS
cdef int C_CARRY = CARRY
cdef int C_COUNT = COUNT
cdef int C_EXTRA = mixed.EXTRA
cdef double C_WIDTHS[8]
cdef int C_NWIDTHS = len(mixed.WIDTHS)
for _j, _c in enumerate(mixed.WIDTHS[:8]):
    C_WIDTHS[_j] = _c
cdef double C_END[32]
cdef double C_LINE[32]
for _j in range(32):  # the widths of check U by order
    C_END[_j], C_LINE[_j] = mixed.END.get(_j, 0), mixed.LINE.get(_j, 0)
cdef int64_t C_DENOMINATOR = DENOMINATOR
cdef double C_KINK_REACH = KINK_REACH
cdef int64_t C_FIRST_ROW_GAP = FIRST_ROW_GAP
cdef double C_FOLD_GAP = FOLD_GAP
cdef int C_FOLD_TERMS = FOLD_TERMS
cdef double C_FOLD_DIGITS = FOLD_DIGITS
cdef double C_FOLD_LGAMMA = math.lgamma(FOLD_TERMS + 1)  # Python's lgamma, as tables.fall takes it
cdef double C_LN10 = math.log(10)
cdef double GAP_SLACK = 1e-12  # C hypot and math.hypot differ by an ulp: a lift this near FOLD_GAP falls back
cdef double DIGITS_SLACK = 1e-9  # np.convolve sums in another order: a fall this near FOLD_DIGITS falls back
cdef int C_MAX_LOGS = MAX_LOGS
cdef int64_t C_MAX_LOG_SETS = MAX_LOG_SETS
cdef double C_LEAVE[32]
cdef int C_ORDERS = len(LEAVE)
for _j, _c in enumerate(LEAVE[:32]):
    C_LEAVE[_j] = _c
cdef bytes RULE_BYTES = RULE.encode()
cdef const char *C_RULE = RULE_BYTES
cdef int64_t C_FORMAT = FORMAT
cdef const char *KINDS[4]
KINDS[:] = [b"universal", b"outside", b"boundary", b"later"]
cdef const char *SHAPE_NAMES[5]  # by fshape_t.kind
SHAPE_NAMES[:] = [b"", b"exp", b"de", b"expm1", b"dem1"]
CLASSES = ("table in n", "universal", "per site", "mixed", "per site, Euler-Maclaurin", "folded")

cdef enum:
    KERNEL = 0  # the ranks of trapezoid
    DATA = 1
    KINK = 2
    END = 3
    UP = 0  # the sides (1,), (-1,) and (1, -1)
    DOWN = 1
    BOTH = 2
    ALL = 0  # the supports "all", "r > y" and "r < y"
    ABOVE = 1
    BELOW = 2
    UNIVERSAL = 0  # the kinds of Problem
    OUTSIDE = 1
    BOUNDARY = 2
    FOLD_SIZE = 64  # the terms of a folded series and the factors of its problem that the core takes
    LATER = 3
    EXP_SHAPE = 1  # the kinds of Factor.shape: ("exp", h) on Log and Atomic grids, ("de", h, t_at, c) on DoubleExp
    DE_SHAPE = 2
    EXPM1_SHAPE = 3  # the axis shapes: ("expm1", h) on Log and Atomic grids, ("dem1", h, t_at) on DoubleExp (M9e)
    DEM1_SHAPE = 4


ctypedef struct fshape_t:  # Factor.shape, kind 0 where there is none: each double is exact as a Fraction
    int kind
    double h
    double t_at
    double c


ctypedef struct fac_t:  # |xi - at - i lift|^alpha (log|xi - at - i lift|)^logs sign(xi - at)^odd
    q_t alpha
    q_t at
    bint odd
    int logs
    double lift  # in steps off the axis, 0 for a real point: Fraction(lift) is exact
    fshape_t fshape  # where W holds the factor of a sent point whole (spec 10)


ctypedef struct place_t:  # trapezoid.Place: loc is the located power of its first factor, -1 at a range end
    q_t x
    q_t alpha
    bint odd
    int logs
    int rank
    int loc
    q_t dalpha  # the data factors there, as Place.data
    bint dodd
    int dlogs
    bint kern  # a kernel factor is there
    q_t kalpha  # the exponents of the kernel factors there added, as kernel_power
    double lift  # the lift of a complex point in steps, 0 for a real one
    int host  # of a pair within the range: the place that takes it as its site, else -1
    int npairs  # the pairs that the place hosts
    bint sent  # Place.kind SENT: a real point off the axis, whose exponents count twice, as product(sent=True)
    fshape_t fshape  # Place.kind SHAPED: the shape of its factor, which a data part takes unless trivial or odd


ctypedef struct done_t:  # a site that layout() found: its place, sides, site in found and held places in idx
    int place
    int on
    size_t site
    size_t held
    size_t nheld


ctypedef struct earl_t:  # an Earlier of a site: its place, factor in steps from the site, sides, stencil and outside
    int place
    fac_t factor
    int on
    size_t outside
    size_t noutside
    size_t offsets
    int noffsets
    int k  # Earlier.k: the rows of its weights
    Py_ssize_t key  # into P.pkey: the key of its own problem, -1 where the engine rebuilds it
    size_t fams, nfams  # into facs: the families and settled families of an earlier absorber, in steps from the site
    size_t settled, nsettled
    int extra
    bint carried  # Earlier.carried: its weights are part of the site's, on the site's nodes
    size_t lifted, nlifted  # into facs: Earlier.lifted, the pairs of its place in steps from the site


ctypedef struct held_t:  # a held place as shape() reads it: the factor that build() moves, its data part and rank
    q_t alpha
    double tau
    q_t x  # the held place
    bint odd
    int logs
    q_t dalpha
    bint dodd
    int dlogs
    int rank
    bint pure  # its factor is its data part
    double lift
    double tau_im  # the signed imaginary part of its point in t, 0 for a place with no point
    int kind  # Place.kind of its factor


ctypedef struct loose_t:
    double alpha
    bint odd
    double sigma
    int logs
    double sigma_im  # of a pair, which takes |r - sigma| at the complex sigma
    bint pair
    int key  # 1 + the located power of a far point whose point is callable, which Python keys by its Power, else 0


ctypedef struct site_t:  # a site of the output in planning, with its problem
    int term  # -1 where Sites.merge joined the sites of every term
    int place
    int64_t base
    size_t offsets  # into offs, noffsets of them
    int noffsets
    int kind
    fac_t own
    q_t theta
    int on
    size_t outside, noutside  # into facs
    size_t product, nproduct
    size_t earlier, nearlier  # into earls
    size_t held, nheld  # into helds: the place, the earlier places and the held places
    size_t loose, nloose  # into looses: the powers in u that are not trivial
    size_t data, ndata  # into looses: the data parts that the site leaves in u, which a joined site takes
    size_t fams, nfams  # into facs: the families of an absorber in steps from it, none for a usual site
    size_t settled, nsettled  # into facs: the families whose moments vanish
    int extra  # its rows of xi^m past k
    size_t lifted, nlifted  # into facs: Problem.lifted, the pairs of its place


ctypedef struct keep_t:  # Sites.keeps: whether the site at s keeps the data point at q
    q_t s
    q_t q
    bint kept


ctypedef struct span_t:  # a summed range: bounded below at a where low, above at b where high
    bint low
    q_t a
    bint high
    q_t b


ctypedef struct key_t:
    uint8_t *data
    size_t length
    uint64_t hash


ctypedef struct table_t:  # byte keys to their numbers in order, by linear probing on MurmurHash3
    size_t *slots  # number + 1, 0 where free
    size_t capacity
    key_t *keys
    size_t count, room


ctypedef struct plan_t:
    PyObject *sites
    PyObject *store
    result_t *r
    Py_ssize_t n  # nodes
    Py_ssize_t nout  # outputs, at nodes first to n - 1
    Py_ssize_t now  # the output in planning
    int64_t first
    int k
    int64_t lattice
    int support
    double h, t0, eps
    bint affine  # r is affine in t: a Uniform grid
    int shaping  # the shape kind of sent places that W holds whole, as trapezoid.whole: 0 on other grids
    double r0  # of a DoubleExp grid
    double axis_limit  # Sites.axis_limit: real kernel places below it in t take an axis shape
    q_t shift
    q_t start  # the range start in steps: 0, or -1/2 on a folded half grid
    q_t reach  # real reach exactly, d == 0 where no distance passes it
    int64_t split  # the reach of a split kernel in steps, -1 where the kernel does not split
    const double *y
    const uint8_t *limit  # by output: 1 where T's row is 0 and C holds the limit row
    int nloc
    const double *sigma  # (located, output)
    const double *tau
    const double *sigma_im  # the imaginary parts of sigma and tau
    const double *tau_im
    double *plift  # per located power: its lift at the output in planning
    const uint8_t *isfar  # (located, output): Sites.locate marks the point far, and u takes it
    const uint8_t *called  # per located power: its point is callable
    const uint8_t *pairable  # per located power: Sites.pairable, W holds it sent off the axis as one pair factor
    uint8_t *pfar  # per located power: far at the output in planning
    int *farl  # the declared factors of the term in grouped() that are far, in declared order
    int nfarl
    uint8_t *pdist  # per located power: a far complex or pairable sent point at a position, distant at the output
    uint8_t *psent  # per located power: a real point that the map sends off the axis, at the output in planning
    place_t *dpl  # the distant places of the term in grouped(), which correct() puts after the range ends
    int *dist  # their places in pl
    int ndist
    int *near  # the distant places that a range end holds in layout()
    const double *window
    int ndecl
    int nterms
    int t  # the term in planning
    int *term_decl  # nterms + 1 offsets into the declared factors of every term
    int *term_support
    size_t spoil_mark  # the spoiled pairs of the earlier terms
    q_t *kinks  # where a term's kernel factors are kinked, at the output in planning
    int nkinks
    bint dry  # the dry pass of Sites.output, where correct() only runs kept()
    bint has_data
    keep_t *keeps
    size_t nkeeps, ckeeps, keep_mark  # keep_mark: the keeps of the earlier terms
    bint whole  # several terms or a value, so Sites.merge joins sites
    bint partial  # a term's support ends at y
    bint need_above, need_below  # where a joined stencil lies, by the supports of the kernel and its terms
    const double *gr
    int *decl_loc
    q_t *decl_alpha
    uint8_t *decl_odd
    int *decl_logs
    uint8_t *decl_kern  # the factor is the kernel's, not the data's
    q_t *pos  # per located power at the output in planning
    q_t *known
    int nknown
    int size  # places of a term at most
    place_t *pl
    int npl, ngroups
    int nreal  # the real groups come first in pl, then the lifted ones
    int nhosts  # the places after the groups that pairs within the range take as their sites
    int64_t *left
    int nleft
    q_t *pinned  # pairs (site, place) of positions
    size_t npinned, cpinned
    q_t *spoiled
    size_t nspoiled, cspoiled
    q_t lo, hi
    bint guard_lo, guard_hi
    int *inner
    int ninner
    int *outer
    int nouter
    int *ordered
    uint8_t *earlier  # per ordered place: not trivial or a guard
    uint8_t *gone  # (site, place) in ordered: the earlier places that the site leaves in u
    uint8_t *cut  # per place: a linear kink that a range end puts into u
    int *later
    int *leftl
    int *earl  # done entries
    int *held
    int *beyond
    int *loose
    int *plain
    int64_t *bad
    int64_t *nodes  # the stencil of around(), nnodes of them
    int nnodes
    int64_t *snap
    done_t *done
    int ndone
    site_t *found
    size_t nfound, cfound
    fac_t *facs
    size_t nfacs, cfacs
    fac_t *fsrc
    size_t cfsrc
    fac_t *fgrp
    size_t cfgrp
    earl_t *earls
    size_t nearls, cearls
    held_t *helds
    size_t nhelds, chelds
    loose_t *looses
    size_t nlooses, clooses
    int64_t *offs
    size_t noffs, coffs
    int *idx
    size_t nidx, cidx
    table_t spacings
    int64_t *cs
    size_t ccs
    table_t groups
    buf_t canon, key, ident, spacing
    buf_t other  # the canon of a second site in merge_sites()
    Py_ssize_t *mgroup  # per site: its group in merge_sites(), or -1
    size_t cmgroup
    size_t *mfirst  # per group: its first site and its size
    size_t cmfirst
    size_t *msize
    size_t cmsize
    site_t *mfound
    size_t cmfound
    buf_t far  # the far points of the site in keep(), which its spacing and rows keys share
    buf_t record  # a record key of a group in records()
    int nmix  # Sites.mixing: the located power of each family, its exponent and logs, and whether its node is void
    int *mix_loc
    q_t *mix_alpha
    int *mix_logs
    uint8_t *mix_unread  # alpha <= 0 or a log: the sample at its node is no smooth value
    uint8_t *mix_own  # a family of the kernel (Sites.own), which blocks its node at its output only
    int64_t *own_nodes  # the nodes that the kernel's families block at the output in planning
    int nown
    const double *sampled
    fac_t *fam  # Sites.families at the output in planning, by position and then in the order of mixing
    int nfam
    q_t *sx  # trapezoid.stations: the absorbers of a term, each with the families sord[sa:sa + sb] into fam
    int *sa
    int *sb
    int *sord
    fac_t *wfam  # the families of the absorber in planning, in steps from it: its own, then the settled ones
    int nwfam
    bint avoiding  # far_sides of correct(): the nodes from avoid_a on and those below avoid_b are bad
    int64_t avoid_a, avoid_b
    size_t *early  # the found indices of the usual sites that the absorbers take, nkept of them
    size_t nkept, cearly
    uint8_t *mv  # per place in Sites.dropped: 1 where a kept site holds it, 2 where it moves into u
    int *moved  # the places that move into u in order, nmoved of them
    int nmoved
    table_t singulars  # the stencil checks of absorbers by key, and their records
    int64_t *sing
    size_t csing
    table_t pkeys  # the keys of problems by canon, 64 hex digits each
    uint8_t *pkey
    size_t cpkey
    buf_t pcanon  # the canon of an earlier site's problem
    buf_t single  # the key of a stencil check


cdef int no_memory() except -1 with gil:
    raise MemoryError


cdef int fail(const char *why) except -1 with gil:
    cdef int capped = q_capped(), past = q_overflowed()
    if capped == 3:
        raise MemoryError
    if capped:  # a full arena is the cause: a check failed on the invalid value it gave
        raise Fallback("a plan past MAX_CORE_RATIOS" if capped == 1 else "a plan past MAX_RATIO_BITS")
    if past:  # a ratio left the core's numbers: a check failed on its garbage
        raise Fallback("a number past int64")
    raise Fallback(why.decode())


cdef int reserve(void **data, size_t *capacity, size_t need, size_t item) except -1 nogil:
    """Room for need items in data."""
    cdef size_t size
    cdef void *grown
    if need <= capacity[0]:
        return 0
    size = max(2 * capacity[0], need, 16)
    grown = realloc(data[0], size * item)
    if grown == NULL:
        no_memory()
    data[0], capacity[0] = grown, size
    return 0


cdef inline int good(q_t a) except -1 nogil:
    if not q_valid(a):
        fail(b"a number past int64")
    return 0


cdef inline int buf_q(buf_t *b, q_t a) except -1 nogil:
    """a in a key that no other module reads: two ints, and a big value's digits after two zeros."""
    buf_int(b, a.n if a.d else 0)
    buf_int(b, a.d)
    if not a.d:
        buf_ratio(b, a)
    return 0


cdef inline int qsign(q_t a) noexcept nogil:
    return (a.n > 0) - (a.n < 0)


cdef inline q_t qabs(q_t a) noexcept nogil:
    return q_neg(a) if a.n < 0 else a


cdef inline bint within(q_t x, q_t lo, q_t hi) noexcept nogil:
    return q_cmp(lo, x) <= 0 and q_cmp(x, hi) <= 0


cdef inline int sides(q_t x, q_t lo, q_t hi) noexcept nogil:
    return UP if q_eq(x, lo) else DOWN if q_eq(x, hi) else BOTH


cdef inline int first_side(int on) noexcept nogil:
    return -1 if on == DOWN else 1


cdef fshape_t NOSHAPE  # zero: no shape


cdef inline bint ftrivial(fac_t f) noexcept nogil:
    return f.alpha.n == 0 and not f.odd and f.logs == 0


cdef inline bint same_shape(fshape_t a, fshape_t b) noexcept nogil:
    return a.kind == b.kind and a.h == b.h and a.t_at == b.t_at and a.c == b.c


cdef inline fshape_t shape_of(plan_t *P, place_t q) noexcept nogil:
    """trapezoid.shape_of for the sent place q at the output in planning, NOSHAPE where W holds a pair: q.alpha is
    twice the power, so powers from -1 to 0 take a shape."""
    cdef Py_ssize_t at = q.loc * P.nout + P.now
    if not P.shaping or q.alpha.n >= 0 or q_cmp(q.alpha, q_of(-2, 1)) < 0 or q.logs or q.odd:
        return NOSHAPE
    if P.shaping == DE_SHAPE:
        return fshape_t(DE_SHAPE, P.h, P.tau[at], log(fabs(P.sigma[at]) / P.r0))
    return fshape_t(EXP_SHAPE, P.h, 0.0, 0.0)


cdef inline fshape_t axis_shape(plan_t *P, place_t q) noexcept nogil:
    """trapezoid.axis_shape for the real place q at the output in planning, NOSHAPE for powers past -1 to 0 or logs."""
    if not P.shaping or q.alpha.n >= 0 or q_cmp(q.alpha, q_of(-1, 1)) < 0 or q.logs:
        return NOSHAPE
    if P.shaping == DE_SHAPE:
        return fshape_t(DEM1_SHAPE, P.h, P.tau[q.loc * P.nout + P.now], 0.0)
    return fshape_t(EXPM1_SHAPE, P.h, 0.0, 0.0)


cdef inline int kind_of(place_t q, fshape_t shape) noexcept nogil:
    """Place.kind of q with a factor of that shape."""
    if q.lift == 0:
        return AXIS if shape.kind else 0
    if not q.sent:
        return PAIR
    return SHAPED if shape.kind else SENT


cdef inline bint bare(place_t q) noexcept nogil:
    """Factor.trivial of the place's own factor."""
    return q.alpha.n == 0 and not q.odd and q.logs == 0


cdef inline bint trivial(place_t q) noexcept nogil:
    """Place.trivial: no factor and no pairs."""
    return bare(q) and q.npairs == 0


cdef inline bint linear(place_t q) noexcept nogil:
    return q.alpha.n == 1 and q.alpha.d == 1 and q.logs == 0 and q.lift == 0


cdef inline bint bends(place_t q) noexcept nogil:
    return q.alpha.d == 1 and q.alpha.n > 0 and q.logs == 0 and q.lift == 0


cdef inline place_t kernel_part(place_t q) noexcept nogil:
    """Place.kernel: the factors of q without its data factors, which grouped() checks for overflow."""
    q.alpha, q.odd, q.logs = q_tied(q_sub(q.alpha, q.dalpha)), q.odd != q.dodd, q.logs - q.dlogs
    q.dalpha, q.dodd, q.dlogs = q_of(0, 1), False, 0
    return q


cdef inline place_t data_part(place_t q) noexcept nogil:
    """Place.data: the data factors of q alone."""
    q.alpha, q.odd, q.logs = q.dalpha, q.dodd, q.dlogs
    return q


cdef inline bint singular(place_t q) noexcept nogil:
    return q.lift == 0 and (q.alpha.n < 0 or (q.alpha.n == 0 and (q.odd or q.logs > 0)))


cdef inline int add_logs(int *logs, int more) except -1 nogil:
    """Logs that add at one point, at most MAX_LOGS as Factor takes them."""
    logs[0] += more
    if logs[0] > C_MAX_LOGS:
        fail(b"logs past MAX_LOGS")
    return 0


cdef inline bint converges(q_t alpha, bint odd, int on) noexcept nogil:
    """check_convergent: an exponent above -1, or -1 odd on both sides."""
    cdef q_t minus = q_of(-1, 1)
    return q_cmp(alpha, minus) > 0 or (q_eq(alpha, minus) and odd and on == BOTH)


cdef inline bint spoils(place_t q, int64_t lo, int64_t hi) noexcept nogil:
    """trapezoid.spoils: a kink strictly inside the hull from lo to hi, else within it."""
    cdef int a = q_cmp(q_of(lo, 1), q.x), b = q_cmp(q.x, q_of(hi, 1))
    return a < 0 and b < 0 if bends(q) else a <= 0 and b <= 0


cdef inline span_t summed(int on) noexcept nogil:
    """problem.summed without earlier sites."""
    cdef q_t zero = q_of(0, 1)
    return span_t(on == UP, zero, on == DOWN, zero)


cdef inline void cut_at(span_t *s, q_t at, int on) noexcept nogil:
    """The range cut at a one-sided earlier site at a steps, as summed() cuts it."""
    if on == BOTH or at.n == 0:
        return
    if at.n < 0:
        if not s.low or q_cmp(at, s.a) > 0:
            s.low, s.a = True, at
    elif not s.high or q_cmp(at, s.b) < 0:
        s.high, s.b = True, at


cdef inline bint inside(span_t s, q_t v) noexcept nogil:
    return (not s.low or q_cmp(s.a, v) <= 0) and (not s.high or q_cmp(v, s.b) <= 0)


cdef inline bint isguard(plan_t *P, q_t x) noexcept nogil:
    return (P.guard_lo and q_eq(x, P.lo)) or (P.guard_hi and q_eq(x, P.hi))


cdef inline void far_side(plan_t *P, q_t x, int64_t *a, int64_t *b) noexcept nogil:
    """trapezoid.far_sides of a point x outside the range, as thresholds: the nodes from a[0] on and those below b[0]."""
    if q_cmp(x, P.hi) >= 0:
        a[0] = min(a[0], q_ceil(x) if q_cmp(x, P.hi) > 0 else q_floor(x) + 1)
    else:
        b[0] = max(b[0], q_floor(x) + 1 if q_cmp(x, P.lo) < 0 else q_ceil(x))


cdef inline bint has(const int *items, int count, int item) noexcept nogil:
    cdef int j
    for j in range(count):
        if items[j] == item:
            return True
    return False


cdef inline bint blocked(plan_t *P, int64_t j) noexcept nogil:
    """Whether node j is in Sites.blocked: void, or left unread by a family of the kernel at the output in planning."""
    cdef int m
    if 0 <= j < P.n and P.r.voids[j]:
        return True
    for m in range(P.nown):
        if P.own_nodes[m] == j:
            return True
    return False


cdef inline bint bad_node(plan_t *P, int nbad, int64_t j) noexcept nogil:
    """Whether a stencil keeps off node j: a blocked node, one of avoid while it holds, or one of P.bad[:nbad]."""
    cdef int m
    if blocked(P, j):
        return True
    if P.avoiding and (j >= P.avoid_a or j < P.avoid_b):
        return True
    for m in range(nbad):
        if P.bad[m] == j:
            return True
    return False


cdef double real_reach(int k, double eps) noexcept nogil:
    """trapezoid.real_reach, for k from 1 to the orders of LEAVE."""
    cdef double v = (k - 1) / 2.0 + pow(C_LEAVE[k - 1] / eps, 1.0 / (k + 1))
    return v if v > k else k


cdef double end_reach(int k, double eps) noexcept nogil:
    """trapezoid.end_reach."""
    return pow(pow(10.0, max(0, k - 5)) / eps, 1.0 / (k + 1))


cdef double steep_reach(double alpha, int k, double eps, bint lifted) noexcept nogil:
    """trapezoid.steep_reach: a pair takes half the exponent at each of its points, and end reach."""
    cdef double grow = 1.0
    cdef int j
    if lifted:
        alpha = alpha / 2
    for j in range(k + 1):
        grow = grow * ((alpha - j) / (j + 1))
    grow = fabs(grow)
    if grow <= 1:
        return 0.0
    if not isfinite(grow):
        return INFINITY
    return end_reach(k, eps / grow) if lifted else real_reach(k, eps / grow)


cdef inline bint steep(plan_t *P, place_t q, place_t place) noexcept nogil:
    cdef double d = q_to_double(q_sub(q.x, place.x))
    if q.lift:
        return hypot(d, q.lift) < steep_reach(q_to_double(q.alpha), P.k, P.eps, True)
    return fabs(d) < steep_reach(q_to_double(q.alpha), P.k, P.eps, False)


cdef int cancels(fac_t f, int k) except -1 nogil:
    """trapezoid.cancels: past CARRY and within (alpha + k) / (pi e) steps, compared exactly."""
    cdef q_t bound
    if q_cmp(f.alpha, q_of(C_CARRY, 1)) <= 0:
        return 0
    bound = q_add(f.alpha, q_of(k, 1))
    good(bound)
    bound = q_of_double(q_to_double(bound) / (M_PI * M_E))
    good(bound)
    return q_cmp(qabs(f.at), bound) < 0


cdef Py_ssize_t table_get(table_t *t, const uint8_t *key, size_t length, uint64_t *hash, size_t *slot) noexcept nogil:
    """The number of key, or -1 with the free slot for it."""
    cdef uint64_t out[2]
    cdef size_t j, e
    murmur3_128(key, length, 0, out)
    hash[0], slot[0] = out[0], 0
    if t.capacity == 0:
        return -1
    j = out[0] & (t.capacity - 1)
    while True:
        e = t.slots[j]
        if e == 0:
            slot[0] = j
            return -1
        e -= 1
        if t.keys[e].hash == out[0] and t.keys[e].length == length and memcmp(t.keys[e].data, key, length) == 0:
            return e
        j = (j + 1) & (t.capacity - 1)


cdef Py_ssize_t table_put(table_t *t, const uint8_t *key, size_t length, uint64_t hash, size_t slot) except -1 nogil:
    """Keeps a copy of a key that table_get did not find, and returns its number."""
    cdef size_t j, e, capacity
    cdef size_t *slots
    cdef uint8_t *copy
    if 2 * (t.count + 1) > t.capacity:
        capacity = max(2 * t.capacity, 64)
        slots = <size_t *>calloc(capacity, sizeof(size_t))
        if slots == NULL:
            no_memory()
        for e in range(t.count):
            j = t.keys[e].hash & (capacity - 1)
            while slots[j]:
                j = (j + 1) & (capacity - 1)
            slots[j] = e + 1
        free(t.slots)
        t.slots, t.capacity = slots, capacity
        slot = hash & (capacity - 1)
        while t.slots[slot]:
            slot = (slot + 1) & (capacity - 1)
    reserve(<void **>&t.keys, &t.room, t.count + 1, sizeof(key_t))
    copy = <uint8_t *>malloc(length if length else 1)
    if copy == NULL:
        no_memory()
    memcpy(copy, key, length)
    t.keys[t.count] = key_t(copy, length, hash)
    t.slots[slot] = t.count + 1
    t.count += 1
    return t.count - 1


cdef void table_free(table_t *t) noexcept nogil:
    cdef size_t e
    for e in range(t.count):
        free(t.keys[e].data)
    free(t.keys)
    free(t.slots)
    memset(t, 0, sizeof(table_t))


cdef int positions(plan_t *P, Py_ssize_t i) except -1 nogil:
    """Sites.positions at output i: the lift and position in steps of each located power, snapped to the lattice."""
    cdef int loc, m
    cdef double x, v, tol, lift
    cdef q_t on, at
    cdef bint seen, loose
    P.known[0] = q_add(q_of(P.first + i, 1), P.shift)
    good(P.known[0])
    P.nknown = 1
    for loc in range(P.nloc):
        P.pfar[loc] = P.isfar[loc * P.nout + i]
        P.pdist[loc] = P.psent[loc] = 0
        x = (P.tau[loc * P.nout + i] - P.t0) / P.h
        tol = P.window[loc * P.nout + i]
        v = x * P.lattice
        lift = fabs(P.tau_im[loc * P.nout + i]) / P.h
        loose = P.pfar[loc] and not (P.called[loc] and P.sigma_im[loc * P.nout + i] != 0)
        if not isfinite(v) or not isfinite(lift):
            if loose:  # no position, and none that the others snap to
                continue
            fail(b"a far point")
        if fabs(v) >= 4611686018427387904.0:
            fail(b"a number past int64")
        on = q_of(<int64_t>nearbyint(v), P.lattice)
        if P.sigma_im[loc * P.nout + i] == 0 and P.sigma[loc * P.nout + i] == P.y[i]:
            at = P.known[0]  # at y: a lattice point would move it off the range ends there
        elif fabs(x - q_to_double(on)) <= tol:
            at = on
        else:
            seen = False
            for m in range(P.nknown):
                if fabs(x - q_to_double(P.known[m])) <= tol:
                    at, seen = P.known[m], True
                    break
            if not seen:  # Fraction(x), which the core holds where it fits int64
                at = q_of_double(x)
                if not q_valid(at):
                    fail(b"a point off the lattice")
        seen = False
        for m in range(P.nknown):
            if q_eq(P.known[m], at):
                seen = True
                break
        if not seen:
            P.known[P.nknown] = at
            P.nknown += 1
        P.pos[loc] = at
        P.plift[loc] = lift
        P.pdist[loc] = P.pfar[loc] != 0 and lift != 0 and (P.sigma_im[loc * P.nout + i] != 0 or P.pairable[loc] != 0)
        P.psent[loc] = lift != 0 and P.sigma_im[loc * P.nout + i] == 0
        if P.pfar[loc] and not loose and not P.pdist[loc]:
            fail(b"a far point")  # u takes a called far point at its real sigma
    return 0


cdef void add_left(plan_t *P, int64_t j) noexcept nogil:
    """j into the sorted left-out nodes of the output."""
    cdef int m = P.nleft
    cdef int s
    for s in range(P.nleft):
        if P.left[s] == j:
            return
    while m > 0 and P.left[m - 1] > j:
        P.left[m] = P.left[m - 1]
        m -= 1
    P.left[m] = j
    P.nleft += 1


cdef bint pinned(plan_t *P, q_t s, q_t q) noexcept nogil:
    cdef size_t m
    for m in range(P.npinned):
        if q_eq(P.pinned[2 * m], s) and q_eq(P.pinned[2 * m + 1], q):
            return True
    return False


cdef int pin(plan_t *P, q_t s, q_t q) except -1 nogil:
    """Adds the pair (s, q) to the pinned ones; returns 1 where it was not pinned yet."""
    if pinned(P, s, q):
        return 0
    reserve(<void **>&P.pinned, &P.cpinned, 2 * P.npinned + 2, sizeof(q_t))
    P.pinned[2 * P.npinned] = s
    P.pinned[2 * P.npinned + 1] = q
    P.npinned += 1
    return 1


cdef int pin_conflicts(plan_t *P) except -1 nogil:
    """Sites.split without the spoiled pairs: pins the pairs that one term keeps and another leaves, and counts them."""
    cdef size_t a, b
    cdef int count = 0
    for a in range(P.nkeeps):
        if not P.keeps[a].kept:
            continue
        for b in range(P.nkeeps):
            if not P.keeps[b].kept and q_eq(P.keeps[a].s, P.keeps[b].s) and q_eq(P.keeps[a].q, P.keeps[b].q):
                count += pin(P, P.keeps[a].s, P.keeps[a].q)
                break
    return count


cdef int grouped(plan_t *P, int t) except -1 nogil:
    """grouped(): the declared factors of term t by position and lift as the places of the term, the real ones first,
    and Sites.remote: the distant ones into P.dpl."""
    cdef int d, g, part, start, groups = 0
    cdef q_t x
    cdef double lift
    P.ngroups = P.nhosts = P.nfarl = 0
    for d in range(P.term_decl[t], P.term_decl[t + 1]):
        if P.pfar[P.decl_loc[d]] and not P.pdist[P.decl_loc[d]]:
            P.farl[P.nfarl] = d
            P.nfarl += 1
    for part in range(3):  # each part in the order of Python's groups, then the distant points
        start = P.ngroups
        for d in range(P.term_decl[t], P.term_decl[t + 1]):
            if P.pfar[P.decl_loc[d]] != (part == 2) or (part == 2 and not P.pdist[P.decl_loc[d]]):
                continue
            x, lift = P.pos[P.decl_loc[d]], P.plift[P.decl_loc[d]]
            if part < 2 and (lift != 0) != (part == 1):
                continue
            for g in range(start, P.ngroups + 1):
                if g == P.ngroups or (q_eq(P.pl[g].x, x) and P.pl[g].lift == lift):
                    break
            if g == P.ngroups:
                P.pl[g] = place_t(x, q_of(0, 1), False, 0, KERNEL, P.decl_loc[d], q_of(0, 1), False, 0, False,
                                  q_of(0, 1), lift, -1, 0, P.psent[P.decl_loc[d]] != 0, NOSHAPE)
                P.ngroups += 1
            P.pl[g].alpha = q_add(P.pl[g].alpha, P.decl_alpha[d])
            good(P.pl[g].alpha)
            P.pl[g].odd = P.pl[g].odd != P.decl_odd[d]
            add_logs(&P.pl[g].logs, P.decl_logs[d])
            if P.decl_kern[d]:
                P.pl[g].kern = True
                P.pl[g].kalpha = q_add(P.pl[g].kalpha, P.decl_alpha[d])
                good(P.pl[g].kalpha)
            else:
                P.pl[g].dalpha = q_add(P.pl[g].dalpha, P.decl_alpha[d])
                good(P.pl[g].dalpha)
                P.pl[g].dodd = P.pl[g].dodd != P.decl_odd[d]
                P.pl[g].dlogs += P.decl_logs[d]
        if part == 0:
            P.nreal = P.ngroups
        elif part == 1:
            groups = P.ngroups
    for g in range(P.ngroups):
        if P.pl[g].sent:  # product(sent=True): the exponents at tau and at its conjugate
            P.pl[g].alpha = q_add(P.pl[g].alpha, P.pl[g].alpha)
            P.pl[g].dalpha = q_add(P.pl[g].dalpha, P.pl[g].dalpha)
            P.pl[g].kalpha = q_add(P.pl[g].kalpha, P.pl[g].kalpha)
            good(P.pl[g].alpha)
            good(P.pl[g].dalpha)
            good(P.pl[g].kalpha)
        P.pl[g].alpha, P.pl[g].dalpha = q_tied(P.pl[g].alpha), q_tied(P.pl[g].dalpha)
        P.pl[g].kalpha = q_tied(P.pl[g].kalpha)
        good(kernel_part(P.pl[g]).alpha)
        if P.pl[g].lift and (P.pl[g].odd or P.pl[g].dodd):  # Factor raises for an odd factor off the axis
            fail(b"a complex point")
        if P.pl[g].sent:
            P.pl[g].fshape = shape_of(P, P.pl[g])
        elif axial(P, P.pl[g]):  # W holds every root of phi(t) = r within end reach (M9e)
            P.pl[g].fshape = axis_shape(P, P.pl[g])
        if trivial(P.pl[g]):
            P.pl[g].rank = END
        elif P.pl[g].lift:
            P.pl[g].rank = KERNEL if P.pl[g].kern else DATA
        elif P.pl[g].kern:
            P.pl[g].rank = KINK if bends(kernel_part(P.pl[g])) else KERNEL
        else:
            P.pl[g].rank = KINK if is_kink(P, P.pl[g].x) else DATA
    P.ndist = P.ngroups - groups
    memcpy(P.dpl, P.pl + groups, P.ndist * sizeof(place_t))
    P.ngroups = groups
    return 0


cdef inline bint axial(plan_t *P, place_t q) noexcept nogil:
    """Sites.place: a real place of kernel factors without data ones or a family below the axis limit takes an axis
    shape."""
    cdef int m
    if q.lift != 0 or q.loc < 0 or not q.kern or q.dalpha.n != 0 or q.dodd or q.dlogs != 0:
        return False
    for m in range(P.nfam):
        if q_eq(P.fam[m].at, q.x):
            return False
    return P.tau[q.loc * P.nout + P.now] < P.axis_limit


cdef bint is_kink(plan_t *P, q_t x) noexcept nogil:
    cdef int m
    for m in range(P.nkinks):
        if q_eq(P.kinks[m], x):
            return True
    return False


cdef int find_kinks(plan_t *P) except -1 nogil:
    """The kinks of Sites.output: where the kernel factors of a term are kinked, as kinked(*kernel_power(group))."""
    cdef int t, g
    cdef place_t q
    P.nkinks = 0
    for t in range(P.nterms):
        grouped(P, t)
        for g in range(P.nreal):
            q = P.pl[g]
            q.alpha, q.logs = q.kalpha, q.logs - q.dlogs
            if P.pl[g].kern and bends(q) and not is_kink(P, q.x):
                P.kinks[P.nkinks] = q.x
                P.nkinks += 1
    return 0


cdef int output(plan_t *P, Py_ssize_t i) except -1 nogil:
    """Sites.output: the sites of output i, kept in their groups, and the nodes that T leaves out for it."""
    cdef int loc, m, conflicts, c, t, d
    cdef q_t x, x_y, lo, hi
    cdef size_t mark, s
    cdef bint data
    cdef fac_t f
    positions(P, i)
    x_y = P.known[0]
    P.nfam, P.nown = 0, 0
    for m in range(P.nmix):  # Sites.unread and Sites.families
        loc = P.mix_loc[m]
        if P.pfar[loc]:
            continue
        x = P.pos[loc]
        if P.plift[loc]:
            fail(b"a complex point")
        if x.d == 1 and 0 <= x.n < P.n and (P.mix_unread[m] or P.sigma[loc * P.nout + i] != P.sampled[x.n]):
            if not P.mix_own[m]:
                P.r.voids[x.n] = 1
            elif not blocked(P, x.n):
                P.own_nodes[P.nown] = x.n
                P.nown += 1
        f = fac_t(P.mix_alpha[m], x, False, P.mix_logs[m], 0.0, NOSHAPE)
        c = P.nfam
        while c > 0 and q_cmp(P.fam[c - 1].at, x) > 0:
            P.fam[c] = P.fam[c - 1]
            c -= 1
        P.fam[c] = f
        P.nfam += 1
    P.nleft = 0
    if P.start.d == 1:
        add_left(P, P.start.n)
    add_left(P, P.n - 1)
    for loc in range(P.nloc):
        x = P.pos[loc]
        if x.d == 1 and 0 <= x.n < P.n and P.plift[loc] == 0 and not P.pfar[loc]:
            add_left(P, x.n)
    for t in range(P.nterms):  # a pair in the range takes the node at its anchor as its site
        term_range(P, t, x_y, &lo, &hi)
        for d in range(P.term_decl[t], P.term_decl[t + 1]):
            if P.pfar[P.decl_loc[d]]:
                continue
            if P.plift[P.decl_loc[d]] and q_cmp(lo, hi) < 0 and within(P.pos[P.decl_loc[d]], lo, hi):
                add_left(P, anchor(P.pos[P.decl_loc[d]], lo, hi))
    if x_y.d == 1 and x_y.n < P.n and P.partial:
        add_left(P, x_y.n)
    if not P.limit[i]:  # T's row is 0 at a limit output, and C's the limit row
        P.npinned = P.nkinks = 0
        mark = P.r.nplain
        data = P.has_data and P.nterms > 1
        if data:  # the data points that a range end keeps in one term
            find_kinks(P)
            P.dry = True
            terms(P, i, mark)
            P.dry = False
            pin_conflicts(P)
        while True:  # a site keeps the points within its stencil, and a data point it keeps in one term in all
            terms(P, i, mark)
            conflicts = pin_conflicts(P) if data else 0
            if P.nspoiled == 0 and conflicts == 0:
                break
            for s in range(P.nspoiled):
                pin(P, P.spoiled[2 * s], P.spoiled[2 * s + 1])
        if P.whole:
            merge_sites(P, i)
        keep(P, i)
    reserve(<void **>&P.r.left, &P.r.cleft, 2 * (P.r.nleft + P.nleft), sizeof(int64_t))
    for m in range(P.nleft):
        P.r.left[2 * P.r.nleft] = i
        P.r.left[2 * P.r.nleft + 1] = P.left[m]
        P.r.nleft += 1
    return 0


cdef int terms(plan_t *P, Py_ssize_t i, size_t mark) except -1 nogil:
    """One pass of Sites.output over the terms: their sites, plain nodes, spoiled pairs and keeps."""
    cdef int t
    P.nfound = P.nfacs = P.nearls = P.nhelds = P.nlooses = P.noffs = P.nidx = 0
    P.r.nplain = mark
    P.nspoiled = P.nkeeps = 0
    for t in range(P.nterms):
        grouped(P, t)
        P.t, P.support, P.spoil_mark, P.keep_mark = t, P.term_support[t], P.nspoiled, P.nkeeps
        term(P, i)
    return 0


cdef object q_fraction(q_t a):
    """a as a Fraction, through its str where it is big."""
    cdef bytes text
    if a.d:
        return Fraction(a.n, a.d)
    text = PyBytes_FromStringAndSize(NULL, q_strlen(a))
    text = text[:q_str(a, text)]
    if not text:
        fail(b"a number past int64")
    return Fraction(text.decode())


cdef bint vanishes(plan_t *P, Py_ssize_t i, q_t lo, q_t hi) except -1 with gil:
    """Sites.vanishes, in Python: whether the coefficient is zero on the range at output i."""
    return bool((<object>P.sites).vanishes(i, P.t, (q_fraction(lo), q_fraction(hi))))


cdef inline void term_range(plan_t *P, int t, q_t x_y, q_t *lo, q_t *hi) noexcept nogil:
    """Sites.span: the range of term t at y."""
    lo[0], hi[0] = P.start, q_of(P.n - 1, 1)
    if P.term_support[t] == ABOVE and q_cmp(x_y, lo[0]) > 0:
        lo[0] = x_y
    elif P.term_support[t] == BELOW and q_cmp(x_y, hi[0]) < 0:
        hi[0] = x_y


cdef int64_t anchor(q_t x, q_t lo, q_t hi) except? -1 nogil:
    """trapezoid.anchor: the node nearest x in the range from lo to hi."""
    cdef q_t below = q_sub(x, q_of(1, 2))
    good(below)
    return min(max(q_ceil(below), q_ceil(lo)), q_floor(hi))


cdef int host(plan_t *P, q_t lo, q_t hi) except -1 nogil:
    """Sites.term: each pair within the range joins the place at its anchor, a real one or a new one after the
    groups."""
    cdef int g, m, h
    cdef q_t j
    P.nhosts = 0
    for g in range(P.nreal, P.ngroups):
        P.pl[g].host = -1
        if trivial(P.pl[g]) or not within(P.pl[g].x, lo, hi):
            continue
        j = q_of(anchor(P.pl[g].x, lo, hi), 1)
        if not within(j, lo, hi):
            fail(b"a complex point")
        h = -1
        for m in range(P.nreal):
            if q_eq(P.pl[m].x, j):
                h = m
        for m in range(P.ngroups, P.ngroups + P.nhosts):
            if q_eq(P.pl[m].x, j):
                h = m
        if h < 0:
            h = P.ngroups + P.nhosts
            P.pl[h] = place_t(j, q_of(0, 1), False, 0, END, -1, q_of(0, 1), False, 0, False, q_of(0, 1), 0.0, -1, 0,
                              False, NOSHAPE)
            P.nhosts += 1
        P.pl[h].rank = min(P.pl[h].rank, P.pl[g].rank)
        P.pl[h].npairs += 1
        P.pl[g].host = h
    return 0


cdef int term(plan_t *P, Py_ssize_t i) except -1 nogil:
    """Sites.term: the plain rule on the left-out nodes, and the sites of the term at output i."""
    cdef q_t zero = q_of(0, 1), lo, hi, j, x, alpha
    cdef int g, m
    cdef bint place, odd
    term_range(P, P.t, P.known[0], &lo, &hi)
    if q_cmp(lo, hi) >= 0:
        return 0
    for g in range(P.nreal + P.nfam):  # skips(): each place, and each family merged into the factor at its point
        if g < P.nreal:
            x, alpha, odd = P.pl[g].x, P.pl[g].alpha, P.pl[g].odd
        else:
            x, alpha, odd = P.fam[g - P.nreal].at, zero, False
            for m in range(P.nreal):
                if q_eq(P.pl[m].x, x):
                    alpha, odd = P.pl[m].alpha, P.pl[m].odd
            alpha = q_tied(q_add(alpha, P.fam[g - P.nreal].alpha))
            good(alpha)
        if within(x, lo, hi) and not converges(alpha, odd, sides(x, lo, hi)):
            if vanishes(P, i, lo, hi):
                return 0
            fail(b"a plan the Python planner rejects")
    host(P, lo, hi)
    for m in range(P.nleft):
        j = q_of(P.left[m], 1)
        place = blocked(P, P.left[m])  # a blocked node, or the node of a family, whose absorber takes its weight
        for g in range(P.nreal):
            if q_eq(P.pl[g].x, j):
                place = True
        for g in range(P.ngroups, P.ngroups + P.nhosts):
            if q_eq(P.pl[g].x, j):
                place = True
        for g in range(P.nfam if P.k else 0):  # order 0 has no absorbers
            if q_eq(P.fam[g].at, j):
                place = True
        if place or q_cmp(j, lo) < 0 or q_cmp(j, hi) > 0 or (P.k and (q_eq(j, lo) or q_eq(j, hi))):
            continue
        reserve(<void **>&P.r.plain, &P.r.cplain, 4 * (P.r.nplain + 1), sizeof(double))
        P.r.plain[4 * P.r.nplain] = i
        P.r.plain[4 * P.r.nplain + 1] = P.left[m]
        P.r.plain[4 * P.r.nplain + 2] = P.t
        P.r.plain[4 * P.r.nplain + 3] = 0.5 if q_eq(j, lo) or q_eq(j, hi) else 1.0
        P.r.nplain += 1
    P.lo, P.hi = lo, hi
    return correct(P, i) if P.k else 0


cdef int correct(plan_t *P, Py_ssize_t i) except -1 nogil:
    """Sites.correct: the places in and out of the range, the guards, and the sites with their restart."""
    cdef int g, e, m, side
    cdef bint seen
    cdef q_t ends[2]
    cdef size_t found, facs, earls, helds, looses, offs, idx
    P.npl = P.ngroups + P.nhosts
    P.ninner = P.nouter = 0
    for g in range(P.npl):  # the real places within the range, then the new hosts
        if (g < P.nreal and within(P.pl[g].x, P.lo, P.hi)) or g >= P.ngroups:
            P.inner[P.ninner] = g
            P.ninner += 1
    ends[0], ends[1] = P.lo, P.hi
    for e in range(2):
        seen = False
        for g in range(P.npl):
            if (g < P.nreal or g >= P.ngroups) and q_eq(P.pl[g].x, ends[e]):
                seen = True
        if not seen:
            P.pl[P.npl] = place_t(ends[e], q_of(0, 1), False, 0, END, -1, q_of(0, 1), False, 0, False, q_of(0, 1), 0.0,
                                  -1, 0, False, NOSHAPE)
            P.inner[P.ninner] = P.npl
            P.ninner += 1
            P.npl += 1
    for m in range(P.ndist):  # the distant places after the range ends
        P.pl[P.npl] = P.dpl[m]
        P.dist[m] = P.npl
        P.npl += 1
    for g in range(P.ngroups):  # the real places beyond the range, then the pairs beyond it
        if (P.pl[g].host < 0 if g >= P.nreal else not within(P.pl[g].x, P.lo, P.hi)) and not trivial(P.pl[g]):
            P.outer[P.nouter] = g
            P.nouter += 1
    P.guard_lo = P.guard_hi = False
    for m in range(P.nouter):  # an affine grid leaves linear kinks to u
        if not (P.affine and linear(P.pl[P.outer[m]])):
            if q_cmp(P.pl[P.outer[m]].x, P.lo) < 0:
                P.guard_lo = True
            else:
                P.guard_hi = True
    P.avoid_a, P.avoid_b = P.n, 0
    for m in range(P.nfam):
        if not (q_cmp(P.lo, P.fam[m].at) < 0 and q_cmp(P.fam[m].at, P.hi) < 0):
            far_side(P, P.fam[m].at, &P.avoid_a, &P.avoid_b)
    if P.dry:  # only the points that each site keeps
        return kept(P)
    found, facs, earls, helds, looses, offs, idx = P.nfound, P.nfacs, P.nearls, P.nhelds, P.nlooses, P.noffs, P.nidx
    while True:  # a kink within a stencil makes the range end beyond it a guard, and the sites start over
        side = layout(P, i)
        if side == 0:
            break
        P.nfound, P.nfacs, P.nearls, P.nhelds, P.nlooses, P.noffs, P.nidx = found, facs, earls, helds, looses, offs, idx
        if side == 1:
            P.guard_lo = True
        else:
            P.guard_hi = True
    P.avoid_a, P.avoid_b = P.n, 0
    if P.nfam:  # no carry: the absorbers of the extra families come after the usual sites (spec 9.4)
        return absorbers(P, i, found)
    return carry(P, found)


cdef bint sorts_before(plan_t *P, place_t a, place_t b) noexcept nogil:
    """The order of kept(): guards first, of two the one off the grid ends, then by rank and position."""
    cdef bint ga = isguard(P, a.x), gb = isguard(P, b.x), ea, eb
    if ga != gb:
        return ga
    ea = ga and (q_eq(a.x, P.start) or (a.x.d == 1 and a.x.n == P.n - 1))
    eb = gb and (q_eq(b.x, P.start) or (b.x.d == 1 and b.x.n == P.n - 1))
    if ea != eb:
        return eb
    if a.rank != b.rank:
        return a.rank < b.rank
    return q_cmp(a.x, b.x) < 0


cdef bint left_by_end(plan_t *P, place_t end, place_t q) noexcept nogil:
    """Sites.left_by_end: a leavable place past real reach, and a member of a split kernel past its reach."""
    cdef bint leavable = (
        (q.rank == KERNEL or q.rank == DATA)
        and q.npairs == 0
        and q_cmp(q.alpha, q_of(-1, 1)) >= 0
        and q_cmp(q.alpha, q_of(1, 2)) <= 0
        and q.logs <= 2
    )
    cdef q_t d = qabs(q_sub(q.x, end.x))
    if leavable and q_valid(P.reach) and q_cmp(d, P.reach) >= 0:
        return True
    return (
        P.split >= 0
        and q_cmp(d, q_of(P.split, 1)) >= 0
        and q.rank == KERNEL
        and q.dalpha.n == 0
        and not q.dodd
        and q.dlogs == 0
        and q.npairs == 0
        and q.lift == 0
    )


cdef int kept(plan_t *P) except -1 nogil:
    """Sites.kept and out_of_reach: the places in the order of their sites, the earlier ones each leaves in u, and the
    keeps of the term where data points meet several terms."""
    cdef int n, m, c, j, t, size = P.size, ni = P.ninner
    cdef bint changed, hit, undo, keep, back
    cdef place_t s, q
    for n in range(ni):
        P.ordered[n] = P.inner[n]
    for n in range(1, ni):
        t = P.ordered[n]
        m = n
        while m > 0 and sorts_before(P, P.pl[t], P.pl[P.ordered[m - 1]]):
            P.ordered[m] = P.ordered[m - 1]
            m -= 1
        P.ordered[m] = t
    for n in range(ni):
        q = P.pl[P.ordered[n]]
        P.earlier[n] = not trivial(q) or isguard(P, q.x)
    memset(P.gone, 0, <size_t>ni * size)
    for n in range(ni):
        s = P.pl[P.ordered[n]]
        if s.rank != END or isguard(P, s.x) or s.npairs:
            continue
        for m in range(n):
            q = P.pl[P.ordered[m]]
            if P.earlier[m] and not isguard(P, q.x) and left_by_end(P, s, q) and not pinned(P, s.x, q.x):
                P.gone[n * size + m] = 1
    changed = True
    while changed:  # a site that keeps an earlier one keeps what that one keeps, and that one what the site keeps
        changed = False
        for n in range(ni):
            for m in range(n):
                if not P.earlier[m] or P.gone[n * size + m]:
                    continue
                hit = undo = False
                for c in range(m):
                    if P.earlier[c] and not P.gone[m * size + c] and P.gone[n * size + c]:
                        hit = True
                    if P.gone[m * size + c] and not P.gone[n * size + c]:
                        undo = True
                if not (hit or undo):
                    continue
                for c in range(m):
                    keep = P.earlier[c] and not P.gone[m * size + c]
                    back = P.gone[m * size + c] and not P.gone[n * size + c]
                    if keep:
                        P.gone[n * size + c] = 0
                    if back:
                        P.gone[m * size + c] = 0
                changed = True
    if not (P.has_data and P.nterms > 1):
        return 0
    P.nkeeps = P.keep_mark
    for n in range(ni):  # the data points that the data points and range ends keep, by position
        s = P.pl[P.ordered[n]]
        if s.rank != DATA and s.rank != END:
            continue
        for m in range(n):
            q = P.pl[P.ordered[m]]
            if q.rank == DATA:
                reserve(<void **>&P.keeps, &P.ckeeps, P.nkeeps + 1, sizeof(keep_t))
                P.keeps[P.nkeeps] = keep_t(s.x, q.x, not P.gone[n * size + m])
                P.nkeeps += 1
    return 0


cdef int around(plan_t *P, place_t place, int nbad, int64_t *base, int size) except -2 nogil:
    """Sites.around: the node at or right of the site, and size free nodes around it as sorted offsets in P.nodes;
    -1 where no free node is left."""
    cdef int k = size, m, s, nsnap = 0, count = k
    cdef int64_t first, j, c, low, high, spare, t
    cdef bint right
    base[0] = q_ceil(place.x)
    if P.n < k:
        fail(b"a plan the Python planner rejects")
    first = min(max(base[0] - (k - 1) // 2, 0), P.n - k)
    for m in range(k):
        P.nodes[m] = first + m
        if bad_node(P, nbad, first + m):
            P.snap[nsnap] = first + m
            nsnap += 1
    for s in range(nsnap):
        j = P.snap[s]
        for m in range(count):
            if P.nodes[m] == j:
                break
        count -= 1
        while m < count:
            P.nodes[m] = P.nodes[m + 1]
            m += 1
        low = high = j
        for m in range(count):
            low, high = min(low, P.nodes[m]) if m else P.nodes[m], max(high, P.nodes[m]) if m else P.nodes[m]
        right = q_cmp(q_of(j, 1), place.x) > 0
        spare = -1
        for t in range(2):
            if right != (t == 1):
                c = low - 1
                while c >= 0 and spare < 0:
                    if not bad_node(P, nbad, c):
                        spare = c
                    c -= 1
            else:
                c = high + 1
                while c < P.n and spare < 0:
                    if not bad_node(P, nbad, c):
                        spare = c
                    c += 1
        if spare < 0:
            return -1
        P.nodes[count] = spare
        count += 1
    for m in range(1, k):
        t = P.nodes[m]
        s = m
        while s > 0 and P.nodes[s - 1] > t:
            P.nodes[s] = P.nodes[s - 1]
            s -= 1
        P.nodes[s] = t
    for m in range(k):
        P.nodes[m] -= base[0]
    P.nnodes = k
    return 0


cdef int stencil(plan_t *P, place_t place, int nbad, int64_t *base) except -1 nogil:
    """Sites.stencil: off the nodes of avoid where it can, and k + EXTRA nodes on a blocked node where they fit."""
    cdef int64_t node = q_ceil(place.x)
    cdef bint on_blocked = place.x.d == 1 and blocked(P, node)
    cdef int t
    for t in range(0 if P.avoid_a < P.n or P.avoid_b > 0 else 1, 2):
        P.avoiding = t == 0
        if on_blocked and around(P, place, nbad, base, min(P.k + C_EXTRA, C_COUNT - 1)) == 0:
            break
        if around(P, place, nbad, base, P.k) == 0:
            break
    else:
        fail(b"a plan the Python planner rejects")
    P.avoiding = False
    return 0


cdef int singular_nodes(plan_t *P, const int *places, int count, int nbad) noexcept nogil:
    """trapezoid.singular: the nodes on places where a factor is infinite, added to P.bad from nbad on."""
    cdef int m
    cdef place_t q
    for m in range(count):
        q = P.pl[places[m]]
        if q.x.d == 1 and singular(q):
            P.bad[nbad] = q.x.n
            nbad += 1
    return nbad


cdef int end_held(plan_t *P, int p, int on, int nearl, int nbeyond, int nlater, int nnear) except -1 nogil:
    """Sites.end_held: the outside points that a range end other than a guard holds and the distant points near it,
    into P.held."""
    cdef place_t place = P.pl[p], q
    cdef span_t a = summed(on)
    cdef int m, e, h, nplain = 0, nbad = 0, nheld = 0
    cdef bint plain = True
    cdef int64_t base
    cdef size_t j
    for e in range(nearl):
        if not trivial(P.pl[P.done[P.earl[e]].place]):
            plain = False
    for m in range(P.nouter):
        q = P.pl[P.outer[m]]
        if plain and not inside(a, q_sub(q.x, place.x)):
            P.plain[nplain] = P.outer[m]
            nplain += 1
        elif singular(q) and q.x.d == 1:
            P.bad[nbad] = q.x.n
            nbad += 1
    nbad = singular_nodes(P, P.later, nlater, nbad)
    stencil(P, place, nbad, &base)
    for m in range(nplain):
        P.held[nheld] = P.plain[m]
        nheld += 1
    for m in range(nbeyond):
        q = P.pl[P.beyond[m]]
        if has(P.plain, nplain, P.beyond[m]):
            continue
        if (
            spoils(q, base + P.nodes[0], base + P.nodes[P.nnodes - 1])
            or (not P.affine and bends(q) and fabs(q_to_double(q_sub(q.x, place.x))) * P.h < C_KINK_REACH)
            or steep(P, q, place)
        ):  # on a mapped grid, a kink within KINK_REACH bends u
            P.held[nheld] = P.beyond[m]
            nheld += 1
    memcpy(P.held + nheld, P.near, nnear * sizeof(int))
    nheld += nnear
    for m in range(nheld):  # a later problem holds what its earlier sites hold
        if nearl and first_side(on) * qsign(q_sub(P.pl[P.held[m]].x, place.x)) < 0:
            for e in range(nearl):
                for j in range(P.done[P.earl[e]].nheld):
                    h = P.idx[P.done[P.earl[e]].held + j]
                    if not has(P.held, nheld, h):
                        P.held[nheld] = h
                        nheld += 1
            break
    return nheld


cdef int merge(plan_t *P, size_t count, size_t *start) except -1 nogil:
    """problem.merge of P.fsrc[:count], appended to P.facs at start: returns how many it keeps."""
    cdef size_t j, g, ngrp = 0, kept = 0
    cdef fac_t f
    reserve(<void **>&P.fgrp, &P.cfgrp, count + 1, sizeof(fac_t))
    reserve(<void **>&P.facs, &P.cfacs, P.nfacs + count + 1, sizeof(fac_t))
    start[0] = P.nfacs
    if count <= 1:
        for j in range(count):
            if not ftrivial(P.fsrc[j]):
                P.facs[P.nfacs] = P.fsrc[j]
                P.nfacs += 1
                kept += 1
        return kept
    for j in range(count):
        f = P.fsrc[j]
        for g in range(ngrp + 1):
            if g == ngrp or (q_eq(P.fgrp[g].at, f.at) and P.fgrp[g].lift == f.lift):
                break
        if g == ngrp:
            P.fgrp[ngrp] = f
            ngrp += 1
        else:
            if not same_shape(P.fgrp[g].fshape, f.fshape) and not ftrivial(f):  # joined_shape
                if not ftrivial(P.fgrp[g]):
                    fail(b"a plan the Python planner rejects")
                P.fgrp[g].fshape = f.fshape
            P.fgrp[g].alpha = q_tied(q_add(P.fgrp[g].alpha, f.alpha))
            good(P.fgrp[g].alpha)
            P.fgrp[g].odd = P.fgrp[g].odd != f.odd
            add_logs(&P.fgrp[g].logs, f.logs)
    for j in range(1, ngrp):
        f = P.fgrp[j]
        g = j
        while g > 0 and (
            q_cmp(P.fgrp[g - 1].at, f.at) > 0 or (q_eq(P.fgrp[g - 1].at, f.at) and P.fgrp[g - 1].lift > f.lift)
        ):
            P.fgrp[g] = P.fgrp[g - 1]
            g -= 1
        P.fgrp[g] = f
    for g in range(ngrp):
        if not ftrivial(P.fgrp[g]):
            P.facs[P.nfacs] = P.fgrp[g]
            P.nfacs += 1
            kept += 1
    return kept


cdef int log_one(fac_t f, int64_t *sets, fac_t *out, int *count) except -1 nogil:
    """A factor of Problem.logged into out where it has logs, and its sets into sets."""
    if f.logs == 0:
        return 0
    sets[0] *= f.logs + 1
    if sets[0] > C_MAX_LOG_SETS or count[0] == LOGGED:
        fail(b"sets past MAX_LOG_SETS")
    out[count[0]] = f
    count[0] += 1
    return 0


cdef int64_t logged(plan_t *P, site_t *s, fac_t *out, int *count) except -1 nogil:
    """Problem.logged of the site into out, and check_sets: the product of their logs + 1, at most MAX_LOG_SETS."""
    cdef int64_t sets = 1
    cdef size_t j, e
    cdef earl_t *a
    count[0] = 0
    if s.kind == BOUNDARY:
        for j in range(s.nproduct):
            log_one(P.facs[s.product + j], &sets, out, count)
        return sets
    log_one(s.own, &sets, out, count)
    for e in range(s.nearlier):
        log_one(P.earls[s.earlier + e].factor, &sets, out, count)
    for j in range(s.noutside):
        log_one(P.facs[s.outside + j], &sets, out, count)
    for j in range(s.nlifted):
        log_one(P.facs[s.lifted + j], &sets, out, count)
    for e in range(s.nearlier):
        a = &P.earls[s.earlier + e]
        for j in range(a.nlifted):
            log_one(P.facs[a.lifted + j], &sets, out, count)
    return sets


cdef inline fac_t moved(place_t q, q_t x, bint cut) noexcept nogil:
    """The factor of q in steps from x; a cut kink keeps only its data factors."""
    cdef q_t at = q_sub(q.x, x)
    if cut:  # the data part takes the shape unless trivial or odd
        return fac_t(q.dalpha, at, q.dodd, q.dlogs, q.lift,
                     q.fshape if (q.dalpha.n != 0 or q.dlogs != 0) and not q.dodd else NOSHAPE)
    return fac_t(q.alpha, at, q.odd, q.logs, q.lift, q.fshape)


cdef inline loose_t loose(plan_t *P, place_t q, Py_ssize_t i) noexcept nogil:
    """The power of q in u: at sigma, which is complex for a pair; Place.power halves a sent place's exponent."""
    cdef double sigma = P.sigma[q.loc * P.nout + i] if q.loc >= 0 else 0.0
    cdef double im = P.sigma_im[q.loc * P.nout + i] if q.loc >= 0 and q.lift else 0.0
    cdef double alpha = q_to_double(q.alpha) / 2 if q.sent else q_to_double(q.alpha)
    return loose_t(alpha, q.odd, sigma, q.logs, im, q.lift != 0, 0)


cdef inline loose_t far_loose(plan_t *P, int d, Py_ssize_t i) noexcept nogil:
    """The declared factor d in u, far at output i: at its own point, complex for a pair, as Site.loose and Site.data
    take it."""
    cdef int loc = P.decl_loc[d]
    cdef int key = loc + 1 if P.called[loc] else 0
    cdef double alpha = q_to_double(P.decl_alpha[d])
    cdef double im = P.sigma_im[loc * P.nout + i] if key == 0 else 0.0
    return loose_t(alpha, P.decl_odd[d], P.sigma[loc * P.nout + i], P.decl_logs[d], im, im != 0, key)


cdef int pairs_of(plan_t *P, int c, q_t x, size_t *start) except -1 nogil:
    """The pairs that the place c hosts, in steps from x and merged as check_lifted merges them, into P.facs."""
    cdef int g
    cdef size_t count = 0
    reserve(<void **>&P.fsrc, &P.cfsrc, P.ngroups + 1, sizeof(fac_t))
    for g in range(P.nreal, P.ngroups):
        if P.pl[g].host == c:
            P.fsrc[count] = moved(P.pl[g], x, False)
            good(P.fsrc[count].at)
            count += 1
    return merge(P, count, start)


cdef inline held_t held_of(plan_t *P, place_t q, fac_t f, Py_ssize_t i) noexcept nogil:
    """The held place q with its factor f in steps from the site."""
    return held_t(
        f.alpha,
        P.tau[q.loc * P.nout + i] if q.loc >= 0 else P.t0 + q_to_double(q.x) * P.h,
        q.x,
        f.odd,
        f.logs,
        q.dalpha,
        q.dodd,
        q.dlogs,
        q.rank,
        q_eq(f.alpha, q.dalpha) and f.odd == q.dodd and f.logs == q.dlogs,
        q.lift,
        P.tau_im[q.loc * P.nout + i] if q.loc >= 0 else 0.0,
        kind_of(q, q.fshape),
    )


cdef bint owns(plan_t *P, int p, int c, int nearl, int nheld) noexcept nogil:
    """Whether the site at p holds the place c: its place, an earlier or held place, or a pair of the first two."""
    cdef int e, h = P.pl[c].host if P.nreal <= c < P.ngroups else -1
    if c == p or h == p or has(P.held, nheld, c):
        return True
    for e in range(nearl):
        if P.done[P.earl[e]].place == c or P.done[P.earl[e]].place == h:
            return True
    return False


cdef int add_data(plan_t *P, Py_ssize_t i, int p, int c, int nearl, int nheld) except -1 nogil:
    """Site.data: the data part of the place c in u, where the site neither holds nor cuts it."""
    cdef place_t q = data_part(P.pl[c])
    if owns(P, p, c, nearl, nheld) or P.cut[c] or bare(q) or (q.lift and bare(P.pl[c])):
        return 0
    P.looses[P.nlooses] = loose(P, q, i)
    P.nlooses += 1
    return 0


cdef void far_data(plan_t *P, Py_ssize_t i) noexcept nogil:
    """The far data factors of the term after the other data parts of a site, which reserved room for them."""
    cdef int m
    for m in range(P.nfarl):
        if not P.decl_kern[P.farl[m]]:
            P.looses[P.nlooses] = far_loose(P, P.farl[m], i)
            P.nlooses += 1


cdef int build(plan_t *P, Py_ssize_t i, int p, int on, int nearl, int nheld, int nloose, int64_t base) except -1 nogil:
    """Problem and Site for the place p of layout(): the problem's checks, kind and products, and the site's points."""
    cdef place_t place = P.pl[p], q
    cdef site_t s
    cdef int e, m, c
    cdef size_t j, start, count
    cdef fac_t f, own
    cdef earl_t *a
    cdef span_t r
    cdef q_t minus
    cdef fac_t lg[LOGGED]
    cdef int nlg
    cdef bint alone
    memset(&s, 0, sizeof(site_t))
    s.term, s.place, s.base, s.on = P.t, p, base, on
    reserve(<void **>&P.offs, &P.coffs, P.noffs + P.nnodes, sizeof(int64_t))
    s.offsets, s.noffsets = P.noffs, P.nnodes
    for m in range(P.nnodes):
        P.offs[P.noffs] = P.nodes[m]
        P.noffs += 1
    minus = q_neg(place.x)
    s.theta = q_sub(minus, q_of(q_floor(minus), 1))
    reserve(<void **>&P.earls, &P.cearls, P.nearls + nearl + 1, sizeof(earl_t))
    s.earlier, s.nearlier = P.nearls, nearl
    for e in range(nearl):  # Earlier: its factor, sides and the outside points it holds, merged
        q = P.pl[P.done[P.earl[e]].place]
        f = moved(q, place.x, P.cut[P.done[P.earl[e]].place])
        good(f.at)
        if not converges(f.alpha, f.odd, P.done[P.earl[e]].on):
            fail(b"a plan the Python planner rejects")
        count = P.done[P.earl[e]].nheld
        reserve(<void **>&P.fsrc, &P.cfsrc, count + 1, sizeof(fac_t))
        for j in range(count):
            P.fsrc[j] = moved(P.pl[P.idx[P.done[P.earl[e]].held + j]], place.x, False)
        count = merge(P, count, &start)
        P.earls[P.nearls] = earl_t(
            P.done[P.earl[e]].place,
            f,
            P.done[P.earl[e]].on,
            start,
            count,
            P.found[P.done[P.earl[e]].site].offsets,
            P.found[P.done[P.earl[e]].site].noffsets,
            P.found[P.done[P.earl[e]].site].noffsets,
            -1,
            0,
            0,
            0,
            0,
            0,
            False,
            0,
            0,
        )
        P.earls[P.nearls].nlifted = pairs_of(P, P.done[P.earl[e]].place, place.x, &P.earls[P.nearls].lifted)
        P.nearls += 1
    reserve(<void **>&P.fsrc, &P.cfsrc, nheld + 1, sizeof(fac_t))
    for m in range(nheld):
        P.fsrc[m] = moved(P.pl[P.held[m]], place.x, P.cut[P.held[m]])
        good(P.fsrc[m].at)
    count = merge(P, nheld, &start)
    own = fac_t(place.alpha, q_of(0, 1), place.odd, place.logs, 0.0, place.fshape)
    c = 0
    for j in range(count):  # a factor at the site goes into its own
        f = P.facs[start + j]
        if f.at.n == 0 and f.lift == 0:
            if not same_shape(own.fshape, f.fshape) and not ftrivial(f):  # joined_shape
                if not ftrivial(own):
                    fail(b"a plan the Python planner rejects")
                own.fshape = f.fshape
            own.alpha = q_tied(q_add(own.alpha, f.alpha))
            good(own.alpha)
            own.odd = own.odd != f.odd
            add_logs(&own.logs, f.logs)
        else:
            P.facs[start + c] = f
            c += 1
    P.nfacs -= count - c
    s.own, s.outside, s.noutside = own, start, c
    s.nlifted = pairs_of(P, p, place.x, &s.lifted)
    f = own
    for e in range(nearl):
        a = &P.earls[s.earlier + e]
        if a.factor.at.n == 0:
            f.alpha = q_tied(q_add(f.alpha, a.factor.alpha))
            good(f.alpha)
            f.odd = f.odd != a.factor.odd
            add_logs(&f.logs, a.factor.logs)
    if not converges(f.alpha, f.odd, on):
        fail(b"a plan the Python planner rejects")
    r = summed(on)  # check_positions
    for e in range(nearl):
        a = &P.earls[s.earlier + e]
        if a.factor.at.n == 0:
            fail(b"a plan the Python planner rejects")
        for m in range(e + 1, nearl):
            if q_eq(P.earls[s.earlier + m].factor.at, a.factor.at):
                fail(b"a plan the Python planner rejects")
        if (a.on == UP and a.factor.at.n > 0) or (a.on == DOWN and a.factor.at.n < 0):
            fail(b"a plan the Python planner rejects")
        cut_at(&r, a.factor.at, a.on)
    for e in range(nearl):
        if not inside(r, P.earls[s.earlier + e].factor.at):
            fail(b"a plan the Python planner rejects")
    alone = s.noutside > 0
    for j in range(s.noutside):
        if inside(r, P.facs[s.outside + j].at) and P.facs[s.outside + j].lift == 0:
            fail(b"a plan the Python planner rejects")
        alone = alone and P.facs[s.outside + j].lift != 0
    s.kind = -1  # Problem.kind: outside points on the summed side, after earlier sites or of pairs alone
    if ftrivial(own) and on != BOTH and s.nlifted == 0 and (nearl or alone):
        s.kind = BOUNDARY
        for j in range(s.noutside):
            if first_side(on) * qsign(P.facs[s.outside + j].at) < 0:
                s.kind = -1
    if s.kind != BOUNDARY:
        s.kind = LATER if nearl else OUTSIDE if s.noutside or s.nlifted or own.fshape.kind else UNIVERSAL
    count = nearl + s.noutside
    for e in range(nearl):
        count += P.earls[s.earlier + e].nlifted
    reserve(<void **>&P.fsrc, &P.cfsrc, count + 1, sizeof(fac_t))
    count = 0
    for e in range(nearl):  # Problem.product: each earlier factor and its pairs, then the outside points
        a = &P.earls[s.earlier + e]
        P.fsrc[count] = a.factor
        count += 1
        for j in range(a.nlifted):
            P.fsrc[count] = P.facs[a.lifted + j]
            count += 1
    for j in range(s.noutside):
        P.fsrc[count] = P.facs[s.outside + j]
        count += 1
    s.nproduct = merge(P, count, &s.product)
    logged(P, &s, lg, &nlg)  # check_sets
    reserve(<void **>&P.helds, &P.chelds, P.nhelds + 1 + nearl + nheld + P.ngroups, sizeof(held_t))
    s.held = P.nhelds
    for m in range(1 + nearl + nheld):  # the site and the earlier places, each with its pairs, then the held ones
        c = p if m == 0 else P.done[P.earl[m - 1]].place if m <= nearl else P.held[m - 1 - nearl]
        q = P.pl[c]
        P.helds[P.nhelds] = held_of(P, q, moved(q, place.x, m and P.cut[c]), i)
        P.nhelds += 1
        for e in range(P.nreal, P.ngroups if m <= nearl else 0):
            if P.pl[e].host == c:
                P.helds[P.nhelds] = held_of(P, P.pl[e], moved(P.pl[e], place.x, False), i)
                P.nhelds += 1
    s.nheld = P.nhelds - s.held
    reserve(<void **>&P.looses, &P.clooses, P.nlooses + nloose + P.ngroups + P.nfarl + 1, sizeof(loose_t))
    s.loose = P.nlooses
    for m in range(nloose):  # a cut kink goes into u without its data factors and pairs
        c = P.loose[m]
        q = kernel_part(P.pl[c]) if P.cut[c] else P.pl[c]
        if not bare(q):
            P.looses[P.nlooses] = loose(P, q, i)
            P.nlooses += 1
        for e in range(P.nreal, 0 if P.cut[c] else P.ngroups):
            if P.pl[e].host == c:
                P.looses[P.nlooses] = loose(P, P.pl[e], i)
                P.nlooses += 1
    for m in range(P.nfarl):  # then the far points
        P.looses[P.nlooses] = far_loose(P, P.farl[m], i)
        P.nlooses += 1
    s.nloose = P.nlooses - s.loose
    s.data = P.nlooses
    if P.whole and P.has_data:
        reserve(<void **>&P.looses, &P.clooses, P.nlooses + P.ngroups + P.ndist + P.nfarl + 1, sizeof(loose_t))
        for c in range(P.ngroups + P.nhosts):  # Site.data: the real places and new hosts, each with its pairs
            if P.nreal <= c < P.ngroups:
                continue
            add_data(P, i, p, c, nearl, nheld)
            for e in range(P.nreal, P.ngroups):
                if P.pl[e].host == c:
                    add_data(P, i, p, e, nearl, nheld)
        for e in range(P.nreal, P.ngroups):  # then the pairs beyond the range
            if P.pl[e].host < 0:
                add_data(P, i, p, e, nearl, nheld)
        for m in range(P.ndist):  # then the distant places, trivial ones too
            c = P.dist[m]
            if not has(P.held, nheld, c) and not bare(data_part(P.pl[c])):
                P.looses[P.nlooses] = loose(P, data_part(P.pl[c]), i)
                P.nlooses += 1
        far_data(P, i)
    s.ndata = P.nlooses - s.data
    reserve(<void **>&P.found, &P.cfound, P.nfound + 1, sizeof(site_t))
    P.found[P.nfound] = s
    P.nfound += 1
    return 0


cdef inline bint taken_trivial(plan_t *P, int c) noexcept nogil:
    """Whether the place c that a site takes holds no factor, after the cut left it its data factors."""
    return trivial(data_part(P.pl[c]) if P.cut[c] else P.pl[c])


cdef int nearby(plan_t *P, place_t place, int on) except -1 nogil:
    """Sites.near: the distant places that a one-sided site holds, into P.near: within end reach, in the range or past
    the end, and steep ones."""
    cdef int m, count = 0
    cdef place_t q
    cdef q_t d, width = q_sub(P.hi, P.lo)
    if on == BOTH:
        return 0
    for m in range(P.ndist):
        q = P.pl[P.dist[m]]
        d = q_sub(q.x, place.x)
        good(d)
        if (
            q_cmp(d if first_side(on) == 1 else q_neg(d), width) <= 0
            and hypot(q_to_double(d), q.lift) < end_reach(P.k, P.eps)
        ) or steep(P, q, place):
            P.near[count] = P.dist[m]
            count += 1
    return count


cdef int layout(plan_t *P, Py_ssize_t i) except -1 nogil:
    """Sites.layout: the sites of the term in order, or 1 or 2 where the range end lo or hi must guard a kink."""
    cdef int number, m, d, p, ni, nlater, nleftl, nearl, nheld, nbeyond, nloose, nbad, nnear, e, h, on, size = P.size
    cdef place_t place, q
    cdef bint end, late
    cdef span_t a
    cdef int64_t base
    cdef size_t s
    kept(P)
    ni = P.ninner
    P.nspoiled = P.spoil_mark
    P.ndone = 0
    for number in range(ni):
        p = P.ordered[number]
        place = P.pl[p]
        on = sides(place.x, P.lo, P.hi)
        nlater = nleftl = nearl = nbeyond = nloose = 0
        for m in range(number + 1, ni):
            if not trivial(P.pl[P.ordered[m]]):
                P.later[nlater] = P.ordered[m]
                nlater += 1
        for m in range(number):
            if P.gone[number * size + m]:
                P.leftl[nleftl] = P.ordered[m]
                nleftl += 1
        a = summed(on)
        for d in range(P.ndone):  # done[d] is the site of ordered[d]
            q = P.pl[P.done[d].place]
            if (not trivial(q) or isguard(P, q.x)) and not P.gone[number * size + d]:
                P.earl[nearl] = d
                nearl += 1
                cut_at(&a, q_sub(q.x, place.x), P.done[d].on)
        for m in range(P.nouter):
            if not inside(a, q_sub(P.pl[P.outer[m]].x, place.x)):
                P.beyond[nbeyond] = P.outer[m]
                nbeyond += 1
        end = place.rank == END and not isguard(P, place.x)
        nnear = nearby(P, place, on)
        if end:
            nheld = end_held(P, p, on, nearl, nbeyond, nlater, nnear)
        else:
            nheld = nbeyond + nnear
            memcpy(P.held, P.beyond, nbeyond * sizeof(int))
            memcpy(P.held + nbeyond, P.near, nnear * sizeof(int))
            for e in range(nearl):  # and the distant places that its earlier sites hold
                for s in range(P.done[P.earl[e]].nheld):
                    h = P.idx[P.done[P.earl[e]].held + s]
                    if has(P.dist, P.ndist, h) and not has(P.held, nheld, h):
                        P.held[nheld] = h
                        nheld += 1
        for m in range(P.nouter):
            if not has(P.held, nheld, P.outer[m]):
                P.loose[nloose] = P.outer[m]
                nloose += 1
        memcpy(P.loose + nloose, P.later, nlater * sizeof(int))
        nloose += nlater
        for m in range(P.ndist):
            if not has(P.held, nheld, P.dist[m]):
                P.loose[nloose] = P.dist[m]
                nloose += 1
        memcpy(P.loose + nloose, P.leftl, nleftl * sizeof(int))
        nloose += nleftl
        nbad = singular_nodes(P, P.loose, nloose, 0)
        stencil(P, place, nbad, &base)
        for m in range(P.nouter):
            q = P.pl[P.outer[m]]
            if has(P.held, nheld, P.outer[m]) or not spoils(q, base + P.nodes[0], base + P.nodes[P.nnodes - 1]):
                continue
            d = 1 if q_cmp(q.x, P.lo) < 0 else 2
            if bends(q) and not (P.guard_lo if d == 1 else P.guard_hi):
                return d
            fail(b"a complex point" if q.lift else b"a plan the Python planner rejects")
        for m in range(nleftl):
            q = P.pl[P.leftl[m]]
            if not spoils(q, base + P.nodes[0], base + P.nodes[P.nnodes - 1]):
                continue
            for s in range(P.spoil_mark, P.nspoiled):
                if q_eq(P.spoiled[2 * s], place.x) and q_eq(P.spoiled[2 * s + 1], q.x):
                    break
            else:
                reserve(<void **>&P.spoiled, &P.cspoiled, 2 * P.nspoiled + 2, sizeof(q_t))
                P.spoiled[2 * P.nspoiled] = place.x
                P.spoiled[2 * P.nspoiled + 1] = q.x
                P.nspoiled += 1
        late = False
        for m in range(nheld):
            if nearl and first_side(on) * qsign(q_sub(P.pl[P.held[m]].x, place.x)) < 0:
                late = True
        memset(P.cut, 0, P.npl)
        if end and not late:  # no site takes this end as an earlier one, so linear kinks off its stencil go into u
            for m in range(nearl + nheld):
                d = P.done[P.earl[m]].place if m < nearl else P.held[m - nearl]
                q = P.pl[d]
                if P.affine and linear(kernel_part(q)) and not (
                    base + P.nodes[0] <= q_floor(q.x) and q_ceil(q.x) <= base + P.nodes[P.nnodes - 1]
                ):
                    P.cut[d] = 1
                    P.loose[nloose] = d
                    nloose += 1
            d = 0
            for m in range(nearl):
                q = P.pl[P.done[P.earl[m]].place]
                if not taken_trivial(P, P.done[P.earl[m]].place) or isguard(P, q.x):
                    P.earl[d] = P.earl[m]
                    d += 1
            nearl = d
            d = 0
            for m in range(nheld):
                if not taken_trivial(P, P.held[m]):
                    P.held[d] = P.held[m]
                    d += 1
            nheld = d
        if end and not nheld:  # the guards cut nothing that it holds
            d = 0
            for m in range(nearl):
                if not taken_trivial(P, P.done[P.earl[m]].place):
                    P.earl[d] = P.earl[m]
                    d += 1
            nearl = d
        build(P, i, p, on, nearl, nheld, nloose, base)
        reserve(<void **>&P.idx, &P.cidx, P.nidx + nheld + 1, sizeof(int))
        P.done[P.ndone] = done_t(p, on, P.nfound - 1, P.nidx, nheld)
        P.ndone += 1
        for m in range(nheld):
            P.idx[P.nidx] = P.held[m]
            P.nidx += 1
    return 0


cdef bint taken_elsewhere(plan_t *P, size_t first, size_t n, q_t x) noexcept nogil:
    """Whether a site of the term other than found[n] takes an earlier site at x."""
    cdef size_t o, e
    for o in range(first, P.nfound):
        if o == n:
            continue
        for e in range(P.found[o].nearlier):
            if q_eq(P.pl[P.earls[P.found[o].earlier + e].place].x, x):
                return True
    return False


cdef bint same_nodes(plan_t *P, site_t *a, site_t *b) noexcept nogil:
    cdef int m
    if a.noffsets != b.noffsets:
        return False
    for m in range(a.noffsets):
        if a.base + P.offs[a.offsets + m] != b.base + P.offs[b.offsets + m]:
            return False
    return True


cdef bint holds_all(plan_t *P, earl_t *e, site_t *s) noexcept nogil:
    """Whether the outside points of an earlier site are among those of the site."""
    cdef size_t j, m
    cdef fac_t f, g
    for j in range(e.noutside):
        f = P.facs[e.outside + j]
        for m in range(s.noutside + 1):
            if m == s.noutside:
                return False
            g = P.facs[s.outside + m]
            if q_eq(f.alpha, g.alpha) and q_eq(f.at, g.at) and f.odd == g.odd and f.logs == g.logs and (
                f.lift == g.lift and same_shape(f.fshape, g.fshape)
            ):
                break
    return True


cdef int carry(plan_t *P, size_t first) except -1 nogil:
    """Sites.carry for the sites of the term from found[first]: a range end other than a guard takes earlier sites."""
    cdef size_t n, m, e, count = P.nfound - first, kept
    cdef site_t *s
    cdef earl_t *a
    cdef place_t place
    cdef bint any_mine, skip
    cdef q_t top
    cdef fac_t lg[LOGGED]
    cdef int nlg
    cdef uint8_t *gone
    cdef Py_ssize_t *mine = NULL
    cdef size_t cmine = 0
    if count == 0:
        return 0
    gone = <uint8_t *>calloc(count, 1)
    if gone == NULL:
        no_memory()
    try:
        for n in range(first, P.nfound):
            s = &P.found[n]
            place = P.pl[s.place]
            if place.rank != END or isguard(P, place.x) or not s.nearlier:
                continue
            reserve(<void **>&mine, &cmine, s.nearlier, sizeof(Py_ssize_t))
            any_mine = False
            top = q_of(0, 1)
            for e in range(s.nearlier):
                a = &P.earls[s.earlier + e]
                mine[e] = -1
                if ftrivial(a.factor) or a.key >= 0:
                    continue
                for m in range(first, P.nfound + 1):
                    if m == P.nfound or q_eq(P.pl[P.found[m].place].x, P.pl[a.place].x):
                        break
                if m == P.nfound or gone[m - first]:
                    continue
                if same_nodes(P, &P.found[m], s) or (
                    not taken_elsewhere(P, first, n, place.x)
                    and not taken_elsewhere(P, first, n, P.pl[a.place].x)
                    and cancels(a.factor, s.noffsets) == 1
                ):
                    mine[e] = m
                    if not any_mine or q_cmp(a.factor.alpha, top) > 0:
                        top = a.factor.alpha
                    any_mine = True
            if not any_mine or q_cmp(top, q_of(C_CARRY, 1)) <= 0:
                continue
            skip = False
            for e in range(s.nearlier):
                if mine[e] < 0 and not holds_all(P, &P.earls[s.earlier + e], s):
                    skip = True
            if skip:
                continue
            for e in range(s.nearlier):
                if mine[e] >= 0:
                    P.earls[s.earlier + e].carried = True
                    gone[mine[e] - first] = 1
            s.kind = LATER
            logged(P, s, lg, &nlg)  # check_sets of the later problem
        kept = first
        for n in range(first, P.nfound):
            if not gone[n - first]:
                if kept != n:
                    P.found[kept] = P.found[n]
                kept += 1
        P.nfound = kept
    finally:
        free(gone)
        free(mine)
    return 0


cdef int pick(plan_t *P, q_t theta, int64_t base, int size) noexcept nogil:
    """The first size offsets of trapezoid.preferred whose nodes are free, into P.nodes: returns how many there are."""
    cdef int64_t r = 0, l = -1
    cdef int count = 0
    cdef bint right
    while count < size and (r <= P.n - 1 - base or l >= -base):
        if r > P.n - 1 - base or l < -base:
            right = r <= P.n - 1 - base
        else:
            right = q_cmp(q_add(q_of(r, 1), theta), q_sub(q_of(-l, 1), theta)) <= 0
        if not bad_node(P, 0, base + (r if right else l)):
            P.nodes[count] = r if right else l
            count += 1
        if right:
            r += 1
        else:
            l -= 1
    return count


cdef inline bint polynomial(q_t d, q_t at, q_t low, q_t high) noexcept nogil:
    """solve.polynomial on the nodes from low to high."""
    if d.n < 0 or d.d != 1:
        return False
    return d.n % 2 == 0 or q_cmp(low, at) >= 0 or q_cmp(high, at) <= 0


cdef int conditions(plan_t *P, q_t theta, int count, int extra) except -1 nogil:
    """len(solve.rows) of the families P.wfam of the absorber on the offsets P.nodes[:count]."""
    cdef int m, c, e, nsingle = 0, out = P.k + extra
    cdef q_t low = q_of(0, 1), high = q_of(0, 1), node
    cdef fac_t f, g
    cdef bint cancel
    for m in range(count):
        node = q_add(q_of(P.nodes[m], 1), theta)
        if m == 0 or q_cmp(node, low) < 0:
            low = node
        if m == 0 or q_cmp(node, high) > 0:
            high = node
    reserve(<void **>&P.fgrp, &P.cfgrp, <size_t>P.nwfam * (C_MAX_LOGS + 1) + 1, sizeof(fac_t))
    for m in range(P.nwfam):  # each family with every log power up to its own, once
        f = P.wfam[m]
        for c in range(f.logs + 1):
            g = f
            g.logs = c
            for e in range(nsingle):
                if q_eq(P.fgrp[e].alpha, g.alpha) and q_eq(P.fgrp[e].at, g.at) and P.fgrp[e].logs == c:
                    break
            else:
                P.fgrp[nsingle] = g
                nsingle += 1
    for m in range(nsingle):  # none that is a polynomial times 1 or times a lower family at its point
        g = P.fgrp[m]
        cancel = g.logs == 0 and polynomial(g.alpha, g.at, low, high)
        for e in range(nsingle):
            f = P.fgrp[e]
            if q_eq(f.at, g.at) and f.logs == g.logs and q_cmp(f.alpha, g.alpha) < 0:
                cancel = cancel or polynomial(q_sub(g.alpha, f.alpha), g.at, low, high)
        if not cancel:
            out += max(0, q_ceil(q_sub(q_of(P.k, 1), g.alpha)))
    return out


cdef int singular_check(plan_t *P, q_t theta, int count, int extra) except -1 nogil:
    """mixed.stored_singular on the sorted offsets P.nodes[:count]: 1 where singular, from the store by singular_key."""
    cdef uint64_t hash
    cdef size_t slot
    cdef Py_ssize_t e
    cdef int m
    P.single.used = 0
    write_head(&P.single, b"singular", 7)
    buf_tuple(&P.single, P.nwfam)
    for m in range(P.nwfam):
        write_factor(&P.single, P.wfam[m])
    buf_int(&P.single, P.k)
    buf_tuple(&P.single, count)
    for m in range(count):
        buf_ratio(&P.single, q_add(q_of(P.nodes[m], 1), theta))
    buf_int(&P.single, extra)
    e = table_get(&P.singulars, P.single.data, P.single.used, &hash, &slot)
    if e < 0:  # the core leaves a check that the store lacks to Python, which computes it
        e = table_put(&P.singulars, P.single.data, P.single.used, hash, slot)
        reserve(<void **>&P.sing, &P.csing, e + 1, sizeof(int64_t))
        P.sing[e] = fetch(P, P.single.data, P.single.used)
    return P.sing[e] != 0


cdef int nearest(plan_t *P, q_t theta, int64_t base, int extra, bint full, double first) except -1 nogil:
    """Sites.nearest over the widths from first up where full, else those below it, widest first: 1 where it finds a
    stencil into P.nodes, 2 where a width finds no room, 0 where every system is singular."""
    cdef int c, m, s, size, count
    cdef int64_t t
    cdef double width
    cdef bint short = False
    for c in range(C_NWIDTHS):
        width = C_WIDTHS[c if full else C_NWIDTHS - 1 - c]
        if (width >= first) != full:
            continue
        size, count = P.k + extra, 0
        while count < size:
            count = pick(P, theta, base, size)
            if count < size:
                break
            size = <int>ceil(width * conditions(P, theta, count, extra))
        if count < size:
            short = True
            continue
        for m in range(1, count):
            t = P.nodes[m]
            s = m
            while s > 0 and P.nodes[s - 1] > t:
                P.nodes[s] = P.nodes[s - 1]
                s -= 1
            P.nodes[s] = t
        if width > 1 or not singular_check(P, theta, count, extra):
            P.nnodes = count
            return 1
    return 2 if short else 0


cdef int wide(plan_t *P, q_t theta, int64_t base, int on, int more) except -1 nogil:
    """Sites.wide of one station: the stencil in P.nodes, with the extra rows of more and off the nodes of avoid_a and
    avoid_b where they fit, giving up the rows, avoid and the width from the first in turn; returns its extra rows."""
    cdef double first = C_LINE[P.k] if on == BOTH else C_END[P.k]
    cdef bint avoid = P.avoid_a < P.n or P.avoid_b > 0
    cdef int out = -1
    P.avoiding = avoid
    if more and nearest(P, theta, base, more, True, first) == 1:
        out = more
    elif nearest(P, theta, base, 0, True, first) == 1:
        out = 0
    else:
        P.avoiding = False
        if (avoid and nearest(P, theta, base, 0, True, first) == 1) or nearest(P, theta, base, 0, False, first) == 1:
            out = 0
    P.avoiding = False
    if out < 0:
        return fail(b"a plan the Python planner rejects")
    return out


cdef int hexkey(const uint8_t *canon, size_t length, uint8_t *out) except -1 with gil:
    """Problem.key of the canon that encode() wrote: the sha256 of its repr."""
    digest = hashlib.sha256(repr((RULE, FORMAT, *decode(canon[:length]))).encode()).hexdigest().encode()
    memcpy(out, <const char *>digest, 64)
    return 0


cdef Py_ssize_t problem_key(plan_t *P, size_t n) except -1 nogil:
    """The key of the problem of the site found[n] in P.pkey, 64 hex digits from there on, once for each canon."""
    cdef uint64_t hash
    cdef size_t slot
    cdef Py_ssize_t e
    write_canon(P, &P.found[n], &P.pcanon)
    e = table_get(&P.pkeys, P.pcanon.data, P.pcanon.used, &hash, &slot)
    if e < 0:
        if q_overflowed():  # before hexkey decodes the canon in Python
            fail(b"a number past int64")
        e = table_put(&P.pkeys, P.pcanon.data, P.pcanon.used, hash, slot)
        reserve(<void **>&P.pkey, &P.cpkey, 64 * (e + 1), 1)
        hexkey(P.pcanon.data, P.pcanon.used, P.pkey + 64 * e)
    return e


cdef fac_t factor_at(plan_t *P, size_t start, size_t count, q_t at, double lift) noexcept nogil:
    """The factor of P.facs[start:start + count] at a point and lift, trivial where none lies there."""
    cdef size_t j
    for j in range(count):
        if q_eq(P.facs[start + j].at, at) and P.facs[start + j].lift == lift:
            return P.facs[start + j]
    return fac_t(q_of(0, 1), at, False, 0, lift, NOSHAPE)


cdef int check_nodes(plan_t *P, site_t *s, q_t x, size_t first, size_t usual) except -1 nogil:
    """Problem.check_nodes of the absorber s, whose earlier sites earlier_site() gives: no node of theirs on a point
    where the quotient of the absorber's factors over theirs has no finite value."""
    cdef size_t e, j, start, count, mark = P.nfacs
    cdef int c
    cdef site_t *u
    cdef q_t at, alpha
    cdef fac_t f, g
    for e in range(s.nearlier):
        u = &P.found[earlier_site(P, first, usual, e)]
        at = P.earls[s.earlier + e].factor.at
        reserve(<void **>&P.fsrc, &P.cfsrc, u.nlifted + u.nproduct + 2, sizeof(fac_t))
        P.fsrc[0] = u.own
        for j in range(u.nlifted):
            P.fsrc[1 + j] = P.facs[u.lifted + j]
        for j in range(u.nproduct):
            P.fsrc[1 + u.nlifted + j] = P.facs[u.product + j]
        for j in range(u.nlifted + u.nproduct + 1):  # its whole, moved to the absorber
            P.fsrc[j].at = q_add(P.fsrc[j].at, at)
            good(P.fsrc[j].at)
        count = merge(P, u.nlifted + u.nproduct + 1, &start)
        for j in range(count):  # quotient, point by point
            f = P.facs[start + j]
            if factor_at(P, s.product, s.nproduct, f.at, f.lift).logs < f.logs:
                fail(b"a plan the Python planner rejects")
        for c in range(u.noffsets):  # a node is a real point
            f = factor_at(P, s.product, s.nproduct, q_sub(q_of(u.base + P.offs[u.offsets + c], 1), x), 0.0)
            g = factor_at(P, start, count, f.at, 0.0)
            alpha = q_tied(q_sub(f.alpha, g.alpha))
            good(alpha)
            if alpha.n < 0 or (alpha.n == 0 and (f.odd != g.odd or f.logs > g.logs)):
                fail(b"a plan the Python planner rejects")
        P.nfacs = mark
    return 0


cdef int stations(plan_t *P) except -1 nogil:
    """trapezoid.stations: one at each position of a family in the range, then each range end for those beyond it, as
    P.sx with the families P.fam[P.sord[P.sa[j]:P.sa[j] + P.sb[j]]] of each; returns how many there are."""
    cdef int m, behind = 0, past = 0, count = 0, at = 0
    for m in range(P.nfam):
        if q_cmp(P.fam[m].at, P.lo) <= 0:
            behind += 1
        elif q_cmp(P.fam[m].at, P.hi) >= 0:
            past += 1
    for m in range(behind, P.nfam - past):
        if m == behind or not q_eq(P.fam[m].at, P.fam[m - 1].at):
            P.sx[count], P.sa[count], P.sb[count] = P.fam[m].at, at, 0
            count += 1
        P.sord[at] = m
        P.sb[count - 1] += 1
        at += 1
    if behind:
        P.sx[count], P.sa[count], P.sb[count] = P.lo, at, behind
        count += 1
    for m in range(behind):
        P.sord[at] = m
        at += 1
    if past:
        P.sx[count], P.sa[count], P.sb[count] = P.hi, at, past
        count += 1
    for m in range(P.nfam - past, P.nfam):
        P.sord[at] = m
        at += 1
    return count


cdef inline size_t earlier_site(plan_t *P, size_t first, size_t usual, size_t n) noexcept nogil:
    """The found index of the earlier site n of an absorber: the usual sites in P.early, then the earlier absorbers."""
    return P.early[n] if n < P.nkept else first + usual + n - P.nkept


cdef inline bint is_kept(plan_t *P, size_t n) noexcept nogil:
    cdef size_t k
    for k in range(P.nkept):
        if P.early[k] == n:
            return True
    return False


cdef int take(plan_t *P, int c, bint cut, bint kept) except -1 nogil:
    """Sites.dropped of a place that a usual site holds: a kept site makes it mine, another moves it into u where it is
    not mine and its kernel part holds a factor. A kink that the site cuts is another place there."""
    if cut:
        return 0
    if kept:
        P.mv[c] = 1
    elif P.mv[c] == 0 and not bare(kernel_part(P.pl[c])):
        if P.pl[c].npairs or (c >= P.nreal and not has(P.dist, P.ndist, c)):
            fail(b"a split kernel with pairs past its reach")
        P.mv[c] = 2
        P.moved[P.nmoved] = c
        P.nmoved += 1
    return 0


cdef int walk(plan_t *P, size_t e, bint kept) except -1 nogil:
    """take() of each place that the usual site of done[e] holds, in the order of Site.held: its place and the earlier
    places each with its pairs, then the held places."""
    cdef site_t *u = &P.found[P.done[e].site]
    cdef size_t m, pos = u.held
    cdef int c, g
    for m in range(1 + u.nearlier + P.done[e].nheld):
        if m == 0:
            c = u.place
        elif m <= u.nearlier:
            c = P.earls[u.earlier + m - 1].place
        else:
            c = P.idx[P.done[e].held + m - 1 - u.nearlier]
        take(P, c, m > 0 and P.helds[pos].pure and not bare(kernel_part(P.pl[c])), kept)
        pos += 1
        for g in range(P.nreal, P.ngroups if m <= u.nearlier else 0):
            if P.pl[g].host == c:
                take(P, g, False, kept)
                pos += 1
    if pos != u.held + u.nheld:
        fail(b"a split kernel whose sites the core misreads")
    return 0


cdef bint dropped(plan_t *P, size_t first, size_t usual, int count) except -1 nogil:
    """Sites.dropped: past the reach of a split from y, P.early takes the usual sites within reach of a station unless
    one holds the factor at y, and P.moved the kernel places that the others hold; False where it does not apply."""
    cdef q_t y = P.known[0], reach = q_of(P.split, 1), at
    cdef size_t e, k, start, total, mark = P.nfacs
    cdef int j
    cdef bint near
    cdef site_t *u
    if P.split < 0:
        return False
    for j in range(count):
        if q_cmp(qabs(q_sub(P.sx[j], y)), reach) < 0:
            return False
    P.nkept = 0
    for e in range(P.ndone):
        u = &P.found[P.done[e].site]
        near = False
        for j in range(count):
            near = near or q_cmp(qabs(q_sub(P.helds[u.held].x, P.sx[j])), reach) < 0
        if not near:
            continue
        at = q_sub(y, P.helds[u.held].x)
        good(at)
        reserve(<void **>&P.fsrc, &P.cfsrc, u.nlifted + u.nproduct + 2, sizeof(fac_t))
        P.fsrc[0] = u.own  # Problem.whole
        for k in range(u.nlifted):
            P.fsrc[1 + k] = P.facs[u.lifted + k]
        for k in range(u.nproduct):
            P.fsrc[1 + u.nlifted + k] = P.facs[u.product + k]
        total = merge(P, u.nlifted + u.nproduct + 1, &start)
        near = ftrivial(factor_at(P, start, total, at, 0.0))
        P.nfacs = mark
        if not near:
            return False
        P.early[P.nkept] = P.done[e].site
        P.nkept += 1
    memset(P.mv, 0, P.npl)
    P.nmoved = 0
    for e in range(P.ndone):
        if is_kept(P, P.done[e].site):
            walk(P, e, True)
    for e in range(P.ndone):
        if not is_kept(P, P.done[e].site):
            walk(P, e, False)
    return True


cdef int absorber(plan_t *P, Py_ssize_t i, size_t first, size_t usual, int j) except -1 nogil:
    """The absorber of station j: after the usual sites in P.early and the absorbers of the stations before it, a site
    at its families that holds every point those usual sites hold."""
    cdef int m, c, e, on, more = C_EXTRA, extra, nmine = P.sb[j], nlg, upto = P.sa[j] + P.sb[j], nd = 0, nout = 0
    cdef q_t x = P.sx[j], theta, at, d
    cdef int64_t base
    cdef size_t n, k, start, count, nearlier = P.nkept + <size_t>j
    cdef site_t s
    cdef site_t *u
    cdef earl_t *a
    cdef earl_t *b
    cdef fac_t f
    cdef span_t r
    cdef place_t q
    cdef fac_t lg[LOGGED]
    if x.d == 1 and q_cmp(P.lo, x) < 0 and q_cmp(x, P.hi) < 0:  # its node holds samples of the earlier families too
        nmine = upto
    for m in range(upto):  # its families in steps from x: its own, then the settled ones of the earlier stations
        c = m if nmine == upto else P.sa[j] + m if m < P.sb[j] else m - P.sb[j]
        P.wfam[m] = P.fam[P.sord[c]]
        P.wfam[m].at = q_sub(P.wfam[m].at, x)
        good(P.wfam[m].at)
    P.nwfam = upto
    P.avoid_a, P.avoid_b = P.n, 0
    for m in range(upto, P.nfam):  # the far sides of the families outside the range that it does not cover
        at = P.fam[P.sord[m]].at
        if q_cmp(P.lo, at) < 0 and q_cmp(at, P.hi) < 0:
            continue
        for c in range(upto):
            if q_eq(P.fam[P.sord[c]].at, at):
                break
        else:
            far_side(P, at, &P.avoid_a, &P.avoid_b)
    on = sides(x, P.lo, P.hi)
    d = q_neg(x)
    theta, base = q_sub(d, q_of(q_floor(d), 1)), q_ceil(x)
    for m in range(P.sb[j]):  # rows past k for its own families within a step
        if q_cmp(qabs(q_sub(P.fam[P.sord[P.sa[j] + m]].at, x)), q_of(1, 1)) >= 0:
            more = 0
    extra = wide(P, theta, base, on, more)
    for m in range(P.sb[j] if extra else 0):  # and on the stencil
        at = P.fam[P.sord[P.sa[j] + m]].at
        if q_cmp(q_of(base + P.nodes[0], 1), at) > 0 or q_cmp(at, q_of(base + P.nodes[P.nnodes - 1], 1)) > 0:
            extra = wide(P, theta, base, on, 0)
            break
    P.avoid_a, P.avoid_b = P.n, 0
    memset(&s, 0, sizeof(site_t))
    s.term, s.place, s.base, s.on, s.theta, s.extra = P.t, -1, base, on, theta, extra
    s.own = fac_t(q_of(0, 1), q_of(0, 1), False, 0, 0.0, NOSHAPE)
    reserve(<void **>&P.offs, &P.coffs, P.noffs + P.nnodes, sizeof(int64_t))
    s.offsets, s.noffsets = P.noffs, P.nnodes
    for m in range(P.nnodes):
        P.offs[P.noffs] = P.nodes[m]
        P.noffs += 1
    reserve(<void **>&P.earls, &P.cearls, P.nearls + nearlier + 1, sizeof(earl_t))
    s.earlier, s.nearlier = P.nearls, nearlier
    for n in range(nearlier):  # Earlier.of each usual site and each earlier absorber, with its problem
        u = &P.found[earlier_site(P, first, usual, n)]
        at = q_sub(P.helds[u.held].x, x)
        good(at)
        if not converges(u.own.alpha, u.own.odd, u.on):
            fail(b"a plan the Python planner rejects")
        reserve(<void **>&P.fsrc, &P.cfsrc, u.noutside + 1, sizeof(fac_t))
        for k in range(u.noutside):
            P.fsrc[k] = P.facs[u.outside + k]
            P.fsrc[k].at = q_add(P.fsrc[k].at, at)
            good(P.fsrc[k].at)
        count = merge(P, u.noutside, &start)
        f = fac_t(u.own.alpha, at, u.own.odd, u.own.logs, 0.0, u.own.fshape)
        e = u.noffsets if n < P.nkept else P.k
        P.earls[P.nearls] = earl_t(
            u.place, f, u.on, start, count, u.offsets, u.noffsets, e, problem_key(P, earlier_site(P, first, usual, n)),
            0, 0, 0, 0, u.extra, False, 0, 0,
        )
        a = &P.earls[P.nearls]
        reserve(<void **>&P.facs, &P.cfacs, P.nfacs + u.nfams + u.nsettled + u.nlifted + 1, sizeof(fac_t))
        a.fams, a.nfams = P.nfacs, u.nfams
        for k in range(u.nfams + u.nsettled + u.nlifted):  # its families, settled ones and pairs, in steps from x
            if k < u.nfams:
                P.facs[P.nfacs] = P.facs[u.fams + k]
            elif k < u.nfams + u.nsettled:
                P.facs[P.nfacs] = P.facs[u.settled + k - u.nfams]
            else:
                P.facs[P.nfacs] = P.facs[u.lifted + k - u.nfams - u.nsettled]
            P.facs[P.nfacs].at = q_add(P.facs[P.nfacs].at, at)
            good(P.facs[P.nfacs].at)
            P.nfacs += 1
        a.settled, a.nsettled = a.fams + u.nfams, u.nsettled
        a.lifted, a.nlifted = a.settled + u.nsettled, u.nlifted
        P.nearls += 1
    for m in range(P.ndist):  # it holds the outer places and the distant ones that a usual site holds
        for e in range(P.ndone):
            if not is_kept(P, P.done[e].site):
                continue
            for k in range(P.done[e].nheld):
                if P.idx[P.done[e].held + k] == P.dist[m]:
                    break
            else:
                continue
            P.near[nd] = P.dist[m]
            nd += 1
            break
    reserve(<void **>&P.fsrc, &P.cfsrc, P.nouter + nd + 1, sizeof(fac_t))
    for m in range(P.nouter + nd):  # less the places that move into u
        c = P.outer[m] if m < P.nouter else P.near[m - P.nouter]
        if m < P.nouter and P.mv[c] == 2:
            continue
        P.fsrc[nout] = moved(P.pl[c], x, False)
        good(P.fsrc[nout].at)
        nout += 1
    s.noutside = merge(P, nout, &s.outside)
    f = s.own  # Problem.__init__: the convergence at the site, check_positions and the theta of each earlier site
    for n in range(nearlier):
        a = &P.earls[s.earlier + n]
        if a.factor.at.n == 0:
            f.alpha = q_tied(q_add(f.alpha, a.factor.alpha))
            good(f.alpha)
            f.odd = f.odd != a.factor.odd
            add_logs(&f.logs, a.factor.logs)
    if not converges(f.alpha, f.odd, on):
        fail(b"a plan the Python planner rejects")
    r = summed(on)
    for n in range(nearlier):
        a = &P.earls[s.earlier + n]
        if a.factor.at.n == 0 and a.on != on:
            fail(b"a plan the Python planner rejects")
        for k in range(n + 1, nearlier):
            b = &P.earls[s.earlier + k]
            if q_eq(b.factor.at, a.factor.at) and (b.on != a.on or not (ftrivial(a.factor) or ftrivial(b.factor))):
                fail(b"a plan the Python planner rejects")
        if (a.on == UP and a.factor.at.n > 0) or (a.on == DOWN and a.factor.at.n < 0):
            fail(b"a plan the Python planner rejects")
        cut_at(&r, a.factor.at, a.on)
        d = q_sub(theta, a.factor.at)
        if not q_eq(q_sub(d, q_of(q_floor(d), 1)), P.found[earlier_site(P, first, usual, n)].theta):
            fail(b"a plan the Python planner rejects")
    for n in range(nearlier):
        if not inside(r, P.earls[s.earlier + n].factor.at):
            fail(b"a plan the Python planner rejects")
    for k in range(s.noutside):
        if inside(r, P.facs[s.outside + k].at) and P.facs[s.outside + k].lift == 0:
            fail(b"a plan the Python planner rejects")
    s.kind = LATER if nearlier else OUTSIDE if s.noutside else UNIVERSAL
    count = nearlier + s.noutside
    for n in range(nearlier):
        count += P.earls[s.earlier + n].nlifted
    reserve(<void **>&P.fsrc, &P.cfsrc, count + 1, sizeof(fac_t))
    count = 0
    for n in range(nearlier):  # Problem.product: each earlier factor and its pairs, then the outside points
        a = &P.earls[s.earlier + n]
        P.fsrc[count] = a.factor
        count += 1
        for k in range(a.nlifted):
            P.fsrc[count] = P.facs[a.lifted + k]
            count += 1
    for k in range(s.noutside):
        P.fsrc[count] = P.facs[s.outside + k]
        count += 1
    s.nproduct = merge(P, count, &s.product)
    check_nodes(P, &s, x, first, usual)
    logged(P, &s, lg, &nlg)  # check_sets
    reserve(<void **>&P.helds, &P.chelds, P.nhelds + 1 + P.nkept + P.ngroups + P.nouter + nd, sizeof(held_t))
    s.held = P.nhelds  # its place, the places of the usual sites each with its pairs, and the outside places
    P.helds[P.nhelds] = held_t(
        q_of(0, 1), P.t0 + q_to_double(x) * P.h, x, False, 0, q_of(0, 1), False, 0, DATA, True, 0.0, 0.0, 0
    )
    P.nhelds += 1
    for n in range(P.nkept):
        u = &P.found[P.early[n]]
        count = 1
        for c in range(P.nreal, P.ngroups):
            count += P.pl[c].host == u.place
        for k in range(count):  # Place.flat, as the usual site holds it first
            P.helds[P.nhelds] = P.helds[u.held + k]
            P.nhelds += 1
    for m in range(P.nouter + nd):
        c = P.outer[m] if m < P.nouter else P.near[m - P.nouter]
        if m < P.nouter and P.mv[c] == 2:
            continue
        q = P.pl[c]
        P.helds[P.nhelds] = held_t(
            q.alpha,
            P.tau[q.loc * P.nout + i] if q.loc >= 0 else P.t0 + q_to_double(q.x) * P.h,
            q.x,
            q.odd,
            q.logs,
            q.dalpha,
            q.dodd,
            q.dlogs,
            q.rank,
            q_eq(q.alpha, q.dalpha) and q.odd == q.dodd and q.logs == q.dlogs,
            q.lift,
            P.tau_im[q.loc * P.nout + i] if q.loc >= 0 else 0.0,
            kind_of(q, q.fshape),
        )
        P.nhelds += 1
    s.nheld = P.nhelds - s.held
    reserve(<void **>&P.looses, &P.clooses, P.nlooses + 2 * P.ngroups + 2 * P.ndist + 2 * P.nfarl + 1, sizeof(loose_t))
    s.loose = P.nlooses
    for m in range(P.ndist):  # the distant places that it does not hold, the places that move into u, the far points
        if not has(P.near, nd, P.dist[m]) and not bare(P.pl[P.dist[m]]):
            P.looses[P.nlooses] = loose(P, P.pl[P.dist[m]], i)
            P.nlooses += 1
    for m in range(P.nmoved):
        if not has(P.dist, P.ndist, P.moved[m]) and not bare(P.pl[P.moved[m]]):
            P.looses[P.nlooses] = loose(P, P.pl[P.moved[m]], i)
            P.nlooses += 1
    for m in range(P.nfarl):
        P.looses[P.nlooses] = far_loose(P, P.farl[m], i)
        P.nlooses += 1
    s.nloose = P.nlooses - s.loose
    s.data = P.nlooses
    if P.whole and P.has_data:
        for c in range(P.ngroups):  # Site.data: the data parts of the places that neither a usual site nor it holds
            q = data_part(P.pl[c])
            if bare(q) or (has(P.outer, P.nouter, c) and P.mv[c] != 2):
                continue
            for n in range(P.nkept):
                u = &P.found[P.early[n]]
                if u.place == c or (c >= P.nreal and P.pl[c].host == u.place):
                    break
            else:
                P.looses[P.nlooses] = loose(P, q, i)
                P.nlooses += 1
        for m in range(P.ndist):
            q = data_part(P.pl[P.dist[m]])
            if not has(P.near, nd, P.dist[m]) and not bare(q):
                P.looses[P.nlooses] = loose(P, q, i)
                P.nlooses += 1
        far_data(P, i)
    s.ndata = P.nlooses - s.data
    reserve(<void **>&P.facs, &P.cfacs, P.nfacs + upto + 1, sizeof(fac_t))
    s.fams, s.nfams = P.nfacs, nmine
    for m in range(upto):
        P.facs[P.nfacs] = P.wfam[m]
        P.nfacs += 1
    s.settled, s.nsettled = s.fams + nmine, upto - nmine
    reserve(<void **>&P.found, &P.cfound, P.nfound + 1, sizeof(site_t))
    P.found[P.nfound] = s
    P.nfound += 1
    return 0


cdef int absorbers(plan_t *P, Py_ssize_t i, size_t first) except -1 nogil:
    """Sites.absorber_sites: after the usual sites of the term from found[first], the absorber of each station in
    order, which makes the rule exact for its families and keeps it exact for the earlier ones (spec 9.4)."""
    cdef int j, count = stations(P)
    cdef size_t n, usual = P.nfound - first, found = P.nfound, facs = P.nfacs, earls = P.nearls, helds = P.nhelds
    cdef size_t looses = P.nlooses, offs = P.noffs
    cdef q_t y = P.known[0], gap = q_of(P.k + 2, 1)
    cdef site_t *s
    cdef bint near = False
    reserve(<void **>&P.early, &P.cearly, usual + 1, sizeof(size_t))
    if dropped(P, first, usual, count):
        for j in range(count):
            absorber(P, i, first, usual, j)
        for n in range(found, P.nfound):  # each stencil lies order + 2 steps from y on one side, or all start over
            s = &P.found[n]
            if (
                q_cmp(q_sub(q_of(s.base + P.offs[s.offsets], 1), y), gap) < 0
                and q_cmp(q_sub(y, q_of(s.base + P.offs[s.offsets + s.noffsets - 1], 1)), gap) < 0
            ):
                near = True
        if not near:
            return 0
        P.nfound, P.nfacs, P.nearls, P.nhelds, P.nlooses, P.noffs = found, facs, earls, helds, looses, offs
    memset(P.mv, 0, P.npl)
    P.nmoved = 0
    P.nkept = usual
    for n in range(usual):
        P.early[n] = first + n
    for j in range(count):
        absorber(P, i, first, usual, j)
    return 0


cdef bint same_station(plan_t *P, site_t *a, site_t *b) noexcept nogil:
    """The key of Sites.merge: the same place, families, settled families and extra rows."""
    cdef size_t j
    cdef fac_t f, g
    if not q_eq(P.helds[a.held].x, P.helds[b.held].x):
        return False
    if a.nfams != b.nfams or a.nsettled != b.nsettled or a.extra != b.extra:
        return False
    for j in range(a.nfams + a.nsettled):
        f = P.facs[(a.fams + j) if j < a.nfams else (a.settled + j - a.nfams)]
        g = P.facs[(b.fams + j) if j < b.nfams else (b.settled + j - b.nfams)]
        if not q_eq(f.alpha, g.alpha) or not q_eq(f.at, g.at) or f.odd != g.odd or f.logs != g.logs:
            return False
    return True


cdef bint agrees(plan_t *P, site_t *a, site_t *b) except -1 nogil:
    """shape(a) == shape(b) of trapezoid: problem, stencil and the held points."""
    cdef int m
    cdef size_t j
    cdef held_t *x
    cdef held_t *y
    if a.base != b.base or a.nheld != b.nheld or a.noffsets != b.noffsets:
        return False
    for m in range(a.noffsets):
        if P.offs[a.offsets + m] != P.offs[b.offsets + m]:
            return False
    for j in range(a.nheld):
        x, y = &P.helds[a.held + j], &P.helds[b.held + j]
        if not q_eq(x.x, y.x) or not q_eq(x.alpha, y.alpha) or x.odd != y.odd or x.logs != y.logs or x.lift != y.lift:
            return False
        if not q_eq(x.dalpha, y.dalpha) or x.dodd != y.dodd or x.dlogs != y.dlogs or x.rank != y.rank:
            return False
    write_canon(P, a, &P.canon)
    write_canon(P, b, &P.other)
    return P.canon.used == P.other.used and memcmp(P.canon.data, P.other.data, P.canon.used) == 0


cdef bint joins(plan_t *P, Py_ssize_t i, site_t *s) noexcept nogil:
    """Sites.merge on the first site of a group: every held point pure, and the stencil inside every support."""
    cdef size_t j
    cdef int m
    cdef double r
    for j in range(s.nheld):
        if not P.helds[s.held + j].pure:
            return False
    for m in range(s.noffsets):
        r = P.gr[s.base + P.offs[s.offsets + m]]
        if (P.need_above and not r > P.y[i]) or (P.need_below and not r < P.y[i]):
            return False
    return True


cdef int merge_sites(plan_t *P, Py_ssize_t i) except -1 nogil:
    """Sites.merge: the sites of every term at one data point or range end as one site of the kernel, where they agree.

    The sites that do not join keep their order, and the joined ones follow in the order of their groups."""
    cdef size_t n, g, ngrp = 0, out = 0
    cdef site_t s
    reserve(<void **>&P.mgroup, &P.cmgroup, P.nfound + 1, sizeof(Py_ssize_t))
    reserve(<void **>&P.mfirst, &P.cmfirst, P.nfound + 1, sizeof(size_t))
    reserve(<void **>&P.msize, &P.cmsize, P.nfound + 1, sizeof(size_t))
    reserve(<void **>&P.mfound, &P.cmfound, P.nfound + 1, sizeof(site_t))
    for n in range(P.nfound):  # absorbers merge with absorbers only
        P.mgroup[n] = -1
        if P.helds[P.found[n].held].rank != DATA and P.helds[P.found[n].held].rank != END:
            continue
        for g in range(ngrp + 1):
            if g == ngrp or same_station(P, &P.found[P.mfirst[g]], &P.found[n]):
                break
        if g == ngrp:
            P.mfirst[g], P.msize[g] = n, 0
            ngrp += 1
        P.mgroup[n] = g
        P.msize[g] += 1
    for g in range(ngrp):  # msize becomes 1 where the group joins
        n = P.mfirst[g]
        if P.msize[g] != <size_t>P.nterms or not joins(P, i, &P.found[n]):
            P.msize[g] = 0
            continue
        P.msize[g] = 1
        for out in range(n + 1, P.nfound):
            if P.mgroup[out] == <Py_ssize_t>g and not agrees(P, &P.found[n], &P.found[out]):
                P.msize[g] = 0
                break
    out = 0
    for n in range(P.nfound):
        if P.mgroup[n] < 0 or not P.msize[P.mgroup[n]]:
            P.mfound[out] = P.found[n]
            out += 1
    for g in range(ngrp):
        if P.msize[g]:
            s = P.found[P.mfirst[g]]
            s.term, s.loose, s.nloose = -1, s.data, s.ndata
            P.mfound[out] = s
            out += 1
    memcpy(P.found, P.mfound, out * sizeof(site_t))
    P.nfound = out
    return 0


cdef int write_factor(buf_t *b, fac_t f) except -1 nogil:
    """Factor.canon with unit 1: the lift only for a factor off the axis."""
    buf_tuple(b, 4 + (f.lift != 0) + (f.fshape.kind != 0))
    buf_ratio(b, f.alpha)
    buf_ratio(b, f.at)
    buf_int(b, f.logs)
    buf_bool(b, f.odd)
    if f.lift:
        buf_tuple(b, 2)
        write_str(b, b"lift")
        buf_dyadic(b, f.lift)
    if f.fshape.kind:  # ("shape", kind, h), ("shape", kind, h, t_at) or ("shape", kind, h, t_at, c), parts as str
        buf_tuple(b, 5 if f.fshape.kind == DE_SHAPE else 4 if f.fshape.kind == DEM1_SHAPE else 3)
        write_str(b, b"shape")
        write_str(b, SHAPE_NAMES[f.fshape.kind])
        buf_dyadic(b, f.fshape.h)
        if f.fshape.kind == DE_SHAPE or f.fshape.kind == DEM1_SHAPE:
            buf_dyadic(b, f.fshape.t_at)
        if f.fshape.kind == DE_SHAPE:
            buf_dyadic(b, f.fshape.c)
    return 0


cdef int write_sides(buf_t *b, int on) except -1 nogil:
    if on == BOTH:
        buf_tuple(b, 2)
        buf_int(b, 1)
        buf_int(b, -1)
    else:
        buf_tuple(b, 1)
        buf_int(b, -1 if on == DOWN else 1)
    return 0


cdef int write_str(buf_t *b, const char *s) except -1 nogil:
    cdef size_t length = 0
    while s[length]:
        length += 1
    return buf_str(b, s, length)


cdef int write_head(buf_t *b, const char *name, int count) except -1 nogil:
    """("name", RULE, FORMAT, ... of count items in all."""
    buf_tuple(b, count)
    write_str(b, name)
    write_str(b, C_RULE)
    buf_int(b, C_FORMAT)
    return 0


cdef int write_offsets(plan_t *P, buf_t *b, site_t *s) except -1 nogil:
    cdef int m
    buf_tuple(b, s.noffsets)
    for m in range(s.noffsets):
        buf_int(b, P.offs[s.offsets + m])
    return 0


cdef int write_far(buf_t *b, const fac_t *far, size_t count, q_t shape) except -1 nogil:
    """The far points over the gap, as spacing_key and rows_key write them."""
    cdef size_t j
    cdef fac_t f
    buf_tuple(b, count)
    for j in range(count):
        f = far[j]
        f.at = q_mul(f.at, q_inv(shape))
        good(f.at)
        write_factor(b, f)
    return 0


cdef int64_t fetch(plan_t *P, const uint8_t *key, size_t length) except -1 with gil:
    """The c of a spacing record or stencil check from the store, which a walk of the output in planning by the Python
    planner fills where it lacks the record (core design 6.5, step 4)."""
    cdef record_t found
    cdef int64_t c = 0
    cdef Store store = <Store><object>P.store
    if store.fetch(key, length, &found) == 0:
        prime = getattr(<object>P.sites, "prime", None)
        if prime is not None:
            prime([P.now], np.array(<uint8_t[:P.r.n]>P.r.voids))
        if store.fetch(key, length, &found) == 0:
            fail(b"a record the store lacks")
    try:
        if found.ints < 1:
            fail(b"a record the store lacks")
        c = found.i[0]
    finally:
        record_free(&found)
    return c


cdef int64_t spacing(plan_t *P) except -1 nogil:
    """tables.spacing of the far points in P.far: the c of the rows, fetched with the GIL for each distinct key."""
    cdef uint64_t hash
    cdef size_t slot
    cdef Py_ssize_t e
    P.spacing.used = 0
    write_head(&P.spacing, b"spacing", 4)
    buf_raw(&P.spacing, P.far.data, P.far.used)
    e = table_get(&P.spacings, P.spacing.data, P.spacing.used, &hash, &slot)
    if e < 0:
        e = table_put(&P.spacings, P.spacing.data, P.spacing.used, hash, slot)
        reserve(<void **>&P.cs, &P.ccs, e + 1, sizeof(int64_t))
        P.cs[e] = fetch(P, P.spacing.data, P.spacing.used)
    return P.cs[e]


cdef uint8_t *copied(const uint8_t *data, size_t length) except NULL nogil:
    cdef uint8_t *out = <uint8_t *>malloc(length if length else 1)
    if out == NULL:
        no_memory()
    memcpy(out, data, length)
    return out


cdef int list_records(plan_t *P, site_t *s, group_t *g, size_t far, size_t nfar, q_t shape) except -1 nogil:
    """Sites.records of a group: per tuple of tables.powers, the rows_key of its reduced problem, else its weights_key."""
    cdef int p[LOGGED]
    cdef int c, m, r
    cdef size_t j, kept
    cdef fac_t own, f
    cdef q_t near
    g.nrecords = g.nsets if g.rows else 1
    g.records = <uint8_t **>calloc(g.nrecords, sizeof(uint8_t *))
    g.record_length = <size_t *>malloc(g.nrecords * sizeof(size_t))
    g.record_rows = <uint8_t *>malloc(g.nrecords)
    g.record_ratio = <double *>malloc(g.nrecords * sizeof(double))
    g.record_sets = <int *>malloc(g.nrecords * sizeof(int))
    if g.records == NULL or g.record_length == NULL or g.record_rows == NULL:
        no_memory()
    if g.record_ratio == NULL or g.record_sets == NULL:
        no_memory()
    if not g.rows:
        g.records[0], g.record_length[0] = copied(P.key.data, P.key.used), P.key.used
        g.record_rows[0], g.record_ratio[0], g.record_sets[0] = 0, 0.0, g.nsets
        return 0
    reserve(<void **>&P.fsrc, &P.cfsrc, nfar + 1, sizeof(fac_t))
    memset(p, 0, sizeof(p))
    for r in range(g.nrecords):
        own, c, kept = s.own, 0, 0  # put_logs of the tuple p, in the order of Problem.logged
        if own.logs:
            own.logs = p[c]
            c += 1
        for j in range(nfar):
            f = P.facs[far + j]
            if f.logs:
                f.logs = p[c]
                c += 1
            if not ftrivial(f):
                P.fsrc[kept] = f
                kept += 1
        P.record.used = 0
        if kept:
            near = qabs(P.fsrc[0].at)
            for j in range(1, kept):
                if q_cmp(qabs(P.fsrc[j].at), near) < 0:
                    near = qabs(P.fsrc[j].at)
            write_head(&P.record, b"rows", 10)
            write_str(&P.record, KINDS[s.kind])
            write_factor(&P.record, own)
            buf_ratio(&P.record, s.theta)
            write_sides(&P.record, s.on)
            write_far(&P.record, P.fsrc, kept, near)
            near = q_mul(near, q_inv(shape))
            good(near)
            g.record_ratio[r], g.record_sets[r] = q_to_double(near), 1
        else:  # a near reduced problem: a grid end with an empty product, or a universal one
            write_head(&P.record, b"weights", 6)
            if s.kind == BOUNDARY:
                buf_tuple(&P.record, 4)
                write_str(&P.record, KINDS[BOUNDARY])
            else:
                buf_tuple(&P.record, 6)
                write_str(&P.record, KINDS[UNIVERSAL])
                write_factor(&P.record, own)
            buf_ratio(&P.record, s.theta)
            write_sides(&P.record, s.on)
            buf_tuple(&P.record, 0)
            if s.kind != BOUNDARY:
                buf_tuple(&P.record, 0)
            g.record_ratio[r], g.record_sets[r] = 0.0, own.logs + 1
        write_offsets(P, &P.record, s)
        buf_int(&P.record, s.noffsets)
        g.record_rows[r] = kept != 0
        g.records[r], g.record_length[r] = copied(P.record.data, P.record.used), P.record.used
        m = g.nlogged - 1  # the next tuple, the last index fastest
        while m >= 0:
            p[m] += 1
            if p[m] <= g.top[m]:
                break
            p[m] = 0
            m -= 1
    return 0


cdef int convolve(double *c, const double *p, int count) noexcept nogil:
    """np.convolve(c, p)[:count] into c, each sum in the order of the index into c."""
    cdef double out[FOLD_SIZE]
    cdef int i, j
    for i in range(count):
        out[i] = 0.0
        for j in range(i + 1):
            out[i] += c[j] * p[i - j]
    memcpy(c, out, count * sizeof(double))
    return 0


cdef double fall(const fac_t *f, const double *rho, int count) noexcept nogil:
    """tables.fall of the count factors at f, rho away from the end, with unit 1 and FOLD_TERMS below FOLD_SIZE."""
    cdef int terms = C_FOLD_TERMS + 1, i, j, m
    cdef double c[FOLD_SIZE]
    cdef double p[FOLD_SIZE]
    cdef double q[FOLD_SIZE]
    cdef double near = rho[0], first = 1.0, x, a, lg, tail
    for j in range(1, count):
        near = min(near, rho[j])
    c[0] = 1.0
    for i in range(1, terms):
        c[i] = 0.0
    for j in range(count):
        x, a = near / rho[j], fabs(q_to_double(f[j].alpha))
        p[0] = 1.0
        for i in range(1, terms):
            p[i] = p[i - 1] * ((a + i - 1) / i * x)
        lg = fabs(log(rho[j]))
        for m in range(f[j].logs):
            q[0] = lg
            for i in range(1, terms):
                q[i] = pow(x, i) / i
            convolve(p, q, terms)
        convolve(c, p, terms)
        first = first * pow(lg, f[j].logs)
    tail = C_FOLD_LGAMMA - C_FOLD_TERMS * log(2 * M_PI * near)
    return log10(first) - log10(c[terms - 1]) - tail / C_LN10 if first else 0.0


cdef object py_factor(const fac_t *f):
    """The Factor of f, with unit 1 and the parts of its shape as Fractions."""
    shape = None
    if f.fshape.kind == DE_SHAPE:
        shape = ("de", Fraction(f.fshape.h), Fraction(f.fshape.t_at), Fraction(f.fshape.c))
    elif f.fshape.kind == DEM1_SHAPE:
        shape = ("dem1", Fraction(f.fshape.h), Fraction(f.fshape.t_at))
    elif f.fshape.kind == EXPM1_SHAPE:
        shape = ("expm1", Fraction(f.fshape.h))
    elif f.fshape.kind == EXP_SHAPE:
        shape = ("exp", Fraction(f.fshape.h))
    return Factor(q_fraction(f.alpha), q_fraction(f.at), f.logs, odd=f.odd, lift=Fraction(f.lift), shape=shape)


cdef bint shaped_folds(plan_t *P, site_t *s) except -1 with gil:
    """tables.folds_at, in Python, for a site whose problem holds a 'de' shape: it folds by its roots (M9d4)."""
    cdef int j
    product = []
    for j in range(s.nproduct):
        product.append(py_factor(&P.facs[s.product + j]))
    return bool(folds_at(tuple(product), -first_side(s.on)))


cdef bint folds(plan_t *P, site_t *s) except -1 nogil:
    """tables.folds of the site's problem; a lift or a fall that rounding could put past its bound falls back."""
    cdef const fac_t *f = &P.facs[s.product]
    cdef int count = s.nproduct, side = first_side(s.on), j
    cdef double rho[FOLD_SIZE]
    cdef double digits
    cdef bint lifted = False
    for j in range(count):
        lifted = lifted or f[j].lift != 0
    if s.kind != BOUNDARY or not lifted:
        return False
    for j in range(count):  # axis shapes do not fold (M9e)
        if f[j].fshape.kind == EXPM1_SHAPE or f[j].fshape.kind == DEM1_SHAPE:
            return False
    for j in range(count):
        if f[j].fshape.kind == DE_SHAPE:
            return shaped_folds(P, s)
    for j in range(count):
        if (f[j].at.n < 0) if side > 0 else (f[j].at.n > 0):
            return False
    if count > FOLD_SIZE or C_FOLD_TERMS >= FOLD_SIZE:
        fail(b"a folded series past the core")
    for j in range(count):
        rho[j] = hypot(side * q_to_double(f[j].at), f[j].lift)
        if f[j].lift != 0 and fabs(rho[j] - C_FOLD_GAP) <= GAP_SLACK * C_FOLD_GAP:
            fail(b"a folded series at its bound")
    for j in range(count):
        if rho[j] < C_FOLD_GAP:
            return False
    digits = fall(f, rho, count)
    if fabs(digits - C_FOLD_DIGITS) <= DIGITS_SLACK:
        fail(b"a folded series at its bound")
    return digits >= C_FOLD_DIGITS


cdef int new_group(plan_t *P, site_t *s, bint rows, size_t far, size_t nfar, q_t shape) except -1 nogil:
    """A group whose first site is s, as Group.__init__ makes it."""
    cdef group_t *g
    cdef size_t j
    cdef int m, held = 0
    cdef fac_t lg[LOGGED]
    cdef q_t at
    cdef bint lifted = False
    reserve(<void **>&P.r.groups, &P.r.cgroups, P.r.ngroups + 1, sizeof(group_t))
    g = &P.r.groups[P.r.ngroups]
    memset(g, 0, sizeof(group_t))
    P.r.ngroups += 1
    g.term, g.k, g.rows, g.kind = s.term, s.noffsets, rows, s.kind
    g.offsets = <int64_t *>copied(<uint8_t *>&P.offs[s.offsets], s.noffsets * sizeof(int64_t))
    g.canon, g.canon_length = copied(P.canon.data, P.canon.used), P.canon.used
    g.key, g.key_length = copied(P.key.data, P.key.used), P.key.used
    lifted = s.nlifted != 0
    for j in range(s.nproduct):
        lifted = lifted or P.facs[s.product + j].lift != 0
    if s.nfams:
        g.weight_class = 3
    elif rows:
        g.weight_class = 0
    elif lifted or shaped(P, s):
        g.weight_class = 5 if folds(P, s) else 4
    elif s.kind == UNIVERSAL:
        g.weight_class = 1
    else:
        g.weight_class = 0
        for j in range(s.nproduct):
            if q_den_gt(P.facs[s.product + j].at, C_DENOMINATOR):
                g.weight_class = 2
    if rows:
        g.far = nfar
        g.far_factors = <far_t *>malloc(nfar * sizeof(far_t) + 1)
        if g.far_factors == NULL:
            no_memory()
        for j in range(nfar):
            g.far_factors[j] = far_t(
                q_to_double(P.facs[far + j].alpha),
                q_to_double(q_mul(P.facs[far + j].at, q_inv(shape))),
                P.facs[far + j].odd,
                P.facs[far + j].logs,
            )
    g.p = 0.0
    for j in range(s.nheld):
        g.p += q_to_double(P.helds[s.held + j].alpha)
        held += P.helds[s.held + j].alpha.n != 0
    g.held = held
    g.held_alpha = <double *>malloc(held * sizeof(double) + 1)
    g.loose = s.nloose
    g.loose_alpha = <double *>malloc(s.nloose * sizeof(double) + 1)
    g.loose_odd = <uint8_t *>malloc(s.nloose + 1)
    g.loose_logs = <uint8_t *>malloc(s.nloose + 1)
    g.loose_pair = <uint8_t *>malloc(s.nloose + 1)
    if g.held_alpha == NULL or g.loose_alpha == NULL or g.loose_odd == NULL or g.loose_logs == NULL:
        no_memory()
    if g.loose_pair == NULL:
        no_memory()
    m = 0
    for j in range(s.nheld):
        if P.helds[s.held + j].alpha.n != 0:
            g.held_alpha[m] = q_to_double(P.helds[s.held + j].alpha)
            m += 1
    for j in range(s.nloose):
        g.loose_alpha[j] = P.looses[s.loose + j].alpha
        g.loose_odd[j] = P.looses[s.loose + j].odd
        g.loose_logs[j] = P.looses[s.loose + j].logs
        g.loose_pair[j] = P.looses[s.loose + j].pair
        g.imag += g.loose_pair[j]
    g.nsets = logged(P, s, lg, &g.nlogged)
    g.tau_lift = <uint8_t *>malloc(held + g.nlogged + 1)
    if g.tau_lift == NULL:
        no_memory()
    m = 0
    for j in range(s.nheld):
        if P.helds[s.held + j].alpha.n != 0:
            g.tau_lift[m] = P.helds[s.held + j].kind
            m += 1
    for m in range(g.nlogged):
        g.tau_lift[held + m] = lg[m].lift != 0
    for m in range(held + g.nlogged):  # an axis column has no imaginary part
        g.tlift += g.tau_lift[m] != 0 and g.tau_lift[m] != AXIS
    g.width = 4 + held + g.nlogged + s.nloose + g.imag + g.tlift
    for m in range(g.nlogged):
        g.top[m] = lg[m].logs
        if rows and lg[m].at.n != 0:
            at = qabs(q_mul(lg[m].at, q_inv(shape)))
            good(at)
            g.shift[m] = q_to_double(at)
    list_records(P, s, g, far, nfar, shape)
    return 0


cdef int write_earlier(plan_t *P, buf_t *b, earl_t *a) except -1 nogil:
    """Earlier.canon: the key of its own problem where it has one."""
    cdef int m
    cdef size_t j
    buf_tuple(b, 4 + (a.nlifted != 0) + (a.noutside != 0) + (a.nfams != 0) + (a.nsettled != 0) + (a.extra != 0)
              + a.carried + (a.key >= 0))
    write_factor(b, a.factor)
    write_sides(b, a.on)
    buf_tuple(b, a.noffsets)
    for m in range(a.noffsets):
        buf_int(b, P.offs[a.offsets + m])
    buf_int(b, a.k)
    if a.nlifted:
        buf_tuple(b, a.nlifted)
        for j in range(a.nlifted):
            write_factor(b, P.facs[a.lifted + j])
    if a.noutside:
        buf_tuple(b, 2)
        write_str(b, b"outside")
        buf_tuple(b, a.noutside)
        for j in range(a.noutside):
            write_factor(b, P.facs[a.outside + j])
    if a.nfams:
        buf_tuple(b, 2)
        write_str(b, b"families")
        buf_tuple(b, a.nfams)
        for j in range(a.nfams):
            write_factor(b, P.facs[a.fams + j])
    if a.nsettled:
        buf_tuple(b, 2)
        write_str(b, b"settled")
        buf_tuple(b, a.nsettled)
        for j in range(a.nsettled):
            write_factor(b, P.facs[a.settled + j])
    if a.extra:
        buf_tuple(b, 2)
        write_str(b, b"extra")
        buf_int(b, a.extra)
    if a.carried:
        buf_tuple(b, 1)
        write_str(b, b"carried")
    if a.key >= 0:
        buf_tuple(b, 2)
        write_str(b, b"problem")
        buf_str(b, <const char *>(P.pkey + 64 * a.key), 64)
    return 0


cdef int write_canon(plan_t *P, site_t *s, buf_t *out) except -1 nogil:
    """Problem.canon of the site into out."""
    cdef size_t j
    out.used = 0
    if s.kind == BOUNDARY:
        buf_tuple(out, 4)
        write_str(out, b"boundary")
        buf_ratio(out, s.theta)
        write_sides(out, s.on)
        buf_tuple(out, s.nproduct)
        for j in range(s.nproduct):
            write_factor(out, P.facs[s.product + j])
    else:
        buf_tuple(out, 6 + (s.nlifted != 0))
        write_str(out, KINDS[s.kind])
        write_factor(out, s.own)
        buf_ratio(out, s.theta)
        write_sides(out, s.on)
        buf_tuple(out, s.nearlier)
        for j in range(s.nearlier):
            write_earlier(P, out, &P.earls[s.earlier + j])
        buf_tuple(out, s.noutside)
        for j in range(s.noutside):
            write_factor(out, P.facs[s.outside + j])
        if s.nlifted:
            buf_tuple(out, s.nlifted)
            for j in range(s.nlifted):
                write_factor(out, P.facs[s.lifted + j])
    return 0


cdef int logged_taus(plan_t *P, site_t *s, double *out, double *im) except -1 nogil:
    """The taus of the logged points of s into out and their imaginary parts into im, from its held places."""
    cdef fac_t lg[LOGGED]
    cdef int count, c
    cdef size_t j
    cdef q_t x
    logged(P, s, lg, &count)
    for c in range(count):
        x = q_add(P.helds[s.held].x, lg[c].at)
        for j in range(s.nheld):
            if q_eq(P.helds[s.held + j].x, x) and P.helds[s.held + j].lift == lg[c].lift:
                out[c] = P.helds[s.held + j].tau
                if im != NULL:
                    im[c] = P.helds[s.held + j].tau_im
                break
        else:
            fail(b"a logged point that is not held")
    return count


cdef bint shaped(plan_t *P, site_t *s) noexcept nogil:
    """Whether a factor of the site's problem has a shape: its own, an outside point or a factor of its product."""
    cdef size_t j
    if s.own.fshape.kind:
        return True
    for j in range(s.noutside):
        if P.facs[s.outside + j].fshape.kind:
            return True
    for j in range(s.nproduct):
        if P.facs[s.product + j].fshape.kind:
            return True
    return False


cdef int keep(plan_t *P, Py_ssize_t i) except -1 nogil:
    """Sites.keep: the sites of the output into their groups, which come in the order of their first sites."""
    cdef size_t n, j, far, nfar
    cdef site_t *s
    cdef q_t shape
    cdef bint rows
    cdef int64_t c
    cdef uint8_t flag
    cdef uint64_t hash, bits
    cdef size_t slot
    cdef Py_ssize_t e
    cdef group_t *g
    cdef double *row
    cdef int m, nlg
    cdef int64_t count
    cdef fac_t lg[LOGGED]
    cdef double lg_im[LOGGED]
    for n in range(P.nfound):
        s = &P.found[n]
        far, nfar = 0, 0  # tables.far_points, which an absorber does without, and none for a pair
        if s.nfams:
            pass
        elif s.kind == OUTSIDE:
            far, nfar = s.outside, s.noutside
        elif s.kind == BOUNDARY and s.nproduct == 1:
            far, nfar = s.product, 1
        if nfar and (s.nlifted or shaped(P, s)):
            nfar = 0
        for j in range(nfar):
            if P.facs[far + j].lift:
                nfar = 0
                break
        rows = False
        shape = q_of(0, 1)
        if nfar:
            shape = qabs(P.facs[far].at)
            for j in range(1, nfar):
                if q_cmp(qabs(P.facs[far + j].at), shape) < 0:
                    shape = qabs(P.facs[far + j].at)
            if q_cmp(shape, q_of(C_FIRST_ROW_GAP, 1)) >= 0:  # c >= 1: a nearer gap has no rows whatever c is
                P.far.used = 0
                write_far(&P.far, &P.facs[far], nfar, shape)
                c = spacing(P)
                rows = q_cmp(shape, q_of(C_FIRST_ROW_GAP * c, 1)) >= 0
        P.key.used = 0
        if s.nfams:  # mixed.key
            write_canon(P, s, &P.canon)
            write_head(&P.key, b"mixed", 9)
            buf_raw(&P.key, P.canon.data, P.canon.used)
            write_offsets(P, &P.key, s)
            buf_int(&P.key, P.k)
            buf_tuple(&P.key, s.nfams)
            for j in range(s.nfams):
                write_factor(&P.key, P.facs[s.fams + j])
            buf_tuple(&P.key, s.nsettled)
            for j in range(s.nsettled):
                write_factor(&P.key, P.facs[s.settled + j])
            buf_int(&P.key, s.extra)
        elif rows:  # tables.rows_key, which the members of a family share; their canon waits for a new group
            write_head(&P.key, b"rows", 10)
            write_str(&P.key, KINDS[s.kind])
            write_factor(&P.key, s.own)
            buf_ratio(&P.key, s.theta)
            write_sides(&P.key, s.on)
            buf_raw(&P.key, P.far.data, P.far.used)
        else:  # tables.weights_key
            write_canon(P, s, &P.canon)
            write_head(&P.key, b"weights", 6)
            buf_raw(&P.key, P.canon.data, P.canon.used)
        if not s.nfams:
            write_offsets(P, &P.key, s)
            buf_int(&P.key, s.noffsets)
        P.ident.used = 0  # the group key: the term, rows or not, the record key, and the exponents of the points
        buf_int(&P.ident, s.term)
        flag = rows
        buf_raw(&P.ident, &flag, 1)
        buf_raw(&P.ident, P.key.data, P.key.used)
        count = 0
        for j in range(s.nheld):
            count += P.helds[s.held + j].alpha.n != 0
        buf_int(&P.ident, count)
        for j in range(s.nheld):
            if P.helds[s.held + j].alpha.n != 0:
                buf_q(&P.ident, P.helds[s.held + j].alpha)
                buf_int(&P.ident, P.helds[s.held + j].kind)
        logged(P, s, lg, &nlg)
        buf_int(&P.ident, nlg)
        for m in range(nlg):
            buf_bool(&P.ident, lg[m].lift != 0)
        buf_int(&P.ident, s.nloose)
        for j in range(s.nloose):
            memcpy(&bits, &P.looses[s.loose + j].alpha, 8)
            buf_int(&P.ident, <int64_t>bits)
            buf_bool(&P.ident, P.looses[s.loose + j].odd)
            buf_int(&P.ident, P.looses[s.loose + j].logs)
            buf_bool(&P.ident, P.looses[s.loose + j].pair)
            buf_int(&P.ident, P.looses[s.loose + j].key)
        e = table_get(&P.groups, P.ident.data, P.ident.used, &hash, &slot)
        if e < 0:
            if P.r.ngroups >= C_MAX_GROUPS:
                fail(b"a plan past MAX_CORE_GROUPS")
            e = table_put(&P.groups, P.ident.data, P.ident.used, hash, slot)
            if rows:
                write_canon(P, s, &P.canon)
            new_group(P, s, rows, far, nfar, shape)
        if P.r.count >= C_MAX_SITES:
            fail(b"a plan past MAX_CORE_SITES")
        g = &P.r.groups[e]
        reserve(<void **>&g.values, &g.capacity, (g.count + 1) * g.width, sizeof(double))
        row = g.values + g.count * g.width
        row[0], row[1], row[2], row[3] = P.r.count, i, s.base, q_to_double(shape) if rows else 0.0
        m = 4
        for j in range(s.nheld):
            if P.helds[s.held + j].alpha.n != 0:
                row[m] = P.helds[s.held + j].tau
                m += 1
        m += logged_taus(P, s, row + m, lg_im)
        for j in range(s.nloose):
            row[m + j] = P.looses[s.loose + j].sigma
        m += s.nloose
        for j in range(s.nloose):  # the imaginary parts of the pairs in u
            if P.looses[s.loose + j].pair:
                row[m] = P.looses[s.loose + j].sigma_im
                m += 1
        for j in range(s.nheld):  # the imaginary parts of the lifted columns in t
            if P.helds[s.held + j].alpha.n != 0 and P.helds[s.held + j].lift != 0:
                row[m] = P.helds[s.held + j].tau_im
                m += 1
        for j in range(nlg):
            if lg[j].lift != 0:
                row[m] = lg_im[j]
                m += 1
        g.count += 1
        P.r.count += 1
    return 0


cdef void free_result(result_t *r) noexcept nogil:
    cdef size_t g
    cdef int j
    for g in range(r.ngroups):
        free(r.groups[g].offsets)
        free(r.groups[g].canon)
        free(r.groups[g].key)
        free(r.groups[g].far_factors)
        free(r.groups[g].held_alpha)
        free(r.groups[g].loose_alpha)
        free(r.groups[g].loose_odd)
        free(r.groups[g].loose_logs)
        free(r.groups[g].loose_pair)
        free(r.groups[g].tau_lift)
        if r.groups[g].records != NULL:
            for j in range(r.groups[g].nrecords):
                free(r.groups[g].records[j])
        free(r.groups[g].records)
        free(r.groups[g].record_length)
        free(r.groups[g].record_rows)
        free(r.groups[g].record_ratio)
        free(r.groups[g].record_sets)
        free(r.groups[g].values)
    free(r.groups)
    free(r.left)
    free(r.plain)
    free(r.voids)
    memset(r, 0, sizeof(result_t))


cdef void free_plan(plan_t *P) noexcept nogil:
    free(P.term_decl)
    free(P.term_support)
    free(P.mgroup)
    free(P.mfirst)
    free(P.msize)
    free(P.mfound)
    buf_free(&P.other)
    free(P.decl_loc)
    free(P.decl_alpha)
    free(P.decl_odd)
    free(P.decl_logs)
    free(P.decl_kern)
    free(P.pos)
    free(P.plift)
    free(P.pfar)
    free(P.farl)
    free(P.pdist)
    free(P.psent)
    free(P.dpl)
    free(P.dist)
    free(P.near)
    free(P.known)
    free(P.pl)
    free(P.left)
    free(P.pinned)
    free(P.kinks)
    free(P.keeps)
    free(P.spoiled)
    free(P.inner)
    free(P.outer)
    free(P.ordered)
    free(P.earlier)
    free(P.gone)
    free(P.cut)
    free(P.early)
    free(P.mv)
    free(P.moved)
    free(P.later)
    free(P.leftl)
    free(P.earl)
    free(P.held)
    free(P.beyond)
    free(P.loose)
    free(P.plain)
    free(P.bad)
    free(P.nodes)
    free(P.snap)
    free(P.done)
    free(P.found)
    free(P.facs)
    free(P.fsrc)
    free(P.fgrp)
    free(P.earls)
    free(P.helds)
    free(P.looses)
    free(P.offs)
    free(P.idx)
    free(P.cs)
    table_free(&P.spacings)
    table_free(&P.groups)
    buf_free(&P.canon)
    buf_free(&P.key)
    buf_free(&P.ident)
    buf_free(&P.spacing)
    buf_free(&P.far)
    buf_free(&P.record)
    free(P.mix_loc)
    free(P.mix_alpha)
    free(P.mix_logs)
    free(P.mix_unread)
    free(P.mix_own)
    free(P.own_nodes)
    free(P.fam)
    free(P.sx)
    free(P.sa)
    free(P.sb)
    free(P.sord)
    free(P.wfam)
    free(P.sing)
    free(P.pkey)
    table_free(&P.singulars)
    table_free(&P.pkeys)
    buf_free(&P.pcanon)
    buf_free(&P.single)


cdef int lone(result_t *r, Store store) except -1:
    """Sites.lone: a family of one site whose rows records do not all ship takes the weights of its own problem, under
    one direct record (M7e11)."""
    cdef group_t *g
    cdef size_t i
    cdef int j
    cdef bint shipped
    cdef buf_t b
    memset(&b, 0, sizeof(buf_t))
    try:
        for i in range(r.ngroups):
            g = &r.groups[i]
            if not g.rows or g.count != 1:
                continue
            shipped = True
            for j in range(g.nrecords):
                if g.record_rows[j] and not store.ships(g.records[j], g.record_length[j]):
                    shipped = False
                    break
            if shipped:
                continue
            b.used = 0  # tables.direct_key
            write_head(&b, b"direct", 6)
            buf_raw(&b, g.canon, g.canon_length)
            buf_tuple(&b, g.k)
            for j in range(g.k):
                buf_int(&b, g.offsets[j])
            buf_int(&b, g.k)
            for j in range(g.nrecords):
                free(g.records[j])
                g.records[j] = NULL
            g.records[0], g.record_length[0] = copied(b.data, b.used), b.used
            g.record_rows[0], g.record_ratio[0], g.record_sets[0] = 0, 0.0, g.nsets
            g.nrecords, g.rows, g.direct, g.weight_class = 1, False, True, 2
    finally:
        buf_free(&b)
    return 0


cdef int run(plan_t *P) except -1 nogil:
    cdef Py_ssize_t i
    q_clear()
    for i in range(P.nout):
        q_arena_output()  # the big values of the last output are gone: only the prelude's stay
        P.now = i
        output(P, i)
        if q_overflowed():
            fail(b"a number past int64")
    return 0


cdef group_t *group_at(Analysis a, Py_ssize_t g) except NULL:
    if not 0 <= g < <Py_ssize_t>a.r.ngroups:
        raise IndexError(f"group {g} of {a.r.ngroups}")
    return &a.r.groups[g]


cdef class Analysis:
    """The sites of a plan of the slice, kept in groups in C arrays that the assembly reads."""

    def __dealloc__(self):
        free_result(&self.r)

    @property
    def count(self):
        """The sites."""
        return self.r.count

    def __len__(self):
        return self.r.ngroups

    def term(self, Py_ssize_t g):
        """The term of the group's sites, or None where they take the kernel as a whole."""
        cdef int t = group_at(self, g).term
        return None if t < 0 else t

    def canon(self, Py_ssize_t g):
        cdef group_t *group = group_at(self, g)
        return PyBytes_FromStringAndSize(<char *>group.canon, group.canon_length)

    def offsets(self, Py_ssize_t g):
        cdef group_t *group = group_at(self, g)
        return tuple([group.offsets[m] for m in range(group.k)])

    def rows(self, Py_ssize_t g):
        return bool(group_at(self, g).rows)

    def records(self, Py_ssize_t g):
        """The keys of the records that the group's weights take, as Sites.records lists them."""
        cdef group_t *group = group_at(self, g)
        cdef int r
        out = []
        for r in range(group.nrecords):
            out.append(PyBytes_FromStringAndSize(<char *>group.records[r], group.record_length[r]))
        return out

    def weight_class(self, Py_ssize_t g):
        return CLASSES[group_at(self, g).weight_class]

    def members(self, Py_ssize_t g):
        """The numbers, outputs, nodes and gaps of the group's sites."""
        cdef group_t *group = group_at(self, g)
        values = np.array(<double[:group.count * group.width]>group.values).reshape(-1, group.width)
        return tuple(values[:, m].copy() for m in range(4))

    def taus(self, Py_ssize_t g):
        """The points in t of the group's held factors with an exponent and of its logged factors, by site."""
        cdef group_t *group = group_at(self, g)
        values = np.array(<double[:group.count * group.width]>group.values).reshape(-1, group.width)
        out = values[:, 4 : 4 + group.held + group.nlogged].astype(complex)
        lifted = np.array([0 < group.tau_lift[m] < AXIS for m in range(group.held + group.nlogged)], bool)
        out.imag[:, lifted] = values[:, group.width - group.tlift :]
        return out

    def imag(self, Py_ssize_t g):
        """The imaginary parts of the points of the group's pairs in u, by site."""
        cdef group_t *group = group_at(self, g)
        values = np.array(<double[:group.count * group.width]>group.values).reshape(-1, group.width)
        return values[:, group.width - group.tlift - group.imag : group.width - group.tlift].copy()

    def left(self):
        """The outputs and nodes of the pairs that T leaves out, by output and node."""
        if not self.r.nleft:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        pairs = np.array(<int64_t[:2 * self.r.nleft]>self.r.left).reshape(-1, 2)
        return pairs[:, 0].copy(), pairs[:, 1].copy()

    def plain(self):
        """Output, node, term and share where C adds the plain rule, as Sites.nodes."""
        if not self.r.nplain:
            return np.zeros((0, 4))
        return np.array(<double[:4 * self.r.nplain]>self.r.plain).reshape(-1, 4)

    def direct(self):
        """The direct record of each family of one site that takes the weights of its own problem."""
        cdef size_t g
        out = []
        for g in range(self.r.ngroups):
            if self.r.groups[g].direct:
                out.append(PyBytes_FromStringAndSize(<char *>self.r.groups[g].records[0], self.r.groups[g].record_length[0]))
        return frozenset(out)

    def void(self):
        """Per node: 1 where the plan zeroes the sample, as Sites.void."""
        if self.r.voids == NULL:
            return np.zeros(self.r.n, np.uint8)
        return np.array(<uint8_t[:self.r.n]>self.r.voids)


cdef int ratio(object x, q_t *out) except -1:
    """A Fraction as q_t: big past int64, in the arena of the analyse."""
    if not (-(2**63) < x.numerator < 2**63 and 0 < x.denominator < 2**63):
        out[0] = q_of_text(f"{x.numerator:x}/{x.denominator:x}".encode())
        good(out[0])
        return 0
    out[0] = q_of(x.numerator, x.denominator)
    return 0


def ratio_ops(texts, stale=False):
    """The operations of the core on two numbers given as "n/d" in base 16, as strs of Fractions: for the tests."""
    cdef void *previous = NULL
    cdef q_t a, b, s
    cdef int64_t whole
    if q_arena_open(MAX_CORE_RATIOS, MAX_RATIO_BITS, &previous):
        raise MemoryError
    try:
        q_clear()
        a, b = q_of_text(texts[0].encode()), q_of_text(texts[1].encode())
        good(a)
        good(b)
        if stale:  # a sum of one output, read in the next
            q_arena_output()
            s = q_add(a, b)
            q_arena_output()
            q_cmp(s, a)
            return ["flag"] if q_overflowed() else []
        out = [str(q_fraction(x)) for x in (q_add(a, b), q_sub(a, b), q_mul(a, b))]
        out.append(str(q_cmp(a, b)))
        whole = q_floor(a)
        out.append("past int64" if q_overflowed() else str(whole))
        whole = q_ceil(a)
        out.append("past int64" if q_overflowed() else str(whole))
        out.append(repr(q_to_double(a)))
        out += [str(q_fraction(x)) for x in (q_tied(a), q_inv(a))]
        out += [str(bool(q_eq(a, b))), str(q_fraction(q_neg(a)))]
        return out
    finally:
        q_arena_close(previous)


def analyse(sites):
    """The sites of every output of a plan of the slice in their groups, from the prelude of a Sites (design 6.3)."""
    cdef void *previous = NULL
    cdef plan_t P
    cdef Analysis out = Analysis()
    cdef double[:, ::1] sigma, tau, window
    cdef const double[:, ::1] sigma_im, tau_im
    cdef double[::1] y
    cdef const double[::1] gr
    cdef const uint8_t[::1] limit
    cdef const double[::1] sampled
    cdef const uint8_t[:, ::1] isfar
    cdef const uint8_t[::1] called, pairable
    cdef int d, m, size
    cdef q_t alpha
    store = stored.store()
    if store is None:
        raise Fallback("pure mode")
    kernel = sites.kernel
    if sites.order > C_ORDERS:
        raise Fallback("an order past LEAVE")
    declared = [f for term in sites.declared for f in term]
    located = list(sites.located)
    if len(located) > MAX_CORE_POINTS or len(declared) > MAX_CORE_POINTS:
        raise Fallback("a kernel past MAX_CORE_POINTS points")
    arrays = [sites.located[p] for p in located]
    n, nout = sites.grid.n, len(sites.y)
    shape = (len(located), nout)
    isfar = np.ascontiguousarray([a[2] for a in arrays], np.uint8).reshape(shape)
    called = np.array([callable(p.at) for p in located] + [False], np.uint8)
    pairable = np.array([sites.pairable(p) for p in located] + [False], np.uint8)
    sigma = np.ascontiguousarray(np.real([a[0] for a in arrays]), float).reshape(shape)
    tau = np.ascontiguousarray(np.real([a[1] for a in arrays]), float).reshape(shape)
    sigma_im = np.ascontiguousarray(np.imag([a[0] for a in arrays]), float).reshape(shape)
    tau_im = np.ascontiguousarray(np.imag([a[1] for a in arrays]), float).reshape(shape)
    window = np.ascontiguousarray([a[3] for a in arrays], float).reshape(shape)
    y = np.ascontiguousarray(sites.y, float)
    limit = np.isin(np.arange(nout), list(sites.limits)).astype(np.uint8)
    gr = np.ascontiguousarray(sites.grid.r, float)
    if np.iscomplexobj(sites.sampled) and np.any(np.imag(sites.sampled) != 0):
        raise Fallback("a complex point")
    sampled = np.ascontiguousarray(np.real(sites.sampled), float)
    supports = [kernel.support_of(term) for term in kernel.terms]
    memset(&P, 0, sizeof(plan_t))
    if q_arena_open(MAX_CORE_RATIOS, MAX_RATIO_BITS, &previous):
        raise MemoryError
    try:
        P.sites, P.store, P.r = <PyObject *>sites, <PyObject *>store, &out.r
        P.n, P.k, P.lattice = n, sites.order, sites.lattice
        P.nout, P.first = nout, sites.first
        P.nterms = len(kernel.terms)
        P.whole = P.nterms > 1 or kernel.value is not None
        P.has_data = bool(sites.data.factors)
        P.partial = any(support != "all" for support in supports)
        P.need_above = "r > y" in {kernel.support, *supports}
        P.need_below = "r < y" in {kernel.support, *supports}
        P.gr, P.sampled = &gr[0], &sampled[0]
        out.r.voids, out.r.n = <uint8_t *>calloc(n + 1, 1), n
        P.nmix = len(sites.mixing)
        P.mix_loc = <int *>malloc(P.nmix * sizeof(int) + 1)
        P.mix_alpha = <q_t *>malloc(P.nmix * sizeof(q_t) + 1)
        P.mix_logs = <int *>malloc(P.nmix * sizeof(int) + 1)
        P.mix_unread = <uint8_t *>malloc(P.nmix + 1)
        P.mix_own = <uint8_t *>malloc(P.nmix + 1)
        P.own_nodes = <int64_t *>malloc((P.nmix + 1) * sizeof(int64_t))
        P.fam = <fac_t *>malloc((P.nmix + 1) * sizeof(fac_t))
        P.sx = <q_t *>malloc((P.nmix + 2) * sizeof(q_t))
        P.sa = <int *>malloc((P.nmix + 2) * sizeof(int))
        P.sb = <int *>malloc((P.nmix + 2) * sizeof(int))
        P.sord = <int *>malloc((P.nmix + 2) * sizeof(int))
        P.wfam = <fac_t *>malloc((P.nmix + 2) * sizeof(fac_t))
        if out.r.voids == NULL or P.mix_loc == NULL or P.mix_alpha == NULL or P.mix_logs == NULL:
            raise MemoryError
        if P.mix_unread == NULL or P.fam == NULL or P.sx == NULL or P.sa == NULL or P.sb == NULL:
            raise MemoryError
        if P.sord == NULL or P.wfam == NULL or P.mix_own == NULL or P.own_nodes == NULL:
            raise MemoryError
        P.term_decl = <int *>malloc((P.nterms + 1) * sizeof(int))
        P.term_support = <int *>malloc(P.nterms * sizeof(int) + 1)
        if P.term_decl == NULL or P.term_support == NULL:
            raise MemoryError
        P.term_decl[0] = 0
        for t in range(P.nterms):
            P.term_decl[t + 1] = P.term_decl[t] + len(sites.declared[t])
            P.term_support[t] = {"all": ALL, "r > y": ABOVE, "r < y": BELOW}[supports[t]]
        P.h, P.t0, P.eps = sites.grid.h, sites.grid.t0, sites.eps
        P.shaping = EXP_SHAPE if isinstance(sites.grid, Log | Atomic) else 0
        P.shaping = DE_SHAPE if isinstance(sites.grid, DoubleExp) else P.shaping
        P.r0 = sites.grid.r0 if P.shaping == DE_SHAPE else 0.0
        P.axis_limit = sites.axis_limit
        P.affine = sites.affine
        ratio(sites.shift, &P.shift)
        ratio(sites.ends[0], &P.start)
        P.reach = q_of_double(sites.real_reach)
        P.split = -1 if sites.split_reach is None else sites.split_reach
        P.y, P.limit = &y[0], &limit[0]
        P.nloc, P.ndecl = len(located), len(declared)
        P.sigma = &sigma[0, 0] if P.nloc else NULL
        P.tau = &tau[0, 0] if P.nloc else NULL
        P.sigma_im = &sigma_im[0, 0] if P.nloc else NULL
        P.tau_im = &tau_im[0, 0] if P.nloc else NULL
        P.window = &window[0, 0] if P.nloc else NULL
        P.isfar = &isfar[0, 0] if P.nloc else NULL
        P.called = &called[0]
        P.pairable = &pairable[0]
        size = P.size = 2 * max(len(term) for term in sites.declared) + 2  # the groups, the new hosts and the ends
        P.decl_loc = <int *>malloc(P.ndecl * sizeof(int) + 1)
        P.decl_alpha = <q_t *>malloc(P.ndecl * sizeof(q_t) + 1)
        P.decl_odd = <uint8_t *>malloc(P.ndecl + 1)
        P.decl_logs = <int *>malloc(P.ndecl * sizeof(int) + 1)
        P.decl_kern = <uint8_t *>malloc(P.ndecl + 1)
        P.pos = <q_t *>malloc(P.nloc * sizeof(q_t) + 1)
        P.plift = <double *>malloc(P.nloc * sizeof(double) + 1)
        P.pfar = <uint8_t *>malloc(P.nloc + 1)
        P.farl = <int *>malloc(P.ndecl * sizeof(int) + 1)
        P.pdist = <uint8_t *>malloc(P.nloc + 1)
        P.psent = <uint8_t *>malloc(P.nloc + 1)
        P.dpl = <place_t *>malloc(size * sizeof(place_t))
        P.dist = <int *>malloc(size * sizeof(int))
        P.near = <int *>malloc(size * sizeof(int))
        P.known = <q_t *>malloc((P.nloc + 1) * sizeof(q_t))
        P.kinks = <q_t *>malloc((P.nloc + 1) * sizeof(q_t))
        P.pl = <place_t *>malloc(size * sizeof(place_t))
        P.left = <int64_t *>malloc((P.nloc * (P.nterms + 1) + 3) * sizeof(int64_t))  # with an anchor per term
        P.inner = <int *>malloc(size * sizeof(int))
        P.outer = <int *>malloc(size * sizeof(int))
        P.ordered = <int *>malloc(size * sizeof(int))
        P.earlier, P.cut = <uint8_t *>malloc(size), <uint8_t *>malloc(size)
        P.gone = <uint8_t *>malloc(<size_t>size * size)
        P.later = <int *>malloc(size * sizeof(int))
        P.leftl = <int *>malloc(size * sizeof(int))
        P.earl = <int *>malloc(size * sizeof(int))
        P.held = <int *>malloc(size * sizeof(int))
        P.beyond = <int *>malloc(size * sizeof(int))
        P.plain = <int *>malloc(size * sizeof(int))
        P.loose = <int *>malloc(3 * size * sizeof(int))
        P.bad = <int64_t *>malloc(3 * size * sizeof(int64_t))
        P.nodes = <int64_t *>malloc((max(C_COUNT, n) + 1) * sizeof(int64_t))
        P.snap = <int64_t *>malloc(C_COUNT * sizeof(int64_t))
        P.done = <done_t *>malloc(size * sizeof(done_t))
        P.mv, P.moved = <uint8_t *>malloc(size), <int *>malloc(size * sizeof(int))
        if P.decl_loc == NULL or P.decl_alpha == NULL or P.decl_odd == NULL or P.decl_logs == NULL:
            raise MemoryError
        if P.decl_kern == NULL:
            raise MemoryError
        if P.pos == NULL or P.plift == NULL or P.known == NULL or P.kinks == NULL:
            raise MemoryError
        if P.pfar == NULL or P.farl == NULL or P.pdist == NULL or P.dpl == NULL or P.dist == NULL or P.near == NULL:
            raise MemoryError
        if P.psent == NULL:
            raise MemoryError
        if P.pl == NULL or P.left == NULL or P.inner == NULL or P.outer == NULL or P.ordered == NULL:
            raise MemoryError
        if P.earlier == NULL or P.cut == NULL or P.gone == NULL or P.later == NULL or P.leftl == NULL:
            raise MemoryError
        if P.earl == NULL or P.held == NULL or P.beyond == NULL or P.plain == NULL or P.loose == NULL:
            raise MemoryError
        if P.bad == NULL or P.nodes == NULL or P.snap == NULL or P.done == NULL:
            raise MemoryError
        if P.mv == NULL or P.moved == NULL:
            raise MemoryError
        index = {p: m for m, p in enumerate(located)}
        for d in range(P.ndecl):
            power = declared[d][0]
            alpha = q_of_double(float(power.alpha))
            if not q_valid(alpha):
                fail(b"a number past int64")
            P.decl_loc[d], P.decl_alpha[d], P.decl_odd[d] = index[power], alpha, bool(power.odd)
            P.decl_logs[d], P.decl_kern[d] = power.logs, declared[d][1]
        for m, power in enumerate(sites.mixing):  # Sites.mixing: the data's extra families, then the kernel's
            ratio(family(power, Fraction(0)).alpha, &P.mix_alpha[m])
            P.mix_loc[m], P.mix_logs[m] = index[power], power.logs
            P.mix_unread[m] = power.alpha <= 0 or bool(power.logs)
            P.mix_own[m] = power in sites.own
        with nogil:
            run(&P)
        lone(&out.r, <Store>store)
    finally:
        free_plan(&P)
        q_arena_close(previous)
    return out
