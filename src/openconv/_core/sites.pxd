from libc.stdint cimport int64_t, uint8_t

from openconv._core.ratio cimport q_t


ctypedef struct far_t:
    q_t alpha
    q_t at  # over the gap
    bint odd


ctypedef struct group_t:
    int term
    int k
    int64_t *offsets
    uint8_t *canon  # encode(problem.canon()) of the group's first site
    size_t canon_length
    bint rows
    uint8_t *key  # the rows key of a group with rows, else the weights key
    size_t key_length
    int kind  # 0 universal, 1 outside, 2 boundary, 3 later
    int weight_class  # 0 table in n, 1 universal, 2 per site
    int far
    far_t *far_factors  # the far points over the gap, for tables.sizes
    double p  # the sum of the held exponents, as Group.p
    int held
    double *held_alpha  # the held exponents that are not 0
    int loose
    double *loose_alpha
    uint8_t *loose_odd
    int width  # per site: number, output, base, gap, the held points in t, then the loose points in r
    double *values
    size_t count
    size_t capacity


ctypedef struct result_t:
    group_t *groups
    size_t ngroups
    size_t cgroups
    int64_t *left  # (output, node) of every left-out pair
    size_t nleft
    size_t cleft
    double *plain  # (output, node, term, share) where C adds the plain rule
    size_t nplain
    size_t cplain
    size_t count  # the sites


cdef class Analysis:
    cdef result_t r
