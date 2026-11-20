from libc.stdint cimport int64_t, uint8_t

from openconv._core.ratio cimport q_t


cdef enum:
    LOGGED = 8  # the logged factors of a site at most: MAX_LOG_SETS lets it hold 6
    PAIR = 1  # Place.kind, 0 on the axis
    SENT = 2
    SHAPED = 3
    AXIS = 4


ctypedef struct far_t:
    double alpha
    double at  # over the gap
    bint odd
    int logs


ctypedef struct group_t:
    int term
    int k
    int64_t *offsets
    uint8_t *canon  # encode(problem.canon()) of the group's first site
    size_t canon_length
    bint rows
    bint direct  # a family of one site whose rows do not ship, from its own problem: lone()
    uint8_t *key  # the rows key of a group with rows, else the weights key
    size_t key_length
    int kind  # 0 universal, 1 outside, 2 boundary, 3 later
    int weight_class  # 0 table in n, 1 universal, 2 per site, 3 mixed, 4 per site, Euler-Maclaurin, 5 folded
    int far
    far_t *far_factors  # the far points over the gap, for tables.sizes
    double p  # the sum of the held exponents, as Group.p
    int held
    double *held_alpha  # the held exponents that are not 0
    int loose
    double *loose_alpha
    uint8_t *loose_odd
    uint8_t *loose_logs
    uint8_t *loose_pair  # a pair whose point is complex
    int imag  # the pairs in u
    uint8_t *tau_lift  # per held column with an exponent, then per logged column: Place.kind, 0 real to 4 axis
    int tlift  # the lifted columns but axis ones, whose imaginary parts end the values of each site
    int nlogged  # the factors of Problem.logged, their logs, and |at| over the gap of a group with rows
    int top[LOGGED]
    double shift[LOGGED]
    int nsets  # the tuples of tables.powers
    int nrecords  # one per tuple for a group with rows, else one
    uint8_t **records  # the record keys, as Sites.records lists them
    size_t *record_length
    uint8_t *record_rows
    double *record_ratio  # gap(q) over the gap of the group's problem, for a rows record
    int *record_sets  # the sets of a weight record
    int width  # per site: number, output, base, gap, held and logged points in t, loose in r, Im of pairs, then lifts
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
    uint8_t *voids  # per node: 1 where the plan zeroes the sample, as Sites.void
    Py_ssize_t n


cdef class Analysis:
    cdef result_t r
