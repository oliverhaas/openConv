# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The weights and C of a plan of the slice in C (core design of 2026-11-01, Section 6): rule() of trapezoid, ported."""

from libc.math cimport fabs, floor, frexp, isfinite, ldexp, pow
from libc.stdint cimport int64_t, uint32_t
from libc.stdlib cimport calloc, free, malloc

import numpy as np

from openconv._core import Fallback
from openconv._core.ratio cimport q_to_double
from openconv._core.sites cimport Analysis, group_t, result_t
from openconv._core.store cimport Store, record_free, record_t

from openconv._core.sites import CLASSES
from openconv._core.store import ORIGINS
from openconv.weights import stored
from openconv.weights.tables import BIG, DEGREE, REFERENCE, ROWS, TINY

cdef double C_TINY = TINY
cdef double C_BIG = BIG
cdef int64_t C_REFERENCE = REFERENCE
cdef int64_t C_LAST = ROWS - 1 - DEGREE  # the last first row of an interpolation
cdef int C_NODES = DEGREE + 1

cdef enum:
    DONE = 0
    POWER = 1
    SIZES = 2
    NOT_FINITE = 3

REASONS = (None, "a power of h past the doubles", "sizes past the doubles", "values that are not finite")


cdef class Assembly:
    """The entries of C from the sites, the node weights and left-out pairs of T, and the counts of the report."""

    cdef readonly object rows, cols, values, numbers, terms, weights, pairs, classes, origins


ctypedef struct work_t:
    result_t *r
    record_t *records  # each once: the rows record of a group with rows, else its weight record
    size_t *which  # the record of each group
    const double *coefficient  # by entry
    const double *dphi  # by node
    const double *scale  # by output
    const double *grid_r  # by node
    double h
    int64_t *rows
    int64_t *cols
    double *values


cdef inline bint normal(double x) noexcept nogil:
    return C_TINY <= fabs(x) <= C_BIG


cdef inline double sign(double x) noexcept nogil:
    return (x > 0) - (x < 0)


cdef int sizes(group_t *g, double gap, double *size) noexcept nogil:
    """tables.sizes at one gap in double, or SIZES where a factor or a partial product leaves the normal floats."""
    cdef double m = 1.0, ratio, factor
    cdef int f
    for f in range(g.far):
        ratio = q_to_double(g.far_factors[f].at)
        factor = pow(fabs(ratio * gap), q_to_double(g.far_factors[f].alpha))
        factor = factor * (-sign(ratio) if g.far_factors[f].odd else 1.0)
        m = m * factor
        if not normal(factor) or not normal(m):
            return SIZES
    size[0] = m
    return DONE


cdef void interpolated(group_t *g, record_t *rows, double gap, double size, double *w) noexcept nogil:
    """tables.batch at one gap without logs: size times the Lagrange basis on nodes 0 to 5 applied to the rows."""
    cdef double basis[8]
    cdef double x = 1 / gap, at = <double>(C_REFERENCE * rows.i[0]) * x, t, product, total
    cdef int64_t start = <int64_t>floor(at) - 2
    cdef int a, b, s
    cdef bint first
    start = min(max(start, 0), C_LAST)
    t = at - <double>start
    for a in range(C_NODES):
        first = True
        product = 0.0
        for b in range(C_NODES):
            if b != a:
                if first:
                    product, first = (t - b) / <double>(a - b), False
                else:
                    product = product * ((t - b) / <double>(a - b))
        basis[a] = product
    for s in range(g.k):
        total = 0.0
        for a in range(C_NODES):
            total = total + basis[a] * rows.d[(start + a) * g.k + s]
        w[s] = size * total


cdef int assemble_group(work_t *W, group_t *g, record_t *record, size_t *entry, double *w) noexcept nogil:
    """The entries of a group's sites, as rule() forms them: step times the weight times u, the exponents apart."""
    cdef double v = pow(W.h, 1.0 + g.p), m0, size, d, value, u, mass
    cdef int e0, twos, e, ue, we, fe, l, m
    cdef size_t s
    cdef int64_t i, j
    cdef const double *row
    if not C_TINY <= v <= C_BIG:
        return POWER
    m0 = frexp(v, &e0)
    twos = 0 if g.rows else <int>record.i[0]
    for s in range(g.count):
        row = g.values + s * g.width
        i = <int64_t>row[1]
        if g.rows:
            if sizes(g, row[3], &size) != DONE:
                return SIZES
            interpolated(g, record, row[3], size, w)
        for m in range(g.k):
            j = <int64_t>row[2] + g.offsets[m]
            mass = frexp(W.coefficient[entry[0]], &e)  # Sites.smooth: the held factors are 1 on a uniform grid
            mass = mass * frexp(W.dphi[j], &fe)
            e += fe
            mass = mass * frexp(W.scale[i], &fe)
            e += fe
            for l in range(g.loose):
                d = W.grid_r[j] - row[4 + g.held + l]
                value = pow(fabs(d), g.loose_alpha[l])
                if g.loose_odd[l]:
                    value = value * sign(d)
                mass = mass * frexp(value, &fe)
                e += fe
            u = ldexp(mass, e)
            if not isfinite(u):
                return NOT_FINITE
            mass = m0 * frexp(w[m] if g.rows else record.d[m], &we)
            mass = mass * frexp(u, &ue)
            value = ldexp(mass, we + ue + e0 + twos)
            if not isfinite(value):
                return NOT_FINITE
            W.rows[entry[0]], W.cols[entry[0]], W.values[entry[0]] = i, j, value
            entry[0] += 1
    return DONE


cdef int run(work_t *W) noexcept nogil:
    cdef size_t g, entry = 0
    cdef int code = DONE
    cdef double w[32]
    for g in range(W.r.ngroups):
        code = assemble_group(W, &W.r.groups[g], &W.records[W.which[g]], &entry, w)
        if code != DONE:
            break
    return code


cdef int fetch(Store store, group_t *g, record_t *out) except -1:
    """The record of a group from the store, whose origin code it returns; Fallback on a miss or a record of another
    size."""
    cdef int origin
    cdef uint32_t doubles = ROWS * g.k if g.rows else g.k
    cdef int j
    for j in range(g.loose):
        if g.loose_logs[j]:
            raise Fallback("log factors")
    if g.nsets > 1:
        raise Fallback("log factors")
    origin = store.fetch(g.key, g.key_length, out)
    if origin == 0 or out.ints < 1 or out.doubles != doubles:
        raise Fallback("a record the store lacks")
    return origin


cdef tuple left_out(Analysis analysis, Py_ssize_t outputs, double[::1] weights):
    """Sites.left_out: the nodes that every output leaves out weigh 0 and leave the pairs."""
    cdef result_t *r = &analysis.r
    cdef Py_ssize_t n = weights.shape[0]
    cdef int64_t[::1] counts = np.zeros(n, np.int64)
    cdef int64_t[:, ::1] pairs
    cdef size_t p, kept = 0
    cdef int64_t j
    with nogil:
        for p in range(r.nleft):
            counts[r.left[2 * p + 1]] += 1
        for p in range(r.nleft):
            kept += counts[r.left[2 * p + 1]] != outputs
    pairs = np.empty((kept, 2), np.int64)
    with nogil:
        kept = 0
        for p in range(r.nleft):
            j = r.left[2 * p + 1]
            if counts[j] != outputs:
                pairs[kept, 0], pairs[kept, 1] = r.left[2 * p], j
                kept += 1
        for j in range(n):
            if counts[j] == outputs:
                weights[j] = 0.0
    return weights.base, pairs.base


def assemble(sites, Analysis analysis not None):
    """C from the weights of every site of the analysis, and T's node weights and left-out pairs (design 6.4)."""
    cdef result_t *r = &analysis.r
    cdef work_t W
    cdef record_t *records = NULL
    cdef size_t *which = NULL
    cdef size_t g, total = 0, e = 0, s, nrecords = 0
    cdef int code, m
    cdef int64_t[::1] rows, cols, numbers, terms
    cdef double[::1] values, weights
    cdef const double[::1] coefficient, dphi, scale, grid_r
    cdef group_t *group
    cdef Store store = stored.store()
    if store is None:
        raise Fallback("pure mode")
    grid, n = sites.grid, sites.grid.n
    for g in range(r.ngroups):
        total += r.groups[g].count * r.groups[g].k
    rows, cols, values = np.empty(total, np.int64), np.empty(total, np.int64), np.empty(total)
    numbers, terms = np.empty(total, np.int64), np.empty(total, np.int64)
    for g in range(r.ngroups):  # the outputs and nodes of the entries, for one call of the coefficient
        group = &r.groups[g]
        for s in range(group.count):
            for m in range(group.k):
                rows[e] = <int64_t>group.values[s * group.width + 1]
                cols[e] = <int64_t>group.values[s * group.width + 2] + group.offsets[m]
                numbers[e] = <int64_t>group.values[s * group.width]
                terms[e] = group.term
                e += 1
    y, r_nodes = np.asarray(sites.y, float), np.asarray(grid.r, float)
    found, kernel = np.empty(total), sites.kernel
    for t in np.unique(terms.base):  # one call per term, and the kernel as a whole where Sites.merge joined them
        at = terms.base == t
        try:
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                v = (kernel if t < 0 else kernel.terms[t].coefficient_at)(y[rows.base[at]], r_nodes[cols.base[at]])
        except ValueError as err:
            raise Fallback("a coefficient the core cannot take") from err
        found[at] = v
    coefficient = found
    with np.errstate(all="ignore"):
        dphi = np.ascontiguousarray(np.broadcast_to(grid.map.dphi(grid.t), (n,)), float)
        weights = np.array(np.broadcast_to(grid.h * grid.map.dphi(grid.t) * sites.data(grid.r), (n,)), float)
    scale = np.ascontiguousarray(sites.scale, float)
    grid_r = np.ascontiguousarray(r_nodes)
    records = <record_t *>calloc(r.ngroups + 1, sizeof(record_t))
    which = <size_t *>malloc((r.ngroups + 1) * sizeof(size_t))
    try:
        if records == NULL or which == NULL:
            raise MemoryError
        keys, origins = {}, {}
        for rows_first in (True, False):  # Sites.records: the rows keys, then the weight keys, each once
            for g in range(r.ngroups):
                group = &r.groups[g]
                if bool(group.rows) != rows_first:
                    continue
                key = group.key[:group.key_length]
                if key not in keys:
                    code = fetch(store, group, &records[nrecords])
                    keys[key] = nrecords
                    nrecords += 1
                    origins[ORIGINS[code]] = origins.get(ORIGINS[code], 0) + 1
                which[g] = keys[key]
        W.r, W.records, W.which, W.h = r, records, which, grid.h
        W.coefficient = &coefficient[0] if total else NULL
        W.dphi, W.scale, W.grid_r = &dphi[0], &scale[0], &grid_r[0]
        W.rows = &rows[0] if total else NULL
        W.cols = &cols[0] if total else NULL
        W.values = &values[0] if total else NULL
        with nogil:
            code = run(&W)
        if code != DONE:
            raise Fallback(REASONS[code])
    finally:
        if records != NULL:
            for g in range(nrecords + 1):
                record_free(&records[g])
        free(records)
        free(which)
    out = Assembly()
    out.rows, out.cols, out.values = rows.base, cols.base, values.base
    out.numbers, out.terms = numbers.base, terms.base
    out.weights, out.pairs = left_out(analysis, len(sites.y), weights)
    classes = {}
    for g in range(r.ngroups):
        name = CLASSES[r.groups[g].weight_class]
        classes[name] = classes.get(name, 0) + r.groups[g].count
    out.classes, out.origins = classes, origins
    return out
