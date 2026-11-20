# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The weights and C of a plan of the slice in C (core design of 2026-11-01, Section 6): rule() of trapezoid, ported."""

from libc.math cimport fabs, floor, frexp, hypot, isfinite, ldexp, log, pow
from libc.stdint cimport int64_t, uint8_t, uint32_t
from libc.stdlib cimport calloc, free, malloc

import math

import numpy as np

from openconv._core import Fallback
from openconv._core.kernel cimport npow
from openconv._core.sites cimport AXIS, LOGGED, Analysis, group_t, result_t
from openconv._core.store cimport Store, record_free, record_t

from openconv._core.sites import CLASSES
from openconv._core.store import ORIGINS
from openconv.trapezoid import axis_column, sent_column
from openconv.weights import mixed, stored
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

RATIOS = 1 << 18  # the ratios of a mapped grid that one call of Map.ratio takes
REASONS = (None, "a power of h past the doubles", "sizes past the doubles", "values that are not finite")


cdef class Assembly:
    """The entries of C from the sites, the node weights and left-out pairs of T, and the counts of the report."""

    cdef readonly object rows, cols, values, numbers, terms, weights, pairs, classes, origins


ctypedef struct work_t:
    result_t *r
    record_t *records  # each once, as Sites.records lists them
    size_t *which  # the records of each group, from first
    size_t *first
    const double *coefficient  # by entry
    const double *dphi  # by node
    const double *scale  # by output
    const double *grid_r  # by node
    double h
    double ell  # log(h): ell_c of Sites.logs on a uniform grid
    const double *ratios  # by entry, the held and then the logged columns of Map.ratio; NULL on a uniform grid
    size_t at  # the ratios of the next entry
    double *scratch  # 3 nsets k doubles of the largest group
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
        ratio = g.far_factors[f].at
        factor = pow(fabs(ratio * gap), g.far_factors[f].alpha)
        factor = factor * (-sign(ratio) if g.far_factors[f].odd else 1.0)
        m = m * factor
        if not normal(factor) or not normal(m):
            return SIZES
    size[0] = m
    return DONE


cdef void interpolated(group_t *g, record_t *rows, double x, double size, double *w) noexcept nogil:
    """tables.batch for one reduced problem at x = 1 / (ratio gap): size times the Lagrange basis on nodes 0 to 5
    applied to the rows."""
    cdef double basis[8]
    cdef double at = <double>(C_REFERENCE * rows.i[0]) * x, t, product, total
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


cdef inline int64_t comb(int n, int k) noexcept nogil:
    """math.comb for the few logs of a factor."""
    cdef int64_t out = 1
    cdef int j
    for j in range(k):
        out = out * (n - j) // (j + 1)
    return out


cdef inline int index_of(const group_t *g, const int *p) noexcept nogil:
    """The place of the tuple p in tables.powers."""
    cdef int c, out = 0
    for c in range(g.nlogged):
        out = out * (g.top[c] + 1) + p[c]
    return out


cdef inline bint advance(const int *low, const int *high, int *p, int n) noexcept nogil:
    """p to the next tuple of itertools.product from low to high, the last index fastest; False after the last."""
    cdef int c
    for c in range(n - 1, -1, -1):
        if p[c] < high[c]:
            p[c] += 1
            return True
        p[c] = low[c]
    return False


cdef void with_logs(
    work_t *W, group_t *g, const double *sets, bint turned, const double *ell, double *w,
) noexcept nogil:
    """Sites.logs: w = sum over p of set p times prod_c ell_c^p_c, ell of node m at ell[m nlogged + c], or log(h)
    where ell is NULL. Where turned, set p is the binomials of p times set top - p, as tables.batch returns it."""
    cdef int p[LOGGED]
    cdef int rest[LOGGED]
    cdef int zero[LOGGED]
    cdef int c, m, j = 0
    cdef double power, binomial
    cdef const double *own
    for m in range(g.k):
        w[m] = 0.0
    for c in range(g.nlogged):
        p[c], zero[c] = 0, 0
    while True:
        binomial = 1.0
        for c in range(g.nlogged):
            rest[c] = g.top[c] - p[c]
            binomial = binomial * <double>comb(g.top[c], p[c])
        own = sets + (index_of(g, rest) if turned else j) * g.k
        for m in range(g.k):
            power = 1.0
            for c in range(g.nlogged):
                power = power * npow(W.ell if ell == NULL else ell[m * g.nlogged + c], p[c])
            w[m] = w[m] + ((binomial * own[m]) if turned else own[m]) * power
        j += 1
        if not advance(zero, g.top, p, g.nlogged):
            return


cdef int batch(
    work_t *W, group_t *g, const size_t *recs, double gap, const double *ell, double *w, int *twos,
) noexcept nogil:
    """tables.batch at one gap and Sites.logs: each reduced problem's rows or first weight set, scaled to the largest
    power of 2, turned to unit 1 by the shifts log(|a_c| gap), then w and that power apart."""
    cdef double *sets = W.scratch
    cdef double *out = W.scratch + g.nsets * g.k
    cdef double size = 0.0, c
    cdef double shift[LOGGED]
    cdef int p[LOGGED]
    cdef int b[LOGGED]
    cdef int low[LOGGED]
    cdef int zero[LOGGED]
    cdef int j, m, f, common = 0
    cdef record_t *R
    if sizes(g, gap, &size) != DONE:
        return SIZES
    for j in range(g.nrecords):
        if not g.record_rows[j]:
            common = max(common, <int>W.records[recs[j]].i[0])
    for j in range(g.nrecords):
        R = &W.records[recs[j]]
        if g.record_rows[j]:
            interpolated(g, R, 1 / (g.record_ratio[j] * gap), size, sets + j * g.k)
            for m in range(g.k):
                sets[j * g.k + m] = ldexp(sets[j * g.k + m], -common)
        else:
            for m in range(g.k):
                sets[j * g.k + m] = ldexp(R.d[m], <int>R.i[0] - common)
    for f in range(g.nlogged):
        shift[f] = log(g.shift[f] * gap) if g.shift[f] != 0 else 0.0
        p[f], zero[f] = 0, 0
    j = 0
    while True:
        for f in range(g.nlogged):
            low[f] = 0 if g.shift[f] != 0 else p[f]
            b[f] = low[f]
        for m in range(g.k):
            out[j * g.k + m] = 0.0
        while True:
            c = 1.0
            for f in range(g.nlogged):
                if g.shift[f] != 0:
                    c = c * (<double>comb(p[f], b[f]) * npow(shift[f], p[f] - b[f]))
            for m in range(g.k):
                out[j * g.k + m] = out[j * g.k + m] + c * sets[index_of(g, b) * g.k + m]
            if not advance(low, p, b, g.nlogged):
                break
        j += 1
        if not advance(zero, g.top, p, g.nlogged):
            break
    with_logs(W, g, out, True, ell, w)
    twos[0] = common
    return DONE


cdef int assemble_group(work_t *W, group_t *g, const size_t *recs, size_t *entry) noexcept nogil:
    """The entries of a group's sites, as rule() forms them: step times the weight times u, the exponents apart."""
    cdef double v = pow(W.h, 1.0 + g.p), m0, d, size, value, u, mass
    cdef double *w = W.scratch + 2 * g.nsets * g.k
    cdef double *ell = W.scratch + 3 * g.nsets * g.k if W.ratios != NULL and g.nlogged > 0 else NULL
    cdef int e0, twos = 0, e, ue, we, fe, l, m, c, code, pair
    cdef size_t columns = g.held + g.nlogged
    cdef size_t s
    cdef int64_t i, j
    cdef const double *row
    if not C_TINY <= v <= C_BIG:
        return POWER
    m0 = frexp(v, &e0)
    if not g.rows:  # the same weights at every site
        twos = <int>W.records[recs[0]].i[0]
        if ell == NULL:
            with_logs(W, g, W.records[recs[0]].d, False, NULL, w)
    for s in range(g.count):
        row = g.values + s * g.width
        i = <int64_t>row[1]
        if ell != NULL:  # Sites.logs: log(h |ratio|) at each node and logged point
            for m in range(g.k):
                for c in range(g.nlogged):
                    ell[m * g.nlogged + c] = log(W.h * fabs(W.ratios[W.at + m * columns + g.held + c]))
        if g.rows:
            code = batch(W, g, recs, row[3], ell, w, &twos)
            if code != DONE:
                return code
        elif ell != NULL:
            with_logs(W, g, W.records[recs[0]].d, False, ell, w)
        for m in range(g.k):
            j = <int64_t>row[2] + g.offsets[m]
            mass = frexp(W.coefficient[entry[0]], &e)
            mass = mass * frexp(W.dphi[j], &fe)
            e += fe
            mass = mass * frexp(W.scale[i], &fe)
            e += fe
            if W.ratios != NULL:  # Sites.smooth: the held factors, which are 1 on a uniform grid
                for c in range(g.held):  # an axis column holds its power already, as axis_column
                    if g.tau_lift[c] == AXIS:
                        mass = mass * frexp(W.ratios[W.at + c], &fe)
                    else:
                        mass = mass * frexp(pow(fabs(W.ratios[W.at + c]), g.held_alpha[c]), &fe)
                    e += fe
                W.at += columns
            pair = 0
            for l in range(g.loose):
                d = W.grid_r[j] - row[4 + g.held + g.nlogged + l]
                size = fabs(d)
                if g.loose_pair[l]:  # |r - sigma| at a complex sigma, whose imaginary part follows the loose columns
                    size = hypot(d, row[4 + g.held + g.nlogged + g.loose + pair])
                    pair += 1
                value = pow(size, g.loose_alpha[l])
                if g.loose_odd[l]:
                    value = value * sign(d)
                if g.loose_logs[l]:  # Power.of
                    value = value * npow(log(size), g.loose_logs[l])
                    if g.loose_alpha[l] > 0 and size == 0:
                        value = 0.0
                mass = mass * frexp(value, &fe)
                e += fe
            u = ldexp(mass, e)
            if not isfinite(u):
                return NOT_FINITE
            mass = m0 * frexp(w[m], &we)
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
    for g in range(W.r.ngroups):
        code = assemble_group(W, &W.r.groups[g], &W.which[W.first[g]], &entry)
        if code != DONE:
            break
    return code


cdef int fetch(Store store, group_t *g, int j, record_t *out) except -1:
    """Record j of a group from the store, whose origin code it returns; Fallback on a miss, a record of another size or
    mixed weights whose amplification, their last double, passes mixed.GUARD."""
    cdef int origin
    cdef uint32_t doubles = ROWS * g.k if g.record_rows[j] else g.record_sets[j] * g.k + (g.weight_class == 3)
    origin = store.fetch(g.records[j], g.record_length[j], out)
    if origin == 0 or out.ints < 1 or out.doubles != doubles:
        raise Fallback("a record the store lacks")
    if g.weight_class == 3 and out.d[doubles - 1] > mixed.GUARD:
        raise Fallback("mixed weights past the guard")
    return origin


def wanting(Analysis analysis):
    """The first output of each group with a record that the store lacks, sorted and each once: a group's records
    follow from its first site."""
    cdef Store store = stored.store()
    cdef result_t *r = &analysis.r
    cdef group_t *group
    cdef record_t found
    cdef size_t g
    cdef int j
    out = set()
    for g in range(r.ngroups):
        group = &r.groups[g]
        for j in range(group.nrecords):
            if store.fetch(group.records[j], group.record_length[j], &found) == 0:
                out.add(int(group.values[1]))
                break
            record_free(&found)
    return sorted(out)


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
    cdef size_t *first = NULL
    cdef double *scratch = NULL
    cdef size_t g, total = 0, e = 0, s, nrecords = 0, listed = 0, most = 1, nratios = 0, filled = 0, lo, step
    cdef int code, m, j, c, im
    cdef int64_t[::1] rows, cols, numbers, terms
    cdef double[::1] values, weights, tnode, tau, tau_im, alphas
    cdef uint8_t[::1] lifts
    cdef const double[::1] coefficient, dphi, scale, grid_r, grid_t, ratios
    cdef group_t *group
    cdef Store store = stored.store()
    if store is None:
        raise Fallback("pure mode")
    grid, n, affine = sites.grid, sites.grid.n, sites.affine
    for g in range(r.ngroups):
        group = &r.groups[g]
        total += group.count * group.k
        listed += group.nrecords
        most = max(most, <size_t>(3 * group.nsets * group.k + group.k * group.nlogged))
        nratios += 0 if affine else group.count * group.k * (group.held + group.nlogged)
    rows, cols, values = np.empty(total, np.int64), np.empty(total, np.int64), np.empty(total)
    numbers, terms = np.empty(total, np.int64), np.empty(total, np.int64)
    tnode, tau, grid_t = np.empty(nratios), np.empty(nratios), np.asarray(grid.t, float)
    tau_im, lifts, alphas = np.zeros(nratios), np.zeros(nratios, np.uint8), np.zeros(nratios)
    for g in range(r.ngroups):  # the outputs and nodes of the entries, for one call of the coefficient
        group = &r.groups[g]
        for s in range(group.count):
            for m in range(group.k):
                rows[e] = <int64_t>group.values[s * group.width + 1]
                cols[e] = <int64_t>group.values[s * group.width + 2] + group.offsets[m]
                numbers[e] = <int64_t>group.values[s * group.width]
                terms[e] = group.term
                if not affine:  # the points of Map.ratio: the node in t and each held and logged point
                    im = group.width - group.tlift
                    for c in range(group.held + group.nlogged):
                        tnode[filled], tau[filled] = grid_t[cols[e]], group.values[s * group.width + 4 + c]
                        lifts[filled] = group.tau_lift[c]
                        if c < group.held:
                            alphas[filled] = group.held_alpha[c]
                        if 0 < group.tau_lift[c] < AXIS:
                            tau_im[filled] = group.values[s * group.width + im]
                            im += 1
                        filled += 1
                e += 1
    table, step = np.empty(nratios), <size_t>RATIOS
    kinds = lifts.base
    lifted, axial = (kinds != 0) & (kinds != AXIS), kinds == AXIS
    with np.errstate(all="ignore"):
        for lo in range(0, nratios, step):
            part = slice(lo, lo + step)
            if not lifted[part].any():
                table[part] = grid.map.ratio(tnode.base[part], tau.base[part])
                continue
            here, real = lifted[part], ~lifted[part]  # Sites.smooth: real points for real columns, |ratio| for lifts
            z = np.empty(np.count_nonzero(here), complex)
            z.real, z.imag = tau.base[part][here], tau_im.base[part][here]
            got = np.empty(here.size)
            got[real] = grid.map.ratio(tnode.base[part][real], tau.base[part][real])
            got[here] = np.abs(grid.map.ratio(tnode.base[part][here], z))
            sent = kinds[part][here] == 2  # Sites.smooth: sqrt(|ratio| / |t - tau|) for a real point off the axis
            got[here] = np.where(sent, np.sqrt(got[here] / np.abs(tnode.base[part][here] - z)), got[here])
            shaped = kinds[part][here] == 3  # and sent_column's base for one whose shape W holds, raised to alpha below
            if shaped.any():
                at = np.flatnonzero(here)[shaped]
                got[at] = sent_column(grid, 1.0, got[at], tnode.base[part][at], z[shaped])
            table[part] = got
        if axial.any():  # Sites.smooth: an axis column is axis_column, not a power of a ratio
            table[axial] = axis_column(grid, alphas.base[axial], tnode.base[axial], tau.base[axial])
    ratios = table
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
    records = <record_t *>calloc(listed + 1, sizeof(record_t))
    which = <size_t *>malloc((listed + 1) * sizeof(size_t))
    first = <size_t *>malloc((r.ngroups + 1) * sizeof(size_t))
    scratch = <double *>malloc(most * sizeof(double))
    try:
        if records == NULL or which == NULL or first == NULL or scratch == NULL:
            raise MemoryError
        listed = 0
        for g in range(r.ngroups):
            first[g] = listed
            listed += r.groups[g].nrecords
        keys, origins = {}, {}
        for rows_first in (True, False):  # Sites.records: the keys of the families with rows, then the rest, each once
            for g in range(r.ngroups):
                group = &r.groups[g]
                if bool(group.rows) != rows_first:
                    continue
                for j in range(group.nrecords):
                    key = group.records[j][:group.record_length[j]]
                    if key not in keys:
                        code = fetch(store, group, j, &records[nrecords])
                        keys[key] = nrecords
                        nrecords += 1
                        origins[ORIGINS[code]] = origins.get(ORIGINS[code], 0) + 1
                    which[first[g] + j] = keys[key]
        W.r, W.records, W.which, W.first, W.h = r, records, which, first, grid.h
        W.ell, W.scratch = math.log(grid.h), scratch
        W.ratios, W.at = &ratios[0] if nratios else NULL, 0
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
        free(first)
        free(scratch)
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
