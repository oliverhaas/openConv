# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The H² of core plans (M10b1, Section 6.12): backends.h2.Planner on the core kernel, with its screen, samples, bases
and checks in C over pooled tables."""

from libc.math cimport fabs, isfinite
from libc.stdint cimport int64_t, uint8_t, uint64_t
from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memcpy, memset
from scipy.linalg.cython_blas cimport dgemm

import numpy as np

from openconv._core import Fallback
from openconv._core.fmm import EDGES, MAX_BLAS
from openconv.backends import fmm as python_fmm
from openconv.backends import h2 as python
from openconv.backends import skeleton as python_skeleton

from openconv._core.fmm cimport clear
from openconv._core.kernel cimport Kern
from openconv._core.skeleton cimport (
    FOUND,
    NOT_FINITE,
    RANK,
    SWAPS,
    basis_into,
    compare_into,
    draw_into,
    floors,
    key64,
    limits_t,
    rank_into,
    scale_into,
    tolerance_of,
    work_size,
)

cdef double TINY = python_fmm.TINY
cdef int SOURCE = python.SOURCE
cdef int TARGET = python.TARGET

cdef enum:  # the reasons a box has no basis, past those of basis_into
    ROWS = 4
    ROUNDS = 5

REASONS = {NOT_FINITE: "not finite", SWAPS: "MAX_SWAPS", RANK: "MAX_RANK", ROWS: "MAX_ROWS", ROUNDS: "MAX_ROUNDS"}


ctypedef struct sample_t:  # the rows of one group sampled so far (Work.samples and values)
    int n
    int cap
    int64_t *rows  # ascending, in the group's rows
    double *vals  # n by the candidates of the group's box, row-major
    double *conds  # per row, Planner.conditions


ctypedef struct box_t:  # a box with candidates while its basis is built
    int nc
    Py_ssize_t cand  # where its candidates start
    int g0
    int g1  # its groups are g0 to g1 - 1
    int failed  # 0, or why it has no basis
    bint found
    int rank
    int64_t *skeleton  # in its candidates
    double *table  # rank by nc, row-major
    double bound


ctypedef struct job_t:  # a row of a group to take from the kernel
    int g
    int64_t pos  # the position of the row's point in the partner's sorted points
    double *dst  # where the values of the row go


ctypedef struct buffer_t:
    void *p
    Py_ssize_t cap


cdef int grow(buffer_t *b, Py_ssize_t need, size_t item) except -1:
    """b holds at least need items, and at least one."""
    cdef Py_ssize_t n
    cdef void *q
    need = max(need, 1)
    if need <= b.cap:
        return 0
    n = max(need, 2 * b.cap)
    q = realloc(b.p, <size_t>n * item)
    if q == NULL:
        raise MemoryError
    b.p, b.cap = q, n
    return 0


cdef double *doubles(buffer_t *b, Py_ssize_t n) except NULL:
    grow(b, n, sizeof(double))
    return <double *>b.p


cdef int reserve(sample_t *s, int need, int nc) except -1:
    """s holds at least need rows."""
    cdef int n
    cdef void *q
    if need <= s.cap:
        return 0
    n = max(need, max(2 * s.cap, 8))
    q = realloc(s.rows, n * sizeof(int64_t))
    if q == NULL:
        raise MemoryError
    s.rows = <int64_t *>q
    q = realloc(s.vals, <size_t>max(1, <Py_ssize_t>n * nc) * sizeof(double))
    if q == NULL:
        raise MemoryError
    s.vals = <double *>q
    q = realloc(s.conds, n * sizeof(double))
    if q == NULL:
        raise MemoryError
    s.conds = <double *>q
    s.cap = n
    return 0


cdef int settle(sample_t *s, int k, int nc) except -1:
    """The k rows past the first s.n, ascending, join those in ascending order with their values (Planner.merge)."""
    cdef int n = s.n, total = s.n + k, i = 0, j = s.n, o, src
    cdef int64_t *rows
    cdef double *vals
    cdef double *conds
    if k == 0:
        return 0
    if n == 0 or s.rows[n - 1] < s.rows[n]:
        s.n = total
        return 0
    rows = <int64_t *>malloc(total * sizeof(int64_t))
    vals = <double *>malloc(<size_t>max(1, <Py_ssize_t>total * nc) * sizeof(double))
    conds = <double *>malloc(total * sizeof(double))
    if rows == NULL or vals == NULL or conds == NULL:
        free(rows)
        free(vals)
        free(conds)
        raise MemoryError
    for o in range(total):
        if j >= total or (i < n and s.rows[i] <= s.rows[j]):
            src, i = i, i + 1
        else:
            src, j = j, j + 1
        rows[o], conds[o] = s.rows[src], s.conds[src]
        memcpy(vals + <Py_ssize_t>o * nc, s.vals + <Py_ssize_t>src * nc, nc * sizeof(double))
    memcpy(s.rows, rows, total * sizeof(int64_t))
    memcpy(s.vals, vals, <Py_ssize_t>total * nc * sizeof(double))
    memcpy(s.conds, conds, total * sizeof(double))
    free(rows)
    free(vals)
    free(conds)
    s.n = total
    return 0


def ints(x):
    return np.ascontiguousarray(x, np.int64)


cdef bint finite(const double *x, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i
    for i in range(n):
        if not isfinite(x[i]):
            return False
    return True


cdef class Level:
    """The bases of one level, role and side while they are built (backends.h2.Work), in C."""

    cdef int level, role, side, nb, ng, q0, max_rows, max_rounds
    cdef Py_ssize_t npieces, call
    cdef double eps, width
    cdef limits_t lim
    cdef box_t *boxes
    cdef sample_t *samples
    cdef const int64_t[::1] which, gbox, gblock, gsize, gbase, first, begin, ends, owner, cand
    cdef const double[::1] edge, own, partner, coords
    cdef buffer_t work, block, conds, scaled, divisors, ej, ap, fl, chk, fail
    cdef readonly Py_ssize_t values, checked, missed
    cdef readonly double largest

    def __init__(self, int level, int role, int side, double eps, double width, which, off, g0, g1, groups, owner,
                 cand, edge, own, partner, coords):
        cdef Py_ssize_t i, nb = len(which), ng = len(groups.box)
        cdef const int64_t[::1] o = np.ascontiguousarray(off, np.int64)
        cdef const int64_t[::1] a = np.ascontiguousarray(g0, np.int64)
        cdef const int64_t[::1] b = np.ascontiguousarray(g1, np.int64)
        self.level, self.role, self.side, self.eps, self.width = level, role, side, eps, width
        self.lim.F, self.lim.max_swaps, self.lim.max_rank = (
            python_skeleton.F,
            python_skeleton.MAX_SWAPS,
            python_skeleton.MAX_RANK,
        )
        self.q0, self.max_rows, self.max_rounds, self.call = python.Q0, python.MAX_ROWS, python.MAX_ROUNDS, python.CALL
        self.which, self.owner, self.cand = ints(which), ints(owner), ints(cand)
        self.gbox, self.gblock = ints(groups.box), ints(groups.block)
        self.gsize, self.gbase = ints(groups.size), ints(groups.base)
        self.first, self.begin, self.ends = ints(groups.first), ints(groups.begin), ints(groups.ends)
        self.npieces = len(groups.ends)
        self.edge, self.own = np.ascontiguousarray(edge, float), np.ascontiguousarray(own, float)
        self.partner, self.coords = np.ascontiguousarray(partner, float), np.ascontiguousarray(coords, float)
        self.boxes = <box_t *>calloc(max(1, nb), sizeof(box_t))
        self.samples = <sample_t *>calloc(max(1, ng), sizeof(sample_t))
        if self.boxes == NULL or self.samples == NULL:
            raise MemoryError
        self.nb, self.ng = nb, ng
        for i in range(nb):
            self.boxes[i].nc, self.boxes[i].cand = o[i + 1] - o[i], o[i]
            self.boxes[i].g0, self.boxes[i].g1 = a[i], b[i]

    def __dealloc__(self):
        cdef Py_ssize_t i
        if self.samples != NULL:
            for i in range(self.ng):
                free(self.samples[i].rows)
                free(self.samples[i].vals)
                free(self.samples[i].conds)
            free(self.samples)
        if self.boxes != NULL:
            for i in range(self.nb):
                free(self.boxes[i].skeleton)
                free(self.boxes[i].table)
            free(self.boxes)
        free(self.work.p)
        free(self.block.p)
        free(self.conds.p)
        free(self.scaled.p)
        free(self.divisors.p)
        free(self.ej.p)
        free(self.ap.p)
        free(self.fl.p)
        free(self.chk.p)
        free(self.fail.p)

    cdef inline int64_t position(self, int g, int64_t r) noexcept:
        """Groups.positions of row r of group g."""
        cdef int64_t at = self.gbase[g] + r
        cdef Py_ssize_t lo = 0, hi = self.npieces, mid
        while lo < hi:
            mid = (lo + hi) // 2
            if self.ends[mid] <= at:
                lo = mid + 1
            else:
                hi = mid
        return self.first[lo] + at - self.begin[lo]

    cdef inline double condition(self, int g, int64_t pos) noexcept:
        """Planner.conditions of the row of group g at position pos of the partner's points."""
        return (max(self.edge[self.gbox[g]], fabs(self.coords[pos])) + self.width) / self.width

    cdef inline uint64_t state(self, int g, int r, int use) noexcept:
        """Work.state of group g in round r for the use."""
        cdef int64_t parts[7]
        parts[0], parts[1], parts[2], parts[3] = self.level, self.gbox[g], self.side, self.role
        parts[4], parts[5], parts[6] = self.gblock[g], r, use
        return key64(parts, 7)

    cdef int flush(self, Kern kern, Py_ssize_t e, double *s, double *t, double *o, double **dst) except -1:
        cdef Py_ssize_t q
        kern.values(e, 1, 1, s, t, o)
        for q in range(e):
            dst[q][0] = o[q]
        self.values += e
        return 0

    cdef int fill(self, Kern kern, const job_t *jobs, Py_ssize_t m) except -1:
        """The values of the rows of the jobs against their boxes' candidates, at most CALL per call (Planner.value)."""
        cdef Py_ssize_t total = 0, size, e = 0, j, c
        cdef const box_t *b
        cdef double x, y
        cdef double **dst
        cdef double[:, ::1] v
        for j in range(m):
            total += self.boxes[self.owner[jobs[j].g]].nc
        if total == 0:
            return 0
        size = max(1, min(self.call, total))
        v = np.empty((3, size))
        dst = <double **>malloc(size * sizeof(double *))
        if dst == NULL:
            raise MemoryError
        try:
            for j in range(m):
                b = &self.boxes[self.owner[jobs[j].g]]
                x = self.partner[jobs[j].pos]
                for c in range(b.nc):
                    y = self.own[self.cand[b.cand + c]]
                    if self.role == SOURCE:
                        v[0, e], v[1, e] = x, y
                    else:
                        v[0, e], v[1, e] = y, x
                    dst[e] = jobs[j].dst + c
                    e += 1
                    if e == size:
                        self.flush(kern, e, &v[0, 0], &v[1, 0], &v[2, 0], dst)
                        e = 0
            if e:
                self.flush(kern, e, &v[0, 0], &v[1, 0], &v[2, 0], dst)
        finally:
            free(dst)
        return 0

    cdef int sample(self, Kern kern) except -1:
        """Planner.sample: Q0 rows per group, doubled while a group's rows alone have rank at least rows - 1."""
        cdef int count = self.q0, na, nm, i, g, kept, k, j, d
        cdef int64_t v, pos
        cdef Py_ssize_t nj
        cdef sample_t *s
        cdef box_t *b
        cdef job_t *jobs
        cdef double *work
        cdef int64_t[::1] active, more, added, drawn
        active = np.ascontiguousarray(np.flatnonzero(np.asarray(self.owner) >= 0), np.int64)
        na = len(active)
        more, added = np.empty(max(1, na), np.int64), np.empty(max(1, na), np.int64)
        while na:
            drawn = np.empty(max(1, count), np.int64)
            jobs = <job_t *>malloc(max(1, <Py_ssize_t>na * max(count, 0)) * sizeof(job_t))
            if jobs == NULL:
                raise MemoryError
            try:
                nj = 0
                for i in range(na):
                    g = active[i]
                    s = &self.samples[g]
                    b = &self.boxes[self.owner[g]]
                    kept = draw_into(self.state(g, 0, 0), self.gsize[g], count, &drawn[0])
                    reserve(s, s.n + kept, b.nc)
                    k = j = 0
                    for d in range(kept):
                        v = drawn[d]
                        while j < s.n and s.rows[j] < v:
                            j += 1
                        if j < s.n and s.rows[j] == v:
                            continue
                        pos = self.position(g, v)
                        s.rows[s.n + k], s.conds[s.n + k] = v, self.condition(g, pos)
                        jobs[nj].g, jobs[nj].pos, jobs[nj].dst = g, pos, s.vals + <Py_ssize_t>(s.n + k) * b.nc
                        nj += 1
                        k += 1
                    added[i] = k
                self.fill(kern, jobs, nj)
            finally:
                free(jobs)
            for i in range(na):
                g = active[i]
                settle(&self.samples[g], <int>added[i], self.boxes[self.owner[g]].nc)
            nm = 0
            for i in range(na):
                g = active[i]
                s = &self.samples[g]
                b = &self.boxes[self.owner[g]]
                if self.gsize[g] <= count or b.failed or not finite(s.vals, <Py_ssize_t>s.n * b.nc):
                    continue
                work = doubles(&self.work, work_size(s.n, b.nc))
                if rank_into(s.vals, s.n, b.nc, self.eps, s.conds, work) >= s.n - 1:
                    if 2 * count > self.max_rows:
                        b.failed = ROWS
                    else:
                        more[nm] = g
                        nm += 1
            active, more = more, active
            na, count = nm, 2 * count
        return 0

    cdef Py_ssize_t gather(self, const box_t *b) except -1:
        """The samples of box b stacked in self.block, their conditions in self.conds; returns the rows."""
        cdef Py_ssize_t rows = 0, at = 0
        cdef int g
        cdef double *block
        cdef double *conds
        cdef const sample_t *s
        for g in range(b.g0, b.g1):
            rows += self.samples[g].n
        block, conds = doubles(&self.block, rows * b.nc), doubles(&self.conds, rows)
        for g in range(b.g0, b.g1):
            s = &self.samples[g]
            memcpy(block + at * b.nc, s.vals, <Py_ssize_t>s.n * b.nc * sizeof(double))
            memcpy(conds + at, s.conds, s.n * sizeof(double))
            at += s.n
        return rows

    cdef int decompose(self, int x) except -1:
        """Planner.decompose: the basis of box x from its samples, or why it has none."""
        cdef box_t *b = &self.boxes[x]
        cdef Py_ssize_t rows = self.gather(b)
        cdef int status, rank = 0, cap = max(1, min(self.lim.max_rank, b.nc))
        cdef double floor = 0.0, bound = 0.0
        cdef double *work = doubles(&self.work, work_size(<int>rows, b.nc))
        cdef int64_t *skeleton = <int64_t *>malloc(cap * sizeof(int64_t))
        cdef double *table = <double *>malloc(<size_t>cap * max(1, b.nc) * sizeof(double))
        try:
            if skeleton == NULL or table == NULL:
                raise MemoryError
            status = basis_into(
                <double *>self.block.p, <int>rows, b.nc, self.eps, <double *>self.conds.p, &self.lim, skeleton, table,
                &rank, &floor, &bound, work,
            )
        except BaseException:
            free(skeleton)
            free(table)
            raise
        if status != FOUND:
            free(skeleton)
            free(table)
            b.failed = status
            return 0
        free(b.skeleton)
        free(b.table)
        b.skeleton, b.table, b.rank, b.bound, b.found = skeleton, table, rank, bound, True
        return 0

    cdef int checks(self, Kern kern, int r, int64_t *pending, int *npending) except -1:
        """Planner.block_checks, round r: a fresh row per group; a box whose row fails takes the rows that failed into
        its samples and decomposes again, and after MAX_ROUNDS has none. Leaves the boxes to check again in pending."""
        cdef int i, q, c, x, g, k, nc, m, nf, again = 0
        cdef Py_ssize_t nj = 0, total = 0, j, at, rows
        cdef int64_t d, lo, hi, mid, pos
        cdef double worst = 0.0, one = 1.0, zero = 0.0, e
        cdef char no = b'N'
        cdef box_t *b
        cdef sample_t *s
        cdef job_t *jobs
        cdef double *E
        cdef double *D
        cdef double *ej
        cdef double *ap
        cdef double *fl
        cdef double *ck
        cdef bint *fail
        cdef int64_t[::1] start, wanted, group
        cdef double[::1] cv, values
        for i in range(npending[0]):
            b = &self.boxes[pending[i]]
            for g in range(b.g0, b.g1):
                if self.gsize[g] > self.samples[g].n:
                    nj += 1
                    total += b.nc
        start = np.empty(npending[0] + 1, np.int64)
        wanted, group, cv = np.empty(max(1, nj), np.int64), np.empty(max(1, nj), np.int64), np.empty(max(1, nj))
        values = np.empty(max(1, total))
        jobs = <job_t *>malloc(max(1, nj) * sizeof(job_t))
        if jobs == NULL:
            raise MemoryError
        try:
            j = at = 0
            for i in range(npending[0]):
                start[i] = j
                b = &self.boxes[pending[i]]
                for g in range(b.g0, b.g1):
                    s = &self.samples[g]
                    if self.gsize[g] <= s.n:
                        continue
                    draw_into(self.state(g, r, 1), self.gsize[g] - s.n, 1, &d)
                    lo, hi = 0, s.n
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if s.rows[mid] - mid <= d:
                            lo = mid + 1
                        else:
                            hi = mid
                    wanted[j], group[j] = d + lo, g
                    pos = self.position(g, wanted[j])
                    cv[j] = self.condition(g, pos)
                    jobs[j].g, jobs[j].pos, jobs[j].dst = g, pos, &values[at]
                    j += 1
                    at += b.nc
            start[npending[0]] = j
            self.fill(kern, jobs, nj)
        finally:
            free(jobs)
        at = 0
        for i in range(npending[0]):
            x = pending[i]
            b = &self.boxes[x]
            nc, k, j, m = b.nc, b.rank, start[i], start[i + 1] - start[i]
            if m == 0:
                continue
            E = &values[at]
            at += <Py_ssize_t>m * nc
            rows = self.gather(b)
            D = doubles(&self.divisors, nc)
            scale_into(<double *>self.block.p, <int>rows, nc, NULL, doubles(&self.scaled, rows * nc), NULL, D)
            ej, ap = doubles(&self.ej, <Py_ssize_t>m * k), doubles(&self.ap, <Py_ssize_t>m * nc)
            for q in range(m):
                for c in range(k):
                    e = E[<Py_ssize_t>q * nc + b.skeleton[c]]
                    ej[<Py_ssize_t>q * k + c] = e if isfinite(e) and fabs(e) >= TINY else 0.0
            if k > 0 and nc > 0:
                dgemm(&no, &no, &nc, &m, &k, &one, b.table, &nc, ej, &k, &zero, ap, &nc)
            else:
                memset(ap, 0, <Py_ssize_t>m * nc * sizeof(double))
            fl, ck = doubles(&self.fl, m), doubles(&self.chk, m)
            floors(E, m, nc, &cv[j], fl)
            for q in range(m):
                ck[q] = tolerance_of(self.eps, k, fl[q])
            grow(&self.fail, m, sizeof(bint))
            fail = <bint *>self.fail.p
            compare_into(E, ap, m, nc, ck, D, fail, &worst)
            nf = 0
            for q in range(m):
                nf += fail[q] != 0
            self.checked += m
            self.missed += nf
            if nf == 0:
                self.largest = max(self.largest, worst)
            elif r == self.max_rounds:
                b.failed = ROUNDS
            else:
                for q in range(m):
                    if not fail[q]:
                        continue
                    s = &self.samples[group[j + q]]
                    reserve(s, s.n + 1, nc)
                    s.rows[s.n], s.conds[s.n] = wanted[j + q], cv[j + q]
                    memcpy(s.vals + <Py_ssize_t>s.n * nc, E + <Py_ssize_t>q * nc, nc * sizeof(double))
                    settle(s, 1, nc)
                self.decompose(x)
                if not b.failed:
                    pending[again] = x
                    again += 1
        npending[0] = again
        return 0

    def run(self, Kern kern):
        """Planner.level from the samples on: the decompositions, then the rounds of block checks."""
        cdef int x, r, n = 0
        cdef int64_t[::1] pending = np.empty(max(1, self.nb), np.int64)
        self.sample(kern)
        for x in range(self.nb):
            if not self.boxes[x].failed:
                self.decompose(x)
        for x in range(self.nb):
            if self.boxes[x].found and not self.boxes[x].failed:
                pending[n] = x
                n += 1
        for r in range(1, self.max_rounds + 1):
            if n == 0:
                break
            self.checks(kern, r, &pending[0], &n)

    def finish(self):
        """The pooled bases of the boxes that passed (Planner.finish), and the others as (box, reason code)."""
        cdef Py_ssize_t i, q, x, size = (<Py_ssize_t>1) << self.level
        cdef const box_t *b
        cdef int64_t[::1] sk
        cdef double[::1] tb
        cdef const int64_t[::1] at, table_at
        rank, cols, bound = np.full(size, -1, np.int64), np.zeros(size, np.int64), np.zeros(size)
        failures = []
        for i in range(self.nb):
            b = &self.boxes[i]
            x = self.which[i]
            if b.failed:
                failures.append((int(x), b.failed))
            elif b.found:
                rank[x], cols[x], bound[x] = b.rank, b.nc, b.bound
        live = np.maximum(rank, 0)
        offsets = np.concatenate([[0], np.cumsum(live)]).astype(np.int64)
        table_offsets = np.concatenate([[0], np.cumsum(live * cols)]).astype(np.int64)
        skeleton, tables = np.empty(int(live.sum()), np.int64), np.empty(int((live * cols).sum()))
        sk, tb, at, table_at = skeleton, tables, offsets, table_offsets
        for i in range(self.nb):
            b = &self.boxes[i]
            x = self.which[i]
            if b.failed or not b.found:
                continue
            for q in range(b.rank):
                sk[at[x] + q] = self.cand[b.cand + b.skeleton[q]]
            if b.rank * b.nc:
                memcpy(&tb[table_at[x]], b.table, <Py_ssize_t>b.rank * b.nc * sizeof(double))
        return Pool(rank, offsets, skeleton, cols, table_offsets, tables, bound), failures


class Pool:
    """The bases of one level, role and side (M10b1, Section 6.12): per box its rank (-1 without) and, pooled in box
    order, its skeleton in the role's sorted points, its table (rank by cols, row-major) and its bound."""

    def __init__(self, rank, at, skeleton, cols, table_at, tables, bound):
        self.rank, self.at, self.skeleton, self.cols = rank, at, skeleton, cols
        self.table_at, self.tables, self.bound = table_at, tables, bound


def empty(size):
    """The pool of a level, role and side without bases."""
    at = np.zeros(size + 1, np.int64)
    rank, cols = np.full(size, -1, np.int64), np.zeros(size, np.int64)
    return Pool(rank, at, np.zeros(0, np.int64), cols, at.copy(), np.zeros(0), np.zeros(size))


class Plan(python.Planner):
    """backends.h2.Planner on the core kernel (M10b1): the screen by the core FMM's curves, the bases of each level in
    C; kernel values in r."""

    def __init__(self, Kern kern, points, double eps, tree):
        super().__init__(points, eps, tree)
        self.kern, self.dtype = kern, float
        targets = np.ascontiguousarray(kern.mapped(self.s), float)
        sources = np.ascontiguousarray(kern.mapped(self.t), float)
        self.r = [sources[self.order[SOURCE]], targets[self.order[TARGET]]]  # per role, its sorted points in r
        self.coords = [self.s[self.order[TARGET]], self.t[self.order[SOURCE]]]  # per role, the partner's in t

    def screen(self, int level, a, b):
        """Planner.screen: the curves by the core FMM's clear and kern.general, the terms by the core kernel."""
        cdef Kern kern = self.kern
        cdef double w = self.tree.w(level)
        cdef Py_ssize_t q, n = len(a)
        cdef const double[::1] va, vb
        cdef const uint8_t[::1] general
        cdef uint8_t[::1] out
        ca, cb = self.tree.start + (a + 0.5) * w, self.tree.start + (b + 0.5) * w
        found, drop = np.zeros(n, bool), np.zeros(n, bool)
        on = python_fmm.clear(self.tree, kern.general, level, a, b) if kern.general else np.ones(n, bool)
        va, vb, general, out = ca, cb, on.view(np.uint8), found.view(np.uint8)
        for q in range(n):
            out[q] = general[q] and clear(&kern.C, va[q], vb[q], w)
        todo = np.flatnonzero(found)
        x, edges = w / 2 * self.nodes, w / 2 * EDGES
        for lo in range(0, len(todo), python_fmm.CHUNK):
            j = todo[lo : lo + python_fmm.CHUNK]
            k = kern.outer(ca[j, None] + x, cb[j, None] + x)
            self.values += k.size
            with np.errstate(all="ignore"):
                z = j[(np.abs(k) * self.size < TINY).all(axis=(1, 2)) & np.isfinite(k).all(axis=(1, 2))]
                k = kern.outer(ca[z, None] + edges, cb[z, None] + edges)
                drop[z[(np.abs(k) * self.size < TINY).all(axis=(1, 2))]] = True
        return found, drop

    def level(self, int level, int role, int side, rows, below):
        """Planner.level with the samples, bases and block checks in C; a box whose child has no basis has none."""
        boxes = np.unique(rows[0])
        if below is None:
            lo, hi, pool = self.start[role][boxes], self.start[role][boxes + 1], None
        else:
            boxes = boxes[(below.rank[2 * boxes] >= 0) & (below.rank[2 * boxes + 1] >= 0)]
            lo, hi, pool = below.at[2 * boxes], below.at[2 * boxes + 2], below.skeleton
        if not len(boxes):
            return empty(1 << level)
        counts = hi - lo
        off = np.concatenate([[0], np.cumsum(counts)])
        cand = np.arange(counts.sum()) - np.repeat(off[: len(boxes)] - lo, counts)
        if pool is not None:
            cand = pool[cand]
        groups = self.groups(level, role, side, rows)
        at = np.searchsorted(boxes, groups.box)
        owner = np.where(boxes[np.minimum(at, len(boxes) - 1)] == groups.box, at, -1)
        g0, g1 = np.searchsorted(groups.box, boxes), np.searchsorted(groups.box, boxes, side="right")
        work = Level(
            level, role, side, self.eps, self.tree.w(level), boxes, off, g0, g1, groups, owner, cand,
            self.edges(level), self.r[role], self.r[1 - role], self.coords[role],
        )
        work.run(self.kern)
        pool, failures = work.finish()
        self.values += work.values
        self.checked += work.checked
        self.failed += work.missed
        self.largest = max(self.largest, work.largest)
        for x, code in failures:
            self.boxes.add((level, x, side))
            if REASONS[code].startswith("MAX_"):
                self.limits.add(REASONS[code])
        return pool


def setup(Kern kern, points, double eps):
    """The tree, bases and report of a core plan on backend h2 (M10b1), as the attributes of CoreH2."""
    p = python_fmm.order(eps)
    tree = python_fmm.tree(points, p)
    if 2**tree.depth * max(tree.size, p) > MAX_BLAS:
        raise Fallback("a tree past the ints of BLAS")
    plan = Plan(kern, points, eps, tree)
    if python_fmm.outer(plan.left, plan.right, points) is not None:
        raise Fallback("a term that is not finite")
    far, _ = plan.structure()
    plan.build(far)
    return {
        "depth": tree.depth,
        "size": tree.size,
        "first": points.layout.first,
        "targets": len(plan.s),
        "sources": len(plan.t),
        "left": plan.left,
        "right": plan.right,
        "ranks": {
            (level, side, role): plan.bases[level, role, side].rank.copy()
            for level in range(2, tree.depth + 1)
            for side in (0, 1)
            for role in (SOURCE, TARGET)
        },
        "boxes": tuple(sorted(plan.boxes)),
        "limits": tuple(sorted(plan.limits)),
    }
