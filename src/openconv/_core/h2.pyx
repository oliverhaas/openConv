# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The H² of core plans (Section 6.12): backends.h2.Planner on the core kernel, with its screen, samples, bases and
checks in C over pooled tables, and SharedPlanner on Toeplitz forms over one table of the core at every lag."""

from libc.math cimport INFINITY, NAN, fabs, isfinite, ldexp, log
from libc.stdint cimport int64_t, uint8_t, uint64_t
from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memcpy, memset
from scipy.linalg.cython_blas cimport dgemm

import numpy as np

from openconv._core import Fallback, OverBudgetError
from openconv._core.fmm import EDGES, MAX_BLAS
from openconv._core.dense import join, split
from openconv._core.fmm import blocks as near_field
from openconv._core.fmm import diagonals
from openconv.backends import fmm as python_fmm
from openconv.backends import h2 as python
from openconv.backends import skeleton as python_skeleton

from openconv._core.apply cimport csr_add
from openconv._core.fmm cimport clear, exponents, group
from openconv._core.kernel cimport Kern
from openconv._core.skeleton cimport (
    FOUND,
    NOT_FINITE,
    RANK,
    SWAPS,
    basis_into,
    checked_into,
    compare_into,
    draw_into,
    floors,
    key64,
    limits_t,
    rank_into,
    scale_into,
    secant,
    swing,
    tolerance_of,
    work_size,
)

cdef double TINY = python_fmm.TINY
cdef double MACHINE = python_fmm.MACHINE
cdef double BIG = np.finfo(float).max
cdef double SLACK = python_skeleton.SLACK
cdef int SOURCE = python.SOURCE
cdef int TARGET = python.TARGET
cdef int SEPARATED = python.SEPARATED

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
    cdef bint shared  # values from lags, the core at every lag of slots (M10b2), else from the kernel
    cdef const double[::1] lags
    cdef int64_t zero, slots
    cdef limits_t lim
    cdef box_t *boxes
    cdef sample_t *samples
    cdef const int64_t[::1] which, gbox, gblock, gsize, gbase, first, begin, ends, owner, cand
    cdef const double[::1] edge, own, partner, coords
    cdef buffer_t work, block, conds, scaled, divisors, ej, ap, fl, chk, fail
    cdef readonly Py_ssize_t values, checked, missed
    cdef readonly double largest

    def __init__(self, int level, int role, int side, double eps, double width, which, off, g0, g1, groups, owner,
                 cand, edge, own, partner, coords, lags=None, int64_t slots=0):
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
        self.shared = lags is not None
        if self.shared:
            self.lags, self.zero, self.slots = np.ascontiguousarray(lags, float), (len(lags) - 1) // 2, slots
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
        """Planner.conditions of the row of group g at position pos of the partner's points, or SharedPlanner.conditions
        at slot pos relative to the box."""
        cdef double d = <double>pos, m = <double>self.slots
        if self.shared:
            return (max(fabs(d), fabs(d - m)) / m + 1) / 2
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
        """The values of the rows of the jobs against their boxes' candidates, at most CALL per call (Planner.value), or
        from the lags (SharedPlanner.entries)."""
        cdef Py_ssize_t total = 0, size, e = 0, j, c
        cdef int64_t lag
        cdef const box_t *b
        cdef double x, y
        cdef double **dst
        cdef double[:, ::1] v
        if self.shared:
            for j in range(m):
                b = &self.boxes[self.owner[jobs[j].g]]
                for c in range(b.nc):
                    lag = self.cand[b.cand + c] - jobs[j].pos
                    jobs[j].dst[c] = self.lags[self.zero + (lag if self.role == SOURCE else -lag)]
            return 0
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
                if rank_into(s.vals, s.n, b.nc, self.eps, s.conds, self.shared, work) >= s.n - 1:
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
                <double *>self.block.p, <int>rows, b.nc, self.eps, <double *>self.conds.p, self.shared, &self.lim,
                skeleton, table, &rank, &floor, &bound, work,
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
            floors(E, m, nc, &cv[j], self.shared, fl)
            for q in range(m):
                ck[q] = tolerance_of(self.eps, k, fl[q])
            grow(&self.fail, m, sizeof(bint))
            fail = <bint *>self.fail.p
            compare_into(E, ap, m, nc, ck, D, NULL, 0, NULL, fail, &worst)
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
        """Planner.level from the samples on: the decompositions, then the block checks; kern is None on lags."""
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

    def finish(self, Py_ssize_t size):
        """The pooled bases of the size boxes of the level that passed (Planner.finish), and the others as (box, reason
        code)."""
        cdef Py_ssize_t i, q, x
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


class Couplings:
    """The couplings of one level: per pair that passed, its target box a, source box b and source side, and pooled at
    its offset its coupling (rank of a by rank of b, row-major)."""

    def __init__(self, a, b, side, at, values):
        self.a, self.b, self.side, self.at, self.values = a, b, side, at, values


def joined(first, second):
    """The couplings of first, then those of second."""
    return Couplings(
        np.concatenate([first.a, second.a]), np.concatenate([first.b, second.b]),
        np.concatenate([first.side, second.side]), np.concatenate([first.at, second.at[1:] + len(first.values)]),
        np.concatenate([first.values, second.values]),
    )


class Shifted:
    """The couplings of one level of a shared plan (M10b2): per offset b - a that passed, its source side, its target
    boxes from starts[q] in a, sorted, and its coupling from at[q] in values (target rank by source rank, row-major)."""

    def __init__(self, delta, side, starts, a, at, values):
        self.delta, self.side, self.starts, self.a, self.at, self.values = delta, side, starts, a, at, values


cdef class Tables:
    """The pooled bases of one role and side at levels 2 to depth, as the pair checks carry and push them."""

    cdef int depth, kmax
    cdef const int64_t[::1] start
    cdef list hold
    cdef tuple args
    cdef const int64_t **rank
    cdef const int64_t **cols
    cdef const int64_t **at
    cdef const int64_t **skeleton
    cdef const int64_t **table_at
    cdef const double **tables
    cdef double *v0
    cdef double *v1
    cdef buffer_t *below  # per level, the rows a push hands to a child of that level

    def __init__(self, bases, int role, int side, int depth, start):
        cdef int level
        cdef const int64_t[::1] rank, cols, at, skeleton, table_at
        cdef const double[::1] tables
        self.depth, self.start, self.hold, self.kmax = depth, ints(start), [], 1
        self.args = (bases, role, side, depth, start)
        self.rank = <const int64_t **>calloc(depth + 1, sizeof(int64_t *))
        self.cols = <const int64_t **>calloc(depth + 1, sizeof(int64_t *))
        self.at = <const int64_t **>calloc(depth + 1, sizeof(int64_t *))
        self.skeleton = <const int64_t **>calloc(depth + 1, sizeof(int64_t *))
        self.table_at = <const int64_t **>calloc(depth + 1, sizeof(int64_t *))
        self.tables = <const double **>calloc(depth + 1, sizeof(double *))
        self.below = <buffer_t *>calloc(depth + 1, sizeof(buffer_t))
        if (self.rank == NULL or self.cols == NULL or self.at == NULL or self.skeleton == NULL
                or self.table_at == NULL or self.tables == NULL or self.below == NULL):
            raise MemoryError
        for level in range(2, depth + 1):
            pool = bases[level, role, side]
            rank, cols, at, table_at = ints(pool.rank), ints(pool.cols), ints(pool.at), ints(pool.table_at)
            skeleton, tables = ints(pool.skeleton), np.ascontiguousarray(pool.tables, float)
            self.hold.append((rank, cols, at, skeleton, table_at, tables))
            self.rank[level], self.cols[level], self.at[level] = &rank[0], &cols[0], &at[0]
            self.table_at[level] = &table_at[0]
            self.skeleton[level] = &skeleton[0] if skeleton.shape[0] else NULL
            self.tables[level] = &tables[0] if tables.shape[0] else NULL
            self.kmax = max(self.kmax, int(np.max(pool.rank)))
        self.v0 = <double *>malloc(self.kmax * sizeof(double))
        self.v1 = <double *>malloc(self.kmax * sizeof(double))
        if self.v0 == NULL or self.v1 == NULL:
            raise MemoryError

    def __reduce__(self):
        """Rebuilt from its pools, so that a plan copies and pickles."""
        return Tables, self.args

    def __dealloc__(self):
        cdef int level
        if self.below != NULL:
            for level in range(self.depth + 1):
                free(self.below[level].p)
        free(self.below)
        free(self.rank)
        free(self.cols)
        free(self.at)
        free(self.skeleton)
        free(self.table_at)
        free(self.tables)
        free(self.v0)
        free(self.v1)

    cdef void carry(self, int level, int64_t i, double *out) noexcept:
        """The column of sorted point i in its box's composed table at the level: its leaf table's column carried up
        through the tables of the leaf's ancestors."""
        cdef int64_t lo = 0, hi = ((<int64_t>1) << self.depth) + 1, mid, leaf, box, child
        cdef int lev, q, c, k, kc, off, d = self.depth
        cdef Py_ssize_t nc
        cdef double acc
        cdef const double *T
        cdef double *v = self.v0
        cdef double *w = self.v1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.start[mid] <= i:
                lo = mid + 1
            else:
                hi = mid
        leaf = lo - 1
        k, nc = <int>self.rank[d][leaf], self.cols[d][leaf]
        T = self.tables[d] + self.table_at[d][leaf]
        for q in range(k):
            v[q] = T[q * nc + i - self.start[leaf]]
        for lev in range(d - 1, level - 1, -1):
            box, child = leaf >> (d - lev), leaf >> (d - lev - 1)
            kc, off = <int>self.rank[lev + 1][child], 0 if child % 2 == 0 else <int>self.rank[lev + 1][child - 1]
            k, nc = <int>self.rank[lev][box], self.cols[lev][box]
            T = self.tables[lev] + self.table_at[lev][box]
            for q in range(k):
                acc = 0.0
                for c in range(kc):
                    acc += T[q * nc + off + c] * v[c]
                w[q] = acc
            v, w = w, v
        memcpy(out, v, k * sizeof(double))

    cdef int push(self, int level, int64_t x, const double *Z, int q, double *out, int ld, int64_t lo) except -1:
        """Z composed for box x at the level: Z q by its rank, out q by ld, both row-major, with the box's first point
        at column start - lo; leaves under a box of rank 0 keep what out holds."""
        cdef int k = <int>self.rank[level][x], kc, off, nc, n
        cdef int64_t child
        cdef double one = 1.0, zero = 0.0
        cdef char no = b'N'
        cdef double *Zc
        if k <= 0 or q <= 0:
            return 0
        if level == self.depth:
            n = <int>(self.start[x + 1] - self.start[x])
            if n > 0:
                dgemm(&no, &no, &n, &q, &k, &one, self.tables[level] + self.table_at[level][x], &n, Z, &k, &zero,
                      out + (self.start[x] - lo), &ld)
            return 0
        nc = <int>self.cols[level][x]
        for child in range(2 * x, 2 * x + 2):
            kc = <int>self.rank[level + 1][child]
            if kc <= 0:
                continue
            off = 0 if child == 2 * x else <int>self.rank[level + 1][2 * x]
            Zc = doubles(&self.below[level + 1], <Py_ssize_t>q * kc)
            dgemm(&no, &no, &kc, &q, &k, &one, self.tables[level] + self.table_at[level][x] + off, &nc, Z, &k, &zero,
                  Zc, &kc)
            self.push(level + 1, child, Zc, q, out, ld, lo)
        return 0


cdef double most(const double *x, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i
    cdef double out = 0.0
    for i in range(n):
        out = max(out, x[i])
    return out


cdef int count(const bint *x, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i
    cdef int out = 0
    for i in range(n):
        out += x[i] != 0
    return out


cdef enum:  # the int64 entries per job of a batch of pair checks
    JOB_P = 0
    JOB_ROWS = 1
    JOB_NR = 2
    JOB_COLS = 3
    JOB_NC = 4
    JOB_AT = 5
    JOB = 6


def pair_checks(Kern kern, tables, int level, int depth, a, b, cond, r_t, r_s, x_t, x_s, double eps, Py_ssize_t call,
                int qc):
    """Planner.check_pairs in C, in batches of at most call values unless one pair needs more: per pair whether it
    passed and its CHECK, the couplings, and the values, rows checked, rows failed and largest error; r_t and r_s the
    sorted points in r, x_t and x_s as the points give them, each row also taking the points just past its box."""
    cdef Tables t0 = tables[TARGET, 0], t1 = tables[TARGET, 1], s0 = tables[SOURCE, 0], s1 = tables[SOURCE, 1]
    cdef Tables tu, tv
    cdef const int64_t[::1] av = ints(a), bv = ints(b)
    cdef const double[::1] cv = np.ascontiguousarray(cond, float), rt = np.ascontiguousarray(r_t, float)
    cdef const double[::1] rs = np.ascontiguousarray(r_s, float)
    cdef const double[::1] xt = np.concatenate([[np.nan], np.asarray(x_t, float), [np.nan]])
    cdef const double[::1] xs = np.concatenate([[np.nan], np.asarray(x_s, float), [np.nan]])
    cdef const double *pxt = &xt[0]
    cdef const double *pxs = &xs[0]
    cdef Py_ssize_t last_t = rt.shape[0] - 1, last_s = rs.shape[0] - 1
    cdef Py_ssize_t n = len(a), nj = 0, p, j, j0, j1, total, size, e, done, nrc, ncp = 0, nvals = 0
    cdef Py_ssize_t values = 0, checked = 0, failed = 0, i, q, c
    cdef int64_t m = (<int64_t>1) << (depth - level), x, y, lo_a, hi_a, lo_b, hi_b, parts[7]
    cdef int u, v, ka, kb, na, nb, nr, ncol, fails, kk
    cdef double largest = 0.0, worst_r, worst_c, s, t, one = 1.0, zero = 0.0
    cdef char no = b'N', tr = b'T'
    cdef int64_t *meta
    cdef int64_t *rows
    cdef int64_t *cols
    cdef const int64_t *tskel
    cdef const int64_t *sskel
    cdef double *S
    cdef double *T
    cdef double *V
    cdef double *cp
    cdef double *er
    cdef double *ec
    cdef double *U
    cdef double *A
    cdef double *R
    cdef double *W
    cdef double *Z
    cdef double *C
    cdef double *conds
    cdef double *fl
    cdef double *ckr
    cdef double *ckc
    cdef bint *fail
    cdef buffer_t bmeta, brc, bS, bT, bV, bU, bA, bR, bW, bZ, bC, bconds, bfl, bckr, bckc, bfail, bvals
    cdef uint8_t[::1] ok
    cdef double[::1] chk, pv
    cdef int64_t[::1] jobs, ca, cb, cs, cat
    passed, check = np.zeros(n, bool), np.zeros(n)
    ok, chk = passed.view(np.uint8), check
    jobs = np.empty(max(1, n), np.int64)
    for p in range(n):
        x, y = av[p], bv[p]
        if x > y:
            tu, tv = t0, s1
        else:
            tu, tv = t1, s0
        if tu.rank[level][x] >= 0 and tv.rank[level][y] >= 0:
            jobs[nj] = p
            nj += 1
    ca, cb, cs, cat = (np.empty(max(1, nj), np.int64), np.empty(max(1, nj), np.int64), np.empty(max(1, nj), np.int64),
                       np.zeros(nj + 1, np.int64))
    bmeta.p = brc.p = bS.p = bT.p = bV.p = bU.p = bA.p = bR.p = bW.p = bZ.p = bC.p = NULL
    bconds.p = bfl.p = bckr.p = bckc.p = bfail.p = bvals.p = NULL
    bmeta.cap = brc.cap = bS.cap = bT.cap = bV.cap = bU.cap = bA.cap = bR.cap = bW.cap = bZ.cap = bC.cap = 0
    bconds.cap = bfl.cap = bckr.cap = bckc.cap = bfail.cap = bvals.cap = 0
    try:
        j0 = 0
        while j0 < nj:
            total = nrc = 0
            j1 = j0
            while j1 < nj:
                p = jobs[j1]
                x, y = av[p], bv[p]
                u, v = (0, 1) if x > y else (1, 0)
                tu, tv = (t0 if u == 0 else t1), (s0 if v == 0 else s1)
                ka, kb = <int>tu.rank[level][x], <int>tv.rank[level][y]
                lo_a, hi_a, lo_b, hi_b = tu.start[x * m], tu.start[(x + 1) * m], tv.start[y * m], tv.start[(y + 1) * m]
                grow(&brc, nrc + 2 * (2 * 64 + qc), sizeof(int64_t))
                rows = <int64_t *>brc.p + nrc
                parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], parts[6] = level, x, u, TARGET, y, 0, 2
                nr = checked_into(hi_a - lo_a, key64(parts, 7), qc, rows)
                parts[1], parts[2], parts[3], parts[4] = y, v, SOURCE, x
                ncol = checked_into(hi_b - lo_b, key64(parts, 7), qc, rows + nr)
                size = <Py_ssize_t>ka * kb + <Py_ssize_t>nr * (hi_b - lo_b + 2) + <Py_ssize_t>ncol * (hi_a - lo_a + 2)
                if j1 > j0 and total + size > call:
                    break
                grow(&bmeta, (j1 - j0 + 1) * JOB, sizeof(int64_t))
                meta = <int64_t *>bmeta.p + (j1 - j0) * JOB
                meta[JOB_P], meta[JOB_ROWS], meta[JOB_NR], meta[JOB_COLS], meta[JOB_NC], meta[JOB_AT] = (
                    p, nrc, nr, nrc + nr, ncol, total,
                )
                nrc += nr + ncol
                total += size
                j1 += 1
            S, T, V = doubles(&bS, total), doubles(&bT, total), doubles(&bV, total)
            e = 0
            for j in range(j1 - j0):
                meta = <int64_t *>bmeta.p + j * JOB
                p = meta[JOB_P]
                x, y = av[p], bv[p]
                u, v = (0, 1) if x > y else (1, 0)
                tu, tv = (t0 if u == 0 else t1), (s0 if v == 0 else s1)
                ka, kb = <int>tu.rank[level][x], <int>tv.rank[level][y]
                lo_a, hi_a, lo_b, hi_b = tu.start[x * m], tu.start[(x + 1) * m], tv.start[y * m], tv.start[(y + 1) * m]
                tskel, sskel = tu.skeleton[level] + tu.at[level][x], tv.skeleton[level] + tv.at[level][y]
                rows, cols = <int64_t *>brc.p + meta[JOB_ROWS], <int64_t *>brc.p + meta[JOB_COLS]
                for i in range(ka):
                    for c in range(kb):
                        S[e], T[e] = rt[tskel[i]], rs[sskel[c]]
                        e += 1
                for q in range(meta[JOB_NR]):
                    s = rt[lo_a + rows[q]]
                    for c in range(lo_b, hi_b):
                        S[e], T[e] = s, rs[c]
                        e += 1
                for q in range(meta[JOB_NC]):
                    t = rs[lo_b + cols[q]]
                    for i in range(lo_a, hi_a):
                        S[e], T[e] = rt[i], t
                        e += 1
                for q in range(meta[JOB_NR]):
                    s = rt[lo_a + rows[q]]
                    S[e], T[e], S[e + 1], T[e + 1] = s, rs[max(lo_b - 1, 0)], s, rs[min(hi_b, last_s)]
                    e += 2
                for q in range(meta[JOB_NC]):
                    t = rs[lo_b + cols[q]]
                    S[e], T[e], S[e + 1], T[e + 1] = rt[max(lo_a - 1, 0)], t, rt[min(hi_a, last_t)], t
                    e += 2
            done = 0
            while done < total:
                size = min(call, total - done)
                kern.values(size, 1, 1, S + done, T + done, V + done)
                done += size
            values += total
            for j in range(j1 - j0):
                meta = <int64_t *>bmeta.p + j * JOB
                p = meta[JOB_P]
                x, y = av[p], bv[p]
                u, v = (0, 1) if x > y else (1, 0)
                tu, tv = (t0 if u == 0 else t1), (s0 if v == 0 else s1)
                ka, kb = <int>tu.rank[level][x], <int>tv.rank[level][y]
                lo_a, hi_a, lo_b, hi_b = tu.start[x * m], tu.start[(x + 1) * m], tv.start[y * m], tv.start[(y + 1) * m]
                na, nb, nr, ncol = <int>(hi_a - lo_a), <int>(hi_b - lo_b), <int>meta[JOB_NR], <int>meta[JOB_NC]
                rows, cols = <int64_t *>brc.p + meta[JOB_ROWS], <int64_t *>brc.p + meta[JOB_COLS]
                cp = V + meta[JOB_AT]
                er = cp + <Py_ssize_t>ka * kb
                ec = er + <Py_ssize_t>nr * nb
                kk = max(ka, kb)
                conds = doubles(&bconds, max(nr, ncol))
                for q in range(max(nr, ncol)):
                    conds[q] = cv[p]
                fl, ckr, ckc = doubles(&bfl, max(nr, ncol)), doubles(&bckr, nr), doubles(&bckc, ncol)
                floors(er, nr, nb, conds, False, fl)
                for q in range(nr):
                    ckr[q] = tolerance_of(eps, kk, fl[q])
                floors(ec, ncol, na, conds, False, fl)
                for q in range(ncol):
                    ckc[q] = tolerance_of(eps, kk, fl[q])
                chk[p] = max(most(ckr, nr), most(ckc, ncol))
                if not finite(cp, <Py_ssize_t>ka * kb):
                    continue
                R, C = doubles(&bR, <Py_ssize_t>nr * nb), doubles(&bC, <Py_ssize_t>ncol * na)
                memset(R, 0, <Py_ssize_t>nr * nb * sizeof(double))
                memset(C, 0, <Py_ssize_t>ncol * na * sizeof(double))
                if ka > 0 and kb > 0 and nr > 0:
                    U, A = doubles(&bU, <Py_ssize_t>nr * ka), doubles(&bA, <Py_ssize_t>nr * kb)
                    for q in range(nr):
                        tu.carry(level, lo_a + rows[q], U + q * ka)
                    dgemm(&no, &no, &kb, &nr, &ka, &one, cp, &kb, U, &ka, &zero, A, &kb)
                    tv.push(level, y, A, nr, R, nb, lo_b)
                if ka > 0 and kb > 0 and ncol > 0:
                    W, Z = doubles(&bW, <Py_ssize_t>ncol * kb), doubles(&bZ, <Py_ssize_t>ncol * ka)
                    for q in range(ncol):
                        tv.carry(level, lo_b + cols[q], W + q * kb)
                    dgemm(&tr, &no, &ka, &ncol, &kb, &one, cp, &kb, W, &kb, &zero, Z, &ka)
                    tu.push(level, x, Z, ncol, C, na, lo_a)
                grow(&bfail, max(nr, ncol), sizeof(bint))
                fail = <bint *>bfail.p
                worst_r = worst_c = 0.0
                compare_into(er, R, nr, nb, ckr, NULL, pxs + lo_b, 0, ec + <Py_ssize_t>ncol * na, fail, &worst_r)
                fails = count(fail, nr)
                compare_into(ec, C, ncol, na, ckc, NULL, pxt + lo_a, 0, ec + <Py_ssize_t>ncol * na + 2 * nr, fail,
                             &worst_c)
                fails += count(fail, ncol)
                checked += nr + ncol
                failed += fails
                if fails:
                    continue
                ok[p] = 1
                largest = max(largest, worst_r, worst_c)
                grow(&bvals, nvals + <Py_ssize_t>ka * kb, sizeof(double))
                memcpy(<double *>bvals.p + nvals, cp, <Py_ssize_t>ka * kb * sizeof(double))
                nvals += <Py_ssize_t>ka * kb
                ca[ncp], cb[ncp], cs[ncp], cat[ncp + 1] = x, y, v, nvals
                ncp += 1
            j0 = j1
        pooled = np.empty(nvals)
        if nvals:
            pv = pooled
            memcpy(&pv[0], bvals.p, nvals * sizeof(double))
    finally:
        free(bmeta.p)
        free(brc.p)
        free(bS.p)
        free(bT.p)
        free(bV.p)
        free(bU.p)
        free(bA.p)
        free(bR.p)
        free(bW.p)
        free(bZ.p)
        free(bC.p)
        free(bconds.p)
        free(bfl.p)
        free(bckr.p)
        free(bckc.p)
        free(bfail.p)
        free(bvals.p)
    couplings = Couplings(
        np.asarray(ca)[:ncp].copy(), np.asarray(cb)[:ncp].copy(), np.asarray(cs)[:ncp].copy(),
        np.asarray(cat)[: ncp + 1].copy(), pooled,
    )
    return passed, check, couplings, values, checked, failed, largest


cdef struct row_t:
    double lo, hi, r, worst
    Py_ssize_t pos, neg, off


cdef inline double kept(double a) noexcept nogil:
    """An entry's |x| as skeleton.scan keeps it: 0 where it is not finite or below TINY."""
    return a if a <= BIG and a >= TINY else 0.0


cdef void scan_row(const double *x, Py_ssize_t step, Py_ssize_t n, row_t *s) noexcept nogil:
    """Adds n entries x[step j] to a row's least and largest |x| as floors takes them, its largest kept |x| and its
    signs; four lanes break the chains of the maxima, which are exact in any order."""
    cdef Py_ssize_t j, k, end = n - n % 4
    cdef double lo[4]
    cdef double hi[4]
    cdef double r[4]
    cdef double a, v
    for k in range(4):
        lo[k], hi[k], r[k] = s.lo, s.hi, s.r
    for j in range(0, end, 4):
        for k in range(4):
            v = x[step * (j + k)]
            a = fabs(v)
            lo[k] = a if a < lo[k] else lo[k]
            hi[k] = a if a > hi[k] else hi[k]
            a = kept(a)
            r[k] = a if a > r[k] else r[k]
            s.pos += v > 0
            s.neg += v < 0
    for j in range(end, n):
        v = x[step * j]
        a = fabs(v)
        lo[0] = a if a < lo[0] else lo[0]
        hi[0] = a if a > hi[0] else hi[0]
        a = kept(a)
        r[0] = a if a > r[0] else r[0]
        s.pos += v > 0
        s.neg += v < 0
    for k in range(4):
        s.lo = lo[k] if lo[k] < s.lo else s.lo
        s.hi = hi[k] if hi[k] > s.hi else s.hi
        s.r = r[k] if r[k] > s.r else s.r


cdef void widest(const double *x, Py_ssize_t step, Py_ssize_t n, double r, double *cmax) noexcept nogil:
    """The column maxima of skeleton.scan over n entries x[step j]: each kept |x| over its row's largest."""
    cdef Py_ssize_t j
    cdef double u
    for j in range(n):
        u = kept(fabs(x[step * j])) / r if r > 0 else 0.0
        cmax[j] = u if u > cmax[j] else cmax[j]


cdef void misses(
    const double *x, Py_ssize_t step, const double *y, Py_ssize_t n, bint one, const double *cmax, const double *near,
    double check, row_t *s,
) noexcept nogil:
    """skeleton.scan of n entries x[step j] against y, with positions: adds the entries that miss and the largest
    scaled error; near the row's bound at these entries as Side.envelope gives it."""
    cdef Py_ssize_t j, k, end = n - n % 4
    cdef double w[4]
    cdef double v, e, a, scale, err, q
    for k in range(4):
        w[k] = s.worst
    for j in range(0, end, 4):
        for k in range(4):
            v = x[step * (j + k)]
            e = v if kept(fabs(v)) > 0 else 0.0
            a = y[j + k] if fabs(y[j + k]) <= BIG else 0.0
            scale = fabs(e) if one else min(s.r * cmax[j + k], near[j + k])
            err = fabs(e - a)
            q = max(err - TINY, 0.0) / scale if scale > 0 else 0.0
            s.off += err > check * scale + TINY or not fabs(v) <= BIG or not fabs(y[j + k]) <= BIG
            w[k] = q if q > w[k] else w[k]
    for j in range(end, n):
        v = x[step * j]
        e = v if kept(fabs(v)) > 0 else 0.0
        a = y[j] if fabs(y[j]) <= BIG else 0.0
        scale = fabs(e) if one else min(s.r * cmax[j], near[j])
        err = fabs(e - a)
        q = max(err - TINY, 0.0) / scale if scale > 0 else 0.0
        s.off += err > check * scale + TINY or not fabs(v) <= BIG or not fabs(y[j]) <= BIG
        w[0] = q if q > w[0] else w[0]
    for k in range(4):
        s.worst = w[k] if w[k] > s.worst else s.worst


cdef class Chain:
    """The tables of one role and side from a level down to the leaves: table j maps the skeletons of the two children
    to the basis of a box, and the last one the slots of a leaf; together they give the basis at every slot of a box."""

    cdef list hold
    cdef int depth, leaf
    cdef Py_ssize_t slots
    cdef const double **tables
    cdef int *ranks

    def __cinit__(self, tables):
        cdef int j
        cdef const double[::1] t
        self.hold = [np.ascontiguousarray(x, float) for x in tables]
        self.depth = len(self.hold) - 1
        self.leaf = self.hold[self.depth].shape[1]
        self.slots = <Py_ssize_t>self.leaf << self.depth
        self.tables = <const double **>calloc(max(1, len(self.hold)), sizeof(double *))
        self.ranks = <int *>calloc(max(1, len(self.hold)), sizeof(int))
        if self.tables == NULL or self.ranks == NULL:
            raise MemoryError
        for j, x in enumerate(self.hold):
            t = x.ravel()
            self.tables[j], self.ranks[j] = &t[0], x.shape[0]

    def __dealloc__(self):
        free(self.tables)
        free(self.ranks)

    cdef void column(self, int64_t slot, double *out, double *work) noexcept nogil:
        """The basis at one slot of the top box into out: the leaf's column, carried up through the half of each table
        that holds its child; work holds twice the largest rank."""
        cdef int j, i, q, k = self.ranks[self.depth], half, most = 0
        cdef int64_t m
        cdef double x
        cdef double *src
        cdef double *dst
        for j in range(self.depth + 1):
            most = max(most, self.ranks[j])
        src, dst = work, work + most
        for i in range(k):
            src[i] = self.tables[self.depth][i * self.leaf + slot % self.leaf]
        for j in range(self.depth - 1, -1, -1):
            m = <int64_t>self.leaf << (self.depth - j)
            half = (slot % m) >= m // 2
            for i in range(self.ranks[j]):
                x = 0.0
                for q in range(k):
                    x = x + self.tables[j][i * 2 * k + half * k + q] * src[q]
                dst[i] = x
            k = self.ranks[j]
            src, dst = dst, src
        memcpy(out, src, k * sizeof(double))

    cdef int expand(self, const double *coef, int rows, double[::1] work, double[::1] spare) except -1:
        """coef, rows by the top rank, carried down to the leaves: rows 2**depth by the leaf rank, in work."""
        cdef int j, n = rows, k2
        cdef double one = 1.0, nil = 0.0
        cdef char no = b'N'
        cdef double *src = &work[0]
        cdef double *dst = &spare[0]
        memcpy(src, coef, <Py_ssize_t>rows * self.ranks[0] * sizeof(double))
        for j in range(self.depth):
            k2 = 2 * self.ranks[j + 1]
            dgemm(&no, &no, &k2, &n, &self.ranks[j], &one, self.tables[j], &k2, src, &self.ranks[j], &nil, dst, &k2)
            n *= 2
            src, dst = dst, src
        if src != &work[0]:
            memcpy(&work[0], src, <Py_ssize_t>n * self.ranks[self.depth] * sizeof(double))
        return 0

    cdef Py_ssize_t size(self, int rows) noexcept nogil:
        """The doubles expand takes in work and in spare."""
        cdef int j
        cdef Py_ssize_t most = 0
        for j in range(self.depth + 1):
            most = max(most, (<Py_ssize_t>rows << j) * self.ranks[j])
        return max(1, most)

    cdef void row(self, const double *leaves, double *out) noexcept nogil:
        """One row of expand times the leaf table: the approximation at every slot of the top box."""
        cdef int boxes = 1 << self.depth, k = self.ranks[self.depth], leaf = self.leaf
        cdef double one = 1.0, nil = 0.0
        cdef char no = b'N'
        if k > 0:
            dgemm(&no, &no, &leaf, &boxes, &k, &one, self.tables[self.depth], &leaf, leaves, &k, &nil, out, &leaf)
        else:
            memset(out, 0, self.slots * sizeof(double))


cdef class Side:
    """One side of a shared pair check: rows q whose exact entries are L[base[q] + step v[j]] and whose approximation
    is coef[q] times the basis of a chain at the slots v."""

    cdef const double *L
    cdef Py_ssize_t size
    cdef const int64_t *v
    cdef Py_ssize_t[::1] base
    cdef Py_ssize_t half
    cdef double theta
    cdef int rows, n, step, runs
    cdef int64_t[::1] starts, ends
    cdef row_t *stats
    cdef double *cmax
    cdef double *near

    def __cinit__(self):
        self.stats, self.cmax, self.near = NULL, NULL, NULL

    def __dealloc__(self):
        free(self.stats)
        free(self.cmax)
        free(self.near)

    cdef int setup(
        self, const double *L, Py_ssize_t size, base, int step, const int64_t *v, int n, Py_ssize_t half, double theta,
    ) except -1:
        """The rows; L[half] the core at lag 0 of size lags, theta the output shift in steps."""
        cdef int q, j, runs = 0
        self.L, self.size, self.v, self.n, self.step, self.half, self.theta = L, size, v, n, step, half, theta
        self.base = np.ascontiguousarray(base, np.intp)
        self.rows = self.base.shape[0]
        self.stats = <row_t *>calloc(max(1, self.rows), sizeof(row_t))
        self.cmax = <double *>calloc(max(1, n), sizeof(double))
        self.near = <double *>calloc(max(1, n), sizeof(double))
        if self.stats == NULL or self.cmax == NULL or self.near == NULL:
            raise MemoryError
        self.starts, self.ends = np.zeros(max(1, n), np.int64), np.zeros(max(1, n), np.int64)
        for j in range(n):
            if j == 0 or v[j] != v[j - 1] + 1:
                self.starts[runs] = j
                runs += 1
            self.ends[runs - 1] = j + 1
        self.runs = runs
        for q in range(self.rows):
            self.stats[q].lo, self.stats[q].hi = INFINITY, 0.0
        return 0

    cdef inline const double *at(self, int q, Py_ssize_t j) noexcept nogil:
        return self.L + self.base[q] + self.step * self.v[j]

    cdef void tolerances(self, double cond, double eps, int rank, double *out) noexcept nogil:
        """floors and tolerance_of per row: one pass over its exact entries, and on rows not of one sign a second
        for the largest step between neighbouring slots."""
        cdef int q, u
        cdef row_t *s
        cdef double noise
        for q in range(self.rows):
            s = &self.stats[q]
            for u in range(self.runs):
                scan_row(self.at(q, self.starts[u]), self.step, self.ends[u] - self.starts[u], s)
            if self.n > 0 and self.one(q):
                noise = (cond * (log(s.hi) - log(s.lo)) + 1) * MACHINE
            else:
                noise = swing(cond, self.rise(q), s.r, self.n)
            out[q] = tolerance_of(eps, rank, max(4 * MACHINE, noise))

    cdef double rise(self, int q) noexcept nogil:
        """The largest |x_j - x_(j-1)| of row q over its slots in order, of the entries as skeleton.floor keeps them."""
        cdef Py_ssize_t j
        cdef double x, a, last = 0.0, step = 0.0
        for j in range(self.n):
            x = self.at(q, j)[0]
            a = x if kept(fabs(x)) > 0 else 0.0
            step = max(step, fabs(a - last)) if j > 0 else step
            last = a
        return step

    cdef inline bint one(self, int q) noexcept nogil:
        return self.stats[q].pos == self.n or self.stats[q].neg == self.n

    cdef inline double entry(self, int q, Py_ssize_t j) noexcept nogil:
        cdef double x = self.at(q, j)[0]
        return x if kept(fabs(x)) > 0 else 0.0

    cdef inline double position(self, int q, int64_t slot) noexcept nogil:
        """The lag of row q at a slot less theta, in steps."""
        return <double>(self.base[q] + self.step * slot - self.half) - self.theta

    cdef inline double outside(self, int q, int64_t slot) noexcept nogil:
        """Row q's entry at a slot past its ends as skeleton.misses keeps it: 0 below TINY, NaN past the lags."""
        cdef Py_ssize_t at = self.base[q] + self.step * slot
        cdef double x = self.L[at] if 0 <= at < self.size else NAN
        return 0.0 if fabs(x) < TINY else x

    cdef void envelope(self, int q, double check) noexcept nogil:
        """skeleton.misses' bound on row q, of both signs, at its slots in order, into near: SLACK times the hull of
        the kept |x|, or 10 u swing / check where larger, the positions the lags less theta and the neighbours of the
        ends the slots just past them."""
        cdef Py_ssize_t j, n = self.n
        cdef int64_t past
        cdef double a = 0.0, left, here, right, back, x, ahead, after, before, slope
        for j in range(n - 1, -1, -1):
            a = max(a, kept(fabs(self.at(q, j)[0])))
            self.near[j] = a
        if n == 0:
            return
        a, here, x = 0.0, self.entry(q, 0), self.position(q, self.v[0])
        left, back = self.outside(q, self.v[0] - 1), self.position(q, self.v[0] - 1)
        before = secant(left, here, back, x)
        for j in range(n):
            a = max(a, fabs(here))
            past = self.v[j + 1] if j + 1 < n else self.v[n - 1] + 1
            right = self.entry(q, j + 1) if j + 1 < n else self.outside(q, past)
            ahead = self.position(q, past)
            after = secant(here, right, x, ahead)
            slope = min(min(before, after), secant(left, right, back, ahead))
            self.near[j] = max(SLACK * min(a, self.near[j]), 10 * MACHINE * (fabs(x) * slope) / check)
            left, back, here, x, before = here, x, right, ahead, after

    cdef int compare(self, Chain chain, const double *coef, bint empty, const double *check, double *worst) except -1:
        """compare_into against coef times the chain's basis, row by row: the rows that miss, and the largest scaled
        error of the others into worst; empty for an approximation of zeros."""
        cdef int q, u, fails = 0
        cdef Py_ssize_t j, size = chain.size(self.rows), per = (<Py_ssize_t>1 << chain.depth) * chain.ranks[chain.depth]
        cdef bint mixed = False
        cdef double[::1] work = np.empty(size), spare = np.empty(size), row = np.zeros(max(1, chain.slots))
        for q in range(self.rows):
            mixed = mixed or not self.one(q)
        if mixed:
            for q in range(self.rows):
                for u in range(self.runs):
                    j = self.starts[u]
                    widest(self.at(q, j), self.step, self.ends[u] - j, self.stats[q].r, self.cmax + j)
        if not empty and self.rows > 0:
            chain.expand(coef, self.rows, work, spare)
        for q in range(self.rows):
            if not empty:
                chain.row(&work[q * per], &row[0])
            if not self.one(q):
                self.envelope(q, check[q])
            for u in range(self.runs):
                j = self.starts[u]
                misses(self.at(q, j), self.step, &row[self.v[j]], self.ends[u] - j, self.one(q), self.cmax + j,
                       self.near + j, check[q], &self.stats[q])
        for q in range(self.rows):
            if self.stats[q].off:
                fails += 1
            else:
                worst[0] = max(worst[0], self.stats[q].worst)
        return fails


def shared_check(lags, int64_t shift, target_skeleton, source_skeleton, target_tables, source_tables, ti, sj, rows,
                 cols, double cond, double eps, double theta):
    """SharedPlanner.check_pairs at one offset of shift slots, in C on the lags and the tables of each side down to
    the leaves: whether it passed, its CHECK, its coupling (None unless it passed), the rows checked and failed, and
    the largest error; theta the output shift in steps."""
    cdef const double[::1] L = np.ascontiguousarray(lags, float)
    cdef const int64_t[::1] tk = ints(target_skeleton), sk = ints(source_skeleton), vi = ints(ti), vj = ints(sj)
    cdef const int64_t[::1] vr = ints(rows), vc = ints(cols)
    cdef int ka = tk.shape[0], kb = sk.shape[0], nti = vi.shape[0], nsj = vj.shape[0], nr = vr.shape[0]
    cdef int nc = vc.shape[0], q, i, k, kk = max(ka, kb), fails
    cdef Py_ssize_t half = (L.shape[0] - 1) // 2
    cdef int64_t zero = half + shift
    cdef double worst = 0.0, one = 1.0, nil = 0.0, check
    cdef char no = b'N', tr = b'T'
    cdef double[::1] c = np.empty(max(1, ka * kb)), ckr = np.empty(max(1, nr)), ckc = np.empty(max(1, nc))
    cdef double[::1] M = np.zeros(max(1, <Py_ssize_t>nr * kb)), Z = np.zeros(max(1, <Py_ssize_t>nc * ka))
    cdef double[::1] Ar = np.empty(max(1, <Py_ssize_t>nr * ka)), W = np.empty(max(1, <Py_ssize_t>nc * kb))
    cdef double[::1] scratch = np.empty(max([2] + [2 * np.shape(t)[0] for t in (*target_tables, *source_tables)]))
    cdef Chain target = Chain(target_tables), source = Chain(source_tables)
    cdef Side across = Side(), down = Side()
    for i in range(ka):
        for k in range(kb):
            c[i * kb + k] = L[zero + sk[k] - tk[i]]
    across.setup(&L[0], L.shape[0], zero - np.asarray(vr), 1, &vj[0] if nsj else NULL, nsj, half, theta)
    down.setup(&L[0], L.shape[0], zero + np.asarray(vc), -1, &vi[0] if nti else NULL, nti, half, theta)
    across.tolerances(cond, eps, kk, &ckr[0])
    down.tolerances(cond, eps, kk, &ckc[0])
    check = max(most(&ckr[0], nr), most(&ckc[0], nc))
    if not finite(&c[0], <Py_ssize_t>ka * kb):
        return False, check, None, 0, 0, 0.0
    if ka > 0 and kb > 0:
        for q in range(nr):
            target.column(vr[q], &Ar[<Py_ssize_t>q * ka], &scratch[0])
        for q in range(nc):
            source.column(vc[q], &W[<Py_ssize_t>q * kb], &scratch[0])
        if nr:
            dgemm(&no, &no, &kb, &nr, &ka, &one, &c[0], &kb, &Ar[0], &ka, &nil, &M[0], &kb)
        if nc:
            dgemm(&tr, &no, &ka, &nc, &kb, &one, &c[0], &kb, &W[0], &kb, &nil, &Z[0], &ka)
    fails = across.compare(source, &M[0], ka == 0 or kb == 0, &ckr[0], &worst)
    fails += down.compare(target, &Z[0], ka == 0 or kb == 0, &ckc[0], &worst)
    coupling = np.asarray(c)[: ka * kb].reshape(ka, kb).copy() if fails == 0 else None
    return fails == 0, check, coupling, nr + nc, fails, worst


def summary(plan, tree, far, near, failed, ranks):
    """H2.summary on the pooled bases: the near terms whose far parents failed and the far pairs of full rank on both
    sides are summed exactly."""
    depth = tree.depth
    targets = np.bincount(tree.target_boxes, minlength=2**depth)
    sources = np.bincount(tree.source_boxes, minlength=2**depth)
    terms = int((targets[near[0]] * sources[near[1]]).sum())
    exact = int((targets[failed[0]] * sources[failed[1]]).sum())
    for level, pairs in enumerate(far):
        if not len(pairs.a):
            continue
        t0, t1 = (plan.bases[level, TARGET, side].rank[plan.basis_of(pairs.a)] for side in (0, 1))
        s0, s1 = (plan.bases[level, SOURCE, side].rank[plan.basis_of(pairs.b)] for side in (0, 1))
        source_side = pairs.a > pairs.b
        ra, rb = np.where(source_side, t0, t1), np.where(source_side, s1, s0)
        live_a, live_b = plan.live(level, TARGET, pairs.a), plan.live(level, SOURCE, pairs.b)
        full = (ra == live_a) & (rb == live_b) & (ra > 0) & (rb > 0)
        both = targets.reshape(2**level, -1).sum(1)[pairs.a] * sources.reshape(2**level, -1).sum(1)[pairs.b]
        exact += int(both[full].sum())
    every = np.concatenate([r[r >= 0] for r in ranks.values()] or [python.EMPTY])
    return python.Report(
        levels=depth,
        ranks=(int(np.median(every)), int(every.max())) if len(every) else (0, 0),
        checked=plan.checked,
        failed=plan.failed,
        largest=plan.largest,
        bound=max((float(pool.bound.max(initial=0.0)) for pool in plan.bases.values()), default=0.0),
        exact=exact / max(1, len(plan.s) * len(plan.t)),
        boxes=tuple(sorted(plan.boxes)),
        limits=tuple(sorted(plan.limits)),
        values=plan.values + terms,
    )


class Plan(python.Planner):
    """backends.h2.Planner on the core kernel (M10b1): the screen by the core FMM's curves, the bases of each level in
    C; kernel values in r."""

    def __init__(self, Kern kern, points, double eps, tree, budget=None):
        super().__init__(points, eps, tree)
        self.kern, self.dtype = kern, float
        targets = np.ascontiguousarray(kern.mapped(self.s), float)
        sources = np.ascontiguousarray(kern.mapped(self.t), float)
        self.r = [sources[self.order[SOURCE]], targets[self.order[TARGET]]]  # per role, its sorted points in r
        self.coords = [self.s[self.order[TARGET]], self.t[self.order[SOURCE]]]  # per role, the partner's in t
        self.tables = {}
        self.budget, self.exact, self.unchecked = budget, 0, None  # exact blocks, far pairs of the leaves to check

    def structure(self):
        """Planner.structure; its exact blocks and the far pairs of its leaves count against the budget."""
        far, near = super().structure()
        self.exact, self.unchecked = len(near[0]), far[self.tree.depth]
        self.spend()
        return far, near

    def spend(self):
        """OverBudgetError where the bases, couplings and exact blocks so far and the least that the far pairs of the
        leaves still to check hold pass the budget."""
        if self.budget is None:
            return
        pools = [self.bases.get((self.tree.depth, role, side)) for role in (TARGET, SOURCE) for side in (0, 1)]
        pending = 0
        if self.unchecked is not None and all(pool is not None for pool in pools):
            a, b = self.unchecked
            after = a > b
            ka = np.where(after, pools[0].rank[a], pools[1].rank[a])
            kb = np.where(after, pools[3].rank[b], pools[2].rank[b])
            pending = owed(ka, kb, self.tree.size)
        budgeted(
            [x for part in (*self.bases.values(), *self.couplings.values()) for x in vars(part).values()],
            self.exact, self.tree.size, self.budget, pending,
        )

    def descend(self, far):
        """Planner.descend with the far pairs of the leaves from admission checked first, as they cost least; each pair
        is checked on its own, so the plan is the same."""
        depth = self.tree.depth
        a, b = far[depth]
        passed, check = self.check_pairs(depth, a, b)
        first = self.couplings[depth]
        self.exact += len(a) - int(passed.sum())
        self.unchecked = None
        out, (na, nb) = super().descend([*far[:depth], (python.EMPTY, python.EMPTY)])
        self.couplings[depth] = joined(first, self.couplings[depth])
        x, y = np.concatenate([a[passed], out[depth].a]), np.concatenate([b[passed], out[depth].b])
        order = np.lexsort((y, x))
        out[depth] = python.Far(x[order], y[order], np.concatenate([check[passed], out[depth].check])[order])
        return out, (np.concatenate([a[~passed], na]), np.concatenate([b[~passed], nb]))

    def build(self, far):
        """Planner.build, then the tables of each role and side."""
        super().build(far)
        depth = self.tree.depth
        self.tables = {
            (role, side): Tables(self.bases, role, side, depth, self.start[role]) for role in (SOURCE, TARGET)
            for side in (0, 1)
        }

    def check_pairs(self, int level, a, b):
        """Planner.check_pairs in C, after the budget."""
        self.spend()
        if not len(a):
            empty_pairs = np.zeros(0, np.int64)
            self.couplings[level] = Couplings(empty_pairs, empty_pairs, empty_pairs, np.zeros(1, np.int64), np.zeros(0))
            return np.zeros(0, bool), np.zeros(0)
        passed, check, couplings, values, checked, failed, largest = pair_checks(
            self.kern, self.tables, level, self.tree.depth, a, b, self.kernel.condition(level, a, b),
            self.r[TARGET], self.r[SOURCE], self.coords[SOURCE], self.coords[TARGET], self.eps, python.CALL, python.QC,
        )
        self.couplings[level] = couplings
        self.values += values
        self.checked += checked
        self.failed += failed
        self.largest = max(self.largest, largest)
        return passed, check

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
        """Planner.level with the samples, bases and block checks in C, after the budget; a box whose child has no basis
        has none."""
        self.spend()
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
        pool, failures = work.finish(1 << level)
        self.values += work.values
        self.checked += work.checked
        self.failed += work.missed
        self.largest = max(self.largest, work.largest)
        for x, code in failures:
            self.boxes.add((level, x, side))
            if REASONS[code].startswith("MAX_"):
                self.limits.add(REASONS[code])
        return pool


class SharedPlan(python.SharedPlanner):
    """backends.h2.SharedPlanner with the samples, bases and checks in C on one table of the core at every lag between
    slots and one past either end (M10b2)."""

    def __init__(self, points, double eps, tree, budget=None):
        super().__init__(points, eps, tree)
        slots = 2**tree.depth * self.leaf
        self.lags = np.ascontiguousarray(self.core(np.arange(-slots, slots + 1)), float)
        self.budget, self.exact, self.unchecked = budget, python.EMPTY, None  # offsets of exact blocks, of leaf pairs

    def structure(self):
        """SharedPlanner.structure; the offsets of its exact blocks and of the far pairs of its leaves count against the
        budget."""
        far, near = super().structure()
        a, b = far[self.tree.depth]
        self.exact = np.unique(near[1] - near[0])
        self.unchecked = np.setdiff1d(b - a, self.exact)
        self.spend()
        return far, near

    def spend(self):
        """Plan.spend on the shared bases: one exact block per offset, and the offsets of the leaves hold at least a
        coupling or a block each."""
        if self.budget is None:
            return
        pools = [self.bases.get((self.tree.depth, role, side)) for role in (TARGET, SOURCE) for side in (0, 1)]
        pending = 0
        if self.unchecked is not None and all(pool is not None for pool in pools):
            after = self.unchecked > 0
            kt = np.where(after, pools[1].rank[0], pools[0].rank[0])
            ks = np.where(after, pools[2].rank[0], pools[3].rank[0])
            pending = owed(kt, ks, self.tree.size)
        kept = [pool.tables for pool in self.bases.values() if pool.rank[0] >= 0]
        budgeted(
            kept + [x for shift in self.shifts.values() for x in vars(shift).values()],
            len(self.exact), self.tree.size, self.budget, pending,
        )

    def level(self, int level, int role, int side, rows, below):
        """SharedPlanner.level with the samples, bases and block checks in C on the lags, after the budget."""
        self.spend()
        taken = self.sampled(level, role, rows)
        if not len(taken[0]) or (below is not None and below.rank[0] < 0):
            return empty(1)
        m = self.slots(level)
        cand = np.arange(self.leaf) if below is None else np.concatenate([below.skeleton, below.skeleton + m // 2])
        groups = self.groups(level, role, side, taken)
        none = np.zeros(0)
        work = Level(
            level, role, side, self.eps, self.tree.w(level), [0], [0, len(cand)], [0], [len(groups.box)], groups,
            np.zeros(len(groups.box), np.int64), cand, np.zeros(1), none, none, none, lags=self.lags, slots=m,
        )
        work.run(None)
        pool, failures = work.finish(1)
        self.checked += work.checked
        self.failed += work.missed
        self.largest = max(self.largest, work.largest)
        for _, code in failures:
            self.boxes.update((level, box, side) for box in self.owners(0, rows))
            if REASONS[code].startswith("MAX_"):
                self.limits.add(REASONS[code])
        return pool

    def chain(self, int level, int role, int side):
        """The tables of a role and side from a level down to the leaves."""
        pools = [self.bases[j, role, side] for j in range(level, self.tree.depth + 1)]
        return [pool.tables.reshape(int(pool.rank[0]), int(pool.cols[0])) for pool in pools]

    def check_pairs(self, int level, a, b):
        """SharedPlanner.check_pairs with the checks of each offset in C on the lags, after the budget; keeps one
        Shifted per level."""
        self.spend()
        passed, check = np.zeros(len(a), bool), np.zeros(len(a))
        m, d = self.slots(level), b - a
        found = []
        for delta in np.unique(d).tolist():
            u, v = (1, 0) if delta > 0 else (0, 1)
            tb, sb = self.bases[level, TARGET, u], self.bases[level, SOURCE, v]
            if tb.rank[0] < 0 or sb.rank[0] < 0:
                continue
            at = np.flatnonzero(d == delta)
            ti, sj = self.existing(level, TARGET, a[at]), self.existing(level, SOURCE, b[at])
            rows = ti[python.checked(len(ti), python_skeleton.key(level, 0, u, TARGET, delta, 0, 2))]
            cols = sj[python.checked(len(sj), python_skeleton.key(level, 0, v, SOURCE, delta, 0, 2))]
            cond = float(self.kernel.condition(level, a[at[:1]], b[at[:1]])[0])
            ok, value, coupling, rows_checked, rows_failed, worst = shared_check(
                self.lags, delta * m, tb.skeleton, sb.skeleton, self.chain(level, TARGET, u),
                self.chain(level, SOURCE, v), ti, sj, rows, cols, cond, self.eps, self.theta,
            )
            check[at] = value
            self.checked += rows_checked
            self.failed += rows_failed
            if ok:
                passed[at] = True
                self.largest = max(self.largest, worst)
                found.append((delta, v, np.sort(a[at]), coupling))
        sizes = [len(f[2]) for f in found], [f[3].size for f in found]
        self.shifts[level] = Shifted(
            ints([f[0] for f in found]), ints([f[1] for f in found]), ints(np.cumsum([0, *sizes[0]])),
            ints(np.concatenate([f[2] for f in found] or [python.EMPTY])), ints(np.cumsum([0, *sizes[1]])),
            np.concatenate([f[3].ravel() for f in found] or [np.zeros(0)]),
        )
        return passed, check


def owed(ka, kb, Py_ssize_t size):
    """The least bytes that far pairs of ranks ka by kb hold: a coupling, or an exact block of size by size where they
    fail, as where a box has no basis."""
    return 8 * int(np.where((ka < 0) | (kb < 0), size * size, ka * kb).sum())


def budgeted(arrays, Py_ssize_t blocks, Py_ssize_t size, budget, pending=0):
    """A lower bound on the bytes of a plan: the buffers under arrays, each once, blocks exact blocks of size by size
    and pending bytes; OverBudgetError past the budget."""
    seen = {}
    for x in arrays:
        while isinstance(x.base, np.ndarray):
            x = x.base
        seen[id(x)] = x.nbytes
    bound = sum(seen.values()) + 8 * blocks * size * size + pending
    if budget is not None and bound > budget:
        raise OverBudgetError(bound)
    return bound


def shared(points, double eps, tree, budget=None):
    """The shared bases of a core plan on a Toeplitz form (M10b2), as the attributes of CoreH2."""
    plan = SharedPlan(points, eps, tree, budget)
    if python_fmm.outer(plan.left, plan.right, points) is not None:
        raise Fallback("a term that is not finite")
    structure, near = plan.structure()
    plan.build(structure)
    far, failed = plan.descend(structure)
    near = tuple(np.ascontiguousarray(np.concatenate([near[k], failed[k]]), np.int64) for k in (0, 1))
    kept = [pool.tables for pool in plan.bases.values() if pool.rank[0] >= 0]
    bound = budgeted(
        kept + [x for shift in plan.shifts.values() for x in vars(shift).values()],
        len(np.unique(near[1] - near[0])), tree.size, budget,
    )
    ranks = {
        (level, side, role): plan.bases[level, role, side].rank.copy()
        for level in range(2, tree.depth + 1)
        for side in (0, 1)
        for role in (SOURCE, TARGET)
    }
    report = summary(plan, tree, far, near, failed, ranks)
    blocks, held = diagonals(points, tree, near)
    return {
        "bound": bound,
        "shared": True,
        "depth": tree.depth,
        "size": tree.size,
        "first": points.layout.first,
        "targets": len(plan.s),
        "sources": len(plan.t),
        "left": plan.left,
        "right": plan.right,
        "ranks": ranks,
        "boxes": report.boxes,
        "limits": report.limits,
        "far": far,
        "near": near,
        "blocks": blocks,
        "held": held,
        "report": report,
        "messages": python.warning(report),
        "tables": {
            key: pool.tables.reshape(int(pool.rank[0]), int(pool.cols[0]))
            for key, pool in plan.bases.items()
            if pool.rank[0] >= 0
        },
        "shifts": [plan.shifts[level] for level in range(tree.depth + 1)],
    }


def setup(Kern kern, points, double eps, budget=None):
    """The tree, bases and report of a core plan on backend h2 (M10b1), as the attributes of CoreH2."""
    p = python_fmm.order(eps)
    tree = python_fmm.tree(points, p)
    if 2**tree.depth * max(tree.size, p) > MAX_BLAS:
        raise Fallback("a tree past the ints of BLAS")
    if points.layout is not None and points.toeplitz is not None:
        return shared(points, eps, tree, budget)
    plan = Plan(kern, points, eps, tree, budget)
    if python_fmm.outer(plan.left, plan.right, points) is not None:
        raise Fallback("a term that is not finite")
    structure, near = plan.structure()
    plan.build(structure)
    far, failed = plan.descend(structure)
    near = tuple(np.ascontiguousarray(np.concatenate([near[k], failed[k]]), np.int64) for k in (0, 1))
    bound = budgeted(
        [x for part in (*plan.bases.values(), *plan.couplings.values()) for x in vars(part).values()],
        len(near[0]), tree.size, budget,
    )
    ranks = {
        (level, side, role): plan.bases[level, role, side].rank.copy()
        for level in range(2, tree.depth + 1)
        for side in (0, 1)
        for role in (SOURCE, TARGET)
    }
    report = summary(plan, tree, far, near, failed, ranks)
    return {
        "bound": bound,
        "shared": False,
        "depth": tree.depth,
        "size": tree.size,
        "first": points.layout.first,
        "targets": len(plan.s),
        "sources": len(plan.t),
        "left": plan.left,
        "right": plan.right,
        "ranks": ranks,
        "boxes": report.boxes,
        "limits": report.limits,
        "far": far,
        "near": near,
        "blocks": near_field(kern, points, tree, near),
        "held": None,
        "order": [ints(x) for x in plan.order],
        "bases": plan.bases,
        "tables": plan.tables,
        "couplings": [plan.couplings[level] for level in range(tree.depth + 1)],
        "report": report,
        "messages": python.warning(report),
    }


cdef void up(
    Tables s, int depth, int cols, const double *Gs, int ns, double *mu, const Py_ssize_t *base,
) noexcept nogil:
    """The moments of each level of one source side, up its tables from the gathered sources Gs: those of box x at mu +
    base[level] + at[x], rank by cols with the level's total rank as leading dimension."""
    cdef int level, k, n, ld, lb
    cdef int64_t x
    cdef double one = 1.0, zero = 0.0
    cdef char no = b'N', tr = b'T'
    for level in range(depth, SEPARATED - 1, -1):
        ld = <int>max(1, s.at[level][1 << level])
        for x in range(1 << level):
            k = <int>s.rank[level][x]
            if k <= 0:
                continue
            if level == depth:
                n = <int>(s.start[x + 1] - s.start[x])
                dgemm(&tr, &no, &k, &cols, &n, &one, s.tables[level] + s.table_at[level][x], &n, Gs + s.start[x], &ns,
                      &zero, mu + base[level] + s.at[level][x], &ld)
            else:
                n, lb = <int>s.cols[level][x], <int>max(1, s.at[level + 1][2 << level])
                dgemm(&tr, &no, &k, &cols, &n, &one, s.tables[level] + s.table_at[level][x], &n,
                      mu + base[level + 1] + s.at[level + 1][2 * x], &lb, &zero, mu + base[level] + s.at[level][x], &ld)


cdef void down(Tables t, int depth, int cols, double *loc, const Py_ssize_t *base, double *Os, int nt) noexcept nogil:
    """The local coefficients of one target side, down its transposed tables from level 2, into the gathered targets
    Os at the leaves."""
    cdef int level, k, n, ld, lb
    cdef int64_t x
    cdef double one = 1.0
    cdef char no = b'N'
    for level in range(SEPARATED, depth + 1):
        ld = <int>max(1, t.at[level][1 << level])
        for x in range(1 << level):
            k = <int>t.rank[level][x]
            if k <= 0:
                continue
            if level == depth:
                n = <int>(t.start[x + 1] - t.start[x])
                dgemm(&no, &no, &n, &cols, &k, &one, t.tables[level] + t.table_at[level][x], &n,
                      loc + base[level] + t.at[level][x], &ld, &one, Os + t.start[x], &nt)
            else:
                n, lb = <int>t.cols[level][x], <int>max(1, t.at[level + 1][2 << level])
                dgemm(&no, &no, &n, &cols, &k, &one, t.tables[level] + t.table_at[level][x], &n,
                      loc + base[level] + t.at[level][x], &ld, &one,
                      loc + base[level + 1] + t.at[level + 1][2 * x], &lb)


cdef Py_ssize_t offsets(Tables x, int depth, int cols, Py_ssize_t *base) noexcept nogil:
    """Where each level's coefficients start, cols columns of its total rank each; returns their total."""
    cdef int level
    cdef Py_ssize_t total = 0
    for level in range(SEPARATED, depth + 1):
        base[level] = total
        total += max(1, x.at[level][1 << level]) * cols
    return total


cdef int far_field(backend, int cols, const double *G, int ld, double *O) except -1:
    """H2.far_field on the pooled tables (M10b1, Section 6.12): per source side the moments up its tables, the couplings
    into the other side's targets, down their tables; cols columns of ld slots in G and O."""
    cdef int depth = backend.depth, level, u, v, ka, kb, lm, ll, ns_, nt_
    cdef Tables s, t
    cdef const int64_t[::1] src = backend.order[SOURCE], tgt = backend.order[TARGET], a, b, side, at
    cdef const double[::1] values
    cdef Py_ssize_t ns = src.shape[0], nt = tgt.shape[0], first = backend.first, q, c
    cdef Py_ssize_t mb[2][64]
    cdef Py_ssize_t lbase[64]
    cdef double one = 1.0
    cdef char no = b'N', tr = b'T'
    cdef double[::1] gs = np.empty(max(1, ns * cols)), ot = np.zeros(max(1, nt * cols)), loc
    cdef double[::1] mu0, mu1
    cdef double *mu
    cdef Tables s0 = backend.tables[SOURCE, 0], s1 = backend.tables[SOURCE, 1]
    ns_, nt_ = <int>max(1, ns), <int>max(1, nt)
    with nogil:
        for c in range(cols):
            for q in range(ns):
                gs[c * ns + q] = G[c * ld + src[q]]
    mu0, mu1 = np.empty(offsets(s0, depth, cols, mb[0])), np.empty(offsets(s1, depth, cols, mb[1]))
    with nogil:
        up(s0, depth, cols, &gs[0], ns_, &mu0[0], mb[0])
        up(s1, depth, cols, &gs[0], ns_, &mu1[0], mb[1])
    for u in range(2):
        v, t, s = 1 - u, backend.tables[TARGET, u], backend.tables[SOURCE, 1 - u]
        loc = np.zeros(offsets(t, depth, cols, lbase))
        mu = &mu0[0] if v == 0 else &mu1[0]
        for level in range(SEPARATED, depth + 1):
            couplings = backend.couplings[level]
            a, b, side, at, values = couplings.a, couplings.b, couplings.side, couplings.at, couplings.values
            lm, ll = <int>max(1, s.at[level][1 << level]), <int>max(1, t.at[level][1 << level])
            with nogil:
                for q in range(a.shape[0]):
                    if side[q] != v:
                        continue
                    ka, kb = <int>t.rank[level][a[q]], <int>s.rank[level][b[q]]
                    if ka <= 0 or kb <= 0:
                        continue
                    dgemm(&tr, &no, &ka, &cols, &kb, &one, &values[at[q]], &kb,
                          mu + mb[v][level] + s.at[level][b[q]], &lm, &one, &loc[lbase[level] + t.at[level][a[q]]], &ll)
        with nogil:
            down(t, depth, cols, &loc[0], lbase, &ot[0], nt_)
    with nogil:
        for c in range(cols):
            for q in range(nt):
                O[c * ld + first + tgt[q]] += ot[c * nt + q]
    return 0


cdef int shifted(backend, int cols, const double *G, double *O) except -1:
    """The far field of a shared plan: moments up each source side, couplings per offset into the other side, then down
    each target side; G and O hold cols columns of 2^depth leaf slots, box x of a level at column c 2^level + x."""
    cdef int depth = backend.depth, leaf = backend.size, level, u, v, k, kl, kt, ks, wide, half, run
    cdef Py_ssize_t B, q, i, hi, r, c, a0, d
    cdef double one = 1.0, zero = 0.0
    cdef char no = b'N', tr = b'T'
    cdef const double[:, ::1] T
    cdef double[::1] mu, here, loc
    cdef const int64_t[::1] delta, side, starts, a, at
    cdef const double[::1] values
    cdef const double *cp
    cdef double *mp
    cdef double *hp
    tables, moments = backend.tables, {}
    for v in range(2):
        for level in range(depth, SEPARATED - 1, -1):
            if (level, SOURCE, v) not in tables:
                break
            T = tables[level, SOURCE, v]
            k, kl, wide = T.shape[0], T.shape[1], cols << level
            mu = np.zeros(max(1, <Py_ssize_t>k * wide))
            if k and kl:
                if level == depth:
                    mp = <double *>G
                else:
                    here = moments[level + 1, v]
                    mp = &here[0]
                dgemm(&tr, &no, &k, &wide, &kl, &one, &T[0, 0], &kl, mp, &kl, &zero, &mu[0], &k)
            moments[level, v] = mu
    for u in range(2):
        v, started, kt = 1 - u, False, 0
        for level in range(SEPARATED, depth + 1):
            if (level, TARGET, u) not in tables:
                continue
            kt, B = tables[level, TARGET, u].shape[0], 1 << level
            here = np.zeros(max(1, <Py_ssize_t>kt * (cols << level)))
            if started:
                T = tables[level - 1, TARGET, u]
                k, kl, half = T.shape[0], T.shape[1], cols << (level - 1)
                if k and kl:
                    dgemm(&no, &no, &kl, &half, &k, &one, &T[0, 0], &kl, &loc[0], &k, &zero, &here[0], &kl)
            started, loc = True, here
            if kt == 0 or (level, SOURCE, v) not in tables:
                continue
            ks, mu, s = tables[level, SOURCE, v].shape[0], moments[level, v], backend.shifts[level]
            if ks == 0:
                continue
            delta, side, starts, a, at, values = s.delta, s.side, s.starts, s.a, s.at, s.values
            with nogil:
                for q in range(delta.shape[0]):
                    if side[q] != v:
                        continue
                    cp, d, i, hi = &values[at[q]], delta[q], starts[q], starts[q + 1]
                    while i < hi:
                        r = i + 1
                        while r < hi and a[r] == a[r - 1] + 1:
                            r += 1
                        run, a0 = <int>(r - i), a[i]
                        for c in range(cols):
                            mp, hp = &mu[(c * B + a0 + d) * ks], &here[(c * B + a0) * kt]
                            dgemm(&tr, &no, &kt, &run, &ks, &one, <double *>cp, &ks, mp, &ks, &one, hp, &kt)
                        i = r
        if started and kt:
            T, wide = tables[depth, TARGET, u], cols << depth
            dgemm(&no, &no, &leaf, &wide, &kt, &one, &T[0, 0], &leaf, &loc[0], &kt, &one, O, &leaf)
    return 0


def run(backend, f, corrections):
    """T f, plus C f where corrections is given, for f of shape (n,) or (n, m), real or complex: H2.apply in C, each
    column scaled by its own power of 2 within 2^SPAN and the columns in chunks, as in fmm.run."""
    x, complex_, shape = split(f)
    cdef Py_ssize_t n = backend.sources, m = backend.targets, kc = x.shape[1]
    if x.shape[0] != n:
        raise ValueError(f"f must have {n} rows, got {x.shape[0]}")
    if corrections is not None and corrections.shape != (m, n):
        raise ValueError(f"the corrections must have shape {(m, n)}, got {corrections.shape}")
    out = np.zeros((m, kc), order="F")
    if m == 0 or kc == 0:
        return join(out, complex_, shape)
    cdef const double[::1, :] X = x
    cdef double[::1, :] R = out
    cdef const double[::1] left = np.ascontiguousarray(backend.left, float)
    cdef const double[::1] right = np.ascontiguousarray(backend.right, float)
    cdef int size = backend.size, depth = backend.depth, cols, ld
    cdef Py_ssize_t leaves = 1 << depth, N = leaves * size, first = backend.first, c0, c, i, j, ch
    cdef Py_ssize_t chunk = max(1, min(kc, MAX_BLAS // leaves))
    ld = <int>N
    scale = np.zeros(kc, np.intc)
    cdef int[::1] k = scale
    with nogil:
        exponents(X, k)
    cdef double[::1] G = np.zeros(N * chunk), O = np.empty(N * chunk)
    for c0 in range(0, kc, chunk):
        ch = min(chunk, kc - c0)
        cols = <int>ch
        with nogil:
            for c in range(ch):
                for j in range(n):
                    G[c * N + j] = right[j] * ldexp(X[j, c0 + c], -k[c0 + c])
            memset(&O[0], 0, N * ch * sizeof(double))
        group(backend.blocks, size, cols, &G[0], ld, &O[0], ld)
        if backend.held is not None:
            group(backend.held, size, cols, &G[0], ld, &O[0], ld)
        if backend.shared:
            shifted(backend, cols, &G[0], &O[0])
        elif depth >= SEPARATED:
            far_field(backend, cols, &G[0], ld, &O[0])
        with nogil:
            for c in range(ch):
                for i in range(m):
                    R[i, c0 + c] = ldexp(O[c * N + first + i] * left[i], k[c0 + c])
    cdef const int64_t[::1] indptr, indices
    cdef const double[::1] data
    if corrections is not None and corrections.nnz:
        indptr = np.ascontiguousarray(corrections.indptr, np.int64)
        indices = np.ascontiguousarray(corrections.indices, np.int64)
        data = np.ascontiguousarray(corrections.data, float)
        with nogil:
            csr_add(m, &indptr[0], &indices[0], &data[0], &X[0, 0], n, kc, &R[0, 0], m)
    return join(out, complex_, shape)
