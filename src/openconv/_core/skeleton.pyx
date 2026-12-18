# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""The decomposition of sampled blocks of the H² backend in C (M10b1, Sections 6.3 to 6.5): backends/skeleton.py
on real blocks, with the same generator, scaling, strong rank-revealing QR, checks and LAPACK routines."""

from libc.math cimport INFINITY, fabs, isfinite, isnan, log
from libc.stdint cimport int64_t, uint8_t, uint64_t
from libc.stdlib cimport free, malloc, qsort
from libc.string cimport memcpy, memmove, memset
from scipy.linalg.cython_blas cimport dgemm
from scipy.linalg.cython_lapack cimport dgeqp3, dgeqrf, dtrtrs

import numpy as np

from openconv.backends import h2 as python_h2
from openconv.backends import skeleton as python

cdef double MACHINE = python.MACHINE
cdef double TINY = python.TINY
cdef double SLACK = python.SLACK
cdef uint64_t SEED = int(python.SEED)
cdef uint64_t GOLDEN = int(python.GOLDEN)
cdef uint64_t MIX1 = 0xBF58476D1CE4E5B9
cdef uint64_t MIX2 = 0x94D049BB133111EB


ctypedef struct scratch_t:  # the parts of the work of one block
    double *mF  # the scaled block, column-major
    double *A  # the QR
    double *B  # R11^-1 R12, column-major
    double *L  # R11 row-major, as scipy hands it to dtrtrs
    double *T0  # the table of identify, rows in skeleton order
    double *Ej  # the skeleton columns of the block, row-major
    double *Ap  # the block through the table
    double *D  # the column divisors
    double *tau
    double *cmax
    double *Fl  # the floors
    double *W  # the row weights
    double *chk  # the row checks
    double *lapack
    int *piv
    int *where
    int64_t *J
    uint8_t *colmiss


cdef uint64_t mix64(uint64_t x) noexcept nogil:
    """SplitMix64."""
    cdef uint64_t z = x + GOLDEN
    z = (z ^ (z >> 30)) * MIX1
    z = (z ^ (z >> 27)) * MIX2
    return z ^ (z >> 31)


cdef uint64_t key64(const int64_t *parts, int count) noexcept nogil:
    """skeleton.key of one state: SplitMix64 folded over the parts."""
    cdef uint64_t h = SEED
    cdef int i
    for i in range(count):
        h = mix64(h ^ <uint64_t>parts[i])
    return h


cdef int draw_into(uint64_t state, int64_t size, int count, int64_t *out) noexcept nogil:
    """skeleton.draw of one state: the first count distinct of 2 count draws below size, sorted and padded with -1;
    returns the rows kept."""
    cdef int i, kept = 0, lo, hi, mid
    cdef int64_t v
    if size <= count:
        for i in range(count):
            out[i] = i if i < size else -1
        return <int>max(size, 0)
    for i in range(2 * count):
        if kept == count:
            break
        v = <int64_t>(mix64(state + <uint64_t>i * GOLDEN) % <uint64_t>size)
        lo, hi = 0, kept
        while lo < hi:
            mid = (lo + hi) // 2
            if out[mid] < v:
                lo = mid + 1
            else:
                hi = mid
        if lo < kept and out[lo] == v:
            continue
        memmove(out + lo + 1, out + lo, (kept - lo) * sizeof(int64_t))
        out[lo] = v
        kept += 1
    for i in range(kept, count):
        out[i] = -1
    return kept


cdef int ascending(const void *a, const void *b) noexcept nogil:
    cdef int64_t x = (<const int64_t *>a)[0], y = (<const int64_t *>b)[0]
    return (x > y) - (x < y)


cdef int checked_into(int64_t m, uint64_t state, int qc, int64_t *out) noexcept nogil:
    """h2.checked: the rows of a box of m points that a pair check takes, sorted; returns their count, at most
    2 * 64 + qc."""
    cdef int n = 2, i, kept = 0
    cdef int64_t g = 0, lo, hi
    if m <= qc:
        for i in range(m):
            out[i] = i
        return <int>m
    out[0], out[1] = 0, m - 1
    while 2 * g < m // 2:
        g = max(1, 2 * g)
        out[n], out[n + 1] = g, m - 1 - g
        n += 2
    for i in range(qc):
        lo, hi = i * m // qc, (i + 1) * m // qc
        out[n] = lo + <int64_t>(mix64(state + <uint64_t>i * GOLDEN) % <uint64_t>(hi - lo))
        n += 1
    qsort(out, n, sizeof(int64_t), ascending)
    for i in range(n):
        if kept == 0 or out[i] != out[kept - 1]:
            out[kept] = out[i]
            kept += 1
    return kept


cdef double swing(double condition, double step, double big, int n) noexcept nogil:
    """skeleton.floor's noise of a real row not of one sign, from its largest step and largest entry; 0 where that
    entry is 0."""
    return (4 * condition * min(step / big, 2.0) * (n - 1) + 1) * MACHINE if big > 0 else 0.0


cdef void floors(
    const double *block, int rows, int cols, const double *conditions, bint lags, double *out,
) noexcept nogil:
    """skeleton.floor of a real block, row-major: per row the FMM's noise across the columns on rows of one sign, else
    swing where the conditions count lags, at least 4u."""
    cdef int i, j
    cdef bint pos, neg
    cdef double lo, hi, x, a, last, step, big, noise
    for i in range(rows):
        pos, neg, lo, hi, last, step, big = True, True, INFINITY, 0.0, 0.0, 0.0, 0.0
        for j in range(cols):
            x = block[<Py_ssize_t>i * cols + j]
            pos, neg = pos and x > 0, neg and x < 0
            lo, hi = min(lo, fabs(x)), max(hi, fabs(x))
            a = x if isfinite(x) and fabs(x) >= TINY else 0.0
            step = max(step, fabs(a - last)) if j > 0 else step
            big, last = max(big, fabs(a)), a
        if cols > 0 and (pos or neg):
            noise = (conditions[i] * (log(hi) - log(lo)) + 1) * MACHINE
        else:
            noise = swing(conditions[i], step, big, cols) if lags else 0.0
        out[i] = max(4 * MACHINE, noise)


cdef double tolerance_of(double eps, int rank, double floor) noexcept nogil:
    """skeleton.tolerance of one row."""
    return max(eps / 10, 2 * (rank + 1) * MACHINE + 2 * floor)


cdef int query(int rows, int cols, bint pivoting) noexcept nogil:
    """The workspace dgeqp3 or dgeqrf asks for, as scipy queries it."""
    cdef int info = 0, lwork = -1, lda = max(1, rows), jp = 0
    cdef double a = 0.0, tau = 0.0, w = 0.0
    if pivoting:
        dgeqp3(&rows, &cols, &a, &lda, &jp, &tau, &w, &lwork, &info)
    else:
        dgeqrf(&rows, &cols, &a, &lda, &tau, &w, &lwork, &info)
    return max(1, <int>w)


cdef Py_ssize_t work_size(int rows, int cols) noexcept nogil:
    """The doubles basis_into takes as work for a block of rows by cols; it grows with both."""
    cdef Py_ssize_t rc = <Py_ssize_t>rows * cols
    return 7 * rc + 7 * <Py_ssize_t>cols + 3 * <Py_ssize_t>rows + max(query(rows, cols, True), query(rows, cols, False))


cdef void lay(double *work, int rows, int cols, scratch_t *s) noexcept nogil:
    cdef Py_ssize_t rc = <Py_ssize_t>rows * cols
    s.mF, s.A, s.B, s.L = work, work + rc, work + 2 * rc, work + 3 * rc
    s.T0, s.Ej, s.Ap = work + 4 * rc, work + 5 * rc, work + 6 * rc
    work += 7 * rc
    s.D, s.tau, s.cmax = work, work + cols, work + 2 * cols
    s.piv, s.where = <int *>(work + 3 * cols), <int *>(work + 4 * cols)
    s.J, s.colmiss = <int64_t *>(work + 5 * cols), <uint8_t *>(work + 6 * cols)
    work += 7 * cols
    s.Fl, s.W, s.chk = work, work + rows, work + 2 * rows
    s.lapack = work + 3 * rows


cdef inline double clean(double x) noexcept nogil:
    return 0.0 if fabs(x) < TINY else x


cdef void scale_into(
    const double *block, int rows, int cols, const double *weights, double *mF, double *rd, double *D,
) noexcept nogil:
    """skeleton.scaled into a column-major mF: over the row maxima, times the weights, over the column maxima."""
    cdef int i, j
    cdef double r, x
    for i in range(rows):
        r = 0.0
        for j in range(cols):
            r = max(r, fabs(clean(block[<Py_ssize_t>i * cols + j])))
        if rd != NULL:
            rd[i] = r
        x = r if r > 0 else 1.0
        for j in range(cols):
            mF[i + <Py_ssize_t>j * rows] = clean(block[<Py_ssize_t>i * cols + j]) / x
            if weights != NULL:
                mF[i + <Py_ssize_t>j * rows] = mF[i + <Py_ssize_t>j * rows] * weights[i]
    for j in range(cols):
        r = 0.0
        for i in range(rows):
            r = max(r, fabs(mF[i + <Py_ssize_t>j * rows]))
        D[j] = r
        x = r if r > 0 else 1.0
        for i in range(rows):
            mF[i + <Py_ssize_t>j * rows] = mF[i + <Py_ssize_t>j * rows] / x


cdef double frame_into(
    const double *block, int rows, int cols, double eps, const double *conditions, bint lags, scratch_t *s,
) noexcept nogil:
    """skeleton.frame: floors in s.Fl, the scaled block in s.mF, its column divisors in s.D; returns the tolerance."""
    cdef int i
    cdef double least = INFINITY
    floors(block, rows, cols, conditions, lags, s.Fl)
    for i in range(rows):
        s.W[i] = max(1e-3 * eps, s.Fl[i])
        least = min(least, s.W[i])
    if rows == 0:
        least = max(1e-3 * eps, 4 * MACHINE)
    for i in range(rows):
        s.W[i] = least / s.W[i]
    scale_into(block, rows, cols, s.W, s.mF, NULL, s.D)
    return least


cdef void table_into(
    int cols, int k, const int *piv, const double *B, int *where, int64_t *J, double *T0,
) noexcept nogil:
    """The table of identify with its rows in skeleton order: 1 at each skeleton column, the solved t elsewhere."""
    cdef int c, i, j, r = 0, nrhs = cols - k
    cdef double *row
    for c in range(cols):
        where[c] = -1
    for i in range(k):
        where[piv[i]] = i
    for c in range(cols):
        i = where[c]
        if i < 0:
            continue
        J[r] = c
        row = T0 + <Py_ssize_t>r * cols
        memset(row, 0, cols * sizeof(double))
        row[c] = 1.0
        for j in range(nrhs):
            row[piv[k + j]] = B[i + <Py_ssize_t>j * k]
        r += 1


cdef int identify_into(
    int rows, int cols, double tol, const double *scales, const limits_t *limits, scratch_t *s, int *rank,
) except -1 nogil:
    """skeleton.identify of s.mF: the skeleton in s.J, the table in s.T0 and its rank; SWAPS past max_swaps."""
    cdef int info = 0, lda = max(1, rows), k = 0, i, j, c, nrhs, one = 1, swap, bi, bj, lwork
    cdef Py_ssize_t rc = <Py_ssize_t>rows * cols
    cdef double d0, x, best
    cdef bint nan
    cdef char up = b'U', lo = b'L', no = b'N', tr = b'T'
    rank[0] = 0
    if rc == 0:
        return FOUND
    memcpy(s.A, s.mF, rc * sizeof(double))
    memset(s.piv, 0, cols * sizeof(int))
    lwork = query(rows, cols, True)
    dgeqp3(&rows, &cols, s.A, &lda, s.piv, s.tau, s.lapack, &lwork, &info)
    for c in range(cols):
        s.piv[c] -= 1
    d0 = fabs(s.A[0])
    for i in range(min(rows, cols)):
        if fabs(s.A[i + <Py_ssize_t>i * rows]) > tol * d0:
            k += 1
    for swap in range(limits.max_swaps + 1):
        nrhs = cols - k
        if k == 0 or nrhs == 0:
            table_into(cols, k, s.piv, s.B, s.where, s.J, s.T0)
            rank[0] = k
            return FOUND
        for j in range(nrhs):
            for i in range(k):
                s.B[i + <Py_ssize_t>j * k] = s.A[i + <Py_ssize_t>(k + j) * rows]
        if k == 1:  # scipy's slice of one entry is Fortran-contiguous: it solves the upper system
            s.L[0] = s.A[0]
            dtrtrs(&up, &no, &no, &one, &nrhs, s.L, &one, s.B, &one, &info)
        else:
            for i in range(k):
                for j in range(k):
                    s.L[<Py_ssize_t>i * k + j] = s.A[i + <Py_ssize_t>j * rows] if j >= i else 0.0
            dtrtrs(&lo, &tr, &no, &k, &nrhs, s.L, &k, s.B, &k, &info)
        if info > 0:
            with gil:
                raise np.linalg.LinAlgError(f"singular matrix: resolution failed at diagonal {info - 1}")
        if scales != NULL:
            for j in range(nrhs):
                for i in range(k):
                    s.B[i + <Py_ssize_t>j * k] = s.B[i + <Py_ssize_t>j * k] * scales[s.piv[k + j]] / scales[s.piv[i]]
        best, bi, bj, nan = -1.0, 0, 0, False
        for i in range(k):  # the first largest |t| in row-major order, as argmax
            for j in range(nrhs):
                x = fabs(s.B[i + <Py_ssize_t>j * k])
                if isnan(x):
                    bi, bj, nan = i, j, True
                    break
                if x > best:
                    best, bi, bj = x, i, j
            if nan:
                break
        if not nan and best <= limits.F:
            table_into(cols, k, s.piv, s.B, s.where, s.J, s.T0)
            rank[0] = k
            return FOUND
        c = s.piv[bi]
        s.piv[bi] = s.piv[k + bj]
        s.piv[k + bj] = c
        for c in range(cols):
            memcpy(s.A + <Py_ssize_t>c * rows, s.mF + <Py_ssize_t>s.piv[c] * rows, rows * sizeof(double))
        lwork = query(rows, cols, False)
        dgeqrf(&rows, &cols, s.A, &lda, s.tau, s.lapack, &lwork, &info)
    return SWAPS


cdef inline double entry(double v) noexcept nogil:
    """An entry as skeleton.misses keeps it: 0 where it is not finite or below TINY."""
    return v if isfinite(v) and fabs(v) >= TINY else 0.0


cdef inline double outside(double v) noexcept nogil:
    """An entry beyond a row's end as skeleton.misses keeps it: 0 below TINY, else as it is."""
    return 0.0 if fabs(v) < TINY else v


cdef void scan(
    const double *exact,
    const double *approx,
    int rows,
    int cols,
    const double *check,
    const double *colscale,
    double *cmax,
    double *suffix,
    const double *positions,
    Py_ssize_t stride,
    const double *beyond,
    uint8_t *miss,
    double *ratio,
    bint *fail,
    double *largest,
    uint8_t *colmiss,
) noexcept nogil:
    """skeleton.misses entry by entry, row-major: per entry miss and ratio, per row fail, the largest ratio of rows
    that pass, per column a miss; each output NULL for none, cmax the column scratch where colscale is NULL; on rows
    of both signs the positions of row i at positions + i stride, one more at either end, and the entries past its
    ends at beyond + 2 i, with suffix a column scratch, or NULL for none."""
    cdef int i, j
    cdef Py_ssize_t at
    cdef const double *x
    cdef double r, e, unit, c, scale, err, a, q, worst = 0.0, row_worst, prefix, before = 0.0, after, left = 0.0, right, near
    cdef bint pos, neg, one, off, row_fail
    if colscale == NULL:
        for j in range(cols):
            cmax[j] = 0.0
        for i in range(rows):
            r = 0.0
            for j in range(cols):
                at = <Py_ssize_t>i * cols + j
                e = exact[at] if isfinite(exact[at]) and fabs(exact[at]) >= TINY else 0.0
                r = max(r, fabs(e))
            for j in range(cols):
                at = <Py_ssize_t>i * cols + j
                e = exact[at] if isfinite(exact[at]) and fabs(exact[at]) >= TINY else 0.0
                unit = fabs(e) / r if r > 0 else 0.0
                cmax[j] = max(cmax[j], unit)
    if colmiss != NULL:
        memset(colmiss, 0, cols)
    for i in range(rows):
        r, pos, neg = 0.0, True, True
        for j in range(cols):
            at = <Py_ssize_t>i * cols + j
            e = exact[at] if isfinite(exact[at]) and fabs(exact[at]) >= TINY else 0.0
            r = max(r, fabs(e))
            pos, neg = pos and exact[at] > 0, neg and exact[at] < 0
        one, row_fail, row_worst, prefix = pos or neg, False, 0.0, 0.0
        if positions != NULL and not one:
            for j in range(cols - 1, -1, -1):
                at = <Py_ssize_t>i * cols + j
                e = exact[at] if isfinite(exact[at]) and fabs(exact[at]) >= TINY else 0.0
                suffix[j] = max(fabs(e), suffix[j + 1]) if j + 1 < cols else fabs(e)
        for j in range(cols):
            at = <Py_ssize_t>i * cols + j
            e = exact[at] if isfinite(exact[at]) and fabs(exact[at]) >= TINY else 0.0
            unit = fabs(e) / r if r > 0 else 0.0
            c = cmax[j] if colscale == NULL else max(colscale[j], unit)
            scale = fabs(e) if one else r * c
            if positions != NULL and not one:
                prefix = max(prefix, fabs(e))
                x = positions + i * stride
                if j == 0:
                    left = outside(beyond[2 * i])
                    before = secant(left, e, x[0], x[1])
                right = entry(exact[at + 1]) if j + 1 < cols else outside(beyond[2 * i + 1])
                after = secant(e, right, x[j + 1], x[j + 2])
                near = min(min(before, after), secant(left, right, x[j], x[j + 2]))
                near = max(SLACK * min(prefix, suffix[j]), 10 * MACHINE * (fabs(x[j + 1]) * near) / check[i])
                scale, before, left = min(scale, near), after, e
            a = approx[at]
            err = fabs(e - (a if isfinite(a) else 0.0))
            q = max(err - TINY, 0.0) / scale if scale > 0 else 0.0
            off = err > check[i] * scale + TINY or not isfinite(exact[at]) or not isfinite(a)
            if miss != NULL:
                miss[at] = off
            if ratio != NULL:
                ratio[at] = q
            if colmiss != NULL and off:
                colmiss[j] = 1
            row_fail = row_fail or off
            row_worst = max(row_worst, q)
        if fail != NULL:
            fail[i] = row_fail
        if not row_fail:
            worst = max(worst, row_worst)
    if largest != NULL:
        largest[0] = worst


cdef int compare_into(
    const double *exact,
    const double *approx,
    int rows,
    int cols,
    const double *check,
    const double *colscale,
    const double *positions,
    Py_ssize_t stride,
    const double *beyond,
    bint *fail,
    double *largest,
) except -1 nogil:
    """skeleton.compare, row-major: rows with an entry that misses, and the largest scaled error of the others; the
    positions as scan takes them."""
    cdef double *work = NULL
    if cols > 0 and (colscale == NULL or positions != NULL):
        work = <double *>malloc(2 * cols * sizeof(double))
        if work == NULL:
            with gil:
                raise MemoryError
    scan(exact, approx, rows, cols, check, colscale, work, work + cols if positions != NULL else NULL, positions, stride,
         beyond, NULL, NULL, fail, largest, NULL)
    free(work)
    return 0


cdef int forced_into(
    const double *block, int rows, int cols, int k, const double *check, int max_rank, scratch_t *s,
    int64_t *skeleton, double *table, int *rank,
) except -1 nogil:
    """skeleton.forced of the skeleton s.J and table s.T0: each column that misses its check joins the skeleton with
    its own unit row; RANK past max_rank, else the skeleton, table and rank in the outputs."""
    cdef int r, q, c, n = k
    cdef double one = 1.0, zero = 0.0
    cdef char no = b'N'
    cdef double *row
    for r in range(rows):
        for q in range(k):
            s.Ej[<Py_ssize_t>r * k + q] = clean(block[<Py_ssize_t>r * cols + s.J[q]])
    if k > 0 and rows > 0 and cols > 0:
        dgemm(&no, &no, &cols, &rows, &k, &one, s.T0, &cols, s.Ej, &k, &zero, s.Ap, &cols)
    else:
        memset(s.Ap, 0, <Py_ssize_t>rows * cols * sizeof(double))
    scan(block, s.Ap, rows, cols, check, NULL, s.cmax, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, s.colmiss)
    for q in range(k):
        s.colmiss[s.J[q]] = 0
    for c in range(cols):
        n += s.colmiss[c]
    if n > max_rank:
        return RANK
    rank[0] = n
    if n == k:
        memcpy(skeleton, s.J, k * sizeof(int64_t))
        memcpy(table, s.T0, <Py_ssize_t>k * cols * sizeof(double))
        return FOUND
    for c in range(cols):
        s.where[c] = -1
    for q in range(k):
        s.where[s.J[q]] = q
    n = 0
    for c in range(cols):
        if s.where[c] < 0 and not s.colmiss[c]:
            continue
        row = table + <Py_ssize_t>n * cols
        if s.where[c] >= 0:
            memcpy(row, s.T0 + <Py_ssize_t>s.where[c] * cols, cols * sizeof(double))
        else:
            memset(row, 0, cols * sizeof(double))
        skeleton[n] = c
        n += 1
    for r in range(n):
        row = table + <Py_ssize_t>r * cols
        for q in range(n):
            row[skeleton[q]] = 0.0
        row[skeleton[r]] = 1.0
    return FOUND


cdef int basis_into(
    const double *block,
    int rows,
    int cols,
    double eps,
    const double *conditions,
    bint lags,
    const limits_t *limits,
    int64_t *skeleton,
    double *table,
    int *rank,
    double *floor,
    double *bound,
    double *work,
) except -1 nogil:
    """skeleton.basis of a real row-major block: FOUND with the skeleton, the table (rank by cols, row-major, at most
    max_rank rows), the floor and the bound; NOT_FINITE, SWAPS or RANK otherwise. work: work_size(rows, cols)."""
    cdef Py_ssize_t e, rc = <Py_ssize_t>rows * cols
    cdef int i, k = 0, status
    cdef double least, b = 0.0
    cdef scratch_t s
    for e in range(rc):
        if not isfinite(block[e]):
            return NOT_FINITE
    lay(work, rows, cols, &s)
    least = frame_into(block, rows, cols, eps, conditions, lags, &s)
    status = identify_into(rows, cols, least, s.D, limits, &s, &k)
    if status != FOUND:
        return status
    for i in range(rows):
        s.chk[i] = tolerance_of(eps, k, s.Fl[i])
    status = forced_into(block, rows, cols, k, s.chk, limits.max_rank, &s, skeleton, table, rank)
    if status != FOUND:
        return status
    for e in range(<Py_ssize_t>rank[0] * cols):
        b = max(b, fabs(table[e]))
    floor[0], bound[0] = least, b
    return FOUND


cdef int rank_into(
    const double *block, int rows, int cols, double eps, const double *conditions, bint lags, double *work,
) noexcept nogil:
    """skeleton.rank of the framed block at its tolerance, as Planner.sample takes it. work: work_size(rows, cols)."""
    cdef int info = 0, lda = max(1, rows), lwork, i, k = 0
    cdef double least
    cdef scratch_t s
    lay(work, rows, cols, &s)
    least = frame_into(block, rows, cols, eps, conditions, lags, &s)
    if rows == 0 or cols == 0:
        return 0
    memset(s.piv, 0, cols * sizeof(int))
    lwork = query(rows, cols, True)
    dgeqp3(&rows, &cols, s.mF, &lda, s.piv, s.tau, s.lapack, &lwork, &info)
    for i in range(min(rows, cols)):
        if fabs(s.mF[i + <Py_ssize_t>i * rows]) > least * fabs(s.mF[0]):
            k += 1
    return k


# The Python face of the module: the names and results of backends/skeleton.py on real float64 blocks.


cdef limits_t limits():
    cdef limits_t out
    out.F, out.max_swaps, out.max_rank = python.F, python.MAX_SWAPS, python.MAX_RANK
    return out


def real(a: object) -> np.ndarray:
    out = np.asarray(a)
    if np.iscomplexobj(out):
        raise TypeError("the core decomposes real blocks only")
    return np.ascontiguousarray(out, np.float64)


def per_row(condition: object, rows: int) -> np.ndarray:
    return np.ascontiguousarray(np.broadcast_to(np.asarray(condition, np.float64), (rows,)))


def mix(x: object) -> np.ndarray:
    """SplitMix64 of uint64 values."""
    z = np.array(x, np.uint64)
    out = np.empty(z.shape, np.uint64)
    cdef const uint64_t[::1] src = z.reshape(-1)
    cdef uint64_t[::1] dst = out.reshape(-1)
    cdef Py_ssize_t i
    for i in range(src.shape[0]):
        dst[i] = mix64(src[i])
    return out


def key(*parts: object) -> np.ndarray:
    """The state of a draw: SplitMix64 folded over the parts (level, box, side, role, block, round, use)."""
    words = [np.asarray(part) for part in parts]
    words = [w if w.dtype == np.uint64 else w.astype(np.int64).astype(np.uint64) for w in words]
    if not words:
        return np.asarray(python.SEED)
    shaped = np.broadcast_arrays(*words)
    stacked = np.ascontiguousarray(np.stack([w.reshape(-1) for w in shaped], axis=1).view(np.int64))
    out = np.empty(stacked.shape[0], np.uint64)
    cdef const int64_t[:, ::1] p = stacked
    cdef uint64_t[::1] dst = out
    cdef Py_ssize_t i
    for i in range(p.shape[0]):
        dst[i] = key64(&p[i, 0], <int>p.shape[1])
    return out.reshape(shaped[0].shape)


def draw(state: object, size: object, count: int) -> np.ndarray:
    """Per state, the first count distinct of 2 count draws below its size, sorted and padded with -1."""
    states = np.ascontiguousarray(np.asarray(state, np.uint64).reshape(-1))
    sizes = np.ascontiguousarray(np.broadcast_to(np.asarray(size, np.int64), states.shape))
    out = np.empty((len(states), count), np.int64)
    cdef const uint64_t[::1] st = states
    cdef const int64_t[::1] sz = sizes
    cdef int64_t[:, ::1] o = out
    cdef Py_ssize_t i
    if count > 0:
        for i in range(st.shape[0]):
            draw_into(st[i], sz[i], count, &o[i, 0])
    return out


def checked(m: int, state: object) -> np.ndarray:
    """The rows of a box of m points that a pair check takes: graded from both ends, and QC stratified."""
    qc = int(python_h2.QC)
    out = np.empty(max(int(m), 2 * 64 + qc), np.int64)
    cdef int64_t[::1] o = out
    n = checked_into(m, <uint64_t>int(state), qc, &o[0])
    return out[:n].copy()


def scaled(block: object, weights: object = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The block over its row maxima times the row weights, then over its column maxima, and both divisors."""
    a = real(block)
    rows, cols = a.shape
    w = None if weights is None else per_row(weights, rows)
    m, rd, d = np.empty((cols, rows)), np.empty(rows), np.empty(cols)
    cdef const double[:, ::1] av = a
    cdef double[:, ::1] mv = m
    cdef double[::1] rv = rd, dv = d
    cdef const double[::1] wv
    cdef const double *wp = NULL
    if w is not None and rows:
        wv = w
        wp = &wv[0]
    if rows and cols:
        scale_into(&av[0, 0], rows, cols, wp, &mv[0, 0], &rv[0], &dv[0])
    else:
        rd[:], d[:] = 0.0, 0.0
    return m.T, rd, d


def rank(m: object, tau: float) -> int:
    """The diagonal entries of the column-pivoted R above tau times the first."""
    a = np.array(real(m), order="F")
    rows, cols = a.shape
    if a.size == 0:
        return 0
    cdef double[::1, :] av = a
    cdef int r = rows, c = cols, lda = rows, info = 0, lwork = query(rows, cols, True), i, k = 0
    cdef double t = tau
    piv, tau_, work = np.zeros(cols, np.intc), np.empty(cols), np.empty(lwork)
    cdef int[::1] pv = piv
    cdef double[::1] tv = tau_, wv = work
    dgeqp3(&r, &c, &av[0, 0], &lda, &pv[0], &tv[0], &wv[0], &lwork, &info)
    for i in range(min(rows, cols)):
        if fabs(av[i, i]) > t * fabs(av[0, 0]):
            k += 1
    return k


cdef class Work:
    """The work of one block of rows by cols, laid out as basis_into lays it."""

    cdef object buffer
    cdef double *data
    cdef scratch_t s

    def __init__(self, rows: int, cols: int) -> None:
        self.buffer = np.zeros(work_size(rows, cols) + 1)
        cdef double[::1] b = self.buffer
        self.data = &b[0]
        lay(self.data, rows, cols, &self.s)


def identify(m: object, tau: float, scales: object = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Skeleton columns J (sorted) and the table T with m D = (m D)[:, J] T, every |T| at most F; None past
    MAX_SWAPS swaps."""
    a = np.asfortranarray(real(m))
    rows, cols = a.shape
    if a.size == 0:
        return np.zeros(0, np.intp), np.zeros((0, cols))
    cdef Work work = Work(rows, cols)
    cdef const double[::1, :] av = a
    memcpy(work.s.mF, &av[0, 0], rows * cols * sizeof(double))
    d = None if scales is None else np.ascontiguousarray(scales, np.float64)
    cdef const double[::1] dv
    cdef const double *dp = NULL
    if d is not None:
        dv = d
        dp = &dv[0]
    cdef limits_t lim = limits()
    cdef int k = 0
    if identify_into(rows, cols, tau, dp, &lim, &work.s, &k) != FOUND:
        return None
    j = np.array(<int64_t[:k]>work.s.J, np.intp) if k else np.zeros(0, np.intp)
    t = np.array(<double[:k * cols]>work.s.T0).reshape(k, cols) if k else np.zeros((0, cols))
    return j, t


def floor(block: object, condition: object, *, lags: bool = False) -> np.ndarray:
    """Per row, the rounding of the samples relative to their size, at least 4u; 4u in complex blocks."""
    raw = np.asarray(block)
    if np.iscomplexobj(raw) or raw.size == 0:
        return np.full(len(raw), 4 * MACHINE)
    a = real(raw)
    rows, cols = a.shape
    out, cond = np.empty(rows), per_row(condition, rows)
    cdef const double[:, ::1] av = a
    cdef const double[::1] cv = cond
    cdef double[::1] ov = out
    floors(&av[0, 0], rows, cols, &cv[0], lags, &ov[0])
    return out


def frame(
    block: object, eps: float, condition: object, *, lags: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """The block as the decomposition takes it, its column divisors, the tolerance and the floors."""
    a = real(block)
    rows, cols = a.shape
    cdef Work work = Work(rows, cols)
    cond = per_row(condition, rows)
    cdef const double[:, ::1] av = a
    cdef const double[::1] cv = cond
    least = frame_into(&av[0, 0] if a.size else NULL, rows, cols, eps, &cv[0] if rows else NULL, lags, &work.s)
    m = np.array(<double[:rows * cols]>work.s.mF).reshape(cols, rows).T if a.size else np.zeros((rows, cols))
    d = np.array(<double[:cols]>work.s.D) if a.size else np.zeros(cols)
    fl = np.array(<double[:rows]>work.s.Fl) if rows else np.zeros(0)
    return m, d, least, fl


def misses(
    exact: object, approx: object, check: object, cols: object = None, *, along: object = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per entry, off by more than CHECK_i s_ij + TINY or not finite, and its error past TINY over s_ij."""
    e, a = real(exact), real(approx)
    rows, n = e.shape
    chk = per_row(np.reshape(check, -1) if np.ndim(check) else check, rows)
    miss, ratio = np.zeros((rows, n), np.uint8), np.zeros((rows, n))
    if e.size == 0:
        return miss.astype(bool), ratio
    colscale = None if cols is None else np.ascontiguousarray(np.broadcast_to(np.asarray(cols, np.float64), (n,)))
    cmax, suffix = np.empty(n), np.empty(n)
    cdef const double[:, ::1] ev = e
    cdef const double[:, ::1] av = a
    cdef double[:, ::1] rv = ratio
    cdef uint8_t[:, ::1] mv = miss
    cdef const double[::1] kv = chk
    cdef double[::1] xv = cmax, uv = suffix
    cdef const double[::1] sv
    cdef const double *sp = NULL
    if colscale is not None:
        sv = colscale
        sp = &sv[0]
    cdef const double[:, ::1] pv
    cdef const double[:, ::1] bv
    cdef const double *pp = NULL
    cdef const double *bp = NULL
    if along is not None:
        at, beyond = along
        pv = np.ascontiguousarray(np.broadcast_to(np.asarray(at, np.float64), (rows, n + 2)))
        bv = np.ascontiguousarray(np.broadcast_to(np.asarray(beyond, np.float64), (rows, 2)))
        pp, bp = &pv[0, 0], &bv[0, 0]
    scan(&ev[0, 0], &av[0, 0], rows, n, &kv[0], sp, &xv[0], &uv[0], pp, n + 2, bp, &mv[0, 0], &rv[0, 0], NULL, NULL,
         NULL)
    return miss.astype(bool), ratio


def compare(
    exact: object, approx: object, check: object, cols: object = None, *, along: object = None,
) -> tuple[np.ndarray, float]:
    """Rows with an entry that misses, and the largest scaled error of the other rows."""
    e, a = real(exact), real(approx)
    rows, n = e.shape
    chk = per_row(np.reshape(check, -1) if np.ndim(check) else check, rows)
    fail = np.zeros(rows, np.intc)
    if rows == 0:
        return fail.astype(bool), 0.0
    colscale = None if cols is None else np.ascontiguousarray(np.broadcast_to(np.asarray(cols, np.float64), (n,)))
    cdef const double[:, ::1] ev = e
    cdef const double[:, ::1] av = a
    cdef const double[::1] kv = chk
    cdef int[::1] fv = fail
    cdef const double[::1] sv
    cdef const double *sp = NULL
    cdef double largest = 0.0
    if colscale is not None and n:
        sv = colscale
        sp = &sv[0]
    cdef const double[:, ::1] pv
    cdef const double[:, ::1] bv
    cdef const double *pp = NULL
    cdef const double *bp = NULL
    if along is not None and n:
        at, beyond = along
        pv = np.ascontiguousarray(np.broadcast_to(np.asarray(at, np.float64), (rows, n + 2)))
        bv = np.ascontiguousarray(np.broadcast_to(np.asarray(beyond, np.float64), (rows, 2)))
        pp, bp = &pv[0, 0], &bv[0, 0]
    compare_into(
        &ev[0, 0] if n else NULL, &av[0, 0] if n else NULL, rows, n, &kv[0], sp, pp, n + 2, bp, <bint *>&fv[0],
        &largest,
    )
    return fail.astype(bool), largest


def tolerance(eps: float, rank: int, floor: object) -> np.ndarray:
    """CHECK_i: eps / 10, or where larger the floor of the fresh entry and of the skeleton entries and the rounding of
    the rank's products."""
    f = np.asarray(floor, np.float64)
    flat = np.ascontiguousarray(f.reshape(-1))
    out = np.empty(flat.shape)
    cdef const double[::1] fv = flat
    cdef double[::1] ov = out
    cdef Py_ssize_t i
    for i in range(fv.shape[0]):
        ov[i] = tolerance_of(eps, rank, fv[i])
    return out.reshape(f.shape)


def forced(block: object, j: object, table: object, check: object) -> tuple[np.ndarray, np.ndarray]:
    """The skeleton and table with each column that misses its check on a sample in the skeleton, with its own unit
    row."""
    a, t = real(block), real(table)
    rows, cols = a.shape
    js = np.ascontiguousarray(np.asarray(j, np.int64).reshape(-1))
    k = len(js)
    cdef Work work = Work(rows, cols)
    chk = per_row(np.reshape(check, -1) if np.ndim(check) else check, rows)
    skeleton, out = np.empty(max(cols, 1), np.int64), np.empty(max(cols * cols, 1))
    cdef const double[:, ::1] av = a
    cdef const double[::1] kv = chk
    cdef double[::1] ov = out
    cdef const int64_t[::1] jv = js
    cdef int64_t[::1] sv = skeleton
    cdef const double[:, ::1] tv
    cdef int n = 0
    if k:
        tv = t
        memcpy(work.s.J, &jv[0], k * sizeof(int64_t))
        memcpy(work.s.T0, &tv[0, 0], k * cols * sizeof(double))
    forced_into(&av[0, 0], rows, cols, k, &kv[0], cols, &work.s, &sv[0], &ov[0], &n)
    return skeleton[:n].astype(np.intp), out[: n * cols].reshape(n, cols).copy()


REASONS = {NOT_FINITE: "not finite", SWAPS: "MAX_SWAPS", RANK: "MAX_RANK"}


def basis(block: object, eps: float, condition: object, *, lags: bool = False) -> python.Basis | str:
    """The basis of the block's columns at eps, each row to its own rounding and the table as it acts on the data, or
    the reason there is none: "not finite", "MAX_RANK" or "MAX_SWAPS"."""
    a = real(block)
    rows, cols = a.shape
    cdef limits_t lim = limits()
    work, cond = np.zeros(work_size(rows, cols) + 1), per_row(condition, rows)
    width = max(min(cols, lim.max_rank), 1)
    skeleton, table = np.empty(max(cols, 1), np.int64), np.empty(width * max(cols, 1))
    cdef const double[:, ::1] av = a
    cdef const double[::1] cv = cond
    cdef double[::1] wv = work, tv = table
    cdef int64_t[::1] sv = skeleton
    cdef int k = 0
    cdef double least = 0.0, bound = 0.0
    status = basis_into(
        &av[0, 0], rows, cols, eps, &cv[0] if rows else NULL, lags, &lim, &sv[0], &tv[0], &k, &least, &bound, &wv[0],
    )
    if status != FOUND:
        return REASONS[status]
    return python.Basis(skeleton[:k].astype(np.intp), table[: k * cols].reshape(k, cols).copy(), least, bound)
