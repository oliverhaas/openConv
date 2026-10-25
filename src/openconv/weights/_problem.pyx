"""The local problems of problem.py as extension types: each exact number keeps an int64 ratio beside its Fraction."""

from cpython.long cimport PyLong_AsLongLongAndOverflow
from libc.math cimport fabs, nearbyint
from libc.stdint cimport INT64_MIN

from fractions import Fraction

from openconv.checks import count
from openconv.weights.problem import MAX_LOGS, TIE, exact, tied

cdef int max_logs = MAX_LOGS
cdef double tie = TIE
cdef long long EXACT = 9007199254740992  # 2**53: a double holds every integer below it
cdef object from_coprime = getattr(Fraction, "_from_coprime_ints", None)
cdef object ONE = Fraction(1)
cdef q_t Q_ONE = q_t(1, 1)
cdef q_t Q_BAD = q_t(0, 0)


cdef inline object fraction(q_t q):
    return from_coprime(q.n, q.d) if from_coprime is not None else Fraction(q.n, q.d)


cdef inline q_t shadow(object x):
    """The ratio of a Fraction or an int; d = 0 past int64, at INT64_MIN and for other types."""
    cdef int over = 0
    cdef long long n, d = 1
    if type(x) is Fraction:
        n = PyLong_AsLongLongAndOverflow(x._numerator, &over)
        if not over:
            d = PyLong_AsLongLongAndOverflow(x._denominator, &over)
    elif type(x) is int:
        n = PyLong_AsLongLongAndOverflow(x, &over)
    else:
        return Q_BAD
    if over or n == INT64_MIN:
        return Q_BAD
    return q_t(n, d)


cdef inline int compare(q_t a, object ao, q_t b, object bo) except? -2:
    if a.d and b.d:
        return q_cmp(a, b)
    return (ao > bo) - (ao < bo)


cdef inline bint equal(q_t a, object ao, q_t b, object bo) except -1:
    if a.d and b.d:
        return a.n == b.n and a.d == b.d
    return ao == bo


cdef object tied_q(q_t q, object x):
    """tied() of problem.py on the sum x, whose ratio is q."""
    cdef double v, r
    if q.d == 1:
        return x
    if q.d and -EXACT < q.n < EXACT and q.d < EXACT:
        v = <double>q.n / <double>q.d
    elif x.denominator == 1:
        return x
    else:
        v = float(x)
    r = nearbyint(v)
    return Fraction(int(r)) if fabs(v - r) <= tie else x


cdef inline str text(q_t q, object x):
    """str() of the Fraction x, from its ratio where it has one."""
    if not q.d:
        return str(x)
    return str(q.n) if q.d == 1 else f"{q.n}/{q.d}"


cdef inline Factor as_factor(object x):
    if type(x) is not Factor:
        raise TypeError(f"expected a Factor, got {type(x).__name__}")
    return <Factor>x


cdef inline bint is_trivial(Factor f) except -1:
    return f.logs == 0 and not f.odd and (f.qa.n == 0 if f.qa.d else f.alpha == 0)


cdef inline bint lifted(Factor f) except -1:
    return f.ql.n != 0 if f.ql.d else bool(f.lift)


cdef int fill(Factor f, object alpha, object at, int logs, bint odd, object unit, object lift) except -1:
    f.alpha, f.at, f.unit, f.lift, f.logs, f.odd = alpha, at, unit, lift, logs, odd
    f.qa, f.qat, f.ql = shadow(alpha), shadow(at), shadow(lift)
    f.qu = Q_ONE if unit is ONE else shadow(unit)
    return 0


cdef Factor of_parts(object alpha, object at, object logs, bint odd, object unit, object lift):
    """Factor.of: the fields as given, through __init__ where they fail its checks."""
    if not 0 <= logs <= max_logs or (odd and lift):
        return Factor(alpha, at, logs, odd=odd, unit=unit, lift=lift)
    cdef Factor f = Factor.__new__(Factor)
    fill(f, alpha, at, logs, odd, unit if logs else ONE, lift)
    return f


cdef Factor product_of(Factor a, Factor b):
    """Factor.merged of problem.py."""
    if a.logs and b.logs and not equal(a.qu, a.unit, b.qu, b.unit):
        raise ValueError(f"logs with the units {a.unit} and {b.unit} at one point do not merge")
    cdef q_t q = q_add(a.qa, b.qa)
    alpha = tied_q(q, fraction(q) if q.d else a.alpha + b.alpha)
    return of_parts(alpha, a.at, a.logs + b.logs, a.odd != b.odd, a.unit if a.logs else b.unit, a.lift)


cdef inline int point_cmp(Factor a, Factor b) except? -2:
    cdef int c = compare(a.qat, a.at, b.qat, b.at)
    return c if c else compare(a.ql, a.lift, b.ql, b.lift)


def rebuild_factor(alpha, at, logs, odd, unit, lift):
    return Factor(alpha, at, logs, odd=odd, unit=unit, lift=lift)


cdef object ZERO = Fraction(0)
cdef q_t Q_ZERO = q_t(0, 1)


cdef class Factor:
    """|xi - at - i lift|^alpha (log(|xi - at - i lift| / unit))^logs sign(xi - at)^odd, as Factor of problem.py."""

    def __init__(self, alpha, at=0, logs=0, *, odd=False, unit=1, lift=0):
        cdef int n
        alpha, at = tied(exact(alpha)), exact(at)
        n = count("logs", logs, 0, max_logs)
        odd = bool(odd)
        unit, lift = exact(unit), exact(lift)
        if unit <= 0:
            raise ValueError(f"the unit of a log must be positive, got {unit}")
        if lift < 0 or (lift and odd):
            raise ValueError(f"a lift must be 0 or more, and 0 for an odd factor, got {lift}")
        fill(self, alpha, at, n, odd, unit if n else ONE, lift)

    @classmethod
    def of(cls, alpha, at, logs, *, odd, unit, lift):
        """The factor that __init__ makes of exact parts, without converting them."""
        return of_parts(alpha, at, logs, odd, unit, lift)

    def __hash__(self):
        cdef Py_hash_t h = h_load(&self.hashed)
        if h == 0:
            h = hash((self.alpha, self.at, self.logs, self.odd, self.unit, self.lift))
            h_store(&self.hashed, h)
        return h

    def __eq__(self, other):
        cdef Factor o
        if type(other) is not Factor:
            return NotImplemented
        o = <Factor>other
        return (
            self.logs == o.logs
            and self.odd == o.odd
            and equal(self.qa, self.alpha, o.qa, o.alpha)
            and equal(self.qat, self.at, o.qat, o.at)
            and equal(self.qu, self.unit, o.qu, o.unit)
            and equal(self.ql, self.lift, o.ql, o.lift)
        )

    def __repr__(self):
        return (
            f"Factor(alpha={self.alpha!r}, at={self.at!r}, logs={self.logs!r}, odd={self.odd!r}, "
            f"unit={self.unit!r}, lift={self.lift!r})"
        )

    def __reduce__(self):
        return rebuild_factor, (self.alpha, self.at, self.logs, self.odd, self.unit, self.lift)

    def __replace__(self, **changes):
        fields = {"alpha": self.alpha, "at": self.at, "logs": self.logs, "odd": self.odd, "unit": self.unit}
        return Factor(**(fields | {"lift": self.lift} | changes))

    @property
    def trivial(self):
        return is_trivial(self)

    @property
    def singular(self):
        """No finite value at its point: a negative exponent, a jump or a log without a power that cancels it."""
        cdef int s = compare(self.qa, self.alpha, Q_ZERO, ZERO)
        return not lifted(self) and (s < 0 or (s == 0 and (self.odd or self.logs > 0)))

    @property
    def point(self):
        return self.at, self.lift

    def moved(self, shift):
        """The same factor with xi measured from shift."""
        cdef q_t s = shadow(shift), q = Q_BAD
        cdef Factor f = Factor.__new__(Factor)
        if s.d:
            q = q_add(self.qat, q_neg(s))
        at = fraction(q) if q.d else exact(self.at - shift)
        f.alpha, f.at, f.unit, f.lift, f.logs, f.odd = self.alpha, at, self.unit, self.lift, self.logs, self.odd
        f.qa, f.qu, f.ql = self.qa, self.qu, self.ql
        f.qat = q if q.d else shadow(at)
        return f

    def merged(self, Factor other not None):
        """The product with a factor at the same point, whose logs have the same unit."""
        return product_of(self, other)

    def canon(self):
        """The parts the moments depend on; the unit and the lift only where they are not 1 and 0, so older keys stay."""
        out = (text(self.qa, self.alpha), text(self.qat, self.at), self.logs, self.odd)
        if not (self.qu.d == 1 and self.qu.n == 1):
            out = (*out, text(self.qu, self.unit))
        return (*out, ("lift", text(self.ql, self.lift))) if lifted(self) else out


cpdef tuple merge(factors):
    """Factors at the same point multiplied, trivial ones dropped, sorted by position."""
    cdef list fs = [as_factor(x) for x in factors]
    cdef list groups = []
    cdef Factor f, g
    cdef Py_ssize_t i, j
    if len(fs) <= 1:
        return tuple([x for x in fs if not is_trivial(<Factor>x)])
    for f in fs:
        for i in range(len(groups)):
            g = <Factor>groups[i]
            if point_cmp(g, f) == 0:
                groups[i] = product_of(g, f)
                break
        else:
            groups.append(f)
    for i in range(1, len(groups)):
        g = <Factor>groups[i]
        j = i - 1
        while j >= 0 and point_cmp(<Factor>groups[j], g) > 0:
            groups[j + 1] = groups[j]
            j -= 1
        groups[j + 1] = g
    return tuple([x for x in groups if not is_trivial(<Factor>x)])
