"""The local problems of problem.py as extension types: each exact number keeps an int64 ratio beside its Fraction."""

cimport cython
from cpython.long cimport PyLong_AsLongLongAndOverflow
from libc.math cimport fabs, nearbyint
from libc.stdint cimport INT64_MIN

import hashlib
import operator
from fractions import Fraction

from openconv.checks import count
from openconv.weights.problem import (
    FORMAT,
    MAX_LOGS,
    RULE,
    TIE,
    canonical_sides,
    checked_shape,
    exact,
    joined_shape,
    put_logs,
    quotient,
    sign,
    summed,
    tied,
)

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


cdef Factor of_parts(object alpha, object at, object logs, bint odd, object unit, object lift, object shape=None):
    """Factor.of: the fields as given, through __init__ where they fail its checks or carry a shape."""
    if not 0 <= logs <= max_logs or (odd and lift) or shape is not None:
        return Factor(alpha, at, logs, odd=odd, unit=unit, lift=lift, shape=shape)
    cdef Factor f = Factor.__new__(Factor)
    fill(f, alpha, at, logs, odd, unit if logs else ONE, lift)
    return f


cdef Factor product_of(Factor a, Factor b):
    """Factor.merged of problem.py."""
    if a.logs and b.logs and not equal(a.qu, a.unit, b.qu, b.unit):
        raise ValueError(f"logs with the units {a.unit} and {b.unit} at one point do not merge")
    shape = None if a.shape is None and b.shape is None else joined_shape(a, b)
    cdef q_t q = q_add(a.qa, b.qa)
    alpha = tied_q(q, fraction(q) if q.d else a.alpha + b.alpha)
    return of_parts(alpha, a.at, a.logs + b.logs, a.odd != b.odd, a.unit if a.logs else b.unit, a.lift, shape)


cdef inline int point_cmp(Factor a, Factor b) except? -2:
    cdef int c = compare(a.qat, a.at, b.qat, b.at)
    return c if c else compare(a.ql, a.lift, b.ql, b.lift)


def rebuild_factor(alpha, at, logs, odd, unit, lift, shape=None):
    return Factor(alpha, at, logs, odd=odd, unit=unit, lift=lift, shape=shape)


cdef object ZERO = Fraction(0)
cdef q_t Q_ZERO = q_t(0, 1)


cdef class Factor:
    """|xi - at - i lift|^alpha (log(|xi - at - i lift| / unit))^logs sign(xi - at)^odd, as Factor of problem.py."""

    def __init__(self, alpha, at=0, logs=0, *, odd=False, unit=1, lift=0, shape=None):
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
        self.shape = checked_shape(shape, n, odd=odd, lift=lift, alpha=alpha)

    @classmethod
    def of(cls, alpha, at, logs, *, odd, unit, lift, shape=None):
        """The factor that __init__ makes of exact parts, without converting them."""
        return of_parts(alpha, at, logs, odd, unit, lift, shape)

    def __hash__(self):
        cdef Py_hash_t h = h_load(&self.hashed)
        if h == 0:
            out = (self.alpha, self.at, self.logs, self.odd, self.unit, self.lift)
            h = hash(out if self.shape is None else (*out, self.shape))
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
            and self.shape == o.shape
        )

    def __repr__(self):
        return (
            f"Factor(alpha={self.alpha!r}, at={self.at!r}, logs={self.logs!r}, odd={self.odd!r}, "
            f"unit={self.unit!r}, lift={self.lift!r}" + ("" if self.shape is None else f", shape={self.shape!r}") + ")"
        )

    def __reduce__(self):
        return rebuild_factor, (self.alpha, self.at, self.logs, self.odd, self.unit, self.lift, self.shape)

    def __replace__(self, **changes):
        fields = {"alpha": self.alpha, "at": self.at, "logs": self.logs, "odd": self.odd, "unit": self.unit}
        return Factor(**(fields | {"lift": self.lift, "shape": self.shape} | changes))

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
        f.qa, f.qu, f.ql, f.shape = self.qa, self.qu, self.ql, self.shape
        f.qat = q if q.d else shadow(at)
        return f

    def reflected(self):
        """The factor seen with xi reversed: the step of its shape changes sign; a factor without one stays."""
        if self.shape is None:
            return self
        kind, h, *rest = self.shape
        return self.__replace__(shape=(kind, -h, *rest))

    def merged(self, Factor other not None):
        """The product with a factor at the same point, whose logs have the same unit."""
        return product_of(self, other)

    def canon(self):
        """The parts the moments depend on; the unit and the lift only where they are not 1 and 0, so older keys stay."""
        out = (text(self.qa, self.alpha), text(self.qat, self.at), self.logs, self.odd)
        if not (self.qu.d == 1 and self.qu.n == 1):
            out = (*out, text(self.qu, self.unit))
        out = (*out, ("lift", text(self.ql, self.lift))) if lifted(self) else out
        return out if self.shape is None else (*out, ("shape", *map(str, self.shape)))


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


cdef object MINUS_ONE = Fraction(-1)
cdef q_t Q_MINUS_ONE = q_t(-1, 1)


cdef inline bint at_zero(Factor f) except -1:
    return f.qat.n == 0 if f.qat.d else f.at == 0


cdef inline bint at_site(Factor f) except -1:
    """The point (0, 0) of the site itself."""
    return at_zero(f) and not lifted(f)


cpdef check_convergent(factor, sides):
    """The integral near the factor's point must exist, as a principal value for odd factors on both sides."""
    cdef Factor f = as_factor(factor)
    cdef int c
    if lifted(f):
        return
    c = compare(f.qa, f.alpha, Q_MINUS_ONE, MINUS_ONE)
    if c > 0 or (c == 0 and f.odd and len(sides) == 2):
        return
    raise ValueError(f"the local problem diverges: exponent {f.alpha} at {f.at} on sides {sides}")


cpdef tuple check_families(factors):
    """Extra families of the data: real points, each one family, in the order given."""
    cdef list fs = [as_factor(x) for x in factors]
    cdef Factor f
    for f in fs:
        if lifted(f) or is_trivial(f) or f.odd:
            raise ValueError("an extra family needs a real point, no odd version and an exponent or a log")
    return tuple(fs)


cpdef tuple check_lifted(factors):
    """The factors of a site's complex points, merged: each must lie off the axis."""
    cdef list fs = [as_factor(x) for x in factors]
    cdef Factor f
    for f in fs:
        if not lifted(f):
            raise ValueError("the factors of complex points need a lift above 0")
    return merge(fs)


cdef inline Earlier as_earlier(object x):
    if type(x) is not Earlier:
        raise TypeError(f"expected an Earlier, got {type(x).__name__}")
    if (<Earlier>x).factor is None:
        raise TypeError("an Earlier must come from its constructor")
    return <Earlier>x


cdef inline tuple earlier_fields(Earlier e):
    return (
        e.factor, e.sides, e.stencil, e.k, e.lifted, e.outside, e.families, e.settled, e.extra, e.problem, e.carried
    )


cdef inline tuple problem_fields(Problem p):
    return (p.factor, p.theta, p.sides, p.earlier, p.outside, p.lifted, p.family)


def rebuild_earlier(factor, sides, stencil, k, lifted, outside, families, settled, extra, problem, carried):
    return Earlier(
        factor,
        sides,
        stencil,
        k,
        lifted=lifted,
        outside=outside,
        families=families,
        settled=settled,
        extra=extra,
        problem=problem,
        carried=carried,
    )


def rebuild_problem(factor, theta, sides, earlier, outside, lifted, family):
    return Problem(factor, theta, sides, earlier, outside, lifted=lifted, family=family)


cdef class Earlier:
    """An earlier site within reach, as Earlier of problem.py."""

    def __init__(
        self,
        Factor factor not None,
        sides,
        stencil,
        k=0,
        *,
        lifted=(),
        outside=(),
        families=(),
        settled=(),
        extra=0,
        Problem problem=None,
        carried=False,
    ):
        if problem is not None and problem.factor is None:
            raise TypeError("a Problem must come from its constructor")
        stencil = tuple([operator.index(j) for j in stencil])
        k = k or len(stencil)
        if not 1 <= k <= len(stencil) or len(set(stencil)) != len(stencil):
            raise ValueError(f"an earlier site needs 1 <= k <= {len(stencil)} distinct stencil nodes, got k = {k}")
        if extra < 0 or (extra and not families):
            raise ValueError(f"an earlier site takes extra rows of xi^m only with families of its own, got {extra}")
        if carried and (problem is not None or families or settled):
            raise ValueError("a carried earlier site takes neither a problem of its own nor families")
        self.factor = factor
        self.sides = canonical_sides(sides)
        self.stencil = stencil
        self.k = k
        self.lifted = check_lifted(lifted)
        self.outside = merge(outside)
        self.families = check_families(families)
        self.settled = check_families(settled)
        self.extra = int(extra)
        self.problem = problem
        self.carried = bool(carried)
        check_convergent(factor, self.sides)
        if problem is not None and (problem.factor.alpha, problem.factor.logs, problem.sides) != (
            factor.alpha,
            factor.logs,
            self.sides,
        ):
            raise ValueError("an earlier site's own problem must have its factor and sides")

    @classmethod
    def of(cls, Problem problem not None, at, stencil, k, *, families=(), settled=(), extra=0):
        """The earlier site at `at` whose weights come from its own problem, as the planner built it (spec 9.4)."""
        shift = -at
        moved_lifted = [f.moved(shift) for f in problem.lifted]
        moved_outside = [f.moved(shift) for f in problem.outside]
        return cls(
            problem.factor.moved(shift),
            problem.sides,
            stencil,
            k,
            lifted=moved_lifted,
            outside=moved_outside,
            families=families,
            settled=settled,
            extra=extra,
            problem=problem,
        )

    def __eq__(self, other):
        if type(other) is not Earlier:
            return NotImplemented
        return earlier_fields(self) == earlier_fields(<Earlier>other)

    def __hash__(self):
        return hash(earlier_fields(self))

    def __repr__(self):
        return (
            f"Earlier(factor={self.factor!r}, sides={self.sides!r}, stencil={self.stencil!r}, k={self.k!r}, "
            f"lifted={self.lifted!r}, outside={self.outside!r}, families={self.families!r}, "
            f"settled={self.settled!r}, extra={self.extra!r}, problem={self.problem!r}, carried={self.carried!r})"
        )

    def __reduce__(self):
        return rebuild_earlier, earlier_fields(self)

    def __replace__(self, **changes):
        names = ("factor", "sides", "stencil", "k", "lifted", "outside", "families", "settled", "extra", "problem")
        fields = dict(zip((*names, "carried"), earlier_fields(self)))
        return rebuild_earlier(**(fields | changes))

    def moved(self, shift):
        cdef Factor f
        return Earlier(
            self.factor.moved(shift),
            self.sides,
            self.stencil,
            self.k,
            lifted=tuple([f.moved(shift) for f in self.lifted]),
            outside=tuple([f.moved(shift) for f in self.outside]),
            families=tuple([f.moved(shift) for f in self.families]),
            settled=tuple([f.moved(shift) for f in self.settled]),
            extra=self.extra,
            problem=self.problem,
            carried=self.carried,
        )

    def canon(self):
        cdef Factor f
        out = (self.factor.canon(), self.sides, self.stencil, self.k)
        if self.lifted:
            out = (*out, tuple([f.canon() for f in self.lifted]))
        if self.outside:
            out = (*out, ("outside", tuple([f.canon() for f in self.outside])))
        if self.families:
            out = (*out, ("families", tuple([f.canon() for f in self.families])))
        if self.settled:
            out = (*out, ("settled", tuple([f.canon() for f in self.settled])))
        if self.extra:
            out = (*out, ("extra", self.extra))
        if self.carried:
            out = (*out, ("carried",))
        return (*out, ("problem", self.problem.key)) if self.problem is not None else out


cdef class Problem:
    """One site's problem (spec Section 9.1), as Problem of problem.py."""

    def __init__(
        self,
        factor=None,
        theta=0,
        sides=(1, -1),
        earlier=(),
        outside=(),
        *,
        lifted=(),
        Factor family=None,
    ):
        cdef Factor own = Factor(0) if factor is None else as_factor(factor)
        cdef Factor f, c
        cdef Earlier e
        cdef tuple merged, found
        if not at_site(own):
            raise ValueError("the site's own factor must be at 0, on the axis")
        theta = exact(theta)
        if not 0 <= theta < 1:
            raise ValueError(f"theta must lie in [0, 1), got {theta}")
        merged = merge(outside)
        for f in merged:
            if at_site(f):
                own = product_of(own, f)
        if family is not None and check_families([family]) and at_site(family):
            own, family = product_of(own, family), None  # the problem of a plain site, whose moments it shares
        found = tuple(earlier)
        for x in found:
            as_earlier(x)
        self.family = family
        self.factor = own
        self.theta = theta
        self.sides = canonical_sides(sides)
        self.earlier = found
        self.outside = tuple([f for f in merged if not at_site(f)])
        self.lifted = check_lifted(lifted)
        c = own
        for e in self.earlier:
            if at_zero(e.factor):
                c = product_of(c, e.factor)
        check_convergent(c, self.sides)
        self.check_positions()
        self.kind = self.compute_kind()
        if self.kind == "later":
            for e in self.earlier:
                if e.problem is None and not e.carried and any(f not in self.outside for f in e.outside):
                    raise ValueError("an earlier site holds an outside point that the site does not hold")
            for e in self.earlier:
                if e.problem is not None and e.problem.theta != (self.theta - e.factor.at) % 1:
                    raise ValueError("an earlier site's own problem has other nodes than the site's")
            self.check_nodes()

    def __eq__(self, other):
        if type(other) is not Problem:
            return NotImplemented
        return problem_fields(self) == problem_fields(<Problem>other)

    def __hash__(self):
        return hash(problem_fields(self))

    def __repr__(self):
        return (
            f"Problem(factor={self.factor!r}, theta={self.theta!r}, sides={self.sides!r}, earlier={self.earlier!r}, "
            f"outside={self.outside!r}, lifted={self.lifted!r}, family={self.family!r})"
        )

    def __reduce__(self):
        return rebuild_problem, problem_fields(self)

    def __replace__(self, **changes):
        names = ("factor", "theta", "sides", "earlier", "outside", "lifted", "family")
        return rebuild_problem(**(dict(zip(names, problem_fields(self))) | changes))

    def check_nodes(self):
        cdef Earlier e
        cdef Factor f
        for i in range(len(self.earlier)):
            e = self.earlier[i]
            p = e.factor.at
            rest = self.rest(i)
            for j in e.stencil:
                x = p + j + (self.theta - p) % 1
                for f in rest:
                    if f.at == x and f.singular:
                        raise ValueError(
                            f"node {j} of the earlier site at {p} lies on the point {x}, "
                            "where a factor has no finite value",
                        )

    def check_positions(self):
        cdef Earlier e
        cdef Factor f
        points = [e.factor.at for e in self.earlier]
        groups = {}
        for e in self.earlier:
            groups.setdefault(e.factor.at, []).append(e)
        for at, group in groups.items():  # stored sites can share a point, and the site's own, on the same sides
            sides = {e.sides for e in group} | ({self.sides} if at == 0 else set())
            if (len(group) > 1 or at == 0) and (any(e.problem is None for e in group) or len(sides) > 1):
                raise ValueError("earlier sites must be distinct from each other and from the site")
            if sum([not is_trivial(e.factor) for e in group]) > 1:
                raise ValueError(f"the earlier sites at {at} hold more than one factor there")
        for e in self.earlier:
            if e.factor.at and -sign(e.factor.at) not in e.sides:
                raise ValueError(f"the site lies outside the support of the earlier site at {e.factor.at}")
        lo, hi = self.range
        if any([not lo <= p <= hi for p in points]):
            raise ValueError("an earlier site lies outside the summed range")
        if any([lo <= f.at <= hi for f in self.outside if not lifted(f)]):
            raise ValueError("an outside point lies in the summed range: it is a site of its own")
        if any([lo <= f.at <= hi and f.at not in points for f in self.families]):
            raise ValueError("a family lies in the summed range away from the sites: its point is a site of its own")

    @property
    def families(self):
        """The family of a row of mixed weights, if any, as a tuple."""
        return () if self.family is None else (self.family,)

    def with_family(self, family):
        """The problem of a row of mixed weights: the same, times the family (spec 9.4)."""
        return Problem(self.factor, self.theta, self.sides, self.earlier, self.outside, lifted=self.lifted, family=family)

    @property
    def range(self):
        """The summed range: the site's sides, cut at the one-sided earlier sites."""
        cdef Earlier e
        return summed(self.sides, [(e.factor.at, e.sides) for e in self.earlier])

    @property
    def whole(self):
        """All the factors the problem holds: its own, its complex points' and the product, merged."""
        return self.whole_get()

    @property
    def product(self):
        """The factors of the earlier sites, their complex points and the outside points, merged."""
        return self.product_get()

    @property
    def logged(self):
        """The factors with logs in the order of the canon, which orders the tuples of log powers of the weights."""
        return self.logged_get()

    @property
    def key(self):
        return self.key_get()

    cdef tuple whole_get(self):
        cdef tuple out
        with cython.critical_section(self):
            out = self.whole_
        if out is None:
            out = merge([self.factor, *self.lifted, *self.product_get()])
            with cython.critical_section(self):
                if self.whole_ is None:
                    self.whole_ = out
                out = self.whole_
        return out

    cdef tuple product_get(self):
        cdef tuple out
        cdef list factors
        cdef Earlier e
        with cython.critical_section(self):
            out = self.product_
        if out is None:
            factors = []
            for e in self.earlier:
                factors.append(e.factor)
                factors.extend(e.lifted)
            factors.extend(self.outside)
            out = merge(factors)
            with cython.critical_section(self):
                if self.product_ is None:
                    self.product_ = out
                out = self.product_
        return out

    cdef tuple logged_get(self):
        cdef tuple out
        cdef list factors
        cdef Earlier e
        cdef Factor f
        with cython.critical_section(self):
            out = self.logged_
        if out is None:
            if self.kind == "boundary":
                factors = list(self.product_get())
            else:
                factors = [self.factor, *[e.factor for e in self.earlier], *self.outside, *self.lifted]
                for e in self.earlier:
                    factors.extend(e.lifted)
            out = tuple([f for f in factors if f.logs])
            with cython.critical_section(self):
                if self.logged_ is None:
                    self.logged_ = out
                out = self.logged_
        return out

    cdef str key_get(self):
        cdef str out
        with cython.critical_section(self):
            out = self.key_
        if out is None:
            out = hashlib.sha256(repr((RULE, FORMAT, *self.canon())).encode()).hexdigest()
            with cython.critical_section(self):
                if self.key_ is None:
                    self.key_ = out
                out = self.key_
        return out

    cdef str compute_kind(self):
        """universal, outside (outside points or complex points only), boundary (a grid end holding outside points on
        its summed side only, after earlier sites it does not carry or complex ones far off the axis alone) or later."""
        cdef Earlier e
        cdef Factor f
        s = self.sides[0]
        ahead = all([s * f.at >= 0 for f in (*self.outside, *self.families)])  # or straight above the end
        alone = bool(self.outside) and all([lifted(f) for f in self.outside])
        stored = any([e.problem is not None for e in self.earlier])  # the earlier sites sum over the range alone
        carried = any([e.carried for e in self.earlier])  # the moments of the complement need their own weights
        end = is_trivial(self.factor) and len(self.sides) == 1 and ahead and not self.lifted and not stored
        if end and not carried and (self.earlier or alone):
            return "boundary"
        if not self.earlier:
            return "outside" if self.outside or self.lifted or self.families or self.factor.shape else "universal"
        return "later"

    def rest(self, idx):
        """The factors that the problem holds and the earlier site idx does not, with the family of a row (spec 9.1)."""
        cdef Earlier e = self.earlier[idx]
        cdef Earlier x
        cdef Factor f
        cdef list out
        if e.problem is not None:
            shift = -e.factor.at
            return [*quotient(self.whole_get(), [f.moved(shift) for f in e.problem.whole_get()]), *self.families]
        out = [self.factor, *self.lifted]
        for x in self.earlier[idx + 1 :]:
            out.append(x.factor)
            out.extend(x.lifted)
        out.extend([f for f in self.outside if f not in e.outside])
        out.extend(self.families)
        return out

    def reduced(self, logs):
        """The problem with the log powers of its logged factors set to logs, in the order of logged."""
        cdef tuple logged = self.logged_get()
        cdef Factor f
        if len(logs) != len(logged):
            raise ValueError(f"expected {len(logged)} log powers, got {len(logs)}")
        return put_logs(self, {f.point: q for f, q in zip(logged, logs, strict=True)})

    def canon(self):
        """The parts the moments depend on. A grid end depends only on the product of the earlier factors."""
        cdef Earlier e
        cdef Factor f
        family = (("family", self.family.canon()),) if self.family is not None else ()
        if self.kind == "boundary":
            return ("boundary", str(self.theta), self.sides, tuple([f.canon() for f in self.product_get()]), *family)
        earlier = tuple([e.canon() for e in self.earlier])
        outside = tuple([f.canon() for f in self.outside])
        out = (self.kind, self.factor.canon(), str(self.theta), self.sides, earlier, outside)
        if self.lifted:
            out = (*out, tuple([f.canon() for f in self.lifted]))
        return (*out, *family)
