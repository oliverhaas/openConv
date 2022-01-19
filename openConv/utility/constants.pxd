
cdef extern from "float.h":
    double DBL_MAX
    double DBL_MIN
    long double LDBL_MAX
    long double LDBL_MIN

cdef extern from "limits.h":
    int INT_MAX
    int INT_MIN

cdef:
    double pi, machineEpsilon, doubleMin, eul
    double piinv, pisqrt, piinvsqrt
    double sqrt2inv, pi2invsqrt, doubleMax
    double pi2, pihalf, pisq, ln2, lnpi, lnDoubleMax

    int success, fail, warn





