

import sys
from libc.math cimport M_PI, M_E, sqrt, log

cdef: 
    double pi = M_PI
    double pi2 = 2*pi
    double pihalf = pi/2
    double piinv = 1/pi
    double pisqrt = sqrt(pi)
    double pisq = pi**2
    double machineEpsilon = sys.float_info.epsilon  # TODO Replace with C versions once they work?
    double doubleMin = sys.float_info.min           # TODO?
    double doubleMax = sys.float_info.max           # TODO?
    double eul = M_E
    double sqrt2 = sqrt(2)              
    double sqrt2inv = 1/sqrt2
    double ln2 = log(2.)
    double lnpi = log(pi)
    double lnDoubleMax = log(doubleMax)
    
    int success = 0
    int fail = -1
    int warn = 1



