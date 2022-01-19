

from .helper cimport *
from . cimport cache as ca

# This scipy module is a good place to start looking for special functions. I only implement functions
# if these aren't suitable, which is fairly often unfortunately.
#from scipy.special.cython_special cimport 

########################################################################################################################
cdef:
    double sign(double xx) nogil
    double unitStep(double a) nogil
    floating clamp(floating xx, floating minx, floating maxx) nogil
    double lambertw0d(double z) nogil






