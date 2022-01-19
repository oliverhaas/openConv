import numpy as np
cimport openConv.utility.interpolate as ip
from openConv.utility.helper cimport *
import helper_unittests as he


########################################################################################################################


def relRmsErr(yy, yyInt, nx):
    return np.sqrt(np.sum(((np.asarray(yy)-np.asarray(yyInt))/(np.abs(np.asarray(yy))+1.e-200))**2))/nx

@he.cytest
def test_SplEq_polynomials():
    cdef:
       double[::1] xx, yy, xx2, yy2, yy2Int
       ip.Interpolator* intCurr

    np.random.seed(1234)    # I seed here so result is reproducable
    for ii in range(3, 11, 2):  # Only odd degree are implemented as of now
        # A bit of variation in the parameters
        nx = ii + 1 + np.random.randint(0, 11)  
        xmax = np.random.rand()*0.9 + 0.1
        xmin = -np.random.rand()
        xx = np.linspace(xmin,xmax,nx)
        nx2 = 3*nx-2
        xx2 = np.linspace(xmin,xmax,nx2)
        yy2Int = np.empty(nx2)
        ui = np.random.rand(ii+1)
        yy = np.sum((np.asarray(xx)[:,np.newaxis]**np.arange(ii+1))*ui, axis=1)
        intCurr = ip.SplEq(&yy[0], xmin, xmax, nx, dgr = ii)
        for kk in range(nx2):
            intCurr.interpolateD(intCurr, &xx2[kk], &yy2Int[kk], 0)
        yy2 = np.sum((np.asarray(xx2)[:,np.newaxis]**np.arange(ii+1))*ui, axis=1)
        err = relRmsErr(yy2, yy2Int, nx2)
        intCurr.free(intCurr)
        assert err < 10.*nx*co.machineEpsilon
            
  
#@cytest
#def test_NewtonEq_polynomials():
#  for ii in range(1, degMax):
#    for jj in range(0, ii+1):
#        yy = np.random.rand() + np.asarray(xx)**jj
#        intCurr = ip.NewtonEq(&yy[0], xmin, xmax, nx, dgr = ii)
#        for kk in range(nx):
#            intCurr.interpolateD(intCurr, &xx[kk], &yyInt[kk], 0)
#        err = relRmsErr(xx, yy, yyInt, nx)
#        intCurr.free(intCurr)
#        assert err < 10.*co.machineEpsilon


########################################################################################################################







