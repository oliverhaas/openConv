

########################################################################################################################
#### Simple functions. ####
# UnitStep function
cdef double unitStep(double a) nogil:
    if a > 0.:
        return 1.
    else:
        return 0.


# Sign function 
cdef double sign(double xx) nogil:
    return (xx > 0.) - (xx < 0.)


cdef floating clamp(floating xx, floating minx, floating maxx) nogil:
    return max(min(maxx, xx), minx)


########################################################################################################################
# Lambert W function
# Implementation from scipy 1.7.0 special lambertw, only changed to real/double z and k = 0
cdef double lambertw0d(double z) nogil:
    cdef int i
    cdef double absz, p
    cdef double w
    cdef double ew, wew, wewz, wn
    cdef double tol = co.machineEpsilon     # Should always converge, if not think about it then

    if isnan(z):
        return z
    elif z == INFINITY:
        return z
    elif z == -INFINITY:
        return -z
    elif z == 0:
        return z
    elif z == 1:
        # Split out this case because the asymptotic series blows up
        return 0.56714329040978387299997    # W0(1)

    absz = abs(z)
    # Get an initial guess for Halley's method
    if z < -1./M_E:
        critical('utility.specFun.lambertw0', 'No real solution for these parameters.')
    elif (-1.0 < z < 1.5 and -0.2 < z):
        # Empirically determined decision boundary where the Pade
        # approximation is more accurate.
        w = lambertwd_pade0(z)
    else:
        """Compute the W function using the first two terms of the
        asymptotic series.
        """
        return log(z) - log(log(z))
    
    # Halley's method
    if w >= 0:
        # Rearrange the formula to avoid overflow in exp
        for i in range(100):
            ew = exp(-w)
            wewz = w - z*ew
            wn = w - wewz/(w + 1 - (w + 2)*wewz/(2*w + 2))
            if abs(wn - w) < tol*abs(wn):
                return wn
            else:
                w = wn
    else:
        for i in range(100):
            ew = exp(w)
            wew = w*ew
            wewz = wew - z
            wn = w - wewz/(wew + ew - (w + 2)*wewz/(2*w + 2))
            if abs(wn - w) < tol*abs(wn):
                return wn
            else:
                w = wn

    critical('utility.specFun.lambertw0', 'Not converged for unknown reasons; should not happen.')
    return NAN  # Is actually never returned


cdef inline double lambertwd_pade0(double z) nogil:
    """(3, 2) Pade approximation for W(z, 0) around 0."""
    cdef:
        double *num = [12.85106382978723404255, 12.34042553191489361902, 1.0]
        double *denom = [32.53191489361702127660, 14.34042553191489361702, 1.0]

    # This only gets evaluated close to 0, so we don't need a more
    # careful algorithm that avoids overflow in the numerator for large z.
    return z*((num[0]*z+num[1])*z+num[2])/((denom[0]*z+denom[1])*z+denom[2])



