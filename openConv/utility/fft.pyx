

cdef extern from "extlibs/pocketfft_hdronly.h" namespace "pocketfft":
    ctypedef vector[size_t] shape_t
    ctypedef vector[ptrdiff_t] stride_t
    void c2c_cpp "pocketfft::c2c" (const shape_t &shape, const stride_t &stride_in, const stride_t &stride_out, 
        const shape_t &axes, bool forward, const complex* data_in, complex* data_out, double fct,
        size_t nthreads) nogil except +
    void dct_cpp "pocketfft::dct" (const shape_t &shape, const stride_t &stride_in, const stride_t &stride_out, 
        const shape_t &axes, int type, const double* data_in, double* data_out, double fct, bool ortho,
        size_t nthreads) nogil except +
    void dst_cpp "pocketfft::dst" (const shape_t &shape, const stride_t &stride_in, const stride_t &stride_out, 
        const shape_t &axes, int type, const double* data_in, double* data_out, double fst, bool ortho,
        size_t nthreads) nogil except +


###################################################################
# NOTE: 1D FFTs in pocketfft are only single-threaded, so nthread (last parameter) is always 1.
cdef void c2c(size_t nn, complex* inData, complex* outData, bint forward,
              ptrdiff_t inc_in = 1, ptrdiff_t inc_out = 1) nogil:

    cdef shape_t shp, axs
    cdef stride_t strdin, strdout
    _convert1D(&shp, &strdin, &strdout, &axs, nn, inc_in, inc_out, sizeof(complex), sizeof(complex))
    
    c2c_cpp(shp, strdin, strdout, axs, forward, inData, outData, 1., 1)

    return


cdef void dct(size_t nn, double* inData, double* outData, int kind,
              ptrdiff_t inc_in = 1, ptrdiff_t inc_out = 1) nogil:

    cdef shape_t shp, axs
    cdef stride_t strdin, strdout
    _convert1D(&shp, &strdin, &strdout, &axs, nn, inc_in, inc_out, sizeof(double), sizeof(double))
    
    dct_cpp(shp, strdin, strdout, axs, kind, inData, outData, 1., 0, 1)
    
    return


cdef void dst(size_t nn, double* inData, double* outData, int kind,
              ptrdiff_t inc_in = 1, ptrdiff_t inc_out = 1) nogil:

    cdef shape_t shp, axs
    cdef stride_t strdin, strdout
    _convert1D(&shp, &strdin, &strdout, &axs, nn, inc_in, inc_out, sizeof(double), sizeof(double))
    
    dst_cpp(shp, strdin, strdout, axs, kind, inData, outData, 1., 0, 1)
    
    return


cdef inline void _convert1D(shape_t* shape, stride_t* stride_in, stride_t* stride_out, shape_t* axes,
                            size_t nn, ptrdiff_t inc_in, ptrdiff_t inc_out,
                            size_t sizeof_in, size_t sizeof_out) nogil:

    shape[0].resize(1)
    axes[0].resize(1)
    stride_in[0].resize(1)
    stride_out[0].resize(1)
    shape[0][0] = nn
    axes[0][0] = 0
    stride_in[0][0] = inc_in*sizeof_in
    stride_out[0][0] = inc_out*sizeof_out

    return

############################
cdef void dctMpf(unsigned int nn, mp.mpf* inData, mp.mpf* outData, int kind, int inc_in = 1, int inc_out = 1) nogil:

    cdef int ii, jj
    cdef mp.mpf* inDataTmp
    cdef mp.mpf piON, hlf, tmp
    cdef unsigned int prec

    if nn >= 200:
        warning('dctMpf', 'Doing large DFT; currently not efficiently implemented as FFT.')
    if nn == 0 or NULL == inData or NULL == outData:
        critical('dctMpf', 'Wrong input parameters.')
    
    if inData == outData:
        inDataTmp = mp.copy_arr(inData, nn)
    else:
        inDataTmp = inData
    
    prec = mp.get_prec(&outData[0]) + 10    # TODO not sure what reasonable
    mp.init2(&piON, prec)
    mp.const_pi(&piON)
    mp.div_si(&piON, &piON, nn)
    mp.init2(&hlf, prec)
    mp.set_si(&hlf, 1)
    mp.div_si(&hlf, &hlf, 2)
    if kind == 2:
        for ii in range(nn):
            mp.set_zero(&outData[ii], 1)
            for jj in range(nn):
                mp.add_si(&tmp, &hlf, jj)
                mp.mul(&tmp, &tmp, &piON)
                mp.mul_si(&tmp, &tmp, ii)
                mp.cos(&tmp, &tmp)
                mp.fma(&outData[ii], &tmp, &inData[jj], &outData[ii])
    elif kind == 3:
        for ii in range(nn):
            mp.mul(&outData[ii], &hlf, &inData[0])
            for jj in range(nn):
                mp.add_si(&tmp, &hlf, ii)
                mp.mul(&tmp, &tmp, &piON)
                mp.mul_si(&tmp, &tmp, jj)
                mp.cos(&tmp, &tmp)
                mp.fma(&outData[ii], &tmp, &inData[jj], &outData[ii])
    else:
        critical('dctMpf', 'Not implemented.')
    
    if inData == outData:
        mp.clear_free_arr(inDataTmp, nn)
    
    mp.clear(&piON)
    mp.clear(&hlf)
    
    return




