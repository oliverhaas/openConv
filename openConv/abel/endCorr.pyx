

from ..utility.helper import *

###################################################

# key = (forwardBackward, convegenceOrder);
cdef class AbelCffsLdr(ca.PyCache):

    cdef:
        object pathFile, pathCwd, paths, dataOnDisk
        
        
    def __init__(AbelCffsLdr self, size_t maxSize, size_t maxMemSize):
        super(AbelCffsLdr, self).__init__(maxSize, maxMemSize)
        self.pathFile = pathlib.Path(__file__).parent / 'endCorrData/'
        try:
            pathlib.Path(self.pathFile).mkdir(parents=True, exist_ok=True)
        except:
            info('abel.endCorr.AbelCffsLdr', 'End correction folder in library does not exist and can not be created. \
                It is much more efficient to make use of storing some end corrections permanently.')
        self.pathCwd = pathlib.Path().parent / 'tmp/abel/endCorrData/'
        pathlib.Path(self.pathCwd).mkdir(parents=True, exist_ok=True)

        self.dataOnDisk = {}
        paths = list(self.pathCwd.glob('sing_*.npz')) + list(self.pathFile.glob('sing_*.npz')) + \
            list(self.pathCwd.glob('nonsing_*.npz')) + list(self.pathFile.glob('nonsing_*.npz'))
        for path in paths:
            key = tuple(ii for ii in str(path.stem).split('_')[1:])
            self.dataOnDisk[key] = path
            
        print('hello', self.pathCwd, self.pathFile, self.dataOnDisk, self.paths)
#        atexit.register(self.cleanup)
        
    cdef object calc(AbelCffsLdr self, object key):
        
        try:
            with np.load(str(self.dataOnDisk[key])) as data:
                sing = (data['small'], data['large'])
        except:
            sing = _calculate_sing(key[0], key[1])
        try:
            with np.load(str(self.dataOnDisk[key])) as data:
                nonsing = (data['small'], data['large'])
        except:
            _calculate_nonsing(key[0], key[1])
        return sing + nonsing

    cdef size_t memSize(AbelCffsLdr self, object key, object val):
        # NOTE: This is recommended to be implemented to be fast, possibly just an estimate.
        critical('utility.cache.PyCache.memSize', 'Need to implement this for specific use case.')

    cdef object cleanup(AbelCffsLdr self):
        pass


cdef AbelCffsLdr cffsLdr = AbelCffsLdr(100, 1024**2*10)


cdef _calculate_sing(int forwardBackward, int convergenceOrder):
    pass

cdef _calculate_nonsing(int forwardBackward, int convergenceOrder):
    pass



#def abelPlanoTerm(ff):
##    return mp.quad(lambda tt: -2*mp.im(ff(tt*1j))/mp.expm1(2*mp.pi*tt), [0, mp.inf])
#    return mp.quad(lambda tt: -2*2*tt*mp.im(ff(tt**2*1j))/mp.expm1(2*mp.pi*tt**2), [0, mp.inf], verbose=True)

# (yy+j*t)/sqrt((yy+j*t)**2-yy**2)
# (yy+j*t)/sqrt(j*t*yy-t**2)
# (yy+j*t)*sqrt(t**2-j*t*y)/sqrt(t**4+t**2*y**2)
#def calcAbelSingRHS(yy, nn, kk):
#    
#    yy = mp.convert(yy)
#    mpHlf = mp.mpf('1/2')
#    
#    abelPlanoTerm(lambda xx: (abelKernNoSing(yy+xx, yy, nn)-mp.sqrt(yy/2))*xx**(kk-mpHlf))
#    print(yy, nn, kk)
#    input()
#    # I do it like it is here since mpmath.quad doesn't deal too well with 1/sqrt(x) singularities at endpoints
#    # and this seems to be the way which works best numerically
#    return ( mp.quad(lambda xx: (abelKernNoSing(yy+xx, yy, nn)-mp.sqrt(yy/2))*xx**(kk-mpHlf), [0, 1]) +
#             mp.sqrt(2*yy)/(2*kk+1) - mpHlf*abelKern(yy+1, yy, nn) -
#             abelPlanoTerm(lambda xx: abelKern(yy+1+xx, yy, nn)*(xx+1)**kk) )




#def dct(vals):
#    tmp = np.array([mp.cos((2*ii+1)*mp.pi/(2*len(vals))) for ii in range(len(vals))], dtype=object)
#    return np.array([mp.fsum(vals*tmp[ii]) for ii in range(len(vals))])   


