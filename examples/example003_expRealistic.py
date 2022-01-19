############################################################################################################################################
# Simple example which calculates the convolution of two Guassians.
# Results are compared with the analytical solution. Mostly default parameters are used.
############################################################################################################################################


import openConv as oc
import numpy as np
from scipy.special import erf
import matplotlib.pyplot as mpl


# Parameters and input data
order = 1
orderM1Half = max(int((order-1)/2),0)

nData = 10000
xMaxData = 8.
sigData = 0.4
stepSize = xMaxData/(nData-1)
xData = np.linspace(-orderM1Half*stepSize, orderM1Half*stepSize+xMaxData, nData+2*orderM1Half)
data = np.exp(-0.5*xData**2/sigData**2)
#data = data[::-1]
data[:] = 0.
data[nData+orderM1Half-1] = 1.

# Kernel
lamKernel1 = 0.05
lamKernel2 = 0.01
def kern(xx):
    return np.exp(-xx**2/np.sqrt(0.1**2+xx**2)/lamKernel1) + \
           10**10*np.exp(-xx**2/np.sqrt(0.1**2+xx**2)/(lamKernel1/2)) + \
           100*np.exp(-xx**2/np.sqrt(0.02**2+xx**2)/lamKernel2)
nKernel = 2


## Parameters and output result
#sigResult = np.sqrt(sigData**2+sigKernel**2)
nResult = nData+nKernel-1   # Can be chosen arbitrary though
xResult = np.linspace(0., (nResult-1)*stepSize, nResult)
#beta = sigData*sigKernel/sigResult
#alpha = sigKernel**2*xResult/sigResult**2

#def phi(xx):
#    return 0.5*(1.+erf(xx/np.sqrt(2.)))
#    
#resultAna = np.sqrt(2.*np.pi)*beta*np.exp(-0.5*xResult**2/sigResult**2) * \
#            (phi((xResult+xMaxData-alpha)/beta)-phi((xResult-xMaxData-alpha)/beta))

xKernel = np.linspace(0., (nResult+nData-2)*stepSize, nResult+nData-1)
kernel = kern(xKernel)

############################################################################################################################################
# Create convolution object, which does all precomputation possible without knowing the exact 
# data. This way it's much faster if repeated convolutions with the same kernel are done.
convObj = oc.Conv(nData, 2, kern, None, 2, stepSize, nResult, method = 0, order = order)    
result = convObj.execute(data, leftBoundary = 3, rightBoundary = 3)

convObj = oc.Conv(nData, 2, kern, None, 2, stepSize, nResult, method = 1, order = order)    
result2 = convObj.execute(data, leftBoundary = 3, rightBoundary = 3)

convObj = oc.Conv(nData, 2, kern, None, 2, stepSize, nResult, method = 2, order = order)    
result3 = convObj.execute(data, leftBoundary = 3, rightBoundary = 3)
#result3 = result2

convObj = oc.Conv(nData, 2, kern, None, 2, stepSize, nResult, method = 3, order = order)    
result4 = convObj.execute(data, leftBoundary = 3, rightBoundary = 3)

mpl.figure()
#mpl.plot(xData, data, label='data')
#mpl.plot(xKernel, kernel, label='kernel')
mpl.plot(xResult/stepSize, result, marker='o', label='trap')
#mpl.plot(xResult, result2, label='fft')
mpl.plot(xResult/stepSize, result3, 'r:', marker='o', label='fmmCheb')
mpl.plot(xResult/stepSize, result4, 'g--', marker='o', label='fmmExpCheb')
#mpl.plot(xResult, resultAna)
mpl.legend()

mpl.figure()
#mpl.semilogy(xData, data, label='data')
#mpl.semilogy(xKernel, kernel, label='kernel')
mpl.semilogy(xResult/stepSize, result, marker='o', label='trap')
#mpl.semilogy(xResult, result2, label='fft')
mpl.semilogy(xResult/stepSize, result3, marker='o', label='fmmCheb')
mpl.semilogy(xResult/stepSize, result4, marker='o', label='fmmExpCheb')
#mpl.semilogy(xResult, resultAna)
mpl.legend()

mpl.figure()
mpl.plot(xResult[:-1]/stepSize, (result3[:-1]-result[:-1]), marker='o', label='fmmCheb')
mpl.plot(xResult[:-1]/stepSize, (result4[:-1]-result[:-1]), marker='o', label='fmmExpCheb')
#mpl.semilogy(xResult[:-1], np.abs((result[:-1]-resultAna[:-1])/resultAna[:-1]))
#mpl.semilogy(xResult[:-1], np.abs((result2[:-1]-resultAna[:-1])/resultAna[:-1]))
#mpl.semilogy(xResult[:-1], np.abs((result3[:-1]-resultAna[:-1])/resultAna[:-1]))
#mpl.semilogy(xResult[:-1], np.abs((result4[:-1]-resultAna[:-1])/resultAna[:-1]))
mpl.legend()

mpl.figure()
mpl.semilogy(xResult[:-1]/stepSize, np.clip(np.abs((result3[:-1]-result[:-1])/result[:-1]),1.e-17,np.inf), marker='o', label='fmmCheb')
mpl.semilogy(xResult[:-1]/stepSize, np.clip(np.abs((result4[:-1]-result[:-1])/result[:-1]),1.e-17,np.inf), marker='o', label='fmmExpCheb')
#mpl.semilogy(xResult[:-1], np.abs((result[:-1]-resultAna[:-1])/resultAna[:-1]))
#mpl.semilogy(xResult[:-1], np.abs((result2[:-1]-resultAna[:-1])/resultAna[:-1]))
#mpl.semilogy(xResult[:-1], np.abs((result3[:-1]-resultAna[:-1])/resultAna[:-1]))
#mpl.semilogy(xResult[:-1], np.abs((result4[:-1]-resultAna[:-1])/resultAna[:-1]))
mpl.legend()
mpl.show()

## Plotting
#fig, axarr = mpl.subplots(2, 1, sharex=True)

#axarr[0].plot(xx, dataOutAna, 'r--', label='analy.')
#axarr[0].plot(xx, dataOutAnaTrunc, 'g-.', label='analy. trunc.')
#axarr[0].plot(xx, dataOut, 'b:', label='openAbel')
#axarr[0].set_ylabel('value')
#axarr[0].legend()

#axarr[1].semilogy(xx[:-1]/sig, np.abs((dataOut[:-1]-dataOutAna[:-1])/dataOutAna[:-1]), 'r--', label='rel. err.')
#axarr[1].semilogy(xx[:-1]/sig, np.abs((dataOut[:-1]-dataOutAnaTrunc[:-1])/dataOutAnaTrunc[:-1]), 'b:', label='rel. err. trunc.')
#axarr[1].set_ylabel('relative error')
#axarr[1].set_xlabel('y')
#axarr[1].legend()

#mpl.tight_layout()

#mpl.show()
