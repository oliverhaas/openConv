#import ChebTools as ct
#import numpy as np
#import matplotlib.pyplot as plt
#import scipy.special

#f = lambda x:1/np.sqrt(x**2+0.01**2)*np.exp(-100*x)
#e = ct.generate_Chebyshev_expansion(1000, f, 0, 1)
#xx = np.linspace(e.xmin(), e.xmax(), 10000)
#plt.semilogy(xx, np.abs(e.y(xx)))
#plt.semilogy(e.get_nodes_realworld(), e.get_node_function_values(), '.')
#plt.semilogy(0, e.y(0), 'o')
#plt.show()




print 'cheb test section'
import numpy as np
import matplotlib.pyplot as plt
import scipy.fftpack as spfft

nn = 100000
xx = np.arange(nn)
chebRts = np.cos(np.pi*xx/(nn-1))#np.cos(0.5*np.pi*(2.*xx+1.)/nn)
print chebRts
fv = np.log( np.exp(-30*((chebRts+1.)**2/(1.5+chebRts))) + 2000*np.exp(-200*((chebRts+1.)**2/(1.05+chebRts))) )
print fv
cc = spfft.dct(fv,type=1)/(nn-1)
print cc

plt.figure()
xx = np.linspace(-1.,1.,1000)
yy = np.log( np.exp(-30*((xx+1.)**2/(1.5+xx))) + 2000*np.exp(-200*((xx+1.)**2/(1.05+xx))) )
plt.plot(xx, yy)

plt.figure()
plt.semilogy(np.abs(cc))
plt.show()
#nn = 50
#xx = np.arange(nn)
#chebRts = np.cos(np.pi*xx/(nn-1))
#print chebRts
#fv = chebRts**3#chebRts#
#print fv
#cc = spfft.dct(fv,type=1)/(nn-1)
#print cc
#print 'end cheb test section'
