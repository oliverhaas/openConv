
import numpy as np
import matplotlib.pyplot as mpl


def karatsuba(in1, in2, out, buff, size):

  m2 = size/2
  
  temp1 = buff
  temp2 = buff[m2::]
  

  
  for ii in range(size*2):
    out[ii] = 0.

  if size == 1:
    out[0] = in1[0]*in2[0]
    return


  signal_add(in1, in1[m2::], temp1, m2)
  signal_add(in2, in2[m2::], temp2, m2)
  karatsuba(temp1, temp2, out[m2::], buff[size::], m2);

  karatsuba(in1, in2, temp1, buff[size::], m2);
  signal_add_to(out, temp1, size)
  signal_sub_from(out[m2::], temp1, size)

  karatsuba(in1[m2::], in2[m2::], temp1, buff[size::], m2)
  signal_add_to(out[size::], temp1, size)
  signal_sub_from(out[m2::], temp1, size)
  

def signal_add(in1, in2, out, size):
    for ii in range(size):
        out[ii] = in1[ii]+in2[ii]

def signal_sub_from(out, in1, size):
    for ii in range(size):
        out[ii] -= in1[ii]

def signal_add_to(out, in1, size):
    for ii in range(size):
        out[ii] += in1[ii]


nn = 2048
lam = 50.
arr1 = np.exp(-lam*np.linspace(0.,1.,nn))
arr2 = np.exp(-lam*np.linspace(0.,1.,nn))
buff = np.empty(2*nn)
out = np.empty(2*nn)

karatsuba(arr1,arr2,out,buff,nn)

mpl.semilogy(np.clip(np.abs(out),0.,np.infty))
mpl.semilogy(np.convolve(arr1,arr2))

mpl.figure()
res = np.abs((out[:-1]-np.convolve(arr1,arr2))/np.convolve(arr1,arr2))
mpl.plot(np.clip(res,1.e-17,1))
mpl.show()
