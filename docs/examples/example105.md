# example105_backends

How-to example 5, the backends. A plan takes `backend="auto"`, `"dense"`, `"fmm"`, `"fft"`, or `"h2"`, `"separable"` and
`"exp"`, which this example leaves out. On this kernel `"auto"` takes the dense backend up to $n = 400$ and the lighter of the
FMM and the H² above. The script plans the Gaussian of example 1 on Uniform grids from 0 to 8 with 257 to 4097 points on
each backend, times the plan and the execute, and plots the error of each backend at every output of the largest grid,
divided by the result there.

The plan takes most of the time, and one plan serves any number of executes. The dense backend keeps the whole matrix,
134 MB at $n = 4097$, where the FMM keeps 1.5 MB. On the larger grids the FFT executes fastest, but its error scales
with the largest output, and `summary()` says so. The dense and FMM backends miss each output by less than $10^{-14}$
of it, while the FFT misses the outputs near $y = 8$, which are down to $3 \times 10^{-19}$, by up to about 200 times
their size. So the FFT is a comparison only, and `"auto"` never takes it. It applies only to Toeplitz sums: difference
kernels on Uniform grids and homogeneous kernels on Log grids.

![The time to plan and to execute, and the error divided by the result.](example105_backends.png)

```{ .python }
--8<-- "examples/example105_backends.py"
```
