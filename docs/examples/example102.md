# example102_fitted_black_box

How-to example 2, a `Fitted` kernel from a black-box function. The equation $u_t + u_{xxx} = 0$ takes $u(x, 0)$ at
$t = 1/3$ to its convolution with the Airy function, $u(y, 1/3) = \int \mathrm{Ai}(y - r)\, u(r, 0)\, \mathrm{d}r$.
`Fitted(ai, difference=True)` takes the kernel $\mathrm{Ai}(y - r)$ from a function `ai` of the offset $y - r$, which
calls SciPy. The plan fits it with Chebyshev series on panels, to `tol`, by default $10^{-14}$ of the samples.
`execute` never calls it; each new plan, the coarser plans of `estimate_error` included, fits it again.

The script records the offsets. On a Uniform grid from $-8$ to 8 with steps of 1/16, the plan calls `ai` 8 times, at
2064 offsets, and the execute does not call it. The data are $e^{-r^2}$, the reference is
$\sqrt{\pi}\, e^{y/4 + 1/96}\, \mathrm{Ai}(y + 1/16)$, and the largest error is $1.3 \times 10^{-15}$.

Each panel holds the samples to `tol` times its smallest sample where they keep one sign, so where the function
decays the black box needs that relative accuracy, as SciPy's special functions have. A black box with an absolute
error, such as a quadrature with an absolute tolerance, does not have it: with noise of $10^{-16}$ added to Ai, the
plan raises `ValueError`, "s is not smooth near x = ...", at an $x > 0$, where Ai decays.

![Ai with the offsets of the plan, the result against the reference, and the error.](example102_fitted_black_box.png)

```{ .python }
--8<-- "examples/example102_fitted_black_box.py"
```
