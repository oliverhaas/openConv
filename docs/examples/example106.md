# example106_error_estimate

How-to example 6, the error estimate. `conv.estimate_error(f)` plans the same transform on every second and every
fourth node, and from the three results at every fourth output it estimates the error of each and the order at which
it falls with the step. The script takes the running integral, kernel 6, of $\sqrt{r}\, e^{-r}$ on a Uniform grid from
0 to 16 with steps of 1/16, whose reference is the incomplete gamma function $\gamma(3/2, y)$.

Declared with `data=oc.Form(oc.power(0.5, at=0))`, so that execute takes $e^{-r}$, the plan misses by
$7.3 \times 10^{-12}$, the estimate gives $5.4 \times 10^{-12}$, and the median order is 7.1, near the $k + 1 = 7$ of a
plan of order 6. Without the declaration the plan takes $\sqrt{r}\, e^{-r}$ as smooth data and misses by
$1.2 \times 10^{-3}$; the estimate gives $1.2 \times 10^{-3}$ too, with the median order 1.5 of the root at $r = 0$. An
order well below that of the plan points to a singular point that the declarations leave out.

The plan of the declared data computes moments that the package does not ship, so the first run takes about 30 s, and
longer on a busy machine.

![The error and its estimate with and without the declaration, and the order of each.](example106_error_estimate.png)

```{ .python }
--8<-- "examples/example106_error_estimate.py"
```
