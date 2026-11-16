# example107_sampled_on_its_grid

How-to example 7, a kernel from its samples on a grid of its own. `oc.kernels.Sampled(values, grid=W,
difference=True)` takes the kernel at the nodes of W, and the plan then takes any data grid: it integrates the product
of the interpolated kernel and the interpolated data on the data grid. The script samples the projection
$2|x| K_1(|x|)$ of $e^{-r}$ on an Atomic grid W to 74 and convolves it with itself on a Sinh grid to 37. Both are even,
so the samples and the data cover $x, r \ge 0$, and the plan reads the kernel up to $y + r$. The reference is
$\frac{\pi^2}{4} e^{-y} (3 + 3y + y^2)$.

The projection carries the family $x^2 \log |x|$ at $x = 0$, which the samples cannot show. Declared in the form of
the kernel and in the data form, the plan misses by $1.8 \times 10^{-13}$, and `summary()` says that the check of the
samples passed. Without the family in the kernel form, the check warns that the samples are not smooth at the steps of
W near $x = 0.007$, and the plan misses by $2.4 \times 10^{-8}$. Without the family in the data form, nothing warns
and the plan misses by $2.4 \times 10^{-8}$ too; `estimate_error` gives $2.4 \times 10^{-8}$ with the median order 3.0,
the order of a family $r^2 \log r$ that the declarations leave out. Where the error falls below about $10^{-11}$, the
estimate stays there. Last, `oc.interpolate` moves the result onto a Uniform grid with steps $1/8$, for a next plan
that takes one, and misses by $8.2 \times 10^{-14}$.

The script passes `eps = 1e-12`, the accuracy of the samples on the steps of W. At the default eps, 10 times the
machine epsilon, the check warns for these samples too, although they are exact to rounding: the interpolant of degree
9 holds them to about $10^{-13}$ ([samples on a grid of their own](../declaring-kernels.md#samples-on-a-grid-of-their-own)).

![The error of the three plans and the estimate without the data family, and its order.](example107_sampled_on_its_grid.png)

```{ .python }
--8<-- "examples/example107_sampled_on_its_grid.py"
```
