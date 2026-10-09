# example013_abel_inverse_kernel

Kernel 13, `abel_inverse_kernel()`: $1 / \sqrt{r^2 - y^2}$ for $r > y$, applied to $e^{-r}$ on a Log grid from $10^{-3}$
to 41. The reference is the Bessel function $K_0(y)$.

![The result against the reference, and the error.](example013_abel_inverse_kernel.png)

```{ .python }
--8<-- "examples/example013_abel_inverse_kernel.py"
```
