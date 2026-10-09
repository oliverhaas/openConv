# example004_exponential

Kernel 4, `exponential(kappa)`: $e^{-\kappa \lvert y - r \rvert}$ with $\kappa = 2$, applied to $e^{-r^2}$ on a Uniform
grid from 0 to 3. The reference is its closed form in erfc.

![The result against the reference, and the error.](example004_exponential.png)

```{ .python }
--8<-- "examples/example004_exponential.py"
```
