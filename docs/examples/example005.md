# example005_causal_exponential

Kernel 5, `causal_exponential(tau)`: $e^{-(y - r)/\tau}$ for $r < y$ with $\tau = 1/2$, applied to $e^{-r^2}$ on a
Uniform grid from 0 to 3. The reference is its closed form in erf.

![The result against the reference, and the error.](example005_causal_exponential.png)

```{ .python }
--8<-- "examples/example005_causal_exponential.py"
```
