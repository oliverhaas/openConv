# example009_logarithmic

Kernel 9, `logarithmic()`: $\log \lvert y - r \rvert$, applied to $e^r$ on a Uniform grid from 0 to 3, with the outputs
half a step past the nodes. The reference is its closed form in exponential integrals.

![The result against the reference, and the error.](example009_logarithmic.png)

```{ .python }
--8<-- "examples/example009_logarithmic.py"
```
