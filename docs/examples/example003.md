# example003_soft_coulomb

Kernel 3, `soft_coulomb(eps)`: $((y - r)^2 + \varepsilon^2)^{-1/2}$ with $\varepsilon = 0.1$, applied to $e^{-r^2}$ on a
Uniform grid from $-6$ to 6. The reference is SciPy's quadrature in $v$, where $r = y + \varepsilon \sinh v$.

![The result against the reference, and the error.](example003_soft_coulomb.png)

```{ .python }
--8<-- "examples/example003_soft_coulomb.py"
```
