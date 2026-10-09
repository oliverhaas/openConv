# example008_riemann_liouville

Kernel 8, `riemann_liouville(nu)`: $(y - r)^{\nu - 1} / \Gamma(\nu)$ for $r < y$ with $\nu = 1/2$, applied to $e^r$ on a
Uniform grid from 0 to 3. The reference is $e^y P(\nu, y)$, with the regularized incomplete gamma function $P$.

![The result against the reference, and the error.](example008_riemann_liouville.png)

```{ .python }
--8<-- "examples/example008_riemann_liouville.py"
```
