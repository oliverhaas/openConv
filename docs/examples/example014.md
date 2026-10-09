# example014_cormack

Kernel 14, `cormack(n)`: $2r\, T_n(y/r) / \sqrt{r^2 - y^2}$ for $r > y$ with $n = 3$, applied to $r^3 e^{-r^2}$ on a Log
grid from $10^{-3}$ to 8.1. The reference is $\sqrt{\pi}\, y (y^2 - 3/2)\, e^{-y^2}$, a Hermite polynomial times a
Gaussian.

![The result against the reference, and the error.](example014_cormack.png)

```{ .python }
--8<-- "examples/example014_cormack.py"
```
