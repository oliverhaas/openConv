# example015_erdelyi_kober

Kernel 15, `erdelyi_kober(nu)`: $2r\, (r^2 - y^2)^{\nu - 1} / \Gamma(\nu)$ for $r > y$ with $\nu = 1/4$, applied to
$e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1. The reference is $e^{-y^2}$.

![The result against the reference, and the error.](example015_erdelyi_kober.png)

```{ .python }
--8<-- "examples/example015_erdelyi_kober.py"
```
