# example016_stieltjes

Kernel 16, `stieltjes()`: $1 / (y + r)$, applied to $r e^{-r}$ on a Log grid from $10^{-3}$ to 41. The reference is its
closed form in exponential integrals.

![The result against the reference, and the error.](example016_stieltjes.png)

```{ .python }
--8<-- "examples/example016_stieltjes.py"
```
