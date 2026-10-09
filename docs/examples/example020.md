# example020_thin_disc

Kernel 20, `thin_disc()`: $\frac{4r}{r + y}\, K\bigl(\frac{4ry}{(r + y)^2}\bigr)$, applied to 1 on a Log grid from
$10^{-3}$ to 2.98: the potential of a uniform annulus in its plane. The reference is its closed form in complete
elliptic integrals.

![The result against the reference, and the error.](example020_thin_disc.png)

```{ .python }
--8<-- "examples/example020_thin_disc.py"
```
