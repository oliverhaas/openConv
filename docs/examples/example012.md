# example012_abel

Kernel 12, `abel()`: $2r / \sqrt{r^2 - y^2}$ for $r > y$, applied to $e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1. The
reference is $\sqrt{\pi}\, e^{-y^2}$.

![The result against the reference, and the error.](example012_abel.png)

```{ .python }
--8<-- "examples/example012_abel.py"
```
