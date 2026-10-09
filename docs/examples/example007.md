# example007_riesz

Kernel 7, `riesz(alpha)`: $\lvert y - r \rvert^{-\alpha}$ with $\alpha = 1/2$, applied to $e^r$ on a Uniform grid from 0
to 3. The reference is its closed form in the incomplete gamma function and ${}_1F_1$.

![The result against the reference, and the error.](example007_riesz.png)

```{ .python }
--8<-- "examples/example007_riesz.py"
```
