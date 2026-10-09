# example002_lorentzian

Kernel 2, `lorentzian(a)`: $a / (\pi ((y - r)^2 + a^2))$ with $a = 0.1$, applied to $e^{-r^2}$ on a Uniform grid from
$-6$ to 6. The reference is the Voigt profile, the real part of the Faddeeva function.

![The result against the reference, and the error.](example002_lorentzian.png)

```{ .python }
--8<-- "examples/example002_lorentzian.py"
```
