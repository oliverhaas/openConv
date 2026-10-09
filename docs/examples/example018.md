# example018_multipole

Kernel 18, `multipole(l)`: $r_<^l / r_>^{l + 1}$ with $l = 2$, applied to $r^4 e^{-r^2}$ on a Log grid from $10^{-3}$ to
8.1: the quadrupole potential of the charge density $r^2 e^{-r^2}$. The reference is its closed form in the incomplete
gamma function.

![The result against the reference, and the error.](example018_multipole.png)

```{ .python }
--8<-- "examples/example018_multipole.py"
```
