# example019_screened_multipole

Kernel 19, `screened_multipole(l, kappa)`: $(2l + 1)\, \kappa\, i_l(\kappa r_<)\, k_l(\kappa r_>)$ with $l = 0$ and
$\kappa = 3$, applied to $r^2 e^{-r^2}$ on an Atomic grid from 0 to 5: the Yukawa potential of the charge density
$e^{-r^2}$. The data form declares the factor $r^2$. The reference is its closed form in erf.

![The result against the reference, and the error.](example019_screened_multipole.png)

```{ .python }
--8<-- "examples/example019_screened_multipole.py"
```
