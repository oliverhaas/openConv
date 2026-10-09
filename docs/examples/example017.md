# example017_kramers_kronig

Kernel 17, `kramers_kronig()`: the principal value of $\frac{2}{\pi} \frac{r}{r^2 - y^2}$, applied to $r e^{-r}$ on a
Log grid from $10^{-3}$ to 41, with the outputs half a step past the nodes. The reference is its closed form in
exponential integrals.

![The result against the reference, and the error.](example017_kramers_kronig.png)

```{ .python }
--8<-- "examples/example017_kramers_kronig.py"
```
