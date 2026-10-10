# example202_screened_hydrogen

Chain example 2, openAbel's mode $-2$ as a plan with forms: the kernel $2 / \sqrt{r^2 - y^2}$ for
$r > y$, the data form $r^{-2}$ and the result form $y^{-2}$. The data are the field $h / r^2$ of a hydrogen atom in
its ground state, where $h = e^{-2r} (1 + 2r + 2r^2)$ is the charge within $r$, on a Uniform grid from 0 to 20 at
order 10. The result $H$ is $y$ times the field across a straight line at the distance $y$ from the nucleus, summed
along it: $H / 2$ is the share of the bare proton's kick that a fast charge passing there receives.

The reference is the closed form $H = 2x K_1(x) + x^2 K_0(x)$ with $x = 2y$. At $y = 0$ the result form is infinite,
and the limit row returns $H(0) = 2 h(0) = 2$ exactly, so the error drops to zero there. The script also prints the
largest difference from openAbel's mode $-2$ at the same order, about $7 \times 10^{-16}$. The result form declares
the family $y^4 \log y$ that $H$ carries at 0, for a next plan in a chain, and `summary()` lists the meeting points.

![The result against the reference, and the error.](example202_screened_hydrogen.png)

```{ .python }
--8<-- "examples/example202_screened_hydrogen.py"
```
