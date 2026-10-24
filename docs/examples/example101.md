# example101_declared_kernel

How-to example 1, declaring your own kernel. The integral of $f(\sqrt{x^2 + y^2}) \cos(\omega x)$ over the line is a
transform of $f$ with the kernel

$$K(y, r) = \frac{2 r \cos\left(\omega \sqrt{r^2 - y^2}\right)}{\sqrt{r^2 - y^2}}, \qquad r > y,$$

which is the Abel kernel at $\omega = 0$. A `Kernel` is a sum of `Term`s, each a smooth coefficient times power and log
factors at points, which are numbers or functions of $y$. Here $\sqrt{r^2 - y^2} = \sqrt{|r - y|}\,\sqrt{|r + y|}$, so
the term takes the coefficient $2 \cos(\omega \sqrt{r^2 - y^2})$ and three factors: $r$ at 0, and the powers $-1/2$ at
$y$ and at $-y$. The support `"r > y"` cuts the kernel off at $r = y$. The script applies it at $\omega = 2$ to
$e^{-r^2}$ on a Uniform grid from 0 to 6 with steps of 1/32, against $\sqrt{\pi}\, e^{-y^2 - \omega^2 / 4}$, and the
largest error is $1.1 \times 10^{-9}$.

The stencils of the plan reach a few nodes past $r = y$, so the coefficient must stay finite and smooth past the
support: for $r < y$ the script continues $\cos(\omega \sqrt{r^2 - y^2})$ by $\cosh(\omega \sqrt{y^2 - r^2})$. It then
plans three declarations that each leave out one part, and prints what the plan says to each:

- without the factor at $y$, the coefficient is not finite at $y = r = 0$, a declared point, so the plan asks to
  declare each singular factor with `power` or `log`;
- without the zero $r$ at 0, the powers $-1/2$ at $y$ and at $-y$ meet at $y = 0$, where the exponents add up to $-1$
  and the integral diverges. The message names `output_shift` and a zero of the data form; here the zero is part of
  the kernel, so it goes in the term as `oc.power(1, at=0)`;
- without the continuation, the coefficient is not finite past the support.

![The result against the reference, and the error.](example101_declared_kernel.png)

```{ .python }
--8<-- "examples/example101_declared_kernel.py"
```
