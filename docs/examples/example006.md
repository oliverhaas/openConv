# example006_running_integral

Kernel 6, `running_integral()`: 1 for $r < y$, applied to $e^{-r^2}$ on a Uniform grid from 0 to 3. The reference is
$\sqrt{\pi}\, \mathrm{erf}(y) / 2$.

![The result against the reference, and the error.](example006_running_integral.png)

```{ .python }
--8<-- "examples/example006_running_integral.py"
```
