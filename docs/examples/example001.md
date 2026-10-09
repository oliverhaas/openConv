# example001_gaussian

Kernel 1, `gaussian(sigma)`: $e^{-(y - r)^2 / (2\sigma^2)}$ with $\sigma = 1/2$, applied to $e^{-r^2}$ on a Uniform grid
from 0 to 3. The reference is its closed form in erf.

![The result against the reference, and the error.](example001_gaussian.png)

```{ .python }
--8<-- "examples/example001_gaussian.py"
```
