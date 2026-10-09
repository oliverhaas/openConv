# example010_hilbert

Kernel 10, `hilbert()`: the principal value of $1 / (\pi (y - r))$, applied to $e^r$ on a Uniform grid from 0 to 3, with
the outputs half a step past the nodes. The reference is its closed form in exponential integrals.

![The result against the reference, and the error.](example010_hilbert.png)

```{ .python }
--8<-- "examples/example010_hilbert.py"
```
