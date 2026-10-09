# example011_finite_hilbert

Kernel 11, `finite_hilbert()`: kernel 10 on a Uniform grid from $-1$ to 1, applied to $e^r$, with the outputs half a
step past the nodes. The reference is its closed form in exponential integrals.

![The result against the reference, and the error.](example011_finite_hilbert.png)

```{ .python }
--8<-- "examples/example011_finite_hilbert.py"
```
