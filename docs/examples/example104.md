# example104_parity

How-to example 4, parity. Data on $r \ge 0$ can stand for data on the whole line that are even or odd:
`parity="even"` or `parity="odd"` takes $f(-r) = \pm f(r)$. The script takes the Hilbert transform, kernel 10, of the
odd function $r e^{-r^2}$, whose reference is $(2 y\, F(y) - 1) / \sqrt{\pi}$ with Dawson's integral $F$. The
principal value needs both sides of $y$, so the outputs lie half a step past the nodes, with `output_shift=0.5`.

On a Uniform grid parity sums over the whole line, here from $-8$ to 8 with steps of 1/16, and the largest error is
$2.4 \times 10^{-16}$. Without parity the plan integrates over $r \ge 0$ only and misses by up to 0.25. On a Log grid
parity folds $K(y, -r)$ into the kernel and leaves out $[-r_0, r_0]$. Odd data are of the order of $r_0$ there, so $r_0$
sets the error: from $r_0 = 10^{-9}$ it is $7.3 \times 10^{-10}$ at the first output and falls like $y^{-2}$. Even data
are not small there, so for them a Uniform grid is the one to take.

![The result with and without parity against the reference, and the error on each grid.](example104_parity.png)

```{ .python }
--8<-- "examples/example104_parity.py"
```
