# example203_chains_on_every_grid

Chain example 3, the chain "Abel transform of $f$, Abel transform of $g$, convolution" on each of the five grids:
Uniform, Sinh, Atomic, Log and DoubleExp. With $f = g = e^{-r}$, the Abel transforms are the projections
$2y K_1(y)$, and their convolution on the line is $\frac{\pi^2}{4} e^{-y} (3 + 3y + y^2)$. The kernel of the
convolution is a `Sampled` kernel on a grid of its own: the Abel transform on a second grid of the same kind, twice as
long, since the plan reads the kernel up to $y + r$. The data run to about 36, where $e^{-r}$ is below rounding.

The script prints the largest error on each grid: $1.5 \times 10^{-10}$ on the Uniform grid with steps $1/16$,
$2.2 \times 10^{-12}$ on the Sinh grid, $3.5 \times 10^{-12}$ on the Atomic grid, $2.3 \times 10^{-12}$ on the Log grid
and $3.5 \times 10^{-14}$ on the DoubleExp grid. The projections carry the family $y^2 \log y$ at $y = 0$. The Uniform,
Sinh and Atomic grids pass through $r = 0$ with a finite slope and declare it in the result form of the Abel plans, the
form of the kernel and the data form of the convolution. The Log and DoubleExp grids crowd their nodes towards $r = 0$
and need no form ([what each grid needs at its ends](../declaring-kernels.md#ends-on-the-product-route)). Each grid
passes the `eps` that its samples hold on the steps of the kernel's grid, $10^{-10}$ on the Uniform grid and $10^{-12}$
on the others.

![The results against the reference, and the error on each grid.](example203_chains_on_every_grid.png)

```{ .python }
--8<-- "examples/example203_chains_on_every_grid.py"
```
