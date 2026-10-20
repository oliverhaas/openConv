# example103_mixed_grids

How-to example 3, the mixed grids. An `Atomic` grid, $r_j = r_0 (e^{jh} - 1)$, steps by about $r_0 h$ near $r = 0$ and
grows like a Log grid past $r_0$, as the grids of atomic structure codes do. The script takes the potential
$V(y) = \int f(r) / \max(r, y)\, \mathrm{d}r$ of `multipole(0)` for a density with two shells, half the 1s shells of the
charges $z = 1$ and $z = 30$, $f = \sum_z 2 z^3 r^2 e^{-2 z r}$, whose scales are 1/2 and 1/60.

On the Atomic grid with $r_0 = 1/64$ and $h = 1/32$ from 0 to 24, 236 points, the largest error is
$2.3 \times 10^{-10}$. The grid holds the output $y = 0$, where $1/r$ meets the data, so the plan declares the zero
$r^2$ of the density with `data=oc.Form(oc.power(2, at=0))`, and execute takes the samples of $f / r^2$. A Log grid
starts at $r_0 > 0$ and leaves out the charge below $r_0$. On a Log grid from $10^{-6}$ with the same $h$, 544 points,
the error reaches $1.8 \times 10^{-8}$ at $y = r_0$: the potential $2 z^3 r_0^2 / 3$ of that charge for $z = 30$. The
middle plot shows the steps of both grids.

The plan on the Atomic grid computes moments that the package does not ship, so the first run takes about 50 s, and
longer on a busy machine; later runs read them from the cache.

![The potential, the steps of the two grids, and the error on each.](example103_mixed_grids.png)

```{ .python }
--8<-- "examples/example103_mixed_grids.py"
```
