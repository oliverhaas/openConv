# example201_plane_convolution

Chain example 1, the self-convolution $g = f * f$ of $f = e^{-r}$ in the plane, through projections. The projection
of a radial function along a line is its Abel transform, and the projection of a convolution in the plane is the
convolution of the projections on the line. The script runs four plans on a Uniform grid from 0 to 32 with steps of
$1/32$ at the default order 6, and each declares the forms of its data and of its result:

1. The Abel transform $P = 2y K_1(y)$, with the family $y^2 \log y$ at $y = 0$. It runs on a grid to 65, since plan 3
   takes $P$ at the offsets of the full line, up to 64, and $P$ bends near the end of a grid, where $f$ stops.
2. The derivative $P' = -2y K_0(y)$, as $2y \int_y^\infty f'(r) / \sqrt{r^2 - y^2}\,\mathrm{d}r$ with $f'$ supplied.
   The result form $1/y$ returns $y$ times the integral, as openAbel's mode $-2$ does, with the family $\log y$.
3. The derivative $F' = P' * P$ of $F = P * P$, on the full line: $P'$ is odd, and $P$ is an even `Sampled` kernel
   with its family. The data are the samples $P'$ that plan 2 returns, so the data form takes the families of plan 2
   without its factor $1/y$.
4. The inverse Abel transform $g = -\frac{1}{\pi} \int_\rho^\infty F'(y) / \sqrt{y^2 - \rho^2}\,\mathrm{d}y$, half a
   step off the nodes. Its result form declares the family $\rho^4 \log \rho$ of $g$, for a next plan.

The reference is the closed form $g = \pi \rho^2 K_2(\rho) / 4$. The largest error is $4.6 \times 10^{-9}$. Each plan
on exact data reaches $6.2 \times 10^{-13}$, $3.4 \times 10^{-13}$, $1.7 \times 10^{-8}$ and $2.5 \times 10^{-10}$, so
the chain keeps the accuracy of its least accurate plan. The families matter: without the family of the kernel $P$ in
plan 3, the largest error is $8.9 \times 10^{-5}$, and without the family of the data $P'$, $3.7 \times 10^{-6}$.

![The result against the reference, and the error.](example201_plane_convolution.png)

```{ .python }
--8<-- "examples/example201_plane_convolution.py"
```
