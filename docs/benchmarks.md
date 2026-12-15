# Benchmarks

These tables give the time to plan and to execute, and the error, of one transform on each built-in grid: by the
number of nodes, and by the accuracy you need.

## The problem

The Abel transform, `oc.kernels.abel()`, of $f(r) = e^{-r^2}$, whose exact result is $g(y) = \sqrt\pi\, e^{-y^2}$. The
error is the largest $\lvert g - g_\text{exact} \rvert$ over all outputs, divided by $\sqrt\pi$, the largest output.
Each grid has the `r0` and `t0` of its class and the $h$ that puts its last node at $r = 8$. `Uniform` starts at
$r = 0$. The plans use order 6, the default `eps` and `backend="auto"`. `abel()` warns on the Sinh and DoubleExp
grids, as its accuracy tests do not cover them. The tables give their measured errors.

- **cold plan**: the first plan of a new process with a new, empty cache folder. The weights come from the shipped
  tables or are computed.
- **warm plan**: the first plan of a new process whose cache holds only the weights of this plan, from an earlier
  run.
- **execute**: one column of data, the least time of 20 calls.

Each time is the least of 3 rounds, and the rounds interleave the cells. The times do not include `import openconv`.
The machine: AMD Ryzen 9 5950X, cores 8 to 15 and 24 to 31 (8 cores with 2 threads each), `nice` 19, Python 3.14.2,
openConv 0.1.0.dev0 at commit `c2311ab`. The load average was 0.73 and 1.15 before the two runs and 1.15 and 1.36
after them.

## By number of nodes

| grid | n | backend | cold plan (ms) | warm plan (ms) | execute (ms) | error |
|---|---|---|---|---|---|---|
| Uniform | 500 | FMM | 19.4 | 19.4 | 0.0565 | 4.6e-13 |
| Log | 500 | H² | 265 | 20 | 0.0537 | 7.2e-10 |
| Sinh | 500 | FMM | 17.8 | 17.6 | 0.0555 | 5.2e-12 |
| Atomic | 500 | FMM | 302 | 17.4 | 0.0552 | 2.8e-12 |
| DoubleExp | 500 | FMM | 4019 | 31 | 0.0565 | 3.8e-12 |
| Uniform | 1000 | FMM | 28.8 | 28.6 | 0.0825 | 5.4e-15 |
| Log | 1000 | H² | 23.8 | 24 | 0.0717 | 8.4e-12 |
| Sinh | 1000 | FMM | 31.6 | 31.4 | 0.0837 | 5.7e-14 |
| Atomic | 1000 | FMM | 400 | 32.2 | 0.0817 | 3.1e-14 |
| DoubleExp | 1000 | FMM | 3991 | 55.7 | 0.0819 | 4.2e-14 |
| Uniform | 2000 | FMM | 56.8 | 56.6 | 0.135 | 8.8e-16 |
| Log | 2000 | FMM | 33.7 | 33.4 | 0.103 | 9.3e-14 |
| Sinh | 2000 | FMM | 85.4 | 85.2 | 0.134 | 5.0e-15 |
| Atomic | 2000 | FMM | 608 | 75.9 | 0.133 | 5.3e-15 |
| DoubleExp | 2000 | FMM | 3063 | 109 | 0.134 | 3.1e-15 |
| Uniform | 5000 | FMM | 333 | 334 | 0.298 | 1.3e-15 |
| Log | 5000 | FMM | 57.7 | 58 | 0.22 | 3.5e-15 |
| Sinh | 5000 | FMM | 362 | 362 | 0.297 | 7.6e-15 |
| Atomic | 5000 | FMM | 1402 | 364 | 0.298 | 9.4e-15 |
| DoubleExp | 5000 | FMM | 677 | 402 | 0.305 | 6.6e-15 |
| Uniform | 10000 | FMM | 378 | 373 | 0.542 | 2.3e-15 |
| Log | 10000 | FMM | 92.2 | 91.6 | 0.407 | 2.9e-15 |
| Sinh | 10000 | FMM | 414 | 415 | 0.543 | 1.3e-14 |
| Atomic | 10000 | FMM | 2276 | 417 | 0.547 | 1.1e-14 |
| DoubleExp | 10000 | FMM | 882 | 880 | 0.57 | 1.1e-14 |

- `execute` scales almost linearly in $n$: from 500 to 10000 nodes, 20 times more, it takes 8 to 10 times longer.
- Above 400 nodes `backend="auto"` builds the FMM and the H² and keeps the H² where it holds at most 0.8 of the bytes
  of the FMM: here on Log grids of 500 and 1000 nodes, where its $T$ applies in the time of the FMM's to 2 % longer.
  Building both makes the warm plans 1.6 to 7.5 times as long as those of the FMM alone, which `backend="fmm"`
  builds: on Uniform grids 7.6 against 19.4 ms at 500 nodes and 82 against 373 ms at 10000. Most of that time is the
  H² of `abel()` on the grids other than Log, where its boxes do not share their bases. It stops as soon as a lower
  bound of its bytes passes its budget: on Uniform, Sinh and Atomic grids of 10000 nodes after the checks of its
  leaves' pairs; at 5000 nodes, where it holds at least 0.82 of the bytes of the FMM, and on DoubleExp grids only
  after it checks every level. There the warm plans grow 19 to 28 times from 500 to 10000 nodes, and 4.6 times on
  Log grids.
- On Atomic grids the outputs below $y = r_0 = 0.01$, about a tenth of them, have the kernel point $r = -y$ within
  reach below the first node. Their weights are per site, and computing them adds 0.3 s at 500 nodes to 1.9 s at
  10000 to a cold plan. The cache keeps them, so a second plan of the same grid takes the warm time.
- On Log and DoubleExp grids the map sends $r = -y$ off the axis, $\pi/h$ steps on Log grids and closer near the
  start of DoubleExp grids (see [grids](grids.md)). Where it lies within end reach, 172 steps at order 6 and the
  default `eps`, the plan holds it there and a cold plan computes per-site weights: on Log grids up to 512 nodes,
  which adds about 0.25 s, and on DoubleExp grids up to 5000 nodes. Near the start of DoubleExp grids the map also
  sends $r = y$ off the axis, a few steps, and kernel points with such a point within end reach hold their whole
  factor, with weights per place. Both add 4.0 s at 500 and 1000 nodes, 3.0 s at 2000 and 0.3 s at 5000. Uniform and
  Sinh grids find all weights in the shipped tables.
- The error falls like $h^{6.5}$, the rate of order 6 at the point $r = y$ of the kernel, until it reaches the
  rounding, $10^{-15}$ to $10^{-14}$. Log grids start at $r_0 = 10^{-6}$ and put most of their nodes where
  $e^{-r^2}$ is flat, so they need more nodes than the other grids.

## By accuracy

The $n$ of a row is the least $n$ of the scan, 64 to 16384 nodes about $\sqrt 2$ apart, from which every larger $n$ of
the scan meets the target. The error is the error at that $n$.

| grid | target | n | backend | cold plan (ms) | warm plan (ms) | execute (ms) | error |
|---|---|---|---|---|---|---|---|
| Uniform | 1e-06 | 64 | dense | 3.12 | 3.16 | 0.0186 | 4.2e-07 |
| Uniform | 1e-09 | 181 | dense | 3.74 | 3.73 | 0.0281 | 4.9e-10 |
| Uniform | 1e-12 | 512 | FMM | 17.7 | 18.1 | 0.0567 | 4.0e-13 |
| Log | 1e-06 | 181 | dense | 1461 | 5.79 | 0.0285 | 4.5e-07 |
| Log | 1e-09 | 512 | H² | 263 | 20.1 | 0.0526 | 6.2e-10 |
| Log | 1e-12 | 1448 | H² | 29.9 | 29.8 | 0.0916 | 7.6e-13 |
| Sinh | 1e-06 | 91 | dense | 3.45 | 3.52 | 0.0207 | 3.2e-07 |
| Sinh | 1e-09 | 256 | dense | 5 | 4.98 | 0.0379 | 4.0e-10 |
| Sinh | 1e-12 | 724 | H² | 38 | 37.9 | 0.0763 | 4.6e-13 |
| Atomic | 1e-06 | 91 | dense | 1431 | 4.17 | 0.0208 | 1.7e-07 |
| Atomic | 1e-09 | 256 | dense | 558 | 6.21 | 0.0377 | 2.0e-10 |
| Atomic | 1e-12 | 724 | H² | 361 | 38.1 | 0.0763 | 2.5e-13 |
| DoubleExp | 1e-06 | 91 | dense | 2845 | 5.4 | 0.0202 | 2.0e-07 |
| DoubleExp | 1e-09 | 256 | dense | 4787 | 11.5 | 0.0375 | 2.5e-10 |
| DoubleExp | 1e-12 | 724 | H² | 4097 | 48.4 | 0.076 | 3.4e-13 |

- Every target up to $10^{-12}$ takes at most 1448 nodes, a warm plan of at most 49 ms and an `execute` below 0.1 ms.
  At $10^{-12}$ `backend="auto"` keeps the H² on every grid but Uniform.
- Each factor of 1000 in the target costs about 3 times the nodes, as $h^{6.5}$ gives. A higher `order` gives fewer
  nodes at a target, see [order and eps](backends-and-accuracy.md#order-and-eps).
- On DoubleExp grids a cold plan computes the weights of 90 sites that hold $r = -y$ at 91 nodes, 255 at 256 and 374
  at 724, and those of the kernel points near the start, in 2.8 to 4.8 s. On Log grids of 181 nodes and Atomic grids
  of 91, $h$ lies above 0.037, every kernel point holds its whole factor and these weights depend on $h$: a cold plan
  takes about 1.5 s instead of 0.3 s. A second plan of the same grid takes the warm time.

## Both far fields

Above 400 nodes `backend="auto"` first tests whether the kernel is one product on each side of $r = y$, and takes
running sums if so. Else it builds both far fields of a plan in the compiled core and keeps the H² where it holds at
most 0.8 of the bytes of the FMM. The table gives $T$ of nine kernels at `eps=1e-10` and order 0:

- screened-$\kappa$: `screened_multipole(0, kappa)` for $\kappa$ = 3, 30 and 100 on an Atomic grid, with the data
  factor $r^2$,
- sampled-$k$: `Sampled` kernels $\cos(k x) / (1 + x^2 / 25)$ for $k$ = 10 and 40, and Airy's $\mathrm{Ai}$ as a
  `Fitted` difference kernel, `riesz(0.5)` and `gaussian(1.0)`, on Uniform grids,
- `abel()` on the Log grids of the tables above.

Build is the build of $T$ as `summary()` gives it, execute the median of 5 calls, memory that of $T$. Every error per
output lies below $10^{-13}$. The runs took one case and size per process, at a load average of 0.9 to 1.4, and the
screened rows, run later, at 3.4 to 5.2.

| kernel | n | auto keeps | build FMM (s) | build H² (s) | build auto (s) | execute FMM (ms) | execute auto (ms) | memory FMM (MiB) | memory auto (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| screened-3 | 10,000 | running sums | 0.0641 | 0.613 | 0.0451 | 2.32 | 0.0871 | 12.5 | 0.572 |
| screened-30 | 10,000 | running sums | 0.135 | 0.681 | 0.0491 | 8.98 | 0.0908 | 19.2 | 0.575 |
| screened-100 | 10,000 | running sums | 0.27 | 0.792 | 0.0541 | 15.2 | 0.0909 | 31.4 | 0.582 |
| sampled-10 | 10,000 | H² | 0.0328 | 0.0493 | 0.0775 | 1.97 | 0.372 | 3.57 | 0.482 |
| sampled-40 | 10,000 | H² | 0.165 | 0.0504 | 0.205 | 5.19 | 0.391 | 10.3 | 0.518 |
| airy | 10,000 | H² | 0.0413 | 0.087 | 0.122 | 1.85 | 0.502 | 4.71 | 1.88 |
| riesz | 10,000 | H² | 0.00573 | 0.0385 | 0.0442 | 0.404 | 0.381 | 0.534 | 0.377 |
| gaussian | 10,000 | FMM | 0.0069 | 0.0776 | 0.077 | 0.426 | 0.444 | 1.07 | 1.07 |
| abel | 10,000 | FMM | 0.00982 | 0.0248 | 0.0336 | 0.32 | 0.316 | 1.89 | 1.89 |
| screened-3 | 100,000 | running sums | 0.413 | 7.97 | 0.435 | 21.5 | 0.546 | 123 | 5.72 |
| screened-30 | 100,000 | running sums | 0.492 | 8.44 | 0.455 | 74 | 0.538 | 130 | 5.72 |
| screened-100 | 100,000 | running sums | 0.626 | 10.2 | 0.607 | 106 | 0.637 | 140 | 5.73 |
| sampled-10 | 100,000 | H² | 0.0318 | 0.216 | 0.251 | 3.22 | 2.73 | 4.93 | 2.75 |
| sampled-40 | 100,000 | H² | 0.258 | 0.202 | 0.48 | 29.9 | 2.52 | 45.5 | 2.78 |
| airy | 100,000 | H² | 0.0369 | 0.343 | 0.384 | 3.16 | 2.68 | 6.11 | 4.29 |
| riesz | 100,000 | H² | 0.0139 | 0.177 | 0.193 | 3.37 | 2.75 | 3.44 | 2.65 |
| gaussian | 100,000 | FMM | 0.00973 | 0.284 | 0.297 | 1.67 | 1.68 | 2.46 | 2.46 |
| abel | 100,000 | FMM | 0.0513 | 0.147 | 0.18 | 3.12 | 3.32 | 21.6 | 21.6 |

- `"auto"` takes running sums on the screened kernels, which are one product on each side of $r = y$. They execute in
  0.006 to 0.04 of the time of the FMM, hold 0.02 to 0.05 of its memory and build in 0.2 to 1.1 of its time.
- `"auto"` keeps the H² on the sampled, Airy and Riesz kernels. There it executes in 0.08 to 0.94 of the time of the
  FMM and holds 0.05 to 0.77 of its memory. On the Gaussian the H² holds 1.1 and 1.5 times the bytes of the FMM and on
  `abel()` 0.94 and 0.99 times, so `"auto"` keeps the FMM.
- Where `"auto"` builds both, its build is at most about the sum of the two: 1.2 to 31 times that of the FMM alone. The
  H² stops as it builds, as soon as a lower bound of its bytes passes its budget. While it plans, it holds both far
  fields: a plan of `abel()` on a Uniform grid of $10^5$ nodes, where the H² does not share its bases and is dropped,
  takes 3.15 s against 0.59 s and peaks at 593 MB against 317 MB, as the H² builds the bases of its leaves before its
  bytes pass the budget. Pass `backend="fmm"` where plans must build fast.
- Up to 400 nodes `"auto"` takes the dense matrix, which builds faster than both far fields. From 400 nodes the far
  field that `"auto"` keeps executes faster than the dense matrix on all 14 cases tried, these and `abel()` on the
  five grids, and at 300 nodes on 10 of them.

## Run them

```bash
python benchmarks/tables.py size
python benchmarks/tables.py accuracy
python benchmarks/far_fields.py screened-30 100000 1e-10 core
```

`--grids` takes a subset of the grids, `size --sizes` other sizes, `accuracy --targets` and `--scan` other targets and
sizes, `--rounds` and `--executes` the number of rounds and of calls to `execute`. The script prints the load average
before and after its run. It keeps its caches, one per cell for the warm plans, in a temporary folder that it deletes
at the end. Time on a quiet machine: other work in the same cores makes the times longer.
`far_fields.py` takes one case and size per process; `core` limits it to the two far fields of the compiled core and
`"auto"`.
