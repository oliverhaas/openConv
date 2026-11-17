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
openConv 0.1.0.dev0 at commit `ac447e5`. The load average was 1.07 and 1.21 before the two runs. The processes of the
runs raise it to between 4.6 and 8.8.

## By number of nodes

| grid | n | backend | cold plan (ms) | warm plan (ms) | execute (ms) | error |
|---|---|---|---|---|---|---|
| Uniform | 500 | FMM | 7.24 | 7.27 | 0.0553 | 4.6e-13 |
| Log | 500 | FMM | 8.56 | 8.59 | 0.0466 | 7.6e-10 |
| Sinh | 500 | FMM | 9.17 | 9.16 | 0.0557 | 5.2e-12 |
| Atomic | 500 | FMM | 294 | 8.79 | 0.055 | 2.8e-12 |
| DoubleExp | 500 | FMM | 10.2 | 10.2 | 0.0557 | 3.8e-12 |
| Uniform | 1000 | FMM | 10.8 | 10.8 | 0.0827 | 5.4e-15 |
| Log | 1000 | FMM | 11 | 11 | 0.0625 | 8.4e-12 |
| Sinh | 1000 | FMM | 14.1 | 14.1 | 0.0837 | 5.7e-14 |
| Atomic | 1000 | FMM | 378 | 13.8 | 0.0822 | 3.1e-14 |
| DoubleExp | 1000 | FMM | 16 | 15.9 | 0.0815 | 4.2e-14 |
| Uniform | 2000 | FMM | 18.7 | 18.7 | 0.135 | 8.8e-16 |
| Log | 2000 | FMM | 15.8 | 15.8 | 0.0928 | 9.3e-14 |
| Sinh | 2000 | FMM | 23.9 | 24.3 | 0.137 | 5.0e-15 |
| Atomic | 2000 | FMM | 552 | 24.2 | 0.137 | 5.3e-15 |
| DoubleExp | 2000 | FMM | 27.8 | 27.8 | 0.136 | 3.1e-15 |
| Uniform | 5000 | FMM | 44.3 | 44.4 | 0.309 | 1.3e-15 |
| Log | 5000 | FMM | 30.1 | 30.2 | 0.2 | 3.5e-15 |
| Sinh | 5000 | FMM | 60.3 | 60.2 | 0.308 | 7.6e-15 |
| Atomic | 5000 | FMM | 1082 | 58.2 | 0.309 | 9.4e-15 |
| DoubleExp | 5000 | FMM | 81.8 | 81.8 | 0.313 | 6.6e-15 |
| Uniform | 10000 | FMM | 79.1 | 78.9 | 0.559 | 2.3e-15 |
| Log | 10000 | FMM | 51.5 | 51.6 | 0.366 | 2.9e-15 |
| Sinh | 10000 | FMM | 108 | 108 | 0.555 | 1.3e-14 |
| Atomic | 10000 | FMM | 1927 | 104 | 0.555 | 1.1e-14 |
| DoubleExp | 10000 | FMM | 144 | 145 | 0.581 | 1.1e-14 |

- Every grid scales almost linearly in $n$. From 500 to 10000 nodes, 20 times more, the warm plans take 6 to 14 times
  longer and `execute` 8 to 10 times longer.
- `backend="auto"` takes the FMM above 400 nodes, so every row here uses it.
- On Atomic grids the outputs below $y = r_0 = 0.01$, about a tenth of them, have the kernel point $r = -y$ within
  reach below the first node. Their weights are per site, and computing them adds 0.3 s at 500 nodes to 1.8 s at
  10000 to a cold plan. The cache keeps them, so a second plan of the same grid takes the warm time. The other
  grids find all weights in the shipped tables.
- The error falls like $h^{6.5}$, the rate of order 6 at the point $r = y$ of the kernel, until it reaches the
  rounding, $10^{-15}$ to $10^{-14}$. Log grids start at $r_0 = 10^{-6}$ and put most of their nodes where
  $e^{-r^2}$ is flat, so they need more nodes than the other grids.

## By accuracy

The $n$ of a row is the least $n$ of the scan, 64 to 16384 nodes about $\sqrt 2$ apart, from which every larger $n$ of
the scan meets the target. The error is the error at that $n$.

| grid | target | n | backend | cold plan (ms) | warm plan (ms) | execute (ms) | error |
|---|---|---|---|---|---|---|---|
| Uniform | 1e-06 | 64 | dense | 3.03 | 2.99 | 0.0182 | 4.2e-07 |
| Uniform | 1e-09 | 181 | dense | 3.61 | 3.59 | 0.0279 | 4.9e-10 |
| Uniform | 1e-12 | 512 | FMM | 7.4 | 7.38 | 0.0559 | 4.0e-13 |
| Log | 1e-06 | 181 | dense | 3.94 | 3.93 | 0.0285 | 5.1e-07 |
| Log | 1e-09 | 512 | FMM | 8.67 | 8.63 | 0.0479 | 6.5e-10 |
| Log | 1e-12 | 1448 | FMM | 13.6 | 13.4 | 0.0821 | 7.6e-13 |
| Sinh | 1e-06 | 91 | dense | 3.32 | 3.32 | 0.0199 | 3.2e-07 |
| Sinh | 1e-09 | 256 | dense | 4.77 | 4.74 | 0.0383 | 4.0e-10 |
| Sinh | 1e-12 | 724 | FMM | 11.7 | 12.2 | 0.0721 | 4.6e-13 |
| Atomic | 1e-06 | 91 | dense | 230 | 3.29 | 0.0205 | 1.7e-07 |
| Atomic | 1e-09 | 256 | dense | 251 | 4.58 | 0.0376 | 2.2e-10 |
| Atomic | 1e-12 | 724 | FMM | 330 | 11.6 | 0.072 | 2.5e-13 |
| DoubleExp | 1e-06 | 91 | dense | 1101 | 4.86 | 0.0211 | 2.4e-07 |
| DoubleExp | 1e-09 | 256 | dense | 5.05 | 5.09 | 0.0374 | 3.0e-10 |
| DoubleExp | 1e-12 | 724 | FMM | 14.3 | 14.3 | 0.0707 | 3.4e-13 |

- Every target up to $10^{-12}$ takes at most 1448 nodes, a warm plan of at most 15 ms and an `execute` below 0.1 ms.
- Each factor of 1000 in the target costs about 3 times the nodes, as $h^{6.5}$ gives. A higher `order` gives fewer
  nodes at a target, see [order and eps](backends-and-accuracy.md#order-and-eps).
- At 91 nodes the DoubleExp plan holds the point $r = -y$ of 15 outputs, which the map sends off the axis within
  reach of the nodes (see [grids](grids.md)), and a cold plan computes their weights. From 256 nodes the point lies
  beyond reach.

## Run them

```bash
python benchmarks/tables.py size
python benchmarks/tables.py accuracy
```

`--grids` takes a subset of the grids, `size --sizes` other sizes, `accuracy --targets` and `--scan` other targets and
sizes, `--rounds` and `--executes` the number of rounds and of calls to `execute`. The script prints the load average
before and after its run. It keeps its caches, one per cell for the warm plans, in a temporary folder that it deletes
at the end. Time on a quiet machine: other work in the same cores makes the times longer.
