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
- **warm plan**: the first plan of a new process whose cache holds the weights of this plan from an earlier run.
- **execute**: one column of data, the least time of 20 calls.

Each time is the least of 3 rounds, and the rounds interleave the cells. The times do not include `import openconv`.
The machine: AMD Ryzen 9 5950X, cores 8 to 15 and 24 to 31 (8 cores with 2 threads each), `nice` 19, Python 3.14.2,
openConv 0.1.0.dev0 at commit `de61403`. The load average was 1.06 before the runs. The processes of the runs raise it
to about 5.5.

## By number of nodes

| grid | n | backend | cold plan (ms) | warm plan (ms) | execute (ms) | error |
|---|---|---|---|---|---|---|
| Uniform | 500 | FMM | 7.27 | 7.3 | 0.0556 | 4.6e-13 |
| Log | 500 | FMM | 8.67 | 8.67 | 0.0466 | 7.6e-10 |
| Sinh | 500 | FMM | 9.24 | 9.2 | 0.056 | 5.2e-12 |
| Atomic | 500 | FMM | 292 | 10.5 | 0.0553 | 2.8e-12 |
| DoubleExp | 500 | FMM | 10.3 | 10.5 | 0.0553 | 3.8e-12 |
| Uniform | 1000 | FMM | 11 | 10.9 | 0.0829 | 5.4e-15 |
| Log | 1000 | FMM | 11 | 11 | 0.0631 | 8.4e-12 |
| Sinh | 1000 | FMM | 14.1 | 14.2 | 0.0825 | 5.7e-14 |
| Atomic | 1000 | FMM | 381 | 15 | 0.0829 | 3.1e-14 |
| DoubleExp | 1000 | FMM | 16.1 | 16 | 0.083 | 4.2e-14 |
| Uniform | 2000 | FMM | 18.6 | 18.5 | 0.135 | 8.8e-16 |
| Log | 2000 | FMM | 15.9 | 16 | 0.0927 | 9.3e-14 |
| Sinh | 2000 | FMM | 24.1 | 24.1 | 0.137 | 5.0e-15 |
| Atomic | 2000 | FMM | 553 | 25.3 | 0.137 | 5.3e-15 |
| DoubleExp | 2000 | FMM | 27.8 | 27.8 | 0.136 | 3.1e-15 |
| Uniform | 5000 | FMM | 44.3 | 44.3 | 0.304 | 1.3e-15 |
| Log | 5000 | FMM | 30.2 | 30.2 | 0.202 | 3.5e-15 |
| Sinh | 5000 | FMM | 60.4 | 60.4 | 0.303 | 7.6e-15 |
| Atomic | 5000 | FMM | 1077 | 59.5 | 0.306 | 9.4e-15 |
| DoubleExp | 5000 | FMM | 82 | 82.3 | 0.312 | 6.6e-15 |
| Uniform | 10000 | FMM | 79.6 | 79.1 | 0.558 | 2.3e-15 |
| Log | 10000 | FMM | 52 | 51.3 | 0.367 | 2.9e-15 |
| Sinh | 10000 | FMM | 109 | 109 | 0.556 | 1.3e-14 |
| Atomic | 10000 | FMM | 1919 | 105 | 0.563 | 1.1e-14 |
| DoubleExp | 10000 | FMM | 145 | 145 | 0.59 | 1.1e-14 |

- Every grid scales almost linearly in $n$. From 500 to 10000 nodes, 20 times more, the warm plans take 6 to 14 times
  longer and `execute` 8 to 11 times longer.
- `backend="auto"` takes the FMM above 400 nodes, so every row here uses it.
- On Atomic grids the outputs below $y = r_0 = 0.01$, about a tenth of them, have the kernel point $r = -y$ within
  reach below the first node. Their weights are per site, and a cold plan computes them, about 2.6 ms each. The cache
  keeps them, so a second plan of the same grid takes the warm time. The other grids find all weights in the shipped
  tables.
- The error falls like $h^{6.5}$, the rate of order 6 at the point $r = y$ of the kernel, until it reaches the
  rounding, $10^{-15}$ to $10^{-14}$. Log grids start at $r_0 = 10^{-6}$ and put most of their nodes where
  $e^{-r^2}$ is flat, so they need more nodes than the other grids.

## By accuracy

The $n$ of a row is the least $n$ of the scan, 64 to 16384 nodes about $\sqrt 2$ apart, from which every larger $n$ of
the scan meets the target. The error is the error at that $n$.

| grid | target | n | backend | cold plan (ms) | warm plan (ms) | execute (ms) | error |
|---|---|---|---|---|---|---|---|
| Uniform | 1e-06 | 64 | dense | 2.99 | 2.99 | 0.0179 | 4.2e-07 |
| Uniform | 1e-09 | 181 | dense | 3.57 | 3.57 | 0.0285 | 4.9e-10 |
| Uniform | 1e-12 | 512 | FMM | 7.33 | 7.28 | 0.0566 | 4.0e-13 |
| Log | 1e-06 | 181 | dense | 3.96 | 3.96 | 0.0286 | 5.1e-07 |
| Log | 1e-09 | 512 | FMM | 8.68 | 8.58 | 0.0477 | 6.5e-10 |
| Log | 1e-12 | 1448 | FMM | 13.5 | 13.4 | 0.0827 | 7.6e-13 |
| Sinh | 1e-06 | 91 | dense | 3.3 | 3.3 | 0.02 | 3.2e-07 |
| Sinh | 1e-09 | 256 | dense | 4.72 | 4.74 | 0.0379 | 4.0e-10 |
| Sinh | 1e-12 | 724 | FMM | 12.1 | 11.6 | 0.0709 | 4.6e-13 |
| Atomic | 1e-06 | 91 | dense | 231 | 10.2 | 0.0199 | 1.7e-07 |
| Atomic | 1e-09 | 256 | dense | 251 | 11.4 | 0.0376 | 2.2e-10 |
| Atomic | 1e-12 | 724 | FMM | 331 | 18.4 | 0.0713 | 2.5e-13 |
| DoubleExp | 1e-06 | 91 | dense | 1109 | 11.9 | 0.0205 | 2.4e-07 |
| DoubleExp | 1e-09 | 256 | dense | 5.04 | 5.07 | 0.0381 | 3.0e-10 |
| DoubleExp | 1e-12 | 724 | FMM | 14.3 | 14.2 | 0.0716 | 3.4e-13 |

- Every target up to $10^{-12}$ takes at most 1448 nodes, a warm plan of at most 19 ms and an `execute` below 0.1 ms.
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
before and after its run. Time on a quiet machine: other work in the same cores makes the times longer.
