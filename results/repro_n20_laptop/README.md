# n = 20 reproduction on the laptop

Run on 2026-11-10, 13:08–13:19 EET, to check that the thesis pipeline gives the same results
outside the cloud machine that produced `results/n_20/`.

- Machine: Acer Aspire A715-42G, AMD Ryzen 5 5500U (6 cores, 12 threads), 14 GiB RAM,
  Ubuntu 24.04.4, kernel 7.0.0-42. CPU only: the NVIDIA driver has no module for this kernel.
- Software: Python 3.12.3, torch 2.11.0+cu130 (on CPU), torch-geometric 2.7.0, numpy 2.4.4,
  scipy 1.18.1, elkai 2.0.1.
- Code: branch `repro-n20`; the pipeline scripts are unchanged from `thesis-pipeline` (3c621e0).

```bash
python -m data.instances --n 20 --workers 1
python train.py --n 20 --model graphconv --graph complete --seed 0
python evaluate.py --n 20 --out results/repro_n20_laptop
```

## Timings and CPU temperature

| step | wall time | CPU temperature (Tctl) |
| --- | ---: | --- |
| instances: 12,000 LKH solves, 1 worker | 50 s (train 41.4 s, val 4.0 s, test 3.9 s) | up to 88.8 °C |
| training: 30 epochs, 1 thread | 495 s (first epoch 38 s with setup, then about 15–16 s per epoch) | mean 90.0 °C, peak 94.5 °C |
| evaluation | 20 s | peak 94.8 °C |

Chrome stayed open during the run; the CPU was at 69–71 °C just before it. The clock stayed at
3.8–4.0 GHz with brief dips to 3.4 GHz, so there was no hard thermal throttling. A safety stop
(95 °C for 30 s) was armed and never triggered.

## Comparison with the committed results (`results/n_20/`)

Rows that involve no learning use the same seeded instances and LKH tours. They match the committed
tables exactly in every column (gap, CI, setting, wins / ties / losses, p) except the `ms / instance`
timing, which depends on the machine:

| method | gap % [95% CI], laptop = committed |
| --- | --- |
| greedy edge | 12.66 [12.17, 13.19] |
| nearest neighbour | 17.15 [16.53, 17.77] |
| farthest insertion | 2.51 [2.32, 2.71] |
| greedy edge + 2-opt | 1.22 [1.09, 1.35] |
| farthest insertion + 2-opt | 1.55 [1.40, 1.69] |
| greedy + kNN rank (raw, λ = 1000) | 10.65 [10.22, 11.11] |
| greedy + kNN rank + 2-opt | 1.08 [0.96, 1.19] |
| greedy + SoftDist (raw, λ = 1000) | 9.67 [9.23, 10.11] |
| greedy + SoftDist + 2-opt | 0.89 [0.79, 0.99] |

The edge metrics of the distance-only, kNN-rank and SoftDist heatmaps are identical too.

GraphConv on the complete graph, seed 0:

| run | AP | greedy gap % [95% CI] | + 2-opt gap % [95% CI] | λ chosen on validation |
| --- | ---: | --- | --- | --- |
| laptop, seed 0 | 0.784 | 6.56 [6.18, 6.97] | 0.82 [0.72, 0.92] | raw, 5 |
| cloud, seed 0 | 0.777 | 6.37 [6.00, 6.75] | 0.77 [0.68, 0.86] | raw, 1000 |
| cloud, seed 1 | 0.780 | 7.02 [6.63, 7.43] | 0.88 [0.78, 0.98] | raw, 1000 |
| cloud, seed 2 | 0.791 | 6.66 [6.27, 7.05] | 0.78 [0.70, 0.87] | raw, 1000 |
| cloud, mean ± std of 3 seeds | | 6.68 ± 0.27 | 0.81 ± 0.05 | |

The same seed does not give the same network on another machine and torch build, so seed 0 differs
slightly from its cloud run. Every laptop number lies inside the range of the three cloud seeds
(AP 0.777–0.791, greedy 6.37–7.02%, after 2-opt 0.77–0.88%), so the result reproduces. Validation
picked λ = 5 instead of 1000, but the two are tied there (6.441% against 6.454% validation gap),
as finding 6 describes.
