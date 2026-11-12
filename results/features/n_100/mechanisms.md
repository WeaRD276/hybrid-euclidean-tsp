# Hybridization mechanisms, n = 100 (1000 test instances)

Mean test gap % over LKH; neural columns are the mean ± std over seeds. k = candidate edges per node taken from the heatmap. “vs SoftDist” sums per-instance wins / ties / losses of the neural runs against SoftDist with the same mechanism and k, and gives the largest Wilcoxon p over seeds.

Reference: greedy edge 18.03%, greedy edge + full 2-opt 3.53%

| mechanism | k | distance | kNN rank | SoftDist | gine, kNN k=10, rel features | vs SoftDist (W / T / L, max p) |
| --- | --- | --- | --- | --- | --- | --- |
| fused greedy |  |  | 16.12 | 16.01 | 15.19 ± 0.14 | 1672 / 1 / 1327, p ≤ 0.001 |
| pruned greedy | 2 |  | 16.07 | 16.14 | 15.29 ± 0.15 | 1654 / 1 / 1345, p ≤ 0.0025 |
| pruned greedy | 3 |  | 16.12 | 16.00 | 15.19 ± 0.16 | 1659 / 1 / 1340, p ≤ 0.0017 |
| pruned greedy | 5 |  | 16.11 | 15.88 | 15.16 ± 0.15 | 1662 / 1 / 1337, p ≤ 0.0038 |
| fused + full 2-opt |  |  | 3.17 | 2.99 | 2.96 ± 0.06 | 1509 / 17 / 1474, p ≤ 0.38 |
| greedy + 2-opt cand | 2 | 12.63 | 12.90 | 12.69 | 10.49 ± 0.03 | 2303 / 54 / 643, p < 1e-4 |
| greedy + 2-opt cand | 3 | 9.00 | 9.26 | 9.02 | 6.74 ± 0.03 | 2239 / 152 / 609, p < 1e-4 |
| greedy + 2-opt cand | 5 | 5.12 | 5.28 | 5.13 | 4.30 ± 0.02 | 1554 / 677 / 769, p < 1e-4 |
| greedy + 2-opt cand | 8 | 3.93 | 4.05 | 3.91 | 3.81 ± 0.01 | 662 / 1869 / 469, p ≤ 0.0054 |
| fused + 2-opt cand | 2 |  | 12.40 | 12.54 | 10.92 ± 0.18 | 1825 / 0 / 1175, p < 1e-4 |
| fused + 2-opt cand | 3 |  | 8.99 | 9.04 | 6.61 ± 0.05 | 2066 / 2 / 932, p < 1e-4 |
| fused + 2-opt cand | 5 |  | 4.98 | 4.72 | 3.92 ± 0.02 | 1735 / 11 / 1254, p < 1e-4 |
| fused + 2-opt cand | 8 |  | 3.61 | 3.37 | 3.25 ± 0.04 | 1550 / 10 / 1440, p ≤ 0.24 |
