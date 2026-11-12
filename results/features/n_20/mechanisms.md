# Hybridization mechanisms, n = 20 (1000 test instances)

Mean test gap % over LKH; neural columns are the mean ± std over seeds. k = candidate edges per node taken from the heatmap. “vs SoftDist” sums per-instance wins / ties / losses of the neural runs against SoftDist with the same mechanism and k, and gives the largest Wilcoxon p over seeds.

Reference: greedy edge 12.66%, greedy edge + full 2-opt 1.22%

| mechanism | k | distance | kNN rank | SoftDist | gine, kNN k=10, rel features | vs SoftDist (W / T / L, max p) |
| --- | --- | --- | --- | --- | --- | --- |
| fused greedy |  |  | 10.65 | 9.67 | 6.30 ± 0.20 | 1939 / 274 / 787, p < 1e-4 |
| pruned greedy | 2 |  | 10.67 | 9.73 | 6.38 ± 0.23 | 1921 / 278 / 801, p < 1e-4 |
| pruned greedy | 3 |  | 10.69 | 9.54 | 6.29 ± 0.18 | 1939 / 280 / 781, p < 1e-4 |
| pruned greedy | 5 |  | 10.61 | 9.65 | 6.28 ± 0.19 | 1947 / 271 / 782, p < 1e-4 |
| fused + full 2-opt |  |  | 1.08 | 0.89 | 0.74 ± 0.04 | 742 / 1712 / 546, p ≤ 0.011 |
| greedy + 2-opt cand | 2 | 4.92 | 5.23 | 5.07 | 2.73 ± 0.05 | 1342 / 1210 / 448, p < 1e-4 |
| greedy + 2-opt cand | 3 | 2.31 | 2.49 | 2.43 | 1.61 ± 0.01 | 739 / 1977 / 284, p < 1e-4 |
| greedy + 2-opt cand | 5 | 1.30 | 1.32 | 1.28 | 1.27 ± 0.02 | 118 / 2778 / 104, p ≤ 0.96 |
| greedy + 2-opt cand | 8 | 1.22 | 1.22 | 1.22 | 1.23 ± 0.00 | 0 / 2994 / 6, p ≤ 0.18 |
| fused + 2-opt cand | 2 |  | 5.41 | 5.21 | 2.69 ± 0.07 | 1675 / 625 / 700, p < 1e-4 |
| fused + 2-opt cand | 3 |  | 2.48 | 2.19 | 1.24 ± 0.11 | 1244 / 1142 / 614, p < 1e-4 |
| fused + 2-opt cand | 5 |  | 1.16 | 0.95 | 0.83 ± 0.06 | 787 / 1634 / 579, p ≤ 0.022 |
| fused + 2-opt cand | 8 |  | 1.08 | 0.89 | 0.74 ± 0.04 | 741 / 1711 / 548, p ≤ 0.012 |
