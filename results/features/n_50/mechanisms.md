# Hybridization mechanisms, n = 50 (1000 test instances)

Mean test gap % over LKH; neural columns are the mean ± std over seeds. k = candidate edges per node taken from the heatmap. “vs SoftDist” sums per-instance wins / ties / losses of the neural runs against SoftDist with the same mechanism and k, and gives the largest Wilcoxon p over seeds.

Reference: greedy edge 17.02%, greedy edge + full 2-opt 2.92%

| mechanism | k | distance | kNN rank | SoftDist | gine, kNN k=10, rel features | vs SoftDist (W / T / L, max p) |
| --- | --- | --- | --- | --- | --- | --- |
| fused greedy |  |  | 14.88 | 14.09 | 13.19 ± 0.23 | 1656 / 10 / 1334, p ≤ 0.01 |
| pruned greedy | 2 |  | 14.95 | 14.28 | 13.23 ± 0.27 | 1684 / 12 / 1304, p ≤ 0.0014 |
| pruned greedy | 3 |  | 14.84 | 14.04 | 13.18 ± 0.22 | 1659 / 8 / 1333, p ≤ 0.016 |
| pruned greedy | 5 |  | 14.85 | 13.86 | 13.15 ± 0.25 | 1634 / 10 / 1356, p ≤ 0.072 |
| fused + full 2-opt |  |  | 2.58 | 2.37 | 2.37 ± 0.07 | 1353 / 239 / 1408, p ≤ 1 |
| greedy + 2-opt cand | 2 | 10.31 | 10.68 | 10.48 | 7.87 ± 0.05 | 2052 / 291 / 657, p < 1e-4 |
| greedy + 2-opt cand | 3 | 6.52 | 6.95 | 6.67 | 4.68 ± 0.03 | 1800 / 563 / 637, p < 1e-4 |
| greedy + 2-opt cand | 5 | 3.66 | 3.72 | 3.61 | 3.34 ± 0.01 | 881 / 1556 / 563, p < 1e-4 |
| greedy + 2-opt cand | 8 | 3.13 | 3.14 | 3.10 | 3.08 ± 0.02 | 231 / 2533 / 236, p ≤ 0.95 |
| fused + 2-opt cand | 2 |  | 10.39 | 10.14 | 8.60 ± 0.08 | 1766 / 27 / 1207, p < 1e-4 |
| fused + 2-opt cand | 3 |  | 6.71 | 6.45 | 4.78 ± 0.11 | 1833 / 50 / 1117, p < 1e-4 |
| fused + 2-opt cand | 5 |  | 3.60 | 3.22 | 3.00 ± 0.07 | 1451 / 156 / 1393, p ≤ 0.55 |
| fused + 2-opt cand | 8 |  | 2.82 | 2.60 | 2.53 ± 0.07 | 1394 / 231 / 1375, p ≤ 0.7 |
