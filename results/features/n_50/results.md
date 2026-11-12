# Tour quality, n = 50 (1000 test instances)

Gap is relative to the LKH reference tour (optimal at this size in practice). λ and the score mode are chosen on the validation split. W/T/L and the Wilcoxon p-value compare each method per instance against the row named in “vs”.

| method | setting | mean gap % [95% CI] | ms / instance | vs | W / T / L | p |
| --- | --- | --- | ---: | --- | --- | ---: |
| greedy edge |  | 17.02 [16.62, 17.43] | 0.45 |  |  |  |
| nearest neighbour |  | 22.66 [22.15, 23.17] | 0.13 | greedy edge | 274 / 0 / 726 | <1e-4 |
| farthest insertion |  | 5.76 [5.57, 5.96] | 0.82 | greedy edge | 950 / 0 / 50 | <1e-4 |
| greedy edge + 2-opt |  | 2.92 [2.77, 3.07] | 0.46 | greedy edge | 1000 / 0 / 0 | <1e-4 |
| farthest insertion + 2-opt |  | 4.63 [4.46, 4.80] | 0.13 | greedy edge + 2-opt | 295 / 10 / 695 | <1e-4 |
| greedy + kNN rank (no learning) | raw, λ=1000 | 14.88 [14.51, 15.24] | 0.48 | greedy edge | 572 / 35 / 393 | <1e-4 |
| greedy + kNN rank (no learning) + 2-opt | raw, λ=1000 | 2.58 [2.45, 2.71] | 0.94 | greedy edge + 2-opt | 448 / 161 / 391 | <1e-4 |
| greedy + SoftDist (no learning) | raw, λ=1000 | 14.09 [13.72, 14.46] | 0.46 | greedy edge | 631 / 27 / 342 | <1e-4 |
| greedy + SoftDist (no learning) + 2-opt | raw, λ=1000 | 2.37 [2.25, 2.50] | 0.87 | greedy edge + 2-opt | 501 / 166 / 333 | <1e-4 |
| greedy + n50_gine_knn10_h64_s0 | raw, λ=1 | 13.77 [13.43, 14.13] | 0.46 | greedy edge | 652 / 1 / 347 | <1e-4 |
| greedy + n50_gine_knn10_h64_s0 + 2-opt | raw, λ=1 | 2.49 [2.36, 2.61] | 0.89 | greedy edge + 2-opt | 534 / 53 / 413 | <1e-4 |
| greedy + n50_gine_knn10_h64_s1 | norm, λ=16 | 13.79 [13.45, 14.16] | 0.48 | greedy edge | 654 / 0 / 346 | <1e-4 |
| greedy + n50_gine_knn10_h64_s1 + 2-opt | norm, λ=16 | 2.56 [2.43, 2.69] | 0.93 | greedy edge + 2-opt | 532 / 48 / 420 | <1e-4 |
| greedy + n50_gine_knn10_h64_s2 | raw, λ=1 | 13.42 [13.04, 13.79] | 0.41 | greedy edge | 676 / 1 / 323 | <1e-4 |
| greedy + n50_gine_knn10_h64_s2 + 2-opt | raw, λ=1 | 2.44 [2.31, 2.57] | 0.79 | greedy edge + 2-opt | 540 / 55 / 405 | <1e-4 |
| greedy + n50_gine_knn10_inv_h64_s0 | raw, λ=1000 | 12.92 [12.56, 13.28] | 0.43 | greedy edge | 698 / 1 / 301 | <1e-4 |
| greedy + n50_gine_knn10_inv_h64_s0 + 2-opt | raw, λ=1000 | 2.03 [1.91, 2.15] | 0.81 | greedy edge + 2-opt | 579 / 72 / 349 | <1e-4 |
| greedy + n50_gine_knn10_inv_h64_s1 | raw, λ=5 | 12.93 [12.59, 13.27] | 0.46 | greedy edge | 698 / 1 / 301 | <1e-4 |
| greedy + n50_gine_knn10_inv_h64_s1 + 2-opt | raw, λ=5 | 2.02 [1.91, 2.14] | 0.86 | greedy edge + 2-opt | 574 / 81 / 345 | <1e-4 |
| greedy + n50_gine_knn10_inv_h64_s2 | raw, λ=1000 | 12.77 [12.43, 13.12] | 0.42 | greedy edge | 701 / 1 / 298 | <1e-4 |
| greedy + n50_gine_knn10_inv_h64_s2 + 2-opt | raw, λ=1000 | 2.10 [1.98, 2.22] | 0.83 | greedy edge + 2-opt | 562 / 79 / 359 | <1e-4 |
| greedy + n50_gine_knn10_rel_h64_s0 | raw, λ=2 | 12.91 [12.58, 13.27] | 0.43 | greedy edge | 699 / 1 / 300 | <1e-4 |
| greedy + n50_gine_knn10_rel_h64_s0 + 2-opt | raw, λ=2 | 2.31 [2.18, 2.44] | 0.81 | greedy edge + 2-opt | 547 / 57 / 396 | <1e-4 |
| greedy + n50_gine_knn10_rel_h64_s1 | norm, λ=32 | 13.17 [12.83, 13.53] | 0.49 | greedy edge | 677 / 3 / 320 | <1e-4 |
| greedy + n50_gine_knn10_rel_h64_s1 + 2-opt | norm, λ=32 | 2.34 [2.21, 2.46] | 0.86 | greedy edge + 2-opt | 550 / 46 / 404 | <1e-4 |
| greedy + n50_gine_knn10_rel_h64_s2 | raw, λ=1000 | 13.48 [13.13, 13.85] | 0.43 | greedy edge | 666 / 1 / 333 | <1e-4 |
| greedy + n50_gine_knn10_rel_h64_s2 + 2-opt | raw, λ=1000 | 2.48 [2.34, 2.62] | 0.81 | greedy edge + 2-opt | 525 / 53 / 422 | <1e-4 |
| greedy + n50_graphconv_knn10_h64_s0 | raw, λ=5 | 12.61 [12.27, 12.97] | 0.44 | greedy edge | 696 / 0 / 304 | <1e-4 |
| greedy + n50_graphconv_knn10_h64_s0 + 2-opt | raw, λ=5 | 2.28 [2.16, 2.40] | 0.83 | greedy edge + 2-opt | 552 / 59 / 389 | <1e-4 |
| greedy + n50_graphconv_knn10_h64_s1 | raw, λ=10 | 12.58 [12.24, 12.94] | 0.41 | greedy edge | 714 / 0 / 286 | <1e-4 |
| greedy + n50_graphconv_knn10_h64_s1 + 2-opt | raw, λ=10 | 2.34 [2.22, 2.46] | 0.82 | greedy edge + 2-opt | 539 / 71 / 390 | <1e-4 |
| greedy + n50_graphconv_knn10_h64_s2 | norm, λ=16 | 12.98 [12.64, 13.33] | 0.47 | greedy edge | 694 / 1 / 305 | <1e-4 |
| greedy + n50_graphconv_knn10_h64_s2 + 2-opt | norm, λ=16 | 2.33 [2.20, 2.45] | 0.88 | greedy edge + 2-opt | 540 / 70 / 390 | <1e-4 |
| greedy + n50_graphconv_knn10_rel_h64_s0 | raw, λ=1000 | 14.55 [14.18, 14.91] | 0.48 | greedy edge | 611 / 2 / 387 | <1e-4 |
| greedy + n50_graphconv_knn10_rel_h64_s0 + 2-opt | raw, λ=1000 | 2.34 [2.20, 2.47] | 0.93 | greedy edge + 2-opt | 530 / 87 / 383 | <1e-4 |
| greedy + n50_graphconv_knn10_rel_h64_s1 | raw, λ=1000 | 14.68 [14.31, 15.04] | 0.47 | greedy edge | 610 / 2 / 388 | <1e-4 |
| greedy + n50_graphconv_knn10_rel_h64_s1 + 2-opt | raw, λ=1000 | 2.42 [2.29, 2.56] | 0.99 | greedy edge + 2-opt | 526 / 80 / 394 | <1e-4 |
| greedy + n50_graphconv_knn10_rel_h64_s2 | raw, λ=1 | 14.84 [14.48, 15.22] | 0.45 | greedy edge | 593 / 7 / 400 | <1e-4 |
| greedy + n50_graphconv_knn10_rel_h64_s2 + 2-opt | raw, λ=1 | 2.48 [2.36, 2.62] | 0.91 | greedy edge + 2-opt | 491 / 108 / 401 | <1e-4 |

## Neural runs aggregated over seeds

| configuration | variant | seeds | mean gap % (mean ± std over seeds) |
| --- | --- | ---: | --- |
| gine, kNN k=10 | greedy | 3 | 13.66 ± 0.17 |
| gine, kNN k=10 | + 2-opt | 3 | 2.49 ± 0.05 |
| gine, kNN k=10, inv features | greedy | 3 | 12.88 ± 0.07 |
| gine, kNN k=10, inv features | + 2-opt | 3 | 2.05 ± 0.03 |
| gine, kNN k=10, rel features | greedy | 3 | 13.19 ± 0.23 |
| gine, kNN k=10, rel features | + 2-opt | 3 | 2.37 ± 0.07 |
| graphconv, kNN k=10 | greedy | 3 | 12.72 ± 0.18 |
| graphconv, kNN k=10 | + 2-opt | 3 | 2.31 ± 0.03 |
| graphconv, kNN k=10, rel features | greedy | 3 | 14.69 ± 0.12 |
| graphconv, kNN k=10, rel features | + 2-opt | 3 | 2.41 ± 0.06 |

# Edge prediction, n = 50

Computed over undirected pairs; p(u,v) and p(v,u) are averaged. AP = average precision. P@n = share of tour edges among the n top-scoring pairs. R@k = share of each node's two tour neighbours inside its top-k. Length ratio = mean length of the n top pairs ÷ mean tour-edge length (below 1 = biased to short edges). F1 uses the threshold that maximises F1 on validation (neural runs only).

| heatmap | AP | P@n | R@2 | R@5 | length ratio | thr | P | R | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| distance only (n shortest edges) | 0.655 | 0.609 | 0.682 | 0.930 | 0.702 |  |  |  |  |
| kNN rank (no learning) | 0.790 | 0.711 | 0.718 | 0.956 | 0.801 |  |  |  |  |
| SoftDist (no learning) | 0.770 | 0.696 | 0.714 | 0.953 | 0.781 |  |  |  |  |
| n50_gine_knn10_h64_s0 | 0.850 | 0.760 | 0.769 | 0.975 | 0.920 | 0.75 | 0.747 | 0.776 | 0.761 |
| n50_gine_knn10_h64_s1 | 0.840 | 0.751 | 0.759 | 0.973 | 0.917 | 0.75 | 0.721 | 0.786 | 0.752 |
| n50_gine_knn10_h64_s2 | 0.845 | 0.755 | 0.762 | 0.973 | 0.905 | 0.75 | 0.742 | 0.768 | 0.755 |
| n50_gine_knn10_inv_h64_s0 | 0.880 | 0.789 | 0.790 | 0.978 | 0.932 | 0.75 | 0.772 | 0.807 | 0.789 |
| n50_gine_knn10_inv_h64_s1 | 0.873 | 0.781 | 0.780 | 0.978 | 0.898 | 0.75 | 0.760 | 0.802 | 0.780 |
| n50_gine_knn10_inv_h64_s2 | 0.877 | 0.785 | 0.786 | 0.978 | 0.927 | 0.75 | 0.769 | 0.801 | 0.785 |
| n50_gine_knn10_rel_h64_s0 | 0.892 | 0.802 | 0.804 | 0.984 | 0.943 | 0.80 | 0.796 | 0.809 | 0.802 |
| n50_gine_knn10_rel_h64_s1 | 0.892 | 0.800 | 0.802 | 0.984 | 0.948 | 0.80 | 0.807 | 0.792 | 0.799 |
| n50_gine_knn10_rel_h64_s2 | 0.893 | 0.802 | 0.804 | 0.984 | 0.950 | 0.75 | 0.783 | 0.825 | 0.803 |
| n50_graphconv_knn10_h64_s0 | 0.760 | 0.689 | 0.713 | 0.960 | 0.837 | 0.75 | 0.667 | 0.716 | 0.690 |
| n50_graphconv_knn10_h64_s1 | 0.762 | 0.692 | 0.713 | 0.961 | 0.851 | 0.75 | 0.653 | 0.740 | 0.693 |
| n50_graphconv_knn10_h64_s2 | 0.758 | 0.689 | 0.712 | 0.960 | 0.844 | 0.75 | 0.665 | 0.717 | 0.690 |
| n50_graphconv_knn10_rel_h64_s0 | 0.836 | 0.744 | 0.748 | 0.970 | 0.905 | 0.75 | 0.720 | 0.770 | 0.744 |
| n50_graphconv_knn10_rel_h64_s1 | 0.838 | 0.745 | 0.749 | 0.970 | 0.901 | 0.75 | 0.726 | 0.767 | 0.746 |
| n50_graphconv_knn10_rel_h64_s2 | 0.838 | 0.746 | 0.748 | 0.970 | 0.885 | 0.75 | 0.739 | 0.755 | 0.746 |
