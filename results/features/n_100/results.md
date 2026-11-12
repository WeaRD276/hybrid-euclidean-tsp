# Tour quality, n = 100 (1000 test instances)

Gap is relative to the LKH reference tour (optimal at this size in practice). λ and the score mode are chosen on the validation split. W/T/L and the Wilcoxon p-value compare each method per instance against the row named in “vs”.

| method | setting | mean gap % [95% CI] | ms / instance | vs | W / T / L | p |
| --- | --- | --- | ---: | --- | --- | ---: |
| greedy edge |  | 18.03 [17.69, 18.37] | 1.75 |  |  |  |
| nearest neighbour |  | 24.95 [24.55, 25.33] | 0.24 | greedy edge | 179 / 0 / 821 | <1e-4 |
| farthest insertion |  | 7.50 [7.35, 7.65] | 1.75 | greedy edge | 971 / 0 / 29 | <1e-4 |
| greedy edge + 2-opt |  | 3.53 [3.41, 3.64] | 1.96 | greedy edge | 1000 / 0 / 0 | <1e-4 |
| farthest insertion + 2-opt |  | 6.34 [6.20, 6.49] | 0.50 | greedy edge + 2-opt | 161 / 0 / 839 | <1e-4 |
| greedy + kNN rank (no learning) | raw, λ=1000 | 16.12 [15.82, 16.41] | 1.98 | greedy edge | 626 / 1 / 373 | <1e-4 |
| greedy + kNN rank (no learning) + 2-opt | raw, λ=1000 | 3.17 [3.07, 3.27] | 3.95 | greedy edge + 2-opt | 541 / 10 / 449 | <1e-4 |
| greedy + SoftDist (no learning) | raw, λ=1000 | 16.01 [15.71, 16.30] | 1.83 | greedy edge | 620 / 1 / 379 | <1e-4 |
| greedy + SoftDist (no learning) + 2-opt | raw, λ=1000 | 2.99 [2.88, 3.09] | 3.74 | greedy edge + 2-opt | 598 / 20 / 382 | <1e-4 |
| greedy + n100_gine_knn10_h64_s0 | raw, λ=1 | 16.01 [15.70, 16.32] | 1.71 | greedy edge | 615 / 0 / 385 | <1e-4 |
| greedy + n100_gine_knn10_h64_s0 + 2-opt | raw, λ=1 | 3.23 [3.12, 3.33] | 3.64 | greedy edge + 2-opt | 548 / 3 / 449 | <1e-4 |
| greedy + n100_gine_knn10_h64_s1 | norm, λ=16 | 16.00 [15.72, 16.30] | 1.71 | greedy edge | 629 / 0 / 371 | <1e-4 |
| greedy + n100_gine_knn10_h64_s1 + 2-opt | norm, λ=16 | 3.27 [3.16, 3.38] | 3.47 | greedy edge + 2-opt | 537 / 4 / 459 | 0.0016 |
| greedy + n100_gine_knn10_h64_s2 | raw, λ=0.5 | 15.80 [15.51, 16.10] | 1.62 | greedy edge | 621 / 0 / 379 | <1e-4 |
| greedy + n100_gine_knn10_h64_s2 + 2-opt | raw, λ=0.5 | 3.17 [3.07, 3.27] | 3.41 | greedy edge + 2-opt | 572 / 2 / 426 | <1e-4 |
| greedy + n100_gine_knn10_inv_h64_s0 | raw, λ=0.5 | 15.05 [14.76, 15.36] | 1.69 | greedy edge | 686 / 0 / 314 | <1e-4 |
| greedy + n100_gine_knn10_inv_h64_s0 + 2-opt | raw, λ=0.5 | 2.65 [2.56, 2.75] | 3.44 | greedy edge + 2-opt | 645 / 1 / 354 | <1e-4 |
| greedy + n100_gine_knn10_inv_h64_s1 | raw, λ=1.5 | 15.54 [15.24, 15.83] | 1.85 | greedy edge | 650 / 0 / 350 | <1e-4 |
| greedy + n100_gine_knn10_inv_h64_s1 + 2-opt | raw, λ=1.5 | 2.75 [2.65, 2.85] | 3.76 | greedy edge + 2-opt | 641 / 3 / 356 | <1e-4 |
| greedy + n100_gine_knn10_inv_h64_s2 | raw, λ=1.5 | 15.40 [15.08, 15.71] | 1.74 | greedy edge | 661 / 0 / 339 | <1e-4 |
| greedy + n100_gine_knn10_inv_h64_s2 + 2-opt | raw, λ=1.5 | 2.73 [2.64, 2.83] | 3.66 | greedy edge + 2-opt | 634 / 2 / 364 | <1e-4 |
| greedy + n100_gine_knn10_rel_h64_s0 | raw, λ=0.75 | 15.00 [14.71, 15.29] | 1.58 | greedy edge | 672 / 0 / 328 | <1e-4 |
| greedy + n100_gine_knn10_rel_h64_s0 + 2-opt | raw, λ=0.75 | 2.92 [2.81, 3.02] | 3.31 | greedy edge + 2-opt | 607 / 1 / 392 | <1e-4 |
| greedy + n100_gine_knn10_rel_h64_s1 | raw, λ=2 | 15.23 [14.93, 15.55] | 1.67 | greedy edge | 664 / 0 / 336 | <1e-4 |
| greedy + n100_gine_knn10_rel_h64_s1 + 2-opt | raw, λ=2 | 3.04 [2.93, 3.15] | 3.46 | greedy edge + 2-opt | 586 / 2 / 412 | <1e-4 |
| greedy + n100_gine_knn10_rel_h64_s2 | norm, λ=16 | 15.35 [15.04, 15.64] | 1.72 | greedy edge | 660 / 0 / 340 | <1e-4 |
| greedy + n100_gine_knn10_rel_h64_s2 + 2-opt | norm, λ=16 | 2.91 [2.82, 3.01] | 3.31 | greedy edge + 2-opt | 593 / 2 / 405 | <1e-4 |
| greedy + n100_graphconv_knn10_h64_s0 | raw, λ=50 | 14.67 [14.38, 14.95] | 1.61 | greedy edge | 702 / 0 / 298 | <1e-4 |
| greedy + n100_graphconv_knn10_h64_s0 + 2-opt | raw, λ=50 | 2.89 [2.80, 2.99] | 3.39 | greedy edge + 2-opt | 607 / 1 / 392 | <1e-4 |
| greedy + n100_graphconv_knn10_h64_s1 | raw, λ=50 | 14.86 [14.57, 15.15] | 1.69 | greedy edge | 681 / 0 / 319 | <1e-4 |
| greedy + n100_graphconv_knn10_h64_s1 + 2-opt | raw, λ=50 | 2.86 [2.76, 2.95] | 3.51 | greedy edge + 2-opt | 640 / 4 / 356 | <1e-4 |
| greedy + n100_graphconv_knn10_h64_s2 | raw, λ=1000 | 14.95 [14.65, 15.25] | 1.68 | greedy edge | 660 / 0 / 340 | <1e-4 |
| greedy + n100_graphconv_knn10_h64_s2 + 2-opt | raw, λ=1000 | 2.90 [2.80, 3.00] | 3.46 | greedy edge + 2-opt | 614 / 5 / 381 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_h64_s0 | raw, λ=1000 | 16.68 [16.36, 16.99] | 1.66 | greedy edge | 581 / 0 / 419 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_h64_s0 + 2-opt | raw, λ=1000 | 3.12 [3.01, 3.23] | 3.65 | greedy edge + 2-opt | 570 / 1 / 429 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_h64_s1 | raw, λ=50 | 16.55 [16.26, 16.86] | 1.69 | greedy edge | 589 / 0 / 411 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_h64_s1 + 2-opt | raw, λ=50 | 3.09 [2.98, 3.19] | 3.78 | greedy edge + 2-opt | 575 / 1 / 424 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_h64_s2 | raw, λ=1000 | 16.80 [16.49, 17.10] | 1.65 | greedy edge | 567 / 0 / 433 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_h64_s2 + 2-opt | raw, λ=1000 | 3.09 [2.99, 3.19] | 3.63 | greedy edge + 2-opt | 579 / 2 / 419 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_noranks_h64_s0 | norm, λ=32 | 16.79 [16.49, 17.09] | 1.77 | greedy edge | 594 / 0 / 406 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_noranks_h64_s0 + 2-opt | norm, λ=32 | 3.08 [2.98, 3.19] | 3.85 | greedy edge + 2-opt | 581 / 2 / 417 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_noranks_h64_s1 | raw, λ=1000 | 16.76 [16.43, 17.06] | 1.62 | greedy edge | 585 / 0 / 415 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_noranks_h64_s1 + 2-opt | raw, λ=1000 | 3.08 [2.98, 3.18] | 3.50 | greedy edge + 2-opt | 568 / 2 / 430 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_noranks_h64_s2 | raw, λ=1000 | 16.68 [16.36, 16.99] | 1.65 | greedy edge | 583 / 0 / 417 | <1e-4 |
| greedy + n100_graphconv_knn10_rel_noranks_h64_s2 + 2-opt | raw, λ=1000 | 3.12 [3.02, 3.23] | 3.57 | greedy edge + 2-opt | 571 / 1 / 428 | <1e-4 |
| greedy + n100_graphconv_knn10_scaled_h64_s0 | raw, λ=1000 | 14.64 [14.34, 14.93] | 1.73 | greedy edge | 698 / 0 / 302 | <1e-4 |
| greedy + n100_graphconv_knn10_scaled_h64_s0 + 2-opt | raw, λ=1000 | 2.79 [2.70, 2.89] | 3.46 | greedy edge + 2-opt | 620 / 6 / 374 | <1e-4 |
| greedy + n100_graphconv_knn10_scaled_h64_s1 | raw, λ=1000 | 14.78 [14.48, 15.06] | 1.62 | greedy edge | 691 / 0 / 309 | <1e-4 |
| greedy + n100_graphconv_knn10_scaled_h64_s1 + 2-opt | raw, λ=1000 | 2.84 [2.74, 2.95] | 3.45 | greedy edge + 2-opt | 612 / 12 / 376 | <1e-4 |
| greedy + n100_graphconv_knn10_scaled_h64_s2 | norm, λ=32 | 14.69 [14.42, 14.96] | 1.69 | greedy edge | 704 / 0 / 296 | <1e-4 |
| greedy + n100_graphconv_knn10_scaled_h64_s2 + 2-opt | norm, λ=32 | 2.77 [2.68, 2.87] | 3.57 | greedy edge + 2-opt | 636 / 8 / 356 | <1e-4 |

## Neural runs aggregated over seeds

| configuration | variant | seeds | mean gap % (mean ± std over seeds) |
| --- | --- | ---: | --- |
| gine, kNN k=10 | greedy | 3 | 15.94 ± 0.10 |
| gine, kNN k=10 | + 2-opt | 3 | 3.22 ± 0.04 |
| gine, kNN k=10, inv features | greedy | 3 | 15.33 ± 0.21 |
| gine, kNN k=10, inv features | + 2-opt | 3 | 2.71 ± 0.04 |
| gine, kNN k=10, rel features | greedy | 3 | 15.19 ± 0.14 |
| gine, kNN k=10, rel features | + 2-opt | 3 | 2.96 ± 0.06 |
| graphconv, kNN k=10 | greedy | 3 | 14.83 ± 0.12 |
| graphconv, kNN k=10 | + 2-opt | 3 | 2.88 ± 0.02 |
| graphconv, kNN k=10, rel features | greedy | 3 | 16.68 ± 0.10 |
| graphconv, kNN k=10, rel features | + 2-opt | 3 | 3.10 ± 0.02 |
| graphconv, kNN k=10, rel_noranks features | greedy | 3 | 16.74 ± 0.05 |
| graphconv, kNN k=10, rel_noranks features | + 2-opt | 3 | 3.09 ± 0.02 |
| graphconv, kNN k=10, scaled features | greedy | 3 | 14.70 ± 0.06 |
| graphconv, kNN k=10, scaled features | + 2-opt | 3 | 2.80 ± 0.03 |

# Edge prediction, n = 100

Computed over undirected pairs; p(u,v) and p(v,u) are averaged. AP = average precision. P@n = share of tour edges among the n top-scoring pairs. R@k = share of each node's two tour neighbours inside its top-k. Length ratio = mean length of the n top pairs ÷ mean tour-edge length (below 1 = biased to short edges). F1 uses the threshold that maximises F1 on validation (neural runs only).

| heatmap | AP | P@n | R@2 | R@5 | length ratio | thr | P | R | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| distance only (n shortest edges) | 0.658 | 0.611 | 0.688 | 0.935 | 0.708 |  |  |  |  |
| kNN rank (no learning) | 0.797 | 0.717 | 0.724 | 0.958 | 0.812 |  |  |  |  |
| SoftDist (no learning) | 0.774 | 0.697 | 0.718 | 0.956 | 0.790 |  |  |  |  |
| n100_gine_knn10_h64_s0 | 0.840 | 0.752 | 0.760 | 0.974 | 0.912 | 0.75 | 0.749 | 0.756 | 0.753 |
| n100_gine_knn10_h64_s1 | 0.831 | 0.745 | 0.752 | 0.972 | 0.914 | 0.80 | 0.736 | 0.754 | 0.745 |
| n100_gine_knn10_h64_s2 | 0.830 | 0.745 | 0.752 | 0.972 | 0.915 | 0.80 | 0.721 | 0.771 | 0.745 |
| n100_gine_knn10_inv_h64_s0 | 0.886 | 0.795 | 0.795 | 0.980 | 0.931 | 0.75 | 0.792 | 0.797 | 0.795 |
| n100_gine_knn10_inv_h64_s1 | 0.877 | 0.786 | 0.786 | 0.979 | 0.938 | 0.80 | 0.777 | 0.796 | 0.786 |
| n100_gine_knn10_inv_h64_s2 | 0.878 | 0.787 | 0.786 | 0.979 | 0.920 | 0.80 | 0.791 | 0.783 | 0.787 |
| n100_gine_knn10_rel_h64_s0 | 0.892 | 0.802 | 0.804 | 0.985 | 0.948 | 0.75 | 0.772 | 0.835 | 0.802 |
| n100_gine_knn10_rel_h64_s1 | 0.893 | 0.802 | 0.805 | 0.985 | 0.951 | 0.75 | 0.782 | 0.825 | 0.803 |
| n100_gine_knn10_rel_h64_s2 | 0.895 | 0.805 | 0.806 | 0.985 | 0.946 | 0.75 | 0.796 | 0.815 | 0.805 |
| n100_graphconv_knn10_h64_s0 | 0.742 | 0.678 | 0.708 | 0.958 | 0.822 | 0.75 | 0.635 | 0.736 | 0.681 |
| n100_graphconv_knn10_h64_s1 | 0.744 | 0.679 | 0.709 | 0.959 | 0.825 | 0.70 | 0.630 | 0.743 | 0.682 |
| n100_graphconv_knn10_h64_s2 | 0.742 | 0.677 | 0.708 | 0.959 | 0.824 | 0.65 | 0.626 | 0.746 | 0.681 |
| n100_graphconv_knn10_rel_h64_s0 | 0.844 | 0.751 | 0.755 | 0.972 | 0.904 | 0.75 | 0.744 | 0.759 | 0.752 |
| n100_graphconv_knn10_rel_h64_s1 | 0.846 | 0.754 | 0.756 | 0.972 | 0.896 | 0.75 | 0.747 | 0.762 | 0.754 |
| n100_graphconv_knn10_rel_h64_s2 | 0.845 | 0.753 | 0.755 | 0.972 | 0.905 | 0.75 | 0.745 | 0.761 | 0.753 |
| n100_graphconv_knn10_rel_noranks_h64_s0 | 0.841 | 0.749 | 0.753 | 0.970 | 0.892 | 0.75 | 0.728 | 0.770 | 0.748 |
| n100_graphconv_knn10_rel_noranks_h64_s1 | 0.842 | 0.750 | 0.753 | 0.970 | 0.893 | 0.75 | 0.733 | 0.768 | 0.750 |
| n100_graphconv_knn10_rel_noranks_h64_s2 | 0.843 | 0.750 | 0.754 | 0.970 | 0.898 | 0.70 | 0.727 | 0.773 | 0.750 |
| n100_graphconv_knn10_scaled_h64_s0 | 0.741 | 0.675 | 0.707 | 0.958 | 0.801 | 0.70 | 0.630 | 0.732 | 0.677 |
| n100_graphconv_knn10_scaled_h64_s1 | 0.736 | 0.672 | 0.707 | 0.956 | 0.797 | 0.70 | 0.631 | 0.723 | 0.674 |
| n100_graphconv_knn10_scaled_h64_s2 | 0.743 | 0.677 | 0.708 | 0.958 | 0.808 | 0.75 | 0.636 | 0.727 | 0.678 |
