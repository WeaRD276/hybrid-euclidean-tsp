# Tour quality, n = 20 (1000 test instances)

Gap is relative to the LKH reference tour (optimal at this size in practice). λ and the score mode are chosen on the validation split. W/T/L and the Wilcoxon p-value compare each method per instance against the row named in “vs”.

| method | setting | mean gap % [95% CI] | ms / instance | vs | W / T / L | p |
| --- | --- | --- | ---: | --- | --- | ---: |
| greedy edge |  | 12.66 [12.17, 13.19] | 0.10 |  |  |  |
| nearest neighbour |  | 17.15 [16.53, 17.77] | 0.04 | greedy edge | 339 / 21 / 640 | <1e-4 |
| farthest insertion |  | 2.51 [2.32, 2.71] | 0.35 | greedy edge | 896 / 15 / 89 | <1e-4 |
| greedy edge + 2-opt |  | 1.22 [1.09, 1.35] | 0.17 | greedy edge | 966 / 34 / 0 | <1e-4 |
| farthest insertion + 2-opt |  | 1.55 [1.40, 1.69] | 0.06 | greedy edge + 2-opt | 273 / 359 / 368 | <1e-4 |
| greedy + kNN rank (no learning) | raw, λ=1000 | 10.65 [10.22, 11.11] | 0.10 | greedy edge | 447 / 274 / 279 | <1e-4 |
| greedy + kNN rank (no learning) + 2-opt | raw, λ=1000 | 1.08 [0.96, 1.19] | 0.23 | greedy edge + 2-opt | 194 / 653 / 153 | 0.0188 |
| greedy + SoftDist (no learning) | raw, λ=1000 | 9.67 [9.23, 10.11] | 0.15 | greedy edge | 510 / 240 / 250 | <1e-4 |
| greedy + SoftDist (no learning) + 2-opt | raw, λ=1000 | 0.89 [0.79, 0.99] | 0.30 | greedy edge + 2-opt | 212 / 652 / 136 | <1e-4 |
| greedy + n20_gine_knn10_h64_s0 | raw, λ=5 | 7.23 [6.80, 7.64] | 0.11 | greedy edge | 697 / 21 / 282 | <1e-4 |
| greedy + n20_gine_knn10_h64_s0 + 2-opt | raw, λ=5 | 0.93 [0.83, 1.03] | 0.24 | greedy edge + 2-opt | 313 / 448 / 239 | 0.0001 |
| greedy + n20_gine_knn10_h64_s1 | raw, λ=1.5 | 6.93 [6.52, 7.35] | 0.09 | greedy edge | 710 / 25 / 265 | <1e-4 |
| greedy + n20_gine_knn10_h64_s1 + 2-opt | raw, λ=1.5 | 1.07 [0.95, 1.18] | 0.18 | greedy edge + 2-opt | 306 / 439 / 255 | 0.0295 |
| greedy + n20_gine_knn10_h64_s2 | norm, λ=16 | 7.75 [7.36, 8.21] | 0.12 | greedy edge | 682 / 34 / 284 | <1e-4 |
| greedy + n20_gine_knn10_h64_s2 + 2-opt | norm, λ=16 | 1.04 [0.93, 1.16] | 0.21 | greedy edge + 2-opt | 299 / 449 / 252 | 0.0082 |
| greedy + n20_gine_knn10_inv_h64_s0 | norm, λ=16 | 7.07 [6.67, 7.50] | 0.11 | greedy edge | 702 / 58 / 240 | <1e-4 |
| greedy + n20_gine_knn10_inv_h64_s0 + 2-opt | norm, λ=16 | 0.60 [0.53, 0.67] | 0.19 | greedy edge + 2-opt | 310 / 536 / 154 | <1e-4 |
| greedy + n20_gine_knn10_inv_h64_s1 | norm, λ=32 | 7.85 [7.43, 8.28] | 0.11 | greedy edge | 664 / 74 / 262 | <1e-4 |
| greedy + n20_gine_knn10_inv_h64_s1 + 2-opt | norm, λ=32 | 0.70 [0.61, 0.79] | 0.22 | greedy edge + 2-opt | 318 / 519 / 163 | <1e-4 |
| greedy + n20_gine_knn10_inv_h64_s2 | raw, λ=10 | 6.75 [6.34, 7.18] | 0.14 | greedy edge | 720 / 56 / 224 | <1e-4 |
| greedy + n20_gine_knn10_inv_h64_s2 + 2-opt | raw, λ=10 | 0.71 [0.62, 0.80] | 0.23 | greedy edge + 2-opt | 312 / 504 / 184 | <1e-4 |
| greedy + n20_gine_knn10_rel_h64_s0 | norm, λ=16 | 6.14 [5.76, 6.54] | 0.10 | greedy edge | 751 / 40 / 209 | <1e-4 |
| greedy + n20_gine_knn10_rel_h64_s0 + 2-opt | norm, λ=16 | 0.79 [0.69, 0.89] | 0.18 | greedy edge + 2-opt | 323 / 496 / 181 | <1e-4 |
| greedy + n20_gine_knn10_rel_h64_s1 | raw, λ=1.5 | 6.58 [6.17, 7.00] | 0.09 | greedy edge | 725 / 56 / 219 | <1e-4 |
| greedy + n20_gine_knn10_rel_h64_s1 + 2-opt | raw, λ=1.5 | 0.69 [0.61, 0.77] | 0.19 | greedy edge + 2-opt | 298 / 541 / 161 | <1e-4 |
| greedy + n20_gine_knn10_rel_h64_s2 | raw, λ=2 | 6.18 [5.82, 6.56] | 0.10 | greedy edge | 750 / 43 / 207 | <1e-4 |
| greedy + n20_gine_knn10_rel_h64_s2 + 2-opt | raw, λ=2 | 0.74 [0.66, 0.84] | 0.19 | greedy edge + 2-opt | 311 / 502 / 187 | <1e-4 |
| greedy + n20_gine_knn10_rel_noranks_h64_s0 | raw, λ=2 | 5.94 [5.57, 6.33] | 0.09 | greedy edge | 764 / 26 / 210 | <1e-4 |
| greedy + n20_gine_knn10_rel_noranks_h64_s0 + 2-opt | raw, λ=2 | 0.84 [0.74, 0.94] | 0.17 | greedy edge + 2-opt | 329 / 451 / 220 | <1e-4 |
| greedy + n20_gine_knn10_rel_noranks_h64_s1 | raw, λ=2 | 6.24 [5.85, 6.65] | 0.09 | greedy edge | 746 / 32 / 222 | <1e-4 |
| greedy + n20_gine_knn10_rel_noranks_h64_s1 + 2-opt | raw, λ=2 | 0.81 [0.71, 0.91] | 0.18 | greedy edge + 2-opt | 299 / 494 / 207 | <1e-4 |
| greedy + n20_gine_knn10_rel_noranks_h64_s2 | norm, λ=8 | 6.76 [6.35, 7.17] | 0.12 | greedy edge | 741 / 46 / 213 | <1e-4 |
| greedy + n20_gine_knn10_rel_noranks_h64_s2 + 2-opt | norm, λ=8 | 0.79 [0.70, 0.89] | 0.21 | greedy edge + 2-opt | 305 / 500 / 195 | <1e-4 |
| greedy + n20_gine_knn10_scaled_h64_s0 | raw, λ=2 | 6.35 [5.97, 6.77] | 0.09 | greedy edge | 747 / 27 / 226 | <1e-4 |
| greedy + n20_gine_knn10_scaled_h64_s0 + 2-opt | raw, λ=2 | 0.90 [0.79, 1.01] | 0.19 | greedy edge + 2-opt | 312 / 461 / 227 | <1e-4 |
| greedy + n20_gine_knn10_scaled_h64_s1 | raw, λ=1.5 | 6.37 [5.98, 6.79] | 0.11 | greedy edge | 731 / 34 / 235 | <1e-4 |
| greedy + n20_gine_knn10_scaled_h64_s1 + 2-opt | raw, λ=1.5 | 0.77 [0.68, 0.86] | 0.19 | greedy edge + 2-opt | 317 / 488 / 195 | <1e-4 |
| greedy + n20_gine_knn10_scaled_h64_s2 | norm, λ=16 | 6.72 [6.30, 7.14] | 0.10 | greedy edge | 738 / 29 / 233 | <1e-4 |
| greedy + n20_gine_knn10_scaled_h64_s2 + 2-opt | norm, λ=16 | 0.88 [0.77, 0.99] | 0.19 | greedy edge + 2-opt | 316 / 473 / 211 | <1e-4 |
| greedy + n20_graphconv_knn10_h64_s0 | raw, λ=10 | 6.66 [6.29, 7.05] | 0.10 | greedy edge | 751 / 24 / 225 | <1e-4 |
| greedy + n20_graphconv_knn10_h64_s0 + 2-opt | raw, λ=10 | 0.76 [0.67, 0.84] | 0.20 | greedy edge + 2-opt | 307 / 490 / 203 | <1e-4 |
| greedy + n20_graphconv_knn10_h64_s1 | raw, λ=10 | 6.95 [6.56, 7.37] | 0.10 | greedy edge | 743 / 17 / 240 | <1e-4 |
| greedy + n20_graphconv_knn10_h64_s1 + 2-opt | raw, λ=10 | 0.82 [0.71, 0.92] | 0.21 | greedy edge + 2-opt | 307 / 488 / 205 | <1e-4 |
| greedy + n20_graphconv_knn10_h64_s2 | norm, λ=8 | 6.85 [6.48, 7.24] | 0.12 | greedy edge | 719 / 58 / 223 | <1e-4 |
| greedy + n20_graphconv_knn10_h64_s2 + 2-opt | norm, λ=8 | 0.78 [0.69, 0.87] | 0.22 | greedy edge + 2-opt | 286 / 520 / 194 | <1e-4 |
| greedy + n20_graphconv_knn10_inv_h64_s0 | norm, λ=32 | 9.70 [9.23, 10.16] | 0.12 | greedy edge | 555 / 116 / 329 | <1e-4 |
| greedy + n20_graphconv_knn10_inv_h64_s0 + 2-opt | norm, λ=32 | 0.85 [0.76, 0.95] | 0.24 | greedy edge + 2-opt | 261 / 562 / 177 | <1e-4 |
| greedy + n20_graphconv_knn10_inv_h64_s1 | norm, λ=128 | 9.44 [9.01, 9.89] | 0.11 | greedy edge | 586 / 99 / 315 | <1e-4 |
| greedy + n20_graphconv_knn10_inv_h64_s1 + 2-opt | norm, λ=128 | 0.83 [0.74, 0.93] | 0.21 | greedy edge + 2-opt | 265 / 558 / 177 | <1e-4 |
| greedy + n20_graphconv_knn10_inv_h64_s2 | norm, λ=16 | 9.31 [8.86, 9.75] | 0.12 | greedy edge | 584 / 122 / 294 | <1e-4 |
| greedy + n20_graphconv_knn10_inv_h64_s2 + 2-opt | norm, λ=16 | 0.84 [0.75, 0.94] | 0.23 | greedy edge + 2-opt | 256 / 576 / 168 | <1e-4 |
| greedy + n20_graphconv_knn10_rel_h64_s0 | norm, λ=8 | 9.43 [8.99, 9.88] | 0.11 | greedy edge | 545 / 185 / 270 | <1e-4 |
| greedy + n20_graphconv_knn10_rel_h64_s0 + 2-opt | norm, λ=8 | 0.86 [0.76, 0.95] | 0.22 | greedy edge + 2-opt | 246 / 610 / 144 | <1e-4 |
| greedy + n20_graphconv_knn10_rel_h64_s1 | raw, λ=1000 | 9.14 [8.68, 9.59] | 0.10 | greedy edge | 608 / 82 / 310 | <1e-4 |
| greedy + n20_graphconv_knn10_rel_h64_s1 + 2-opt | raw, λ=1000 | 0.86 [0.76, 0.95] | 0.21 | greedy edge + 2-opt | 260 / 543 / 197 | <1e-4 |
| greedy + n20_graphconv_knn10_rel_h64_s2 | norm, λ=16 | 9.40 [8.96, 9.85] | 0.11 | greedy edge | 567 / 114 / 319 | <1e-4 |
| greedy + n20_graphconv_knn10_rel_h64_s2 + 2-opt | norm, λ=16 | 0.81 [0.72, 0.91] | 0.22 | greedy edge + 2-opt | 258 / 571 / 171 | <1e-4 |
| greedy + n20_graphconv_knn10_rel_noranks_h64_s0 | norm, λ=128 | 9.55 [9.10, 10.04] | 0.12 | greedy edge | 589 / 85 / 326 | <1e-4 |
| greedy + n20_graphconv_knn10_rel_noranks_h64_s0 + 2-opt | norm, λ=128 | 0.93 [0.83, 1.04] | 0.23 | greedy edge + 2-opt | 271 / 534 / 195 | 0.0001 |
| greedy + n20_graphconv_knn10_rel_noranks_h64_s1 | norm, λ=32 | 9.45 [8.99, 9.90] | 0.13 | greedy edge | 583 / 96 / 321 | <1e-4 |
| greedy + n20_graphconv_knn10_rel_noranks_h64_s1 + 2-opt | norm, λ=32 | 0.86 [0.77, 0.96] | 0.24 | greedy edge + 2-opt | 272 / 552 / 176 | <1e-4 |
| greedy + n20_graphconv_knn10_rel_noranks_h64_s2 | norm, λ=16 | 9.10 [8.63, 9.55] | 0.11 | greedy edge | 599 / 106 / 295 | <1e-4 |
| greedy + n20_graphconv_knn10_rel_noranks_h64_s2 + 2-opt | norm, λ=16 | 0.89 [0.79, 0.99] | 0.22 | greedy edge + 2-opt | 264 / 562 / 174 | <1e-4 |
| greedy + n20_graphconv_knn10_scaled_h64_s0 | raw, λ=2 | 7.04 [6.67, 7.43] | 0.10 | greedy edge | 722 / 32 / 246 | <1e-4 |
| greedy + n20_graphconv_knn10_scaled_h64_s0 + 2-opt | raw, λ=2 | 0.91 [0.81, 1.01] | 0.20 | greedy edge + 2-opt | 289 / 496 / 215 | <1e-4 |
| greedy + n20_graphconv_knn10_scaled_h64_s1 | norm, λ=32 | 6.85 [6.49, 7.24] | 0.11 | greedy edge | 735 / 26 / 239 | <1e-4 |
| greedy + n20_graphconv_knn10_scaled_h64_s1 + 2-opt | norm, λ=32 | 0.89 [0.78, 0.99] | 0.20 | greedy edge + 2-opt | 290 / 491 / 219 | <1e-4 |
| greedy + n20_graphconv_knn10_scaled_h64_s2 | raw, λ=5 | 6.37 [6.00, 6.77] | 0.09 | greedy edge | 748 / 28 / 224 | <1e-4 |
| greedy + n20_graphconv_knn10_scaled_h64_s2 + 2-opt | raw, λ=5 | 0.81 [0.72, 0.90] | 0.19 | greedy edge + 2-opt | 293 / 507 / 200 | <1e-4 |

## Neural runs aggregated over seeds

| configuration | variant | seeds | mean gap % (mean ± std over seeds) |
| --- | --- | ---: | --- |
| gine, kNN k=10 | greedy | 3 | 7.30 ± 0.34 |
| gine, kNN k=10 | + 2-opt | 3 | 1.01 ± 0.06 |
| gine, kNN k=10, inv features | greedy | 3 | 7.22 ± 0.46 |
| gine, kNN k=10, inv features | + 2-opt | 3 | 0.67 ± 0.05 |
| gine, kNN k=10, rel features | greedy | 3 | 6.30 ± 0.20 |
| gine, kNN k=10, rel features | + 2-opt | 3 | 0.74 ± 0.04 |
| gine, kNN k=10, rel_noranks features | greedy | 3 | 6.31 ± 0.34 |
| gine, kNN k=10, rel_noranks features | + 2-opt | 3 | 0.81 ± 0.02 |
| gine, kNN k=10, scaled features | greedy | 3 | 6.48 ± 0.17 |
| gine, kNN k=10, scaled features | + 2-opt | 3 | 0.85 ± 0.06 |
| graphconv, kNN k=10 | greedy | 3 | 6.82 ± 0.12 |
| graphconv, kNN k=10 | + 2-opt | 3 | 0.78 ± 0.03 |
| graphconv, kNN k=10, inv features | greedy | 3 | 9.48 ± 0.16 |
| graphconv, kNN k=10, inv features | + 2-opt | 3 | 0.84 ± 0.01 |
| graphconv, kNN k=10, rel features | greedy | 3 | 9.32 ± 0.13 |
| graphconv, kNN k=10, rel features | + 2-opt | 3 | 0.84 ± 0.02 |
| graphconv, kNN k=10, rel_noranks features | greedy | 3 | 9.37 ± 0.20 |
| graphconv, kNN k=10, rel_noranks features | + 2-opt | 3 | 0.89 ± 0.03 |
| graphconv, kNN k=10, scaled features | greedy | 3 | 6.75 ± 0.28 |
| graphconv, kNN k=10, scaled features | + 2-opt | 3 | 0.87 ± 0.04 |

# Edge prediction, n = 20

Computed over undirected pairs; p(u,v) and p(v,u) are averaged. AP = average precision. P@n = share of tour edges among the n top-scoring pairs. R@k = share of each node's two tour neighbours inside its top-k. Length ratio = mean length of the n top pairs ÷ mean tour-edge length (below 1 = biased to short edges). F1 uses the threshold that maximises F1 on validation (neural runs only).

| heatmap | AP | P@n | R@2 | R@5 | length ratio | thr | P | R | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| distance only (n shortest edges) | 0.651 | 0.613 | 0.679 | 0.928 | 0.693 |  |  |  |  |
| kNN rank (no learning) | 0.785 | 0.709 | 0.717 | 0.959 | 0.784 |  |  |  |  |
| SoftDist (no learning) | 0.775 | 0.702 | 0.715 | 0.954 | 0.757 |  |  |  |  |
| n20_gine_knn10_h64_s0 | 0.874 | 0.785 | 0.797 | 0.983 | 0.929 | 0.80 | 0.789 | 0.783 | 0.786 |
| n20_gine_knn10_h64_s1 | 0.868 | 0.778 | 0.789 | 0.980 | 0.946 | 0.75 | 0.763 | 0.797 | 0.780 |
| n20_gine_knn10_h64_s2 | 0.874 | 0.787 | 0.795 | 0.981 | 0.934 | 0.75 | 0.756 | 0.821 | 0.787 |
| n20_gine_knn10_inv_h64_s0 | 0.894 | 0.798 | 0.804 | 0.985 | 0.943 | 0.75 | 0.775 | 0.823 | 0.798 |
| n20_gine_knn10_inv_h64_s1 | 0.880 | 0.786 | 0.792 | 0.984 | 0.931 | 0.75 | 0.766 | 0.810 | 0.787 |
| n20_gine_knn10_inv_h64_s2 | 0.890 | 0.796 | 0.801 | 0.985 | 0.924 | 0.80 | 0.786 | 0.810 | 0.797 |
| n20_gine_knn10_rel_h64_s0 | 0.909 | 0.822 | 0.830 | 0.987 | 0.968 | 0.80 | 0.815 | 0.827 | 0.821 |
| n20_gine_knn10_rel_h64_s1 | 0.909 | 0.822 | 0.829 | 0.987 | 0.946 | 0.80 | 0.824 | 0.824 | 0.824 |
| n20_gine_knn10_rel_h64_s2 | 0.909 | 0.820 | 0.828 | 0.987 | 0.955 | 0.80 | 0.826 | 0.817 | 0.821 |
| n20_gine_knn10_rel_noranks_h64_s0 | 0.894 | 0.806 | 0.818 | 0.986 | 0.968 | 0.85 | 0.801 | 0.812 | 0.806 |
| n20_gine_knn10_rel_noranks_h64_s1 | 0.894 | 0.806 | 0.818 | 0.987 | 0.935 | 0.75 | 0.795 | 0.817 | 0.806 |
| n20_gine_knn10_rel_noranks_h64_s2 | 0.889 | 0.801 | 0.812 | 0.985 | 0.908 | 0.75 | 0.799 | 0.801 | 0.800 |
| n20_gine_knn10_scaled_h64_s0 | 0.890 | 0.802 | 0.814 | 0.985 | 0.934 | 0.80 | 0.798 | 0.809 | 0.803 |
| n20_gine_knn10_scaled_h64_s1 | 0.892 | 0.803 | 0.813 | 0.985 | 0.949 | 0.80 | 0.781 | 0.827 | 0.803 |
| n20_gine_knn10_scaled_h64_s2 | 0.889 | 0.799 | 0.810 | 0.985 | 0.948 | 0.80 | 0.777 | 0.829 | 0.802 |
| n20_graphconv_knn10_h64_s0 | 0.813 | 0.730 | 0.745 | 0.976 | 0.879 | 0.70 | 0.694 | 0.775 | 0.732 |
| n20_graphconv_knn10_h64_s1 | 0.807 | 0.725 | 0.739 | 0.974 | 0.871 | 0.70 | 0.670 | 0.791 | 0.725 |
| n20_graphconv_knn10_h64_s2 | 0.811 | 0.728 | 0.744 | 0.975 | 0.883 | 0.70 | 0.694 | 0.763 | 0.727 |
| n20_graphconv_knn10_inv_h64_s0 | 0.839 | 0.748 | 0.751 | 0.972 | 0.896 | 0.70 | 0.718 | 0.779 | 0.747 |
| n20_graphconv_knn10_inv_h64_s1 | 0.839 | 0.747 | 0.752 | 0.973 | 0.903 | 0.75 | 0.744 | 0.750 | 0.747 |
| n20_graphconv_knn10_inv_h64_s2 | 0.842 | 0.749 | 0.754 | 0.973 | 0.906 | 0.70 | 0.712 | 0.788 | 0.748 |
| n20_graphconv_knn10_rel_h64_s0 | 0.838 | 0.746 | 0.752 | 0.972 | 0.911 | 0.75 | 0.732 | 0.762 | 0.746 |
| n20_graphconv_knn10_rel_h64_s1 | 0.843 | 0.750 | 0.755 | 0.972 | 0.900 | 0.75 | 0.737 | 0.765 | 0.751 |
| n20_graphconv_knn10_rel_h64_s2 | 0.843 | 0.750 | 0.755 | 0.973 | 0.907 | 0.75 | 0.740 | 0.760 | 0.750 |
| n20_graphconv_knn10_rel_noranks_h64_s0 | 0.834 | 0.739 | 0.744 | 0.970 | 0.867 | 0.75 | 0.718 | 0.763 | 0.739 |
| n20_graphconv_knn10_rel_noranks_h64_s1 | 0.838 | 0.743 | 0.749 | 0.970 | 0.888 | 0.75 | 0.720 | 0.768 | 0.743 |
| n20_graphconv_knn10_rel_noranks_h64_s2 | 0.839 | 0.746 | 0.751 | 0.970 | 0.903 | 0.70 | 0.721 | 0.772 | 0.746 |
| n20_graphconv_knn10_scaled_h64_s0 | 0.800 | 0.720 | 0.735 | 0.974 | 0.883 | 0.70 | 0.666 | 0.789 | 0.722 |
| n20_graphconv_knn10_scaled_h64_s1 | 0.813 | 0.729 | 0.741 | 0.976 | 0.872 | 0.75 | 0.698 | 0.765 | 0.730 |
| n20_graphconv_knn10_scaled_h64_s2 | 0.803 | 0.726 | 0.737 | 0.974 | 0.871 | 0.70 | 0.676 | 0.783 | 0.726 |
