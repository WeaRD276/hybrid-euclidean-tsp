# Tour quality, n = 20 (1000 test instances)

Gap is relative to the LKH reference tour (optimal at this size in practice). λ and the score mode are chosen on the validation split. W/T/L and the Wilcoxon p-value compare each method per instance against the row named in “vs”.

| method | setting | mean gap % [95% CI] | ms / instance | vs | W / T / L | p |
| --- | --- | --- | ---: | --- | --- | ---: |
| greedy edge |  | 12.66 [12.17, 13.19] | 0.14 |  |  |  |
| nearest neighbour |  | 17.15 [16.53, 17.77] | 0.07 | greedy edge | 339 / 21 / 640 | <1e-4 |
| farthest insertion |  | 2.51 [2.32, 2.71] | 0.43 | greedy edge | 896 / 15 / 89 | <1e-4 |
| greedy edge + 2-opt |  | 1.22 [1.09, 1.35] | 0.19 | greedy edge | 966 / 34 / 0 | <1e-4 |
| farthest insertion + 2-opt |  | 1.55 [1.40, 1.69] | 0.07 | greedy edge + 2-opt | 273 / 359 / 368 | <1e-4 |
| greedy + kNN rank (no learning) | raw, λ=1000 | 10.65 [10.22, 11.11] | 0.13 | greedy edge | 447 / 274 / 279 | <1e-4 |
| greedy + kNN rank (no learning) + 2-opt | raw, λ=1000 | 1.08 [0.96, 1.19] | 0.30 | greedy edge + 2-opt | 194 / 653 / 153 | 0.0188 |
| greedy + SoftDist (no learning) | raw, λ=1000 | 9.67 [9.23, 10.11] | 0.15 | greedy edge | 510 / 240 / 250 | <1e-4 |
| greedy + SoftDist (no learning) + 2-opt | raw, λ=1000 | 0.89 [0.79, 0.99] | 0.33 | greedy edge + 2-opt | 212 / 652 / 136 | <1e-4 |
| greedy + n20_graphconv_complete_h64_s0 | raw, λ=5 | 6.56 [6.18, 6.97] | 0.12 | greedy edge | 741 / 56 / 203 | <1e-4 |
| greedy + n20_graphconv_complete_h64_s0 + 2-opt | raw, λ=5 | 0.82 [0.72, 0.92] | 0.25 | greedy edge + 2-opt | 303 / 496 / 201 | <1e-4 |

## Neural runs aggregated over seeds

| configuration | variant | seeds | mean gap % (mean ± std over seeds) |
| --- | --- | ---: | --- |
| graphconv, complete | greedy | 1 | 6.56 ± 0.00 |
| graphconv, complete | + 2-opt | 1 | 0.82 ± 0.00 |

# Edge prediction, n = 20

Computed over undirected pairs; p(u,v) and p(v,u) are averaged. AP = average precision. P@n = share of tour edges among the n top-scoring pairs. R@k = share of each node's two tour neighbours inside its top-k. Length ratio = mean length of the n top pairs ÷ mean tour-edge length (below 1 = biased to short edges). F1 uses the threshold that maximises F1 on validation (neural runs only).

| heatmap | AP | P@n | R@2 | R@5 | length ratio | thr | P | R | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| distance only (n shortest edges) | 0.651 | 0.613 | 0.679 | 0.928 | 0.693 |  |  |  |  |
| kNN rank (no learning) | 0.785 | 0.709 | 0.717 | 0.959 | 0.784 |  |  |  |  |
| SoftDist (no learning) | 0.775 | 0.702 | 0.715 | 0.954 | 0.757 |  |  |  |  |
| n20_graphconv_complete_h64_s0 | 0.784 | 0.710 | 0.730 | 0.971 | 0.865 | 0.80 | 0.653 | 0.779 | 0.710 |
