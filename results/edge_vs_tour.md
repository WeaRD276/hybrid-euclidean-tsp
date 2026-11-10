# Does edge-prediction accuracy predict tour quality?

Source: the committed `results/n_<N>/edges.csv` and `tours.csv` (test split). One point per heatmap: kNN rank, SoftDist and every neural run (each seed is a point). The distance-only heatmap is left out, because greedy on it is plain greedy edge. Gain = share of the classical gap the heatmap removes: gain greedy = 1 − gap(greedy + heatmap) / gap(greedy edge), gain + 2-opt = 1 − gap(greedy + heatmap + 2-opt) / gap(greedy edge + 2-opt). ρ = Spearman rank correlation, p = two-sided p-value, N = number of points. Points per n: n = 10: 11 (9 neural), n = 20: 26 (24 neural), n = 50: 8 (6 neural), n = 100: 5 (3 neural). F1 exists for neural runs only. \* marks N < 10: too few points to read much into the value. With N ≤ 9 p is the exact permutation p-value (with N = 3, even ρ = ±1 gives p = 0.33). Seeds of one configuration are not independent, so every p-value here is optimistic.

## Reading

Only coarsely. Pooled over all sizes every edge metric correlates strongly with the greedy gain (raw ρ from +0.75 for AP to +0.94 for R@5), but that mostly reflects n: GraphConv on the complete graph has a mean AP of 0.90 and removes 78% of the greedy gap at n = 10, against 0.74 and 18% for the kNN-graph model at n = 100. Ranked within each size, the correlation with the greedy gain drops to +0.43 for AP, while R@5 (+0.75) and the length ratio (+0.72) hold up better. Even the within-size link is carried by one split, collapsed against working models, rather than a fine ordering: at n = 20, AP and the greedy gain correlate at ρ = +0.65, p = 0.00037, N = 26 over all heatmaps, but at ρ = +0.17, p = 0.5, N = 18 among the neural runs that did not collapse to edge length; only R@5 keeps a clear link there (ρ = +0.63, p = 0.0048, N = 18). At n = 50 and n = 100 the AP correlation is negative (-0.21 and -0.90), on only 8 and 5 points: kNN rank has the highest AP at both sizes but a smaller greedy gain than every neural run except one collapsed seed at n = 50, and at n = 50 two complete-graph seeds have an AP barely above distance only (0.665 and 0.660 against 0.655) yet the largest greedy gains (34.3% and 26.5%, against 23.8–26.1% for the kNN-graph seeds); their length ratios (0.80 and 0.74 against 0.70) do show that they learned more than edge length. Ranked within each size, every link is weaker after 2-opt (AP +0.40, R@5 +0.59), and among the working neural runs at n = 20 no metric predicts the 2-opt gain (|ρ| ≤ 0.37, p ≥ 0.13). In short, edge metrics mostly separate a model that learned only edge length from one that learned more, but among working models they do not tell which heatmap guides greedy best: the tours have to be evaluated.

## Pooled over n

“raw” correlates the values as they are, which mixes sizes. “ranked within n” first ranks each column inside each n and rescales the ranks to (0, 1), so it asks only whether a heatmap that is better on the metric at its own size also removes more of the gap. The last column does the same for neural runs only.

| metric | gain | raw | ranked within n | ranked within n, neural only |
| --- | --- | --- | --- | --- |
| AP | greedy | +0.75 (p <1e-4, N 50) | +0.43 (p 0.0021, N 50) | +0.55 (p 0.00015, N 42) |
| AP | + 2-opt | +0.77 (p <1e-4, N 50) | +0.40 (p 0.0042, N 50) | +0.51 (p 0.00049, N 42) |
| P@n | greedy | +0.78 (p <1e-4, N 50) | +0.44 (p 0.0016, N 50) | +0.61 (p <1e-4, N 42) |
| P@n | + 2-opt | +0.78 (p <1e-4, N 50) | +0.40 (p 0.0042, N 50) | +0.55 (p 0.00018, N 42) |
| R@2 | greedy | +0.87 (p <1e-4, N 50) | +0.49 (p 0.00036, N 50) | +0.56 (p 0.0001, N 42) |
| R@2 | + 2-opt | +0.84 (p <1e-4, N 50) | +0.40 (p 0.0038, N 50) | +0.48 (p 0.0013, N 42) |
| R@5 | greedy | +0.94 (p <1e-4, N 50) | +0.75 (p <1e-4, N 50) | +0.65 (p <1e-4, N 42) |
| R@5 | + 2-opt | +0.87 (p <1e-4, N 50) | +0.59 (p <1e-4, N 50) | +0.47 (p 0.0015, N 42) |
| length ratio | greedy | +0.87 (p <1e-4, N 50) | +0.72 (p <1e-4, N 50) | +0.60 (p <1e-4, N 42) |
| length ratio | + 2-opt | +0.80 (p <1e-4, N 50) | +0.60 (p <1e-4, N 50) | +0.45 (p 0.0029, N 42) |
| F1 | greedy | +0.88 (p <1e-4, N 42) | +0.62 (p <1e-4, N 42) | +0.62 (p <1e-4, N 42) |
| F1 | + 2-opt | +0.85 (p <1e-4, N 42) | +0.53 (p 0.00028, N 42) | +0.53 (p 0.00028, N 42) |

## Per n

| metric | gain | n = 10 | n = 20 | n = 50 | n = 100 |
| --- | --- | --- | --- | --- | --- |
| AP | greedy | +0.93 (p <1e-4, N 11) | +0.65 (p 0.00037, N 26) | -0.21 (p 0.62, N 8*) | -0.90 (p 0.083, N 5*) |
| AP | + 2-opt | +0.57 (p 0.066, N 11) | +0.70 (p <1e-4, N 26) | -0.21 (p 0.62, N 8*) | -0.70 (p 0.23, N 5*) |
| P@n | greedy | +0.93 (p <1e-4, N 11) | +0.64 (p 0.00048, N 26) | -0.21 (p 0.62, N 8*) | -0.70 (p 0.23, N 5*) |
| P@n | + 2-opt | +0.57 (p 0.066, N 11) | +0.68 (p 0.00012, N 26) | -0.21 (p 0.62, N 8*) | -0.60 (p 0.35, N 5*) |
| R@2 | greedy | +0.95 (p <1e-4, N 11) | +0.75 (p <1e-4, N 26) | -0.24 (p 0.58, N 8*) | -0.90 (p 0.083, N 5*) |
| R@2 | + 2-opt | +0.57 (p 0.066, N 11) | +0.71 (p <1e-4, N 26) | -0.26 (p 0.54, N 8*) | -0.70 (p 0.23, N 5*) |
| R@5 | greedy | +0.91 (p 0.00011, N 11) | +0.88 (p <1e-4, N 26) | +0.14 (p 0.75, N 8*) | +0.60 (p 0.35, N 5*) |
| R@5 | + 2-opt | +0.52 (p 0.1, N 11) | +0.70 (p <1e-4, N 26) | +0.19 (p 0.66, N 8*) | +0.80 (p 0.13, N 5*) |
| length ratio | greedy | +0.94 (p <1e-4, N 11) | +0.80 (p <1e-4, N 26) | +0.24 (p 0.58, N 8*) | +0.60 (p 0.35, N 5*) |
| length ratio | + 2-opt | +0.55 (p 0.077, N 11) | +0.67 (p 0.00016, N 26) | +0.26 (p 0.54, N 8*) | +0.80 (p 0.13, N 5*) |
| F1 | greedy | +0.92 (p 0.0013, N 9*) | +0.64 (p 0.00071, N 24) | +0.14 (p 0.8, N 6*) | +0.50 (p 1, N 3*) |
| F1 | + 2-opt | +0.23 (p 0.55, N 9*) | +0.68 (p 0.00027, N 24) | +0.14 (p 0.8, N 6*) | +1.00 (p 0.33, N 3*) |

## Robustness at n = 20

n = 20 is the only size with enough runs to drop some. “working” leaves out the six runs whose heatmap collapsed to edge length (“gat, complete” and “graphconv, complete, 500 train”; FINDINGS 1 and 5).

| metric | gain | all heatmaps | neural runs | working neural runs |
| --- | --- | --- | --- | --- |
| AP | greedy | +0.65 (p 0.00037, N 26) | +0.64 (p 0.00069, N 24) | +0.17 (p 0.5, N 18) |
| AP | + 2-opt | +0.70 (p <1e-4, N 26) | +0.71 (p <1e-4, N 24) | +0.37 (p 0.13, N 18) |
| P@n | greedy | +0.64 (p 0.00048, N 26) | +0.62 (p 0.0011, N 24) | +0.17 (p 0.5, N 18) |
| P@n | + 2-opt | +0.68 (p 0.00012, N 26) | +0.69 (p 0.00019, N 24) | +0.28 (p 0.27, N 18) |
| R@2 | greedy | +0.75 (p <1e-4, N 26) | +0.68 (p 0.00026, N 24) | +0.25 (p 0.31, N 18) |
| R@2 | + 2-opt | +0.71 (p <1e-4, N 26) | +0.68 (p 0.00028, N 24) | +0.26 (p 0.3, N 18) |
| R@5 | greedy | +0.88 (p <1e-4, N 26) | +0.85 (p <1e-4, N 24) | +0.63 (p 0.0048, N 18) |
| R@5 | + 2-opt | +0.70 (p <1e-4, N 26) | +0.65 (p 0.00053, N 24) | +0.23 (p 0.35, N 18) |
| length ratio | greedy | +0.80 (p <1e-4, N 26) | +0.74 (p <1e-4, N 24) | +0.40 (p 0.1, N 18) |
| length ratio | + 2-opt | +0.67 (p 0.00016, N 26) | +0.63 (p 0.0011, N 24) | +0.16 (p 0.54, N 18) |
| F1 | greedy | +0.64 (p 0.00071, N 24) | +0.64 (p 0.00071, N 24) | +0.17 (p 0.5, N 18) |
| F1 | + 2-opt | +0.68 (p 0.00027, N 24) | +0.68 (p 0.00027, N 24) | +0.28 (p 0.26, N 18) |

## Heatmaps (mean over seeds)

Per-run values are in `edge_vs_tour.csv`.

| n | heatmap | points | AP | R@5 | length ratio | F1 | gain greedy % | gain + 2-opt % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | kNN rank | 1 | 0.783 | 0.966 | 0.777 |  | 12.4 | 21.9 |
| 10 | SoftDist | 1 | 0.783 | 0.964 | 0.753 |  | 30.7 | 32.6 |
| 10 | gat, complete | 3 | 0.744 | 0.965 | 0.788 | 0.680 | 42.8 | 23.2 |
| 10 | graphconv, complete | 3 | 0.904 | 0.995 | 0.939 | 0.816 | 78.4 | 38.0 |
| 10 | graphconv, kNN k=5 | 3 | 0.877 | 0.981 | 0.909 | 0.793 | 74.1 | 49.4 |
| 20 | kNN rank | 1 | 0.785 | 0.959 | 0.784 |  | 15.9 | 11.7 |
| 20 | SoftDist | 1 | 0.775 | 0.954 | 0.757 |  | 23.7 | 27.0 |
| 20 | gat, complete | 3 | 0.655 | 0.928 | 0.694 | 0.611 | 2.4 | -2.0 |
| 20 | gat, kNN k=10 | 3 | 0.760 | 0.965 | 0.818 | 0.692 | 38.4 | 21.9 |
| 20 | gatv2e, complete | 3 | 0.808 | 0.977 | 0.891 | 0.734 | 48.4 | 27.1 |
| 20 | graphconv, complete | 3 | 0.783 | 0.970 | 0.847 | 0.709 | 47.2 | 33.8 |
| 20 | graphconv, complete, 500 train, 600 epochs | 3 | 0.769 | 0.968 | 0.854 | 0.700 | 45.2 | 31.8 |
| 20 | graphconv, complete, 500 train | 3 | 0.653 | 0.928 | 0.693 | 0.607 | 0.2 | -0.1 |
| 20 | graphconv, kNN k=10 | 3 | 0.810 | 0.975 | 0.878 | 0.728 | 46.1 | 36.0 |
| 20 | graphconv, kNN k=5 | 3 | 0.822 | 0.969 | 0.874 | 0.741 | 42.0 | 33.8 |
| 50 | kNN rank | 1 | 0.790 | 0.956 | 0.801 |  | 12.6 | 11.9 |
| 50 | SoftDist | 1 | 0.770 | 0.953 | 0.781 |  | 17.2 | 19.0 |
| 50 | graphconv, complete | 3 | 0.660 | 0.939 | 0.746 | 0.622 | 20.5 | 16.3 |
| 50 | graphconv, kNN k=10 | 3 | 0.760 | 0.960 | 0.844 | 0.691 | 25.3 | 20.8 |
| 100 | kNN rank | 1 | 0.797 | 0.958 | 0.812 |  | 10.6 | 10.0 |
| 100 | SoftDist | 1 | 0.774 | 0.956 | 0.790 |  | 11.2 | 15.3 |
| 100 | graphconv, kNN k=10 | 3 | 0.743 | 0.959 | 0.824 | 0.682 | 17.8 | 18.2 |
