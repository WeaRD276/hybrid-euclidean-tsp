# First findings (n = 10 and n = 20)

Setup: uniform points in the unit square, LKH reference tours, 10,000 train / 1,000 val /
1,000 test instances per size, EdgeGNN (GraphConv) and GAT with hidden size 64, 30 epochs,
3 seeds per configuration. λ and the score mode are chosen on validation. Full tables are in
`n_10/results.md` and `n_20/results.md`. Gaps are mean % over LKH with 95% bootstrap CIs.

## 1. The n = 20 failure in the coursework was undertraining

| n = 20, GraphConv, complete graph | test AP | greedy + p gap % |
| --- | ---: | ---: |
| distance only ("n shortest edges"), plain greedy | 0.651 | 12.66 |
| 500 train graphs, 30 epochs (about the coursework budget) | 0.653 | 12.63 ± 0.02 |
| same 500 graphs, 600 epochs | 0.769 | 6.94 ± 0.11 |
| 10,000 train graphs, 30 epochs | 0.783 | 6.68 ± 0.27 |

With the coursework's budget the model learns only edge length: its AP and its
"length ratio" (0.693) equal the distance-only heatmap, so validation tunes λ to 0 and the
hybrid becomes plain greedy. The same 500 graphs trained 20× longer recover almost all of the
gain, so the cause is the number of optimisation steps, not the data or the architecture.

## 2. With enough training, neural guidance roughly halves the greedy gap

| method | n = 10 gap % | n = 20 gap % |
| --- | ---: | ---: |
| greedy edge | 8.06 | 12.66 |
| greedy + kNN rank heatmap (no learning) | 7.06 | 10.65 |
| greedy + SoftDist heatmap (no learning) | 5.59 | 9.67 |
| **greedy + GraphConv heatmap** (3 seeds) | **1.74 ± 0.10** | **6.68 ± 0.27** |
| farthest insertion | 0.67 | 2.51 |

The learned heatmap beats both non-learned heatmaps, so the model learns more than
"prefer near neighbours". It does **not** beat farthest insertion, which is a much stronger
baseline than greedy edge. The thesis has to compare against it.

## 3. After 2-opt, the neural hybrid has the lowest mean gap, but not significantly below SoftDist

| method | n = 10 gap % | n = 20 gap % |
| --- | ---: | ---: |
| greedy edge + 2-opt | 0.28 | 1.22 |
| farthest insertion + 2-opt | 0.35 | 1.55 |
| greedy + SoftDist + 2-opt | 0.19 | 0.89 |
| **greedy + GraphConv heatmap + 2-opt** | **0.17 ± 0.00** | **0.81 ± 0.05** |

At n = 20, each of the nine GraphConv runs beats greedy + 2-opt per instance: 286 to 323 wins
against 178 to 218 losses out of 1,000, Wilcoxon p < 1e-4 for every run. Against
SoftDist + 2-opt, however, the difference is not significant at any size (finding 10).

## 4. A kNN graph improves edge metrics but not tours (H1)

| n = 20, GraphConv | AP | F1 | greedy gap % | + 2-opt gap % |
| --- | ---: | ---: | ---: | ---: |
| complete graph | 0.78 | 0.71 | 6.68 | 0.81 |
| kNN, k = 10 | 0.81 | 0.73 | 6.82 | 0.78 |
| kNN, k = 5 | 0.82 | 0.74 | 7.35 | 0.81 |

Better edge classification did not give better tours. This is the first data point for RQ3.
It also means the complete-graph sum aggregation was not the main cause of the coursework
failure (finding 1 was).

## 5. GAT without edge features collapses to edge length; edge features or a kNN graph fix it

| n = 20, 3 seeds | AP | greedy gap % | + 2-opt gap % | train time |
| --- | ---: | ---: | ---: | ---: |
| distance only | 0.651 | 12.66 | 1.22 | |
| GAT, complete graph (coursework model) | 0.655 | 12.36 ± 0.08 | 1.25 ± 0.02 | ~16 min |
| GAT, kNN k = 10 | 0.76 | 7.79 ± 0.15 | 0.96 ± 0.04 | ~9 min |
| GATv2 with edge features in attention, complete | 0.81 | 6.54 ± 0.60 | 0.89 ± 0.09 | ~29 min |
| GraphConv, complete (for reference) | 0.78 | 6.68 ± 0.27 | 0.81 ± 0.05 | ~6 min |

On the complete graph, plain GAT reproduces the coursework's "biased toward short edges"
behaviour in all three seeds: its AP and length ratio (0.694) equal distance only. Its
attention sees only node embeddings built from raw coordinates, so it cannot tell near
nodes from far ones. Giving attention the edge features (GATv2, `edge_dim`) or restricting
it to the 10 nearest neighbours both remove the collapse. GATv2 then reaches the best AP so
far at n = 20, but its tours are no better than GraphConv's and it trains five times slower.
A longer plain-GAT run (100 epochs) was started and stopped for time, so "more training"
is not ruled out as a fix.

Within GATv2 the seed with the highest AP (0.818) gives the worst greedy gap (7.38%), and
the one with the lowest AP (0.795) gives the best (6.07%), another case for finding 9.

## 6. The best fusion is close to "rank by p"

On validation, ranking edges purely by p (the largest λ, where distance only breaks ties) is
the best setting for the complete-graph GraphConv runs at n = 20, and within 0.3 points of the
tuned λ for every other run at every size. The weighted sum d − λ·p adds little over ranking by p, which
matters for the hybridization study (WP5). The best raw and normalised score modes are within
0.4 points of each other on every heatmap at every size (median 0.03), so the scale mismatch between d and p was not a
problem at these sizes.

# Scaling to n = 50 and n = 100

Same setup (10,000 / 1,000 / 1,000 instances, 30 epochs, 3 seeds). At n = 50 GraphConv is
trained on the complete graph and on a kNN graph with k = 10; at n = 100 only on kNN (k = 10),
because the complete graph has 9,900 directed edges per instance. Tables: `n_50/results.md`,
`n_100/results.md`.

## 7. The neural gain shrinks with n, and so does its lead over non-learned heatmaps

Mean test gap % over LKH. "GraphConv" is the better graph type at each size
(complete at n ≤ 20, kNN k = 10 at n ≥ 50), mean of 3 seeds.

| method | n = 10 | n = 20 | n = 50 | n = 100 |
| --- | ---: | ---: | ---: | ---: |
| greedy edge | 8.06 | 12.66 | 17.02 | 18.03 |
| greedy + SoftDist (no learning) | 5.59 | 9.67 | 14.09 | 16.01 |
| greedy + GraphConv | 1.74 | 6.68 | 12.72 | 14.83 |
| farthest insertion | 0.67 | 2.51 | 5.76 | 7.50 |
| greedy edge + 2-opt | 0.28 | 1.22 | 2.92 | 3.53 |
| greedy + SoftDist + 2-opt | 0.19 | 0.89 | 2.37 | 2.99 |
| greedy + GraphConv + 2-opt | 0.17 | 0.81 | 2.31 | 2.88 |

Share of the greedy gap removed by the heatmap:

| heatmap | n = 10 | n = 20 | n = 50 | n = 100 |
| --- | ---: | ---: | ---: | ---: |
| SoftDist | 31% | 24% | 17% | 11% |
| GraphConv | 78% | 47% | 25% | 18% |

This is the curve the thesis has to explain. The neural heatmap still helps greedy at n = 100
(about 620 wins against 380 losses per 1,000 instances after 2-opt, p < 1e-4 against
greedy + 2-opt), but its margin over SoftDist + 2-opt is only about 0.1 points from n = 20 on,
and finding 10 shows it is not significant. Finding 17 looks at where this gap sits.

## 8. At n = 50 the complete-graph model is unstable: its AP collapses in every seed, its tours in one (H1)

| n = 50, GraphConv | AP | greedy gap % | + 2-opt gap % | train time |
| --- | ---: | ---: | ---: | ---: |
| distance only | 0.655 | 17.02 | 2.92 | |
| complete graph | 0.66 | 13.53 ± 2.44 | 2.45 ± 0.29 | ~33 min |
| kNN, k = 10 | 0.76 | 12.72 ± 0.18 | 2.31 ± 0.03 | ~6 min |

With the same budget, all three complete-graph seeds have an AP barely above distance only
(0.656, 0.665 and 0.660 against 0.655), so on edge metrics the model looks collapsed. In
tour terms only seed 0 is: it removes 0.8% of the greedy gap. Seeds 1 and 2 remove 34.3% and
26.5%, the two largest shares at n = 50 (the kNN seeds remove 23.8% to 26.1%), and their
greedy gaps of 11.19% and 12.51% are lower than every kNN seed's (12.58% to 12.98%). Their
length ratios (0.80 and 0.74 against 0.70 for distance only) show that they learned
something AP does not capture (finding 13).

What remains true: the complete-graph model is unstable across seeds (greedy gap
13.53 ± 2.44 against 12.72 ± 0.18), and it is about five times slower to train, while the
kNN model trains reliably. So the graph type matters once n grows, for stability, even
though it did not at n = 20 (finding 4). It is still open whether a longer complete-graph
run would stabilise it, as more training did at n = 20 (finding 1), or whether the sum
aggregation over 49 neighbours is the cause. A longer complete-graph run at n = 50 would
separate the two.

## 9. Edge metrics rank the heatmaps differently from tour quality (RQ3)

At n = 50 and n = 100 the kNN-rank heatmap has a higher AP than GraphConv (0.79 vs 0.76 and
0.80 vs 0.74), yet GraphConv gives clearly shorter greedy tours (12.72% vs 14.88% and
14.83% vs 16.12%). Together with finding 4, this is direct evidence that a better edge
classifier is not automatically a better guide for greedy. Finding 13 tests this over all
heatmaps and sizes with rank correlations.

# Hybridization mechanisms

Script: `experiments/mechanisms.py`; tables: `n_<N>/mechanisms.md`. Heatmaps: GraphConv
(complete graph at n ≤ 20, kNN k = 10 at n ≥ 50, 3 seeds), SoftDist, kNN rank, and plain
distance (each node's k nearest neighbours). Each neural run is compared per instance with
SoftDist under the same mechanism; p is the worst Wilcoxon p over the three seeds.

## 10. Once 2-opt runs to completion, the learned heatmap stops mattering

| fused greedy + full 2-opt, gap % | n = 10 | n = 20 | n = 50 | n = 100 |
| --- | ---: | ---: | ---: | ---: |
| SoftDist | 0.19 | 0.89 | 2.37 | 2.99 |
| GraphConv | 0.17 | 0.81 | 2.31 | 2.88 |
| neural vs SoftDist, worst-seed p | 0.93 | 0.62 | 0.95 | 0.63 |

Before 2-opt the neural heatmap beats SoftDist at every size (p < 1e-4). After a full 2-opt
the difference is not significant at any size. Local search erases what the network adds
over a simple distance-based heatmap. This agrees with Xia et al. (ICML 2024) for MCTS, and
extends it to greedy construction followed by 2-opt. Finding 19 shows one input
representation for which the learned heatmap still matters after 2-opt.

## 11. The network helps where the search is weak: tiny candidate lists

Neighbour-list 2-opt from the plain greedy tour, considering only moves that add one of each
node's top-k heatmap edges:

| candidate source | n = 20, k = 2 | k = 3 | k = 5 | n = 100, k = 2 | k = 3 | k = 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| k nearest by distance | 4.92 | 2.31 | 1.30 | 12.63 | 9.00 | 5.12 |
| SoftDist | 5.07 | 2.43 | 1.28 | 12.69 | 9.02 | 5.13 |
| GraphConv | 4.41 | 2.11 | 1.29 | 12.47 | 8.86 | 5.05 |

With 2 or 3 candidates per node, the neural lists give shorter tours than SoftDist lists
(p ≤ 0.009 at n ≤ 50, p ≤ 0.05 at n = 100) and lower mean gaps than plain nearest-neighbour
lists. With 5 or more candidates the sources are within 0.1 points of each other and the
neural lists are no longer better (at n = 50, k = 8 they are slightly worse, p ≤ 0.03).
A likely reason: the 5 nearest neighbours already contain about 93% of the optimal tour edges
(R@5 in the edge tables). Starting 2-opt from the fused greedy tour gives a similar picture:
significant at k = 2 at every size, and at k = 3 everywhere except n = 20. Against
nearest-neighbour lists at k = 2, the gain shrinks with n: 0.80 points at n = 10, 0.51 at
n = 20 and 0.16 at n = 100. With a more accurate heatmap the gain is several times larger
and does not shrink (finding 20).

## 12. Pruning the greedy edge list adds nothing

Letting greedy take only each node's top-k heatmap edges first (k = 2, 3, 5), with the rest
as a fallback, stays within 0.3 points of the fused greedy at every size. k = 2 is slightly
worse, and the largest improvement is 0.23 points (SoftDist, n = 50, k = 5). Fused greedy
with a large λ already takes edges in heatmap order, so pruning changes almost nothing.

# Edge accuracy vs tour quality

Script: `experiments/edge_vs_tour.py`; tables: `edge_vs_tour.md`; per-run values:
`edge_vs_tour.csv`; figure: `figures/edge_vs_tour_scatter.pdf`. One point per heatmap
(kNN rank, SoftDist and every neural run, each seed a point: 50 in all). The gain is the
share of the greedy gap a heatmap removes (or of the greedy + 2-opt gap, after 2-opt), and
ρ is Spearman's rank correlation between an edge metric and that gain.

## 13. Edge metrics separate collapsed models from working ones, but do not rank the working ones (RQ3)

| ρ with the share of the greedy gap removed | AP | R@5 | length ratio |
| --- | ---: | ---: | ---: |
| pooled over n, raw values (N = 50) | +0.75 | +0.94 | +0.87 |
| pooled over n, ranked within n (N = 50) | +0.43 | +0.75 | +0.72 |
| n = 20, all heatmaps (N = 26) | +0.65 | +0.88 | +0.80 |
| n = 20, neural runs that did not collapse (N = 18) | +0.17 (p = 0.5) | +0.63 (p = 0.005) | +0.40 (p = 0.1) |

Pooled over sizes, every edge metric correlates strongly with the gain, but that is mostly
the effect of n: at n = 10 the trained models have both much higher edge metrics and much
larger gains than at n = 100 (finding 7). Ranking each column within its own size first
lowers AP's correlation from +0.75 to +0.43; R@5 (+0.94 to +0.75) and the length ratio
(+0.87 to +0.72) hold up better.

Within a size, the link comes from the collapsed runs. At n = 20 AP correlates with the
greedy gain at +0.65 over all 26 heatmaps, but the six collapsed runs (GAT on the complete
graph, and GraphConv with 500 training graphs and 30 epochs; findings 1 and 5) sit at
AP ≈ 0.65 and remove at most 3.2% of the gap, and they carry that correlation. Among the 18
neural runs that did not collapse, AP no longer predicts the gain (+0.17, p = 0.5), while
R@5 still does (+0.63, p = 0.005). In that subset no metric predicts the gain after 2-opt
(|ρ| ≤ 0.37, p ≥ 0.13), which fits finding 10.

At n = 50 and n = 100 the AP correlation is negative (−0.21 and −0.90), but it rests on 8
and 5 points and cannot be relied on; it reflects kNN rank (the highest AP, a small gain)
and the complete-graph seeds of finding 8. Seeds of one configuration are not independent,
so every p-value here is optimistic.

For RQ3: edge metrics mostly tell a model that learned only edge length from one that
learned more (AP misses even that at n = 50, finding 8), but they do not tell which working
heatmap guides greedy best, so choosing a model needs tour evaluation. Of the metrics, R@5
and the length ratio follow the tours more closely than AP. Finding 15 repeats this test with
more runs per size.

# Input features, an edge-aware model and generalisation across sizes

Setup as before (10,000 / 1,000 / 1,000 instances, hidden size 64, 30 epochs, 3 seeds), always
on the kNN graph with k = 10, at n = 20, 50 and 100. Two things are varied:

- **Model.** GraphConv uses the edge features only in its final edge MLP. GINE (Hu et al.,
  2020) also adds them to every message between nodes (H2).
- **Input features** (H3). s is the instance's mean nearest-neighbour distance, and the rank
  of j for i is the position of j among the nodes sorted by distance from i:

| feature set | node features | edge features |
| --- | --- | --- |
| raw | x, y | dx, dy, d |
| scaled | x, y | dx/s, dy/s, d/s |
| rel_noranks | distances to the 3 nearest neighbours, / s | dx/s, dy/s, d/s |
| rel | as above | dx/s, dy/s, d/s, and 1/rank in both directions |
| inv | as above | d/s and the two ranks (no direction) |

raw and rel were trained for both models at every size, and inv for GINE at every size. The
other combinations were trained at n = 20 (both models) and, for GraphConv with scaled and
rel_noranks, also at n = 100. With the nine GraphConv runs on raw features from before, that
makes 66 runs, 57 of them new. Every run is also applied to the two sizes it was not trained
at. λ and the score mode are always chosen on the validation split of the size the tours are
built for. Scripts: `train.py --features`, `experiments/generalization.py`. Tables:
`features/n_<N>/results.md` and `mechanisms.md` (per size, same layout as in `n_<N>/`) and
`generalization/results.md` (every run at every size).

In every new run the best epoch is between 27 and 30, so the models were still improving
when training stopped, and longer training may change the numbers below. The training times
in the new tables were measured while several runs shared the CPU, so they cannot be
compared with the earlier ones.

## 14. Relative features and edge-aware layers raise edge accuracy, and it stops falling with n (H2, H3)

| test AP, trained and tested at the same n | n = 20 | n = 50 | n = 100 |
| --- | ---: | ---: | ---: |
| distance only | 0.651 | 0.655 | 0.658 |
| SoftDist (no learning) | 0.775 | 0.770 | 0.774 |
| kNN rank (no learning) | 0.785 | 0.790 | 0.797 |
| GraphConv, raw | 0.810 | 0.760 | 0.743 |
| GraphConv, rel | 0.842 | 0.837 | 0.845 |
| GINE, raw | 0.872 | 0.845 | 0.834 |
| GINE, rel | 0.909 | 0.892 | 0.893 |
| GINE, inv | 0.888 | 0.877 | 0.881 |

Each change raises AP, and together they take it at n = 100 from 0.74, which is below both
non-learned heatmaps, to 0.89 (F1 from 0.68 to 0.80). With raw coordinates AP falls as n
grows. With relative features it stays level, so that fall came from the input, not from
the task.

## 15. Higher edge accuracy gives shorter greedy tours at n = 20, but not at n = 50 and n = 100 (RQ3)

| greedy gap %, trained and tested at the same n | n = 20 | n = 50 | n = 100 |
| --- | ---: | ---: | ---: |
| greedy edge | 12.66 | 17.02 | 18.03 |
| SoftDist (no learning) | 9.67 | 14.09 | 16.01 |
| GraphConv, raw | 6.82 ± 0.12 | 12.72 ± 0.18 | 14.83 ± 0.12 |
| GraphConv, rel | 9.32 ± 0.13 | 14.69 ± 0.12 | 16.68 ± 0.10 |
| GINE, raw | 7.30 ± 0.34 | 13.66 ± 0.17 | 15.94 ± 0.10 |
| GINE, rel | 6.30 ± 0.20 | 13.19 ± 0.23 | 15.19 ± 0.14 |
| GINE, inv | 7.22 ± 0.46 | 12.88 ± 0.07 | 15.33 ± 0.21 |

At n = 20 the most accurate model also builds the shortest greedy tours: GINE with rel
features, 6.30% against 6.82% for GraphConv with raw features, and every one of its seeds is
below every GraphConv seed. At n = 50 and n = 100 this is no longer so. Of the five models in
the table, GraphConv with raw coordinates has the lowest AP and the shortest greedy tours. At
n = 100 its AP is below both non-learned heatmaps, and its three seeds (14.67% to 14.95%) are
all below every seed of GINE with rel or inv features (15.00% to 15.54%).

Two rows show the gap between the two levels most clearly at n = 100. GraphConv with rel
features gains 0.10 AP over raw features and its tours get 1.8 points worse, significantly
worse than SoftDist in every seed (p ≤ 0.0032; finding 16). GINE with raw features has an AP
of 0.83 and builds tours no better than SoftDist (15.94% against 16.01%, p ≥ 0.47 in every
seed).

Spearman's ρ between AP and the greedy gap over the heatmaps tested at one size (positive:
the higher the AP, the shorter the tours; table at the end of `generalization/results.md`):

| heatmaps | n = 20 | n = 50 | n = 100 |
| --- | ---: | ---: | ---: |
| all 68 (non-learned, and every run wherever it was trained) | +0.67 | +0.45 | +0.47 |
| runs trained at that size (30, 15 and 21 runs) | +0.50 (p = 0.005) | +0.06 (p = 0.84) | −0.40 (p = 0.075) |

Over all heatmaps the correlation is positive. It comes from the runs that were moved from
another size: those that lost accuracy there (finding 18) are low on both scales. Among the
runs trained at the test size, AP says something about the greedy tours at n = 20 and nothing
at n = 50 and n = 100. This is the test of finding 13 on other and more runs (there 18
working runs at n = 20, and 8 and 5 heatmaps at n = 50 and n = 100). Seeds of one
configuration are not independent, so the p-values are optimistic.

## 16. GraphConv with relative node features turns into a learned distance heatmap (H2)

| feature set | GraphConv, n = 20: AP | greedy gap % | GINE, n = 20: AP | greedy gap % | GraphConv, n = 100: AP | greedy gap % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 0.810 | 6.82 ± 0.12 | 0.872 | 7.30 ± 0.34 | 0.743 | 14.83 ± 0.12 |
| scaled | 0.806 | 6.75 ± 0.28 | 0.890 | 6.48 ± 0.17 | 0.740 | 14.70 ± 0.06 |
| rel_noranks | 0.837 | 9.37 ± 0.20 | 0.892 | 6.31 ± 0.34 | 0.842 | 16.74 ± 0.05 |
| rel | 0.842 | 9.32 ± 0.13 | 0.909 | 6.30 ± 0.20 | 0.845 | 16.68 ± 0.10 |
| inv | 0.840 | 9.48 ± 0.16 | 0.888 | 7.22 ± 0.46 | | |
| SoftDist, for reference | 0.775 | 9.67 | | | 0.774 | 16.01 |

For GraphConv one step does the damage, at both sizes: replacing the coordinates in the nodes
by nearest-neighbour distances (scaled to rel_noranks). AP rises by 0.03 at n = 20 and by
0.10 at n = 100, and the greedy gap rises by 2.6 and 2.0 points, to the level of SoftDist. At
n = 20 seven of the nine runs with relative node features do not differ significantly from
SoftDist; at n = 50 and n = 100 they are worse (finding 15). Scaling the edge features,
adding the ranks or dropping the direction changes little.

A likely reason: GraphConv passes only node features between nodes. With coordinates, a
node's embedding can describe where its neighbours lie. With nearest-neighbour distances it
holds only how dense the points are around it, so the model sees the edge's own features and
the density at its two ends. That is the information a distance heatmap has, and the model
becomes a better classifier than SoftDist with the same tours. GINE does not have this
problem, because the edge features enter its messages: with every feature set its greedy gap
at n = 20 stays between 6.3% and 7.3%. For GINE, scaling the edge features is the step that
helps (7.30% to 6.48%), and dropping the direction costs about a point at n = 20.

## 17. The greedy gap sits in a few long edges outside the heatmap, and the network's effect on them shrinks with n (RQ1)

Call the edges of a tour that are not in the reference tour its other edges. A tour has as
many other edges as it leaves reference edges out, so an other edge of length l adds
(l − c) / L to the gap, where c is the mean length of the left-out reference edges and L the
length of the reference tour. These parts add up to the gap.

| trained and tested at n = 100 | tour edges in the reference tour, % | greedy gap % | from the 3 longest other edges | from all the remaining ones |
| --- | ---: | ---: | ---: | ---: |
| greedy edge | 73.0 | 18.03 | 18.55 | −0.52 |
| SoftDist (no learning) | 75.1 | 16.01 | 17.30 | −1.29 |
| GraphConv, raw | 75.6 | 14.83 | 15.70 | −0.87 |
| GraphConv, rel | 75.3 | 16.68 | 16.59 | +0.09 |
| GINE, raw | 76.0 | 15.94 | 16.14 | −0.20 |
| GINE, rel | 78.6 | 15.19 | 15.57 | −0.38 |
| GINE, inv | 77.7 | 15.33 | 16.21 | −0.88 |

A plain greedy tour at n = 100 has 27 other edges. The three longest add 18.55 points, more
than the whole gap of 18.03. The remaining 24 are on average as long as the reference edges
they replace and together change the gap by −0.5 points. This holds for every one of the 68
heatmaps tested at n = 100: the gap ranges from 14.6 to 18.1 points, the part from the three
longest edges from 15.1 to 18.5, and the part from all the others only from −1.3 to +0.4. At
n = 20 and n = 50 the three longest add even more than the gap (19.94 of 12.66 points and
22.20 of 17.02 for plain greedy), because there the remaining other edges are shorter than
the reference edges they replace.

This accounts for finding 15. GINE with rel features puts three more reference edges into a
tour of 100 than GraphConv with raw features does (78.6% against 75.6%), but those replace
edges that cost nothing, and its three longest edges cost the same (15.57 against 15.70
points). AP, P@n and F1 count every edge alike, so they mostly measure the part of the tour
that does not carry the gap.

The long edges are the last ones greedy adds, when only a few path ends are left and they
lie far apart. A one-off check on the cached tours at n = 100 of plain greedy and of four
heatmaps (SoftDist, and one run each of GraphConv raw, GINE rel and GINE inv): these edges
are on average 6.6 to 7.6 mean reference edges long, while a node's 10th nearest neighbour is
2.6 away, and fewer than 10% of them are edges of the 10-nearest-neighbour graph (95% of the
remaining other edges are). So a heatmap on the kNN graph has no entry for most of them. It
can shorten them only indirectly, through the paths that are built before.

| GINE, rel, trained and tested at the same n | n = 20 | n = 50 | n = 100 |
| --- | ---: | ---: | ---: |
| test AP | 0.909 | 0.892 | 0.893 |
| share of the greedy gap removed | 50% | 23% | 16% |
| gap from the 3 longest other edges: plain greedy | 19.94 | 22.20 | 18.55 |
| gap from the 3 longest other edges: with the heatmap | 9.37 | 16.60 | 15.57 |

For RQ1: this model predicts edges equally well at every size, and still the share of the
greedy gap it removes falls from 50% to 16%, as it did for GraphConv in finding 7 (47%, 25%,
18%). So the fading of the neural gain with n is not a fading of edge prediction. What fades
is the effect on the long edges: the heatmap cuts their part of the gap by 53% at n = 20, 25%
at n = 50 and 16% at n = 100. A possible reason, not tested here: two message-passing steps
on the 10-nearest-neighbour graph reach the whole instance at n = 20 and only a part of it at
n = 100, while the long edges depend on where the path ends are left over the whole
instance. Deeper models or larger neighbourhoods (H5) would test this.

## 18. With direction-free features a model trained at one size works at the others (H3)

Greedy gap %, with the test AP in brackets. Bold: trained and tested at the same size.

| heatmap | trained at | tested at n = 20 | tested at n = 50 | tested at n = 100 |
| --- | --- | ---: | ---: | ---: |
| SoftDist (no learning) | | 9.67 | 14.09 | 16.01 |
| GraphConv, raw | n = 20 | **6.82** (0.81) | 13.29 (0.67) | 17.32 (0.52) |
| | n = 50 | 10.49 (0.70) | **12.72** (0.76) | 15.07 (0.71) |
| | n = 100 | 9.79 (0.68) | 13.27 (0.72) | **14.83** (0.74) |
| GINE, raw | n = 20 | **7.30** (0.87) | 16.31 (0.60) | 17.62 (0.49) |
| | n = 50 | 9.77 (0.80) | **13.66** (0.84) | 16.86 (0.81) |
| | n = 100 | 11.48 (0.68) | 14.43 (0.81) | **15.94** (0.83) |
| GINE, rel | n = 20 | **6.30** (0.91) | 14.69 (0.82) | 16.78 (0.80) |
| | n = 50 | 7.30 (0.91) | **13.19** (0.89) | 15.17 (0.89) |
| | n = 100 | 7.44 (0.91) | 13.09 (0.89) | **15.19** (0.89) |
| GINE, inv | n = 20 | **7.22** (0.89) | 12.91 (0.87) | 15.25 (0.87) |
| | n = 50 | 7.70 (0.89) | **12.88** (0.88) | 15.29 (0.88) |
| | n = 100 | 7.40 (0.89) | 13.11 (0.88) | **15.33** (0.88) |
| GraphConv, rel | n = 20 | **9.32** (0.84) | 14.59 (0.83) | 16.88 (0.83) |
| | n = 50 | 10.12 (0.84) | **14.69** (0.84) | 16.72 (0.84) |
| | n = 100 | 10.10 (0.84) | 14.53 (0.84) | **16.68** (0.85) |

- **Raw coordinates do not move from n = 20.** At n = 100 the models trained at n = 20 have
  an AP of 0.52 and 0.49, below distance only (0.66), and their tours are worse than
  SoftDist's in every seed (p ≤ 0.00036). Between n = 50 and n = 100 GraphConv loses 0.2 to
  0.5 points and still beats SoftDist in every seed (p ≤ 0.016).
- **GINE with rel features moves between n = 50 and n = 100 without loss** (15.17% against
  15.19% at n = 100, 13.09% against 13.19% at n = 50), **but not up from n = 20**: there its
  AP drops to 0.80 at n = 100 and its tours are worse than SoftDist's (p ≤ 0.0054). Moved down
  to n = 20, the models trained at n = 50 and n = 100 are a point worse than the one trained
  there, and still far better than SoftDist.
- **GINE with inv features builds the same tours wherever it was trained.** The three
  training sizes differ by at most 0.5 points at n = 20, 0.2 at n = 50 and 0.1 at n = 100,
  which is about as much as the seeds of one training size differ (standard deviation up to
  0.46, 0.33 and 0.22). A model trained at n = 20 is as good at n = 100 as one trained at
  n = 100.
- GraphConv with rel features also keeps its AP and its tours wherever it was trained, at the
  level of SoftDist (finding 16).

So H3 holds in its strict form: relative features without directions, in a model that passes
them between nodes, make the heatmap independent of the training size in this range. Keeping
the directions (rel) is enough between n = 50 and n = 100 but not from n = 20. A likely
reason, not tested: at n = 20 the 10 nearest neighbours are half of the instance and many
nodes lie close to the border of the square, so the directions to the neighbours carry
information about the border that does not hold at n = 100. Sizes above 100 were not tested.

## 19. After 2-opt, GINE with direction-free features beats SoftDist at every size (qualifies finding 10)

| fused greedy + full 2-opt, gap % | n = 20 | n = 50 | n = 100 |
| --- | ---: | ---: | ---: |
| greedy edge + 2-opt | 1.22 | 2.92 | 3.53 |
| SoftDist (no learning) | 0.89 | 2.37 | 2.99 |
| GraphConv, raw | 0.78 ± 0.03 | 2.31 ± 0.03 | 2.88 ± 0.02 |
| GINE, raw | 1.01 ± 0.06 | 2.49 ± 0.05 | 3.22 ± 0.04 |
| GINE, rel | 0.74 ± 0.04 | 2.37 ± 0.07 | 2.96 ± 0.06 |
| GINE, inv | 0.67 ± 0.05 | 2.05 ± 0.03 | 2.71 ± 0.04 |
| GINE, inv, trained at n = 20 | 0.67 ± 0.05 | 2.04 ± 0.04 | 2.72 ± 0.03 |
| GINE, inv against SoftDist, largest p over the seeds | 0.00081 | 0.00045 | 0.00051 |

Finding 10 said that once 2-opt runs to completion the learned heatmap stops mattering. At
n ≥ 50 that still holds for GraphConv with raw features and for GINE with rel features
(p ≥ 0.13 against SoftDist in every seed), but not for GINE with inv features. Its tours
after 2-opt are 0.22, 0.32 and 0.28 points shorter than SoftDist's (25%, 13% and 9% of that
gap), significantly so at every size, for every seed and for every training size (27
comparisons, largest p = 0.0032). It is the first learned heatmap here that stays ahead of
SoftDist after full local search.

The other models give at most isolated effects after 2-opt: GINE with rel features is
better than SoftDist at n = 20 (p ≤ 0.011), GraphConv with raw features at n = 20 in two of
three seeds, GraphConv with scaled features at n = 100 (2.80%, p ≤ 0.013), and GINE with raw
features is worse at n = 100 (p ≤ 0.0034). It is open why the direction-free model is the
better start for 2-opt although its AP is lower than that of the rel model (0.88 to 0.89
against 0.89 to 0.91) and its greedy tours are shorter only at n = 50.

## 20. Edge accuracy pays off in candidate lists for 2-opt (RQ2)

Neighbour-list 2-opt from the plain greedy tour, as in finding 11, with the candidates taken
from GINE with rel features (tables: `features/n_<N>/mechanisms.md`):

| candidate source | n = 20, k = 2 | k = 3 | k = 5 | n = 100, k = 2 | k = 3 | k = 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| k nearest by distance | 4.92 | 2.31 | 1.30 | 12.63 | 9.00 | 5.12 |
| SoftDist | 5.07 | 2.43 | 1.28 | 12.69 | 9.02 | 5.13 |
| GraphConv, raw (finding 11) | 4.41 | 2.11 | 1.29 | 12.47 | 8.86 | 5.05 |
| GINE, rel | 2.73 | 1.61 | 1.27 | 10.49 | 6.74 | 4.30 |

A candidate list takes each node's best k entries of the heatmap, which is what R@k
measures. At n = 100 a node's two best entries hold 80% of its tour edges with GINE and rel
features, 71% with GraphConv and raw features, and 69% for the two nearest neighbours. With 2
candidates per node the GINE lists shorten the tours by 2.2, 2.4 and 2.1 points against
nearest-neighbour lists at n = 20, 50 and 100, where the GraphConv lists gave 0.5, 0.5 and
0.2. In finding 11 that gain shrank with n. Here it does not, and with 3 or 5 candidates it
grows (k = 3: 0.7, 1.8 and 2.3 points; k = 5: 0.0, 0.3 and 0.8). Against SoftDist lists the
difference is significant in every seed (p < 1e-4) for k = 2 and 3 at every size and for
k = 5 at n = 50 and n = 100. With 8 candidates the difference is at most 0.12 points. The
lists also help when 2-opt starts from the fused greedy tour: at n = 100 and k = 5 the gap is
3.92% with the GINE lists against 4.72% with SoftDist lists.

Full 2-opt is still better than any of these lists (at n = 100, 3.53% from the plain greedy
tour and 2.96% from the fused one), so short lists are a way to save time. Finding 21
measures how much.

## What findings 14 to 20 change for the research questions

- **RQ1, why the neural gain fades with n.** Not because edges get harder to predict (with
  relative features AP stays at 0.89, finding 14) and not because a model cannot be moved to
  a larger size (finding 18). The greedy gap is carried by a few long closing edges that lie
  outside the heatmap, and the network's indirect effect on them shrinks as n grows
  (finding 17).
- **RQ2, which hybridization uses the network best.** In greedy construction at n ≥ 50 a
  more accurate network does not help (finding 15). It helps in candidate lists for local
  search, where the gain is about 2 points and does not shrink with n (finding 20), and, with
  direction-free inputs, as the start for full 2-opt (finding 19).
- **RQ3, whether edge metrics predict tour quality.** For greedy tours they do at n = 20 and
  do not at n = 50 and n = 100 (finding 15), because they count all edges alike while the
  gap sits in a few of them (finding 17). For candidate lists R@k is the metric that matters.

## 21. At n ≤ 100 the network costs about as much as greedy, and 2-opt does not win it back (RQ2)

Running time per instance on one thread of an Intel Xeon at 2.1 GHz, over the first 200
test instances of each size, each solved three times with the fastest time kept
(`timing/results.md`, script `experiments/timing.py`). The heuristics, 2-opt and the model
are Python, NumPy and PyTorch code and LKH is C, so only times within the Python part
compare directly. The gaps are over these 200 instances and differ slightly from the tables
above.

| ms per instance | n = 20 | n = 50 | n = 100 |
| --- | ---: | ---: | ---: |
| greedy edge | 0.08 | 0.40 | 1.67 |
| full 2-opt from the greedy tour | 0.10 | 0.36 | 2.83 |
| SoftDist heatmap | 0.02 | 0.03 | 0.10 |
| GINE, rel: graph and features | 0.17 | 0.26 | 0.88 |
| GINE, rel: forward pass and dense heatmap | 0.34 | 0.63 | 1.15 |
| LKH, 10 runs (the reference solver, C code) | 2.5 | 40 | 292 |

The model costs 0.4 to 0.6 ms at n = 20, 0.7 to 0.9 ms at n = 50 and 1.8 to 2.1 ms at
n = 100 (GraphConv raw, GINE rel and GINE inv alike, graph building included). Greedy edge
sorts all n(n − 1)/2 pairs, while the model works on the kNN graph (about 12n directed
edges at n = 100), so the model's cost grows more slowly: from 5 to 7 times that of greedy at n = 20 to
about twice at n = 50 and 1.1 to 1.2 times at n = 100.

A better start shortens 2-opt: from the learned greedy tours it makes 38% to 45% fewer moves
at n = 20 and 12% to 19% fewer at n = 100. That saves 0.03 ms at n = 20 and 0.4 to 1.1 ms at
n = 100, less than the model costs at every size. Whole pipelines at n = 100, the distance
matrix included:

| pipeline at n = 100 | ms per instance | gap % | 2-opt moves | moves evaluated |
| --- | ---: | ---: | ---: | ---: |
| greedy, full 2-opt | 4.77 | 3.46 | 15.2 | 78,764 |
| SoftDist, fused greedy, full 2-opt | 4.23 | 2.88 | 14.4 | 74,472 |
| GINE rel, fused greedy, full 2-opt | 5.82 | 3.00 | 12.3 | 64,456 |
| GINE inv, fused greedy, full 2-opt | 5.92 | 2.49 | 12.9 | 67,585 |
| greedy, 2-opt with the 5 nearest neighbours as candidates | 3.16 | 5.38 | 15.5 | 6,888 |
| greedy, 2-opt with the 5 best GINE rel candidates (model included) | 4.87 | 4.26 | 15.6 | 6,387 |

So the network buys shorter tours, not time. With inv features it is 1.0 point below greedy
+ 2-opt and 0.4 below SoftDist (finding 19) for 1.7 ms more than the SoftDist pipeline.
That one is the fastest of the pipelines with full 2-opt, because its heatmap is nearly
free and its tours also need fewer 2-opt moves.

Candidate lists cut the number of moves 2-opt evaluates at n = 100 from 78,764 per instance
to 6,387 with 5 GINE candidates (one twelfth) and to 588 with 2 (one 134th). The time falls
less, from 2.8 to 0.9 ms with 5 candidates, because every step of the NumPy search has a
fixed cost (`two_opt_candidates` gives exactly the tours of the masked search in finding 20,
checked on 2,400 cases, but evaluates only the allowed moves). With the model's cost added,
the pipeline with GINE lists (4.87 ms, 4.26%) is no faster than greedy with full 2-opt
(4.77 ms, 3.46%), so at n ≤ 100 short lists from the network save no time. The work of full
2-opt grows much faster with n than the model's: 789, 10,957 and 78,764 moves evaluated at
n = 20, 50 and 100, about as n^2.9, against a model time that grows about as n^0.9. Lists
may therefore pay off at larger n; this was not tested.

The offline cost is labels and training. LKH takes 2.5 ms, 40 ms and 0.29 s per instance
(median 0.22 s at n = 100), so labelling 12,000 instances takes about 0.5, 8 and 58 minutes
on one thread. One training epoch over 10,000 instances takes 5 s at n = 20, 12 to 13 s at
n = 50 and 26 to 34 s at n = 100 (GraphConv raw and GINE rel, about 30,000 parameters each),
so 30 epochs take about 2.5, 6 and 13 to 17 minutes. Since a model with inv features trained
at n = 20 works at n = 100 (finding 18), a model for n = 100 can cost about 3 minutes of
labelling and training instead of about 75.
