# tsp-edge-gnn

Hybrid approach for the Traveling Salesman Problem using Graph Neural Networks.

Instead of predicting the whole route directly, the model predicts which graph edges are likely to belong to the optimal tour.  
These predictions are then combined with a classical greedy heuristic to construct the final route.

The project explores a simple and interpretable alternative to end-to-end neural TSP solvers using:
- PyTorch
- PyTorch Geometric
- Graph Neural Networks
- hybrid optimization methods

## Thesis pipeline

The thesis experiments use three entry points. They replace the coursework scripts in
`training/` and `experiments/`, which are kept for reference.

```bash
pip install -r requirements.txt

# 1. Instances: uniform points + LKH reference tours (LKH matches exact Held-Karp at n <= 12)
python -m data.instances --n 10 20 --train 10000 --val 1000 --test 1000

# 2. Train an edge classifier (graph: complete or knn)
python train.py --n 20 --model graphconv --graph knn --k 10 --seed 0

# 3. Evaluate every trained run for a size against classical baselines
python evaluate.py --n 20

# 4. Hybridization mechanisms (pruning, candidate-list 2-opt) for the runs of one size
python -m experiments.mechanisms --n 50 --runs "graphconv_knn10_h64_s*"

# 5. Edge metrics vs tour quality (Spearman), from the committed tables: results/edge_vs_tour.md, .csv
python -m experiments.edge_vs_tour

# 6. Thesis figures (vector PDF) from the committed tables: results/figures/
python -m experiments.make_figures

# 7. Other input features and the edge-aware model (GINE); tables go to results/features/n_<N>/
python train.py --n 100 --model gine --graph knn --k 10 --features rel --seed 0
python evaluate.py --n 100 --runs "g[ri]*_knn10*" --out results/features/n_100
python -m experiments.mechanisms --n 100 --runs "gine_knn10_rel_h64_s*" --out results/features/n_100

# 8. Generalisation across sizes: every run trained at one size is tested at all of them;
#    tables go to results/generalization/
python -m experiments.generalization --sizes 20 50 100 --runs "g[ri]*_knn10*" --workers 4

# 9. Running time of every step on one CPU thread (needs the runs and the cache of step 8);
#    tables go to results/timing/
python -m experiments.timing --sizes 20 50 100 --instances 200 --train-epoch

# Tests
python -m pytest tests
```

`evaluate.py` picks the fusion weight λ and the score mode on the validation split and
applies them once to the test split. Results go to `results/n_<N>/` and are committed:

- `results.md`: tour gaps with bootstrap CIs, per-instance win/tie/loss and Wilcoxon tests,
  plus edge metrics (AP, P@n, R@k, length ratio, F1).
- `tours.csv`, `edges.csv`, `lambda_sweep.csv`: the same numbers for plots.

Score modes for the hybrid greedy (`heuristics/scores.py`):

- `raw`: `d − λ·p`, the coursework formula.
- `norm`: `d / mean_nn_dist − λ·p`, so λ means the same thing at every n.

p(u,v) and p(v,u) are averaged before scoring.

Feature sets (`--features`, defined in `data/graphs.py`; s is the instance's mean
nearest-neighbour distance):

| name | node features | edge features | does not change under |
| --- | --- | --- | --- |
| `raw` (default) | x, y | dx, dy, d | |
| `scaled` | x, y | dx/s, dy/s, d/s | rescaling (edge features only) |
| `rel_noranks` | distances to the 3 nearest neighbours, / s | dx/s, dy/s, d/s | shift, rescaling |
| `rel` | as above | dx/s, dy/s, d/s, 1/rank_i(j), 1/rank_j(i) | shift, rescaling |
| `inv` | as above | d/s, 1/rank_i(j), 1/rank_j(i) | shift, rescaling, rotation, reflection |

Models (`--model`): `graphconv` and `gat` use the edge features only in the final edge MLP;
`gatv2e` and `gine` also use them in every message-passing layer.

A finished run is the folder `outputs/runs/<name>/` with `config.json`, `history.csv`,
`model.pt` and `heatmaps.npz`. Only `config.json` and `model.pt` are needed to evaluate it:
`evaluate.py` rebuilds a missing `heatmaps.npz` from the model, and
`experiments/generalization.py` applies the model to the other sizes.
