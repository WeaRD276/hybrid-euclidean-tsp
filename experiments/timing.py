"""
Running time of every part of the method, on one CPU thread.

Example:
    python -m experiments.timing --sizes 20 50 100 --instances 200 --train-epoch

For each size the first --instances test instances are solved again, one at a time, and every
step is timed separately:
  * the reference solver (LKH via elkai, as used for the labels) on the first --lkh-instances;
  * the classical heuristics, from the distance matrix;
  * the heatmaps: SoftDist, and for each trained model the graph and features, the forward
    pass for one instance, and the dense heatmap;
  * greedy with each heatmap, with the score mode and λ tuned in experiments.generalization;
  * full 2-opt from the plain and from the fused greedy tours, and 2-opt restricted to
    candidate lists (two_opt_candidates, which evaluates only the allowed moves).
Each instance is timed three times and the fastest time is kept. 2-opt also reports how
many moves it made and how many it evaluated, which does not depend on the machine. With --train-epoch one training epoch of two models is timed per size.

Checks made on the way: the heatmaps match the ones saved by train.py, and the fused greedy
tours have the gaps cached by experiments.generalization.

Writes results/timing/results.md and timing.csv (or --out).
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from config import PROJECT_ROOT
from data.graphs import build_graph, build_graphs
from data.instances import load_split
from data.solvers import distance_matrix, solve_lkh, tour_length
from evaluate import RUNS_DIR, run_heatmaps
from experiments.generalization import SOFTDIST, cache_path
from heuristics.classical import (candidate_mask, farthest_insertion, greedy_edge, nearest_neighbour, two_opt,
                                  two_opt_candidates)
from heuristics.scores import fused_score, prob_matrix, softdist_heatmap
from train import build_model

MODELS = {  # label: run name without the size prefix and seed
    "GraphConv, raw": "graphconv_knn10_h64",
    "GINE, rel": "gine_knn10_rel_h64",
    "GINE, inv": "gine_knn10_inv_h64",
}
LIST_SOURCE = "GINE, rel"  # heatmap whose candidate lists are timed
KS = [2, 3, 5, 8]
TRAINED = ["GraphConv, raw", "GINE, rel"]  # models whose training epoch is timed
FIELDS = ["n", "part", "method", "instances", "mean_ms", "median_ms", "gap", "moves", "evaluated"]


def run_name(label: str, n: int, seed: int) -> str:
    return f"n{n}_{MODELS[label]}_s{seed}"


def clock(fn, *args):
    start = time.perf_counter()
    out = fn(*args)
    return out, 1000.0 * (time.perf_counter() - start)


REPEATS = 3  # each item is timed this many times and the fastest time is kept


def timed_all(fn, items, repeats: int | None = None) -> tuple[list, list[float]]:
    """
    Results and per-item times in ms. The first item is run once untimed as a warm-up, and
    each item is timed `repeats` times, keeping the fastest, which removes most of the noise
    from other processes on the machine.
    """
    fn(*items[0])
    results, times = [], []
    for item in items:
        runs = [clock(fn, *item) for _ in range(repeats or REPEATS)]
        results.append(runs[0][0])
        times.append(min(t for _, t in runs))
    return results, times


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def row(n, part, method, times, gaps=None, stats=None) -> dict:
    out = {"n": n, "part": part, "method": method, "instances": len(times),
           "mean_ms": float(np.mean(times)), "median_ms": float(np.median(times))}
    if gaps is not None:
        out["gap"] = float(np.mean(gaps))
    if stats:
        out["moves"] = float(np.mean([s["moves"] for s in stats]))
        out["evaluated"] = float(np.mean([s["evaluated"] for s in stats]))
    print(f"n={n:<4} {part:<12} {method:<44} {out['mean_ms']:9.3f} ms"
          + (f"  gap {out['gap']:.2f}%" if "gap" in out else ""), flush=True)
    return out


def tuned(n: int, key: str) -> tuple[str, float, np.ndarray]:
    if not cache_path(n, key).exists():
        raise SystemExit(f"{cache_path(n, key)} is missing: run experiments.generalization for n = {n} first")
    with np.load(cache_path(n, key)) as f:
        meta = json.loads(str(f["meta"]))
        return meta["mode"], meta["lambda"], f["greedy"]


def time_size(n: int, m: int, m_lkh: int, seed: int) -> list[dict]:
    raw = load_split(n, "test")
    points, ref_tours, ref_lengths = raw["points"][:m], raw["tours"][:m], raw["lengths"][:m]
    dists = [distance_matrix(p) for p in points]

    def gaps(tours) -> np.ndarray:
        return np.array([100.0 * (tour_length(d, t) / ref - 1.0) for d, t, ref in zip(dists, tours, ref_lengths)])

    rows = []
    # reference solver and classical heuristics
    tours, times = timed_all(solve_lkh, [(p,) for p in points[:m_lkh]], repeats=1)
    rows.append(row(n, "reference", "LKH (elkai, 10 runs)", times, gaps(tours)))
    rows.append(row(n, "classical", "distance matrix", timed_all(distance_matrix, [(p,) for p in points])[1]))
    greedy_tours, times = timed_all(greedy_edge, [(d,) for d in dists])
    rows.append(row(n, "classical", "greedy edge", times, gaps(greedy_tours)))
    for name, fn in (("nearest neighbour", nearest_neighbour), ("farthest insertion", farthest_insertion)):
        tours, times = timed_all(fn, [(d,) for d in dists])
        rows.append(row(n, "classical", name, times, gaps(tours)))

    # heatmaps; the tours below use the heatmaps saved by train.py, as all other tables do
    heats = {}
    heats["SoftDist"], times = timed_all(softdist_heatmap, [(d,) for d in dists])
    rows.append(row(n, "heatmap", "SoftDist", times))
    for label in MODELS:
        config = json.loads((RUNS_DIR / run_name(label, n, seed) / "config.json").read_text())
        config.setdefault("features", "raw")  # runs from before the feature sets have no entry
        model = build_model(config["model"], config["features"], config["hidden"])
        model.load_state_dict(torch.load(RUNS_DIR / config["name"] / "model.pt"))
        model.eval()
        graphs, times = timed_all(build_graph, [(p, t, config["graph"], config["k"], config["features"])
                                                for p, t in zip(points, ref_tours)])
        rows.append(row(n, "heatmap", f"{label}: graph and features", times))
        with torch.no_grad():
            logits, times = timed_all(model, [(g,) for g in graphs])
            rows.append(row(n, "heatmap", f"{label}: forward pass", times))
            maps, times = timed_all(prob_matrix, [(n, g.edge_index.numpy(), torch.sigmoid(x).numpy())
                                                  for g, x in zip(graphs, logits)])
            rows.append(row(n, "heatmap", f"{label}: dense heatmap", times))
        saved = run_heatmaps(config)[1][:m]  # rebuilt from model.pt if the run has no heatmaps.npz
        assert np.allclose(np.stack(maps), saved, atol=1e-5), f"{label}: heatmaps differ from the saved ones"
        heats[label] = list(saved)

    # greedy with each heatmap, then 2-opt
    starts = {"plain greedy": greedy_tours}
    for label, maps in heats.items():
        key = SOFTDIST if label == "SoftDist" else run_name(label, n, seed)
        mode, lam, cached = tuned(n, key)
        fused = lambda d, h: greedy_edge(d, fused_score(d, h, lam, mode))
        tours, times = timed_all(fused, list(zip(dists, maps)))
        assert np.allclose(gaps(tours), cached[:m]), f"{label}: greedy gaps differ from the cached ones"
        rows.append(row(n, "greedy", f"greedy + {label} ({mode}, λ={lam:g})", times, gaps(tours)))
        starts[f"greedy + {label}"] = tours
    for start, tours in starts.items():
        stats = [{} for _ in tours]
        improved, times = timed_all(two_opt, [(d, t, 10_000, None, s) for d, t, s in zip(dists, tours, stats)])
        rows.append(row(n, "2-opt", f"full 2-opt from {start}", times, gaps(improved), stats))

    lists = {"k nearest": [-d for d in dists], LIST_SOURCE: heats[LIST_SOURCE]}
    for start in ("plain greedy", f"greedy + {LIST_SOURCE}"):
        for source, maps in lists.items():
            for k in KS:
                masks, mask_times = timed_all(candidate_mask, [(h, k) for h in maps])
                stats = [{} for _ in maps]
                improved, times = timed_all(two_opt_candidates, [(d, t, c, 10_000, s) for d, t, c, s
                                                                 in zip(dists, starts[start], masks, stats)])
                rows.append(row(n, "2-opt", f"2-opt, {k} candidates from {source}, from {start}",
                                [a + b for a, b in zip(mask_times, times)], gaps(improved), stats))
    return rows


def time_training(n: int, seed: int) -> list[dict]:
    """One training epoch per model, as in train.py (batch 32, Adam, one thread)."""
    rows = []
    split = load_split(n, "train")
    for label in TRAINED:
        config = json.loads((RUNS_DIR / run_name(label, n, seed) / "config.json").read_text())
        config.setdefault("features", "raw")
        graphs, t_graphs = clock(build_graphs, split, config["graph"], config["k"], config["features"])
        rows.append(row(n, "training", f"{label}: graphs of the training set", [t_graphs]))
        torch.manual_seed(seed)
        model = build_model(config["model"], config["features"], config["hidden"])
        y = torch.cat([g.y for g in graphs])
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=(y.numel() - y.sum()) / y.sum())
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
        model.train()
        start = time.perf_counter()
        for batch in DataLoader(graphs, batch_size=config["batch_size"], shuffle=True):
            optimizer.zero_grad()
            loss_fn(model(batch), batch.y).backward()
            optimizer.step()
        epoch_ms = 1000.0 * (time.perf_counter() - start)
        params = sum(p.numel() for p in model.parameters())
        rows.append(row(n, "training", f"{label}: one epoch ({len(graphs)} instances, {params} parameters)", [epoch_ms]))
    return rows


def fmt(r: dict, key: str, digits: int = 2) -> str:
    value = r.get(key)
    return "" if value in (None, "") or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def write_outputs(out_dir: Path, rows: list[dict], args) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "timing.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    command = (f"python -m experiments.timing --sizes {' '.join(map(str, args.sizes))} --instances {args.instances} "
               f"--lkh-instances {args.lkh_instances} --seed {args.seed}" + (" --train-epoch" if args.train_epoch else ""))
    lines = [
        "# Running time",
        "",
        f"Generated by `{command}`.",
        "",
        f"One thread of an {cpu_name()} ({os.cpu_count()} cores, nothing else running), "
        f"Python {platform.python_version()}, PyTorch {torch.__version__}. "
        f"Times are per instance in milliseconds: each instance is solved {REPEATS} times and the fastest time "
        "is kept (LKH and the training epoch once). The heuristics and 2-opt are "
        "NumPy code, LKH is C, so compare times within the Python part. The gap is the mean over the same "
        "instances. 2-opt also shows the moves made and the moves evaluated per instance.",
    ]
    for n in sorted({r["n"] for r in rows}):
        lines += ["", f"## n = {n}", "",
                  "| part | method | instances | mean ms | median ms | gap % | moves | evaluated |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in rows:
            if r["n"] == n:
                lines.append(f"| {r['part']} | {r['method']} | {r['instances']} | {fmt(r, 'mean_ms', 3)} | "
                             f"{fmt(r, 'median_ms', 3)} | {fmt(r, 'gap')} | {fmt(r, 'moves', 1)} | "
                             f"{fmt(r, 'evaluated', 0)} |")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--instances", type=int, default=200)
    parser.add_argument("--lkh-instances", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0, help="seed of the trained runs that are timed")
    parser.add_argument("--train-epoch", action="store_true", help="also time one training epoch per size")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "timing")
    args = parser.parse_args()
    torch.set_num_threads(1)

    rows = []
    for n in args.sizes:
        rows += time_size(n, args.instances, args.lkh_instances, args.seed)
        if args.train_epoch:
            rows += time_training(n, args.seed)
    write_outputs(args.out, rows, args)


if __name__ == "__main__":
    main()
