"""
Input features and generalisation across problem sizes (H3, WP4).

Example:
    python -m experiments.generalization --sizes 20 50 100 --runs "g[ri]*_knn10*" --workers 4

Every run trained at one of the sizes is tested at every size:
  * at its own size with the heatmaps saved by train.py;
  * at another size by applying the trained model to the instances of that size, built with
    the run's own graph type, k and feature set.
In both cases λ and the score mode are chosen on the validation split of the test size, as in
evaluate.py, and greedy and greedy + 2-opt then run once on its test split. The same is done
for greedy edge and the two non-learned heatmaps. The tables also show how every tour
differs from the reference tour: how many edges are replaced, by how much longer ones, and
how much of the gap sits in the few longest of them (tour_composition), and how the edge
metrics of the heatmaps correlate with the gaps of their tours.

The tours and their per-instance gaps are cached in outputs/generalization/ (one file per
heatmap and test size), so the script can be stopped and restarted, and a second call only
rebuilds the tables. Delete that folder after retraining a run.

Writes results/generalization/results.md and runs.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from config import OUTPUTS_DIR, PROJECT_ROOT
from data.graphs import FEATURE_DIMS, tour_adjacency
from evaluate import RUNS_DIR, Split, edge_metrics, hybrid_tours, run_heatmaps, tune_lambda
from experiments.metrics import bootstrap_ci, paired_comparison
from heuristics.classical import greedy_edge, two_opt
from heuristics.scores import knn_rank_heatmap, softdist_heatmap
from train import MODELS

CACHE_DIR = OUTPUTS_DIR / "generalization"

GREEDY = "greedy edge"
SOFTDIST = "SoftDist (no learning)"
BASELINES = {
    "kNN rank (no learning)": knn_rank_heatmap,
    SOFTDIST: softdist_heatmap,
}
VARIANTS = {"greedy": "greedy gap %", "two_opt": "+ 2-opt gap %"}
EDGE_COLUMNS = ["AP", "P@n", "R@2", "R@5", "len_ratio", "threshold", "precision", "recall", "f1"]
LONGEST = 3  # tour_composition reports the part of the gap that comes from this many longest edges


@lru_cache(maxsize=None)
def get_split(n: int, name: str) -> Split:
    return Split(n, name)


def find_runs(sizes: list[int], pattern: str) -> list[dict]:
    """Configs of the finished runs trained at one of the sizes, in table order."""
    configs = []
    for n in sizes:
        for run_dir in sorted(RUNS_DIR.glob(f"n{n}_{pattern}")):
            if (run_dir / "config.json").exists() and (run_dir / "model.pt").exists():
                config = json.loads((run_dir / "config.json").read_text())
                configs.append(config | {"features": config.get("features", "raw")})
    models, features = list(MODELS), list(FEATURE_DIMS)
    return sorted(configs, key=lambda c: (models.index(c["model"]), c["graph"], c["k"] or 0,
                                          features.index(c["features"]), c["label"], c["n"], c["seed"]))


def tour_composition(test: Split, tours, longest: int = LONGEST) -> dict[str, float]:
    """
    How the tours differ from the reference tours, averaged over the instances:
      optimal_edges  share of the tour's edges that lie in the reference tour (%)
      other_length   mean length of the tour's other edges
      left_out       mean length of the reference edges that the tour does not use
      longest_gap    part of the gap (in points) that comes from the longest other edges
    Lengths are in units of the instance's mean reference-edge length. A tour has as many
    other edges as it leaves reference edges out, so for one instance
    gap = (1 - optimal_edges) * (other_length - left_out), and an other edge of length l
    adds (l - left_out) / n to the gap.
    """
    shares, other, left_out, longest_gap = [], [], [], []
    for dist, adj, tour in zip(test.dists, test.adjs, tours):
        tour = np.asarray(tour)
        nxt = np.roll(tour, -1)
        lengths, optimal = dist[tour, nxt], adj[tour, nxt]
        unit = dist[adj].sum() / 2 / len(tour)  # mean reference-edge length
        shares.append(optimal.mean())
        if optimal.all():
            longest_gap.append(0.0)
            continue
        extra = np.sort(lengths[~optimal]) / unit
        missing = (len(tour) - lengths[optimal].sum() / unit) / len(extra)
        other.append(extra.mean())
        left_out.append(missing)
        longest_gap.append(100.0 * (extra[-longest:] - missing).sum() / len(tour))
    mean = lambda values: float(np.mean(values)) if values else float("nan")
    return {"optimal_edges": 100.0 * mean(shares), "other_length": mean(other), "left_out": mean(left_out),
            "longest_gap": mean(longest_gap)}


def cache_path(test_n: int, key: str) -> Path:
    return CACHE_DIR / f"n_{test_n}" / (key.replace(" ", "_").replace("(", "").replace(")", "") + ".npz")


def evaluate_one(job: tuple[int, str, dict | None]) -> str:
    """Tune, build the test tours and cache them with their gaps for one heatmap at one size."""
    test_n, key, config = job
    path = cache_path(test_n, key)
    if path.exists():
        return f"n={test_n}: {key} (cached)"

    torch.set_num_threads(1)
    val, test = get_split(test_n, "val"), get_split(test_n, "test")
    meta = {}
    if key == GREEDY:
        tours = [greedy_edge(d) for d in test.dists]
    else:
        if config is None:
            val_heats, test_heats = ([BASELINES[key](d) for d in s.dists] for s in (val, test))
        else:
            val_heats, test_heats = run_heatmaps(config, test_n)
        mode, lam, val_gap = tune_lambda(val, val_heats, key, [])
        tours = hybrid_tours(test, test_heats, lam, mode)
        meta = {"mode": mode, "lambda": lam, "val_gap": val_gap}
        meta |= edge_metrics(val, test, val_heats, test_heats, probabilistic=config is not None)
    improved = [two_opt(d, t) for d, t in zip(test.dists, tours)]

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, greedy=test.gaps(tours), two_opt=test.gaps(improved),
                        greedy_tours=np.array(tours, dtype=np.int16),
                        two_opt_tours=np.array(improved, dtype=np.int16), meta=json.dumps(meta))
    tmp.replace(path)
    return f"n={test_n}: {key}"


def load_row(test_n: int, key: str, config: dict | None) -> dict:
    test = get_split(test_n, "test")
    with np.load(cache_path(test_n, key)) as f:
        row = {"gaps": {v: f[v] for v in VARIANTS}} | json.loads(str(f["meta"]))
        for v in VARIANTS:
            row |= {f"{v}_{k}": x for k, x in tour_composition(test, f[f"{v}_tours"]).items()}
    row |= {"heatmap": key, "test_n": test_n, "configuration": key, "train_n": "", "seed": ""}
    if config is not None:
        row |= {"configuration": config["label"], "train_n": config["n"], "seed": config["seed"],
                "model": config["model"], "features": config["features"]}
    return row


def add_statistics(rows: list[dict]) -> None:
    """Mean gaps with CIs, and per-instance tests against SoftDist and against the own-size run."""
    softdist = {r["test_n"]: r["gaps"] for r in rows if r["heatmap"] == SOFTDIST}
    own_size = {(r["configuration"], r["seed"], r["test_n"]): r["gaps"]
                for r in rows if r["train_n"] == r["test_n"]}
    for r in rows:
        for v in VARIANTS:
            r[f"{v}_gap"] = float(r["gaps"][v].mean())
            r[f"{v}_ci_low"], r[f"{v}_ci_high"] = bootstrap_ci(r["gaps"][v])
            references = {"softdist": None if r["heatmap"] == SOFTDIST else softdist[r["test_n"]]}
            if r["train_n"] not in ("", r["test_n"]):
                references["own_size"] = own_size.get((r["configuration"], r["seed"], r["test_n"]))
            for name, ref in references.items():
                if ref is not None:
                    r |= {f"{v}_vs_{name}_{k}": x for k, x in paired_comparison(r["gaps"][v], ref[v]).items()}


def pm(values, digits: int = 2) -> str:
    values = [x for x in values if x != ""]
    if not values:
        return ""
    return f"{np.mean(values):.{digits}f}" + (f" ± {np.std(values):.{digits}f}" if len(values) > 1 else "")


def comparison(cell: list[dict], prefix: str) -> str:
    """Wins / ties / losses summed over the seeds, with the largest Wilcoxon p."""
    cell = [r for r in cell if f"{prefix}_wins" in r]
    if not cell:
        return ""
    w, t, l = (sum(r[f"{prefix}_{k}"] for r in cell) for k in ("wins", "ties", "losses"))
    p = max(r[f"{prefix}_wilcoxon_p"] for r in cell)
    return f"{w} / {t} / {l}, " + ("p < 1e-4" if p < 1e-4 else f"p ≤ {p:.2g}")


def write_csv(out_dir: Path, rows: list[dict]) -> None:
    fields = ["heatmap", "configuration", "model", "features", "seed", "train_n", "test_n", "mode", "lambda",
              *EDGE_COLUMNS]
    for v in VARIANTS:
        fields += [f"{v}_gap", f"{v}_ci_low", f"{v}_ci_high",
                   f"{v}_optimal_edges", f"{v}_other_length", f"{v}_left_out", f"{v}_longest_gap"]
        fields += [f"{v}_vs_{ref}_{k}" for ref in ("softdist", "own_size")
                   for k in ("wins", "ties", "losses", "wilcoxon_p")]
    with open(out_dir / "runs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{k: r.get(k, "") for k in fields} for r in rows])


def write_markdown(out_dir: Path, sizes: list[int], rows: list[dict]) -> None:
    cells = defaultdict(list)  # (configuration, train_n, test_n) -> one row per seed
    for r in rows:
        cells[(r["configuration"], r["train_n"], r["test_n"])].append(r)
    lines_of = list(dict.fromkeys((r["configuration"], r["train_n"]) for r in rows))  # table order
    num_test = len(rows[0]["gaps"]["greedy"])

    lines = [
        "# Input features and generalisation across sizes", "",
        f"Mean test gap % over LKH on {num_test} test instances per size; neural rows are the mean ± std over "
        "seeds. A model tested at a size other than its training size is applied to that size's instances "
        "with its own graph type and feature set. λ and the score mode are always chosen on the validation "
        "split of the test size. Bold marks training size = test size. "
        "Feature sets are described in `data/graphs.py`.", "",
    ]

    def matrix(title: str, value) -> None:
        nonlocal lines
        lines += [f"## {title}", "",
                  "| heatmap | trained at | " + " | ".join(f"tested at n = {n}" for n in sizes) + " |",
                  "| --- | --- |" + " ---: |" * len(sizes)]
        for configuration, train_n in lines_of:
            out = []
            for n in sizes:
                text = pm([value(r) for r in cells.get((configuration, train_n, n), [])
                           if value(r) is not None])
                out.append(f"**{text}**" if text and train_n == n else text)
            if any(out):
                trained = f"n = {train_n}" if train_n != "" else ""
                lines.append(f"| {configuration} | {trained} | " + " | ".join(out) + " |")
        lines.append("")

    matrix("Greedy gap %", lambda r: r["greedy_gap"])
    matrix("Greedy + 2-opt gap %", lambda r: r["two_opt_gap"])
    matrix("Average precision of the heatmap", lambda r: r.get("AP"))

    lines += ["## Per-instance comparisons", "",
              "“vs SoftDist” compares each run per instance with the SoftDist hybrid at the test size, and "
              "“vs own size” with the run of the same configuration and seed that was trained at the test "
              "size. Wins / ties / losses are summed over the seeds (a win is a shorter tour), and p is the "
              "largest Wilcoxon p over the seeds.", ""]
    for n in sizes:
        lines += [f"### Tested at n = {n}", "",
                  "| heatmap | trained at | AP | R@5 | length ratio | greedy gap % | vs SoftDist | vs own size | "
                  "+ 2-opt gap % | vs SoftDist | vs own size |",
                  "| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | --- |"]
        for configuration, train_n in lines_of:
            cell = cells.get((configuration, train_n, n), [])
            if not cell:
                continue
            trained = f"n = {train_n}" if train_n != "" else ""
            edge = [pm([r[c] for r in cell if c in r], 3) for c in ("AP", "R@5", "len_ratio")]
            tours = []
            for v in VARIANTS:
                tours += [pm([r[f"{v}_gap"] for r in cell]),
                          comparison(cell, f"{v}_vs_softdist"), comparison(cell, f"{v}_vs_own_size")]
            lines.append(f"| {configuration} | {trained} | " + " | ".join(edge + tours) + " |")
        lines.append("")

    lines += ["## How the tours differ from the reference tours", "",
              "P@n is the share of reference-tour edges among the n highest-scoring pairs of the heatmap. "
              "“Optimal edges” is the share of the edges of the built tour that lie in the reference tour. "
              "“Other” is the mean length of its remaining edges and “left out” the mean length of the "
              "reference edges it does not use, both in units of the instance's mean reference-edge length. "
              "For one instance, gap = (1 − optimal edges) × (other − left out), and one other edge of "
              f"length l adds (l − left out) / n to the gap. “{LONGEST} longest” is the part of the gap, in "
              f"points, that the {LONGEST} longest other edges of each tour add in this way; the rest of the "
              "gap comes from all the remaining other edges together.", ""]
    for n in sizes:
        lines += [f"### Tested at n = {n}", "",
                  f"| heatmap | trained at | P@n | greedy gap % | optimal edges % | other | left out | {LONGEST} longest | "
                  f"+ 2-opt gap % | optimal edges % | other | left out | {LONGEST} longest |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for configuration, train_n in lines_of:
            cell = cells.get((configuration, train_n, n), [])
            if not cell:
                continue
            trained = f"n = {train_n}" if train_n != "" else ""
            out = [pm([r["P@n"] for r in cell if "P@n" in r], 3)]
            for v in VARIANTS:
                out += [pm([r[f"{v}_gap"] for r in cell]), pm([r[f"{v}_optimal_edges"] for r in cell], 1),
                        pm([r[f"{v}_other_length"] for r in cell]), pm([r[f"{v}_left_out"] for r in cell]),
                        pm([r[f"{v}_longest_gap"] for r in cell])]
            lines.append(f"| {configuration} | {trained} | " + " | ".join(out) + " |")
        lines.append("")

    lines += ["## Edge metrics against tour quality", "",
              "Spearman's ρ between an edge metric of a heatmap and the gap of its tours, over the heatmaps "
              "tested at one size (every seed is one point). The sign is set so that a positive ρ means: the "
              "higher the metric, the shorter the tours. “All” are the two non-learned heatmaps and every "
              "neural run, “trained at the test size” only the neural runs trained at that size. Seeds of one "
              "configuration are not independent, so the p-values are optimistic.", "",
              "| tested at | heatmaps | N | tours | AP | P@n | R@5 | length ratio |",
              "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for n in sizes:
        scored = [r for r in rows if r["test_n"] == n and "AP" in r]
        for group, sub in (("all", scored), ("trained at the test size", [r for r in scored if r["train_n"] == n])):
            if len(sub) < 5:
                continue
            for v, tours in (("greedy", "greedy"), ("two_opt", "greedy + 2-opt")):
                out = []
                for metric in ("AP", "P@n", "R@5", "len_ratio"):
                    rho, p = spearmanr([r[metric] for r in sub], [-r[f"{v}_gap"] for r in sub])
                    out.append(f"{rho:+.2f} (" + ("p < 1e-4" if p < 1e-4 else f"p = {p:.2g}") + ")")
                lines.append(f"| n = {n} | {group} | {len(sub)} | {tours} | " + " | ".join(out) + " |")
    lines.append("")

    (out_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 50, 100],
                        help="training sizes to take runs from, and sizes to test them at")
    parser.add_argument("--runs", default="*", help="glob for run names after the n<N>_ prefix")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "generalization")
    args = parser.parse_args()

    configs = find_runs(args.sizes, args.runs)
    print(f"{len(configs)} runs trained at n in {args.sizes}, tested at every size")

    heatmaps = [(key, None) for key in (GREEDY, *BASELINES)] + [(c["name"], c) for c in configs]
    # largest instances first, so that parallel workers finish at about the same time
    jobs = [(n, key, config) for n in sorted(args.sizes, reverse=True) for key, config in heatmaps]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for done in pool.imap_unordered(evaluate_one, jobs):
                print(f"  {done}", flush=True)
    else:
        for job in jobs:
            print(f"  {evaluate_one(job)}", flush=True)

    rows = [load_row(n, key, config) for n in args.sizes for key, config in heatmaps]
    add_statistics(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, rows)
    write_markdown(args.out, args.sizes, rows)
    print(f"Saved {args.out / 'results.md'}")


if __name__ == "__main__":
    main()
