"""
Does edge-prediction accuracy predict tour quality? (RQ3)

Example:
    python -m experiments.edge_vs_tour

Reads only the committed tables results/n_<N>/edges.csv and tours.csv (test split). For every
heatmap at every size (kNN rank, SoftDist and every neural run; each seed is one point):
  gain_greedy = 1 - gap(greedy + heatmap) / gap(greedy edge)
  gain_2opt   = 1 - gap(greedy + heatmap + 2-opt) / gap(greedy edge + 2-opt)
that is, the share of the classical gap the heatmap removes. The "distance only" row of
edges.csv is left out: greedy on it is plain greedy edge, so its gain is 0 by construction.

Spearman rank correlations between each edge metric and each gain are computed per n,
pooled over n on the raw values, and pooled on values ranked within each n. With 9 points
or fewer the p-value is the exact permutation p-value, because scipy's t approximation
reports p = 0 for a perfect correlation of 3 points.

Writes results/edge_vs_tour.md and results/edge_vs_tour.csv.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from config import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
SIZES = [10, 20, 50, 100]
METRICS = ["AP", "P@n", "R@2", "R@5", "len_ratio", "f1"]
METRIC_LABELS = {"AP": "AP", "P@n": "P@n", "R@2": "R@2", "R@5": "R@5", "len_ratio": "length ratio", "f1": "F1"}
GAINS = ["gain_greedy", "gain_2opt"]
GAIN_LABELS = {"gain_greedy": "greedy", "gain_2opt": "+ 2-opt"}
NON_LEARNED = ("kNN rank", "SoftDist")
SKIPPED_GROUPS = ("distance",)
# Configurations whose heatmap collapsed to edge length (FINDINGS 1 and 5): AP equal to
# distance only in every seed. Used for the n = 20 robustness check only.
COLLAPSED_N20 = ("gat, complete", "graphconv, complete, 500 train")
EXACT_P_MAX_POINTS = 9
FEW_POINTS = 10


def load_heatmaps(n: int) -> list[dict]:
    """One row per heatmap at size n: edge metrics from edges.csv, gaps and gains from tours.csv."""
    out_dir = RESULTS_DIR / f"n_{n}"
    with open(out_dir / "tours.csv", encoding="utf-8") as f:
        gaps = {r["method"]: float(r["mean_gap"]) for r in csv.DictReader(f)}
    greedy, greedy_2opt = gaps["greedy edge"], gaps["greedy edge + 2-opt"]

    rows = []
    with open(out_dir / "edges.csv", encoding="utf-8") as f:
        edges = list(csv.DictReader(f))
    for e in edges:
        if e["group"] in SKIPPED_GROUPS:
            continue
        name = e["heatmap"]
        for method in (f"greedy + {name}", f"greedy + {name} + 2-opt"):
            if method not in gaps:
                raise KeyError(f"{out_dir / 'tours.csv'} has no row '{method}'")
        row = {"n": n, "heatmap": name, "group": e["group"], "learned": e["group"] not in NON_LEARNED}
        for m in METRICS:
            row[m] = float(e[m]) if e[m] != "" else None
        row["gap_greedy"] = gaps[f"greedy + {name}"]
        row["gap_2opt"] = gaps[f"greedy + {name} + 2-opt"]
        row["gain_greedy"] = 1.0 - row["gap_greedy"] / greedy
        row["gain_2opt"] = 1.0 - row["gap_2opt"] / greedy_2opt
        rows.append(row)
    return rows


def load_all(sizes=SIZES) -> list[dict]:
    return [row for n in sizes for row in load_heatmaps(n)]


def exact_permutation_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided exact p-value of Spearman's rho, enumerating every permutation of y's ranks."""
    rx, ry = rankdata(x), rankdata(y)
    rx = (rx - rx.mean()) / np.linalg.norm(rx - rx.mean())
    perms = np.array(list(permutations(ry)))
    perms = perms - perms.mean(axis=1, keepdims=True)
    rhos = perms @ rx / np.linalg.norm(perms, axis=1)
    observed = abs(rhos[0])  # the identity permutation comes first
    return float(np.mean(np.abs(rhos) >= observed - 1e-12))


def correlate(x, y) -> dict | None:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    result = spearmanr(x, y)
    p = exact_permutation_p(x, y) if len(x) <= EXACT_P_MAX_POINTS else float(result.pvalue)
    return {"rho": float(result.statistic), "p": p, "N": len(x)}


def within_n_ranks(rows: list[dict], column: str) -> list[float]:
    """Rank a column inside each n and rescale to (0, 1), so every size spans the same range."""
    by_n = defaultdict(list)
    for i, r in enumerate(rows):
        by_n[r["n"]].append(i)
    out = [0.0] * len(rows)
    for idx in by_n.values():
        ranks = rankdata([rows[i][column] for i in idx])
        for i, rank in zip(idx, ranks):
            out[i] = (rank - 0.5) / len(idx)
    return out


def raw(rows, metric, gain):
    rows = [r for r in rows if r[metric] is not None]
    return correlate([r[metric] for r in rows], [r[gain] for r in rows])


def ranked(rows, metric, gain):
    rows = [r for r in rows if r[metric] is not None]
    return correlate(within_n_ranks(rows, metric), within_n_ranks(rows, gain))


def correlations(rows: list[dict]) -> dict:
    """Spearman ρ for every (metric, gain) under every view used in the report."""
    neural = [r for r in rows if r["learned"]]
    n20 = [r for r in rows if r["n"] == 20]
    n20_neural = [r for r in n20 if r["learned"]]
    n20_working = [r for r in n20_neural if r["group"] not in COLLAPSED_N20]
    out = {}
    for metric in METRICS:
        for gain in GAINS:
            c = {n: raw([r for r in rows if r["n"] == n], metric, gain) for n in SIZES}
            c["pooled"] = raw(rows, metric, gain)
            c["ranked"] = ranked(rows, metric, gain)
            c["ranked_neural"] = ranked(neural, metric, gain)
            c["n20_neural"] = raw(n20_neural, metric, gain)
            c["n20_working"] = raw(n20_working, metric, gain)
            out[(metric, gain)] = c
    return out


def fmt_p(p: float) -> str:
    return "<1e-4" if p < 1e-4 else f"{p:.2g}"


def fmt_cell(c: dict | None) -> str:
    if c is None:
        return "–"
    mark = "*" if c["N"] < FEW_POINTS else ""
    return f"{c['rho']:+.2f} (p {fmt_p(c['p'])}, N {c['N']}{mark})"


def configuration_table(rows: list[dict]) -> list[str]:
    """Mean over seeds per configuration, to read the correlations against."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["n"], r["group"])].append(r)
    lines = ["| n | heatmap | points | AP | R@5 | length ratio | F1 | gain greedy % | gain + 2-opt % |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (n, group), rs in groups.items():
        f1 = [r["f1"] for r in rs if r["f1"] is not None]
        mean = lambda k: np.mean([r[k] for r in rs])  # noqa: E731
        lines.append(f"| {n} | {group} | {len(rs)} | {mean('AP'):.3f} | {mean('R@5'):.3f} | {mean('len_ratio'):.3f} | "
                     + (f"{np.mean(f1):.3f}" if f1 else "")
                     + f" | {100 * mean('gain_greedy'):.1f} | {100 * mean('gain_2opt'):.1f} |")
    return lines


def reading(rows: list[dict], corr: dict) -> str:
    def rho(metric, view, gain="gain_greedy"):
        return f"{corr[(metric, gain)][view]['rho']:+.2f}"

    def cell(metric, view, gain="gain_greedy"):
        c = corr[(metric, gain)][view]
        return f"ρ = {c['rho']:+.2f}, p = {fmt_p(c['p'])}, N = {c['N']}"

    def mean_of(n, group, key):
        return np.mean([r[key] for r in rows if r["n"] == n and r["group"] == group])

    with open(RESULTS_DIR / "n_50" / "edges.csv", encoding="utf-8") as f:
        n50_distance = next(r for r in csv.DictReader(f) if r["group"] == "distance")
    n50_complete = sorted((r for r in rows if r["n"] == 50 and r["group"] == "graphconv, complete"),
                          key=lambda r: -r["gain_greedy"])[:2]
    n50_knn = [100 * r["gain_greedy"] for r in rows if r["n"] == 50 and r["group"] == "graphconv, kNN k=10"]
    working_2opt = [corr[(m, "gain_2opt")]["n20_working"] for m in METRICS]
    return (
        "Only coarsely. Pooled over all sizes every edge metric correlates strongly with the greedy gain "
        f"(raw ρ from {rho('AP', 'pooled')} for AP to {rho('R@5', 'pooled')} for R@5), but that mostly "
        "reflects n: GraphConv on the complete graph has a mean AP of "
        f"{mean_of(10, 'graphconv, complete', 'AP'):.2f} and removes {100 * mean_of(10, 'graphconv, complete', 'gain_greedy'):.0f}% "
        f"of the greedy gap at n = 10, against {mean_of(100, 'graphconv, kNN k=10', 'AP'):.2f} and "
        f"{100 * mean_of(100, 'graphconv, kNN k=10', 'gain_greedy'):.0f}% for the kNN-graph model at n = 100. "
        f"Ranked within each size, the correlation with the greedy gain drops to {rho('AP', 'ranked')} for AP, "
        f"while R@5 ({rho('R@5', 'ranked')}) and the length ratio ({rho('len_ratio', 'ranked')}) hold up better. "
        "Even the within-size link is carried by one split, collapsed against working models, rather than a "
        f"fine ordering: at n = 20, AP and the greedy gain correlate at {cell('AP', 20)} over all heatmaps, but "
        f"at {cell('AP', 'n20_working')} among the neural runs that did not collapse to edge length; only R@5 "
        f"keeps a clear link there ({cell('R@5', 'n20_working')}). At n = 50 and n = 100 the AP correlation "
        f"is negative ({rho('AP', 50)} and {rho('AP', 100)}), on only 8 and 5 points: kNN rank has the highest "
        "AP at both sizes but a smaller greedy gain than every neural run except one collapsed seed at n = 50, "
        "and at n = 50 two complete-graph seeds have an AP barely above distance only "
        f"({n50_complete[0]['AP']:.3f} and {n50_complete[1]['AP']:.3f} against {float(n50_distance['AP']):.3f}) yet the "
        f"largest greedy gains ({100 * n50_complete[0]['gain_greedy']:.1f}% and {100 * n50_complete[1]['gain_greedy']:.1f}%, "
        f"against {min(n50_knn):.1f}–{max(n50_knn):.1f}% for the kNN-graph seeds); their length ratios "
        f"({n50_complete[0]['len_ratio']:.2f} and {n50_complete[1]['len_ratio']:.2f} against "
        f"{float(n50_distance['len_ratio']):.2f}) do show that they learned more than edge length. Ranked within each size, every link is weaker after 2-opt (AP {rho('AP', 'ranked', 'gain_2opt')}, "
        f"R@5 {rho('R@5', 'ranked', 'gain_2opt')}), and among the working neural runs at n = 20 no metric predicts "
        f"the 2-opt gain (|ρ| ≤ {max(abs(c['rho']) for c in working_2opt):.2f}, p ≥ {min(c['p'] for c in working_2opt):.2f}). "
        "In short, edge metrics mostly separate a model that learned only edge length from one that learned more, "
        "but among working models they do not tell which heatmap guides greedy best: the tours have to be evaluated."
    )


def write_markdown(path: Path, rows: list[dict], corr: dict) -> None:
    counts = {n: sum(r["n"] == n for r in rows) for n in SIZES}
    neural = {n: sum(r["n"] == n and r["learned"] for r in rows) for n in SIZES}
    pairs = [(m, g) for m in METRICS for g in GAINS]

    lines = [
        "# Does edge-prediction accuracy predict tour quality?", "",
        "Source: the committed `results/n_<N>/edges.csv` and `tours.csv` (test split). One point per heatmap: "
        "kNN rank, SoftDist and every neural run (each seed is a point). The distance-only heatmap is left out, "
        "because greedy on it is plain greedy edge. "
        "Gain = share of the classical gap the heatmap removes: gain greedy = 1 − gap(greedy + heatmap) / gap(greedy edge), "
        "gain + 2-opt = 1 − gap(greedy + heatmap + 2-opt) / gap(greedy edge + 2-opt). "
        "ρ = Spearman rank correlation, p = two-sided p-value, N = number of points. "
        "Points per n: " + ", ".join(f"n = {n}: {counts[n]} ({neural[n]} neural)" for n in SIZES) + ". "
        "F1 exists for neural runs only. "
        f"\\* marks N < {FEW_POINTS}: too few points to read much into the value. With N ≤ {EXACT_P_MAX_POINTS} "
        "p is the exact permutation p-value (with N = 3, even ρ = ±1 gives p = 0.33). "
        "Seeds of one configuration are not independent, so every p-value here is optimistic.", "",
        "## Reading", "", reading(rows, corr), "",
        "## Pooled over n", "",
        "“raw” correlates the values as they are, which mixes sizes. “ranked within n” first ranks each column "
        "inside each n and rescales the ranks to (0, 1), so it asks only whether a heatmap that is better on the "
        "metric at its own size also removes more of the gap. The last column does the same for neural runs only.", "",
        "| metric | gain | raw | ranked within n | ranked within n, neural only |",
        "| --- | --- | --- | --- | --- |",
    ]
    for m, g in pairs:
        c = corr[(m, g)]
        lines.append(f"| {METRIC_LABELS[m]} | {GAIN_LABELS[g]} | {fmt_cell(c['pooled'])} | "
                     f"{fmt_cell(c['ranked'])} | {fmt_cell(c['ranked_neural'])} |")

    lines += ["", "## Per n", "",
              "| metric | gain | " + " | ".join(f"n = {n}" for n in SIZES) + " |",
              "| --- | --- |" + " --- |" * len(SIZES)]
    for m, g in pairs:
        lines.append(f"| {METRIC_LABELS[m]} | {GAIN_LABELS[g]} | " + " | ".join(fmt_cell(corr[(m, g)][n]) for n in SIZES) + " |")

    lines += ["", "## Robustness at n = 20", "",
              "n = 20 is the only size with enough runs to drop some. “working” leaves out the six runs whose heatmap "
              "collapsed to edge length (" + " and ".join(f"“{g}”" for g in COLLAPSED_N20)
              + "; FINDINGS 1 and 5).", "",
              "| metric | gain | all heatmaps | neural runs | working neural runs |",
              "| --- | --- | --- | --- | --- |"]
    for m, g in pairs:
        c = corr[(m, g)]
        lines.append(f"| {METRIC_LABELS[m]} | {GAIN_LABELS[g]} | {fmt_cell(c[20])} | "
                     f"{fmt_cell(c['n20_neural'])} | {fmt_cell(c['n20_working'])} |")

    lines += ["", "## Heatmaps (mean over seeds)", "",
              "Per-run values are in `edge_vs_tour.csv`.", ""] + configuration_table(rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["n", "heatmap", "group", "learned"] + METRICS + ["gap_greedy", "gap_2opt"] + GAINS
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if r[k] is None else r[k]) for k in fields})


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rows = load_all()
    corr = correlations(rows)
    write_csv(RESULTS_DIR / "edge_vs_tour.csv", rows)
    write_markdown(RESULTS_DIR / "edge_vs_tour.md", rows, corr)
    print(f"Saved {RESULTS_DIR / 'edge_vs_tour.md'} and edge_vs_tour.csv ({len(rows)} heatmaps)")


if __name__ == "__main__":
    main()
