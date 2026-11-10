"""
Thesis figures from the committed result tables (vector PDF).

Example:
    python -m experiments.make_figures

Reads results/n_<N>/tours.csv, edges.csv and results/n_20/lambda_sweep.csv; trains and runs
nothing. Writes to results/figures/:
  gap_vs_n.pdf               mean test gap vs n for greedy edge, farthest insertion,
                             greedy + SoftDist and greedy + GraphConv; construction on the left,
                             after 2-opt on the right. Error bars: 95% bootstrap CI of a single
                             row, std over seeds for GraphConv.
  gain_vs_n.pdf              share of the greedy gap removed by each heatmap vs n
  edge_vs_tour_scatter.pdf   AP against the greedy gain, one point per heatmap
  lambda_sweep_n20.pdf       validation gap vs λ (raw score d − λ·p) at n = 20

"GraphConv" is the better graph type at each size, as in FINDINGS 7: the complete graph at
n = 10 and 20, the kNN graph (k = 10) at n = 50 and 100; its points are the mean of 3 seeds.
Every series has its own marker and line style, so the figures stay readable in grayscale.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

from experiments.edge_vs_tour import RESULTS_DIR, SIZES, load_all  # noqa: E402

FIG_DIR = RESULTS_DIR / "figures"
GRAPHCONV_GROUP = {10: "graphconv, complete", 20: "graphconv, complete",
                   50: "graphconv, kNN k=10", 100: "graphconv, kNN k=10"}
LAMBDA_SEEDS = [f"n20_graphconv_complete_h64_s{s}" for s in range(3)]

INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
# One style per entity, the same in every figure. Hues are slots 1-3 of the validated
# categorical palette; baselines are neutral. Marker and dash pattern carry identity in print.
STYLE = {
    "GraphConv":          dict(color="#2a78d6", marker="o", linestyle="-"),
    "SoftDist":           dict(color="#eb6834", marker="s", linestyle=(0, (5, 2))),
    "kNN rank":           dict(color="#1baf7a", marker="^", linestyle=(0, (5, 1.5, 1, 1.5))),
    "greedy edge":        dict(color=INK_2, marker="v", linestyle=(0, (1, 1.5))),
    "farthest insertion": dict(color=MUTED, marker="D", linestyle=(0, (8, 2))),
}
# Ordinal blue ramp (light → dark) for n, and for the three seeds in the λ sweep.
N_COLORS = {10: "#86b6ef", 20: "#3987e5", 50: "#1c5cab", 100: "#0d366b"}
SEED_STYLE = [dict(color="#6da7ec", marker="o"), dict(color="#2a78d6", marker="D"), dict(color="#0d366b", marker="X")]


def setup() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.5, "lines.markersize": 5, "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.7,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Saved {FIG_DIR / name}")


def n_axis(ax) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(SIZES))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(n) for n in SIZES])
    ax.set_xlim(8.5, 118)
    ax.set_xlabel("number of cities n")


def read_tours(n: int) -> dict[str, dict]:
    with open(RESULTS_DIR / f"n_{n}" / "tours.csv", encoding="utf-8") as f:
        return {r["method"]: r for r in csv.DictReader(f)}


def graphconv_runs(rows: list[dict], n: int) -> list[dict]:
    return [r for r in rows if r["n"] == n and r["group"] == GRAPHCONV_GROUP[n]]


def gap_series(rows: list[dict], two_opt: bool) -> dict[str, tuple[list, list, list]]:
    """Per method: (mean, lower error, upper error) for each n."""
    suffix = " + 2-opt" if two_opt else ""
    single = {"greedy edge": "greedy edge", "farthest insertion": "farthest insertion",
              "SoftDist": "greedy + SoftDist (no learning)"}
    out = defaultdict(lambda: ([], [], []))
    for n in SIZES:
        tours = read_tours(n)
        for name, method in single.items():
            r = tours[method + suffix]
            mean, lo, hi = float(r["mean_gap"]), float(r["ci_low"]), float(r["ci_high"])
            for lst, v in zip(out[name], (mean, mean - lo, hi - mean)):
                lst.append(v)
        gaps = [r["gap_2opt" if two_opt else "gap_greedy"] for r in graphconv_runs(rows, n)]
        for lst, v in zip(out["GraphConv"], (np.mean(gaps), np.std(gaps), np.std(gaps))):
            lst.append(v)
    return out


def errorbar(ax, x, mean, lo, hi, style, label=None) -> None:
    ax.errorbar(x, mean, yerr=[lo, hi], label=label, capsize=2, elinewidth=0.8, capthick=0.8, **style)


def gap_vs_n(rows: list[dict]) -> None:
    labels = {"greedy edge": "greedy edge", "farthest insertion": "farthest insertion",
              "SoftDist": "greedy + SoftDist", "GraphConv": "greedy + GraphConv"}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7))
    for ax, two_opt, title in zip(axes, (False, True), ("Construction", "After 2-opt")):
        for name, (mean, lo, hi) in gap_series(rows, two_opt).items():
            errorbar(ax, SIZES, mean, lo, hi, STYLE[name], labels[name])
        n_axis(ax)
        ax.set_title(title)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("mean test gap over LKH (%)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), handlelength=2.6)
    fig.tight_layout()
    save(fig, "gap_vs_n.pdf")


def gain_vs_n(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for name, group, label in (("GraphConv", None, "greedy + GraphConv"),
                               ("SoftDist", "SoftDist", "greedy + SoftDist"),
                               ("kNN rank", "kNN rank", "greedy + kNN rank")):
        means, stds = [], []
        for n in SIZES:
            runs = graphconv_runs(rows, n) if group is None else [r for r in rows if r["n"] == n and r["group"] == group]
            gains = [100 * r["gain_greedy"] for r in runs]
            means.append(np.mean(gains))
            stds.append(np.std(gains))
        errorbar(ax, SIZES, means, stds, stds, STYLE[name], label)
    n_axis(ax)
    ax.set_ylim(0, 100)
    ax.set_ylabel("share of the greedy gap removed (%)")
    ax.legend(loc="upper right", handlelength=2.6)
    fig.tight_layout()
    save(fig, "gain_vs_n.pdf")


def edge_vs_tour_scatter(rows: list[dict]) -> None:
    markers = {"kNN rank": STYLE["kNN rank"]["marker"], "SoftDist": STYLE["SoftDist"]["marker"]}
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    # Larger n first, so the smaller, lighter points are drawn on top.
    for r in sorted(rows, key=lambda r: -r["n"]):
        ax.scatter(r["AP"], 100 * r["gain_greedy"], s=34 if r["learned"] else 46,
                   marker=markers.get(r["group"], "o"), color=N_COLORS[r["n"]],
                   edgecolors="white", linewidths=0.7, zorder=3)
    ax.set_xlabel("average precision of the heatmap (AP)")
    ax.set_ylabel("share of the greedy gap removed (%)")
    ax.set_ylim(-3, 90)
    sizes = [Line2D([], [], linestyle="", marker="o", markersize=6, color=c, label=f"n = {n}")
             for n, c in N_COLORS.items()]
    kinds = [Line2D([], [], linestyle="", marker=m, markersize=6, color=MUTED, label=label)
             for m, label in (("o", "neural run"), (markers["kNN rank"], "kNN rank (no learning)"),
                              (markers["SoftDist"], "SoftDist (no learning)"))]
    ax.add_artist(ax.legend(handles=sizes, loc="upper left", handletextpad=0.3, borderaxespad=0.2))
    ax.legend(handles=kinds, loc="lower right", handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout()
    save(fig, "edge_vs_tour_scatter.pdf")


def lambda_sweep_n20() -> None:
    with open(RESULTS_DIR / "n_20" / "lambda_sweep.csv", encoding="utf-8") as f:
        sweep = [r for r in csv.DictReader(f) if r["mode"] == "raw"]
    curves = defaultdict(list)
    for r in sweep:
        curves[r["heatmap"]].append((float(r["lambda"]), float(r["val_gap_pct"])))

    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    plain = {g for name in ["SoftDist (no learning)"] + LAMBDA_SEEDS for lam, g in curves[name] if lam == 0}
    assert len(plain) == 1, "λ = 0 should give plain greedy for every heatmap"
    ax.axhline(plain.pop(), color=MUTED, linewidth=1.0, linestyle=(0, (1, 1.5)), label="λ = 0 (plain greedy edge)")
    series = [("SoftDist (no learning)", "greedy + SoftDist", STYLE["SoftDist"])]
    series += [(name, f"greedy + GraphConv, seed {i}", SEED_STYLE[i] | {"linestyle": "-"})
               for i, name in enumerate(LAMBDA_SEEDS)]
    for name, label, style in series:
        points = sorted(p for p in curves[name] if p[0] > 0)
        if not points:
            raise KeyError(f"lambda_sweep.csv has no raw rows for '{name}'")
        ax.plot([p[0] for p in points], [p[1] for p in points], label=label, **style)
    ax.set_xscale("log")
    ax.set_xlabel("fusion weight λ in d − λ·p (log scale)")
    ax.set_ylabel("validation gap over LKH (%)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left", handlelength=2.6)
    fig.tight_layout()
    save(fig, "lambda_sweep_n20.pdf")


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    setup()
    rows = load_all()
    gap_vs_n(rows)
    gain_vs_n(rows)
    edge_vs_tour_scatter(rows)
    lambda_sweep_n20()


if __name__ == "__main__":
    main()
