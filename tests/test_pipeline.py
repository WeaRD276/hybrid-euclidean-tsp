from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data.graphs import FEATURE_DIMS, build_graph, knn_mask, neighbour_ranks, tour_adjacency
from data.solvers import distance_matrix, solve_held_karp, solve_lkh, tour_length
from heuristics.classical import farthest_insertion, greedy_edge, nearest_neighbour, two_opt
from heuristics.greedy_tour import greedy_tour
from heuristics.scores import fused_score, knn_rank_heatmap, prob_matrix
from data.graph_builder import TSPGraphData
from experiments.generalization import tour_composition
from train import build_model, config_label, predict_heatmaps, run_name


def instance(n, seed=0):
    points = np.random.default_rng(seed).random((n, 2))
    return points, distance_matrix(points)


def is_tour(tour, n):
    return sorted(tour.tolist()) == list(range(n))


@pytest.mark.parametrize("seed", range(20))
def test_lkh_matches_held_karp(seed):
    points, dist = instance(10, seed)
    assert tour_length(dist, solve_lkh(points)) == pytest.approx(tour_length(dist, solve_held_karp(points)))


@pytest.mark.parametrize("heuristic", [greedy_edge, nearest_neighbour, farthest_insertion])
def test_heuristics_return_valid_tours(heuristic):
    for seed in range(10):
        _, dist = instance(25, seed)
        assert is_tour(heuristic(dist), 25)


def test_two_opt_never_worse():
    for seed in range(10):
        _, dist = instance(30, seed)
        start = nearest_neighbour(dist)
        improved = two_opt(dist, start)
        assert is_tour(improved, 30)
        assert tour_length(dist, improved) <= tour_length(dist, start) + 1e-12


def test_greedy_matches_coursework_implementation():
    points, dist = instance(9, 3)
    graph = TSPGraphData.from_points(points.tolist())
    _, old_length = greedy_tour(graph, graph.edge_attr[:, 2])
    assert tour_length(dist, greedy_edge(dist)) == pytest.approx(old_length)


def test_lambda_zero_is_plain_greedy():
    _, dist = instance(20, 1)
    heat = knn_rank_heatmap(dist)
    for mode in ("raw", "norm"):
        hybrid = greedy_edge(dist, fused_score(dist, heat, 0.0, mode))
        assert tour_length(dist, hybrid) == pytest.approx(tour_length(dist, greedy_edge(dist)))


def test_perfect_heatmap_recovers_reference_tour():
    points, dist = instance(15, 2)
    tour = solve_lkh(points)
    heat = tour_adjacency(tour).astype(float)
    hybrid = greedy_edge(dist, fused_score(dist, heat, 1e6, "raw"))
    assert tour_length(dist, hybrid) == pytest.approx(tour_length(dist, tour))


def test_graph_labels_and_prob_matrix_symmetry():
    points, dist = instance(12, 4)
    tour = solve_lkh(points)
    for graph, k in (("complete", None), ("knn", 4)):
        data = build_graph(points, tour, graph, k)
        ei = data.edge_index.numpy()
        assert data.y.sum().item() <= 2 * 12
        P = prob_matrix(12, ei, np.random.default_rng(0).random(ei.shape[1]))
        assert np.allclose(P, P.T)
    assert knn_mask(dist, 4).sum(axis=1).min() >= 4


def test_candidate_two_opt():
    from heuristics.classical import candidate_mask

    for seed in range(5):
        _, dist = instance(30, seed)
        start = greedy_edge(dist)
        full = two_opt(dist, start)
        cands = candidate_mask(knn_rank_heatmap(dist), 3)
        restricted = two_opt(dist, start, candidates=cands)
        assert is_tour(restricted, 30)
        assert tour_length(dist, restricted) <= tour_length(dist, start) + 1e-12
        everything = two_opt(dist, start, candidates=np.ones((30, 30), dtype=bool))
        assert tour_length(dist, everything) == pytest.approx(tour_length(dist, full))



def test_candidate_only_two_opt_matches_masked_two_opt():
    from heuristics.classical import candidate_mask, two_opt_candidates

    for n, k, seed in [(12, 2, 0), (30, 3, 1), (50, 5, 2), (60, 8, 3)]:
        points, dist = instance(n, seed)
        start = greedy_edge(dist)
        for heat in (knn_rank_heatmap(dist), np.random.default_rng(seed).random((n, n))):
            cands = candidate_mask(heat, k)
            masked, sparse = {}, {}
            expected = two_opt(dist, start, candidates=cands, stats=masked)
            assert np.array_equal(two_opt_candidates(dist, start, cands, stats=sparse), expected)
            assert sparse["moves"] == masked["moves"]
            assert sparse["evaluated"] < masked["evaluated"]
    # with every pair a candidate the search is plain 2-opt
    _, dist = instance(25, 4)
    start = greedy_edge(dist)
    assert np.array_equal(two_opt_candidates(dist, start, np.ones((25, 25), dtype=bool)), two_opt(dist, start))

# ---------------- feature sets, GINE and size generalisation ----------------

def _features(points, name):
    data = build_graph(points, np.arange(len(points)), "knn", 5, name)
    return data.x.numpy(), data.edge_attr.numpy()


@pytest.mark.parametrize("name", sorted(FEATURE_DIMS))
def test_feature_set_sizes(name):
    points, _ = instance(15, 1)
    x, edge_attr = _features(points, name)
    assert (x.shape[1], edge_attr.shape[1]) == FEATURE_DIMS[name]
    assert np.isfinite(x).all() and np.isfinite(edge_attr).all()


def test_feature_sets_are_invariant_as_documented():
    points, _ = instance(15, 2)
    angle = 0.7
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    moved = {"shift": points + [3.0, -1.0], "scale": 2.5 * points, "rotate": points @ rotation.T}
    unchanged = {
        "raw": set(),
        "scaled": set(),
        "rel_noranks": {"shift", "scale"},
        "rel": {"shift", "scale"},
        "inv": {"shift", "scale", "rotate"},
    }
    for name, expected in unchanged.items():
        x, edge_attr = _features(points, name)
        for move, new_points in moved.items():
            new_x, new_edge_attr = _features(new_points, name)
            same = np.allclose(x, new_x, atol=1e-4) and np.allclose(edge_attr, new_edge_attr, atol=1e-4)
            assert same == (move in expected), (name, move)

    # "scaled" keeps the coordinates, but its edge features do not depend on the scale
    assert np.allclose(_features(points, "scaled")[1], _features(moved["scale"], "scaled")[1], atol=1e-4)


def test_neighbour_ranks_match_knn_rank_heatmap():
    _, dist = instance(12, 5)
    rank = neighbour_ranks(dist)
    assert sorted(rank[0, 1:].tolist()) == list(range(1, 12))
    heat = (1.0 / rank + 1.0 / rank.T) / 2.0
    np.fill_diagonal(heat, 0.0)
    assert np.allclose(heat, knn_rank_heatmap(dist))


def test_run_names_keep_the_old_form_for_raw_features():
    from argparse import Namespace

    args = Namespace(n=20, model="gine", graph="knn", k=10, features="raw", hidden=64,
                     train_size=None, epochs=30, seed=1)
    assert run_name(args) == "n20_gine_knn10_h64_s1"
    assert config_label(args) == "gine, kNN k=10"
    args.features = "rel"
    assert run_name(args) == "n20_gine_knn10_rel_h64_s1"
    assert config_label(args) == "gine, kNN k=10, rel features"


@pytest.mark.parametrize("model", ["graphconv", "gine", "gatv2e"])
def test_a_model_runs_on_other_sizes(model):
    """The weights do not depend on n, which is what size generalisation relies on."""
    torch.manual_seed(0)
    net = build_model(model, "rel", hidden=16)
    for n in (12, 30):
        graphs = [build_graph(instance(n, seed)[0], np.arange(n), "knn", 5, "rel") for seed in range(3)]
        heats = predict_heatmaps(net, graphs, n)
        assert heats.shape == (3, n, n)
        assert np.allclose(heats, heats.transpose(0, 2, 1))
        assert heats.min() >= 0.0 and heats.max() <= 1.0


def test_tour_composition_adds_up_to_the_gap():
    dists, adjs, tours, gaps = [], [], [], []
    for seed in range(10):
        points, dist = instance(30, seed)
        reference, tour = solve_lkh(points), nearest_neighbour(dist)
        dists.append(dist)
        adjs.append(tour_adjacency(reference))
        tours.append(tour)
        gaps.append(100.0 * (tour_length(dist, tour) / tour_length(dist, reference) - 1.0))
    split = SimpleNamespace(dists=dists, adjs=adjs)

    parts = tour_composition(split, tours, longest=30)  # every other edge counted: the whole gap
    assert parts["longest_gap"] == pytest.approx(np.mean(gaps))
    assert 0.0 < parts["optimal_edges"] < 100.0 and parts["other_length"] > parts["left_out"]
    # the three longest of the other edges carry more than an even share of the gap
    assert tour_composition(split, tours, longest=3)["longest_gap"] > 3 / 30 * np.mean(gaps)

    same = tour_composition(split, [solve_lkh(instance(30, seed)[0]) for seed in range(10)])
    assert same["optimal_edges"] == pytest.approx(100.0) and same["longest_gap"] == 0.0

