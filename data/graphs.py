"""
PyG graphs built from raw instances (points + reference tour).

Two graph types:
    complete  every ordered pair (i, j), i != j  (the coursework setting)
    knn       (i, j) where j is among the k nearest neighbours of i or vice versa

Both store directed edges in both directions with
    x          [n, node_dim]   node features
    edge_attr  [E, edge_dim]   edge features
    y          [E]             1 if the undirected edge is in the reference tour

Feature sets (s = the instance's mean nearest-neighbour distance):

    name         node features                 edge features of (i, j)
    raw          x, y                          dx, dy, d                (the coursework setting)
    scaled       x, y                          dx/s, dy/s, d/s
    rel_noranks  d_nn1/s, d_nn2/s, d_nn3/s     dx/s, dy/s, d/s
    rel          d_nn1/s, d_nn2/s, d_nn3/s     dx/s, dy/s, d/s, 1/rank_i(j), 1/rank_j(i)
    inv          d_nn1/s, d_nn2/s, d_nn3/s     d/s, 1/rank_i(j), 1/rank_j(i)

d_nnK is the distance from the node to its K-th nearest neighbour and rank_i(j) is the
position of j among the neighbours of i sorted by distance (1 = nearest). What stays the same
when the instance is transformed:
    scaled        the edge features, under rescaling (the nodes still carry coordinates)
    rel_noranks,
    rel           all features, under shifting and rescaling
    inv           all features, under shifting, rescaling, rotation and reflection
"""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from data.solvers import distance_matrix
from heuristics.scores import mean_nn_distance

# feature set -> (node feature size, edge feature size)
FEATURE_DIMS = {
    "raw": (2, 3),
    "scaled": (2, 3),
    "rel_noranks": (3, 3),
    "rel": (3, 5),
    "inv": (3, 3),
}


def tour_adjacency(tour: np.ndarray) -> np.ndarray:
    n = len(tour)
    adj = np.zeros((n, n), dtype=bool)
    nxt = np.roll(tour, -1)
    adj[tour, nxt] = True
    adj[nxt, tour] = True
    return adj


def knn_mask(dist: np.ndarray, k: int) -> np.ndarray:
    n = dist.shape[0]
    k = min(k, n - 1)
    d = dist + np.diag(np.full(n, np.inf))
    nearest = np.argsort(d, axis=1)[:, :k]
    mask = np.zeros((n, n), dtype=bool)
    mask[np.repeat(np.arange(n), k), nearest.ravel()] = True
    return mask | mask.T


def edge_mask(dist: np.ndarray, graph: str, k: int | None) -> np.ndarray:
    n = dist.shape[0]
    if graph == "complete":
        return ~np.eye(n, dtype=bool)
    if graph == "knn":
        if k is None:
            raise ValueError("knn graph needs k")
        return knn_mask(dist, k)
    raise ValueError(f"unknown graph type: {graph}")


def neighbour_ranks(dist: np.ndarray) -> np.ndarray:
    """rank[i, j] = position of j among the other nodes sorted by distance from i (1 = nearest)."""
    n = dist.shape[0]
    d = dist + np.diag(np.full(n, np.inf))
    rank = np.empty((n, n))
    rank[np.arange(n)[:, None], np.argsort(d, axis=1)] = np.arange(1, n + 1)
    return rank


def node_edge_features(points: np.ndarray, dist: np.ndarray, src: np.ndarray, dst: np.ndarray,
                       features: str = "raw") -> tuple[np.ndarray, np.ndarray]:
    if features not in FEATURE_DIMS:
        raise ValueError(f"unknown feature set: {features}")
    delta = points[dst] - points[src]
    d = dist[src, dst]
    if features == "raw":
        return points, np.column_stack([delta, d])

    scale = mean_nn_distance(dist)
    if features == "scaled":
        return points, np.column_stack([delta, d]) / scale

    n = dist.shape[0]
    nearest = np.sort(dist + np.diag(np.full(n, np.inf)), axis=1)[:, :3] / scale
    if features == "rel_noranks":
        return nearest, np.column_stack([delta, d]) / scale

    rank = neighbour_ranks(dist)
    ranks = np.column_stack([1.0 / rank[src, dst], 1.0 / rank[dst, src]])
    if features == "rel":
        return nearest, np.column_stack([delta / scale, d / scale, ranks])
    return nearest, np.column_stack([d / scale, ranks])  # inv


def build_graph(points: np.ndarray, tour: np.ndarray, graph: str = "complete", k: int | None = None,
                features: str = "raw") -> Data:
    dist = distance_matrix(points)
    src, dst = np.nonzero(edge_mask(dist, graph, k))
    x, edge_attr = node_edge_features(points, dist, src, dst, features)
    y = tour_adjacency(tour)[src, dst]

    data = Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=torch.tensor(np.stack([src, dst]), dtype=torch.long),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
        y=torch.tensor(y, dtype=torch.float32),
    )
    data.num_nodes = len(points)
    return data


def build_graphs(split: dict[str, np.ndarray], graph: str = "complete", k: int | None = None,
                 features: str = "raw") -> list[Data]:
    return [build_graph(p, t, graph, k, features) for p, t in zip(split["points"], split["tours"])]


def tour_edge_coverage(split: dict[str, np.ndarray], graph: str, k: int | None) -> float:
    """Share of reference-tour edges present in the graph (upper bound for kNN methods)."""
    covered = total = 0
    for points, tour in zip(split["points"], split["tours"]):
        adj = tour_adjacency(tour)
        mask = edge_mask(distance_matrix(points), graph, k)
        covered += int((adj & mask).sum())
        total += int(adj.sum())
    return covered / total
