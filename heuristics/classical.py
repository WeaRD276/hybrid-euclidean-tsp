"""
Classical construction and improvement heuristics on a distance matrix.

All functions return a tour as a node order (np.ndarray of length n).
"""
from __future__ import annotations

import numpy as np


class DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, v: int) -> int:
        while self.parent[v] != v:
            self.parent[v] = self.parent[self.parent[v]]
            v = self.parent[v]
        return v

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def edges_to_tour(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    neighbours = [[] for _ in range(n)]
    for u, v in edges:
        neighbours[u].append(v)
        neighbours[v].append(u)

    tour = [0]
    prev, cur = -1, 0
    for _ in range(n - 1):
        a, b = neighbours[cur]
        prev, cur = cur, (b if a == prev else a)
        tour.append(cur)
    return np.asarray(tour, dtype=np.int64)


def greedy_edge(dist: np.ndarray, score: np.ndarray | None = None) -> np.ndarray:
    """
    Greedy edge matching: take undirected edges in increasing score order and keep
    an edge if both endpoints have degree < 2 and it closes no premature cycle.
    Ties in score are broken by distance, so score = dist gives plain greedy.
    """
    n = dist.shape[0]
    if score is None:
        score = dist

    iu, ju = np.triu_indices(n, k=1)
    order = np.lexsort((dist[iu, ju], score[iu, ju]))

    degree = np.zeros(n, dtype=np.int64)
    dsu = DSU(n)
    edges: list[tuple[int, int]] = []

    for idx in order:
        u, v = int(iu[idx]), int(ju[idx])
        if degree[u] >= 2 or degree[v] >= 2:
            continue
        closes_cycle = dsu.find(u) == dsu.find(v)
        if closes_cycle and len(edges) != n - 1:
            continue

        edges.append((u, v))
        degree[u] += 1
        degree[v] += 1
        if not closes_cycle:
            dsu.union(u, v)
        if len(edges) == n:
            break

    return edges_to_tour(n, edges)


def nearest_neighbour(dist: np.ndarray, start: int = 0) -> np.ndarray:
    n = dist.shape[0]
    visited = np.zeros(n, dtype=bool)
    tour = [start]
    visited[start] = True
    for _ in range(n - 1):
        d = np.where(visited, np.inf, dist[tour[-1]])
        nxt = int(np.argmin(d))
        tour.append(nxt)
        visited[nxt] = True
    return np.asarray(tour, dtype=np.int64)


def farthest_insertion(dist: np.ndarray) -> np.ndarray:
    n = dist.shape[0]
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    tour = [int(i), int(j)]
    in_tour = np.zeros(n, dtype=bool)
    in_tour[tour] = True
    # distance from every node to its nearest tour node
    closest = np.minimum(dist[i], dist[j])

    for _ in range(n - 2):
        candidate = int(np.argmax(np.where(in_tour, -np.inf, closest)))
        t = np.asarray(tour)
        nxt = np.roll(t, -1)
        cost = dist[t, candidate] + dist[candidate, nxt] - dist[t, nxt]
        pos = int(np.argmin(cost))
        tour.insert(pos + 1, candidate)
        in_tour[candidate] = True
        closest = np.minimum(closest, dist[candidate])

    return np.asarray(tour, dtype=np.int64)


def two_opt(
    dist: np.ndarray,
    tour: np.ndarray,
    max_iters: int = 10_000,
    candidates: np.ndarray | None = None,
    stats: dict | None = None,
) -> np.ndarray:
    """
    Best-improvement 2-opt until no improving move exists.

    candidates: optional symmetric boolean [n, n] matrix. When given, only moves that
    add at least one candidate edge are considered (a neighbour-list 2-opt). This version
    still computes every move and masks the others; two_opt_candidates gives the same
    tours and evaluates only the allowed moves.
    stats: optional dict that receives the number of moves made ("moves") and of moves
    evaluated ("evaluated").
    """
    tour = np.asarray(tour).copy()
    n = len(tour)
    moves = steps = 0
    for _ in range(max_iters):
        steps += 1
        a = tour
        b = np.roll(tour, -1)
        # delta[i, j]: replace edges (a_i, b_i), (a_j, b_j) by (a_i, a_j), (b_i, b_j)
        delta = (
            dist[a[:, None], a[None, :]]
            + dist[b[:, None], b[None, :]]
            - dist[a, b][:, None]
            - dist[a, b][None, :]
        )
        if candidates is not None:
            allowed = candidates[a[:, None], a[None, :]] | candidates[b[:, None], b[None, :]]
            delta = np.where(allowed, delta, 0.0)
        delta = np.triu(delta, k=2)
        delta[0, n - 1] = 0.0
        i, j = np.unravel_index(np.argmin(delta), delta.shape)
        if delta[i, j] >= -1e-10:
            break
        tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
        moves += 1
    if stats is not None:
        stats.update(moves=moves, evaluated=steps * (n * (n - 3) // 2))
    return tour


def two_opt_candidates(
    dist: np.ndarray,
    tour: np.ndarray,
    candidates: np.ndarray,
    max_iters: int = 10_000,
    stats: dict | None = None,
) -> np.ndarray:
    """
    The same search as two_opt(dist, tour, candidates=candidates), with the same moves and
    the same result, but each step evaluates only the moves that add a candidate edge:
    about 4 per candidate pair instead of all n (n - 3) / 2 moves.

    A move (i, j) replaces the tour edges (a_i, b_i) and (a_j, b_j) by (a_i, a_j) and
    (b_i, b_j), where a = tour and b_i = a_{i+1}. A candidate pair {u, v} is added as
    (a_i, a_j) when i, j are the positions of u and v, and as (b_i, b_j) when they are the
    positions before them. Ties go to the smallest (i, j), as in two_opt.
    """
    tour = np.asarray(tour).copy()
    n = len(tour)
    cu, cv = np.nonzero(np.triu(candidates, k=1))
    pos = np.empty(n, dtype=np.int64)
    moves = evaluated = 0
    for _ in range(max_iters):
        pos[tour] = np.arange(n)
        pu, pv = pos[cu], pos[cv]
        qu, qv = (pu - 1) % n, (pv - 1) % n
        i = np.concatenate([np.minimum(pu, pv), np.minimum(qu, qv)])
        j = np.concatenate([np.maximum(pu, pv), np.maximum(qu, qv)])
        valid = (j - i >= 2) & ~((i == 0) & (j == n - 1))
        i, j = i[valid], j[valid]
        evaluated += len(i)
        if len(i) == 0:
            break
        a_i, b_i = tour[i], tour[(i + 1) % n]
        a_j, b_j = tour[j], tour[(j + 1) % n]
        delta = dist[a_i, a_j] + dist[b_i, b_j] - dist[a_i, b_i] - dist[a_j, b_j]
        best = delta.min()
        if best >= -1e-10:
            break
        flat = np.where(delta == best, i * n + j, n * n).min()
        bi, bj = divmod(int(flat), n)
        tour[bi + 1 : bj + 1] = tour[bi + 1 : bj + 1][::-1]
        moves += 1
    if stats is not None:
        stats.update(moves=moves, evaluated=evaluated)
    return tour


def candidate_mask(heat: np.ndarray, k: int) -> np.ndarray:
    """Symmetric candidate set: j is a candidate of i if it is in i's top-k by heat, or vice versa."""
    n = heat.shape[0]
    h = heat - np.diag(np.full(n, np.inf))
    top = np.argsort(-h, axis=1, kind="stable")[:, :k]
    mask = np.zeros((n, n), dtype=bool)
    mask[np.repeat(np.arange(n), k), top.ravel()] = True
    return mask | mask.T
