// The thesis pipeline in JavaScript, for the demo page.
//
// Ports of data/solvers.py (distances), data/graphs.py (kNN graph, inv features),
// models/gine_edge_gnn.py (forward pass), heuristics/scores.py (dense heatmap, fused score)
// and heuristics/classical.py (greedy edge, nearest neighbour, farthest insertion, 2-opt),
// plus Held-Karp for the exact optimum of small instances. demo/check_engine.mjs compares
// every step with the Python code.
(function (root) {
  "use strict";

  const f32 = Math.fround;

  // numpy's pairwise summation (np.sum / np.mean of a float64 vector), so means match exactly.
  function pairwiseSum(a, start, n) {
    if (n < 8) {
      let res = 0;
      for (let i = 0; i < n; i++) res += a[start + i];
      return res;
    }
    if (n <= 128) {
      const r = [];
      for (let j = 0; j < 8; j++) r.push(a[start + j]);
      let i;
      for (i = 8; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] += a[start + i + j];
      let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
      for (; i < n; i++) res += a[start + i];
      return res;
    }
    let n2 = Math.floor(n / 2);
    n2 -= n2 % 8;
    return pairwiseSum(a, start, n2) + pairwiseSum(a, start + n2, n - n2);
  }

  // data/solvers.py distance_matrix
  function distMatrix(pts) {
    const n = pts.length;
    const D = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = pts[i][0] - pts[j][0], dy = pts[i][1] - pts[j][1];
        const d = Math.sqrt(dx * dx + dy * dy);
        D[i * n + j] = d;
        D[j * n + i] = d;
      }
    }
    return D;
  }

  function tourLength(D, n, tour) {
    let len = 0;
    for (let i = 0; i < n; i++) len += D[tour[i] * n + tour[(i + 1) % n]];
    return len;
  }

  // For every node, the other nodes by increasing distance.
  function neighbourOrder(D, n) {
    const order = [];
    for (let i = 0; i < n; i++) {
      const row = [];
      for (let j = 0; j < n; j++) if (j !== i) row.push(j);
      row.sort((a, b) => D[i * n + a] - D[i * n + b] || a - b);
      order.push(row);
    }
    return order;
  }

  // heuristics/scores.py mean_nn_distance
  function meanNN(D, n, order) {
    const nn = new Float64Array(n);
    for (let i = 0; i < n; i++) nn[i] = D[i * n + order[i][0]];
    return pairwiseSum(nn, 0, n) / n;
  }

  // data/graphs.py: kNN graph (j among i's k nearest, or i among j's) and the inv features.
  // Edges are listed as np.nonzero lists them: by source, then by target.
  function buildGraph(D, n, k) {
    const order = neighbourOrder(D, n);
    const kk = Math.min(k, n - 1);
    const mask = new Uint8Array(n * n);
    const rank = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      for (let r = 0; r < n - 1; r++) rank[i * n + order[i][r]] = r + 1;
      rank[i * n + i] = n;
      for (let r = 0; r < kk; r++) {
        const j = order[i][r];
        mask[i * n + j] = 1;
        mask[j * n + i] = 1;
      }
    }
    const s = meanNN(D, n, order);
    const x = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) x[i * 3 + c] = f32(D[i * n + order[i][c]] / s);
    const src = [], dst = [], attr = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (!mask[i * n + j]) continue;
        src.push(i);
        dst.push(j);
        attr.push(f32(D[i * n + j] / s), f32(1 / rank[i * n + j]), f32(1 / rank[j * n + i]));
      }
    }
    return { n, x, src, dst, attr: Float64Array.from(attr), scale: s };
  }

  function loadModel(model) {
    const bin = typeof atob === "function" ? atob(model.weights) : Buffer.from(model.weights, "base64").toString("binary");
    const view = new DataView(new ArrayBuffer(bin.length));
    for (let i = 0; i < bin.length; i++) view.setUint8(i, bin.charCodeAt(i));
    const T = {};
    for (const [name, shape, offset] of model.layout) {
      const size = shape.reduce((a, b) => a * b, 1);
      const arr = new Float64Array(size);
      for (let i = 0; i < size; i++) arr[i] = view.getFloat32((offset + i) * 4, true);
      T[name] = arr;
    }
    return T;
  }

  // y = x W^T + b for `rows` rows of width inF
  function linear(x, rows, inF, W, outF, b) {
    const y = new Float64Array(rows * outF);
    for (let r = 0; r < rows; r++) {
      const xo = r * inF, yo = r * outF;
      for (let o = 0; o < outF; o++) {
        const wo = o * inF;
        let s = b ? b[o] : 0;
        for (let c = 0; c < inF; c++) s += W[wo + c] * x[xo + c];
        y[yo + o] = s;
      }
    }
    return y;
  }

  function relu(a) {
    for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0;
    return a;
  }

  // models/gine_edge_gnn.py: node MLP, two GINE layers, edge MLP. Returns p per directed edge.
  function gineForward(T, g, H = 64) {
    const { n, src, dst, attr } = g;
    const E = src.length, F = 3;
    let h = relu(linear(g.x, n, 3, T["node_encoder.0.weight"], H, T["node_encoder.0.bias"]));
    h = relu(linear(h, n, H, T["node_encoder.2.weight"], H, T["node_encoder.2.bias"]));
    for (const conv of ["conv1", "conv2"]) {
      // GINEConv: nn(h_i + sum over edges j -> i of ReLU(h_j + lin(e_ji))), eps = 0
      const e = linear(attr, E, F, T[conv + ".lin.weight"], H, T[conv + ".lin.bias"]);
      const agg = Float64Array.from(h);
      for (let k = 0; k < E; k++) {
        const j = src[k], i = dst[k];
        for (let c = 0; c < H; c++) {
          const m = h[j * H + c] + e[k * H + c];
          if (m > 0) agg[i * H + c] += m;
        }
      }
      let z = relu(linear(agg, n, H, T[conv + ".nn.0.weight"], H, T[conv + ".nn.0.bias"]));
      z = linear(z, n, H, T[conv + ".nn.2.weight"], H, T[conv + ".nn.2.bias"]);
      h = relu(z);
    }
    // edge MLP on [h_src, h_dst, e]; the node parts are computed once per node
    const W = T["edge_mlp.0.weight"], b = T["edge_mlp.0.bias"];
    const w2 = T["edge_mlp.2.weight"], b2 = T["edge_mlp.2.bias"][0];
    const IN = 2 * H + F;
    const A = new Float64Array(n * H), B = new Float64Array(n * H);
    for (let i = 0; i < n; i++) {
      for (let o = 0; o < H; o++) {
        let sa = 0, sb = 0;
        for (let c = 0; c < H; c++) {
          sa += W[o * IN + c] * h[i * H + c];
          sb += W[o * IN + H + c] * h[i * H + c];
        }
        A[i * H + o] = sa;
        B[i * H + o] = sb;
      }
    }
    const probs = new Float64Array(E);
    for (let k = 0; k < E; k++) {
      let logit = b2;
      for (let o = 0; o < H; o++) {
        let z = b[o] + A[src[k] * H + o] + B[dst[k] * H + o];
        for (let c = 0; c < F; c++) z += W[o * IN + 2 * H + c] * attr[k * F + c];
        if (z > 0) logit += w2[o] * z;
      }
      probs[k] = f32(1 / (1 + Math.exp(-logit)));
    }
    return probs;
  }

  // heuristics/scores.py prob_matrix, stored as float32 like the saved heatmaps
  function heatmap(g, probs) {
    const n = g.n;
    const P = new Float64Array(n * n);
    for (let k = 0; k < probs.length; k++) P[g.src[k] * n + g.dst[k]] = probs[k];
    const Hm = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Hm[i * n + j] = f32((P[i * n + j] + P[j * n + i]) / 2);
    return Hm;
  }

  // heuristics/scores.py fused_score; λ·p is a float32 product, as in NumPy
  function fusedScore(D, n, heat, lam, mode, scale) {
    const S = new Float64Array(n * n);
    const l32 = f32(lam);
    for (let i = 0; i < n * n; i++) {
      const base = mode === "norm" ? D[i] / scale : D[i];
      S[i] = base - f32(l32 * heat[i]);
    }
    return S;
  }

  function edgesToTour(n, edges) {
    const nb = Array.from({ length: n }, () => []);
    for (const [u, v] of edges) { nb[u].push(v); nb[v].push(u); }
    const tour = [0];
    let prev = -1, cur = 0;
    for (let s = 0; s < n - 1; s++) {
      const [a, b] = nb[cur];
      const next = a === prev ? b : a;
      prev = cur;
      cur = next;
      tour.push(cur);
    }
    return tour;
  }

  // heuristics/classical.py greedy_edge: pairs by (score, distance, index)
  function greedyEdge(D, n, S) {
    S = S || D;
    const iu = [], ju = [];
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { iu.push(i); ju.push(j); }
    const order = iu.map((_, e) => e);
    order.sort((a, b) => {
      const sa = S[iu[a] * n + ju[a]], sb = S[iu[b] * n + ju[b]];
      if (sa !== sb) return sa - sb;
      const da = D[iu[a] * n + ju[a]], db = D[iu[b] * n + ju[b]];
      return da !== db ? da - db : a - b;
    });
    const parent = Array.from({ length: n }, (_, i) => i);
    const find = (v) => {
      while (parent[v] !== v) { parent[v] = parent[parent[v]]; v = parent[v]; }
      return v;
    };
    const degree = new Int32Array(n);
    const edges = [];
    for (const e of order) {
      const u = iu[e], v = ju[e];
      if (degree[u] >= 2 || degree[v] >= 2) continue;
      const closes = find(u) === find(v);
      if (closes && edges.length !== n - 1) continue;
      edges.push([u, v]);
      degree[u]++;
      degree[v]++;
      if (!closes) parent[find(u)] = find(v);
      if (edges.length === n) break;
    }
    return edgesToTour(n, edges);
  }

  function nearestNeighbour(D, n, start = 0) {
    const visited = new Uint8Array(n);
    const tour = [start];
    visited[start] = 1;
    for (let s = 0; s < n - 1; s++) {
      const last = tour[tour.length - 1];
      let best = -1, bd = Infinity;
      for (let j = 0; j < n; j++) if (!visited[j] && D[last * n + j] < bd) { bd = D[last * n + j]; best = j; }
      tour.push(best);
      visited[best] = 1;
    }
    return tour;
  }

  function farthestInsertion(D, n) {
    let bi = 0, bj = 0, bd = -Infinity;
    for (let k = 0; k < n * n; k++) if (D[k] > bd) { bd = D[k]; bi = Math.floor(k / n); bj = k % n; }
    const tour = [bi, bj];
    const inTour = new Uint8Array(n);
    inTour[bi] = inTour[bj] = 1;
    const closest = new Float64Array(n);
    for (let v = 0; v < n; v++) closest[v] = Math.min(D[bi * n + v], D[bj * n + v]);
    for (let s = 0; s < n - 2; s++) {
      let c = -1, cd = -Infinity;
      for (let v = 0; v < n; v++) if (!inTour[v] && closest[v] > cd) { cd = closest[v]; c = v; }
      let pos = 0, pc = Infinity;
      for (let p = 0; p < tour.length; p++) {
        const a = tour[p], b = tour[(p + 1) % tour.length];
        const cost = D[a * n + c] + D[c * n + b] - D[a * n + b];
        if (cost < pc) { pc = cost; pos = p; }
      }
      tour.splice(pos + 1, 0, c);
      inTour[c] = 1;
      for (let v = 0; v < n; v++) closest[v] = Math.min(closest[v], D[c * n + v]);
    }
    return tour;
  }

  // heuristics/classical.py two_opt: best improvement, ties to the smallest (i, j)
  function twoOpt(D, n, start, maxIters = 10000) {
    const t = start.slice();
    for (let it = 0; it < maxIters; it++) {
      let best = 0, bi = -1, bj = -1;
      for (let i = 0; i < n; i++) {
        const ai = t[i], bI = t[(i + 1) % n];
        const dI = D[ai * n + bI];
        for (let j = i + 2; j < n; j++) {
          if (i === 0 && j === n - 1) continue;
          const aj = t[j], bJ = t[(j + 1) % n];
          const delta = ((D[ai * n + aj] + D[bI * n + bJ]) - dI) - D[aj * n + bJ];
          if (delta < best) { best = delta; bi = i; bj = j; }
        }
      }
      if (bi < 0 || best >= -1e-10) break;
      for (let a = bi + 1, b = bj; a < b; a++, b--) { const tmp = t[a]; t[a] = t[b]; t[b] = tmp; }
    }
    return t;
  }

  // Held-Karp: exact optimum, O(n^2 2^n); used for n <= 12
  function heldKarp(D, n) {
    const full = 1 << n;
    const dp = new Float64Array(full * n).fill(Infinity);
    const par = new Int8Array(full * n).fill(-1);
    dp[1 * n + 0] = 0;
    for (let mask = 1; mask < full; mask += 2) {
      for (let last = 0; last < n; last++) {
        const cur = dp[mask * n + last];
        if (cur === Infinity) continue;
        for (let nx = 1; nx < n; nx++) {
          if (mask & (1 << nx)) continue;
          const idx = (mask | (1 << nx)) * n + nx;
          const val = cur + D[last * n + nx];
          if (val < dp[idx]) { dp[idx] = val; par[idx] = last; }
        }
      }
    }
    let best = Infinity, bl = -1;
    for (let last = 1; last < n; last++) {
      const val = dp[(full - 1) * n + last] + D[last * n];
      if (val < best) { best = val; bl = last; }
    }
    const path = [];
    let mask = full - 1, cur = bl;
    while (cur !== -1) {
      path.push(cur);
      const p = par[mask * n + cur];
      mask ^= 1 << cur;
      cur = p;
    }
    return path.reverse();
  }

  const TSP = {
    distMatrix, tourLength, buildGraph, loadModel, gineForward, heatmap, fusedScore,
    greedyEdge, nearestNeighbour, farthestInsertion, twoOpt, heldKarp, pairwiseSum,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = TSP;
  else root.TSP = TSP;
})(typeof window !== "undefined" ? window : globalThis);
