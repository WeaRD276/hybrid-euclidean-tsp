// Compares demo/engine.js with the Python code on the reference outputs written by
// `python -m demo.build_data --check <file>`.
//
//     node demo/check_engine.mjs <file>
//
// Prints, per method, on how many instances the tour is the same, and the largest heatmap
// difference. The forward pass runs in float64 here and in float32 in PyTorch, so the
// heatmaps differ in the last digits; the tours are compared exactly.
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";

const require = createRequire(import.meta.url);
const TSP = require("./engine.js");
const DATA = require("./data.js");

const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));
const T = TSP.loadModel(DATA.model);
const tunedSize = (n) => (n < 35 ? 20 : n < 75 ? 50 : 100);

const same = {}, total = {};
let maxHeat = 0;
for (const c of cases) {
  const pts = c.points, n = pts.length;
  const D = TSP.distMatrix(pts);
  const g = TSP.buildGraph(D, n, 10);
  const heat = TSP.heatmap(g, TSP.gineForward(T, g));
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) maxHeat = Math.max(maxHeat, Math.abs(heat[i * n + j] - c.heat[i][j]));
  const s = DATA.settings[String(tunedSize(n))];
  const tours = {
    greedy: TSP.greedyEdge(D, n),
    nearest: TSP.nearestNeighbour(D, n),
    insertion: TSP.farthestInsertion(D, n),
    hybrid: TSP.greedyEdge(D, n, TSP.fusedScore(D, n, heat, s.lambda, s.mode, g.scale)),
  };
  for (const k of Object.keys(tours)) tours[k + " + 2-opt"] = TSP.twoOpt(D, n, tours[k]);
  for (const [k, t] of Object.entries(tours)) {
    total[k] = (total[k] || 0) + 1;
    if (JSON.stringify(t) === JSON.stringify(c.tours[k])) same[k] = (same[k] || 0) + 1;
  }
}
console.log(`${cases.length} instances, largest heatmap difference ${maxHeat.toExponential(2)}`);
for (const k of Object.keys(total)) console.log(`${k.padEnd(20)} same tour on ${same[k] || 0} of ${total[k]}`);
