// Confirms the website maths gives the same numbers as the Python model.
// Run after export_web.py:   node web/test-model.mjs
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { lineupFeatures, lineupImportance, lineupMetrics, predict } from "./model.js";

const here = dirname(fileURLToPath(import.meta.url));
const read = (p) => JSON.parse(readFileSync(join(here, p), "utf8"));
const meta = read("data/meta.json");
const cases = read("selftest.json");
const comps = {};
let worst = 0, n = 0;
const check = (label, a, b) => {
  const d = Math.abs(a - b);
  worst = Math.max(worst, d);
  if (d > 1e-7) throw new Error(`${label}: website ${a} vs Python ${b}`);
};

let nOdds = 0, nImp = 0;
for (const c of cases) {
  if (c.fixture) {   // real upcoming fixture with bookmaker odds
    const r = predict(c.raw, { market: meta.market_model[c.kind], odds: c.odds });
    for (const k of ["H", "D", "A"]) check(`fixture ${k}`, r[k], c[k]);
    n++; nOdds++;
    continue;
  }
  const comp = (comps[c.comp] ??= read(`data/comp/${c.comp}.json`));
  const i = comp.teams.indexOf(c.home), j = comp.teams.indexOf(c.away);
  const opts = { ...meta.score_model, maxGoals: meta.score_model.max_goals };
  if (c.home_xi) {
    const p = meta.lineup_params;
    const mh = lineupMetrics(comp.info[c.home].luh, c.home_xi, p);
    const ma = lineupMetrics(comp.info[c.away].luh, c.away_xi, p);
    const hi = lineupImportance(comp.info[c.home].luh, comp.info[c.home].luc, c.home_xi, p);
    const ai = lineupImportance(comp.info[c.away].luh, comp.info[c.away].luc, c.away_xi, p);
    if (hi !== null && ai !== null) nImp++;
    opts.lineupFeatures = lineupFeatures(mh, ma, p.center, hi, ai);
    opts.weights = meta.lineup_model[comp.kind];
  }
  if (c.odds) { opts.market = meta.market_model[comp.kind]; opts.odds = c.odds; nOdds++; }
  const r = predict(comp.grid[i][j], opts);
  const tag = `${c.home} v ${c.away}${c.home_xi ? " (with line-ups)" : ""}`;
  for (const k of ["H", "D", "A"]) check(`${tag} ${k}`, r[k], c[k]);
  if (c.lam_h !== undefined) {
    check(`${tag} home goals`, r.lamH, c.lam_h);
    check(`${tag} away goals`, r.lamA, c.lam_a);
  }
  if (c.markets) for (const [k, v] of Object.entries(c.markets)) check(`${tag} ${k}`, r.goals[k], v);
  n++;
}
console.log(`✅ ${n} matches checked (${cases.filter((c) => c.home_xi).length} with real line-ups, ${nOdds} with bookmaker odds, ${nImp} with player importance): ` +
  `website maths = Python model (largest difference ${worst.toExponential(1)})`);
