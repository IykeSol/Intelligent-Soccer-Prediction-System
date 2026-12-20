// The website's only maths. Every number starts from the trained Python model's own outputs
// (exported by export_web.py); this file just applies the same fixed formulas as app.py:
//   softmax of the logistic-regression logits -> Home / Draw / Away
//   Poisson score grid with the same draw correction -> goals markets
//   line-up features (same rules as football_core.py) -> exact linear adjustment
// node web/test-model.mjs checks these against Python's results.

export function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

function pmf(lam, max) {
  const out = [Math.exp(-lam)];
  for (let k = 1; k <= max; k++) out.push((out[k - 1] * lam) / k);
  return out;
}

export function scoreMatrix(lh, la, max = 10, rho = -0.05) {
  const ph = pmf(lh, max), pa = pmf(la, max);
  const m = ph.map((h) => pa.map((a) => h * a));
  m[0][0] *= 1 - lh * la * rho;
  m[0][1] *= 1 + lh * rho;
  m[1][0] *= 1 + la * rho;
  m[1][1] *= 1 - rho;
  const total = m.flat().reduce((a, b) => a + b, 0);
  return m.map((row) => row.map((v) => v / total));
}

export function markets(m) {
  const r = { home: 0, draw: 0, away: 0, "over_1.5": 0, "over_2.5": 0, "over_3.5": 0, btts: 0 };
  m.forEach((row, i) => row.forEach((v, j) => {
    if (i > j) r.home += v; else if (i === j) r.draw += v; else r.away += v;
    if (i + j > 1.5) r["over_1.5"] += v;
    if (i + j > 2.5) r["over_2.5"] += v;
    if (i + j > 3.5) r["over_3.5"] += v;
    if (i > 0 && j > 0) r.btts += v;
  }));
  return r;
}

// --- line-ups (mirrors football_core.lineup_metrics / _lineup_features) ---
export function lineupMetrics(history, xi, params) {
  if (!xi || !xi.length || history.length < params.min_history) return null;
  const counts = new Map();
  history.forEach((h) => h.forEach((p) => counts.set(p, (counts.get(p) || 0) + 1)));
  const share = (p) => (counts.get(p) || 0) / history.length;
  const xiSet = new Set(xi.map(String));
  const strength = [...xiSet].reduce((a, p) => a + share(p), 0) / xiSet.size;
  const missing = [...counts.keys()]
    .filter((p) => share(p) >= params.regular_share && !xiSet.has(p))
    .sort((a, b) => share(b) - share(a));
  return { strength, missing };
}

// Player importance (mirrors football_core.Lineups.importance): share of the team's attacking output
// (last 10 games) covered by this XI, minus the typical share. contribs[k] = {player: output} for history[k].
export function lineupImportance(history, contribs, xi, params) {
  if (!xi || !xi.length || !contribs) return null;
  const per = new Map(), xis = [];
  let tot = 0;
  history.forEach((h, k) => {
    const c = contribs[k];
    if (!c) return;
    xis.push(h);
    for (const [p, v] of Object.entries(c)) { per.set(p, (per.get(p) || 0) + v); tot += v; }
  });
  if (tot <= 0 || xis.length < params.min_history) return null;
  const cov = (s) => s.reduce((acc, p) => acc + (per.get(String(p)) || 0), 0) / tot;
  const mean = xis.reduce((acc, x) => acc + cov(x), 0) / xis.length;
  return cov([...new Set(xi.map(String))]) - mean;
}

export function lineupFeatures(h, a, center, hi = null, ai = null) {
  const known = h && a ? 1 : 0;
  const imp = known && hi !== null && ai !== null ? 1 : 0;
  const hs = h ? h.strength : center, as = a ? a.strength : center;
  const hm = h ? h.missing.length : 0, am = a ? a.missing.length : 0;
  return {
    lu_known: known, h_lu_str: (hs - center) * known, a_lu_str: (as - center) * known,
    h_lu_missing: hm * known, a_lu_missing: am * known, lu_str_diff: (hs - as) * known,
    h_lu_imp: imp ? hi : 0, a_lu_imp: imp ? ai : 0,
  };
}

// --- model + bookmaker odds (mirrors football_core.market_inputs / apply_market) ---
export function oddsOk(o) {
  return !!o && ["H", "D", "A"].every((k) => Number(o[k]) > 1);
}

export function marketLogits(z, odds, mk) {
  const mean = (z[0] + z[1] + z[2]) / 3;
  const inv = [1 / odds.A, 1 / odds.D, 1 / odds.H];
  const s = inv[0] + inv[1] + inv[2];
  const x = [...z.map((v) => v - mean), ...inv.map((v) => Math.log(v / s))];
  return mk.b.map((b, c) => b + mk.W[c].reduce((acc, w, k) => acc + w * x[k], 0));
}

// raw = [logit_A, logit_D, logit_H, log_home_goals, log_away_goals] from export_web.py
export function predict(raw, opts = {}) {
  // opts.rates: log expected goals fitted to the odds-based probabilities (upcoming fixtures), instead of the model's own
  let z = raw.slice(0, 3), [lh, la] = opts.rates || [raw[3], raw[4]];
  if (opts.lineupFeatures && opts.weights) {
    const w = opts.weights, x = w.features.map((f) => opts.lineupFeatures[f]);
    const dot = (row) => row.reduce((s, c, k) => s + c * x[k], 0);
    z = z.map((v, c) => v + dot(w.result[c]));
    lh += dot(w.home_goals);
    la += dot(w.away_goals);
  }
  const withOdds = !!(opts.market && oddsOk(opts.odds));
  const [A, D, H] = softmax(withOdds ? marketLogits(z, opts.odds, opts.market) : z);
  const lamH = Math.exp(lh), lamA = Math.exp(la);
  const m = scoreMatrix(lamH, lamA, opts.maxGoals ?? 10, opts.rho ?? -0.05);
  const scores = [];
  for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) scores.push([m[i][j], `${i}-${j}`]);
  scores.sort((a, b) => b[0] - a[0]);
  return { H, D, A, lamH, lamA, withOdds, goals: markets(m), scores: scores.slice(0, 5) };
}

// One definite prediction per match, taken from the model's numbers (mirrors football_core.final_pick).
// The score is the most likely one that agrees with the predicted result, over/under 2.5 and both-teams-score
// picks (if no score fits all three, both-teams-score is dropped first, then over/under).
export function finalPick(p, home, away) {
  const k = ["H", "D", "A"].reduce((a, b) => (p[b] > p[a] ? b : a));
  const m = scoreMatrix(p.lamH, p.lamA);
  const over = p.goals["over_2.5"], btts = p.goals.btts;
  const res = (i, j) => (i > j ? "H" : i === j ? "D" : "A") === k;
  const tot = (i, j) => (i + j > 2.5) === (over >= 0.5), both = (i, j) => (i > 0 && j > 0) === (btts >= 0.5);
  let best = null;
  for (const ok of [(i, j) => res(i, j) && tot(i, j) && both(i, j), (i, j) => res(i, j) && tot(i, j), res]) {
    let top = -1;
    m.forEach((row, i) => row.forEach((v, j) => { if (ok(i, j) && v > top) { top = v; best = [i, j]; } }));
    if (best) break;
  }
  const name = { H: `${home} to win`, D: "Draw", A: `${away} to win` }[k];
  // the two other most likely scores (any result): single scores are close together, about 1 in 9 is exactly right
  const others = m.flatMap((row, i) => row.map((v, j) => [v, i, j])).filter(([, i, j]) => i !== best[0] || j !== best[1])
    .sort((a, b) => b[0] - a[0]).slice(0, 2).map(([v, i, j]) => ({ score: `${i}-${j}`, prob: v }));
  // safest pick: the win itself from 65%, otherwise the stronger side "or draw"
  const side = p.H >= p.A ? "H" : "A";
  const safe = k !== "D" && p[k] >= 0.65 ? [name, p[k]] : [`${side === "H" ? home : away} or draw`, p[side] + p.D];
  return {
    result: name, resultProb: p[k], score: `${best[0]}-${best[1]}`, scoreProb: m[best[0]][best[1]], others,
    goals: over >= 0.5 ? "Over 2.5 goals" : "Under 2.5 goals", goalsProb: Math.max(over, 1 - over),
    // a win with under 2.5 goals can't have both teams scoring: those games are close to 50/50, so say so
    btts: both(...best) ? (btts >= 0.5 ? "Yes" : "No") : "Toss-up", bttsProb: Math.max(btts, 1 - btts),
    safe: safe[0], safeProb: safe[1],
    strength: p[k] >= 0.65 ? "Strong" : p[k] >= 0.5 ? "Medium" : "Low (close match)",
  };
}

// --- Best pick per match from ALL markets (mirrors bet_won / bet_menu / best_bet / bet_name in football_core.py) ---
const WIN_SURE = 0.6, GOALS_SURE = 0.6, WIN_HUGE = 0.8, SAFE_FLOOR = 0.65;
export const BETS = ["H", "D", "A", "1X", "X2", "O15", "O25", "O35", "U25", "U35", "GG", "NG",
  ...["H", "A", "1X", "X2"].flatMap((r) => ["O15", "O25", "U35", "GG"].map((g) => `${r}&${g}`))];

// Did a bet win with this score? Also handles slip markets: "12" and handicaps such as H-1.5
export function betWon(bet, [h, a]) {
  if (bet.includes("&")) return bet.split("&").every((b) => betWon(b, [h, a]));
  const fixed = { H: h > a, D: h === a, A: h < a, "1X": h >= a, X2: h <= a, 12: h !== a, GG: h > 0 && a > 0, NG: !(h > 0 && a > 0) };
  if (bet in fixed) return fixed[bet];
  if ("OU".includes(bet[0])) return (h + a > +bet.slice(1) / 10) === (bet[0] === "O");
  return (bet[0] === "H" ? h - a : a - h) + +bet.slice(1) > 0;
}

export function betMenu(p) {
  const m = scoreMatrix(p.lamH, p.lamA), grid = {};
  for (const b of BETS) { grid[b] = 0; m.forEach((row, i) => row.forEach((v, j) => { if (betWon(b, [i, j])) grid[b] += v; })); }
  const res = { H: p.H, D: p.D, A: p.A, "1X": p.H + p.D, X2: p.A + p.D };
  return Object.fromEntries(BETS.map((b) => { const r = b.split("&")[0]; return [b, b in res ? res[b] : r in res ? (grid[b] / grid[r]) * res[r] : grid[b]]; }));
}

// [bet, chance, why], led by confidence: 1) huge favourite -> win & goals, 2) sure of the winner -> straight win,
// 3) no clear winner but sure about goals -> goals / both teams to score, 4) otherwise the best-paying safer pick
export function bestBet(menu) {
  const fav = menu.H >= menu.A ? "H" : "A";
  const pay = (bets) => bets.filter((b) => menu[b] >= SAFE_FLOOR).reduce((x, b) => (x === null || menu[b] < menu[x] ? b : x), null);
  const top = (bets) => bets.reduce((x, b) => (menu[b] > menu[x] ? b : x));
  const combo = menu[fav] >= WIN_HUGE ? pay([`${fav}&O15`, `${fav}&O25`]) : null;
  if (combo) return [combo, menu[combo], "Huge favourite: the win alone pays very little, so goals are added."];
  if (menu[fav] >= WIN_SURE) return [fav, menu[fav], "The winner looks clear enough for a straight win."];
  const goals = top(["O25", "U25", "GG", "NG"]);
  if (menu[goals] >= GOALS_SURE) return [goals, menu[goals], "No clear winner, but the goals picture is clearer."];
  const safer = [fav === "H" ? "1X" : "X2", "O15", "U35"], b = pay(safer) ?? top(safer);
  return [b, menu[b], "Nothing stands out here, so this is a safer pick."];
}

export function betName(bet, home, away) {
  if (bet.includes("&")) {
    const [x, y] = bet.split("&");
    return `${betName(x, home, away)} & ${y === "GG" ? "both teams score" : betName(y, home, away).replace("Over", "over").replace("Under", "under")}`;
  }
  if ("OU".includes(bet[0])) return `${bet[0] === "O" ? "Over" : "Under"} ${(+bet.slice(1) / 10).toFixed(1)} goals`;
  return { H: `${home} to win`, D: "Draw", A: `${away} to win`, "1X": `${home} or draw`, X2: `${away} or draw`,
    GG: "Both teams to score", NG: "Not both teams to score" }[bet];
}
