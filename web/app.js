import { bestBet, betMenu, betName, betWon, finalPick, lineupFeatures, lineupImportance, lineupMetrics, predict } from "./model.js";
import { badge, makePicker } from "./picker.js";

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 0) => `${(v * 100).toFixed(d)}%`;
const COLORS = { H: "var(--home)", D: "var(--draw)", A: "var(--away)" };

const S = { meta: null, comps: {}, comp: null, fixtures: null, fxFilter: "All" };

async function getJSON(url) {
  // tag data files with the export time so browsers don't mix new page code with old cached data
  if (S.meta?.exported_at && url.startsWith("/data/") && !url.endsWith("meta.json")) url += `?v=${encodeURIComponent(S.meta.exported_at)}`;
  const r = await fetch(url, url.endsWith("meta.json") ? { cache: "no-cache" } : undefined);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}
async function loadComp(slug) {
  return (S.comps[slug] ??= await getJSON(`/data/comp/${slug}.json`));
}
const compMeta = (name) => S.meta.competitions.find((c) => c.name === name);

function label(p, kind) {
  const best = ["H", "D", "A"].reduce((a, b) => (p[b] > p[a] ? b : a));
  const conf = p[best];
  const th = (p.withOdds && S.meta.strong_with_odds?.[kind]) || S.meta.strong[kind];
  const strong = conf >= th;
  return { best, conf, strong, tier: strong ? "strong" : conf >= 0.5 ? "lean" : "none",
    text: strong ? "Strong pick" : conf >= 0.5 ? "Lean" : "No clear favourite" };
}

function edgeHTML(prob, odds) {
  if (!odds || odds <= 1) return "";
  const e = prob * odds - 1;
  return `<span class="edge ${e > 0.05 ? "pos" : e > 0 ? "flat" : "neg"}">edge ${e >= 0 ? "+" : ""}${(e * 100).toFixed(1)}%</span>`;
}

function ring(conf, strong) {
  const r = 46, c = 2 * Math.PI * r;
  return `<svg class="ring" viewBox="0 0 112 112" aria-label="Confidence ${pct(conf)}">
    <circle cx="56" cy="56" r="${r}" fill="none" stroke="rgba(255,255,255,.08)" stroke-width="9"/>
    <circle cx="56" cy="56" r="${r}" fill="none" stroke="${strong ? "var(--lime)" : "var(--home)"}" stroke-width="9"
      stroke-linecap="round" stroke-dasharray="${c * conf} ${c}" transform="rotate(-90 56 56)"/>
    <text x="56" y="58" text-anchor="middle" class="val">${pct(conf)}</text>
    <text x="56" y="74" text-anchor="middle" class="lbl">CONFIDENCE</text></svg>`;
}

// ---------- PREDICT ----------
async function initPredict() {
  const sel = $("#compSelect");
  sel.innerHTML = S.meta.competitions.map((c) => `<option value="${c.slug}">${c.icon} ${esc(c.name)}</option>`).join("");
  sel.value = S.meta.competitions.find((c) => c.name === "Premier League")?.slug || S.meta.competitions[0].slug;
  sel.onchange = () => setComp(sel.value);
  const BIG5 = ["Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1"];
  S.pickers = {
    comp: makePicker(sel, { variant: "comp", label: "Competition", placeholder: "Search competitions…", item: (v) => {
      const c = S.meta.competitions.find((x) => x.slug === v);
      if (!c) return null;
      return { title: c.name, sub: `${c.teams} teams${c.lineups ? " · line-ups" : ""}`, lead: `<span class="comp-ico">${c.icon}</span>`,
        group: c.kind === "europe" ? "European cups" : BIG5.includes(c.name) ? "Top 5 leagues" : "More leagues" };
    } }),
    home: makePicker($("#homeSelect"), { variant: "team", label: "Home", placeholder: "Search teams…", item: teamItem }),
    away: makePicker($("#awaySelect"), { variant: "team", label: "Away", placeholder: "Search teams…", item: teamItem }),
  };
  $("#swapBtn").onclick = () => {
    const h = $("#homeSelect").value;
    $("#homeSelect").value = $("#awaySelect").value;
    $("#awaySelect").value = h;
    S.pickers.home.refresh();
    S.pickers.away.refresh();
    clearOdds();
    $("#swapBtn").classList.remove("spin");
    void $("#swapBtn").offsetWidth;
    $("#swapBtn").classList.add("spin");
  };
  $("#homeSelect").addEventListener("change", clearOdds);
  $("#awaySelect").addEventListener("change", clearOdds);
  $("#predictBtn").onclick = runPrediction;
  await setComp(sel.value);
}

function formDots(rows) {
  return (rows || []).slice(0, 5).reverse().map((r) => {
    const k = r.gf > r.ga ? "w" : r.gf === r.ga ? "d" : "l";
    return `<i class="fd fd-${k}" title="${k === "w" ? "Win" : k === "d" ? "Draw" : "Loss"} ${r.gf}-${r.ga} vs ${esc(r.o)}"></i>`;
  }).join("");
}

function teamItem(v) {
  const comp = S.comp, t = comp?.teams[+v];
  if (t === undefined) return null;
  const info = comp.info[t];
  const other = comp.kind === "europe" && info.league && info.league !== comp.name ? ` · ${esc(info.league)}` : "";
  return { title: t, lead: badge(t, 36), keywords: info.league,
    sub: `<span class="elo">Elo ${Math.round(info.elo)}</span>${other}`,
    trail: `<span class="form-dots" aria-label="Last 5 results">${formDots(info.recent)}</span>` };
}

// Typed odds belong to one match: clear them whenever the match changes
function clearOdds() {
  for (const id of ["oddsH", "oddsD", "oddsA", "oddsO"]) $(`#${id}`).value = "";
}

async function setComp(slug) {
  clearOdds();
  S.comp = await loadComp(slug);
  const opts = S.comp.teams.map((t, i) => `<option value="${i}">${esc(t)}</option>`).join("");
  $("#homeSelect").innerHTML = opts;
  $("#awaySelect").innerHTML = opts;
  $("#awaySelect").value = "1";
  S.pickers?.home.refresh();
  S.pickers?.away.refresh();
  $("#neutralWrap").classList.toggle("hidden", S.comp.kind !== "europe");
  $("#neutralBox").checked = false;
  $("#result").classList.add("hidden");
}

// The upcoming match between these teams (with the odds the Fixtures tab uses), so every tab gives the same answer.
function knownFixture(comp, home, away) {
  const now = Date.now();
  return (S.fixtures || []).find((f) => f.home === home && f.away === away && f.comp === comp && f.with_odds
    && (f.kickoff ? Date.parse(f.kickoff) > now - 3 * 36e5 : Date.parse(f.date) > now - 864e5));
}
const favourite = (p) => ["H", "D", "A"].reduce((a, b) => (p[b] > p[a] ? b : a));

function predictPair(comp, i, j, neutral, lineup, odds, rates) {
  const raw = (neutral && comp.neutral_grid ? comp.neutral_grid : comp.grid)[i][j];
  const opts = { maxGoals: S.meta.score_model.max_goals, rho: S.meta.score_model.rho };
  if (lineup) Object.assign(opts, { lineupFeatures: lineup, weights: S.meta.lineup_model[comp.kind] });
  if (odds && S.meta.market_model?.[comp.kind]) Object.assign(opts, { market: S.meta.market_model[comp.kind], odds });
  if (rates) opts.rates = rates;
  return predict(raw, opts);
}

async function runPrediction() {
  const comp = S.comp;
  const i = +$("#homeSelect").value, j = +$("#awaySelect").value;
  if (i === j) {
    $("#result").classList.remove("hidden");
    $("#result").innerHTML = `<div class="card">Pick two different teams.</div>`;
    return;
  }
  const neutral = $("#neutralBox").checked;
  const ctx = { comp, i, j, neutral, home: comp.teams[i], away: comp.teams[j], lineup: null, lineupNote: "" };
  S.currentCtx = ctx;
  await S.fixturesReady;                      // upcoming odds
  if (S.currentCtx !== ctx) return;
  const typed = { H: +$("#oddsH").value, D: +$("#oddsD").value, A: +$("#oddsA").value, O: +$("#oddsO").value };
  const own = typed.H > 1 && typed.D > 1 && typed.A > 1;
  const fx = ctx.fx = neutral ? undefined : knownFixture(comp.name, ctx.home, ctx.away);
  ctx.reverse = fx ? undefined : knownFixture(comp.name, ctx.away, ctx.home);
  ctx.odds = own || !fx ? typed : { H: fx.odds.H, D: fx.odds.D, A: fx.odds.A, O: typed.O > 1 ? typed.O : fx.odds.O25 };
  ctx.oddsFrom = own ? "yours" : fx ? "site" : null;
  ctx.rates = fx?.rates;
  render(ctx, predictPair(comp, i, j, neutral, null, ctx.odds, ctx.rates));
  checkLineups(ctx);
}

// Best pick from all markets, plus a menu of the other bets for this match
function betsCard(p, home, away) {
  const M = betMenu(p), [b, c, why] = bestBet(M), fav = p.H >= p.A ? "H" : "A", dc = fav === "H" ? "1X" : "X2";
  const groups = [["Goals", ["O15", "O25", "O35", "U25", "U35", "GG", "NG"]], ["Win + goals", [`${fav}&O15`, `${fav}&O25`, `${fav}&GG`, `${fav}&U35`]],
    ["Win or draw", ["1X", "X2"]], ["Win or draw + goals", [`${dc}&O15`, `${dc}&O25`, `${dc}&GG`, `${dc}&U35`]]];
  const row = (k) => `<div class="bet ${k === b ? "on" : ""}"><span>${esc(betName(k, home, away))}</span><b>${pct(M[k])}</b><small>${(1 / M[k]).toFixed(2)}</small></div>`;
  return `<div class="card best" style="margin-top:14px"><small class="best-k">BEST PICK (ALL MARKETS)</small><h2>${esc(betName(b, home, away))}</h2>
      <div class="sub"><b>${pct(c)}</b> chance · worth taking at odds of <b>${(1 / c).toFixed(2)}</b> or more</div>
      <div class="note" style="margin-top:4px">${why}</div>
      <details><summary>See more bets for this match</summary>${groups.map(([t, ks]) => `<div class="bet-h"><span>${t}</span><b>Chance</b><small>Min odds</small></div>${ks.map(row).join("")}`).join("")}
        <div class="note" style="margin-top:8px">If your bookmaker pays less than the min odds, the price is too low for the chance.</div></details></div>`;
}

function render(ctx, p) {
  const { comp, home, away } = ctx;
  const L = label(p, comp.kind);
  const names = { H: `${home} win`, D: "Draw", A: `${away} win` };
  const dc = { H: ["1X", p.H + p.D], A: ["X2", p.A + p.D] }[L.best];
  const odds = ctx.odds || {};
  const hi = comp.info[home], ai = comp.info[away];
  ctx.p = p;
  const alone = p.withOdds ? predictPair(comp, ctx.i, ctx.j, ctx.neutral, ctx.lineup) : null;
  const clash = alone && favourite(alone) !== L.best;
  const day = (f) => new Date(f.kickoff || f.date + "T12:00:00").toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
  const oddsLine = p.withOdds
    ? `<div class="note" style="margin-top:10px">📈 Includes ${ctx.oddsFrom === "yours" ? "your odds" : `bookmaker odds for ${esc(day(ctx.fx))}`} (${ctx.odds.H.toFixed(2)} / ${ctx.odds.D.toFixed(2)} / ${ctx.odds.A.toFixed(2)})${ctx.oddsFrom === "yours" ? "" : ", the same numbers as the Fixtures tab"}.</div>`
    : `<div class="note" style="margin-top:10px">No bookmaker odds for this match yet, so this is the model alone. It can change once odds are out.</div>`;
  // both predictions side by side: with bookmaker odds (the main pick) and the model on its own
  const view = (q, title, tag, main) => {
    const k = favourite(q), f = finalPick(q, home, away);
    return `<div class="view ${main ? "main" : ""}"><small>${title}</small><b>${esc(names[k])}</b><div class="view-p">${pct(q[k])} <span>${tag}</span></div>
      <div class="mini-split">${["H", "D", "A"].map((c) => `<div style="width:${q[c] * 100}%;background:${COLORS[c]}"></div>`).join("")}</div>
      <div class="mini-legend"><span>${pct(q.H)}</span><span>${pct(q.D)}</span><span>${pct(q.A)}</span></div>
      <div class="view-x">Score <b>${f.score}</b> ${pct(f.scoreProb)}<br>or ${f.others.map((x) => `<b>${x.score}</b> ${pct(x.prob)}`).join(", ")}</div><div class="view-x">${esc(f.goals)} <b>${pct(f.goalsProb)}</b></div><div class="view-x">${esc(f.safe)} <b>${pct(f.safeProb)}</b></div></div>`;
  };
  const bothCard = !alone ? "" : `<div class="card" style="margin-top:14px"><h3>Two predictions</h3>
      <div class="views">${view(p, ctx.oddsFrom === "yours" ? "Model + your odds" : "Model + odds", "main pick", true)}${view(alone, "Model alone", "no odds", false)}</div>
      ${clash ? `<div class="warn">⚠️ <b>They disagree.</b> In testing on games like this, model + odds was right about 40% of the time and the model alone about 32%, so it's a good one to skip.</div>`
        : `<div class="note" style="margin-top:10px">✅ They agree on the result. In testing, the main pick was right about 55% of the time when they agreed.</div>`}</div>`;
  const reverseLine = ctx.reverse ? `<div class="warn">↔️ The upcoming game is <b>${esc(away)} v ${esc(home)}</b> (${esc(day(ctx.reverse))}), with ${esc(away)} at home. You've picked it the other way round, which changes the prediction. Tap ⇄ to swap.</div>` : "";

  $("#result").classList.remove("hidden");
  $("#result").innerHTML = `
    <div class="match-title"><b>${esc(home)} vs ${esc(away)}</b><span>${esc(comp.name)}${ctx.neutral ? " · neutral venue" : ""}</span></div>
    <div class="verdict ${L.tier}">
      <div>
        <span class="badge">${L.strong ? "★ " : ""}${L.text}</span>
        <h2>${esc(names[L.best])}</h2>
        <div class="sub">Fair odds <b>${(1 / L.conf).toFixed(2)}</b>${dc ? ` · Safer: double chance <b>${dc[0]}</b> (${pct(dc[1])})` : ""}</div>
        <div class="sub" style="margin-top:6px;font-size:12px">Strong pick = ${pct(S.meta.strong[comp.kind])}+ for ${comp.kind === "europe" ? "European" : "league"} games (right 70%+ of the time in testing)${ctx.lineup ? " · <b>line-ups included</b>" : ""}</div>
      </div>
      ${ring(L.conf, L.strong)}
    </div>
    ${betsCard(p, home, away)}
    ${reverseLine}${oddsLine}
    ${bothCard}

    <div class="card" style="margin-top:14px">
      <h3>Result probabilities</h3>
      <div class="split">${["H", "D", "A"].map((k) => `<div style="width:${p[k] * 100}%;background:${COLORS[k]}"></div>`).join("")}</div>
      <div class="split-legend">
        ${["H", "D", "A"].map((k) => `<div class="leg"><div class="k"><i style="background:${COLORS[k]}"></i>${esc(k === "D" ? "Draw" : k === "H" ? home : away)}</div>
          <div class="v">${pct(p[k], 1)}</div><div class="o">fair ${(1 / p[k]).toFixed(2)} ${edgeHTML(p[k], odds[k])}</div></div>`).join("")}
      </div>
      ${odds.O > 1 ? `<div class="note">Over 2.5 at ${odds.O}: ${edgeHTML(p.goals["over_2.5"], odds.O)}</div>` : ""}
      ${Object.values(odds).some((v) => v > 1) ? `<div class="note">Edge = model probability × odds − 1. In testing the model did not beat the market overall, so treat a positive edge as a second opinion.</div>` : ""}
    </div>

    <div class="card">
      <h3>Goals</h3>
      <div class="tiles">
        <div class="tile"><div class="k">Expected goals</div><div class="v">${p.lamH.toFixed(2)} – ${p.lamA.toFixed(2)}</div></div>
        <div class="tile"><div class="k">Over 1.5</div><div class="v">${pct(p.goals["over_1.5"])}</div></div>
        <div class="tile"><div class="k">Over 2.5</div><div class="v">${pct(p.goals["over_2.5"])}</div></div>
        <div class="tile"><div class="k">Over 3.5</div><div class="v">${pct(p.goals["over_3.5"])}</div></div>
        <div class="tile"><div class="k">Both score</div><div class="v">${pct(p.goals.btts)}</div></div>
      </div>
      <div class="scores">${p.scores.map(([v, s]) => `<span class="score">${s}<small>${pct(v)}</small></span>`).join("")}</div>
    </div>

    <div class="card" id="lineupCard"><h3>Team news · line-ups</h3><div id="lineupBody">${lineupPlaceholder(ctx)}</div></div>

    <div class="card">
      <h3>Advanced stats · recent form (weighted)</h3>
      ${compare(home, away, hi, ai)}
      <div class="note">Finishing vs xG (goals − xG per game): ${esc(home)} ${signed(hi.form.gf - hi.form.xgf)}, ${esc(away)} ${signed(ai.form.gf - ai.form.xgf)}. Big positive numbers often drop back (the team has been lucky).</div>
    </div>

    <div class="grid two" style="margin-top:14px">
      <div class="card"><h3>${esc(home)} · last 5</h3>${formList(hi.recent)}</div>
      <div class="card"><h3>${esc(away)} · last 5</h3>${formList(ai.recent)}</div>
    </div>

    <div class="card"><h3>Head-to-head</h3>${h2hList(ctx)}</div>

    <div class="card">
      <h3>AI analyst</h3>
      <button class="ghost" id="aiBtn">✨ Write an AI analysis</button>
      <div class="ai-out" id="aiOut"></div>
    </div>`;
  $("#aiBtn").onclick = () => runAI(ctx);
}

const signed = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`;

function compare(home, away, h, a) {
  const rows = [
    ["Elo rating", h.elo, a.elo, true, 0],
    ["League strength", h.strength, a.strength, true, 0],
    ["xG for / game", h.form.xgf, a.form.xgf, true, 2],
    ["xG against / game", h.form.xga, a.form.xga, false, 2],
    ["Shots on target", h.form.sotf, a.form.sotf, true, 1],
    ["SoT conceded", h.form.sota, a.form.sota, false, 1],
    ["Goals for / game", h.form.gf, a.form.gf, true, 2],
    ["Goals against / game", h.form.ga, a.form.ga, false, 2],
    ["Points / game", h.form.pts, a.form.pts, true, 2],
  ];
  const lab0 = (dec) => dec === 0;
  const side = (v, o, higher, dec, cls) => {
    const base = Math.min(v, o) * (lab0(dec) ? 0.9 : 0);  // Elo-like numbers: show the gap, not the total
    const share = (v - base) / ((v - base) + (o - base) || 1);
    const good = higher ? v > o : v < o;
    return `<div class="cmp-side ${cls}"><span class="num ${good ? "better" : ""}">${v.toFixed(dec)}</span>
      <div class="bar"><i style="width:${Math.max(4, share * 100)}%"></i></div></div>`;
  };
  return `<div class="cmp-head"><span>${esc(home)}</span><span></span><span>${esc(away)}</span></div>
    <div class="cmp-row"><div class="cmp-side l"><span class="num">${esc(h.league)}</span></div><div class="lab">Domestic league</div><div class="cmp-side r"><span class="num">${esc(a.league)}</span></div></div>
    ${rows.map(([lab, hv, av, higher, dec]) => `<div class="cmp-row">${side(hv, av, higher, dec, "l")}<div class="lab">${lab}</div>${side(av, hv, higher, dec, "r")}</div>`).join("")}`;
}

function formList(rows) {
  if (!rows.length) return `<div class="note">No recent matches.</div>`;
  const res = (r) => (r.gf > r.ga ? "W" : r.gf < r.ga ? "L" : "D");
  return `<div class="pills">${rows.map((r) => `<span class="pill ${res(r)}">${res(r)}</span>`).join("")}</div>
    <div class="form-list">${rows.slice().reverse().map((r) => `
      <div class="fm"><span class="pill ${res(r)}">${res(r)}</span>
        <div><div class="opp">${r.v === "H" ? "vs" : "@"} ${esc(r.o)}</div>
          <div class="meta">${r.d} · ${esc(r.c)}${r.sf != null ? ` · SoT ${r.sf}-${r.sa}` : ""}</div></div>
        <div class="sc">${r.gf}-${r.ga}<small>${r.xf != null ? `xG ${r.xf.toFixed(2)}-${r.xa.toFixed(2)}${r.real ? "" : "*"}` : ""}</small></div>
      </div>`).join("")}</div>
    <div class="note">* xG estimated from shots (no real xG published for that match)</div>`;
}

function h2hList(ctx) {
  const [a, b] = [ctx.i, ctx.j].sort((x, y) => x - y);
  const rows = ctx.comp.h2h[`${a}|${b}`];
  if (!rows) return `<div class="note">No meetings since 2016.</div>`;
  return `<div class="form-list">${rows.slice().reverse().map(([d, h, hs, as, aw, c]) => `
    <div class="fm" style="grid-template-columns:1fr auto"><div><div class="opp">${esc(h)} – ${esc(aw)}</div><div class="meta">${d} · ${esc(c)}</div></div>
    <div class="sc">${hs}-${as}</div></div>`).join("")}</div>`;
}

// ---------- LINE-UPS ----------
function lineupPlaceholder(ctx) {
  const m = compMeta(ctx.comp.name);
  if (!m?.lineups) return `<div class="note">Line-ups are checked for Big-5 and European games only.</div>${usualXI(ctx)}`;
  return `<div class="lu-status"><div class="spinner"></div><div>Checking ESPN for confirmed line-ups…</div></div>`;
}

function usualXI(ctx) {
  const block = (t) => {
    const u = ctx.comp.info[t].usual;
    return `<div><b>${esc(t)}</b><div class="xi">${u.length ? u.map(([n, s]) => `<span>${esc(n)}<small>${pct(s)}</small></span>`).join("") : "<span>No line-up history</span>"}</div></div>`;
  };
  return `<details style="margin-top:10px"><summary class="note" style="cursor:pointer">Usual starting XI (share of last 10 games started)</summary>
    <div class="grid two" style="margin-top:10px">${block(ctx.home)}${block(ctx.away)}</div></details>`;
}

async function checkLineups(ctx) {
  const m = compMeta(ctx.comp.name);
  const hid = ctx.comp.info[ctx.home].espn, aid = ctx.comp.info[ctx.away].espn;
  const body = () => $("#lineupBody");
  if (!m?.lineups) return;
  if (!hid || !aid) {
    body().innerHTML = `<div class="note">ESPN doesn't list one of these teams, so the prediction uses form only.</div>${usualXI(ctx)}`;
    return;
  }
  let data;
  try {
    data = await getJSON(`/api/lineups?slug=${m.lineups}&home=${hid}&away=${aid}`);
  } catch {
    data = { status: "error" };
  }
  if (!body() || S.currentCtx !== ctx) return;   // a newer prediction was started meanwhile
  if (data.status === "confirmed") {
    const P = S.meta.lineup_params;
    const mh = lineupMetrics(ctx.comp.info[ctx.home].luh, data.home_xi.map((x) => x[0]), P);
    const ma = lineupMetrics(ctx.comp.info[ctx.away].luh, data.away_xi.map((x) => x[0]), P);
    const hInfo = ctx.comp.info[ctx.home], aInfo = ctx.comp.info[ctx.away];
    const hi = lineupImportance(hInfo.luh, hInfo.luc, data.home_xi.map((x) => x[0]), P);
    const ai = lineupImportance(aInfo.luh, aInfo.luc, data.away_xi.map((x) => x[0]), P);
    const feats = lineupFeatures(mh, ma, P.center, hi, ai);
    ctx.importance = { [ctx.home]: hi, [ctx.away]: ai };
    ctx.lineup = feats.lu_known ? feats : null;
    const nm = (t, id) => ctx.comp.info[t].pn[id] || id;
    ctx.lineupNote = [[ctx.home, mh], [ctx.away, ma]].filter(([, r]) => r)
      .map(([t, r]) => `${t}: XI strength ${pct(r.strength)}, missing regulars: ${r.missing.map((id) => nm(t, id)).join(", ") || "none"}`).join("; ");
    if (ctx.lineup) render(ctx, predictPair(ctx.comp, ctx.i, ctx.j, ctx.neutral, ctx.lineup, ctx.odds, ctx.rates));
    const side = (t, xi, r) => `<div><b>${esc(t)}</b>
      ${r ? `<div><span class="strength">${pct(r.strength)}</span> <span class="note">usual-XI strength · ${r.missing.length ? `${r.missing.length} regular(s) missing` : "full strength"}</span></div>` : ""}
      ${ctx.importance?.[t] != null ? `<div class="note">⚽ Attacking output in this XI: <b class="${ctx.importance[t] < -0.05 ? "neg-t" : ""}">${ctx.importance[t] >= 0 ? "+" : ""}${(ctx.importance[t] * 100).toFixed(0)}%</b> vs usual (goals, assists, shots of the players starting)</div>` : ""}
      <div class="xi">${xi.map(([, n, pos]) => `<span>${esc(n)}<small>${esc(pos)}</small></span>`).join("")}
      ${r ? r.missing.map((id) => `<span class="miss">✕ ${esc(nm(t, id))}</span>`).join("") : ""}</div></div>`;
    $("#lineupBody").innerHTML = `<div class="lu-status ok">✅ <div><b>Confirmed line-ups are in, and the prediction above includes them.</b></div></div>
      <div class="grid two" style="margin-top:12px">${side(ctx.home, data.home_xi, mh)}${side(ctx.away, data.away_xi, ma)}</div>`;
  } else if (data.status === "not_announced") {
    const when = new Date(data.kickoff).toLocaleString(undefined, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    body().innerHTML = `<div class="lu-status">⏳ <div>Match found (${when}), but line-ups aren't out yet. ESPN usually publishes them about <b>1 hour before kickoff</b>. Predict again then to include them.</div></div>${usualXI(ctx)}`;
  } else if (data.status === "not_found") {
    body().innerHTML = `<div class="note">No match between these teams in the next few days, so the prediction uses form only.</div>${usualXI(ctx)}`;
  } else {
    body().innerHTML = `<div class="note">Couldn't reach ESPN right now. The prediction uses form only.</div>${usualXI(ctx)}`;
  }
}

// ---------- AI ----------
function logText(rows) {
  return rows.map((r) => `${r.d} (${r.v}) vs ${r.o} ${r.gf}-${r.ga} xG ${r.xf ?? "n/a"}-${r.xa ?? "n/a"} SoT ${r.sf ?? "?"}-${r.sa ?? "?"} [${r.c}]`).join("\n");
}

function mdToHTML(md) {
  return esc(md)
    .replace(/^### (.*)$/gm, "<h3>$1</h3>")
    .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
    .replace(/^\s*[*-] (.*)$/gm, "<li>$1</li>")
    .replace(/(<li>.*<\/li>\n?)+/g, (m) => `<ul>${m}</ul>`)
    .replace(/\n{2,}/g, "<br><br>");
}

function squad(comp, t) {
  return (comp.info[t]?.usual || []).map(([n]) => n).join(", ");
}

function finalCard(f) {
  const row = (k, v, p) => `<div><small>${k}</small><b>${esc(v)}</b>${p != null ? `<span>${pct(p)}</span>` : ""}</div>`;
  return `<div class="final"><div class="final-top"><small>FINAL PREDICTION</small><b>${esc(f.result)}</b><span>${pct(f.resultProb)} · confidence: ${esc(f.strength)}</span></div>
    <div class="final-grid">${row("Score", f.score, f.scoreProb)}${row("Goals", f.goals, f.goalsProb)}${row("Both teams score", f.btts, f.bttsProb)}${row("Safest pick", f.safe, f.safeProb)}</div>
    <div class="final-also">⭐ Best pick from all markets: <b>${esc(f.best)}</b> ${pct(f.bestProb)}</div>
    <div class="final-also">Also likely: ${f.others.map((x) => `<b>${x.score}</b> ${pct(x.prob)}`).join(" · ")}. Exact scores are hard: about 1 in 9 is right.</div></div>`;
}

async function runAI(ctx) {
  const btn = $("#aiBtn"), out = $("#aiOut");
  btn.disabled = true;
  const bb = bestBet(betMenu(ctx.p)), f = { ...finalPick(ctx.p, ctx.home, ctx.away), best: betName(bb[0], ctx.home, ctx.away), bestProb: bb[1] }, card = finalCard(f);   // always shown, even if Gemini is unavailable
  const finalText = `Result: ${f.result} (${pct(f.resultProb)}). Score: ${ctx.home} ${f.score} ${ctx.away} (${pct(f.scoreProb)}; next most likely ${f.others.map((x) => `${x.score} ${pct(x.prob)}`).join(", ")}). ${f.goals} (${pct(f.goalsProb)}). Both teams to score: ${f.btts} (${pct(f.bttsProb)}). Safest pick: ${f.safe} (${pct(f.safeProb)}). Best pick from all markets: ${f.best} (${pct(f.bestProb)}). Confidence: ${f.strength}.`;
  out.innerHTML = `${card}<div class="lu-status"><div class="spinner"></div><div>Writing the analysis… (10–20 seconds)</div></div>`;
  const [a, b] = [ctx.i, ctx.j].sort((x, y) => x - y);
  const h2h = (ctx.comp.h2h[`${a}|${b}`] || []).map(([d, h, hs, as, aw]) => `${d} ${h} ${hs}-${as} ${aw}`).join("\n");
  const p = ctx.p;
  try {
    const r = await fetch("/api/analyze", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ home: ctx.home, away: ctx.away, competition: ctx.comp.name,
        slug: compMeta(ctx.comp.name)?.lineups, homeId: ctx.comp.info[ctx.home].espn, awayId: ctx.comp.info[ctx.away].espn, H: p.H, D: p.D, A: p.A,
        lamH: p.lamH, lamA: p.lamA, over25: p.goals["over_2.5"], btts: p.goals.btts,
        homeLog: logText([...ctx.comp.info[ctx.home].recent].reverse()), awayLog: logText([...ctx.comp.info[ctx.away].recent].reverse()),
        homeLast: ctx.comp.info[ctx.home].recent.at(-1)?.d, awayLast: ctx.comp.info[ctx.away].recent.at(-1)?.d,
        h2hLog: h2h, final: finalText, oddsNote: p.withOdds ? "The percentages above already include bookmaker odds." : "", lineupNote: ctx.lineupNote, homeSquad: squad(ctx.comp, ctx.home), awaySquad: squad(ctx.comp, ctx.away) }),
    }).then((x) => x.json());
    const src = (r.sources || []).filter((x) => /^https?:\/\//.test(x.uri))
      .map((x) => `<a href="${esc(x.uri)}" target="_blank" rel="noopener">${esc(x.title)}</a>`).join(" · ");
    const note = r.searched ? `<div class="note" style="margin-top:12px">🔎 Team news checked on Google today.${src ? ` Sources: ${src}` : ""}</div>`
      : r.searched === false ? `<div class="note" style="margin-top:12px">${r.news?.length
        ? `📰 Team news from ESPN, last 7 days: ${r.news.filter((x) => /^https:\/\//.test(x.uri)).slice(0, 6).map((x) => `<a href="${esc(x.uri)}" target="_blank" rel="noopener">${esc(x.title)}</a>`).join(" · ")}`
        : r.newsDown ? "Written with the model's data only. ESPN's news couldn't be reached just now."
        : "Written with the model's data only. ESPN has no injury or team news for these teams this week."}</div>` : "";
    out.innerHTML = card + mdToHTML(r.text || "No answer.") + note;
  } catch {
    out.innerHTML = `${card}<div class="note">The written analysis is unavailable right now. The prediction above comes from the model.</div>`;
  }
  btn.disabled = false;
}

// ---------- FIXTURES ----------
async function initFixtures() {
  await S.fixturesReady;
  if (!S.fixtures) throw new Error("no fixtures");
  $("#strongOnly").onchange = renderFixtures;
  renderFixtures();
}

// "Model alone" line under a fixture's main pick
function p2(f) {
  if (!f.p.withOdds) return "";
  const n = { H: f.home, D: "Draw", A: f.away }[f.own];
  return `<small class="own ${f.clash ? "neg-t" : ""}">${f.clash ? "⚠️ " : ""}Model alone: ${esc(n)} ${pct(f.ownP)}</small>`;
}

function renderFixtures() {
  const today = new Date().toLocaleDateString("en-CA");  // YYYY-MM-DD, local time
  const all = S.fixtures.filter((f) => f.date >= today).map((f) => {
    const mk = S.meta.market_model?.[f.kind];
    const p = predict(f.raw, { maxGoals: S.meta.score_model.max_goals, rho: S.meta.score_model.rho,
      ...(mk && f.odds ? { market: mk, odds: f.odds } : {}), ...(f.rates ? { rates: f.rates } : {}) });
    const alone = predict(f.raw), own = favourite(alone);
    return { ...f, p, L: label(p, f.kind), own, ownP: alone[own], best: bestBet(betMenu(p)), clash: p.withOdds && own !== favourite(p) };
  });
  const comps = ["All", ...new Set(all.map((f) => f.comp))];
  if (!comps.includes(S.fxFilter)) S.fxFilter = "All";
  $("#fxChips").innerHTML = comps.map((c) => `<button class="chip ${c === S.fxFilter ? "on" : ""}" data-c="${esc(c)}">${c === "All" ? "All" : `${compMeta(c)?.icon || "⚽"} ${esc(c)}`}</button>`).join("");
  $("#fxChips").querySelectorAll(".chip").forEach((b) => (b.onclick = () => { S.fxFilter = b.dataset.c; renderFixtures(); }));
  let list = all.filter((f) => S.fxFilter === "All" || f.comp === S.fxFilter);
  if ($("#strongOnly").checked) list = list.filter((f) => f.L.strong);
  if (!list.length) {
    $("#fxList").innerHTML = `<div class="card empty">No fixtures to show yet.<br><span class="note">League games (with odds) are usually published by Friday for the weekend. The site refreshes every day.</span></div>`;
    return;
  }
  const byDay = {};
  list.forEach((f) => (byDay[f.date] ??= []).push(f));
  $("#fxList").innerHTML = Object.entries(byDay).map(([d, fs]) => `
    <div class="fx-day">${new Date(d + "T12:00:00").toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" })}</div>
    ${fs.sort((a, b) => b.L.conf - a.L.conf).map((f) => {
      const name = { H: f.home, D: "Draw", A: f.away }[f.L.best];
      const o = f.odds?.[f.L.best];
      return `<div class="card fx ${f.L.strong ? "strong" : ""}">
        <div><div class="comp">${compMeta(f.comp)?.icon || "⚽"} ${esc(f.comp)}</div>
          <div class="teams">${esc(f.home)}<span class="vs">vs</span>${esc(f.away)}</div></div>
        <div class="bars"><div class="mini-split">${["H", "D", "A"].map((k) => `<div style="width:${f.p[k] * 100}%;background:${COLORS[k]}"></div>`).join("")}</div>
          <div class="mini-legend"><span>${pct(f.p.H)}</span><span>${pct(f.p.D)}</span><span>${pct(f.p.A)}</span></div>
          <div class="mini-legend"><span>O2.5 ${pct(f.p.goals["over_2.5"])}</span><span>BTTS ${pct(f.p.goals.btts)}</span></div></div>
        <div class="pick fx-pick"><small>Best pick</small><b>${esc(betName(f.best[0], f.home, f.away))}</b><small>${pct(f.best[1])}</small>
          <small class="own">Winner: ${esc(name)} ${pct(f.L.conf)}${f.L.strong ? '<span class="tag">STRONG</span>' : ""}${o ? ` @${o.toFixed(2)} ${edgeHTML(f.L.conf, o)}` : ""}</small>${p2(f)}</div>
      </div>`;
    }).join("")}`).join("");
}

// ---------- SLIPS ----------
async function initSlips() {
  try { S.slips = await getJSON("/data/slips.json"); } catch { $("#slips").innerHTML = `<div class="card empty">Slips not available.</div>`; return; }
  S.slipStyle = "best";
  renderSlips();
}

function slipCard(s, double) {
  const now = Date.now();
  const rule = s.legs.length && s.target <= 10 ? `<span class="tag-safe">every pick ${pct(s.min_leg_prob)}+</span>` : "";
  if (!s.legs.length) return `<div class="card slip"><div class="slip-head"><div class="slip-target">${s.target} odds ${rule}</div></div>
    <div class="note">${double ? "No sensible 2-game pair reaches these odds today, so none is shown." : "Not enough games on this day to reach these odds in this style."}</div></div>`;
  const started = s.legs.some((l) => l.kickoff && Date.parse(l.kickoff) < now);
  return `<div class="card slip">
    <div class="slip-head">
      <div><div class="slip-target">${s.target} odds ${rule}</div><div class="note">${s.legs.length} selections · total <b>${s.total_odds.toFixed(2)}</b></div></div>
      <div class="slip-chance"><b>${pct(s.chance, s.chance < 0.1 ? 1 : 0)}</b><small>chance all win</small></div>
    </div>
    ${started ? `<div class="warn">Some of these games have already kicked off. The list refreshes every morning.</div>` : ""}
    <div class="slip-legs">${s.legs.map((l) => {
      const k = l.kickoff ? new Date(l.kickoff).toLocaleString(undefined, { weekday: "short", hour: "2-digit", minute: "2-digit" })
        : new Date(l.date + "T12:00:00").toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
      const fam = { result: "Result", chance: "Double chance / handicap", goals: "Goals" }[l.family] || "";
      return `<div class="slip-leg"><div><div class="leg-pick">${esc(l.pick)}</div>
        <div class="note">${compMeta(l.comp)?.icon || "⚽"} ${esc(l.home)} v ${esc(l.away)} · ${esc(k)}${fam ? ` · <span class="fam fam-${l.family}">${fam}</span>` : ""}</div></div>
        <div class="leg-odds"><b>${l.odds.toFixed(2)}${l.estimated ? "*" : ""}</b><small>${pct(l.prob)}</small></div></div>`;
    }).join("")}</div>
    <div class="note">Stake 100 → returns ${Math.round(100 * s.total_odds).toLocaleString()} if all win. Average return per 100 staked: <b>${Math.round(100 * s.expected_return)}</b>${s.expected_return < 1 ? " (below 100 = loses money on average)" : ""}.</div>
  </div>`;
}

function renderSlips() {
  const d = S.slips;
  // a slip only uses one day's games: show today's (Lagos time), or the next day that has games
  const lagosDay = (ms) => new Date(ms).toLocaleDateString("en-CA", { timeZone: "Africa/Lagos" });
  const today = lagosDay(Date.now()), tomorrow = lagosDay(Date.now() + 864e5);
  const days = (d.days || []).filter((x) => x.date >= today);
  if (!days.length) { $("#slips").innerHTML = `<div class="card empty">No upcoming games with odds right now. New slips are built every morning.</div>`; return; }
  const day = days.find((x) => x.date === S.slipDay) || days[0];
  const dayName = (x) => x === today ? "Today" : x === tomorrow ? "Tomorrow"
    : new Date(x + "T12:00:00").toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
  const when = new Date(day.built_at || d.generated_at).toLocaleString(undefined, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  const style = day.styles.find((x) => x.key === S.slipStyle) || day.styles[0];
  $("#slips").innerHTML = `<div class="info">🎟️ Each slip is the combination of <b>one day's games</b> with the highest chance of all winning for that total odds. Chances use the model + bookmaker odds (the most accurate version in testing). ${day.date === today && lagosDay(Date.parse(day.built_at || d.generated_at)) === today ? "🔒 Today's slips are locked, so they won't change after you bet. " : ""}Built ${esc(when)} from ${day.matches} matches on this day.</div>
    ${days[0].date !== today ? `<div class="note" style="margin-top:10px">No more games with odds today, so this shows the next match day.</div>` : ""}
    <div class="chips" id="slipDays">${days.map((x) => `<button class="chip ${x === day ? "on" : ""}" data-d="${x.date}">${esc(dayName(x.date))} (${x.matches})</button>`).join("")}</div>
    <div class="chips" id="slipChips">${day.styles.map((x) => `<button class="chip ${x.key === style.key ? "on" : ""}" data-k="${x.key}">${esc(x.name)}</button>`).join("")}</div>
    <div class="note" style="margin:6px 0 12px">${esc(style.desc)}</div>
    ${style.slips.map((s) => slipCard(s, style.key === "double")).join("")}
    <div class="note" style="margin-bottom:10px">5 and 10-odds slips aim for picks with an 80%+ chance each. One day often doesn't have enough of them, so the slip then uses the safest level that can reach the odds; the green tag shows it.</div>
    <div class="warn">Be honest with yourself: more odds = much lower chance. Every extra selection also adds the bookmaker's margin, so accumulators lose more on average than single bets. * = estimated from the 1X2 prices; check your bookmaker's real price. Odds move, so check them before you bet, and stake only what you can afford to lose.</div>`;
  $("#slipDays").querySelectorAll(".chip").forEach((b) => (b.onclick = () => { S.slipDay = b.dataset.d; renderSlips(); }));
  $("#slipChips").querySelectorAll(".chip").forEach((b) => (b.onclick = () => { S.slipStyle = b.dataset.k; renderSlips(); }));
}

// ---------- RESULTS (track record) ----------
async function initResults() {
  try { S.record = await getJSON("/data/record.json"); } catch { $("#results").innerHTML = `<div class="card empty">Results not available.</div>`; return; }
  renderResults();
}

function renderResults() {
  const R = S.record, s = R.summary, a = s.all;
  const dayName = (d) => new Date(d + "T12:00:00").toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
  if (!R.matches.length && !a) { $("#results").innerHTML = `<div class="card empty">No results yet.</div>`; return; }
  const kpi = (k, hit, n, c) => `<div class="kpi"><div class="k">${k}</div><div class="v">${pct(hit / n)}</div><div class="c">${hit} of ${n}${c ? ` · ${c}` : ""}</div></div>`;
  const profit = (back, n) => `${back >= n ? "+" : "−"}${Math.abs(Math.round((back - n) * 100)).toLocaleString()}`;
  const days = [...new Set(R.matches.map((m) => m.day))];
  const day = days.includes(S.resDay) ? S.resDay : days.find((d) => R.matches.some((m) => m.day === d && Array.isArray(m.res))) || days[0];
  const ms = R.matches.filter((m) => m.day === day).sort((x, y) => (x.ko || "").localeCompare(y.ko || "") || y.conf - x.conf);
  const done = ms.filter((m) => Array.isArray(m.res)), mark = (ok) => `<span class="mk ${ok ? "ok" : "no"}">${ok ? "✓" : "✕"}</span>`;
  const name = (m, k) => ({ H: `${m.home} to win`, D: "Draw", A: `${m.away} to win`, "1X": `${m.home} or draw`, X2: `${m.away} or draw` }[k]);
  const own = (m) => "HDA"[m.m.indexOf(Math.max(...m.m))];
  const row = (m) => {
    const r = Array.isArray(m.res) ? m.res : null, M = (k) => (r ? mark(betWon(k, r)) : "");
    const top = m.best || m.pick;
    return `<div class="rs ${r ? (betWon(top, r) ? "ok" : "no") : ""}"><div class="rs-top"><b>${esc(m.home)} v ${esc(m.away)}</b><span class="rs-sc">${r ? `${r[0]}-${r[1]}` : m.res === "void" ? "void" : "waiting"}</span></div>
      <div class="note">${compMeta(m.comp)?.icon || "⚽"} ${esc(m.comp)}</div>
      ${m.best ? `<div class="rs-best">${M(m.best)}⭐ ${esc(betName(m.best, m.home, m.away))} <small>${pct(m.best_p)}</small></div>` : ""}
      <div class="rs-picks"><span>${M(m.pick)}${esc(name(m, m.pick))} <small>${pct(m.conf)}${m.odds ? ` @${m.odds.toFixed(2)}` : ""}</small></span>
        ${m.m ? `<span>${M(own(m))}Model alone: ${esc(name(m, own(m)))} <small>${pct(Math.max(...m.m))}</small></span>` : ""}
        ${m.safe !== m.pick ? `<span>${M(m.safe)}${esc(name(m, m.safe))} <small>${pct(m.safe_p)}</small></span>` : ""}
        <span>${M(m.over >= 0.5 ? "O25" : "U25")}${m.over >= 0.5 ? "Over" : "Under"} 2.5 <small>${pct(Math.max(m.over, 1 - m.over))}</small></span></div></div>`;
  };
  const daySlips = R.slips.find((x) => x.day === day);
  $("#results").innerHTML = `<div class="info">📒 Every prediction is saved before kick-off and marked afterwards, good or bad. It can't be changed once a game starts. Started ${esc(dayName(s.since))}. ⭐ Best picks from all markets started on Sun 20 Dec, so earlier days only show who wins and over/under.</div>
    ${a ? `<div class="card" style="margin-top:12px"><h3>All predictions so far</h3><div class="kpis">
      ${a.best_n ? kpi("⭐ Best pick (all markets)", a.best, a.best_n, `expected ${Math.round(a.best_expected)}`) : ""}
      ${kpi("Who wins (model + odds)", a.hits, a.n, `model expected ${Math.round(a.expected)}`)}
      ${a.alone_n ? kpi("Who wins (model alone)", a.alone, a.alone_n, "same games") : ""}
      ${kpi("Safest pick", a.safe, a.n, `expected ${Math.round(a.safe_expected)}`)}
      ${kpi("Over / under 2.5", a.goals, a.n)}
      ${kpi("Both teams score", a.btts, a.n)}
      ${kpi("Exact score", a.score, a.n)}
      ${a.priced ? `<div class="kpi"><div class="k">100 on every result pick</div><div class="v ${a.back >= a.priced ? "" : "neg-t"}">${profit(a.back, a.priced)}</div><div class="c">${a.priced} bets · profit or loss</div></div>` : ""}</div>
      ${a.n < 300 ? `<div class="note" style="margin-top:12px">Only ${a.n} games so far, so luck still plays a big part. It takes a few hundred before these numbers mean much.</div>` : ""}</div>
    <div class="card" style="margin-top:12px"><h3>By confidence</h3>${s.bands.map((b) => `<div class="band ${b.hits / b.n >= 0.65 ? "hi" : ""}"><span>${b.name}</span><div class="track"><i style="width:${(b.hits / b.n) * 100}%"></i></div><b>${b.hits}/${b.n}</b></div>`).join("")}
      <h3 style="margin-top:18px">By competition</h3>${s.comps.map((b) => `<div class="band comp"><span>${esc(b.name)}</span><div class="track"><i style="width:${(b.hits / b.n) * 100}%"></i></div><b>${b.hits}/${b.n}</b></div>`).join("")}</div>` : ""}
    ${s.slips.length ? `<div class="card" style="margin-top:12px"><h3>Slips so far</h3>${s.slips.map((x) => `<div class="band comp"><span>${x.double ? "Doubles · " : ""}${x.target} odds</span><div class="note">won ${x.won} of ${x.n} · expected about ${x.expected.toFixed(1)}</div><b>${profit(x.back, x.n)}</b></div>`).join("")}<div class="note">Profit or loss from staking 100 on each slip.</div></div>` : ""}
    <div class="chips" id="resDays" style="margin-top:16px">${days.map((d) => `<button class="chip ${d === day ? "on" : ""}" data-d="${d}">${esc(dayName(d))}</button>`).join("")}</div>
    ${done.length ? `<div class="note" style="margin:8px 2px">${done.some((m) => m.best) ? `⭐ ${done.filter((m) => m.best && betWon(m.best, m.res)).length} of ${done.filter((m) => m.best).length} best picks right · ` : ""}${done.filter((m) => betWon(m.pick, m.res)).length} of ${done.length} winners right${ms.length > done.length ? ` · ${ms.length - done.length} waiting` : ""}</div>` : `<div class="note" style="margin:8px 2px">Results are filled in by the next nightly update.</div>`}
    ${daySlips ? `<details class="card rs-slips"><summary>🎟️ That day's slips: ${daySlips.slips.filter((x) => x.status === "won").length} won, ${daySlips.slips.filter((x) => x.status === "lost").length} lost, ${daySlips.slips.filter((x) => x.status === "pending").length} waiting</summary>
      ${daySlips.slips.map((x) => `<div class="rs ${x.status === "won" ? "ok" : x.status === "lost" ? "no" : ""}"><div class="rs-top"><b>${esc(x.name)} · ${x.target} odds</b><span class="rs-sc">${x.status === "pending" ? "waiting" : x.status}</span></div>
        <div class="rs-picks">${x.legs.map((l) => `<span>${l.won === true || l.won === false ? mark(l.won) : ""}${esc(l.pick)} <small>${esc(l.home)} v ${esc(l.away)} @${l.odds.toFixed(2)}</small></span>`).join("")}</div></div>`).join("")}</details>` : ""}
    ${ms.map(row).join("")}`;
  $("#resDays").querySelectorAll(".chip").forEach((b) => (b.onclick = () => { const y = scrollY; S.resDay = b.dataset.d; renderResults(); scrollTo(0, y); }));
}

// ---------- ACCURACY ----------
function renderAccuracy() {
  const rep = S.meta.report;
  const block = (kind, title) => {
    const r = rep[kind], c = r.candidates[r.result_model];
    const cmp = r.bookmaker ? `bookmakers ${pct(r.bookmaker.accuracy, 1)}` : `ratings-only ${pct(r.baseline.accuracy, 1)}`;
    const th = S.meta.strong[kind];
    return `<div class="card">
      <h3>${title}</h3>
      <div class="note" style="margin:-6px 0 12px">${r.matches.toLocaleString()} matches used · ${r.test_matches.toLocaleString()} recent matches in the test</div>
      <div class="kpis">
        <div class="kpi"><div class="k">Result accuracy</div><div class="v">${pct(c.accuracy, 1)}</div><div class="c">${cmp}</div></div>
        <div class="kpi"><div class="k">Over/Under 2.5</div><div class="v">${pct(r.over25_accuracy, 1)}</div></div>
        <div class="kpi"><div class="k">Both teams score</div><div class="v">${pct(r.btts_accuracy, 1)}</div></div>
      </div>
      <h3 style="margin-top:18px">How often the pick was right, by confidence</h3>
      ${r.confidence_bands.map((b) => {
        const lo = parseFloat(b.band) / 100;
        return `<div class="band ${lo >= th ? "hi" : ""}"><span>${b.band}</span><div class="track"><i style="width:${b.hit_rate * 100}%"></i></div><b>${pct(b.hit_rate, 1)}</b></div>`;
      }).join("")}
      <div class="note">Green rows = strong picks. Sample sizes: ${r.confidence_bands.map((b) => `${b.band} ${b.matches}`).join(" · ")}</div>
      ${r.market?.kept ? `<div class="info">📈 With bookmaker odds included (model + odds), accuracy on ${r.market.test_matches.toLocaleString()} test matches was <b>${pct(r.market.scores.model_plus_odds.accuracy, 1)}</b>, vs ${pct(r.market.scores.model.accuracy, 1)} for the model alone and ${pct(r.market.scores.bookmaker.accuracy, 1)} for the bookmakers. Strong picks with odds: ${pct(S.meta.strong_with_odds?.[kind] ?? th)}+ confidence.</div>` : ""}
      ${r.market_over25?.kept ? `<div class="info">⚽ Over 2.5 with bookmaker odds: ${pct(r.market_over25.scores.model_plus_odds.accuracy, 1)} (model alone ${pct(r.market_over25.scores.model.accuracy, 1)}).</div>` : ""}
      ${r.market_note ? `<div class="note">${esc(r.market_note)}</div>` : ""}
      ${r.lineup_effect ? `<div class="info">👥 Line-ups: on ${r.lineup_effect.matches.toLocaleString()} test matches where both XIs were known, accuracy went from ${pct(r.lineup_effect.accuracy_without, 1)} (form only) to ${pct(r.lineup_effect.accuracy_with, 1)}.</div>` : ""}
      ${r.backtest?.bets ? `<div class="warn">Honest backtest: betting every "value" edge over 5% at average odds gave ${r.backtest.bets.toLocaleString()} bets, ${pct(r.backtest.win_rate)} won, ROI ${(r.backtest.roi * 100).toFixed(1)}%. No free model reliably beats the bookmakers. Use strong picks and stake small.</div>` : ""}
    </div>`;
  };
  $("#accuracy").innerHTML = `<div class="note" style="margin-bottom:12px">Tested on 2025-26 and 2026-27 matches the model never saw during training.</div>
    ${block("league", "⚽ League matches")}${block("europe", "🏆 European matches (Champions, Europa, Conference League)")}`;
}

// ---------- BOOT ----------
function initTabs() {
  document.querySelectorAll(".tab").forEach((t) => (t.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${t.dataset.tab}`));
  }));
}

(async function boot() {
  initTabs();
  try {
    S.meta = await getJSON("/data/meta.json");
  } catch {
    $("#tab-predict").innerHTML = `<div class="card empty">Couldn't load the data. Check your connection and refresh the page.</div>`;
    return;
  }
  S.fixturesReady = getJSON("/data/fixtures.json").then((f) => { S.fixtures = f; }, () => {});
  renderAccuracy();
  initSlips();
  initResults();
  await initPredict();
  initFixtures().catch(() => ($("#fxList").innerHTML = `<div class="card empty">Fixtures unavailable.</div>`));
})();
