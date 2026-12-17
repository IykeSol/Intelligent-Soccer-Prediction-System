// POST /api/analyze  -> Gemini write-up of a prediction.
// The key stays on the server: set GEMINI_API_KEY (and optionally GEMINI_MODEL) in
// Vercel -> Project -> Settings -> Environment Variables.
//
// Gemini's own memory is out of date (old managers, old transfers), so the prompt gives it
// today's date and our data, and Google Search grounding lets it check current team news.
// If search isn't available on the key, it falls back to our data only and says so.
const MAX = 2500;
const clip = (v) => String(v ?? "").slice(0, MAX);
const pct = (v) => `${Math.round(Number(v) * 100)}%`;

async function readBody(req) {
  if (req.body && typeof req.body === "object") return req.body;
  let raw = "";
  for await (const chunk of req) {
    raw += chunk;
    if (raw.length > 30000) throw new Error("too large");
  }
  return JSON.parse(raw || "{}");
}

function buildPrompt(b, withSearch) {
  const today = new Date().toISOString().slice(0, 10);
  const rules = withSearch
    ? `- Your training memory about clubs is OUT OF DATE (managers, transfers, injuries change every season).
- Use Google Search to check CURRENT team news for this match: the current head coach of each team,
  injuries and suspensions, from sources published in the last 2 weeks before ${today}.
- Only name a coach or player if the data below or a recent search result confirms they are at the club NOW.
  If you can't confirm something, leave it out. Never rely on memory for names.`
    : `- Your training memory about clubs is OUT OF DATE (managers, transfers, injuries change every season).
- Do NOT name any coach or manager. Only name players listed in the data below.
- Base the analysis only on the data below.`;
  return `You are a careful football analyst. Today's date is ${today}. Be honest about uncertainty; never promise wins.

RULES:
${rules}

MATCH: ${clip(b.home)} (home) vs ${clip(b.away)} (away) — ${clip(b.competition)}
STATISTICAL MODEL (trained on 36k+ matches across 22 competitions, roughly as accurate as bookmakers):
  Home win ${pct(b.H)}, Draw ${pct(b.D)}, Away win ${pct(b.A)}
  Expected goals ${Number(b.lamH).toFixed(2)} - ${Number(b.lamA).toFixed(2)}; Over 2.5: ${pct(b.over25)}; BTTS: ${pct(b.btts)}

${clip(b.home)} current regular starters (from their latest line-ups): ${clip(b.homeSquad) || "unknown"}
${clip(b.away)} current regular starters (from their latest line-ups): ${clip(b.awaySquad) || "unknown"}

${clip(b.home)} last 5 (xG and shots on target included):
${clip(b.homeLog)}
${clip(b.away)} last 5:
${clip(b.awayLog)}
Head-to-head:
${clip(b.h2hLog) || "none"}

Confirmed line-ups for this match: ${clip(b.lineupNote) || "not announced yet"}

Tasks: 1) Is either team over- or under-performing its xG (luck likely to turn)? 2) Key matchup factors${withSearch ? ", including current injuries/suspensions you found" : ""}.
3) Which market looks most reliable given the numbers (1X2, double chance, over/under, BTTS) and why.
Use markdown headings: ### The Deep Dive, ### Most Reliable Angle, ### Risks, ### Final Verdict (one sentence).`;
}

async function ask(key, model, b, withSearch) {
  const body = { contents: [{ parts: [{ text: buildPrompt(b, withSearch) }] }] };
  if (withSearch) body.tools = [{ google_search: {} }];
  const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": key },
    body: JSON.stringify(body),
  });
  const j = await r.json();
  const cand = j?.candidates?.[0];
  const text = cand?.content?.parts?.map((p) => p.text || "").join("").trim();
  if (!r.ok || !text) return { ok: false, status: j?.error?.status || r.status };
  const sources = (cand.groundingMetadata?.groundingChunks || [])
    .map((c) => c.web).filter((w) => w?.uri)
    .slice(0, 6).map((w) => ({ title: String(w.title || "source").slice(0, 80), uri: w.uri }));
  return { ok: true, text, sources, searched: withSearch };
}

export default async function handler(req, res) {
  res.setHeader("Content-Type", "application/json");
  if (req.method !== "POST") {
    res.statusCode = 405;
    return res.end(JSON.stringify({ error: "POST only" }));
  }
  const key = process.env.GEMINI_API_KEY;
  if (!key) {
    return res.end(JSON.stringify({ text: "ℹ️ AI analysis isn't set up yet: add GEMINI_API_KEY in the Vercel project settings." }));
  }
  try {
    const b = await readBody(req);
    const model = process.env.GEMINI_MODEL || "gemini-2.5-flash";
    let out = await ask(key, model, b, true);
    if (!out.ok) out = await ask(key, model, b, false);
    if (!out.ok) return res.end(JSON.stringify({ text: `⚠️ AI analysis unavailable (${out.status}).` }));
    res.end(JSON.stringify(out));
  } catch (err) {
    res.statusCode = 500;
    res.end(JSON.stringify({ text: "⚠️ AI analysis unavailable right now. The model numbers still work." }));
  }
}
