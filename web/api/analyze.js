// POST /api/analyze  -> Gemini write-up of a prediction.
// The key stays on the server: set GEMINI_API_KEY (and optionally GEMINI_MODEL) in
// Vercel -> Project -> Settings -> Environment Variables.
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
    const prompt = `You are a careful football analyst. Be honest about uncertainty; never promise wins.

MATCH: ${clip(b.home)} (home) vs ${clip(b.away)} (away) — ${clip(b.competition)}
STATISTICAL MODEL (trained on 36k+ matches across 22 competitions, roughly as accurate as bookmakers):
  Home win ${pct(b.H)}, Draw ${pct(b.D)}, Away win ${pct(b.A)}
  Expected goals ${Number(b.lamH).toFixed(2)} - ${Number(b.lamA).toFixed(2)}; Over 2.5: ${pct(b.over25)}; BTTS: ${pct(b.btts)}

${clip(b.home)} last 5 (xG and shots on target included):
${clip(b.homeLog)}
${clip(b.away)} last 5:
${clip(b.awayLog)}
Head-to-head:
${clip(b.h2hLog) || "none"}

Team news / line-ups: ${clip(b.lineupNote) || "not known yet"}

Tasks: 1) Is either team over- or under-performing its xG (luck likely to turn)? 2) Key matchup factors.
3) Which market looks most reliable given the numbers (1X2, double chance, over/under, BTTS) and why.
Use markdown headings: ### The Deep Dive, ### Most Reliable Angle, ### Risks, ### Final Verdict (one sentence).`;
    const model = process.env.GEMINI_MODEL || "gemini-2.5-flash";
    const r = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": key },
      body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }] }),
    });
    const j = await r.json();
    const text = j?.candidates?.[0]?.content?.parts?.map((p) => p.text).join("") ||
      `⚠️ AI analysis unavailable (${j?.error?.status || r.status}).`;
    res.end(JSON.stringify({ text }));
  } catch (err) {
    res.statusCode = 500;
    res.end(JSON.stringify({ text: "⚠️ AI analysis unavailable right now. The model numbers still work." }));
  }
}
