// GET /api/lineups?slug=eng.1&home=<espn team id>&away=<espn team id>
// Finds the next match between the two teams on ESPN and returns the confirmed starting XIs
// (published about an hour before kick-off). No API key needed.
const ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer";
const SLUGS = new Set(["eng.1", "esp.1", "ger.1", "ita.1", "fra.1", "uefa.champions", "uefa.europa", "uefa.europa.conf"]);

const ymd = (d) => d.toISOString().slice(0, 10).replaceAll("-", "");

function starters(summary) {
  const out = {};
  for (const r of summary.rosters || []) {
    const xi = (r.roster || []).filter((p) => p.starter)
      .map((p) => [String(p.athlete.id), p.athlete.displayName || "", p.position?.abbreviation || ""]);
    if (xi.length >= 10) out[String(r.team.id)] = xi;
  }
  return out;
}

export default async function handler(req, res) {
  const q = new URL(req.url, "http://x").searchParams;
  const slug = q.get("slug"), home = q.get("home"), away = q.get("away");
  res.setHeader("Content-Type", "application/json");
  if (!SLUGS.has(slug) || !/^\d+$/.test(home || "") || !/^\d+$/.test(away || "")) {
    res.statusCode = 400;
    return res.end(JSON.stringify({ error: "bad request" }));
  }
  try {
    for (let d = -1; d < 4; d++) {
      const day = new Date(Date.now() + d * 86400000);
      const sb = await fetch(`${ESPN}/${slug}/scoreboard?dates=${ymd(day)}`).then((r) => r.json());
      for (const e of sb.events || []) {
        const t = Object.fromEntries(e.competitions[0].competitors.map((c) => [c.homeAway, String(c.team.id)]));
        if (t.home !== home || t.away !== away) continue;
        const state = (e.status || e.competitions[0].status)?.type?.state;
        if (state === "post") continue;   // already played (e.g. yesterday): not the upcoming match
        const sum = await fetch(`${ESPN}/${slug}/summary?event=${e.id}`).then((r) => r.json());
        const xi = starters(sum);
        const hx = xi[home], ax = xi[away];
        res.setHeader("Cache-Control", "s-maxage=300, stale-while-revalidate=60");
        return res.end(JSON.stringify({
          status: hx && ax ? "confirmed" : "not_announced", kickoff: e.date, home_xi: hx || null, away_xi: ax || null,
        }));
      }
    }
    res.setHeader("Cache-Control", "s-maxage=1800");
    res.end(JSON.stringify({ status: "not_found" }));
  } catch (err) {
    res.statusCode = 502;
    res.end(JSON.stringify({ status: "error", error: "ESPN unavailable" }));
  }
}
