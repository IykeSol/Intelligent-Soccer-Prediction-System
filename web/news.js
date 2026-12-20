// Recent ESPN headlines about a team (free, no key). Used by api/analyze.js; mirrored by news.py for Streamlit.
const API = "https://site.api.espn.com/apis/site/v2/sports/soccer";
const SLUGS = new Set(["eng.1", "esp.1", "ger.1", "ita.1", "fra.1", "uefa.champions", "uefa.europa", "uefa.europa.conf"]);
const TEAM_NEWS = /\b(injur\w*|returns?|returning|miss(es|ed|ing)?|ruled out|sidelined|doubt\w*|fitness|suspen\w*|banned|line-?ups?|coach|manager|sacked|broken?|surgery|illness)\b/i;
const clean = (v, n) => String(v ?? "").replace(/[\u0000-\u001f<>`]+/g, " ").replace(/\s+/g, " ").trim().slice(0, n);

export async function teamNews(slug, id, { days = 7, max = 5, now = Date.now() } = {}) {
  if (!SLUGS.has(slug) || !/^\d{1,8}$/.test(String(id ?? ""))) return [];
  for (let k = 0; k < 2; k++) {
    try {
      const r = await fetch(`${API}/${slug}/news?team=${id}&limit=25`, { signal: AbortSignal.timeout(4000) });
      if (r.ok) return pickNews((await r.json()).articles || [], String(id), { days, max, now });
    } catch { /* try once more */ }
  }
  return null;   // ESPN not reachable (different from "no news"); news is a bonus and never blocks the analysis
}

// Keep stories from the last week that are really about this team, team news (injuries, returns, coach) first
export function pickNews(articles, id, { days = 7, max = 5, now = Date.now() } = {}) {
  return articles.map((a) => {
    const teams = (a.categories || []).filter((c) => c.type === "team").map((c) => String(c.teamId ?? c.team?.id ?? ""));
    const title = clean(a.headline, 160), text = clean(a.description, 260);
    return { title, text, date: String(a.published || "").slice(0, 10), at: Date.parse(a.published), teams,
      uri: /^https:\/\/([\w-]+\.)*espn\.[a-z.]+\//.test(a.links?.web?.href || "") ? a.links.web.href : null, first: TEAM_NEWS.test(`${title} ${text}`) };
  }).filter((a) => a.title && a.at <= now && now - a.at <= days * 864e5 && a.teams.includes(id) && a.teams.length <= 4
    && !/rumou?rs|transfer talk/i.test(a.title))
    .sort((a, b) => b.first - a.first || b.at - a.at).slice(0, max).map(({ title, text, date, uri, first }) => ({ title, text, date, uri, team: first }));
}
