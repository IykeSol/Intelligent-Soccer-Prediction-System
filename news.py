"""
Recent ESPN headlines about a team (free, no key) for the AI analyst in app.py. Mirrors web/news.js.
"""
import re

import pandas as pd
import requests

from lineups import LINEUP_COMPS, load_name_map

TEAM_NEWS = re.compile(r"\b(injur\w*|returns?|returning|miss(es|ed|ing)?|ruled out|sidelined|doubt\w*|fitness|suspen\w*|banned|line-?ups?|coach|manager|sacked|broken?|surgery|illness)\b", re.I)


def _clean(v, n):
    return re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f<>`]+", " ", str(v or ""))).strip()[:n]


def pick_news(articles, team_id, days=7, limit=5, now=None):
    """Stories from the last week that are really about this team, team news (injuries, returns, coach) first."""
    now, out = now or pd.Timestamp.now(tz="UTC"), []
    for a in articles:
        teams = [str(c.get("teamId") or (c.get("team") or {}).get("id") or "") for c in a.get("categories", []) if c.get("type") == "team"]
        title, text, at = _clean(a.get("headline"), 160), _clean(a.get("description"), 260), pd.Timestamp(a["published"])
        if not title or not (pd.Timedelta(0) <= now - at <= pd.Timedelta(days=days)) or str(team_id) not in teams or len(teams) > 4 \
                or re.search(r"rumou?rs|transfer talk", title, re.I):
            continue
        uri = ((a.get("links") or {}).get("web") or {}).get("href") or ""
        out.append((bool(TEAM_NEWS.search(f"{title} {text}")), at, {"title": title, "text": text, "date": a["published"][:10],
                                                                     "team": bool(TEAM_NEWS.search(f"{title} {text}")),
                                                                     "uri": uri if re.match(r"https://([\w-]+\.)*espn\.[a-z.]+/", uri) else None}))
    return [x[2] for x in sorted(out, key=lambda x: (x[0], x[1]), reverse=True)[:limit]]


def team_news(team, competition):
    slug, tid = LINEUP_COMPS.get(competition), {v: k for k, v in load_name_map().items()}.get(team)
    if not slug or not tid:
        return []
    for _ in range(2):
        try:
            r = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/news", params={"team": tid, "limit": 25}, timeout=5)
            r.raise_for_status()
            return pick_news(r.json().get("articles", []), tid)
        except Exception:
            continue
    return None      # ESPN not reachable (different from "no news"); news is a bonus and never blocks the analysis
