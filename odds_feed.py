"""
Upcoming fixtures with live bookmaker odds from ESPN's free scoreboard (DraftKings prices).

Covers the 18 domestic leagues and the 3 European cups for the next few days, so the slips
and the "model + odds" predictions also work for Champions/Europa/Conference League games,
which football-data.co.uk has no odds for.

Odds returned (decimal): H, D, A, and when offered O25/U25 (over/under 2.5 goals) and the real
double-chance prices 1X / X2 (ESPN's +0.5 / -0.5 goal lines).
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests

from europe_data import ESPN_DOMESTIC, EUROPE
from lineups import load_name_map

URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={day}"


def american_to_decimal(v):
    try:
        v = float(str(v).replace("+", ""))
    except (TypeError, ValueError):
        return None
    if v == 0:
        return None
    return round(1 + (v / 100 if v > 0 else 100 / -v), 3)


def _price(side):
    """ESPN gives {'open': {...}, 'close': {...}}; 'close' is the latest price."""
    if not isinstance(side, dict):
        return None, None
    cur = side.get("close") or side.get("open") or {}
    return american_to_decimal(cur.get("odds")), cur.get("line")


def parse_odds(comp):
    for o in comp.get("odds") or []:
        if not isinstance(o, dict):
            continue
        ml = o.get("moneyline") or {}
        h, _ = _price(ml.get("home"))
        d, _ = _price(ml.get("draw"))
        a, _ = _price(ml.get("away"))
        if not (h and d and a):
            continue
        out = {"H": h, "D": d, "A": a}
        tot = o.get("total") or {}
        ov, ol = _price(tot.get("over"))
        un, ul = _price(tot.get("under"))
        # over/under at whatever line is offered: keys O25/U25, O35/U35, O15/U15 ...
        for price, line, tag in ((ov, ol, "O"), (un, ul, "U")):
            try:
                x = float(str(line).lstrip("ou"))
            except ValueError:
                continue
            if price and x % 1 == 0.5:
                out[f"{tag}{int(x * 10)}"] = price
        sp = o.get("pointSpread") or {}
        for side, s in (("home", "H"), ("away", "A")):
            price, line = _price(sp.get(side))
            if not price:
                continue
            if str(line) == "+0.5":              # +0.5 goals = win or draw
                out["1X" if s == "H" else "X2"] = price
            elif line and str(line) not in ("-0.5",):
                try:
                    x = float(line)
                except ValueError:
                    continue
                if x % 1 == 0.5:                 # handicap, e.g. H-1.5 = home wins by 2+, A+1.5 = away loses by at most 1
                    out[f"{s}{x:+.1f}"] = price
        return out
    return None


def _day(slug, day):
    try:
        r = requests.get(URL.format(slug=slug, day=day), timeout=25)
        r.raise_for_status()
        return r.json().get("events", [])
    except Exception:
        return []


def upcoming_with_odds(days=7, name_map=None):
    """List of dicts: date, kickoff, comp, home, away, neutral, odds (our team names)."""
    name_map = name_map if name_map is not None else load_name_map()
    comps = {**EUROPE, **ESPN_DOMESTIC}
    today = datetime.now(timezone.utc).date()
    jobs = [(comp, slug, (today + timedelta(d)).strftime("%Y%m%d")) for comp, slug in comps.items()
            for d in range(days + 1)]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda j: (j[0], _day(j[1], j[2])), jobs))
    out, seen = [], set()
    now = datetime.now(timezone.utc)
    for comp, events in results:
        for e in events:
            if e.get("id") in seen:
                continue
            seen.add(e.get("id"))
            c = e["competitions"][0]
            if c.get("status", {}).get("type", {}).get("state") != "pre":
                continue
            kick = datetime.fromisoformat(e["date"].replace("Z", "+00:00"))
            if kick < now:
                continue
            side = {t["homeAway"]: t for t in c.get("competitors", [])}
            if "home" not in side or "away" not in side:
                continue
            h = name_map.get(str(side["home"]["team"]["id"]))
            a = name_map.get(str(side["away"]["team"]["id"]))
            odds = parse_odds(c)
            if not (h and a and odds):
                continue
            out.append({"date": kick.strftime("%Y-%m-%d"), "kickoff": kick.isoformat(), "comp": comp,
                        "home": h, "away": a, "neutral": bool(c.get("neutralSite")), "odds": odds,
                        "source": "ESPN (DraftKings)"})
    return sorted(out, key=lambda r: r["kickoff"])


if __name__ == "__main__":
    rows = upcoming_with_odds()
    print(f"{len(rows)} upcoming matches with odds")
    for r in rows[:15]:
        print(r["date"], r["comp"], r["home"], "v", r["away"], r["odds"])
