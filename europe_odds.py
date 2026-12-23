"""
Pre-match bookmaker odds for Champions, Europa and Conference League games, saved to europe_odds.csv.

football-data.co.uk has no odds for European cups, so these come from ESPN's match odds
(ESPN BET until Dec 2025, DraftKings since: opening and closing prices before kickoff; from autumn 2023).
The Bet365 and "Live Odds" entries ESPN shows for finished games are in-game prices, so they are not used.

Kept separate from matches.csv: collected now so the European "model + odds" blend can be
tested on European games later. Nothing here changes the predictions.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import requests

from europe_data import CACHE_DIR, EUROPE

ODDS_FILE = "europe_odds.csv"
FIRST_DATE = "2023-08-01"
PRE_MATCH = ("100", "58")   # DraftKings (from Dec 2025), ESPN BET (before); their "Live Odds" entries are in-game
RETRY_DAYS = 3         # a recent game without odds yet is tried again for this many days
URL = "https://sports.core.api.espn.com/v2/sports/soccer/leagues/{slug}/events/{id}/competitions/{id}/odds"
COLS = ["event_id", "comp", "kickoff", "date", "home_team", "away_team", "home_score", "away_score",
        "odds_h", "odds_d", "odds_a", "open_h", "open_a", "ou_line", "odds_over", "odds_under", "fetched_at"]


def american(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if v == 0:
        return None
    return round(1 + (v / 100 if v > 0 else 100 / -v), 3)


def _decimal(side, when):
    ml = ((side or {}).get(when) or {}).get("moneyLine") or {}
    return ml.get("decimal") or american(ml.get("american"))


def parse(item):
    h, a = item.get("homeTeamOdds") or {}, item.get("awayTeamOdds") or {}
    out = {"odds_h": _decimal(h, "close") or american(h.get("moneyLine")),
           "odds_d": american((item.get("drawOdds") or {}).get("moneyLine")),
           "odds_a": _decimal(a, "close") or american(a.get("moneyLine")),
           "open_h": _decimal(h, "open"), "open_a": _decimal(a, "open"),
           "ou_line": item.get("overUnder"), "odds_over": american(item.get("overOdds")),
           "odds_under": american(item.get("underOdds"))}
    return out if out["odds_h"] and out["odds_d"] and out["odds_a"] else None


def fetch(slug, event_id):
    """Odds for one event; {} when ESPN has none; None when ESPN couldn't be reached."""
    for _ in range(2):
        try:
            r = requests.get(URL.format(slug=slug, id=event_id), timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 404:
                return {}
            r.raise_for_status()
            items = [i for i in r.json().get("items", []) if (i.get("provider") or {}).get("id") in PRE_MATCH]
            return (parse(items[0]) if items else None) or {}
        except (requests.RequestException, ValueError):
            pass
    return None


def finished_events(name_map):
    """Finished European games since FIRST_DATE, from the ESPN files europe_data already downloaded."""
    rows = []
    for comp, slug in EUROPE.items():
        for year in range(int(FIRST_DATE[:4]), datetime.now().year + 1):
            path = os.path.join(CACHE_DIR, f"espn_{slug}_{year}.json")
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                for e in json.load(f):
                    if e["completed"] and e["date"][:10] >= FIRST_DATE:
                        rows.append({"event_id": str(e["id"]), "slug": slug, "comp": comp, "kickoff": e["date"],
                                     "home_team": name_map.get(e["home_id"], e["home_name"]),
                                     "away_team": name_map.get(e["away_id"], e["away_name"]),
                                     "home_score": e["home_score"], "away_score": e["away_score"]})
    df = pd.DataFrame(rows).drop_duplicates("event_id")
    if len(df):   # same calendar day as matches.csv uses
        df["date"] = (pd.to_datetime(df["kickoff"], utc=True).dt.tz_convert("Europe/London")
                      .dt.strftime("%Y-%m-%d"))
    return df


def update(name_map, workers=8):
    """Add odds for finished European games not saved yet. Never raises: odds are a bonus."""
    try:
        old = pd.read_csv(ODDS_FILE, dtype={"event_id": str}) if os.path.exists(ODDS_FILE) else pd.DataFrame(columns=COLS)
        games = finished_events(name_map)
        if games.empty:
            print("ℹ️  No finished European games found for odds")
            return
        now = datetime.now(timezone.utc)
        recent = pd.to_datetime(games["kickoff"], utc=True) > now - pd.Timedelta(days=RETRY_DAYS)
        have = set(old.loc[old["odds_h"].notna(), "event_id"])
        tried = set(old["event_id"])
        todo = games[~games["event_id"].isin(have) & (~games["event_id"].isin(tried) | recent)]
        with ThreadPoolExecutor(workers) as ex:
            got = list(ex.map(lambda r: fetch(r.slug, r.event_id), todo.itertuples()))
        stamp = now.strftime("%Y-%m-%dT%H:%M")
        new = [{**{k: getattr(r, k) for k in COLS if hasattr(r, k)}, **o, "fetched_at": stamp}
               for r, o in zip(todo.itertuples(), got) if o is not None]
        if new:
            out = pd.concat([old[~old["event_id"].isin({n["event_id"] for n in new})], pd.DataFrame(new)], ignore_index=True)
            out = out.reindex(columns=COLS).sort_values(["kickoff", "event_id"])
            out.to_csv(ODDS_FILE, index=False)
        else:
            out = old
        missing = sum(o is None for o in got)
        print(f"✅ European odds: {len(new)} games checked, {sum(bool(o) for o in got)} with odds; "
              f"{out['odds_h'].notna().sum()} saved in total{f' ({missing} not reachable, tried again next run)' if missing else ''}")
    except Exception as e:   # noqa: BLE001
        print(f"⚠️  European odds not updated: {e}")
