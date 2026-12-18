"""
Starting line-ups from ESPN's free API (no key needed).

Used two ways:
  * update_data.py calls download_lineups() to fetch the starting XI of every past Big-5 league
    and European cup match since July 2021 -> lineups.csv (only new matches are downloaded on
    later runs, so after the first run it is quick)
  * the app calls live_lineup() to get a confirmed starting XI, which ESPN publishes about an
    hour before kick-off
"""
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta

import pandas as pd
import requests

from europe_data import CACHE_DIR, ESPN, espn_year

SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary"
LINEUP_COMPS = {"Premier League": "eng.1", "La Liga": "esp.1", "Bundesliga": "ger.1", "Serie A": "ita.1",
                "Ligue 1": "fra.1", "Champions League": "uefa.champions", "Europa League": "uefa.europa",
                "Conference League": "uefa.europa.conf"}
FIRST_DATE = pd.Timestamp("2021-07-01")
RAW_FILE = os.path.join(CACHE_DIR, "lineups_raw.jsonl")
STATS_RAW = os.path.join(CACHE_DIR, "player_stats_raw.jsonl")
STATS_FILE = "player_stats.csv"
STAT_KEYS = ["totalGoals", "goalAssists", "totalShots", "shotsOnTarget"]
OUTPUT = "lineups.csv"
NAMES_FILE = "team_names.json"


def _starters(summary):
    """{espn_team_id: [(player_id, name, position), ...]} for the starting XI, if published."""
    out = {}
    for r in summary.get("rosters", []):
        xi = [(str(p["athlete"]["id"]), p["athlete"].get("displayName", ""),
               p.get("position", {}).get("abbreviation", ""))
              for p in r.get("roster", []) if p.get("starter")]
        if len(xi) >= 10:
            out[str(r["team"]["id"])] = xi
    return out


def _player_stats(summary):
    """{espn_team_id: {player_id: [starter, goals, assists, shots, shots_on_target]}} for everyone who played."""
    out = {}
    for r in summary.get("rosters", []):
        team = {}
        for p in r.get("roster", []):
            if not (p.get("starter") or p.get("subbedIn")):
                continue
            st = {s.get("name"): s.get("value") for s in p.get("stats", []) if isinstance(s, dict)}
            team[str(p["athlete"]["id"])] = [int(bool(p.get("starter")))] + [float(st.get(k) or 0) for k in STAT_KEYS]
        if team:
            out[str(r["team"]["id"])] = team
    return out


def _stats_done():
    done = set()
    if os.path.exists(STATS_FILE):   # the committed CSV counts as done (no full re-download on a fresh machine)
        done |= set(pd.read_csv(STATS_FILE, usecols=["event_id"], dtype=str)["event_id"])
    if os.path.exists(STATS_RAW):
        with open(STATS_RAW, encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line)["id"])
    return done


def download_player_stats(workers=8):
    """Per-player match stats (goals, assists, shots) for every match in lineups_raw.jsonl not yet fetched."""
    done = _stats_done()
    todo = []
    with open(RAW_FILE, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["id"] not in done and rec["comp"] in LINEUP_COMPS:
                todo.append((LINEUP_COMPS[rec["comp"]], rec["id"]))
                done.add(rec["id"])
    print(f"   player stats: {len(todo)} matches to download")
    lock, failed = threading.Lock(), 0
    with open(STATS_RAW, "a", encoding="utf-8") as out, ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(_fetch_summary, slug, eid): eid for slug, eid in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                stats = _player_stats(fut.result())
            except Exception:
                failed += 1
                continue
            with lock:
                out.write(json.dumps({"id": futures[fut], "stats": stats}) + "\n")
            if i % 500 == 0:
                out.flush()
                print(f"   ... {i}/{len(todo)}", flush=True)
    if failed:
        print(f"   ⚠️  {failed} matches failed (retried next run)")
    return build_player_stats_csv()


def build_player_stats_csv():
    if not os.path.exists(STATS_RAW):
        return None
    rows = []
    old = pd.read_csv(STATS_FILE, dtype={"event_id": str, "team_id": str, "player_id": str}) \
        if os.path.exists(STATS_FILE) else None
    with open(STATS_RAW, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for tid, team in rec["stats"].items():
                for pid, v in team.items():
                    rows.append([rec["id"], tid, pid, *v])
    df = pd.DataFrame(rows, columns=["event_id", "team_id", "player_id", "starter", "goals", "assists", "shots", "sot"])
    if old is not None:
        df = pd.concat([old[~old["event_id"].isin(set(df["event_id"]))], df], ignore_index=True)
    df.to_csv(STATS_FILE, index=False)
    print(f"✅ player stats for {df['event_id'].nunique()} matches saved to {STATS_FILE}")
    return df


def _fetch_summary(slug, event_id):
    r = requests.get(SUMMARY.format(slug=slug), params={"event": event_id}, timeout=30,
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.json()


def download_lineups(name_map, workers=8):
    os.makedirs(CACHE_DIR, exist_ok=True)
    done = set()
    if os.path.exists(OUTPUT):   # the committed CSV counts as done (no full re-download on a fresh machine)
        done |= set(pd.read_csv(OUTPUT, usecols=["event_id"], dtype=str)["event_id"])
    if os.path.exists(RAW_FILE):
        with open(RAW_FILE, encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line)["id"])

    todo = []
    today = date.today()
    for comp, slug in LINEUP_COMPS.items():
        for year in range(FIRST_DATE.year, today.year + 1):
            rows = espn_year(slug, year, force=(year >= today.year - 1))
            if rows and "id" not in rows[0]:
                rows = espn_year(slug, year, force=True)  # old cache without event ids
            for r in rows:
                if r["completed"] and pd.Timestamp(r["date"][:10]) >= FIRST_DATE and r["id"] not in done:
                    todo.append((comp, slug, r))
    print(f"   {len(done)} line-ups already saved, {len(todo)} to download")

    lock = threading.Lock()
    failed = 0
    with open(RAW_FILE, "a", encoding="utf-8") as out, ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(_fetch_summary, slug, r["id"]): (comp, r) for comp, slug, r in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            comp, r = futures[fut]
            try:
                xi = _starters(fut.result())
            except Exception:
                failed += 1
                continue
            rec = {"id": r["id"], "date": r["date"][:10], "comp": comp, "home_id": r["home_id"],
                   "away_id": r["away_id"], "home_name": r["home_name"], "away_name": r["away_name"], "xi": xi}
            with lock:
                out.write(json.dumps(rec) + "\n")
            if i % 500 == 0:
                out.flush()
                print(f"   ... {i}/{len(todo)}")
    if failed:
        print(f"   ⚠️  {failed} matches failed (they will be retried next run)")
    return build_lineups_csv(name_map)


def build_lineups_csv(name_map):
    rows = []
    old = pd.read_csv(OUTPUT, dtype={"event_id": str, "player_id": str}) if os.path.exists(OUTPUT) else None
    if not os.path.exists(RAW_FILE):
        return old
    with open(RAW_FILE, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for side in ("home", "away"):
                tid = str(rec[f"{side}_id"])
                xi = rec["xi"].get(tid)
                if not xi:
                    continue
                team = name_map.get(tid, rec[f"{side}_name"])
                for pid, pname, pos in xi:
                    rows.append({"date": rec["date"], "comp": rec["comp"], "event_id": rec["id"], "team": team,
                                 "player_id": pid, "player": pname, "pos": pos})
    df = pd.DataFrame(rows, columns=["date", "comp", "event_id", "team", "player_id", "player", "pos"])
    if old is not None:   # keep matches that are only in the committed CSV (raw cache missing on a fresh machine)
        df = pd.concat([old[~old["event_id"].isin(set(df["event_id"]))], df], ignore_index=True)
    df = df.drop_duplicates(["event_id", "team", "player_id"]).sort_values(["date", "event_id"], kind="stable")
    df.to_csv(OUTPUT, index=False)
    print(f"✅ {df['event_id'].nunique()} matches with starting line-ups saved to {OUTPUT}")
    return df


def save_name_map(name_map):
    with open(NAMES_FILE, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in name_map.items()}, f)


def load_name_map():
    if not os.path.exists(NAMES_FILE):
        return {}
    with open(NAMES_FILE, encoding="utf-8") as f:
        return json.load(f)


def live_lineup(home, away, competition, name_map, days=4):
    """Find the next ESPN match between home and away; return (status, home_xi, away_xi, kickoff).

    status: 'confirmed', 'not_announced' or 'not_found'."""
    slug = LINEUP_COMPS.get(competition)
    if not slug:
        return "not_found", None, None, None
    for d in range(-1, days):
        day = (date.today() + timedelta(days=d)).strftime("%Y%m%d")
        try:
            data = requests.get(ESPN.format(slug=slug), params={"dates": day}, timeout=20,
                                headers={"User-Agent": "Mozilla/5.0"}).json()
        except Exception:
            continue
        for e in data.get("events", []):
            teams = {t["homeAway"]: t["team"] for t in e["competitions"][0]["competitors"]}
            h = name_map.get(str(teams["home"]["id"]), teams["home"]["displayName"])
            a = name_map.get(str(teams["away"]["id"]), teams["away"]["displayName"])
            if (h, a) != (home, away):
                continue
            state = ((e.get("status") or e["competitions"][0].get("status") or {}).get("type") or {}).get("state")
            if state == "post":   # already played (e.g. yesterday): not the upcoming match
                continue
            try:
                xi = _starters(_fetch_summary(slug, e["id"]))
            except Exception:
                xi = {}
            hx, ax = xi.get(str(teams["home"]["id"])), xi.get(str(teams["away"]["id"]))
            status = "confirmed" if hx and ax else "not_announced"
            return status, hx, ax, e["date"]
    return "not_found", None, None, None
