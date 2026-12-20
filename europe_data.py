"""
European data for update_data.py:
  * 14 more domestic leagues from football-data.co.uk, so the model knows how strong
    clubs like Benfica, PSV, Celtic or Galatasaray are at home
  * Champions League, Europa League and Conference League matches from ESPN's free API
    (results, shots, shots on target, corners), plus upcoming European fixtures
  * ESPN -> football-data team-name mapping, learned automatically from domestic matches
"""
import json
import os
import time
from datetime import date

import pandas as pd
import requests

CACHE_DIR = "data_cache"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"

# football-data.co.uk "main" format leagues (with shots), by code
EXTRA_MAIN = {"SC0": ("Scottish Premiership", "Scotland"), "N1": ("Eredivisie", "Netherlands"),
              "B1": ("Belgian Pro League", "Belgium"), "P1": ("Primeira Liga", "Portugal"),
              "T1": ("Super Lig", "Turkey"), "G1": ("Greek Super League", "Greece")}
# football-data.co.uk "extra" format leagues (results + odds only, whole history in one file)
EXTRA_NEW = {"AUT": "Austria", "SWZ": "Switzerland", "DNK": "Denmark", "NOR": "Norway",
             "SWE": "Sweden", "POL": "Poland", "ROU": "Romania", "RUS": "Russia"}
# ESPN slug for each domestic league (used only to learn team-name mapping)
ESPN_DOMESTIC = {"Premier League": "eng.1", "La Liga": "esp.1", "Bundesliga": "ger.1", "Serie A": "ita.1",
                 "Ligue 1": "fra.1", "Scottish Premiership": "sco.1", "Eredivisie": "ned.1",
                 "Belgian Pro League": "bel.1", "Primeira Liga": "por.1", "Super Lig": "tur.1",
                 "Greek Super League": "gre.1", "Austria": "aut.1", "Switzerland": "sui.1", "Denmark": "den.1",
                 "Norway": "nor.1", "Sweden": "swe.1", "Romania": "rou.1", "Russia": "rus.1"}
EUROPE = {"Champions League": "uefa.champions", "Europa League": "uefa.europa",
          "Conference League": "uefa.europa.conf"}


def _get_json(url, params):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code in (400, 404):
                return {}
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            print(f"   retry {attempt + 1}: {e}")
            time.sleep(2)
    return {}


def espn_year(slug, year, force=False):
    """All events of one competition in one calendar year, slimmed down and cached."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"espn_{slug}_{year}.json")
    if os.path.exists(path) and not force:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    data = _get_json(ESPN.format(slug=slug), {"dates": str(year), "limit": 1000})
    rows = []
    for e in data.get("events", []):
        c = e["competitions"][0]
        teams = {t["homeAway"]: t for t in c["competitors"]}
        if "home" not in teams or "away" not in teams:
            continue
        row = {"id": e["id"], "date": e["date"], "completed": e["status"]["type"]["completed"],
               "neutral": bool(c.get("neutralSite")), "note": " ".join(n.get("headline", "") for n in c.get("notes", []))}
        for side, t in teams.items():
            stats = {s["name"]: s.get("displayValue") for s in t.get("statistics", [])}
            row.update({f"{side}_id": t["team"]["id"], f"{side}_name": t["team"]["displayName"],
                        f"{side}_score": t.get("score"), f"{side}_shots": stats.get("totalShots"),
                        f"{side}_sot": stats.get("shotsOnTarget"), f"{side}_corners": stats.get("wonCorners")})
        rows.append(row)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    return rows


def espn_frame(slug, years, cur_year):
    rows = []
    for y in years:
        rows += espn_year(slug, y, force=(y >= cur_year - 1))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["kickoff"] = pd.to_datetime(df["date"], utc=True)
    df["date"] = df["kickoff"].dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    for c in ["home_score", "away_score", "home_shots", "away_shots", "home_sot", "away_sot", "home_corners", "away_corners"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop_duplicates(["kickoff", "home_id", "away_id"])


def load_extra_leagues(fetch_csv, keep, fallback, first_season, cur_season):
    """Other European leagues from football-data.co.uk."""
    frames = []
    for code, (league, country) in EXTRA_MAIN.items():
        for start in range(first_season, cur_season + 1):
            raw = fetch_csv(start, code, force=(start >= cur_season - 1))
            if raw is None or raw.empty:
                continue
            raw = raw.rename(columns={k: v for k, v in fallback.items() if v not in raw.columns})
            df = raw[[c for c in keep if c in raw.columns]].rename(columns=keep)
            df = df.dropna(subset=["home_team", "away_team", "date"])
            df["league"], df["country"], df["season"] = league, country, f"{start}-{start + 1}"
            frames.append(df)
    os.makedirs(CACHE_DIR, exist_ok=True)
    for code, country in EXTRA_NEW.items():
        path = os.path.join(CACHE_DIR, f"new_{code}.csv")
        try:
            r = requests.get(f"https://www.football-data.co.uk/new/{code}.csv", timeout=60,
                             headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
        except requests.RequestException as e:
            print(f"   ⚠️  {country}: {e} (using cached copy if any)")
        if not os.path.exists(path):
            continue
        raw = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
        df = raw.rename(columns={"Date": "date", "Time": "time", "Home": "home_team", "Away": "away_team",
                                 "HG": "home_score", "AG": "away_score", "AvgCH": "odds_close_h",
                                 "AvgCD": "odds_close_d", "AvgCA": "odds_close_a", "MaxCH": "odds_max_h",
                                 "MaxCD": "odds_max_d", "MaxCA": "odds_max_a", "Season": "season"})
        df = df[[c for c in ["date", "time", "home_team", "away_team", "home_score", "away_score", "season",
                             "odds_close_h", "odds_close_d", "odds_close_a", "odds_max_h", "odds_max_d",
                             "odds_max_a"] if c in df.columns]]
        df["season"] = df["season"].astype(str).str.replace("/", "-")
        df["league"], df["country"] = country, country
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed")
    return df[df["date"] >= pd.Timestamp(f"{first_season}-07-01")]


def learn_name_map(fd, years, cur_year):
    """ESPN team id -> football-data name, learned from domestic matches with the same date and score."""
    pairs = []
    for league, slug in ESPN_DOMESTIC.items():
        e = espn_frame(slug, years, cur_year)
        if e.empty:
            continue
        e = e[e["completed"]]
        f = fd[fd["league"] == league][["date", "home_team", "away_team", "home_score", "away_score"]]
        for shift in (0, -1, 1):
            ee = e.assign(date=e["date"] + pd.Timedelta(days=shift))
            j = ee.merge(f, on=["date", "home_score", "away_score"])
            pairs.append(j[["home_id", "home_team", "date"]].set_axis(["id", "name", "date"], axis=1))
            pairs.append(j[["away_id", "away_team", "date"]].set_axis(["id", "name", "date"], axis=1))
        print(f"   🔗 learned names for {league}")
    pairs = pd.concat(pairs)

    def vote(x, min_n):
        p = x[["id", "name"]].value_counts().reset_index(name="n")
        p["share"] = p["n"] / p.groupby("id")["n"].transform("sum")
        best = p.sort_values("n", ascending=False).drop_duplicates("id")
        return best[(best["n"] >= min_n) & (best["share"] >= 0.5)].set_index("id")["name"].to_dict()

    names = vote(pairs, 5)
    # football-data sometimes respells a club when it returns to a league (e.g. after promotion). If the name
    # learned from all seasons hasn't been used for months but recent matches agree on another one, use that.
    since = pd.Timestamp(date.today()) - pd.Timedelta(days=200)
    f = fd[fd["date"] >= since]
    active = set(f["home_team"]) | set(f["away_team"])
    for tid, name in vote(pairs[pairs["date"] >= since], 4).items():
        if names.get(tid) not in active and name != names.get(tid) and name not in names.values():
            print(f"   ✏️  {names.get(tid)} is now called {name}")
            names[tid] = name
    return names


def recent_league_results(domestic, name_map, days=30):
    """League results of the last few weeks that football-data.co.uk hasn't published yet (it is often
    several days behind), taken from ESPN. Rebuilt on every run, so football-data's richer rows (odds, real xG)
    replace these as soon as they appear. Call after learn_name_map, which has just refreshed ESPN's files."""
    today = pd.Timestamp(date.today())
    out = []
    for league, slug in ESPN_DOMESTIC.items():
        known = domestic[domestic["league"] == league]
        if known.empty:
            continue
        # at least the last `days` days, further back if football-data stopped updating this league
        start = min(today - pd.Timedelta(days=days), known["date"].max())
        e = espn_frame(slug, range(start.year, today.year + 1), 9999)   # 9999: read the cached files
        if e.empty:
            continue
        e = e[e["completed"] & (e["date"] >= start)].copy()
        # A 0-0 without any shot data can be a postponed or abandoned game: leave it to football-data
        e = e[e["home_score"].notna() & e["away_score"].notna()
              & (e["home_shots"].notna() | (e["home_score"] + e["away_score"] > 0))]
        e["home_team"], e["away_team"] = e["home_id"].map(name_map), e["away_id"].map(name_map)
        # Only clubs football-data lists in this league's current season: a wrong or old name never gets in
        cur = known[known["season"] == known.sort_values("date")["season"].iloc[-1]]
        clubs = set(cur["home_team"]) | set(cur["away_team"])
        e = e[e["home_team"].isin(clubs) & e["away_team"].isin(clubs)]
        if e.empty:
            continue
        seen = {}
        for d, h, a in zip(known["date"], known["home_team"], known["away_team"]):
            seen.setdefault((h, a), []).append(d)
        new = [not any(abs((d - x).days) <= 3 for x in seen.get((h, a), []))
               for d, h, a in zip(e["date"], e["home_team"], e["away_team"])]
        e = e[new].copy()
        split_year = "-" in str(known.sort_values("date")["season"].iloc[-1])
        e["season"] = [(f"{d.year}-{d.year + 1}" if d.month >= 7 else f"{d.year - 1}-{d.year}") if split_year
                       else str(d.year) for d in e["date"]]
        e["league"], e["country"] = league, known["country"].iloc[-1]
        out.append(e[["date", "league", "country", "season", "home_team", "away_team", "home_score", "away_score",
                      "home_shots", "away_shots", "home_sot", "away_sot", "home_corners", "away_corners"]])
    return pd.concat(out, ignore_index=True).drop_duplicates(["date", "home_team", "away_team"]) if out else pd.DataFrame()


def load_europe(years, cur_year, name_map):
    frames, upcoming = [], []
    for comp, slug in EUROPE.items():
        e = espn_frame(slug, years, cur_year)
        if e.empty:
            continue
        e["league"], e["country"] = comp, "Europe"
        for side in ("home", "away"):
            e[f"{side}_team"] = e[f"{side}_id"].map(name_map).fillna(e[f"{side}_name"])
        # The final is played at a neutral venue: it is the last completed match of each season (May/June)
        season = e["date"].apply(lambda d: d.year if d.month >= 7 else d.year - 1)
        done = e["completed"]
        last = e[done].groupby(season[done])["kickoff"].transform("max")
        is_final = done & (e["kickoff"] == last.reindex(e.index)) & e["date"].dt.month.isin([5, 6])
        e["neutral"] = e["neutral"] | is_final
        frames.append(e[e["completed"]])
        upcoming.append(e[~e["completed"]])
    cols = ["date", "kickoff", "league", "country", "home_team", "away_team", "home_score", "away_score",
            "home_shots", "away_shots", "home_sot", "away_sot", "home_corners", "away_corners", "neutral", "note"]
    played = pd.concat(frames)[cols]
    played["season"] = played["date"].apply(lambda d: f"{d.year}-{d.year + 1}" if d.month >= 7 else f"{d.year - 1}-{d.year}")
    fut = pd.concat(upcoming)[cols[:6] + ["neutral", "note"]] if upcoming else pd.DataFrame()
    if len(fut):
        today = pd.Timestamp(date.today())
        fut = fut[(fut["date"] >= today) & (fut["date"] <= today + pd.Timedelta(days=120))]
    return played, fut
