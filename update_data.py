"""
Brings the match database up to date, using free data from football-data.co.uk.

What you get for every Big-5 league match since 2016-17:
  results, half-time score, shots, shots on target, corners, fouls, cards,
  average + closing bookmaker odds (1X2 and over/under 2.5), and xG.

xG sources, in order of preference:
  1. football-data.co.uk's own xG columns (available from 2026-27 onwards)
  2. FBref xG already stored in all_big5_leagues_data.xlsx (2020-21 to 2024-25)
  3. A shots-based estimate (xG_proxy), fitted on matches that have both real xG and shots.
     The column `xg_is_real` tells you which rows are real xG.

Also downloads 14 more European leagues and all Champions League, Europa League and
Conference League matches (see europe_data.py), so European games can be predicted.

Also downloads the starting XI of every Big-5 and European cup match since 2021 (see lineups.py).
The first run takes 20-30 minutes for that; add --skip-lineups to skip it.

Run it any time (e.g. every Monday and Thursday):   python update_data.py
Output: matches.csv
"""
import io
import os
import sys
import time
from datetime import date

import numpy as np
import pandas as pd
import requests

import europe_data
import europe_odds
import lineups

BASE = "https://football-data.co.uk/mmz4281/{season}/{div}.csv"
LEAGUES = {"E0": "Premier League", "SP1": "La Liga", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1"}
FIRST_SEASON = 2016
CACHE_DIR = "data_cache"
OUTPUT = "matches.csv"
LEGACY_XLSX = "all_big5_leagues_data.xlsx"
UPCOMING = "upcoming_europe.csv"
BIG5_COUNTRY = {"Premier League": "England", "La Liga": "Spain", "Bundesliga": "Germany", "Serie A": "Italy",
                "Ligue 1": "France"}

KEEP = {
    "Date": "date", "Time": "time", "HomeTeam": "home_team", "AwayTeam": "away_team",
    "FTHG": "home_score", "FTAG": "away_score", "HTHG": "home_ht", "HTAG": "away_ht",
    "HxG": "home_xg_fd", "AxG": "away_xg_fd",
    "HS": "home_shots", "AS": "away_shots", "HST": "home_sot", "AST": "away_sot",
    "HC": "home_corners", "AC": "away_corners", "HF": "home_fouls", "AF": "away_fouls",
    "HY": "home_yellow", "AY": "away_yellow", "HR": "home_red", "AR": "away_red",
    "AvgH": "odds_h", "AvgD": "odds_d", "AvgA": "odds_a",
    "AvgCH": "odds_close_h", "AvgCD": "odds_close_d", "AvgCA": "odds_close_a",
    "MaxH": "odds_max_h", "MaxD": "odds_max_d", "MaxA": "odds_max_a",
    "Avg>2.5": "odds_o25", "Avg<2.5": "odds_u25",
    "AvgC>2.5": "odds_close_o25", "AvgC<2.5": "odds_close_u25",
}
# Older seasons use different names for the market-average odds
FALLBACK = {"BbAvH": "AvgH", "BbAvD": "AvgD", "BbAvA": "AvgA", "BbMxH": "MaxH", "BbMxD": "MaxD",
            "BbMxA": "MaxA", "BbAv>2.5": "Avg>2.5", "BbAv<2.5": "Avg<2.5"}


def current_season_start(today=None):
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def season_code(start):
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def fetch_csv(start, div, force):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{season_code(start)}_{div}.csv")
    if os.path.exists(path) and not force:
        return pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
    url = BASE.format(season=season_code(start), div=div)
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 404:
                return None
            r.raise_for_status()
            text = r.content.decode("utf-8-sig", errors="replace")
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            return pd.read_csv(io.StringIO(text), on_bad_lines="skip")
        except requests.RequestException as e:
            print(f"   retry {attempt + 1}: {e}")
            time.sleep(2)
    return None


def load_football_data():
    cur = current_season_start()
    frames = []
    for start in range(FIRST_SEASON, cur + 1):
        for div, league in LEAGUES.items():
            raw = fetch_csv(start, div, force=(start >= cur - 1))
            if raw is None or raw.empty:
                print(f"   ⚠️  no file for {league} {start}-{start + 1}")
                continue
            raw = raw.rename(columns={k: v for k, v in FALLBACK.items() if v not in raw.columns})
            df = raw[[c for c in KEEP if c in raw.columns]].rename(columns=KEEP)
            df = df.dropna(subset=["home_team", "away_team", "date"])
            df["league"] = league
            df["season"] = f"{start}-{start + 1}"
            frames.append(df)
        print(f"✅ {start}-{start + 1} downloaded")
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed")
    num = [c for c in df.columns if c not in ("date", "time", "home_team", "away_team", "league", "season")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    return df


def merge_fbref_xg(df):
    """Bring in FBref xG from the old spreadsheet, matching on league, date and score."""
    if not os.path.exists(LEGACY_XLSX):
        df["home_xg_fb"] = np.nan
        df["away_xg_fb"] = np.nan
        return df
    old = pd.read_excel(LEGACY_XLSX, engine="openpyxl")
    old = old.rename(columns={"League": "league", "Date": "date", "Home": "fb_home", "Away": "fb_away",
                              "Home_Goals": "home_score", "Away_Goals": "away_score",
                              "Home_xG": "home_xg_fb", "Away_xG": "away_xg_fb"})
    old["date"] = pd.to_datetime(old["date"], errors="coerce")
    old = old.dropna(subset=["date", "home_score", "away_score", "home_xg_fb"])

    # Learn the FBref -> football-data team-name mapping from matches with the same league/date/score
    keys = ["league", "date", "home_score", "away_score"]
    j = old.merge(df[keys + ["home_team", "away_team"]], on=keys)
    pairs = pd.concat([j[["fb_home", "home_team"]].set_axis(["fb", "fd"], axis=1),
                       j[["fb_away", "away_team"]].set_axis(["fb", "fd"], axis=1)])
    counts = pairs.value_counts().reset_index(name="n").sort_values("n", ascending=False)
    mapping = counts.drop_duplicates("fb").set_index("fb")["fd"].to_dict()

    old["home_team"] = old["fb_home"].map(mapping)
    old["away_team"] = old["fb_away"].map(mapping)
    old = old.dropna(subset=["home_team", "away_team"])
    # FBref and football-data sometimes disagree on the date by one day (time zones), so allow ±1 day
    merged = None
    for shift in (0, -1, 1):
        o = old.copy()
        o["date"] = o["date"] + pd.Timedelta(days=shift)
        o = o[["date", "home_team", "away_team", "home_xg_fb", "away_xg_fb"]].drop_duplicates(["date", "home_team", "away_team"])
        m = df[["date", "home_team", "away_team"]].merge(o, how="left", on=["date", "home_team", "away_team"])
        merged = m if merged is None else merged.combine_first(m)
    df = df.merge(merged.drop_duplicates(["date", "home_team", "away_team"]), how="left",
                  on=["date", "home_team", "away_team"])
    print(f"🔗 FBref xG matched for {df['home_xg_fb'].notna().sum()} of {old.shape[0]} legacy matches")
    return df


def add_xg(df):
    df["home_xg"] = df["home_xg_fd"].combine_first(df["home_xg_fb"])
    df["away_xg"] = df["away_xg_fd"].combine_first(df["away_xg_fb"])
    df["xg_is_real"] = df["home_xg"].notna() & df["away_xg"].notna()

    # Fit a shots-based xG estimate from shots and shots on target (never goals, which would leak the result)
    long = pd.concat([
        df[["home_shots", "home_sot", "home_xg"]].set_axis(["shots", "sot", "xg"], axis=1),
        df[["away_shots", "away_sot", "away_xg"]].set_axis(["shots", "sot", "xg"], axis=1),
    ]).dropna()
    X = np.column_stack([long["shots"], long["sot"], np.ones(len(long))])
    coef, *_ = np.linalg.lstsq(X, long["xg"], rcond=None)
    pred = X @ coef
    r2 = 1 - ((long["xg"] - pred) ** 2).sum() / ((long["xg"] - long["xg"].mean()) ** 2).sum()
    print(f"📐 xG proxy = {coef[0]:.3f}*shots + {coef[1]:.3f}*on_target + {coef[2]:.3f}   (R² = {r2:.2f}, n={len(long)})")

    df = apply_xg_proxy(df, coef)
    return df.drop(columns=["home_xg_fd", "away_xg_fd", "home_xg_fb", "away_xg_fb"]), coef


def apply_xg_proxy(df, coef):
    for side in ("home", "away"):
        if f"{side}_xg" not in df:
            df[f"{side}_xg"] = np.nan
        proxy = (coef[0] * df[f"{side}_shots"] + coef[1] * df[f"{side}_sot"] + coef[2]).clip(lower=0.05)
        df[f"{side}_xg_proxy"] = proxy.round(2)
        df[f"{side}_xg"] = df[f"{side}_xg"].combine_first(df[f"{side}_xg_proxy"])
    if "xg_is_real" not in df:
        df["xg_is_real"] = False
    return df


def main():
    force_all = "--refresh-all" in sys.argv
    if force_all and os.path.isdir(CACHE_DIR):
        for f in os.listdir(CACHE_DIR):
            os.remove(os.path.join(CACHE_DIR, f))
    print("--- ⚽ UPDATING BIG-5 MATCH DATA (football-data.co.uk) ---")
    df = load_football_data()
    df = merge_fbref_xg(df)
    df, coef = add_xg(df)
    df["country"] = df["league"].map(BIG5_COUNTRY)
    df["comp"] = "league"

    print("\n--- 🌍 OTHER EUROPEAN LEAGUES (football-data.co.uk) ---")
    cur = current_season_start()
    other = europe_data.load_extra_leagues(fetch_csv, KEEP, FALLBACK, FIRST_SEASON, cur)
    num = [c for c in other.columns if c not in ("date", "time", "home_team", "away_team", "league", "season", "country")]
    other[num] = other[num].apply(pd.to_numeric, errors="coerce")
    other = apply_xg_proxy(other, coef)
    other["comp"] = "league"
    print(f"✅ {len(other)} matches from {other['league'].nunique()} leagues")

    print("\n--- 🏆 CHAMPIONS / EUROPA / CONFERENCE LEAGUE (ESPN) ---")
    years = range(FIRST_SEASON, date.today().year + 1)
    domestic = pd.concat([df, other], ignore_index=True)
    name_map = europe_data.learn_name_map(domestic, years, date.today().year)
    recent = europe_data.recent_league_results(domestic, name_map)
    if len(recent):
        recent = apply_xg_proxy(recent, coef)
        recent["comp"] = "league"
        domestic = pd.concat([domestic, recent], ignore_index=True)
    print(f"✅ {len(recent)} recent league results added from ESPN (not on football-data.co.uk yet)")
    euro, upcoming = europe_data.load_europe(years, date.today().year, name_map)
    euro = apply_xg_proxy(euro, coef)
    euro["comp"] = "europe"
    print(f"✅ {len(euro)} European matches, {len(upcoming)} upcoming")
    europe_odds.update(name_map)
    lineups.save_name_map(name_map)

    if "--skip-lineups" not in sys.argv:
        print("\n--- 👥 STARTING LINE-UPS (ESPN) ---")
        lineups.download_lineups(name_map)
        print("📊 Player match stats (for player importance)...")
        lineups.download_player_stats()

    df = pd.concat([domestic, euro], ignore_index=True)
    df["neutral"] = df["neutral"].fillna(False).astype(bool) if "neutral" in df else False
    df = df.drop_duplicates(["date", "home_team", "away_team"]).sort_values(["date", "league"]).reset_index(drop=True)
    df.to_csv(OUTPUT, index=False)
    upcoming.to_csv(UPCOMING, index=False)

    print("\n📊 SUMMARY")
    summary = df[df["league"].isin(LEAGUES.values())].groupby("season").agg(matches=("home_team", "size"), real_xg=("xg_is_real", "sum"))
    print(summary.to_string())
    print("\nLatest match per league:")
    print(df.groupby("league")["date"].max().dt.date.to_string())
    unmapped = sorted(set(euro["home_team"]) - set(domestic["home_team"]))
    print(f"\nℹ️  {len(unmapped)} European clubs come from leagues we don't track (rated on European games only)")
    print(f"\n💾 Saved {len(df)} matches to {OUTPUT}")


if __name__ == "__main__":
    main()
