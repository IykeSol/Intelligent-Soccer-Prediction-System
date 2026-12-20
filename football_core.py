"""
Shared feature engine used by BOTH train_model.py and app.py, so training and live
predictions are always computed the same way.

Every feature for a match uses only information available BEFORE kick-off:
  - One Elo rating pool for every club in 22 competitions. Domestic games move ratings within a
    league; European games move whole leagues against each other, so a Celtic win in Scotland and an
    Arsenal win in England are not worth the same.
  - League strength (average Elo of the club's domestic league)
  - Exponentially weighted form, short (≈ last 5) and long (≈ last 20) matches, for:
      goals, xG, shots on target (for and against), points
  - Head-to-head goal difference over the last meetings
  - Line-up strength: how many regular starters are missing from the starting XI, and how
    "usual" the XI is (Big-5 and European games since 2021, from ESPN)
"""
import bisect
import math
import os
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import poisson

STATS = ["gf", "ga", "xgf", "xga", "sotf", "sota", "pts"]
SPANS = {"s": 5, "l": 20}
ELO_K = 22.0
ELO_K_EUROPE = 32.0
ELO_HOME = 55.0
ELO_SEASON_REGRESS = 0.2
PROMOTED_GAP = 80.0
EUROPE_ONLY_START = 1300.0
# Starting ratings before any European results are seen (European games then correct these)
LEAGUE_PRIOR = {
    "Premier League": 1500, "La Liga": 1500, "Bundesliga": 1500, "Serie A": 1500, "Ligue 1": 1480,
    "Primeira Liga": 1420, "Eredivisie": 1420, "Belgian Pro League": 1400, "Super Lig": 1390,
    "Scottish Premiership": 1360, "Greek Super League": 1360, "Austria": 1370, "Switzerland": 1360,
    "Denmark": 1350, "Russia": 1360, "Norway": 1320, "Sweden": 1310, "Poland": 1320, "Romania": 1300,
}
BIG5 = ["Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1"]
EUROPE_COMPS = ["Champions League", "Europa League", "Conference League"]


def load_matches(path="matches.csv"):
    df = pd.read_csv(path, parse_dates=["date"], low_memory=False)
    df = df.dropna(subset=["home_score", "away_score"])
    if "comp" not in df:
        df["comp"] = "league"
    if "neutral" not in df:
        df["neutral"] = False
    df["neutral"] = df["neutral"].fillna(False).astype(bool)
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def _long_table(df):
    """One row per team per match."""
    base = ["date", "season", "league"]
    h = df[base].copy()
    h["mid"] = df.index
    h["team"], h["opp"], h["is_home"] = df["home_team"], df["away_team"], 1
    h["gf"], h["ga"] = df["home_score"], df["away_score"]
    h["xgf"], h["xga"] = df["home_xg"], df["away_xg"]
    h["sotf"], h["sota"] = df["home_sot"], df["away_sot"]
    a = df[base].copy()
    a["mid"] = df.index
    a["team"], a["opp"], a["is_home"] = df["away_team"], df["home_team"], 0
    a["gf"], a["ga"] = df["away_score"], df["home_score"]
    a["xgf"], a["xga"] = df["away_xg"], df["home_xg"]
    a["sotf"], a["sota"] = df["away_sot"], df["home_sot"]
    long = pd.concat([h, a]).sort_values(["date", "mid", "is_home"], ascending=[True, True, False])
    long["pts"] = np.select([long["gf"] > long["ga"], long["gf"] == long["ga"]], [3, 1], 0)
    # Missing shots/xG (smaller leagues): fall back to goals so the rolling means stay defined
    long["xgf"] = long["xgf"].fillna(long["gf"])
    long["xga"] = long["xga"].fillna(long["ga"])
    long["sotf"] = long["sotf"].fillna(long["gf"] * 3)
    long["sota"] = long["sota"].fillna(long["ga"] * 3)
    return long.reset_index(drop=True)


def _form(long):
    """Post-match exponentially weighted form for every team row (includes that match)."""
    g = long.groupby("team", sort=False)
    out = long[["mid", "team", "date", "is_home"]].copy()
    for key, span in SPANS.items():
        for s in STATS:
            out[f"{s}_{key}"] = g[s].transform(lambda x: x.ewm(span=span, min_periods=1).mean())
    out["n_games"] = g.cumcount() + 1
    return out


class _EloBook:
    """Elo ratings for all clubs plus each club's current domestic league."""

    def __init__(self):
        self.r, self.league, self.last_seen = {}, {}, {}
        self._cache_day, self._means = None, {}

    def _all_means(self, today):
        if today != self._cache_day:  # recomputed once per match day (fast enough, ratings move slowly)
            sums = {}
            for t, lg in self.league.items():
                if (today - self.last_seen[t]).days < 400:
                    s = sums.setdefault(lg, [0.0, 0])
                    s[0] += self.r[t]
                    s[1] += 1
            self._means = {lg: s / c for lg, (s, c) in sums.items()}
            self._cache_day = today
        return self._means

    def league_mean(self, league, today):
        return self._all_means(today).get(league, LEAGUE_PRIOR.get(league, EUROPE_ONLY_START))

    def strength(self, team, today):
        lg = self.league.get(team)
        return self.league_mean(lg, today) if lg else self.r.get(team, EUROPE_ONLY_START)

    def ensure(self, team, league, is_europe, today):
        if team in self.r:
            return
        if is_europe:
            self.r[team] = EUROPE_ONLY_START
        else:
            means = self._all_means(today)
            self.r[team] = (means[league] - PROMOTED_GAP if league in means
                            else LEAGUE_PRIOR.get(league, 1350) - 30)

    def summer_regression(self, today):
        self._cache_day = None
        means = {lg: self.league_mean(lg, today) for lg in set(self.league.values())}
        for t, r in self.r.items():
            lg = self.league.get(t)
            if lg:
                self.r[t] = r - ELO_SEASON_REGRESS * (r - means[lg])
        self._cache_day = None


def _elo(df):
    """Pre-match ratings + league strengths per match, and the final book after the last match."""
    book = _EloBook()
    n = len(df)
    pre_h, pre_a, lg_h, lg_a = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    last_summer = None
    cols = zip(df["date"], df["league"], df["comp"], df["neutral"], df["home_team"], df["away_team"],
               df["home_score"], df["away_score"])
    for i, (d, league, comp, neutral, home, away, hs, as_) in enumerate(cols):
        summer = d.year if d.month >= 7 else d.year - 1
        if summer != last_summer:
            if last_summer is not None:
                book.summer_regression(d)
            last_summer = summer
        europe = comp == "europe"
        for t in (home, away):
            book.ensure(t, league, europe, d)
        rh, ra = book.r[home], book.r[away]
        pre_h[i], pre_a[i] = rh, ra
        lg_h[i], lg_a[i] = book.strength(home, d), book.strength(away, d)
        adv = 0.0 if neutral else ELO_HOME
        exp_h = 1.0 / (1.0 + 10 ** ((ra - rh - adv) / 400.0))
        res = 1.0 if hs > as_ else 0.5 if hs == as_ else 0.0
        margin = math.log(abs(hs - as_) + 1) + 1.0
        delta = (ELO_K_EUROPE if europe else ELO_K) * margin * (res - exp_h)
        book.r[home] = rh + delta
        book.r[away] = ra - delta
        if not europe:
            book.league[home] = book.league[away] = league
            book.last_seen[home] = book.last_seen[away] = d
    return pre_h, pre_a, lg_h, lg_a, book


def _h2h(df, n=6):
    """Average goal difference (home team's view) over the previous n meetings, any venue."""
    hist, gd, cnt = {}, np.zeros(len(df)), np.zeros(len(df))
    for i, (h, a, hs, as_) in enumerate(zip(df["home_team"], df["away_team"], df["home_score"], df["away_score"])):
        key = tuple(sorted((h, a)))
        past = hist.get(key, [])
        if past:
            vals = [d if first == h else -d for first, d in past[-n:]]
            gd[i], cnt[i] = np.mean(vals), len(vals)
        hist.setdefault(key, []).append((h, hs - as_))
    return gd, cnt, hist


def _pair_features(hs, as_, elo_h, elo_a, lg_h, lg_a, neutral, h2h_gd, h2h_n):
    """Builds the model features from home-state and away-state dicts/Series."""
    adv = np.where(neutral, 0.0, ELO_HOME)
    f = {"elo_h": elo_h, "elo_a": elo_a, "elo_diff": elo_h - elo_a + adv,
         "league_h": lg_h, "league_a": lg_a, "league_gap": np.asarray(lg_h) - np.asarray(lg_a),
         "neutral": np.asarray(neutral, dtype=float)}
    for key in SPANS:
        for s in STATS:
            f[f"h_{s}_{key}"] = hs[f"{s}_{key}"]
            f[f"a_{s}_{key}"] = as_[f"{s}_{key}"]
        f[f"xg_balance_{key}"] = (hs[f"xgf_{key}"] - hs[f"xga_{key}"]) - (as_[f"xgf_{key}"] - as_[f"xga_{key}"])
        f[f"attack_vs_def_h_{key}"] = (hs[f"xgf_{key}"] + as_[f"xga_{key}"]) / 2
        f[f"attack_vs_def_a_{key}"] = (as_[f"xgf_{key}"] + hs[f"xga_{key}"]) / 2
    f["h2h_gd"], f["h2h_n"] = h2h_gd, h2h_n
    return f


# --- LINE-UPS -------------------------------------------------------------------------------
LINEUP_HISTORY = 10      # look at the team's last 10 starting XIs
LINEUP_MIN_HISTORY = 5   # need at least 5 to judge who the regulars are
REGULAR_SHARE = 0.6      # a "regular" started at least 6 of the last 10
LINEUP_CENTER = 0.75     # typical XI strength, used to centre the feature
# Player importance: a player's share of the team's attacking output over its last 10 games
# (goals, assists, shots on target, shots from ESPN match stats, weighted roughly like expected goals).
STATS_WEIGHTS = {"goals": 1.0, "assists": 0.7, "sot": 0.15, "shots": 0.05}


class Lineups:
    """Starting XIs per team, in date order."""

    def __init__(self, path="lineups.csv", stats_path="player_stats.csv"):
        self.by_team, self.names, self.contrib = {}, {}, {}
        if not os.path.exists(path):
            return
        lu = pd.read_csv(path, dtype={"player_id": str, "event_id": str}, parse_dates=["date"])
        self.names = dict(zip(lu["player_id"], lu["player"]))
        for (team, date_, eid), g in lu.groupby(["team", "date", "event_id"], sort=False):
            self.by_team.setdefault(team, []).append((date_, eid, frozenset(g["player_id"])))
        for team in self.by_team:
            self.by_team[team].sort(key=lambda x: x[0])
        self.dates = {t: [x[0] for x in v] for t, v in self.by_team.items()}
        self._load_stats(stats_path)

    def _load_stats(self, stats_path):
        """contrib[team][k] = {player_id: attacking output} for the team's k-th line-up (None if unknown)."""
        if not os.path.exists(stats_path):
            return
        ps = pd.read_csv(stats_path, dtype={"event_id": str, "team_id": str, "player_id": str})
        ps["c"] = sum(ps[k] * w for k, w in STATS_WEIGHTS.items())
        ps = ps.sort_values(["event_id", "team_id"], kind="stable")
        ev, tm = ps["event_id"].to_numpy(str), ps["team_id"].to_numpy(str)
        pid, c = ps["player_id"].to_numpy(str), ps["c"].to_numpy(float)
        cut = np.flatnonzero(np.r_[True, (ev[1:] != ev[:-1]) | (tm[1:] != tm[:-1]), True])
        by_event = {}
        for a, b in zip(cut[:-1], cut[1:]):
            by_event.setdefault(ev[a], []).append(dict(zip(pid[a:b].tolist(), c[a:b].tolist())))
        for team, lst in self.by_team.items():
            self.contrib[team] = [next((d for d in by_event.get(eid, []) if len(xi & d.keys()) >= 6), None)
                                  for _, eid, xi in lst]

    def importance(self, team, xi, before_index=None):
        """Share of the team's usual attacking output covered by this XI, minus the typical share
        (negative = important attackers missing). None if there is too little history."""
        lst, cl = self.by_team.get(team, []), self.contrib.get(team)
        if not cl or not xi:
            return None
        end = len(lst) if before_index is None else before_index
        per, tot, xis = {}, 0.0, []
        for k in range(max(0, end - LINEUP_HISTORY), end):
            c = cl[k]
            if c is None:
                continue
            xis.append(lst[k][2])
            for p, v in c.items():
                per[p] = per.get(p, 0.0) + v
                tot += v
        if tot <= 0 or len(xis) < LINEUP_MIN_HISTORY:
            return None
        cov = lambda s: sum(per.get(p, 0.0) for p in s) / tot
        return cov(xi) - float(np.mean([cov(x) for x in xis]))

    def contrib_history(self, team):
        """Contributions aligned with history(team) (for the website export)."""
        cl = self.contrib.get(team) or []
        n = len(self.history(team))
        return cl[len(cl) - n:] if n else []

    def __bool__(self):
        return bool(self.by_team)

    def index_on(self, team, day):
        """Index of the team's line-up on that day (±1 day for time zones), or None."""
        dates = self.dates.get(team)
        if not dates:
            return None
        for d in (day, day - pd.Timedelta(days=1), day + pd.Timedelta(days=1)):
            i = bisect.bisect_left(dates, d)
            if i < len(dates) and dates[i] == d:
                return i
        return None

    def history(self, team, before_index=None):
        lst = self.by_team.get(team, [])
        end = len(lst) if before_index is None else before_index
        return [x[2] for x in lst[max(0, end - LINEUP_HISTORY):end]]


def lineup_metrics(history, xi):
    """(strength 0-1, list of regular starters missing) or None if there is too little history."""
    if len(history) < LINEUP_MIN_HISTORY or not xi:
        return None
    counts = Counter(p for h in history for p in h)
    share = {p: c / len(history) for p, c in counts.items()}
    strength = float(np.mean([share.get(p, 0.0) for p in xi]))
    missing = sorted((p for p, s in share.items() if s >= REGULAR_SHARE and p not in xi), key=lambda p: -share[p])
    return strength, missing


def _lineup_features(h, a, hi=None, ai=None):
    """h, a: results of lineup_metrics (or None); hi, ai: Lineups.importance (or None).
    Zero when either line-up is unknown."""
    known = float(h is not None and a is not None)
    imp = known * float(hi is not None and ai is not None)
    hs, hm = (h[0], len(h[1])) if h else (LINEUP_CENTER, 0)
    as_, am = (a[0], len(a[1])) if a else (LINEUP_CENTER, 0)
    return {"lu_known": known, "h_lu_str": (hs - LINEUP_CENTER) * known, "a_lu_str": (as_ - LINEUP_CENTER) * known,
            "h_lu_missing": hm * known, "a_lu_missing": am * known, "lu_str_diff": (hs - as_) * known,
            "h_lu_imp": (hi or 0.0) * imp, "a_lu_imp": (ai or 0.0) * imp}


def _lineup_block(df, lineups):
    rows = []
    for d, h, a in zip(df["date"], df["home_team"], df["away_team"]):
        res, imp = [], []
        for t in (h, a):
            i = lineups.index_on(t, d) if lineups else None
            res.append(None if i is None else lineup_metrics(lineups.history(t, i), lineups.by_team[t][i][2]))
            imp.append(None if i is None else lineups.importance(t, lineups.by_team[t][i][2], i))
        rows.append(_lineup_features(*res, *imp))
    return pd.DataFrame(rows, index=df.index)


def build_training_set(df, lineups=None):
    """Feature matrix for every played match, using only pre-match information."""
    long = _long_table(df)
    form = _form(long)
    # shift by one game per team -> state BEFORE this match
    state_cols = [c for c in form.columns if c not in ("mid", "team", "date", "is_home")]
    prev = form.groupby("team", sort=False)[state_cols].shift(1)
    prev["mid"], prev["is_home"] = form["mid"], form["is_home"]
    h_prev = prev[prev["is_home"] == 1].set_index("mid").drop(columns="is_home").reindex(df.index)
    a_prev = prev[prev["is_home"] == 0].set_index("mid").drop(columns="is_home").reindex(df.index)

    elo_h, elo_a, lg_h, lg_a, _ = _elo(df)
    h2h_gd, h2h_n, _ = _h2h(df)
    feats = pd.DataFrame(_pair_features(h_prev, a_prev, elo_h, elo_a, lg_h, lg_a, df["neutral"].values,
                                        h2h_gd, h2h_n), index=df.index)
    feats = pd.concat([feats, _lineup_block(df, lineups)], axis=1)
    feats["min_games"] = np.minimum(h_prev["n_games"].fillna(0), a_prev["n_games"].fillna(0))
    return feats


def feature_names(feats, europe=False):
    drop = {"min_games"} if europe else {"min_games", "league_h", "league_a", "league_gap", "neutral"}
    return [c for c in feats.columns if c not in drop]


class LiveState:
    """Current state of every team, used to predict upcoming matches."""

    def __init__(self, df, lineups=None):
        self.df = df
        self.lineups = lineups or Lineups(path="__none__")
        form = _form(_long_table(df))
        self.form = form.groupby("team").tail(1).set_index("team")
        _, _, _, _, self.book = _elo(df)
        _, _, self.h2h_hist = _h2h(df)
        self.today = df["date"].max()

    def teams(self, league=None, current_only=True):
        d = self.df
        if league:
            d = d[d["league"] == league]
        if current_only:
            d = d[d["season"] == d["season"].max()]
        return sorted(set(d["home_team"]) | set(d["away_team"]))

    def elo(self, team):
        return self.book.r.get(team, EUROPE_ONLY_START)

    def league_of(self, team):
        return self.book.league.get(team, "—")

    def league_strength(self, team):
        return self.book.strength(team, self.today)

    def lineup_report(self, team, xi):
        """xi: list of (player_id, name, pos). Returns (strength, [missing regular names]) or None."""
        res = lineup_metrics(self.lineups.history(team), frozenset(str(p[0]) for p in xi)) if xi else None
        if res is None:
            return None
        return res[0], [self.lineups.names.get(p, p) for p in res[1]]

    def usual_xi(self, team):
        hist = self.lineups.history(team)
        if len(hist) < LINEUP_MIN_HISTORY:
            return []
        counts = Counter(p for h in hist for p in h)
        return [(self.lineups.names.get(p, p), c / len(hist)) for p, c in counts.most_common(11)]

    def features(self, home, away, neutral=False, home_xi=None, away_xi=None):
        hs, as_ = self.form.loc[home], self.form.loc[away]
        key = tuple(sorted((home, away)))
        past = self.h2h_hist.get(key, [])[-6:]
        vals = [d if first == home else -d for first, d in past]
        f = _pair_features(hs, as_, self.elo(home), self.elo(away), self.league_strength(home),
                           self.league_strength(away), neutral, float(np.mean(vals)) if vals else 0.0,
                           float(len(vals)))
        hx = frozenset(str(p[0]) for p in home_xi) if home_xi else None
        ax = frozenset(str(p[0]) for p in away_xi) if away_xi else None
        mh = lineup_metrics(self.lineups.history(home), hx) if hx else None
        ma = lineup_metrics(self.lineups.history(away), ax) if ax else None
        hi = self.lineups.importance(home, hx) if hx else None
        ai = self.lineups.importance(away, ax) if ax else None
        f.update(_lineup_features(mh, ma, hi, ai))
        return pd.DataFrame([{k: float(v) for k, v in f.items()}])

    def recent(self, team, n=5):
        d = self.df
        return d[(d["home_team"] == team) | (d["away_team"] == team)].tail(n)

    def head_to_head(self, home, away, n=10):
        d = self.df
        m = ((d["home_team"] == home) & (d["away_team"] == away)) | ((d["home_team"] == away) & (d["away_team"] == home))
        return d[m].tail(n)


def score_matrix(lam_h, lam_a, max_goals=10, rho=-0.05):
    """Poisson score probabilities with a small Dixon-Coles style draw correction."""
    g = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(g, lam_h), poisson.pmf(g, lam_a))
    m[0, 0] *= 1 - lam_h * lam_a * rho
    m[0, 1] *= 1 + lam_h * rho
    m[1, 0] *= 1 + lam_a * rho
    m[1, 1] *= 1 - rho
    return m / m.sum()


def markets_from_matrix(m):
    total = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
    return {
        "home": np.tril(m, -1).sum(), "draw": np.trace(m), "away": np.triu(m, 1).sum(),
        "over_1.5": m[total > 1.5].sum(), "over_2.5": m[total > 2.5].sum(), "over_3.5": m[total > 3.5].sum(),
        "btts": m[1:, 1:].sum(),
    }


# ---------------------------------------------------------------------------------------------
# Market layer: combines the model's result logits with bookmaker odds (when odds are known).
# Inputs: the model's logits (A, D, H, centred) and the log of the bookmaker's margin-free
# probabilities (A, D, H). A small logistic regression on these 6 numbers gives the final
# probabilities. Without odds, the normal model is used unchanged.
# ---------------------------------------------------------------------------------------------
def market_probs(odds_a, odds_d, odds_h):
    """Bookmaker odds -> margin-free probabilities (A, D, H). Accepts scalars or arrays."""
    inv = 1.0 / np.column_stack([np.ravel(odds_a), np.ravel(odds_d), np.ravel(odds_h)]).astype(float)
    return inv / inv.sum(1, keepdims=True)


def market_inputs(z, odds_adh):
    """z: (n, 3) model logits A, D, H. odds_adh: (n, 3) decimal odds A, D, H."""
    z = np.atleast_2d(np.asarray(z, float))
    zc = z - z.mean(1, keepdims=True)
    mp = market_probs(odds_adh[:, 0], odds_adh[:, 1], odds_adh[:, 2])
    return np.hstack([zc, np.log(mp)])


def odds_ok(*odds):
    return all(o is not None and np.isfinite(o) and o > 1.0 for o in odds)


def apply_market(models, z, odds):
    """Model + odds probabilities (A, D, H) for one match, or None if there's no market layer / no odds.
    models: one block of model_bundle ("league"/"europe"); z: (1, 3) logits; odds: dict with H, D, A."""
    mm = models.get("market")
    if mm is None or not odds or not odds_ok(odds.get("A"), odds.get("D"), odds.get("H")):
        return None
    return mm.predict_proba(market_inputs(z, np.array([[odds["A"], odds["D"], odds["H"]]], float)))[0]


class PooledMarket:
    """Simple 'model + odds' blend with two shared weights (used for European games, which have no
    historical odds to train a full market layer on). Weights are learned on league games.
    logits_c = a * centred_model_logit_c + b * log_bookmaker_prob_c + c_c"""

    def __init__(self, a, b, c):
        self.a, self.b, self.c = float(a), float(b), np.asarray(c, float)
        self.classes_ = np.array(["A", "D", "H"])
        self.W = np.hstack([self.a * np.eye(3), self.b * np.eye(3)])

    def decision(self, x):
        return np.atleast_2d(x) @ self.W.T + self.c

    def predict_proba(self, x):
        z = self.decision(x)
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


class OverMarket:
    """Over 2.5 goals: model probability blended with the bookmaker's margin-free probability."""

    def __init__(self, coef, intercept):
        self.coef, self.intercept = np.asarray(coef, float), float(intercept)

    @staticmethod
    def inputs(p_model, odds_over, odds_under):
        p_model = np.clip(np.asarray(p_model, float), 1e-6, 1 - 1e-6)
        io, iu = 1 / np.asarray(odds_over, float), 1 / np.asarray(odds_under, float)
        pm = io / (io + iu)
        lg = lambda p: np.log(p / (1 - p))
        return np.column_stack([lg(p_model), lg(pm)])

    def prob(self, p_model, odds_over, odds_under):
        x = self.inputs(p_model, odds_over, odds_under)
        return 1 / (1 + np.exp(-(x @ self.coef + self.intercept)))


def apply_over_market(models, p_over, odds):
    om = models.get("market_o25")
    if om is None or not odds or not odds_ok(odds.get("O25"), odds.get("U25")):
        return None
    return float(om.prob([p_over], [odds["O25"]], [odds["U25"]])[0])


def final_pick(home, away, p_home, p_draw, p_away, lam_h, lam_a, over25, btts):
    """One definite prediction per match from the model's numbers (mirrored by finalPick in web/model.js).
    The score is the most likely one that agrees with the predicted result, over/under 2.5 and both-teams-score
    picks (if no score fits all three, both-teams-score is dropped first, then over/under)."""
    p = {"H": p_home, "D": p_draw, "A": p_away}
    k = max(("H", "D", "A"), key=p.get)
    m = score_matrix(lam_h, lam_a)
    hg, ag = np.indices(m.shape)
    res = {"H": hg > ag, "D": hg == ag, "A": hg < ag}[k]
    tot, both = (hg + ag > 2.5) == (over25 >= 0.5), ((hg > 0) & (ag > 0)) == (btts >= 0.5)
    ok = next(c for c in (res & tot & both, res & tot, res) if c.any())
    i, j = np.unravel_index(np.where(ok, m, -1).argmax(), m.shape)
    name = {"H": f"{home} to win", "D": "Draw", "A": f"{away} to win"}[k]
    # the two other most likely scores (any result): single scores are close together, about 1 in 9 is exactly right
    others = [(f"{a}-{b}", float(m[a, b])) for a, b in zip(*np.unravel_index(np.argsort(-m, axis=None, kind="stable"), m.shape))
              if (a, b) != (i, j)][:2]
    side = "H" if p_home >= p_away else "A"
    safe = (name, p[k]) if k != "D" and p[k] >= 0.65 else (f"{home if side == 'H' else away} or draw", p[side] + p_draw)
    return {"result": name, "result_prob": p[k], "score": f"{i}-{j}", "score_prob": float(m[i, j]), "others": others,
            "goals": "Over 2.5 goals" if over25 >= 0.5 else "Under 2.5 goals", "goals_prob": max(over25, 1 - over25),
            # a win with under 2.5 goals can't have both teams scoring: those games are close to 50/50, so say so
            "btts": ("Yes" if btts >= 0.5 else "No") if both[i, j] else "Toss-up", "btts_prob": max(btts, 1 - btts),
            "safe": safe[0], "safe_prob": safe[1],
            "strength": "Strong" if p[k] >= 0.65 else "Medium" if p[k] >= 0.5 else "Low (close match)"}


# ---------------------------------------------------------------------------------------------
# Best pick per match from ALL markets (mirrored in web/model.js). Tested on 4,785 unseen league games with odds:
# every market below was within about 2 points of what really happened, and the best pick was right 69.6% of the time.
# ---------------------------------------------------------------------------------------------
WIN_SURE, GOALS_SURE = 0.60, 0.60     # sure enough for a straight win / for a goals pick
WIN_HUGE, SAFE_FLOOR = 0.80, 0.65     # so sure that the win alone pays almost nothing / minimum for combos and safer picks
BETS = ["H", "D", "A", "1X", "X2", "O15", "O25", "O35", "U25", "U35", "GG", "NG"] + \
    [f"{r}&{g}" for r in ("H", "A", "1X", "X2") for g in ("O15", "O25", "U35", "GG")]


def bet_won(bet, h, a):
    """Did a bet win with this score? Works on numbers and on arrays (score grids)."""
    if "&" in bet:
        x, y = bet.split("&")
        return np.logical_and(bet_won(x, h, a), bet_won(y, h, a))
    if bet in ("GG", "NG"):
        both = np.logical_and(np.greater(h, 0), np.greater(a, 0))
        return both if bet == "GG" else np.logical_not(both)
    if bet[0] in "OU":
        return np.equal(np.greater(np.add(h, a), int(bet[1:]) / 10), bet[0] == "O")
    return {"H": np.greater(h, a), "D": np.equal(h, a), "A": np.less(h, a), "1X": np.greater_equal(h, a), "X2": np.less_equal(h, a)}[bet]


def bet_menu(p_home, p_draw, p_away, lam_h, lam_a):
    """Chance of every bet in BETS. Results use the given probabilities; goals come from the score grid;
    combos are the grid's share of that result, so "win & over 1.5" can never beat "win"."""
    m = score_matrix(lam_h, lam_a)
    h, a = np.indices(m.shape)
    res = {"H": p_home, "D": p_draw, "A": p_away, "1X": p_home + p_draw, "X2": p_away + p_draw}
    grid = {b: float(m[bet_won(b, h, a)].sum()) for b in BETS}
    return {b: float(res[b]) if b in res else grid[b] / grid[r] * float(res[r]) if (r := b.split("&")[0]) in res else grid[b] for b in BETS}


def best_bet(menu):
    """(bet, chance), led by confidence: 1) huge favourite -> win & goals, 2) sure of the winner -> straight win,
    3) no clear winner but sure about goals -> goals / both teams to score, 4) otherwise the best-paying safer pick."""
    fav = "H" if menu["H"] >= menu["A"] else "A"
    pay = lambda bets: min(((b, menu[b]) for b in bets if menu[b] >= SAFE_FLOOR), key=lambda x: x[1], default=None)
    if menu[fav] >= WIN_HUGE and (combo := pay([f"{fav}&O15", f"{fav}&O25"])):
        return combo
    if menu[fav] >= WIN_SURE:
        return fav, menu[fav]
    goals = max(("O25", "U25", "GG", "NG"), key=menu.get)
    if menu[goals] >= GOALS_SURE:
        return goals, menu[goals]
    safer = ["1X" if fav == "H" else "X2", "O15", "U35"]
    return pay(safer) or max(((b, menu[b]) for b in safer), key=lambda x: x[1])


def bet_name(bet, home, away):
    if "&" in bet:
        x, y = bet.split("&")
        y = "both teams score" if y == "GG" else bet_name(y, home, away).replace("Over", "over").replace("Under", "under")
        return f"{bet_name(x, home, away)} & {y}"
    if bet[0] in "OU":
        return f"{'Over' if bet[0] == 'O' else 'Under'} {int(bet[1:]) / 10:.1f} goals"
    return {"H": f"{home} to win", "D": "Draw", "A": f"{away} to win", "1X": f"{home} or draw", "X2": f"{away} or draw",
            "GG": "Both teams to score", "NG": "Not both teams to score"}[bet]
