"""
Exports the trained model's predictions and team data for the Vercel website (web/ folder).

The website does NOT contain its own model. This script runs the real trained model
(model_bundle.joblib) on every possible pairing in every competition and saves the raw outputs.
The site then only does the final, fixed maths (softmax, Poisson score grid), exactly as app.py does.

Built-in safety checks (the export fails loudly if any of these is off):
  1. the saved outputs reproduce model.predict_proba / predict for every pairing
  2. the line-up adjustment used by the site reproduces Python's prediction with real line-ups
  3. web/selftest.json is written so `node web/test-model.mjs` can confirm the JavaScript maths
     gives the same probabilities and goals markets as Python

Usage (after update_data.py and train_model.py):   python export_web.py
"""
import io
import json
import os
import re
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import requests

from football_core import (BIG5, EUROPE_COMPS, LINEUP_CENTER, LINEUP_HISTORY, LINEUP_MIN_HISTORY, REGULAR_SHARE,
                           LiveState, Lineups, PooledMarket, apply_market, apply_over_market, load_matches, market_inputs, markets_from_matrix,
                           score_matrix)
from lineups import LINEUP_COMPS, RAW_FILE, load_name_map
from odds_feed import upcoming_with_odds
import track
from slips import build_slips, leg_probabilities

OUT = os.path.join("web", "data")
LU_COLS = ["lu_known", "h_lu_str", "a_lu_str", "h_lu_missing", "a_lu_missing", "lu_str_diff", "h_lu_imp", "a_lu_imp"]
FD_CODES = {"E0": "Premier League", "SP1": "La Liga", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1",
            "SC0": "Scottish Premiership", "N1": "Eredivisie", "B1": "Belgian Pro League", "P1": "Primeira Liga",
            "T1": "Super Lig", "G1": "Greek Super League"}
ICONS = {"Champions League": "🏆", "Europa League": "🟠", "Conference League": "🟢"}
TOL = 1e-9


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def r6(x):
    return float(f"{x:.10g}")


class LinearExport:
    """Raw linear outputs of the trained pipelines (logits for results, log-rates for goals)."""

    def __init__(self, models):
        self.models, self.features = models, models["features"]
        self.res, self.gh, self.ga = models["result_model"], models["home_goals"], models["away_goals"]
        for p in (self.res, self.gh, self.ga):
            assert [s[0] for s in p.steps] == ["standardscaler", p.steps[1][0]], "unexpected model pipeline"
        assert type(self.res[-1]).__name__ == "LogisticRegression", "website export needs the logistic model"
        self.classes = list(self.res[-1].classes_)
        assert self.classes == ["A", "D", "H"]

    def raw(self, X):
        X = X.reindex(columns=self.features, fill_value=0.0)
        z = self.res.decision_function(X)                               # (n, 3) logits, A D H
        lh = self.gh[-1]._linear_predictor(self.gh[0].transform(X))     # log of expected home goals
        la = self.ga[-1]._linear_predictor(self.ga[0].transform(X))
        return X, z, lh, la

    def check(self, X, z, lh, la):
        p = self.res.predict_proba(X)
        e = np.exp(z - z.max(1, keepdims=True))
        assert np.abs(e / e.sum(1, keepdims=True) - p).max() < TOL, "softmax(logits) != predict_proba"
        assert np.abs(np.exp(lh) - self.gh.predict(X)).max() < TOL, "home goals mismatch"
        assert np.abs(np.exp(la) - self.ga.predict(X)).max() < TOL, "away goals mismatch"

    def lineup_weights(self):
        """How each raw line-up feature moves the logits / log-rates (coef / scale)."""
        idx = [self.features.index(c) for c in LU_COLS]
        out = {"features": LU_COLS}
        for key, pipe in (("result", self.res), ("home_goals", self.gh), ("away_goals", self.ga)):
            scale = pipe[0].scale_[idx]
            coef = np.atleast_2d(pipe[-1].coef_)[:, idx] / scale
            out[key] = coef.tolist() if key == "result" else coef[0].tolist()
        return out


    def market_weights(self):
        """Market layer as plain linear maths: logits = b + W . [centred model logits, log bookmaker probs]."""
        mm = self.models.get("market")
        if mm is None:
            return None
        if isinstance(mm, PooledMarket):
            W, b = mm.W, mm.c
        else:
            sc, lr = mm[0], mm[-1]
            assert list(lr.classes_) == ["A", "D", "H"]
            W = lr.coef_ / sc.scale_
            b = lr.intercept_ - W @ sc.mean_
        rng = np.random.default_rng(3)
        z = rng.normal(size=(200, 3))
        odds = 1 / rng.dirichlet([3, 2, 3], 200) * 0.95
        x = market_inputs(z, odds)
        logits = x @ W.T + b
        e = np.exp(logits - logits.max(1, keepdims=True))
        assert np.abs(e / e.sum(1, keepdims=True) - mm.predict_proba(x)).max() < TOL, "market layer mismatch"
        return {"W": W.tolist(), "b": b.tolist()}


def recent_rows(state, team, n=5):
    rows = []
    for _, m in state.recent(team, n).iterrows():
        home = m["home_team"] == team
        g = lambda a, b: (m[a], m[b]) if home else (m[b], m[a])
        gf, ga = g("home_score", "away_score")
        xf, xa = g("home_xg", "away_xg")
        sf, sa = g("home_sot", "away_sot")
        rows.append({"d": m["date"].strftime("%Y-%m-%d"), "v": "H" if home else "A",
                     "o": m["away_team"] if home else m["home_team"], "gf": int(gf), "ga": int(ga),
                     "xf": None if pd.isna(xf) else round(float(xf), 2), "xa": None if pd.isna(xa) else round(float(xa), 2),
                     "real": str(m.get("xg_is_real", False)) == "True", "sf": None if pd.isna(sf) else int(sf),
                     "sa": None if pd.isna(sa) else int(sa), "c": m["league"]})
    return rows


def espn_ids():
    """Our team name -> ESPN team id (for live line-ups)."""
    ids = {}
    for eid, name in load_name_map().items():
        ids.setdefault(name, str(eid))
    if os.path.exists(RAW_FILE):
        with open(RAW_FILE, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                for side in ("home", "away"):
                    ids.setdefault(rec[f"{side}_name"], str(rec[f"{side}_id"]))
    return ids


def team_block(state, team, ids):
    x = state.form.loc[team]
    hist = state.lineups.history(team)
    players = sorted({p for h in hist for p in h})
    return {
        "elo": round(state.elo(team), 1), "league": state.league_of(team),
        "strength": round(state.league_strength(team), 1),
        "form": {k: round(float(x[f"{k}_s"]), 3) for k in ("xgf", "xga", "sotf", "sota", "gf", "ga", "pts")},
        "recent": recent_rows(state, team), "usual": [[n, round(s, 2)] for n, s in state.usual_xi(team)],
        "espn": ids.get(team), "luh": [sorted(h) for h in hist],
        "luc": state.lineups.contrib_history(team),   # attacking output per player, aligned with luh
        "pn": {p: state.lineups.names.get(p, p) for p in players},
    }


def export_comp(state, lin, comp, teams, ids, neutral_too, report):
    kind = "europe" if comp in EUROPE_COMPS else "league"
    ex = lin[kind]
    n = len(teams)
    pairs = [(h, a) for h in teams for a in teams if h != a]
    out = {"name": comp, "kind": kind, "teams": teams, "info": {t: team_block(state, t, ids) for t in teams}}
    for neutral in ([False, True] if neutral_too else [False]):
        X = pd.concat([state.features(h, a, neutral) for h, a in pairs], ignore_index=True)
        X, z, lh, la = ex.raw(X)
        ex.check(X, z, lh, la)
        report["pairs"] += len(pairs)
        grid = [[None] * n for _ in range(n)]
        for k, (h, a) in enumerate(pairs):
            grid[teams.index(h)][teams.index(a)] = [r6(v) for v in (*z[k], lh[k], la[k])]
        out["neutral_grid" if neutral else "grid"] = grid
    h2h = {}
    for i, h in enumerate(teams):
        for j, a in enumerate(teams):
            if i < j:
                m = state.head_to_head(h, a, 10)
                if len(m):
                    h2h[f"{i}|{j}"] = [[r["date"].strftime("%Y-%m-%d"), r["home_team"], int(r["home_score"]),
                                        int(r["away_score"]), r["away_team"], r["league"]] for _, r in m.iterrows()]
    out["h2h"] = h2h
    return out


def check_lineup_formula(state, lin, report):
    """Real past line-ups: Python prediction with XIs == site formula (base + weights · raw line-up features)."""
    from football_core import _lineup_features, lineup_metrics
    tested = 0
    for comp, kind in (("Premier League", "league"), ("Champions League", "europe")):
        teams = [t for t in state.teams(comp) if t in state.form.index and len(state.lineups.history(t)) >= 6]
        for h, a in list(zip(teams, teams[1:] + teams[:1]))[:8]:
            hx = [(p, "", "") for p in state.lineups.by_team[h][-1][2]]
            ax = [(p, "", "") for p in state.lineups.by_team[a][-2][2]]
            ex = lin[kind]
            _, z_true, lh_true, la_true = ex.raw(state.features(h, a, False, hx, ax))
            _, z0, lh0, la0 = ex.raw(state.features(h, a, False))
            hs, as_ = frozenset(p for p, _, _ in hx), frozenset(p for p, _, _ in ax)
            f = _lineup_features(lineup_metrics(state.lineups.history(h), hs), lineup_metrics(state.lineups.history(a), as_),
                                 state.lineups.importance(h, hs), state.lineups.importance(a, as_))
            report["importance_cases"] = report.get("importance_cases", 0) + int(f["h_lu_imp"] != 0 or f["a_lu_imp"] != 0)
            w = ex.lineup_weights()
            raw = np.array([f[c] for c in LU_COLS])
            assert np.abs(z0[0] + np.array(w["result"]) @ raw - z_true[0]).max() < 1e-8, "line-up logits mismatch"
            assert abs(lh0[0] + np.dot(w["home_goals"], raw) - lh_true[0]) < 1e-8, "line-up goals mismatch"
            assert abs(la0[0] + np.dot(w["away_goals"], raw) - la_true[0]) < 1e-8, "line-up goals mismatch"
            tested += 1
    report["lineup_checks"] = tested
    if not report.get("importance_cases"):
        print("   ⚠️  player importance was not set in any line-up check (missing player stats?)")


def selftest(state, lin, comps_out, fx=()):
    """Reference values from Python for the JavaScript test (web/test-model.mjs)."""
    cases = []
    rng = np.random.default_rng(7)
    for slug, comp in comps_out.items():
        teams = comp["teams"]
        for _ in range(4):
            i, j = rng.choice(len(teams), 2, replace=False)
            h, a = teams[i], teams[j]
            models = state_models[comp["kind"]]
            X = state.features(h, a, False).reindex(columns=models["features"], fill_value=0.0)
            p = models["result_model"].predict_proba(X)[0]
            lam_h, lam_a = float(models["home_goals"].predict(X)[0]), float(models["away_goals"].predict(X)[0])
            mk = markets_from_matrix(score_matrix(lam_h, lam_a))
            cases.append({"comp": slug, "home": h, "away": a, "A": p[0], "D": p[1], "H": p[2], "lam_h": lam_h,
                          "lam_a": lam_a, "markets": {k: float(v) for k, v in mk.items()}})
    # Cases with real starting XIs, to test the JavaScript line-up maths too
    for slug in ("premier-league", "champions-league", "la-liga"):
        comp = comps_out.get(slug)
        if not comp:
            continue
        models = state_models[comp["kind"]]
        teams = [t for t in comp["teams"] if len(state.lineups.by_team.get(t, [])) >= 8]
        for h, a in list(zip(teams, teams[1:]))[:4]:
            hx = sorted(state.lineups.by_team[h][-3][2])
            ax = sorted(state.lineups.by_team[a][-4][2])
            X = state.features(h, a, False, [(p, "", "") for p in hx], [(p, "", "") for p in ax])
            X = X.reindex(columns=models["features"], fill_value=0.0)
            p = models["result_model"].predict_proba(X)[0]
            lam_h, lam_a = float(models["home_goals"].predict(X)[0]), float(models["away_goals"].predict(X)[0])
            cases.append({"comp": slug, "home": h, "away": a, "home_xi": hx, "away_xi": ax, "A": p[0], "D": p[1],
                          "H": p[2], "lam_h": lam_h, "lam_a": lam_a})
    # Cases with bookmaker odds, to test the JavaScript market layer (real upcoming odds + random ones)
    rng = np.random.default_rng(11)
    for slug, comp in comps_out.items():
        models = state_models[comp["kind"]]
        if models.get("market") is None:
            continue
        for _ in range(3):
            i, j = rng.choice(len(comp["teams"]), 2, replace=False)
            h, a = comp["teams"][i], comp["teams"][j]
            odds = dict(zip("ADH", (1 / rng.dirichlet([3, 2, 4]) * 0.94).round(2)))
            X = state.features(h, a, False).reindex(columns=models["features"], fill_value=0.0)
            p = apply_market(models, models["result_model"].decision_function(X), odds)
            cases.append({"comp": slug, "home": h, "away": a, "odds": odds, "A": p[0], "D": p[1], "H": p[2]})
    for f in fx:
        if f["with_odds"]:
            cases.append({"fixture": True, "kind": f["kind"], "raw": f["raw"], "odds": f["odds"],
                          **{k: f["probs"][k] for k in "ADH"}})
    return cases


def fixtures(state, lin):
    """Upcoming matches: ESPN (all competitions, DraftKings odds), football-data.co.uk (league market-average
    odds, preferred when both exist) and upcoming_europe.csv (European games, sometimes without odds)."""
    rows = {}

    def add(d, comp, h, a, neutral, odds, source, kickoff=None):
        if h not in state.form.index or a not in state.form.index:
            return
        key = (d.strftime("%Y-%m-%d"), h, a)
        odds = {k: float(v) for k, v in (odds or {}).items() if v is not None and pd.notna(v) and float(v) > 1}
        if key in rows:
            old = rows[key]
            merged = {**old["odds"], **odds} if source.startswith("football-data") else {**odds, **old["odds"]}
            old.update(odds=merged, kickoff=old.get("kickoff") or kickoff)
            if odds and (source.startswith("football-data") or not old.get("source")):
                old["source"] = source
            return
        rows[key] = {"date": key[0], "kickoff": kickoff, "comp": comp, "home": h, "away": a, "neutral": neutral,
                     "odds": odds, "source": source if odds else None}

    if os.path.exists("upcoming_europe.csv"):
        eu = pd.read_csv("upcoming_europe.csv", parse_dates=["date"])
        for _, f in eu.iterrows():
            add(f["date"], f["league"], f["home_team"], f["away_team"], bool(f.get("neutral", False)), {}, "ESPN")
    try:
        for f in upcoming_with_odds():
            add(pd.Timestamp(f["date"]), f["comp"], f["home"], f["away"], f["neutral"], f["odds"], f["source"],
                f["kickoff"])
    except Exception as e:
        print(f"   ⚠️  ESPN odds not available ({e.__class__.__name__})")
    try:
        r = requests.get("https://football-data.co.uk/fixtures.csv", timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        fx = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig", errors="replace")))
        fx = fx[fx["Div"].isin(FD_CODES)]
        for _, f in fx.iterrows():
            odds = {k: f.get(f"Avg{k}") for k in ("H", "D", "A")}
            odds.update(O25=f.get("Avg>2.5"), U25=f.get("Avg<2.5"))
            day = pd.to_datetime(f["Date"], dayfirst=True)
            kick = None
            if isinstance(f.get("Time"), str) and ":" in f["Time"]:
                try:
                    kick = (pd.Timestamp(f"{day:%Y-%m-%d} {f['Time']}").tz_localize("Europe/London")
                            .tz_convert("UTC").isoformat())
                except Exception:
                    kick = None
            add(day, FD_CODES[f["Div"]], f["HomeTeam"], f["AwayTeam"], False,
                odds, "football-data.co.uk (market average)", kick)
    except Exception as e:
        print(f"   ⚠️  league fixtures not available ({e.__class__.__name__})")

    out = []
    for f in rows.values():
        kind = "europe" if f["comp"] in EUROPE_COMPS else "league"
        X, z, lh, la = lin[kind].raw(state.features(f["home"], f["away"], f["neutral"]))
        models = lin[kind].models
        mk = apply_market(models, z, f["odds"])
        p = mk if mk is not None else lin[kind].res.predict_proba(X)[0]
        goals = markets_from_matrix(score_matrix(float(np.exp(lh[0])), float(np.exp(la[0]))))
        o25 = apply_over_market(models, goals["over_2.5"], f["odds"])
        probs = {"A": float(p[0]), "D": float(p[1]), "H": float(p[2]),
                 "O25": float(o25 if o25 is not None else goals["over_2.5"])}
        row = {**f, "kind": kind, "raw": [r6(v) for v in (*z[0], lh[0], la[0])], "with_odds": mk is not None,
               "probs": probs}
        if mk is not None:   # every market with odds, from a score grid fitted to the calibrated numbers
            row["leg_probs"], rates = leg_probabilities(probs, float(np.exp(lh[0])), float(np.exp(la[0])), f["odds"])
            row["rates"] = [r6(np.log(v)) for v in rates]   # log expected goals that agree with the odds-based numbers
        out.append(row)
    return sorted(out, key=lambda r: (r["date"], r.get("kickoff") or ""))


def slips_for(fx):
    """Accumulators from matches that haven't started (kickoff known and in the future, or a future date)."""
    now = pd.Timestamp.now(tz="UTC")
    today = now.strftime("%Y-%m-%d")
    future = [f for f in fx if f.get("leg_probs") and ((f.get("kickoff") and pd.Timestamp(f["kickoff"]) > now)
                                             or (not f.get("kickoff") and f["date"] >= today))]
    by_day = {}     # one set of slips per match day (Lagos time); a slip never mixes days
    for f in future:
        day = pd.Timestamp(f["kickoff"]).tz_convert("Africa/Lagos").strftime("%Y-%m-%d") if f.get("kickoff") else f["date"]
        by_day.setdefault(day, []).append(f)
    return {"generated_at": now.isoformat(timespec="minutes"), "matches_considered": len(future),
            "days": [{"date": d, "matches": len(by_day[d]), "styles": build_slips(by_day[d])} for d in sorted(by_day)]}


def strong_threshold(rep):
    th = 0.75
    for b in reversed(rep.get("confidence_bands", [])):
        if b["hit_rate"] >= 0.70 and b["matches"] >= 50:
            th = float(b["band"].split("-")[0].rstrip("%")) / 100
        else:
            break
    return th


def main():
    global state_models
    print("--- 🌐 EXPORTING MODEL OUTPUTS FOR THE WEBSITE ---")
    bundle = joblib.load("model_bundle.joblib")
    state_models = {"league": bundle["league"], "europe": bundle["europe"]}
    state = LiveState(load_matches(), Lineups())
    lin = {k: LinearExport(bundle[k]) for k in ("league", "europe")}
    ids = espn_ids()
    os.makedirs(os.path.join(OUT, "comp"), exist_ok=True)

    present = set(state.df["league"].unique())
    order = [c for c in EUROPE_COMPS if c in present] + [c for c in BIG5 if c in present] + \
        sorted(present - set(BIG5) - set(EUROPE_COMPS))
    report = {"pairs": 0}
    comps_meta, comps_out = [], {}
    for comp in order:
        teams = [t for t in state.teams(comp) if t in state.form.index]
        if len(teams) < 2:
            continue
        data = export_comp(state, lin, comp, teams, ids, comp in EUROPE_COMPS, report)
        slug = slugify(comp)
        comps_out[slug] = data
        with open(os.path.join(OUT, "comp", f"{slug}.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"), ensure_ascii=False)
        comps_meta.append({"name": comp, "slug": slug, "kind": data["kind"], "icon": ICONS.get(comp, "⚽"),
                           "teams": len(teams), "lineups": LINEUP_COMPS.get(comp)})
        print(f"   ✅ {comp}: {len(teams)} teams")

    check_lineup_formula(state, lin, report)
    rep = bundle["report"]
    meta = {
        "data_until": str(state.df["date"].max().date()), "trained_at": rep["trained_at"],
        "exported_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="minutes"), "matches": int(len(state.df)),
        "competitions": comps_meta, "report": rep,
        "strong": {"league": strong_threshold(rep["league"]), "europe": strong_threshold(rep["europe"])},
        "lineup_model": {k: lin[k].lineup_weights() for k in lin},
        "market_model": {k: lin[k].market_weights() for k in lin},
        "strong_with_odds": {k: strong_threshold(rep[k]["market"]) for k in lin if rep[k].get("market", {}).get("kept")},
        "lineup_params": {"history": LINEUP_HISTORY, "min_history": LINEUP_MIN_HISTORY,
                          "regular_share": REGULAR_SHARE, "center": LINEUP_CENTER},
        "score_model": {"max_goals": 10, "rho": -0.05},
    }
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, separators=(",", ":"), ensure_ascii=False)
    fx = fixtures(state, lin)
    with open(os.path.join(OUT, "fixtures.json"), "w", encoding="utf-8") as f:
        json.dump(fx, f, separators=(",", ":"), ensure_ascii=False)
    now, old = pd.Timestamp.now(tz="UTC"), None
    if os.path.exists(os.path.join(OUT, "slips.json")):
        with open(os.path.join(OUT, "slips.json"), encoding="utf-8") as f:
            old = json.load(f)
    sl = track.lock_today(slips_for(fx), old, now)     # today's slips stay as first published today
    with open(os.path.join(OUT, "slips.json"), "w", encoding="utf-8") as f:
        json.dump(sl, f, separators=(",", ":"), ensure_ascii=False)
    tr = track.update(fx, sl, state.df, now)["summary"]
    with open(os.path.join("web", "selftest.json"), "w", encoding="utf-8") as f:
        json.dump(selftest(state, lin, comps_out, fx), f)

    print(f"\n🔒 Checks passed: {report['pairs']:,} pairings reproduce the Python model exactly, "
          f"{report['lineup_checks']} real line-up cases match")
    print(f"📅 {len(fx)} upcoming fixtures exported ({sum(1 for f in fx if f['odds'])} with odds)")
    for day in sl["days"]:
        print(f"   🎟️  {day['date']} ({day['matches']} matches)")
        for st in day["styles"]:
            print(f"      {st['name']}: " + " | ".join(
                f"{x['target']}: {len(x['legs'])} legs {x['chance']:.1%}" if x["legs"] else f"{x['target']}: none"
                for x in st["slips"]))
    if tr["all"]:
        print(f"📒 Track record: {tr['all']['hits']}/{tr['all']['n']} results right (model expected {tr['all']['expected']}), "
              f"{tr['pending']} waiting for a result")
    print(f"💾 Website data written to {OUT}/  (now run: node web/test-model.mjs)")


if __name__ == "__main__":
    main()
