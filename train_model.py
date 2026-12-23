"""
Trains the prediction models on matches.csv (run update_data.py first).

Two sets of models:
  * "league": domestic league matches (Big-5 plus 6 other leagues that publish shots)
  * "europe": Champions League, Europa League and Conference League matches

Each set has
  1. a result model (Home / Draw / Away), the better of logistic regression or gradient boosting
     judged on log-loss over recent seasons it has never seen, and
  2. goals models (Poisson regression for each side) for over/under, BTTS and correct score.

Evaluation is honest: train on older seasons, test on the latest seasons, compare with bookmaker
odds where available (league games; European games from europe_odds.csv). Everything is then refit on ALL data and saved to
model_bundle.joblib.

Usage:  python train_model.py
"""
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scipy.optimize import minimize

from football_core import (BIG5, Lineups, OverMarket, PooledMarket, build_training_set, feature_names, load_matches, market_inputs,
                           markets_from_matrix, score_matrix)

TEST_SEASONS = ["2025-2026", "2026-2027"]
EUROPE_ODDS = "europe_odds.csv"
WARMUP_BEFORE = pd.Timestamp("2017-07-01")
VALUE_EDGE = 0.05  # bet only when model probability * odds > 1.05
LEAGUES_WITH_SHOTS = BIG5 + ["Scottish Premiership", "Eredivisie", "Belgian Pro League", "Primeira Liga",
                             "Super Lig", "Greek Super League"]


def result_label(df):
    return np.select([df["home_score"] > df["away_score"], df["home_score"] == df["away_score"]], ["H", "D"], "A")


def candidates():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)),
        "boosting": HistGradientBoostingClassifier(learning_rate=0.03, max_iter=300, max_depth=3,
                                                   min_samples_leaf=80, l2_regularization=1.0, random_state=42),
    }


def goals_models():
    return (make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=1000)),
            make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=1000)))


def poisson_markets(lam_h, lam_a):
    return pd.DataFrame([markets_from_matrix(score_matrix(h, a)) for h, a in zip(lam_h, lam_a)])


def backtest(test, probs, classes):
    """Flat 1-unit stakes on value bets using average market odds."""
    odds = test[["odds_a", "odds_d", "odds_h"]].values  # classes are sorted A, D, H
    won = np.asarray(test["result"], dtype=object)[:, None] == np.array(classes)[None, :]
    edge = probs * odds - 1
    mask = (edge > VALUE_EDGE) & ~np.isnan(odds)
    profit = np.where(won, odds - 1, -1.0)[mask]
    picks = np.broadcast_to(np.array(classes), mask.shape)[mask]
    return pd.DataFrame({"pick": picks, "won": won[mask], "profit": profit})


ODDS_COLS = ["odds_a", "odds_d", "odds_h"]  # same order as the model's classes A, D, H


def market_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def oof_logits(X, y, seasons):
    """Logits for every row from a logistic model that never saw that row's season (honest stacking)."""
    z = np.zeros((len(X), 3))
    for tr, te in GroupKFold(n_splits=min(6, seasons.nunique())).split(X, y, seasons):
        m = candidates()["logistic"].fit(X.iloc[tr], y.iloc[tr])
        assert list(m.classes_) == ["A", "D", "H"]
        z[te] = m.decision_function(X.iloc[te])
    return z


def bands_for(conf, pick, y):
    out = []
    for lo, hi in [(0.0, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 0.75), (0.75, 1.01)]:
        m = (conf >= lo) & (conf < hi)
        if m.sum():
            out.append({"band": f"{lo:.0%}-{min(hi, 1):.0%}", "matches": int(m.sum()),
                        "hit_rate": round(float((pick[m] == y[m]).mean()), 3)})
    return out


def train_market_layer(data, X, base_test_model, is_test):
    """Model + bookmaker odds. Tested on the held-out seasons; kept only if it beats the model alone."""
    print(f"\n{'-' * 60}\n📈 MODEL + BOOKMAKER ODDS (market layer)\n{'-' * 60}")
    y, seasons = data["result"], data["season"]
    has = data[ODDS_COLS].notna().all(axis=1).values & (data[ODDS_COLS] > 1).all(axis=1).values
    tr, te = ~is_test & has, is_test & has
    z_tr = oof_logits(X[~is_test], y[~is_test], seasons[~is_test])[has[~is_test]]
    mm = market_model().fit(market_inputs(z_tr, data.loc[tr, ODDS_COLS].values), y[tr])
    z_te = base_test_model.decision_function(X[te])
    odds_te = data.loc[te, ODDS_COLS].values
    p_mk = mm.predict_proba(market_inputs(z_te, odds_te))
    p_base = base_test_model.predict_proba(X[te])
    inv = 1 / odds_te
    p_book = inv / inv.sum(1, keepdims=True)
    yt = y[te].values
    cls = np.array(["A", "D", "H"])
    res = {}
    for k, p in (("model", p_base), ("bookmaker", p_book), ("model_plus_odds", p_mk)):
        res[k] = {"log_loss": round(log_loss(yt, p, labels=cls), 4), "accuracy": round(accuracy_score(yt, cls[p.argmax(1)]), 4)}
        print(f"   {k:16s} log-loss {res[k]['log_loss']:.4f}  accuracy {res[k]['accuracy']:.1%}")
    keep = res["model_plus_odds"]["log_loss"] < res["model"]["log_loss"]
    rep = {"test_matches": int(te.sum()), "scores": res, "kept": bool(keep),
           "confidence_bands": bands_for(p_mk.max(1), cls[p_mk.argmax(1)], yt)}
    for b in rep["confidence_bands"]:
        print(f"   confidence {b['band']:>9s}: {b['matches']:4d} matches, pick correct {b['hit_rate']:.1%}")
    bt = backtest(data[te], p_mk, list(cls))
    rep["backtest"] = {"bets": int(len(bt)), "roi": round(float(bt["profit"].mean()), 4) if len(bt) else None,
                       "win_rate": round(float(bt["won"].mean()), 4) if len(bt) else None}
    if len(bt):
        print(f"   value-bet backtest: {len(bt)} bets, ROI {bt['profit'].mean():+.1%}")
    print(f"   {'✅ KEPT: better than the model alone' if keep else '❌ NOT kept: no better than the model alone'}")
    # The simple 2-weight blend used for European games, tested here on league games
    pooled = fit_pooled(market_inputs(z_tr, data.loc[tr, ODDS_COLS].values), y[tr])
    p_pool = pooled.predict_proba(market_inputs(z_te, odds_te))
    rep["pooled_for_europe"] = {"weights": {"model": round(pooled.a, 3), "bookmaker": round(pooled.b, 3)},
                                "log_loss": round(log_loss(yt, p_pool, labels=cls), 4),
                                "accuracy": round(accuracy_score(yt, cls[p_pool.argmax(1)]), 4)}
    print(f"   simple blend (for European games): weight model {pooled.a:.2f}, bookmaker {pooled.b:.2f} "
          f"-> log-loss {rep['pooled_for_europe']['log_loss']:.4f}, accuracy {rep['pooled_for_europe']['accuracy']:.1%}")
    if not keep:
        return None, None, rep
    z_all = oof_logits(X, y, seasons)[has]
    x_all = market_inputs(z_all, data.loc[has, ODDS_COLS].values)
    final = market_model().fit(x_all, y[has])
    return final, fit_pooled(x_all, y[has]), rep


def fit_pooled(x, y):
    """Two shared weights (model vs bookmaker) + class intercepts, by maximum likelihood."""
    yi = pd.Series(y).map({"A": 0, "D": 1, "H": 2}).values

    def nll(t):
        pm = PooledMarket(t[0], t[1], [0.0, t[2], t[3]])
        return -np.log(pm.predict_proba(x)[np.arange(len(yi)), yi] + 1e-12).mean()
    t = minimize(nll, [0.3, 1.0, 0.0, 0.0], method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6}).x
    return PooledMarket(t[0], t[1], [0.0, t[2], t[3]])


def oof_over(X, data, seasons):
    """Over-2.5 probability for every row from goals models that never saw that row's season."""
    out = np.zeros(len(X))
    for tr, te in GroupKFold(n_splits=min(6, seasons.nunique())).split(X, groups=seasons):
        gh, ga = goals_models()
        gh.fit(X.iloc[tr], data["home_score"].iloc[tr])
        ga.fit(X.iloc[tr], data["away_score"].iloc[tr])
        out[te] = poisson_markets(gh.predict(X.iloc[te]), ga.predict(X.iloc[te]))["over_2.5"].values
    return out


def train_over_layer(data, X, p_over_test, is_test):
    """Over 2.5: model + bookmaker over/under odds. Tested on held-out seasons; kept only if better."""
    print(f"\n{'-' * 60}\n📈 OVER 2.5 GOALS: MODEL + BOOKMAKER ODDS\n{'-' * 60}")
    has = data[["odds_o25", "odds_u25"]].notna().all(axis=1).values & (data[["odds_o25", "odds_u25"]] > 1).all(axis=1).values
    over = ((data["home_score"] + data["away_score"]) > 2.5).astype(int).values
    tr = ~is_test & has
    p_tr = oof_over(X[~is_test], data[~is_test], data.loc[~is_test, "season"])[has[~is_test]]
    xtr = OverMarket.inputs(p_tr, data.loc[tr, "odds_o25"], data.loc[tr, "odds_u25"])
    lr = LogisticRegression(C=1.0).fit(xtr, over[tr])
    te_mask = has[is_test]
    te = is_test & has
    p_model = p_over_test[te_mask]
    io, iu = 1 / data.loc[te, "odds_o25"].values, 1 / data.loc[te, "odds_u25"].values
    p_book = io / (io + iu)
    om = OverMarket(lr.coef_[0], lr.intercept_[0])
    p_mix = om.prob(p_model, data.loc[te, "odds_o25"], data.loc[te, "odds_u25"])
    yt = over[te]
    res = {}
    for k, p in (("model", p_model), ("bookmaker", p_book), ("model_plus_odds", p_mix)):
        res[k] = {"log_loss": round(log_loss(yt, np.clip(p, 1e-6, 1 - 1e-6)), 4), "accuracy": round(float(((p > 0.5) == yt).mean()), 4)}
        print(f"   {k:16s} log-loss {res[k]['log_loss']:.4f}  accuracy {res[k]['accuracy']:.1%}")
    keep = res["model_plus_odds"]["log_loss"] < min(res["model"]["log_loss"], res["bookmaker"]["log_loss"] + 0.002)
    print(f"   {'✅ KEPT' if keep else '❌ NOT kept'}")
    rep = {"test_matches": int(te.sum()), "scores": res, "kept": bool(keep)}
    if not keep:
        return None, rep
    p_all = oof_over(X, data, data["season"])[has]
    lr = LogisticRegression(C=1.0).fit(OverMarket.inputs(p_all, data.loc[has, "odds_o25"], data.loc[has, "odds_u25"]), over[has])
    return OverMarket(lr.coef_[0], lr.intercept_[0]), rep


def train_block(name, data, X):
    print(f"\n{'=' * 60}\n🎯 {name.upper()} MATCHES\n{'=' * 60}")
    print(f"📊 {len(data)} usable matches, {X.shape[1]} features, "
          f"{data['date'].min().date()} → {data['date'].max().date()}")
    is_test = data["season"].isin(TEST_SEASONS).values
    Xtr, Xte = X[~is_test], X[is_test]
    ytr, yte = data.loc[~is_test, "result"], data.loc[is_test, "result"]
    test = data[is_test]
    print(f"   train: {len(Xtr)} | test (never seen): {len(Xte)} matches from {TEST_SEASONS}\n")

    best_name, best_ll, scores = None, 9e9, {}
    for cname, model in candidates().items():
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)
        ll, acc = log_loss(yte, p, labels=model.classes_), accuracy_score(yte, model.classes_[p.argmax(1)])
        scores[cname] = {"log_loss": round(ll, 4), "accuracy": round(acc, 4)}
        print(f"   {cname:9s} log-loss {ll:.4f}  accuracy {acc:.1%}")
        if ll < best_ll:
            best_name, best_ll, best_model, best_p = cname, ll, model, p
    classes = list(best_model.classes_)

    rep = {"matches": int(len(data)), "test_matches": int(len(test)), "result_model": best_name,
           "candidates": scores}
    has_odds = test[["odds_h", "odds_d", "odds_a"]].notna().all(axis=1).values if "odds_h" in test else np.zeros(len(test), bool)
    if has_odds.sum() > 100:
        inv = 1 / test.loc[has_odds, ["odds_a", "odds_d", "odds_h"]].values
        book_p = inv / inv.sum(axis=1, keepdims=True)
        book_ll = log_loss(yte[has_odds], book_p, labels=["A", "D", "H"])
        book_acc = accuracy_score(yte[has_odds], np.array(["A", "D", "H"])[book_p.argmax(1)])
        model_acc = accuracy_score(yte[has_odds], np.array(classes)[best_p[has_odds].argmax(1)])
        print(f"   bookmaker log-loss {book_ll:.4f}  accuracy {book_acc:.1%}   (model on same games: {model_acc:.1%})")
        rep["bookmaker"] = {"log_loss": round(book_ll, 4), "accuracy": round(book_acc, 4),
                            "model_accuracy_same_games": round(model_acc, 4)}
    else:
        # No odds for European games: compare with a simple Elo-only model instead
        base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr[["elo_diff"]], ytr)
        bp = base.predict_proba(Xte[["elo_diff"]])
        b_ll, b_acc = log_loss(yte, bp, labels=base.classes_), accuracy_score(yte, base.classes_[bp.argmax(1)])
        print(f"   Elo-only  log-loss {b_ll:.4f}  accuracy {b_acc:.1%}   (simple baseline, no odds available)")
        rep["baseline"] = {"log_loss": round(b_ll, 4), "accuracy": round(b_acc, 4)}
    print(f"\n✅ Using '{best_name}'")

    conf, pick = best_p.max(1), np.array(classes)[best_p.argmax(1)]
    print("\n🎯 HIT RATE BY CONFIDENCE (test seasons)")
    bands = []
    for lo, hi in [(0.0, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 0.75), (0.75, 1.01)]:
        m = (conf >= lo) & (conf < hi)
        if m.sum():
            hr = (pick[m] == yte.values[m]).mean()
            bands.append({"band": f"{lo:.0%}-{min(hi, 1):.0%}", "matches": int(m.sum()), "hit_rate": round(hr, 3)})
            print(f"   confidence {lo:>4.0%}-{min(hi, 1):<4.0%}: {m.sum():4d} matches, pick correct {hr:.1%}")
    rep["confidence_bands"] = bands

    gh, ga = goals_models()
    gh.fit(Xtr, data.loc[~is_test, "home_score"])
    ga.fit(Xtr, data.loc[~is_test, "away_score"])
    mk = poisson_markets(gh.predict(Xte), ga.predict(Xte))
    tot = (test["home_score"] + test["away_score"]).values
    rep["over25_accuracy"] = round(float(((mk["over_2.5"].values > 0.5) == (tot > 2.5)).mean()), 4)
    btts = ((test["home_score"] > 0) & (test["away_score"] > 0)).values
    rep["btts_accuracy"] = round(float(((mk["btts"].values > 0.5) == btts).mean()), 4)
    print(f"\n⚽ Over/Under 2.5 accuracy: {rep['over25_accuracy']:.1%}  |  BTTS accuracy: {rep['btts_accuracy']:.1%}")

    if has_odds.sum() > 100:
        bt = backtest(test[has_odds], best_p[has_odds], classes)
        print("\n💰 VALUE-BET BACKTEST (1 unit per bet, average market odds, test seasons)")
        if len(bt):
            print(f"   bets {len(bt)} | won {bt['won'].mean():.1%} | profit {bt['profit'].sum():+.1f} units "
                  f"| ROI {bt['profit'].mean():+.1%}")
        rep["backtest"] = {"bets": int(len(bt)), "roi": round(float(bt["profit"].mean()), 4) if len(bt) else None,
                           "win_rate": round(float(bt["won"].mean()), 4) if len(bt) else None}

    # Does knowing the line-up help? Compare with the same model type trained without line-up features,
    # on the test matches where both line-ups are known.
    known = (Xte["lu_known"] == 1).values if "lu_known" in Xte else np.zeros(len(Xte), bool)
    if known.sum() >= 100:
        lu_cols = [c for c in X.columns if c.startswith(("lu_", "h_lu_", "a_lu_"))]
        no_lu = candidates()[best_name].fit(Xtr.drop(columns=lu_cols), ytr)
        p0 = no_lu.predict_proba(Xte.drop(columns=lu_cols)[known])
        p1 = best_p[known]
        y = yte[known]
        eff = {"matches": int(known.sum()),
               "accuracy_without": round(accuracy_score(y, no_lu.classes_[p0.argmax(1)]), 4),
               "accuracy_with": round(accuracy_score(y, np.array(classes)[p1.argmax(1)]), 4),
               "log_loss_without": round(log_loss(y, p0, labels=no_lu.classes_), 4),
               "log_loss_with": round(log_loss(y, p1, labels=classes), 4)}
        rep["lineup_effect"] = eff
        print(f"\n👥 LINE-UP EFFECT on {eff['matches']} test matches with known line-ups:")
        print(f"   accuracy {eff['accuracy_without']:.1%} without → {eff['accuracy_with']:.1%} with line-ups "
              f"| log-loss {eff['log_loss_without']:.4f} → {eff['log_loss_with']:.4f} (lower is better)")

    market = pooled = market_o25 = None
    if has_odds.sum() > 100 and best_name == "logistic":
        market, pooled, rep["market"] = train_market_layer(data, X, best_model, is_test)
        market_o25, rep["market_over25"] = train_over_layer(data, X, mk["over_2.5"].values, is_test)

    # Refit on everything
    final = candidates()[best_name].fit(X, data["result"])
    gh, ga = goals_models()
    gh.fit(X, data["home_score"])
    ga.fit(X, data["away_score"])
    return {"result_model": final, "home_goals": gh, "away_goals": ga, "features": list(X.columns),
            "market": market, "market_o25": market_o25, "pooled": pooled}, rep


def test_europe_market(data, X, result_model, pooled):
    """The league-learned model + odds blend, tested on European games with saved odds (europe_odds.csv)."""
    try:
        odds = pd.read_csv(EUROPE_ODDS).dropna(subset=["odds_h", "odds_d", "odds_a"])
    except FileNotFoundError:
        return None
    print(f"\n{'-' * 60}\n📈 EUROPEAN GAMES: MODEL + BOOKMAKER ODDS (odds from europe_odds.csv)\n{'-' * 60}")
    odds["date"] = pd.to_datetime(odds["date"])
    key = ["date", "home_team", "away_team"]
    od = data[key].reset_index().merge(odds[key + ["odds_a", "odds_d", "odds_h"]].drop_duplicates(key), on=key, how="left").set_index("index")
    is_test = data["season"].isin(TEST_SEASONS).values
    te = is_test & od[["odds_a", "odds_d", "odds_h"]].notna().all(axis=1).values
    if te.sum() < 100 or pooled is None:
        print(f"   only {te.sum()} test games with odds: skipped")
        return None
    base = candidates()[result_model].fit(X[~is_test], data.loc[~is_test, "result"])
    odds_te = od.loc[te, ["odds_a", "odds_d", "odds_h"]].values
    p_base = base.predict_proba(X[te])
    p_mix = pooled.predict_proba(market_inputs(np.log(p_base), odds_te))   # log-probabilities = logits up to a constant
    inv = 1 / odds_te
    p_book = inv / inv.sum(1, keepdims=True)
    yt = data.loc[te, "result"].values
    cls = np.array(["A", "D", "H"])
    res = {}
    for k, p in (("model", p_base), ("bookmaker", p_book), ("model_plus_odds", p_mix)):
        res[k] = {"log_loss": round(log_loss(yt, p, labels=cls), 4), "accuracy": round(accuracy_score(yt, cls[p.argmax(1)]), 4)}
        print(f"   {k:16s} log-loss {res[k]['log_loss']:.4f}  accuracy {res[k]['accuracy']:.1%}")
    rep = {"test_matches": int(te.sum()), "scores": res, "kept": True,
           "confidence_bands": bands_for(p_mix.max(1), cls[p_mix.argmax(1)], yt)}
    for b in rep["confidence_bands"]:
        print(f"   confidence {b['band']:>9s}: {b['matches']:4d} matches, pick correct {b['hit_rate']:.1%}")
    return rep


def main():
    print("🎯 TRAINING FOOTBALL MODELS")
    df = load_matches()
    df["result"] = result_label(df)
    lineups = Lineups()
    print(f"👥 line-ups loaded for {len(lineups.by_team)} teams" if lineups else "👥 no lineups.csv yet (run update_data.py)")
    feats = build_training_set(df, lineups)
    base_ok = (df["date"] >= WARMUP_BEFORE) & (feats["min_games"] >= 5)

    lg = base_ok & (df["comp"] == "league") & df["league"].isin(LEAGUES_WITH_SHOTS) & df["home_sot"].notna()
    cols = feature_names(feats)
    league_models, league_rep = train_block("league", df[lg], feats.loc[lg, cols])

    eu = base_ok & (df["comp"] == "europe")
    cols_eu = feature_names(feats, europe=True)
    europe_models, europe_rep = train_block("european", df[eu], feats.loc[eu, cols_eu])
    # Too few European games with odds to train on: use the simple blend learned on league games,
    # tested on the European games whose odds are saved
    europe_models["market"] = league_models.pop("pooled", None)
    europe_models["market_o25"] = league_models.get("market_o25")
    europe_models.pop("pooled", None)
    market_eu = test_europe_market(df[eu], feats.loc[eu, cols_eu], europe_rep["result_model"], europe_models["market"])
    if market_eu:
        europe_rep["market"] = market_eu
        europe_rep["market_note"] = ("European games use a simple model + odds blend learned on league games. "
                                     "European bookmaker odds come from ESPN, saved from autumn 2023.")
    else:
        europe_rep["market_note"] = ("European games use a simple model + odds blend learned on league games "
                                     "(not enough saved European odds to test it on directly).")

    report = {"trained_at": datetime.now().isoformat(timespec="minutes"), "data_until": str(df["date"].max().date()),
              "league": league_rep, "europe": europe_rep}
    joblib.dump({"league": league_models, "europe": europe_models, "report": report}, "model_bundle.joblib", compress=3)
    with open("model_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\n💾 Saved model_bundle.joblib and model_report.json")


if __name__ == "__main__":
    main()
