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
odds where available (league games). Everything is then refit on ALL data and saved to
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from football_core import BIG5, Lineups, build_training_set, feature_names, load_matches, markets_from_matrix, score_matrix

TEST_SEASONS = ["2025-2026", "2026-2027"]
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

    # Refit on everything
    final = candidates()[best_name].fit(X, data["result"])
    gh, ga = goals_models()
    gh.fit(X, data["home_score"])
    ga.fit(X, data["away_score"])
    return {"result_model": final, "home_goals": gh, "away_goals": ga, "features": list(X.columns)}, rep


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

    report = {"trained_at": datetime.now().isoformat(timespec="minutes"), "data_until": str(df["date"].max().date()),
              "league": league_rep, "europe": europe_rep}
    joblib.dump({"league": league_models, "europe": europe_models, "report": report}, "model_bundle.joblib", compress=3)
    with open("model_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\n💾 Saved model_bundle.joblib and model_report.json")


if __name__ == "__main__":
    main()
