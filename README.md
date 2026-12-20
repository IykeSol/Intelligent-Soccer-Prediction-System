# ⚽ Intelligent Soccer Prediction System

An advanced football match prediction system that leverages a multi-layered analytical approach. This application combines a sophisticated point-based rule engine with a custom-trained machine learning model to generate quantitative predictions, which are then synthesized and given a final qualitative verdict by Google's Gemini API.


### 🚀 Live

**(https://intelligent-soccer-prediction-system.streamlit.app/)** 


### ✨ Key Features

*   **Dual Prediction Engines:** The system doesn't rely on a single method. It uses:
    **A Machine Learning Model:** A `RandomForestClassifier` trained on years of historical league data to identify complex statistical patterns.
*   **AI Expert Verdict:** Utilizes the **Google Gemini API** to provide a final, human-like analysis that considers the predictions of both engines, detailed recent form (scorelines), and historical head-to-head context.
*   **Multi-League Support:** Fully functional for the English Premier League, Spanish La Liga, and German Bundesliga.
*   **Historical Head-to-Head Analysis:** Leverages a comprehensive historical dataset to analyze past meetings between teams, providing crucial context for the AI verdict.
*   **Interactive Web Interface:** Built with Streamlit for a clean, user-friendly, and responsive experience.

### 🔄 Keeping it up to date

Data comes free from [football-data.co.uk](https://www.football-data.co.uk): results, shots, shots on target, corners, cards, bookmaker odds, and real xG from 2026-27 onwards. FBref xG covers 2020-21 to 2024-25. Matches with no published xG use an estimate based on shots.

**European competitions:** Champions League, Europa League and Conference League results and shots come from ESPN's free API. The app also tracks 14 more European leagues (Portugal, Netherlands, Belgium, Turkey, Scotland, Greece, Austria, Switzerland, Denmark, Norway, Sweden, Poland, Romania, Russia). One Elo rating system covers every club, so European results rate the leagues against each other.

**Line-ups:** starting XIs for every Big-5 and European cup match since 2021 come from ESPN (`lineups.csv`). The model measures how many regular starters are missing. In the app, confirmed line-ups are pulled automatically about 1 hour before kickoff and included in the prediction. The first `update_data.py` run downloads about 12,000 line-ups (20–40 min); later runs only fetch new matches. Use `--skip-lineups` to skip this step.

```bash
python update_data.py      # download the latest results  -> matches.csv, upcoming_europe.csv
python train_model.py      # retrain + honest backtest     -> model_bundle.joblib, model_report.json
streamlit run app.py
```

Run both after each matchday (e.g. Monday and Thursday). `football_core.py` holds the feature engine that training and the app share.


### ⏱️ Fresh results
* football-data.co.uk often publishes league results days late, so `update_data.py` fills the gap with ESPN's
  scores and shots and swaps in football-data's rows when they appear.
* The GitHub workflow has several slots through the night (GitHub can start scheduled jobs hours late); a slot
  that comes within 3 hours of another update skips itself.

### 📒 Track record
* `track.py` saves every published prediction before kick-off (`track_record.json`) and marks it once the result
  is in; nothing but the result changes after kick-off. The site's **Results** tab shows all of it, good or bad.
* Each day's slips are locked the first time they are built on that day, so they still match a bet placed earlier.

### 📈 Model + bookmaker odds, and slips
* When bookmaker odds are known, a small extra layer (`train_model.py`, "market layer") combines the model
  with the odds. Tested on 2025-27 matches it never saw: **53.6%** correct vs 52.7% for the model alone and
  53.5% for the bookmakers. It is only kept if it beats the model alone on that test.
* Upcoming odds come from ESPN's free scoreboard (DraftKings prices, `odds_feed.py`) and
  football-data.co.uk (market average).
* **Slips** (`slips.py`): for total odds of 5, 10, 20, 30 and 50, the combination of **one day's games** with
  the highest chance of all winning. The 5 and 10-odds slips aim for 80%+ per pick and step down only when the
  day can't reach the odds. Accumulators lose more on average than single bets; each slip shows
  its chance and average return honestly.

### ⚽ Player importance
* `player_stats.csv` holds goals, assists, shots and shots on target per player for every match with
  line-ups (ESPN, downloaded by `update_data.py`, only new matches after the first run).
* With confirmed line-ups, the model gets each team's share of its usual attacking output that is in the XI
  (negative = key attackers missing). Tested on unseen matches the gain was small (European log-loss
  0.9460 → 0.9444, league unchanged); it was added at the owner's request.

### 🌐 Vercel website (`web/` folder)

A fast, phone-friendly version of the app. It runs on Vercel and uses **the same trained model**.
`export_web.py` runs the real model on every pairing and saves the outputs. The website only applies the same final
formulas. The export stops with an error if anything differs from the Python model, and
`node web/test-model.mjs` checks the JavaScript maths against Python (it matched to within 0.000000002).

```bash
python export_web.py        # after train_model.py
node web/test-model.mjs     # confirms website = Python model
node web/dev-server.mjs     # local preview on http://localhost:3000
```

**Deploy:** on vercel.com, choose *Add New → Project*, import this GitHub repo, and set **Root Directory = `web`** (no build
command). Add the environment variable `GEMINI_API_KEY` for the AI analysis.

**Daily updates:** `.github/workflows/daily-update.yml` runs every morning. It downloads new results and line-ups,
retrains, exports, checks, and pushes. That redeploys the Vercel site and the Streamlit app automatically.
The Streamlit app (`app.py`) keeps working as a backup.
