"""
Track record: every prediction published before kick-off, marked right or wrong once the result is in.

  * track_record.json       the full log (committed, so nothing can be quietly changed later)
  * web/data/record.json    summary + recent matches and slips for the website and the Streamlit app

Rules that keep it honest
  * a prediction may be refreshed until kick-off, and is frozen after that: only the result is added
  * every published match is logged, not just the good ones
  * a day's slips are locked the first time they are built on that day, and that version is the one scored
  * games with no result after 10 days (postponed, abandoned) are marked "void" and not counted

export_web.py calls update() on every run.   python track.py --backfill   rebuilds the early log from the
versions of web/data/fixtures.json committed to git before each kick-off.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from football_core import best_bet, bet_menu, bet_won, final_pick, markets_from_matrix, score_matrix

LOG = "track_record.json"
WEB = os.path.join("web", "data", "record.json")
LAGOS = "Africa/Lagos"
DAYS_AHEAD = 2          # log a match once it is at most this many days away
VOID_AFTER = 10
BEST_SINCE = pd.Timestamp("2026-12-20T08:50Z")   # best picks count only from the moment the site started publishing them
RECENT_DAYS = 14        # days shown match by match on the site
# football-data respelled these clubs; early predictions were logged under the old names
RENAMED = {"Erzurum BB": "Erzurumspor", "Waasland-Beveren": "Beveren"}


def load():
    if os.path.exists(LOG):
        with open(LOG, encoding="utf-8") as f:
            return json.load(f)
    return {"matches": {}, "slips": {}}


def lagos_day(ts):
    return pd.Timestamp(ts).tz_convert(LAGOS).strftime("%Y-%m-%d")


def entry(f, at):
    p, (lh, la) = f["probs"], np.exp(f.get("rates") or f["raw"][3:5])
    g = markets_from_matrix(score_matrix(lh, la))
    home, away = (RENAMED.get(f[k], f[k]) for k in ("home", "away"))
    z = np.array(f["raw"][:3]); own = np.exp(z - z.max()); own /= own.sum()      # the model without odds (A, D, H)
    x = final_pick(home, away, p["H"], p["D"], p["A"], lh, la, g["over_2.5"], g["btts"])
    k = max("HDA", key=lambda c: p[c])
    odds = f.get("odds") or {}
    return {"day": lagos_day(f["kickoff"]) if f.get("kickoff") else f["date"], "ko": f.get("kickoff"), "comp": f["comp"],
            "kind": f["kind"], "home": home, "away": away, "at": at, "p": [round(p[c], 4) for c in "HDA"], "m": [round(float(v), 4) for v in own[::-1]], "pick": k,
            "conf": round(p[k], 4), "odds": odds.get(k), "score": x["score"],
            "over": round(float(g["over_2.5"]), 4), "btts": round(float(g["btts"]), 4),
            "safe": k if x["safe"] == x["result"] else ("1X" if p["H"] >= p["A"] else "X2"), "safe_p": round(x["safe_prob"], 4)}


def log_matches(rec, fixtures, now):
    """Add or refresh predictions for matches that have not kicked off yet."""
    today = lagos_day(now)
    last = (pd.Timestamp(today) + pd.Timedelta(days=DAYS_AHEAD)).strftime("%Y-%m-%d")
    for f in fixtures:
        if "probs" not in f or not (pd.Timestamp(f["kickoff"]) > now if f.get("kickoff") else f["date"] > today):
            continue
        e = entry(f, now.isoformat(timespec="minutes"))
        if now >= BEST_SINCE:
            lh, la = np.exp(f.get("rates") or f["raw"][3:5])
            b, p = best_bet(bet_menu(f["probs"]["H"], f["probs"]["D"], f["probs"]["A"], lh, la))
            e["best"], e["best_p"] = b, round(p, 4)
        if e["day"] > last:
            continue
        for k in [k for k, o in rec["matches"].items() if "res" not in o and (o["home"], o["away"]) == (e["home"], e["away"])
                  and (o["ko"] is None or pd.Timestamp(o["ko"]) > now)]:
            del rec["matches"][k]      # same match, refreshed (or moved to another day) before kick-off
        rec["matches"].setdefault(f"{e['day']}|{e['home']}|{e['away']}", e)


def lock_today(new, old, now):
    """Keep today's slips exactly as first published today, so they still match a bet placed earlier in the day."""
    today = lagos_day(now)
    for d in new["days"]:
        d["built_at"] = new["generated_at"]
    prev = next((d for d in (old or {}).get("days", []) if d["date"] == today), None)
    if prev and lagos_day(prev.get("built_at") or old["generated_at"]) == today:
        prev.setdefault("built_at", old["generated_at"])
        new["days"] = [prev] + [d for d in new["days"] if d["date"] != today]
    return new


def log_slips(rec, slips, now):
    today = lagos_day(now)
    for d in slips["days"]:
        if d["date"] == today and lagos_day(d["built_at"]) == today and today not in rec["slips"]:
            rec["slips"][today] = {"built_at": d["built_at"], "slips": [
                {"style": st["key"], "name": st["name"], "target": s["target"], "odds": s["total_odds"], "chance": round(s["chance"], 5),
                 "legs": [{"home": l["home"], "away": l["away"], "m": l["market"], "pick": l["pick"], "odds": l["odds"],
                           "p": round(l["prob"], 4)} for l in s["legs"]]}
                for st in d["styles"] for s in st["slips"] if s["legs"]]}


def won(market, h, a):
    """Did a selection win, given the final score?"""
    if "&" in market or market in ("GG", "NG"):
        return bool(bet_won(market, h, a))
    if market in ("H", "D", "A"):
        return {"H": h > a, "D": h == a, "A": h < a}[market]
    if market in ("1X", "X2", "12"):
        return {"1X": h >= a, "X2": h <= a, "12": h != a}[market]
    if market[0] in "OU":
        return (h + a > int(market[1:]) / 10) == (market[0] == "O")
    return (h - a if market[0] == "H" else a - h) + float(market[1:]) > 0


def settle(rec, played, now):
    """Fill in results from the match data."""
    played = played[played["date"] >= pd.Timestamp(min([e["day"] for e in rec["matches"].values()] + list(rec["slips"]) + ["2100-01-01"]))
                    - pd.Timedelta(days=2)]
    res = {}
    for d, h, a, hs, as_ in zip(played["date"], played["home_team"], played["away_team"], played["home_score"], played["away_score"]):
        res.setdefault((h, a), []).append((d, int(hs), int(as_)))

    def find(h, a, day):
        return next(([hs, as_] for d, hs, as_ in res.get((h, a), []) if abs((d - pd.Timestamp(day)).days) <= 2), None)
    today = pd.Timestamp(lagos_day(now))
    for e in rec["matches"].values():
        if "res" not in e:
            r = find(e["home"], e["away"], e["day"])
            if r:
                e["res"] = r
            elif (today - pd.Timestamp(e["day"])).days > VOID_AFTER:
                e["res"] = "void"
    for day, d in rec["slips"].items():
        for s in d["slips"]:
            for l in s["legs"]:
                if "won" not in l:
                    r = find(l["home"], l["away"], day)
                    if r:
                        l["res"], l["won"] = r, bool(won(l["m"], *r))
                    elif (today - pd.Timestamp(day)).days > VOID_AFTER:
                        l["won"] = None        # void: bookmakers count it as odds 1.00
            w = [l.get("won", "?") for l in s["legs"]]
            s["status"] = "lost" if False in w else "pending" if "?" in w else "won"


def summary(rec):
    rows = [e for e in rec["matches"].values() if isinstance(e.get("res"), list)]

    def stats(es):
        n = len(es)
        if not n:
            return None
        hit = [won(e["pick"], *e["res"]) for e in es]
        priced = [(h, e["odds"]) for h, e in zip(hit, es) if e.get("odds")]
        return {"n": n, "hits": sum(hit), "expected": round(sum(e["conf"] for e in es), 1),
                "alone": sum(won("HDA"[int(np.argmax(e["m"]))], *e["res"]) for e in es if "m" in e), "alone_n": sum("m" in e for e in es),
                "best_n": sum("best" in e for e in es), "best": sum(won(e["best"], *e["res"]) for e in es if "best" in e),
                "best_expected": round(sum(e["best_p"] for e in es if "best" in e), 1),
                "safe": sum(won(e["safe"], *e["res"]) for e in es), "safe_expected": round(sum(e["safe_p"] for e in es), 1),
                "goals": sum((sum(e["res"]) > 2.5) == (e["over"] >= .5) for e in es),
                "btts": sum((min(e["res"]) > 0) == (e["btts"] >= .5) for e in es),
                "score": sum(e["score"] == f"{e['res'][0]}-{e['res'][1]}" for e in es),
                "draws": sum(e["res"][0] == e["res"][1] for e in es),
                "priced": len(priced), "back": round(sum(o for h, o in priced if h), 2)}
    bands = [("Under 45%", 0, .45), ("45-55%", .45, .55), ("55-65%", .55, .65), ("65-75%", .65, .75), ("75%+", .75, 2)]
    slips = [dict(s, day=d) for d, v in rec["slips"].items() for s in v["slips"] if s["status"] != "pending"]
    return {"all": stats(rows), "league": stats([e for e in rows if e["kind"] == "league"]),
            "europe": stats([e for e in rows if e["kind"] == "europe"]),
            "bands": [dict(name=n, **s) for n, lo, hi in bands if (s := stats([e for e in rows if lo <= e["conf"] < hi]))],
            "comps": sorted((dict(name=c, **stats([e for e in rows if e["comp"] == c])) for c in {e["comp"] for e in rows}),
                            key=lambda x: -x["n"]),
            "slips": [{"target": t, "double": dbl, "n": len(x), "won": sum(s["status"] == "won" for s in x),
                       "expected": round(sum(s["chance"] for s in x), 2),
                       "back": round(sum(np.prod([l["odds"] if l["won"] else 1 for l in s["legs"]]) for s in x if s["status"] == "won"), 2)}
                      for dbl, t in sorted({(s["style"] == "double", s["target"]) for s in slips})
                      if (x := [s for s in slips if s["target"] == t and (s["style"] == "double") == dbl])],
            "since": min((e["day"] for e in rec["matches"].values()), default=None),
            "pending": sum("res" not in e for e in rec["matches"].values())}


def save(rec, now):
    with open(LOG, "w", encoding="utf-8") as f:     # one match per line keeps the daily git changes small
        f.write('{"matches":{\n' + ",\n".join(json.dumps(k, ensure_ascii=False) + ":" + json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                                               for k, v in sorted(rec["matches"].items())) + '\n},"slips":{\n'
                + ",\n".join(json.dumps(k) + ":" + json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                             for k, v in sorted(rec["slips"].items())) + "\n}}\n")
    today = lagos_day(now)
    first = (pd.Timestamp(today) - pd.Timedelta(days=RECENT_DAYS)).strftime("%Y-%m-%d")
    out = {"updated": now.isoformat(timespec="minutes"), "summary": summary(rec),
           "matches": sorted((e for e in rec["matches"].values() if first <= e["day"] <= today), key=lambda e: (e["day"], e["ko"] or ""), reverse=True),
           "slips": [dict(day=d, **v) for d, v in sorted(rec["slips"].items(), reverse=True) if d >= first]}
    with open(WEB, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    return out


def update(fixtures, slips, played, now=None):
    """Called by export_web.py with the new fixtures, the (locked) slips and all played matches."""
    now = now or pd.Timestamp.now(tz="UTC")
    rec = load()
    log_matches(rec, fixtures, now)
    log_slips(rec, slips, now)
    settle(rec, played, now)
    return save(rec, now)


def backfill():
    """Rebuild the log from git: each committed fixtures.json counts only for matches that kicked off after the commit."""
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, check=True).stdout.decode("utf-8")
    rec = {"matches": {}, "slips": load()["slips"]}
    for line in reversed(git("log", "--format=%h %cI", "--", "web/data/fixtures.json").splitlines()):
        sha, when = line.split()
        log_matches(rec, json.loads(git("show", f"{sha}:web/data/fixtures.json")), pd.Timestamp(when).tz_convert("UTC"))
    return rec


if __name__ == "__main__" and "--backfill" in sys.argv:
    from football_core import load_matches
    t = pd.Timestamp.now(tz="UTC")
    r = backfill()
    with open(os.path.join("web", "data", "slips.json"), encoding="utf-8") as fh:
        s = json.load(fh)
    log_slips(r, lock_today({"generated_at": s["generated_at"], "days": s["days"]}, None, t), t)
    settle(r, load_matches(), t)
    o = save(r, t)
    print(json.dumps({k: v for k, v in o["summary"].items() if k != "comps"}, indent=1))
