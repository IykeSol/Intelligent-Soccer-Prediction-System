"""
Accumulator ("slip") builder: for a target total odds (5, 10, 20, 30, 50) it picks the combination
of upcoming selections with the HIGHEST chance of all winning, according to the model + odds.

Markets (only selections with real bookmaker odds are used):
  * Result: Home / Draw / Away
  * Double chance & handicaps: 1X, X2, 12 (12 and missing 1X/X2 estimated from 1X2 odds, marked "est"),
    handicaps such as Home -1.5 (win by 2+) or Away +1.5 (lose by at most 1)
  * Goals: over / under 1.5, 2.5, 3.5, 4.5 (whatever lines the bookmaker offers)

Probabilities: Home/Draw/Away and over 2.5 come from the tested "model + odds" layers. Every other
market comes from a scoreline grid whose two goal rates are fitted to those probabilities, so all
markets for a match agree with each other and with the tested numbers.

Styles: each style limits which markets may be used (e.g. "Goals only"), or requires a mix.
An exact search (dynamic programming over log-odds) maximises the product of the probabilities
subject to total odds >= target (and at most OVERSHOOT x target), with at most one selection per match.
The chance shown assumes the matches are independent. Accumulators multiply the bookmaker's margin,
so they lose more on average than single bets: that's shown with every slip.
"""
import math

import numpy as np
from scipy.optimize import minimize

from football_core import score_matrix

TARGETS = [5, 10, 20, 30, 50]
MIN_PROB = 0.55
DOUBLE_MIN_PROB = 0.35  # 2 games can only reach 5-10 odds with longer prices; below this a pick is a long shot
DOUBLE_MIN_VALUE = 0.90  # longer prices carry a bigger margin; this still drops ones clearly too short
MIN_VALUE = 0.95       # probability x odds; below this the price is clearly too short
MIN_ODDS = 1.10        # many bookmakers don't accept legs shorter than this
OVERSHOOT = 1.30       # total odds may be up to 30% above the target
STEP = 0.01            # log-odds resolution of the search (1%)
MAX_GAP = 0.08         # untested markets: skip if our chance and the bookmaker's differ by more than this
TESTED = {"H", "D", "A", "1X", "X2", "12", "O25", "U25"}   # come straight from the tested model + odds layers
MAX_LEGS = 20
# Wanted minimum chance for EVERY selection, per target total odds (default MIN_PROB). Slips use one day's games,
# so when a day can't reach the target at that level, the next lower level is tried; the level used is shown.
TARGET_MIN_PROB = {5: 0.80, 10: 0.80}
LEVELS = [0.80, 0.75, 0.70, 0.65, 0.60, MIN_PROB]

FAMILY = {"H": "result", "D": "result", "A": "result", "1X": "chance", "X2": "chance", "12": "chance"}
STYLES = [
    {"key": "best", "name": "Best chance", "families": {"result", "chance", "goals"}, "mix": False,
     "desc": "Any market. The highest chance of all winning."},
    {"key": "mixed", "name": "Mixed", "families": {"result", "chance", "goals"}, "mix": True,
     "max_result": 2,
     "desc": "A real mix: at least one win, one double chance or handicap and one goals pick, and never more than 2 straight wins."},
    {"key": "safer", "name": "No straight wins", "families": {"chance", "goals"}, "mix": False,
     "desc": "Double chance, handicaps and goals only, no 'team to win' picks."},
    {"key": "goals", "name": "Goals only", "families": {"goals"}, "mix": False,
     "desc": "Over/under goal lines only."},
    {"key": "double", "name": "Doubles", "families": {"result", "chance", "goals"}, "mix": False,
     "legs": 2, "targets": [5, 7, 10], "floor": DOUBLE_MIN_PROB, "min_value": DOUBLE_MIN_VALUE,
     "desc": "Just 2 games, any market. Shown only when a sensible pair reaches the odds; never forced."},
]


def family(market):
    if market in FAMILY:
        return FAMILY[market]
    return "goals" if market[0] in "OU" else "chance"   # H-1.5, A+1.5 ... are handicaps


def label(market, home, away):
    fixed = {"H": f"{home} to win", "D": "Draw", "A": f"{away} to win", "1X": f"{home} or draw",
             "X2": f"{away} or draw", "12": f"{home} or {away} (no draw)"}
    if market in fixed:
        return fixed[market]
    if market[0] in "OU":
        return f"{'Over' if market[0] == 'O' else 'Under'} {int(market[1:]) / 10:.1f} goals"
    team, line = (home if market[0] == "H" else away), float(market[1:])
    return f"{team} {line:+.1f} (handicap)"


def fit_rates(p_home, p_away, p_over25, lam_h, lam_a):
    """Goal rates whose scoreline grid matches the calibrated probabilities."""
    target = [p_home, p_away] + ([p_over25] if p_over25 is not None else [])
    tot0 = lam_h + lam_a

    def loss(t):
        lh, la = np.exp(t)
        m = score_matrix(lh, la)
        tot = np.add.outer(np.arange(m.shape[0]), np.arange(m.shape[1]))
        got = [np.tril(m, -1).sum(), np.triu(m, 1).sum()] + ([m[tot > 2.5].sum()] if p_over25 is not None else [])
        pen = 0.0 if p_over25 is not None else 0.01 * (lh + la - tot0) ** 2
        return sum((g - x) ** 2 for g, x in zip(got, target)) + pen
    t = minimize(loss, np.log([lam_h, lam_a]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-10}).x
    return float(np.exp(t[0])), float(np.exp(t[1]))


def leg_probabilities(p, lam_h, lam_a, odds):
    """p: calibrated {H, D, A, O25}. Returns probability for every market that has odds."""
    lh, la = fit_rates(p["H"], p["A"], p.get("O25") if "O25" in odds else None, lam_h, lam_a)
    m = score_matrix(lh, la)
    g = np.arange(m.shape[0])
    tot, margin = np.add.outer(g, g), np.subtract.outer(g, g)   # margin = home - away
    out = {"H": p["H"], "D": p["D"], "A": p["A"], "1X": p["H"] + p["D"], "X2": p["A"] + p["D"], "12": p["H"] + p["A"]}
    for k in odds:
        if k[0] in "OU" and k[1:].isdigit():
            x = int(k[1:]) / 10
            po = float(m[tot > x].sum())
            out[k] = p["O25"] if (k == "O25" and "O25" in p) else po if k[0] == "O" else (
                1 - p["O25"] if (k == "U25" and "O25" in p) else 1 - po)
        elif k[0] in "HA" and len(k) > 1 and k[1] in "+-":
            line = float(k[1:])
            mg = margin if k[0] == "H" else -margin
            out[k] = float(m[mg + line > 0].sum())
    return out, (lh, la)


def bookmaker_prob(k, o):
    """Bookmaker's own margin-free chance for selection k (from the matching pair of prices when offered)."""
    pair = None
    if k[0] in "OU" and k[1:].isdigit():
        pair = ("U" if k[0] == "O" else "O") + k[1:]
    elif k[0] in "HA" and len(k) > 1 and k[1] in "+-":
        pair = ("A" if k[0] == "H" else "H") + f"{-float(k[1:]):+.1f}"
    if pair and o.get(pair):
        a, b = 1 / o[k], 1 / o[pair]
        return a / (a + b)
    return (1 / o[k]) / 1.05     # single price: remove a typical 5% margin


def candidate_legs(row):
    o = dict(row["odds"])
    est = set()
    for dc, (x, y) in (("1X", ("H", "D")), ("X2", ("A", "D")), ("12", ("H", "A"))):
        if dc not in o and o.get(x) and o.get(y):
            o[dc] = round(1 / (1 / o[x] + 1 / o[y]), 3)
            est.add(dc)
    probs = row["leg_probs"]
    legs = []
    for k, ok in o.items():
        pk = probs.get(k)
        if pk is None or not ok or ok <= 1:
            continue
        if k not in TESTED:
            # Not covered by the tested layers: trust it only if it agrees with the bookmaker, then use the average.
            bk = bookmaker_prob(k, o)
            if abs(pk - bk) > MAX_GAP:
                continue
            pk = (pk + bk) / 2
        if ok < MIN_ODDS or pk < DOUBLE_MIN_PROB or pk * ok < DOUBLE_MIN_VALUE:
            continue
        legs.append({"market": k, "family": family(k), "pick": label(k, row["home"], row["away"]),
                     "odds": float(ok), "prob": float(pk), "estimated": k in est})
    return legs


def best_slip(rows, target, style, floor=MIN_PROB):
    """Exact search: max sum(log p) with sum(log odds) in [log target, log(target*OVERSHOOT)]."""
    lo, hi = math.log(target), math.log(target * OVERSHOOT)
    fams = sorted(style["families"])
    bit = {f: 1 << i for i, f in enumerate(fams)}
    full = (1 << len(fams)) - 1
    # key (bucket of exact log-odds, family mask, target reached?) -> (score, n_legs, choices, exact log-odds).
    # "Target reached" is part of the key so a valid slip is never replaced by a higher-chance one that
    # falls just short of the target (adding legs only increases the odds, so "reached" never flips back).
    cap = style.get("max_result")            # most straight results (H/D/A) allowed in one slip
    exact = style.get("legs")                # exact number of legs; then the leg count is part of the key
    max_legs = exact or MAX_LEGS
    states = {(0, 0, 0, False, 0): (0.0, 0, (), 0.0)}
    for mi, row in enumerate(rows):
        legs = [(li, l) for li, l in enumerate(row["_legs"])
                if l["family"] in style["families"] and l["prob"] >= floor
                and l["prob"] * l["odds"] >= style.get("min_value", MIN_VALUE)]
        if not legs:
            continue
        new = dict(states)
        for (b, mask, nr, _, _), (sc, n, ch, lo_sum) in states.items():
            if n >= max_legs:
                continue
            for li, leg in legs:
                total = lo_sum + math.log(leg["odds"])
                k = nr + (cap is not None and leg["family"] == "result")
                if total > hi or (cap is not None and k > cap):
                    continue
                key = (int(total / STEP), mask | bit[leg["family"]] if style["mix"] else 0, k, total >= lo - 1e-9,
                       n + 1 if exact else 0)
                cand = (sc + math.log(leg["prob"]), n + 1, ch + ((mi, li),), total)
                if key not in new or cand[0] > new[key][0]:
                    new[key] = cand
        states = new
    best = None
    for (b, mask, _, reached, _), st in states.items():
        if st[1] and reached and (not exact or st[1] == exact) and (not style["mix"] or mask == full) and \
                (best is None or st[0] > best[0]):
            best = st
    if best is None:
        return None
    legs = []
    for mi, li in best[2]:
        r = rows[mi]
        legs.append({**r["_legs"][li], "date": r["date"], "kickoff": r.get("kickoff"), "comp": r["comp"],
                     "home": r["home"], "away": r["away"]})
    legs.sort(key=lambda x: (x.get("kickoff") or x["date"]))
    total = math.prod(l["odds"] for l in legs)
    chance = math.prod(l["prob"] for l in legs)
    return {"target": target, "min_leg_prob": floor, "total_odds": round(total, 2), "chance": chance,
            "expected_return": round(chance * total, 3), "legs": legs}


def build_slips(rows, targets=TARGETS):
    """rows: dicts with date, kickoff, comp, home, away, odds and leg_probs (from leg_probabilities)."""
    rows = [dict(r, _legs=candidate_legs(r)) for r in rows]
    rows = [r for r in rows if r["_legs"]]
    out = []
    for style in STYLES:
        slips = []
        for t in style.get("targets", targets):
            want = style.get("floor", TARGET_MIN_PROB.get(t, MIN_PROB))
            levels = [want] if "floor" in style else [f for f in LEVELS if f <= want]
            s = next((x for x in (best_slip(rows, t, style, f) for f in levels) if x), None)
            slips.append(s or {"target": t, "min_leg_prob": want, "legs": [],
                               "total_odds": None, "chance": None, "expected_return": None})
        out.append({"key": style["key"], "name": style["name"], "desc": style["desc"], "slips": slips})
    return out
