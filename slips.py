"""
Accumulator ("slip") builder: for a target total odds (5, 10, 20, 30, 50) it picks the combination
of upcoming selections with the HIGHEST chance of all winning, according to the model.

How it works
  * Candidate selections per match: Home / Draw / Away, double chance 1X / X2, Over / Under 2.5.
    Only selections with real bookmaker odds are used; double-chance odds are ESPN's real price
    when offered, otherwise estimated from the 1X2 odds (marked "est").
  * A selection is allowed only if the model gives it at least MIN_PROB and the model does not
    think the bookmaker's price is clearly too short (model probability x odds >= MIN_VALUE).
  * At most one selection per match.
  * An exact search (dynamic programming over log-odds) then maximises the product of the model
    probabilities subject to total odds >= target (and not more than OVERSHOOT x target).

The "chance the slip wins" is the product of the model probabilities (assumes the matches are
independent). Accumulators multiply the bookmaker's margin, so they lose more on average than
single bets: that's shown with every slip.
"""
import math

TARGETS = [5, 10, 20, 30, 50]
MIN_PROB = 0.55
MIN_VALUE = 0.95       # model probability x odds; below this the price is clearly too short for the model
MIN_ODDS = 1.10        # many bookmakers don't accept legs shorter than this
OVERSHOOT = 1.30       # total odds may be up to 30% above the target
STEP = 0.004           # log-odds resolution of the search
MAX_LEGS = 15

LABELS = {"H": "{home} to win", "D": "Draw", "A": "{away} to win", "1X": "{home} or draw",
          "X2": "{away} or draw", "O25": "Over 2.5 goals", "U25": "Under 2.5 goals"}


def candidate_legs(row):
    p, o = row["probs"], dict(row["odds"])
    est = set()
    for dc, (x, y) in (("1X", ("H", "D")), ("X2", ("A", "D"))):
        if dc not in o and o.get(x) and o.get(y):
            o[dc] = round(1 / (1 / o[x] + 1 / o[y]), 3)
            est.add(dc)
    probs = {"H": p["H"], "D": p["D"], "A": p["A"], "1X": p["H"] + p["D"], "X2": p["A"] + p["D"],
             "O25": p.get("O25"), "U25": None if p.get("O25") is None else 1 - p["O25"]}
    legs = []
    for k, pk in probs.items():
        ok = o.get(k)
        if pk is None or not ok or ok < MIN_ODDS or pk < MIN_PROB or pk * ok < MIN_VALUE:
            continue
        legs.append({"market": k, "pick": LABELS[k].format(home=row["home"], away=row["away"]),
                     "odds": float(ok), "prob": float(pk), "estimated": k in est})
    return legs


def best_slip(rows, target):
    """Exact search: max sum(log p) with sum(log odds) in [log target, log(target*OVERSHOOT)]."""
    lo, hi = math.log(target), math.log(target * OVERSHOOT)
    cap = int(hi / STEP)
    # state: bucket -> (score, n_legs, chosen tuple)
    states = {0: (0.0, 0, ())}
    for mi, row in enumerate(rows):
        legs = row["_legs"]
        if not legs:
            continue
        new = dict(states)
        for b, (sc, n, ch) in states.items():
            if n >= MAX_LEGS:
                continue
            for li, leg in enumerate(legs):
                nb = b + int(round(math.log(leg["odds"]) / STEP))
                if nb > cap:
                    continue
                cand = (sc + math.log(leg["prob"]), n + 1, ch + ((mi, li),))
                if nb not in new or cand[0] > new[nb][0]:
                    new[nb] = cand
        states = new
    best = None
    for b, st in states.items():
        if st[1] and b * STEP >= lo - STEP / 2 and (best is None or st[0] > best[0]):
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
    return {"target": target, "total_odds": round(total, 2), "chance": chance,
            "expected_return": round(chance * total, 3), "legs": legs}


def build_slips(rows, targets=TARGETS):
    """rows: dicts with date, kickoff, comp, home, away, probs {H, D, A, O25}, odds {H, D, A, ...}."""
    rows = [dict(r, _legs=candidate_legs(r)) for r in rows]
    rows = [r for r in rows if r["_legs"]]
    out = []
    for t in targets:
        s = best_slip(rows, t)
        out.append(s or {"target": t, "legs": [], "total_odds": None, "chance": None, "expected_return": None})
    return out
