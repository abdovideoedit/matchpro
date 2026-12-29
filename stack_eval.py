"""Evaluate three variants on the same walk-forward seasons.

  DC        the current published model (predictions already in artifacts/bt3_preds_*.json)
  A         Elo + Dixon-Coles, log-odds blend, fitted on earlier data only
  B         market-anchored: de-vigged market with a small DC correction

Every parameter is fitted on seasons strictly before the one being scored:
the Elo->1X2 mapping and the blend weight for season S come from season S-1.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os

import numpy as np

import dataio
import elo

SEASONS = ["2324", "2425", "2526", "2627"]


def implied(odds):
    inv = [1.0 / odds[k] for k in ("h", "d", "a")]
    s = sum(inv)
    return [v / s for v in inv]


def logloss(p, y):
    return -math.log(max(p[y], 1e-12))


def brier(p, y):
    return sum((p[i] - (1.0 if i == y else 0.0)) ** 2 for i in range(3))


def rps(p, y):
    c1 = p[0]
    c2 = p[0] + p[1]
    o1 = 1.0 if y == 0 else 0.0
    o2 = 1.0 if y <= 1 else 0.0
    return 0.5 * ((c1 - o1) ** 2 + (c2 - o2) ** 2)


def market_anchor(p_mkt, p_dc, c):
    q = [max(m, 1e-9) ** (1 - c) * max(d, 1e-9) ** c for m, d in zip(p_mkt, p_dc)]
    s = sum(q)
    return [v / s for v in q]


def fit_c(rows):
    best, best_ll = 0.0, float("inf")
    for c in [i / 40 for i in range(0, 41)]:
        ll = sum(logloss(market_anchor(r["mkt"], r["p_dc"], c), r["outcome"]) for r in rows) / max(len(rows), 1)
        if ll < best_ll:
            best, best_ll = c, ll
    return best


def score(rows, key):
    n = len(rows)
    return {
        "n": n,
        "accuracy": sum(1 for r in rows if max(range(3), key=lambda i: r[key][i]) == r["outcome"]) / n,
        "logloss": sum(logloss(r[key], r["outcome"]) for r in rows) / n,
        "brier": sum(brier(r[key], r["outcome"]) for r in rows) / n,
        "rps": sum(rps(r[key], r["outcome"]) for r in rows) / n,
    }


def main():
    matches = dataio.load_matches("data")
    elo_diff = elo.run_elo(matches)

    # per-season rows, DC probabilities straight from the published backtest
    season_rows = {}
    for s in SEASONS:
        path = f"artifacts/bt3_preds_{s}.json"
        if not os.path.exists(path):
            continue
        rows = []
        for r in json.load(open(path))["rows"]:
            if not r.get("odds_1x2"):
                continue
            d = date_from = r["date"]
            key = (r["div"], date_from, r["home"], r["away"])
            diff = elo_diff.get((r["div"], __import__("datetime").date.fromisoformat(date_from), r["home"], r["away"]))
            if diff is None:
                continue
            rows.append({
                "div": r["div"], "date": date_from, "season": s,
                "home": r["home"], "away": r["away"],
                "elo_diff": diff, "p_dc": r["p1x2"], "outcome": r["outcome"],
                "mkt": implied(r["odds_1x2"]),
            })
        season_rows[s] = rows

    # walk-forward parameters: fit on all seasons before the test season
    for i, s in enumerate(SEASONS):
        if s not in season_rows:
            continue
        prev = SEASONS[i - 1] if i > 0 else None
        if prev and prev in season_rows:
            a, b = elo.fit_elo_map(season_rows[prev])
            w = elo.fit_blend_weight(season_rows[prev])
            c = fit_c(season_rows[prev])
        else:
            a, b, w, c = 0.2, 0.35, 0.5, 0.10
        rows = season_rows[s]
        for r in rows:
            r["p_elo"] = elo.elo_probs(r["elo_diff"], a, b)
            r["p_A"] = elo.blend_log_odds(r["p_dc"], r["p_elo"], w)
            r["p_B"] = market_anchor(r["mkt"], r["p_dc"], c)
        print(f"\n=== {s}  (fitted on {prev or 'none'}: elo a={a:.3f} b={b:.3f}  blend w={w:.2f}  market-correction c={c:.3f})")
        for key, name in (("mkt", "market (de-vigged)"), ("p_dc", "DC (current)"), ("p_A", "A: Elo+DC blend"), ("p_B", "B: market-anchored")):
            m = score(rows, key)
            print(f"  {name:<22} acc {m['accuracy']*100:5.2f}%  ll {m['logloss']:.4f}  brier {m['brier']:.4f}  rps {m['rps']:.4f}")
        # promoted-side bias: model minus market on the promoted side's own win prob
        first = {}
        for path in sorted(glob.glob("data/E0_*.csv")):
            ss = os.path.basename(path)[3:7]
            for row in csv.DictReader(open(path, encoding="utf-8-sig")):
                for t in (row["HomeTeam"], row["AwayTeam"]):
                    first.setdefault(t, ss)
        for key in ("p_dc", "p_A", "p_B"):
            gaps = []
            for r in rows:
                if r["div"] != "E0":
                    continue
                ph, pa = first.get(r["home"]) == s, first.get(r["away"]) == s
                if ph and not pa:
                    gaps.append(r[key][0] - r["mkt"][0])
                elif pa and not ph:
                    gaps.append(r[key][2] - r["mkt"][2])
            if gaps:
                print(f"    promoted-side bias {key:<5} {sum(gaps)/len(gaps)*100:+.1f} pts (n={len(gaps)})")

    # pooled metrics + paired bootstrap against the market
    pooled = {k: [] for k in ("mkt", "p_dc", "p_A", "p_B")}
    for s, rows in season_rows.items():
        pooled["mkt"] += rows
        for k in ("p_dc", "p_A", "p_B"):
            pooled[k] += [dict(r, __key=k) for r in rows]
    print("\n=== pooled over", sum(len(v) for v in season_rows.values()), "matches")
    for key, name in (("mkt", "market"), ("p_dc", "DC"), ("p_A", "A blend"), ("p_B", "B market-anchored")):
        rows = pooled[key]
        m = score(rows, key)
        print(f"  {name:<20} acc {m['accuracy']*100:5.2f}%  ll {m['logloss']:.4f}  brier {m['brier']:.4f}  rps {m['rps']:.4f}")

    # paired bootstrap over seasons x matches
    rng = np.random.default_rng(7)
    base = pooled["mkt"]
    for key, name in (("p_dc", "DC"), ("p_A", "A blend"), ("p_B", "B market-anchored")):
        diffs = np.array([logloss(r[key], r["outcome"]) - logloss(r["mkt"], r["outcome"]) for r in base])
        n = len(diffs)
        boot = []
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            boot.append(diffs[idx].mean())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {name:<20} logloss - market: {diffs.mean():+.4f}  95% CI {lo:+.4f}..{hi:+.4f}")


if __name__ == "__main__":
    main()
