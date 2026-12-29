"""Walk-forward backtest against real closing odds.

Protocol
--------
For every test season and division the model is fitted ONLY on matches that
finished before that season's first match in that division.  It then predicts
every match of that season.  Nothing from the test season is used in fitting,
and the model is not refitted during the season: a strict, harder setup.

Odds are the closing prices stored in the football-data.co.uk files (Bet365
closing, else Pinnacle closing, else average closing).  Implied probabilities
are normalised to remove the bookmaker margin, which flatters the bookmaker in
the accuracy comparison.

ROI is measured only where closing prices exist in the data: 1X2 and
Over/Under 2.5.  Asian handicap, BTTS and correct score have no closing prices
in these files, so no ROI is claimed for them.

Run one season at a time (a full run does not fit in a single command window):
    python3 backtest.py 2425 2526 2627      # any subset
    python3 backtest.py --merge             # aggregate what is on disk
"""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import date

import numpy as np

import dataio
import model

ART = "artifacts"


def implied(odds: dict):
    inv = {k: 1.0 / odds[k] for k in ("h", "d", "a")}
    s = sum(inv.values())
    return {k: v / s for k, v in inv.items()}, s - 1.0


def logloss3(p, outcome: int) -> float:
    return -math.log(max(float(p[outcome]), 1e-12))


def brier3(p, outcome: int) -> float:
    return sum((float(p[i]) - (1.0 if i == outcome else 0.0)) ** 2 for i in range(3))


def rps3(p, outcome: int) -> float:
    cum_p = cum_o = total = 0.0
    for k in range(2):
        cum_p += float(p[k])
        cum_o += 1.0 if outcome == k else 0.0
        total += (cum_p - cum_o) ** 2
    return total / 2.0


def outcome_index(hg: int, ag: int) -> int:
    return 0 if hg > ag else (1 if hg == ag else 2)


def summarise(bets: list[float]) -> dict:
    if not bets:
        return {"n": 0, "roi": None, "sd": None, "t": None, "p": None, "ci95": None, "profit": None}
    a = np.array(bets, dtype=float)
    n = len(a)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    t = float(mean / se) if se and se > 0 else None
    p = float(math.erfc(abs(t) / math.sqrt(2))) if t is not None else None
    return {
        "n": n,
        "roi": mean,
        "sd": sd,
        "t": t,
        "p": p,
        "ci95": [mean - 1.96 * se, mean + 1.96 * se] if n > 1 else None,
        "profit": float(a.sum()),
    }


def metrics(rows: list[dict]):
    rows = [r for r in rows if r["odds_1x2"]]
    if not rows:
        return None
    p = np.array([r["p1x2"] for r in rows])
    y = np.array([r["outcome"] for r in rows])
    bm = np.array([[q["h"], q["d"], q["a"]] for q in (implied(r["odds_1x2"])[0] for r in rows)])
    d = np.array([logloss3(bm[i], y[i]) - logloss3(p[i], y[i]) for i in range(len(y))])
    t = float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))) if len(d) > 1 else None
    return {
        "n_matches": int(len(rows)),
        "accuracy_model": float((p.argmax(1) == y).mean()),
        "accuracy_bookmaker": float((bm.argmax(1) == y).mean()),
        "logloss_model": float(np.mean([logloss3(p[i], y[i]) for i in range(len(y))])),
        "logloss_bookmaker": float(np.mean([logloss3(bm[i], y[i]) for i in range(len(y))])),
        "brier_model": float(np.mean([brier3(p[i], y[i]) for i in range(len(y))])),
        "brier_bookmaker": float(np.mean([brier3(bm[i], y[i]) for i in range(len(y))])),
        "rps_model": float(np.mean([rps3(p[i], y[i]) for i in range(len(y))])),
        "rps_bookmaker": float(np.mean([rps3(bm[i], y[i]) for i in range(len(y))])),
        "logloss_diff_book_minus_model": float(d.mean()),
        "logloss_diff_t": t,
        "logloss_diff_p": float(math.erfc(abs(t) / math.sqrt(2))) if t is not None else None,
    }


def bet_sim(rows, margin, market="1x2"):
    bets = []
    for r in rows:
        if market == "1x2":
            odds = r["odds_1x2"]
            if not odds:
                continue
            prices, probs, won = [odds["h"], odds["d"], odds["a"]], r["p1x2"], r["outcome"]
        else:
            odds = r["odds_ou25"]
            if not odds:
                continue
            prices = [odds["over"], odds["under"]]
            probs = [r["p_over25"], 1.0 - r["p_over25"]]
            won = 1 - r["over25"]  # index of the winning side: 0=over, 1=under
        for i, (pr, o) in enumerate(zip(probs, prices)):
            if pr * o - 1.0 > margin:
                bets.append((o - 1.0) if i == won else -1.0)
    return summarise(bets)


def run_season(season: str, matches, fh_share, xi=model.XI_DEFAULT):
    out = []
    fits = {}
    for div in dataio.DIVS:
        test_rows = [m for m in matches if m["div"] == div and m["season"] == season]
        if not test_rows:
            continue
        ref = min(m["date"] for m in test_rows)
        train = [m for m in matches if m["div"] == div and m["date"] < ref]
        if len(train) < 200:
            continue
        params = model.fit_division(train, ref, xi=xi)
        fits[f"{div}_{season}"] = {
            "n_train": params["n_matches"],
            "converged": params["converged"],
            "home_adv": params["home_adv"],
            "rho": params["rho"],
            "n_teams": len(params["teams"]),
        }
        for m in test_rows:
            res = model.full_analysis(params, m["home"], m["away"], fh_share)
            if res is None:
                continue
            mk = res["markets"]
            out.append(
                {
                    "season": season,
                    "div": div,
                    "date": m["date"].isoformat(),
                    "home": m["home"],
                    "away": m["away"],
                    "hg": m["hg"],
                    "ag": m["ag"],
                    "p1x2": [mk["1x2"]["home"], mk["1x2"]["draw"], mk["1x2"]["away"]],
                    "p_over25": mk["ou"]["2.5"]["over"],
                    "p_btts": mk["btts"]["yes"],
                    "outcome": outcome_index(m["hg"], m["ag"]),
                    "over25": 1 if (m["hg"] + m["ag"]) > 2.5 else 0,
                    "btts": 1 if (m["hg"] > 0 and m["ag"] > 0) else 0,
                    "odds_1x2": m["odds_1x2"],
                    "odds_ou25": m["odds_ou25"],
                }
            )
    return out, fits


def finalize(rows: list[dict], fits: dict, seasons: list[str], fh_share: float, xi: float) -> dict:
    by_season = {}
    for season in seasons:
        srows = [r for r in rows if r["season"] == season]
        by_season[season] = {
            "label": dataio.SEASON_LABEL.get(season, season),
            "metrics": metrics(srows),
            "roi_1x2_m2": bet_sim(srows, 0.02, "1x2"),
            "roi_1x2_m5": bet_sim(srows, 0.05, "1x2"),
            "roi_ou25_m2": bet_sim(srows, 0.02, "ou25"),
            "roi_ou25_m5": bet_sim(srows, 0.05, "ou25"),
        }
    by_div = {}
    for div in dataio.DIVS:
        drows = [r for r in rows if r["div"] == div]
        by_div[div] = {
            "name_ar": dataio.DIVS[div]["name_ar"],
            "metrics": metrics(drows),
            "roi_1x2_m2": bet_sim(drows, 0.02, "1x2"),
            "roi_1x2_m5": bet_sim(drows, 0.05, "1x2"),
        }
    calib = []
    for lo in np.arange(0.30, 0.95, 0.05):
        hi = lo + 0.05
        sel = [r for r in rows if lo <= max(r["p1x2"]) < hi and r["odds_1x2"]]
        if not sel:
            continue
        hits = sum(1 for r in sel if r["p1x2"].index(max(r["p1x2"])) == r["outcome"])
        calib.append(
            {
                "bucket": [round(float(lo), 2), round(float(hi), 2)],
                "n": len(sel),
                "predicted": float(np.mean([max(r["p1x2"]) for r in sel])),
                "observed": hits / len(sel),
            }
        )
    return {
        "generated_at": date.today().isoformat(),
        "protocol": {
            "test_seasons": seasons,
            "xi": xi,
            "first_half_share": fh_share,
            "odds": "closing prices from football-data.co.uk (B365 close, else Pinnacle close, else average close)",
            "note": "walk-forward; model fitted only on matches before each test season; no in-season refitting",
        },
        "fits": fits,
        "overall": {
            "metrics": metrics(rows),
            "roi_1x2_m2": bet_sim(rows, 0.02, "1x2"),
            "roi_1x2_m5": bet_sim(rows, 0.05, "1x2"),
            "roi_ou25_m2": bet_sim(rows, 0.02, "ou25"),
            "roi_ou25_m5": bet_sim(rows, 0.05, "ou25"),
        },
        "by_season": by_season,
        "by_division": by_div,
        "calibration_1x2": calib,
        "n_predictions": len(rows),
    }


def merge():
    rows = []
    fits = {}
    seasons = []
    for f in sorted(os.listdir(ART)):
        if f.startswith("bt_preds_") and f.endswith(".json"):
            part = json.load(open(os.path.join(ART, f), encoding="utf-8"))
            rows.extend(part["rows"])
            fits.update(part["fits"])
            seasons.append(part["season"])
    seasons.sort()
    matches = dataio.load_matches("data")
    fh = dataio.first_half_share(matches)
    res = finalize(rows, fits, seasons, fh, model.XI_DEFAULT)
    json.dump(res, open(os.path.join(ART, "backtest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(
        [
            {
                "season": r["season"],
                "div": r["div"],
                "date": r["date"],
                "home": r["home"],
                "away": r["away"],
                "hg": r["hg"],
                "ag": r["ag"],
                "p": [round(v, 4) for v in r["p1x2"]],
                "po": round(r["p_over25"], 4),
                "o": r["outcome"],
            }
            for r in rows
        ],
        open(os.path.join(ART, "backtest_predictions.json"), "w", encoding="utf-8"),
        ensure_ascii=False,
    )
    print(json.dumps({"n": len(rows), "overall": res["overall"]["metrics"]}, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--merge"]:
        merge()
        raise SystemExit
    matches = dataio.load_matches("data")
    fh = dataio.first_half_share(matches)
    for season in args:
        rows, fits = run_season(season, matches, fh)
        path = os.path.join(ART, f"bt_preds_{season}.json")
        json.dump({"season": season, "rows": rows, "fits": fits}, open(path, "w", encoding="utf-8"), ensure_ascii=False)
        print(season, "rows", len(rows), "->", path)
