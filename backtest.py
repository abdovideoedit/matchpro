"""Walk-forward backtest for MatchPro v3.

Protocol
--------
* The model for a test season is fitted ONLY on matches that finished before
  that season's first match, using the same division plus (for the top flights)
  the division below, so promoted sides carry a prior instead of starting empty.
* No in-season refitting.
* Odds are closing prices from football-data.co.uk (Bet365 close, else Pinnacle
  close, else average close), normalised to remove the margin.
* Calibration: a single temperature per market is fitted on the previous
  season's out-of-sample predictions and applied to the test season.

    python3 backtest.py tune            # pick xi / prior shrink on 2023/24
    python3 backtest.py 2324 2425 ...   # predict a season
    python3 backtest.py --merge         # aggregate + calibrate + metrics
"""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import date

import numpy as np
from scipy.optimize import minimize_scalar

import dataio
import model

ART = "artifacts"
HP = os.path.join(ART, "hyperparams.json")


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
        return {"n": 0, "roi": None, "sd": None, "t": None, "p": None, "ci95": None}
    a = np.array(bets, dtype=float)
    n = len(a)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    t = float(mean / se) if se and se > 0 else None
    return {
        "n": n,
        "roi": mean,
        "sd": sd,
        "t": t,
        "p": float(math.erfc(abs(t) / math.sqrt(2))) if t is not None else None,
        "ci95": [mean - 1.96 * se, mean + 1.96 * se] if n > 1 else None,
    }


def load_hp() -> dict:
    if os.path.exists(HP):
        return json.load(open(HP, encoding="utf-8"))
    return {"xi": model.XI_DEFAULT, "shrink": model.PRIOR_SHRINK, "prior_weight": model.PRIOR_WEIGHT}


def predict_season(season: str, matches, fh_share, hp: dict, divs=None):
    rows, fits = [], {}
    for div in dataio.DIVS:
        if dataio.DIVS[div].get("hidden"):
            continue
        if divs and div not in divs:
            continue
        test_rows = [m for m in matches if m["div"] == div and m["season"] == season]
        if not test_rows:
            continue
        ref = min(m["date"] for m in test_rows)
        train = [m for m in matches if m["div"] == div and m["date"] < ref]
        if len(train) < 200:
            continue
        teams_needed = {m["home"] for m in test_rows} | {m["away"] for m in test_rows}
        priors = model.build_priors(matches, div, ref, teams_needed, xi=hp["xi"], shrink=hp["shrink"])
        train_teams = {m["home"] for m in train} | {m["away"] for m in train}
        extra = teams_needed - train_teams  # promoted sides with no history in this division
        params = model.fit_division(
            train, ref, xi=hp["xi"], priors=priors, prior_weight=hp["prior_weight"], extra_teams=extra,
            shrink_games=hp.get("shrink_games", 0.0),
        )
        fits[f"{div}_{season}"] = {
            "n_train": params["n_matches"],
            "converged": params["converged"],
            "n_priors": len(priors),
            "n_extra_teams": len(extra),
            "priors": {k: [round(v[0], 3), round(v[1], 3)] for k, v in priors.items()},
        }
        for m in test_rows:
            res = model.full_analysis(params, m["home"], m["away"], fh_share)
            if res is None:
                continue
            mk = res["markets"]
            rows.append(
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
                    "outcome": outcome_index(m["hg"], m["ag"]),
                    "over25": 1 if (m["hg"] + m["ag"]) > 2.5 else 0,
                    "odds_1x2": m["odds_1x2"],
                    "odds_ou25": m["odds_ou25"],
                }
            )
    return rows, fits


# ---------- calibration ---------------------------------------------------
def fit_temperature_1x2(rows) -> float:
    """Single temperature T>0 minimising 1X2 log-loss of p**(1/T)."""
    data = [(np.array(r["p1x2"], dtype=float), r["outcome"]) for r in rows if r["odds_1x2"]]
    if len(data) < 200:
        return 1.0

    def nll(T):
        T = max(T, 1e-3)
        total = 0.0
        for p, y in data:
            q = np.power(np.clip(p, 1e-9, 1), 1.0 / T)
            q = q / q.sum()
            total -= math.log(max(q[y], 1e-12))
        return total / len(data)

    res = minimize_scalar(nll, bounds=(0.4, 3.0), method="bounded")
    return float(res.x)


def fit_temperature_binary(rows) -> float:
    data = [(r["p_over25"], r["over25"]) for r in rows if r["odds_ou25"]]
    if len(data) < 200:
        return 1.0

    def nll(T):
        T = max(T, 1e-3)
        total = 0.0
        for p, y in data:
            p = min(max(p, 1e-6), 1 - 1e-6)
            logit = math.log(p / (1 - p)) / T
            q = 1 / (1 + math.exp(-logit))
            total -= math.log(max(q if y == 1 else 1 - q, 1e-12))
        return total / len(data)

    res = minimize_scalar(nll, bounds=(0.4, 3.0), method="bounded")
    return float(res.x)


def apply_temperature(rows, T3: float, T2: float):
    out = []
    for r in rows:
        p = np.array(r["p1x2"], dtype=float) ** (1.0 / T3)
        p = p / p.sum()
        p2 = min(max(r["p_over25"], 1e-6), 1 - 1e-6)
        logit = math.log(p2 / (1 - p2)) / T2
        q = 1 / (1 + math.exp(-logit))
        out.append({**r, "p1x2_cal": [float(x) for x in p], "p_over25_cal": float(q)})
    return out


# ---------- metrics -------------------------------------------------------
def metrics(rows, key="p1x2"):
    rows = [r for r in rows if r["odds_1x2"]]
    if not rows:
        return None
    p = np.array([r[key] for r in rows])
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


def bet_sim(rows, margin, market="1x2", key="p1x2"):
    bets = []
    for r in rows:
        if market == "1x2":
            odds = r["odds_1x2"]
            if not odds:
                continue
            prices, probs, win_idx = [odds["h"], odds["d"], odds["a"]], r[key], r["outcome"]
        else:
            odds = r["odds_ou25"]
            if not odds:
                continue
            prices = [odds["over"], odds["under"]]
            p = r["p_over25"] if key == "p_over25" else r["p_over25_cal"]
            probs = [p, 1.0 - p]
            win_idx = 1 - r["over25"]
        for i, (pr, o) in enumerate(zip(probs, prices)):
            if pr * o - 1.0 > margin:
                bets.append((o - 1.0) if i == win_idx else -1.0)
    return summarise(bets)


def finalize(all_rows, fits, seasons, hp, fh_share):
    # rolling calibration: each season calibrated on the previous season's predictions
    by_season_rows = {s: [r for r in all_rows if r["season"] == s] for s in seasons}
    calib = {}
    calibrated_rows = []
    prev = None
    for s in sorted(seasons):
        rows = by_season_rows[s]
        if prev is not None and len(prev) > 300:
            T3 = fit_temperature_1x2(prev)
            T2 = fit_temperature_binary(prev)
        else:
            T3 = T2 = 1.0
        calib[s] = {"T_1x2": T3, "T_ou25": T2, "fitted_on": prev[0]["season"] if prev else None}
        calibrated_rows.extend(apply_temperature(rows, T3, T2))
        prev = rows

    test_seasons = [s for s in sorted(seasons) if s in ("2425", "2526", "2627")]
    test_rows = [r for r in calibrated_rows if r["season"] in test_seasons]

    by_season = {}
    for s in test_seasons:
        rs = [r for r in test_rows if r["season"] == s]
        by_season[s] = {
            "label": dataio.SEASON_LABEL.get(s, s),
            "metrics": metrics(rs),
            "metrics_raw": metrics(rs, "p1x2"),
            "roi_1x2_m2": bet_sim(rs, 0.02, "1x2", "p1x2_cal"),
            "roi_1x2_m5": bet_sim(rs, 0.05, "1x2", "p1x2_cal"),
            "roi_ou25_m2": bet_sim(rs, 0.02, "ou25", "p_over25_cal"),
            "roi_ou25_m5": bet_sim(rs, 0.05, "ou25", "p_over25_cal"),
            "roi_1x2_m2_raw": bet_sim(rs, 0.02, "1x2", "p1x2"),
            "roi_ou25_m2_raw": bet_sim(rs, 0.02, "ou25", "p_over25"),
        }

    by_div = {}
    for div in dataio.DIVS:
        if dataio.DIVS[div].get("hidden"):
            continue
        rs = [r for r in test_rows if r["div"] == div]
        if not rs:
            continue
        by_div[div] = {
            "name_ar": dataio.DIVS[div]["name_ar"],
            "metrics": metrics(rs),
            "metrics_raw": metrics(rs, "p1x2"),
            "roi_1x2_m2": bet_sim(rs, 0.02, "1x2", "p1x2_cal"),
        }

    calib_table = []
    for lo in np.arange(0.30, 0.95, 0.05):
        hi = lo + 0.05
        sel = [r for r in test_rows if lo <= max(r["p1x2_cal"]) < hi and r["odds_1x2"]]
        if not sel:
            continue
        hits = sum(1 for r in sel if r["p1x2_cal"].index(max(r["p1x2_cal"])) == r["outcome"])
        calib_table.append(
            {
                "bucket": [round(float(lo), 2), round(float(hi), 2)],
                "n": len(sel),
                "predicted": float(np.mean([max(r["p1x2_cal"]) for r in sel])),
                "observed": hits / len(sel),
            }
        )

    return {
        "generated_at": date.today().isoformat(),
        "model_version": "v3",
        "protocol": {
            "test_seasons": test_seasons,
            "hyperparameters": hp,
            "first_half_share": fh_share,
            "odds": "closing prices from football-data.co.uk",
            "note": "walk-forward, no in-season refitting, promoted-team priors from the division below, "
                    "temperature calibration fitted on the previous season's out-of-sample predictions",
            "calibration": calib,
        },
        "fits": fits,
        "overall": {
            "metrics": metrics(test_rows),
            "metrics_raw": metrics(test_rows, "p1x2"),
            "roi_1x2_m2": bet_sim(test_rows, 0.02, "1x2", "p1x2_cal"),
            "roi_1x2_m5": bet_sim(test_rows, 0.05, "1x2", "p1x2_cal"),
            "roi_ou25_m2": bet_sim(test_rows, 0.02, "ou25", "p_over25_cal"),
            "roi_ou25_m5": bet_sim(test_rows, 0.05, "ou25", "p_over25_cal"),
            "roi_1x2_m2_raw": bet_sim(test_rows, 0.02, "1x2", "p1x2"),
            "roi_ou25_m2_raw": bet_sim(test_rows, 0.02, "ou25", "p_over25"),
        },
        "by_season": by_season,
        "by_division": by_div,
        "calibration_1x2": calib_table,
        "n_predictions": len(test_rows),
    }


def tune(matches, fh_share, lo=0, hi=99):
    """Pick xi / prior shrink on the 2023/24 season, held out from the test set."""
    grid = [(xi, sh) for xi in (0.0018, 0.0025, 0.0035) for sh in (0.0, 0.2, 0.4, 0.7)][lo:hi]
    divs = ("E0", "SP1", "I1")
    results = []
    for xi, shrink in grid:
        hp = {"xi": xi, "shrink": shrink, "prior_weight": model.PRIOR_WEIGHT}
        rows, _ = predict_season("2324", matches, fh_share, hp, divs=divs)
        rows = [r for r in rows if r["div"] in divs and r["odds_1x2"]]
        if not rows:
            continue
        ll = float(np.mean([logloss3(r["p1x2"], r["outcome"]) for r in rows]))
        acc = float(np.mean([r["p1x2"].index(max(r["p1x2"])) == r["outcome"] for r in rows]))
        results.append({"xi": xi, "shrink": shrink, "logloss": ll, "accuracy": acc, "n": len(rows)})
        print(f"xi={xi} shrink={shrink} n={len(rows)} logloss={ll:.4f} acc={acc:.4f}", flush=True)
    prev = []
    results = prev + results
    best = min(results, key=lambda r: r["logloss"])
    json.dump(
        {"xi": best["xi"], "shrink": best["shrink"], "prior_weight": model.PRIOR_WEIGHT, "tuning": results},
        open(HP, "w", encoding="utf-8"),
        indent=1,
    )
    print("best:", best)


if __name__ == "__main__":
    args = sys.argv[1:]
    matches = dataio.load_matches("data")
    fh = dataio.first_half_share(matches)
    if args and args[0] == "tune":
        tune(matches, fh, int(args[1]) if len(args) > 1 else 0, int(args[2]) if len(args) > 2 else 99)
        raise SystemExit
    if args and args[0] == "--merge":
        rows, fits, seasons = [], {}, []
        for f in sorted(os.listdir(ART)):
            if f.startswith("bt3_preds_") and f.endswith(".json"):
                part = json.load(open(os.path.join(ART, f), encoding="utf-8"))
                rows.extend(part["rows"])
                fits.update(part["fits"])
                seasons.append(part["season"])
        hp = load_hp()
        res = finalize(rows, fits, sorted(seasons), hp, fh)
        json.dump(res, open(os.path.join(ART, "backtest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps({"n": res["n_predictions"], "overall": res["overall"]["metrics"]}, indent=1))
        raise SystemExit
    hp = load_hp()
    for season in args:
        rows, fits = predict_season(season, matches, fh, hp)
        json.dump(
            {"season": season, "rows": rows, "fits": fits},
            open(os.path.join(ART, f"bt3_preds_{season}.json"), "w", encoding="utf-8"),
            ensure_ascii=False,
        )
        print(season, "rows", len(rows))
