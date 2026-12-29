"""Build the artifacts the web app serves: fitted parameters, form, head-to-head."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import date, timedelta

import dataio
import model

MIN_MATCHES = 150


def form_and_h2h(matches):
    form = defaultdict(list)
    h2h = defaultdict(list)
    for m in sorted(matches, key=lambda r: r["date"], reverse=True):
        d = m["date"].isoformat()
        res_home = "W" if m["hg"] > m["ag"] else ("D" if m["hg"] == m["ag"] else "L")
        res_away = {"W": "L", "D": "D", "L": "W"}[res_home]
        for team, opp, ha, gf, ga, res in (
            (m["home"], m["away"], "H", m["hg"], m["ag"], res_home),
            (m["away"], m["home"], "A", m["ag"], m["hg"], res_away),
        ):
            bucket = form[(m["div"], team)]
            if len(bucket) < 6:
                bucket.append({"date": d, "opp": opp, "ha": ha, "gf": gf, "ga": ga, "res": res})
        pair = "|".join(sorted([m["home"], m["away"]]))
        bucket = h2h[(m["div"], pair)]
        if len(bucket) < 5:
            bucket.append({"date": d, "home": m["home"], "away": m["away"], "hg": m["hg"], "ag": m["ag"]})
    form_out = defaultdict(dict)
    for (div, team), rows in form.items():
        form_out[div][team] = rows
    h2h_out = defaultdict(dict)
    for (div, pair), rows in h2h.items():
        h2h_out[div][pair] = rows
    return form_out, h2h_out


def main():
    matches = dataio.load_matches("data")
    fh_share = dataio.first_half_share(matches)
    today = date.today()

    params_by_div, data_through, skipped = {}, {}, []
    for div in dataio.DIVS:
        if dataio.DIVS[div].get("hidden"):
            continue
        rows = [m for m in matches if m["div"] == div]
        if len(rows) < MIN_MATCHES:
            skipped.append({"div": div, "n": len(rows)})
            continue
        data_through[div] = max(m["date"] for m in rows).isoformat()
        hp = json.load(open("artifacts/hyperparams.json", encoding="utf-8")) if os.path.exists("artifacts/hyperparams.json") else {}
        xi = hp.get("xi", model.XI_DEFAULT)
        shrink = hp.get("shrink", model.PRIOR_SHRINK)
        teams = {m["home"] for m in rows} | {m["away"] for m in rows}
        priors = model.build_priors(matches, div, today, teams, xi=xi, shrink=shrink)
        p = model.fit_division(rows, today, xi=xi, priors=priors)
        params_by_div[div] = p
        print(div, "fitted on", p["n_matches"], "matches, teams", len(p["teams"]), flush=True)

    counts = {}
    cut = today - timedelta(days=365)
    for div in params_by_div:
        rows = [m for m in matches if m["div"] == div]
        teams = {m["home"] for m in rows} | {m["away"] for m in rows}
        counts[div] = {
            t: {
                "total": sum(1 for m in rows if m["home"] == t or m["away"] == t),
                "recent": sum(1 for m in rows if (m["home"] == t or m["away"] == t) and m["date"] >= cut),
            }
            for t in teams
        }

    form, h2h = form_and_h2h(matches)
    recent = {}
    for div in dataio.DIVS:
        rows = [m for m in matches if m["div"] == div]
        rows.sort(key=lambda m: m["date"], reverse=True)
        recent[div] = [
            {"date": m["date"].isoformat(), "home": m["home"], "away": m["away"], "hg": m["hg"], "ag": m["ag"]}
            for m in rows[:12]
        ]

    # ---- Elo as a second signal (variant A) --------------------------------
    # Ratings are walk-forward: a match is predicted from the table as it stood
    # before kick-off, then updated with the result.  The blend weight and the
    # Elo->1X2 map are fitted on the season BEFORE the one being predicted, so
    # the app never uses information from the matches it is scoring.
    import elo as elo_mod
    elo_diff = elo_mod.run_elo(matches)
    # final ratings = replay every match in date order
    ratings = {}
    _r = {}
    for m in sorted(matches, key=lambda r: (r["date"], r["div"])):
        k = (m["div"], m["home"]); k2 = (m["div"], m["away"])
        rh = _r.get(k, elo_mod.START); ra = _r.get(k2, elo_mod.START)
        exp_h = elo_mod.expected_home(rh, ra)
        sh = 1.0 if m["hg"] > m["ag"] else (0.5 if m["hg"] == m["ag"] else 0.0)
        d = elo_mod.K_BASE * elo_mod._gdiff_multiplier(m["hg"] - m["ag"]) * (sh - exp_h)
        _r[k] = rh + d; _r[k2] = ra - d
    for (div, t), v in _r.items():
        ratings.setdefault(div, {})[t] = round(v, 1)
    # Fit the Elo->1X2 map and the blend weight on the previous season's
    # OUT-OF-SAMPLE predictions (artifacts/bt3_preds_<season>.json), so the
    # weight is not fitted on matches the Dixon-Coles model was trained on.
    seasons = sorted({m["season"] for m in matches if m["div"] in params_by_div})
    last = seasons[-2] if len(seasons) > 1 else seasons[-1]
    fit_rows = []
    pred_path = os.path.join("artifacts", "bt3_preds_%s.json" % last)
    if os.path.exists(pred_path):
        for r in json.load(open(pred_path, encoding="utf-8"))["rows"]:
            key = (r["div"], date.fromisoformat(r["date"]), r["home"], r["away"])
            if key not in elo_diff:
                continue
            fit_rows.append({"elo_diff": elo_diff[key], "outcome": r["outcome"], "p_dc": r["p1x2"]})
    if not fit_rows:
        fit_rows = [{"elo_diff": elo_diff[(m["div"], m["date"], m["home"], m["away"])],
                     "outcome": 0 if m["hg"] > m["ag"] else (1 if m["hg"] == m["ag"] else 2),
                     "p_dc": [1/3, 1/3, 1/3]}
                    for m in matches if m["season"] == last and m["div"] in params_by_div]
    a_map, b_map = elo_mod.fit_elo_map(fit_rows)
    for r in fit_rows:
        r["p_elo"] = elo_mod.elo_probs(r["elo_diff"], a_map, b_map)
    blend_w = elo_mod.fit_blend_weight(fit_rows)
    elo_payload = {"a": a_map, "b": b_map, "w": blend_w, "fitted_on": last,
                   "ratings": ratings, "k": elo_mod.K_BASE, "hfa": elo_mod.HFA}
    with open("artifacts/elo.json", "w", encoding="utf-8") as fh:
        json.dump(elo_payload, fh, ensure_ascii=False)
    print("wrote artifacts/elo.json  map a=%.3f b=%.3f  blend w=%.2f  fitted on %s" % (a_map, b_map, blend_w, last))

    payload = {
        "generated_at": today.isoformat(),
        "first_half_share": fh_share,
        "divisions": dataio.DIVS,
        "season_labels": dataio.SEASON_LABEL,
        "params": params_by_div,
        "data_through": data_through,
        "recent_matches": recent,
        "counts": counts,
        "form": form,
        "h2h": h2h,
        "skipped": skipped,
        "total_matches": len(matches),
        "n_teams": sum(len(v["teams"]) for v in params_by_div.values()),
    }
    with open("artifacts/model_params.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    print("wrote artifacts/model_params.json", len(json.dumps(payload)) // 1024, "KB; skipped", skipped)


if __name__ == "__main__":
    main()
