"""Build the artifacts the web app serves: fitted parameters + recent results."""
from __future__ import annotations

import json
from datetime import date

import dataio
import model


def main():
    matches = dataio.load_matches("data")
    fh_share = dataio.first_half_share(matches)
    today = date.today()

    params_by_div = {}
    data_through = {}
    for div in dataio.DIVS:
        rows = [m for m in matches if m["div"] == div]
        if not rows:
            continue
        data_through[div] = max(m["date"] for m in rows).isoformat()
        p = model.fit_division(rows, today)
        params_by_div[div] = p
        print(div, "fitted on", p["n_matches"], "matches, converged:", p["converged"])

    recent = {}
    for div in dataio.DIVS:
        rows = [m for m in matches if m["div"] == div]
        rows.sort(key=lambda m: m["date"], reverse=True)
        recent[div] = [
            {
                "date": m["date"].isoformat(),
                "home": m["home"],
                "away": m["away"],
                "hg": m["hg"],
                "ag": m["ag"],
            }
            for m in rows[:24]
        ]

    payload = {
        "generated_at": today.isoformat(),
        "first_half_share": fh_share,
        "divisions": dataio.DIVS,
        "season_labels": dataio.SEASON_LABEL,
        "params": params_by_div,
        "data_through": data_through,
        "recent_matches": recent,
        "total_matches": len(matches),
    }
    with open("artifacts/model_params.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    print("wrote artifacts/model_params.json", len(json.dumps(payload)) // 1024, "KB")


if __name__ == "__main__":
    main()
