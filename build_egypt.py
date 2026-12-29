"""Fetch Egyptian Premier League 2026/27 results + upcoming fixtures (TheSportsDB free key)."""
from __future__ import annotations

import json
import time

import requests

BASE = "https://www.thesportsdb.com/api/v1/json/123"
LEAGUE = 4829
SEASON = "2026-2027"


def get(url, tries=3):
    for i in range(tries):
        r = requests.get(url, timeout=25, headers={"User-Agent": "MatchPro/2.0"})
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError:
                return {}
        time.sleep(8 + 6 * i)
    return {}


def main():
    import os
    path = "data/egypt_2627.json"
    prev = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    matches = [m for m in prev.get("results", []) if m.get("hg") is not None]
    upcoming = list(prev.get("upcoming", []))
    done_rounds = {m.get("round") for m in matches}
    for rnd in range(1, 15):
        if rnd in done_rounds:
            continue
        data = get(f"{BASE}/eventsround.php?id={LEAGUE}&r={rnd}&s={SEASON}")
        evs = data.get("events") or []
        if not evs:
            break
        for e in evs:
            rec = {
                "date": e.get("dateEvent"),
                "time": e.get("strTime"),
                "home": e.get("strHomeTeam"),
                "away": e.get("strAwayTeam"),
                "hg": e.get("intHomeScore"),
                "ag": e.get("intAwayScore"),
                "round": rnd,
            }
            if rec["hg"] is not None and rec["ag"] is not None:
                matches.append(rec)
            else:
                upcoming.append(rec)
        print("round", rnd, "events", len(evs), "played so far", len(matches), flush=True)
        json.dump({"league": "Egyptian Premier League", "season": SEASON, "results": matches, "upcoming": upcoming},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        time.sleep(2.2)

    for ep in ("eventsnextleague.php?id=4829", "eventsseason.php?id=4829&s=2026-2027"):
        data = get(f"{BASE}/{ep}")
        for e in data.get("events") or []:
            if e.get("intHomeScore") is None:
                upcoming.append(
                    {
                        "date": e.get("dateEvent"),
                        "time": e.get("strTime"),
                        "home": e.get("strHomeTeam"),
                        "away": e.get("strAwayTeam"),
                        "hg": None,
                        "ag": None,
                        "round": e.get("intRound"),
                    }
                )

    seen, uniq = set(), []
    for u in upcoming:
        k = (u["home"], u["away"], u["date"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(u)

    payload = {
        "league": "Egyptian Premier League",
        "season": SEASON,
        "source": "thesportsdb.com (free test key 123, 10 events per round)",
        "results": matches,
        "upcoming": uniq,
    }
    json.dump(payload, open("data/egypt_2627.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("results", len(matches), "upcoming", len(uniq))


if __name__ == "__main__":
    main()
