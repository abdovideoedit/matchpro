"""Load and normalise real football data.

Sources
-------
football-data.co.uk  : historical results + closing odds for E0, E1, D1, SP1, I1, F1
football-data.co.uk/fixtures.csv : upcoming fixtures with market odds
openfootball (GitHub): full season schedules for the big five leagues (dates/teams)
TheSportsDB (free key): Egyptian Premier League fixtures and results
"""
from __future__ import annotations

import csv
import glob
import json
import os
from datetime import date, datetime

import aliases

DIVS = {
    "E0": {"name_ar": "الدوري الإنجليزي الممتاز", "country_ar": "إنجلترا", "flag": "🏴", "order": 1},
    "SP1": {"name_ar": "الدوري الإسباني", "country_ar": "إسبانيا", "flag": "🇪🇸", "order": 2},
    "I1": {"name_ar": "الدوري الإيطالي", "country_ar": "إيطاليا", "flag": "🇮🇹", "order": 3},
    "D1": {"name_ar": "الدوري الألماني", "country_ar": "ألمانيا", "flag": "🇩🇪", "order": 4},
    "F1": {"name_ar": "الدوري الفرنسي", "country_ar": "فرنسا", "flag": "🇫🇷", "order": 5},
    "E1": {"name_ar": "دوري البطولة الإنجليزي", "country_ar": "إنجلترا", "flag": "🏴", "order": 6},
    "EG": {"name_ar": "الدوري المصري الممتاز", "country_ar": "مصر", "flag": "🇪🇬", "order": 0},
    # second divisions: training data only (promoted-team priors), not shown as tabs
    "SP2": {"name_ar": "الدرجة الثانية الإسبانية", "country_ar": "إسبانيا", "flag": "🇪🇸", "order": 91, "hidden": True},
    "I2": {"name_ar": "الدرجة الثانية الإيطالية", "country_ar": "إيطاليا", "flag": "🇮🇹", "order": 92, "hidden": True},
    "D2": {"name_ar": "الدرجة الثانية الألمانية", "country_ar": "ألمانيا", "flag": "🇩🇪", "order": 93, "hidden": True},
    "F2": {"name_ar": "الدرجة الثانية الفرنسية", "country_ar": "فرنسا", "flag": "🇫🇷", "order": 94, "hidden": True},
}

SEASON_LABEL = {
    "2021": "2020/21",
    "2122": "2021/22",
    "2223": "2022/23",
    "2324": "2023/24",
    "2425": "2024/25",
    "2526": "2025/26",
    "2627": "2026/27",
}

OPENFOOTBALL = {"E0": "en.1", "SP1": "es.1", "I1": "it.1", "D1": "de.1", "F1": "fr.1"}


def _float(v):
    try:
        f = float(v)
        return f if f > 1.0 else None
    except (TypeError, ValueError):
        return None


def _parse_date(s: str):
    s = (s or "").strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def load_matches(data_dir: str) -> list[dict]:
    """Historical results with closing odds."""
    out: list[dict] = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*_*.csv"))):
        base = os.path.basename(path)[:-4]
        div, season = base.split("_")
        if div not in DIVS or season not in SEASON_LABEL:
            continue
        with open(path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                d = _parse_date(row.get("Date", ""))
                if d is None:
                    continue
                try:
                    hg = int(row["FTHG"])
                    ag = int(row["FTAG"])
                except (KeyError, ValueError):
                    continue
                hthg, htag = row.get("HTHG") or "", row.get("HTAG") or ""
                odds1x2 = None
                for pre in ("B365C", "PSC", "AvgC", "B365", "Avg"):
                    h, dr, a = _float(row.get(pre + "H")), _float(row.get(pre + "D")), _float(row.get(pre + "A"))
                    if h and dr and a:
                        odds1x2 = {"h": h, "d": dr, "a": a}
                        break
                odds_ou = None
                for op, up in (("B365C>2.5", "B365C<2.5"), ("AvgC>2.5", "AvgC<2.5"), ("B365>2.5", "B365<2.5")):
                    o, u = _float(row.get(op)), _float(row.get(up))
                    if o and u:
                        odds_ou = {"over": o, "under": u}
                        break
                out.append(
                    {
                        "div": div,
                        "season": season,
                        "date": d,
                        "home": row["HomeTeam"].strip(),
                        "away": row["AwayTeam"].strip(),
                        "hg": hg,
                        "ag": ag,
                        "hthg": int(hthg) if hthg.isdigit() else None,
                        "htag": int(htag) if htag.isdigit() else None,
                        "odds_1x2": odds1x2,
                        "odds_ou25": odds_ou,
                    }
                )
    out.extend(load_egypt(os.path.join(data_dir, "egypt_2627.json")))
    out.sort(key=lambda r: (r["date"], r["div"]))
    return out


def load_egypt(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    payload = json.load(open(path, encoding="utf-8"))
    out = []
    for m in payload.get("results", []):
        d = _parse_date(m.get("date"))
        if d is None or m.get("hg") is None:
            continue
        out.append(
            {
                "div": "EG",
                "season": "2627",
                "date": d,
                "home": m["home"],
                "away": m["away"],
                "hg": int(m["hg"]),
                "ag": int(m["ag"]),
                "hthg": None,
                "htag": None,
                "odds_1x2": None,
                "odds_ou25": None,
            }
        )
    return out


def first_half_share(matches: list[dict]) -> float:
    fh = sh = 0
    for m in matches:
        if m["hthg"] is None or m["htag"] is None:
            continue
        fh += m["hthg"] + m["htag"]
        sh += m["hg"] + m["ag"]
    return (fh / sh) if sh else 0.44


def load_openfootball(raw_dir: str, after: date, known_teams: dict) -> list[dict]:
    """Upcoming fixtures (no score yet) from openfootball season files.

    Team names are mapped to the football-data names so they match the fitted
    model; rows with a name that cannot be mapped are dropped, never guessed.
    """
    out = []
    for div, fname in OPENFOOTBALL.items():
        path = os.path.join(raw_dir, f"{fname}.json")
        if not os.path.exists(path):
            continue
        data = json.load(open(path, encoding="utf-8"))
        resolve = aliases.build_resolver(div, known_teams.get(div, set()))
        for m in data.get("matches", []):
            if m.get("score"):
                continue
            d = _parse_date(m.get("date", ""))
            if d is None or d < after:
                continue
            home = resolve(m["team1"])
            away = resolve(m["team2"])
            if not home or not away:
                continue
            out.append(
                {
                    "div": div,
                    "date": d.isoformat(),
                    "time": (m.get("time") or "")[:5],
                    "home": home,
                    "away": away,
                    "source": "openfootball",
                    "odds": None,
                }
            )
    return out


def load_egypt_upcoming(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    payload = json.load(open(path, encoding="utf-8"))
    out = []
    for m in payload.get("upcoming", []):
        d = _parse_date(m.get("date"))
        if d is None:
            continue
        out.append(
            {
                "div": "EG",
                "date": d.isoformat(),
                "time": (m.get("time") or "")[:5],
                "home": m["home"],
                "away": m["away"],
                "source": "thesportsdb",
                "odds": None,
            }
        )
    return out
