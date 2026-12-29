"""Load and normalise football-data.co.uk CSV files."""
from __future__ import annotations

import csv
import glob
import os
from datetime import datetime

DIVS = {
    "E0": {"name_ar": "الدوري الإنجليزي الممتاز", "country_ar": "إنجلترا", "tsdb": 4328},
    "E1": {"name_ar": "دوري البطولة الإنجليزي", "country_ar": "إنجلترا", "tsdb": 4329},
    "D1": {"name_ar": "الدوري الألماني", "country_ar": "ألمانيا", "tsdb": 4331},
    "SP1": {"name_ar": "الدوري الإسباني", "country_ar": "إسبانيا", "tsdb": 4335},
    "I1": {"name_ar": "الدوري الإيطالي", "country_ar": "إيطاليا", "tsdb": 4332},
    "F1": {"name_ar": "الدوري الفرنسي", "country_ar": "فرنسا", "tsdb": 4334},
}

SEASON_LABEL = {
    "2122": "2021/22",
    "2223": "2022/23",
    "2324": "2023/24",
    "2425": "2024/25",
    "2526": "2025/26",
    "2627": "2026/27",
}


def _float(v):
    try:
        f = float(v)
        return f if f > 1.0 else None
    except (TypeError, ValueError):
        return None


def _parse_date(s: str):
    s = s.strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def load_matches(data_dir: str) -> list[dict]:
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
                hthg = row.get("HTHG") or ""
                htag = row.get("HTAG") or ""
                odds1x2 = None
                for pre in ("B365C", "PSC", "AvgC", "B365", "Avg"):
                    h, dr, a = _float(row.get(pre + "H")), _float(row.get(pre + "D")), _float(row.get(pre + "A"))
                    if h and dr and a:
                        odds1x2 = {"h": h, "d": dr, "a": a, "book": pre.replace("C", "")}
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
    out.sort(key=lambda r: (r["date"], r["div"]))
    return out


def first_half_share(matches: list[dict]) -> float:
    """Share of goals scored in the first half (from real HT data)."""
    fh = sh = 0
    for m in matches:
        if m["hthg"] is None or m["htag"] is None:
            continue
        fh += m["hthg"] + m["htag"]
        sh += m["hg"] + m["ag"]
    return (fh / sh) if sh else 0.44
