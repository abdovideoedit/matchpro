"""MatchPro — Dixon-Coles match model on real football data.

Data: football-data.co.uk (historical results + closing odds) and
football-data.co.uk/fixtures.csv (upcoming fixtures, free, no key).
"""
from __future__ import annotations

import csv
import io
import json
import os
import time
from datetime import datetime, date, timedelta, timezone

import requests
from flask import Flask, render_template, jsonify, request, abort

import dataio
import model

app = Flask(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "artifacts", "model_params.json"), encoding="utf-8"))
try:
    BACKTEST = json.load(open(os.path.join(HERE, "artifacts", "backtest.json"), encoding="utf-8"))
except FileNotFoundError:  # pragma: no cover
    BACKTEST = None

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
CACHE_SECONDS = 600
_cache = {"ts": 0.0, "fixtures": [], "error": None, "fetched_at": None}


def _num(v):
    try:
        f = float(v)
        return f if f > 1.0 else None
    except (TypeError, ValueError):
        return None


def fetch_fixtures(force: bool = False) -> dict:
    """Upcoming fixtures from football-data.co.uk (free, no key)."""
    now = time.time()
    if not force and _cache["fixtures"] and now - _cache["ts"] < CACHE_SECONDS:
        return _cache
    fixtures = []
    error = None
    try:
        resp = requests.get(FIXTURES_URL, timeout=20, headers={"User-Agent": "MatchPro/1.0"})
        resp.raise_for_status()
        text = resp.content.decode("utf-8-sig")
        for row in csv.DictReader(io.StringIO(text)):
            div = (row.get("Div") or "").strip()
            if div not in dataio.DIVS:
                continue
            try:
                d = datetime.strptime((row.get("Date") or "").strip(), "%d/%m/%Y").date()
            except ValueError:
                continue
            odds = None
            for pre in ("B365", "Avg", "Max"):
                h, dr, a = _num(row.get(pre + "H")), _num(row.get(pre + "D")), _num(row.get(pre + "A"))
                if h and dr and a:
                    odds = {"h": h, "d": dr, "a": a, "book": {"B365": "Bet365", "Avg": "متوسط السوق", "Max": "أفضل سعر"}[pre]}
                    break
            fixtures.append(
                {
                    "div": div,
                    "div_name": dataio.DIVS[div]["name_ar"],
                    "date": d.isoformat(),
                    "time": (row.get("Time") or "").strip(),
                    "home": (row.get("HomeTeam") or "").strip(),
                    "away": (row.get("AwayTeam") or "").strip(),
                    "odds": odds,
                }
            )
        fixtures.sort(key=lambda f: (f["date"], f["time"]))
    except Exception as exc:  # network or parse failure: report, never invent
        error = f"{type(exc).__name__}: {exc}"
    _cache.update(
        {
            "ts": now,
            "fixtures": fixtures,
            "error": error,
            "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M") + " UTC",
        }
    )
    return _cache


def market_probs(odds):
    if not odds:
        return None
    inv = {k: 1.0 / odds[k] for k in ("h", "d", "a")}
    s = sum(inv.values())
    return {k: v / s for k, v in inv.items()} | {"margin": s - 1.0}


def analyse(home: str, away: str, div: str):
    params = DATA["params"].get(div)
    if not params:
        return None
    res = model.full_analysis(params, home, away, DATA["first_half_share"])
    if res is None:
        return None
    res["div"] = div
    res["div_name"] = dataio.DIVS[div]["name_ar"]
    return res


def pct(x):
    return f"{x * 100:.1f}%"


app.jinja_env.filters["pct"] = pct


@app.route("/")
def index():
    data = fetch_fixtures()
    today = date.today()
    groups = {}
    for f in data["fixtures"]:
        a = analyse(f["home"], f["away"], f["div"])
        if a is None:
            f["unsupported"] = True
        else:
            f["analysis"] = a
            f["market"] = market_probs(f["odds"])
        groups.setdefault(f["div"], []).append(f)

    order = [d for d in ("E0", "E1", "D1", "SP1", "I1", "F1") if d in groups]
    recent = {}
    for div in order:
        if groups.get(div):
            continue
        recent[div] = DATA["recent_matches"].get(div, [])[:10]

    upcoming_total = sum(len(v) for v in groups.values())
    return render_template(
        "index.html",
        groups=groups,
        order=order,
        recent=recent,
        today=today,
        fetched_at=data["fetched_at"],
        error=data["error"],
        upcoming_total=upcoming_total,
        divisions=dataio.DIVS,
        data_through=DATA["data_through"],
        backtest=BACKTEST,
        total_matches=DATA["total_matches"],
        n_teams=sum(len(v["teams"]) for v in DATA["params"].values()),
        nav="matches",
    )


@app.route("/match")
def match():
    home = request.args.get("home", "")
    away = request.args.get("away", "")
    div = request.args.get("div", "")
    if not home or not away or div not in dataio.DIVS:
        abort(404)
    a = analyse(home, away, div)
    if a is None:
        return render_template(
            "unsupported.html", home=home, away=away, div=div, div_name=dataio.DIVS[div]["name_ar"], nav="matches"
        ), 200
    odds = None
    for f in fetch_fixtures()["fixtures"]:
        if f["home"] == home and f["away"] == away and f["div"] == div:
            odds = f
            break
    return render_template(
        "match.html",
        a=a,
        fixture=odds,
        market=market_probs(odds["odds"]) if odds else None,
        date=request.args.get("date", ""),
        nav="matches",
    )


@app.route("/model")
def model_page():
    return render_template("model.html", b=BACKTEST, nav="model", divisions=dataio.DIVS, data_through=DATA["data_through"])


@app.route("/sources")
def sources():
    return render_template(
        "sources.html", nav="sources", divisions=dataio.DIVS, generated=DATA["generated_at"], data_through=DATA["data_through"]
    )


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True, "matches_in_model": DATA["total_matches"]})


@app.route("/api/fixtures")
def api_fixtures():
    data = fetch_fixtures()
    out = []
    for f in data["fixtures"]:
        a = analyse(f["home"], f["away"], f["div"])
        out.append({**{k: f[k] for k in ("div", "date", "time", "home", "away")}, "analysis": a})
    return jsonify({"fetched_at": data["fetched_at"], "error": data["error"], "fixtures": out})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
