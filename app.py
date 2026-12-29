"""MatchPro v2 — Dixon-Coles match model on real football data.

Data: football-data.co.uk (results, closing odds, upcoming fixtures),
openfootball (big-five season schedules), TheSportsDB (Egyptian league sample).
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
try:
    ELO = json.load(open(os.path.join(HERE, "artifacts", "elo.json"), encoding="utf-8"))
except FileNotFoundError:  # pragma: no cover
    ELO = None

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
CACHE_SECONDS = 600
_cache = {"ts": 0.0, "fixtures": [], "error": None, "fetched_at": None, "sources": {}}

LEAGUES = {
    "E0": "الدوري الإنجليزي",
    "SP1": "الدوري الإسباني",
    "I1": "الدوري الإيطالي",
    "D1": "الدوري الألماني",
    "F1": "الدوري الفرنسي",
    "EG": "الدوري المصري",
    "E1": "دوري البطولة الإنجليزي",
}


def _num(v):
    try:
        f = float(v)
        return f if f > 1.0 else None
    except (TypeError, ValueError):
        return None


def _fetch_football_data() -> list[dict]:
    resp = requests.get(FIXTURES_URL, timeout=20, headers={"User-Agent": "MatchPro/2.0"})
    resp.raise_for_status()
    text = resp.content.decode("utf-8-sig")
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        div = (row.get("Div") or "").strip()
        if div not in dataio.DIVS:
            continue
        try:
            d = datetime.strptime((row.get("Date") or "").strip(), "%d/%m/%Y").date()
        except ValueError:
            continue
        odds = None
        for pre, label in (("B365", "Bet365"), ("Avg", "متوسط السوق"), ("Max", "أفضل سعر")):
            h, dr, a = _num(row.get(pre + "H")), _num(row.get(pre + "D")), _num(row.get(pre + "A"))
            if h and dr and a:
                odds = {"h": h, "d": dr, "a": a, "book": label}
                break
        ou = None
        for op, up in (("B365>2.5", "B365<2.5"), ("Avg>2.5", "Avg<2.5")):
            o, u = _num(row.get(op)), _num(row.get(up))
            if o and u:
                ou = {"over": o, "under": u}
                break
        ah = None
        line = row.get("AHh") or row.get("AHCh") or ""
        try:
            line_val = float(line)
        except ValueError:
            line_val = None
        if line_val is not None:
            hh = _num(row.get("B365AHH")) or _num(row.get("AvgAHH"))
            ha = _num(row.get("B365AHA")) or _num(row.get("AvgAHA"))
            if hh and ha:
                ah = {"line": line_val, "home": hh, "away": ha}
        rows.append(
            {
                "div": div,
                "date": d.isoformat(),
                "time": (row.get("Time") or "").strip()[:5],
                "home": (row.get("HomeTeam") or "").strip(),
                "away": (row.get("AwayTeam") or "").strip(),
                "source": "football-data.co.uk",
                "odds": odds,
                "ou25": ou,
                "ah": ah,
            }
        )
    return rows


def fixtures() -> dict:
    now = time.time()
    if _cache["fixtures"] and now - _cache["ts"] < CACHE_SECONDS:
        return _cache
    rows, sources, error = [], {}, None
    try:
        rows = _fetch_football_data()
        sources["football-data.co.uk/fixtures.csv"] = len(rows)
    except Exception as exc:
        error = f"fixtures.csv: {type(exc).__name__}"
    try:
        known = {d: set(p["teams"]) for d, p in DATA["params"].items()}
        of_rows = dataio.load_openfootball(os.path.join(HERE, "data", "raw"), date.today(), known)
        sources["openfootball"] = len(of_rows)
        rows.extend(of_rows)
    except Exception as exc:
        error = (error + " | " if error else "") + f"openfootball: {type(exc).__name__}"
    try:
        eg = dataio.load_egypt_upcoming(os.path.join(HERE, "data", "egypt_2627.json"))
        sources["thesportsdb (Egypt)"] = len(eg)
        rows.extend(eg)
    except Exception as exc:
        error = (error + " | " if error else "") + f"egypt: {type(exc).__name__}"

    # de-duplicate: same division + same pairing within 3 days (football-data wins, it has odds)
    def key(r):
        return (r["div"], frozenset([r["home"], r["away"]]))

    rows.sort(key=lambda r: (r["date"], 0 if r.get("odds") else 1))
    seen, uniq = {}, []
    for r in rows:
        k = key(r)
        d = datetime.fromisoformat(r["date"]).date()
        if k in seen and abs((seen[k] - d).days) <= 3:
            continue
        seen[k] = d
        uniq.append(r)

    uniq.sort(key=lambda r: (r["date"], r["time"]))
    for r in uniq:
        r["id"] = f'{r["div"]}-{r["date"]}-{abs(hash(r["home"] + r["away"])) % 100000}'
    _cache.update(
        {
            "ts": now,
            "fixtures": uniq,
            "error": error,
            "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M") + " UTC",
            "sources": sources,
        }
    )
    return _cache


def implied(odds):
    inv = {k: 1.0 / odds[k] for k in ("h", "d", "a")}
    s = sum(inv.values())
    return {k: v / s for k, v in inv.items()} | {"margin": s - 1.0}


_analysis_cache = {}


def analyse(home: str, away: str, div: str):
    key = (div, home, away)
    if key in _analysis_cache:
        return _analysis_cache[key]
    params = DATA["params"].get(div)
    if not params:
        return None
    res = model.full_analysis(params, home, away, DATA["first_half_share"])
    if res is None:
        return None
    # variant A: blend the Dixon-Coles 1X2 with an Elo-based 1X2, then tilt the
    # expected goals so the whole score matrix follows the blended number.
    if ELO:
        rt = ELO.get("ratings", {}).get(div, {})
        if home in rt and away in rt:
            import elo as elo_mod
            p_elo = elo_mod.elo_probs(rt[home] - rt[away], ELO["a"], ELO["b"])
            p_dc = [res["markets"]["1x2"]["home"], res["markets"]["1x2"]["draw"], res["markets"]["1x2"]["away"]]
            p_bl = elo_mod.blend_log_odds(p_dc, p_elo, ELO["w"])
            lh2, la2 = model.tilt_lambdas(res["lambda_home"], res["lambda_away"], params["rho"], p_bl[0])
            blended = model.full_analysis(params, home, away, DATA["first_half_share"], lambdas=(lh2, la2))
            if blended:
                blended["views"] = {"dc": p_dc, "elo": p_elo, "blend": p_bl,
                                    "elo_ratings": {"home": rt[home], "away": rt[away]}, "w": ELO["w"]}
                res = blended
    res["div"] = div
    res["div_name"] = dataio.DIVS[div]["name_ar"]
    _analysis_cache[key] = res
    return res


def team_form(div, team):
    return DATA["form"].get(div, {}).get(team, [])


def h2h(div, home, away):
    pair = "|".join(sorted([home, away]))
    return DATA["h2h"].get(div, {}).get(pair, [])


def market_rows(analysis, fx):
    """Rows of (key, label, model p, market p, odds, edge) for the detail table."""
    m = analysis["markets"]
    rows = []
    imp = implied(fx["odds"]) if fx.get("odds") else None

    def add(key, label, p, odds=None, mkt=None, group="main"):
        edge = (p * odds - 1.0) if odds else None
        # nm = no market price exists for this market in the free feed: the
        # number is a model estimate only, never an edge.
        rows.append({"key": key, "label": label, "p": p, "market": mkt, "odds": odds,
                     "edge": edge, "group": group, "nm": mkt is None and odds is None})

    o = fx.get("odds")
    add("1", f"فوز {fx['home']}", m["1x2"]["home"], o["h"] if o else None, imp["h"] if imp else None)
    add("X", "تعادل", m["1x2"]["draw"], o["d"] if o else None, imp["d"] if imp else None)
    add("2", f"فوز {fx['away']}", m["1x2"]["away"], o["a"] if o else None, imp["a"] if imp else None)
    add("1X", f"{fx['home']} أو تعادل", m["dc"]["1X"])
    add("12", "مفيش تعادل", m["dc"]["12"])
    add("X2", f"{fx['away']} أو تعادل", m["dc"]["X2"])
    add("BTTS_Y", "الفريقين يسجلوا: نعم", m["btts"]["yes"], group="goals")
    add("BTTS_N", "الفريقين يسجلوا: لا", m["btts"]["no"], group="goals")
    ou = fx.get("ou25")
    imp_ou = None
    if ou:
        inv_o, inv_u = 1.0 / ou["over"], 1.0 / ou["under"]
        imp_ou = {"over": inv_o / (inv_o + inv_u), "under": inv_u / (inv_o + inv_u)}
    add("O1.5", "أكثر من 1.5", m["ou"]["1.5"]["over"], group="goals")
    add("U1.5", "أقل من 1.5", m["ou"]["1.5"]["under"], group="goals")
    add("O2.5", "أكثر من 2.5", m["ou"]["2.5"]["over"], ou["over"] if ou else None, imp_ou["over"] if imp_ou else None, group="goals")
    add("U2.5", "أقل من 2.5", m["ou"]["2.5"]["under"], ou["under"] if ou else None, imp_ou["under"] if imp_ou else None, group="goals")
    add("O3.5", "أكثر من 3.5", m["ou"]["3.5"]["over"], group="goals")
    add("U3.5", "أقل من 3.5", m["ou"]["3.5"]["under"], group="goals")
    ah = fx.get("ah")
    for line, v in m["ah"].items():
        odds_h = odds_a = None
        if ah and abs(float(line) - ah["line"]) < 0.01:
            odds_h, odds_a = ah["home"], ah["away"]
        add(f"AH{line}", f"إعاقة {fx['home']} {line}", v["win"], odds_h, group="ah")
        add(f"AH{line}_away", f"إعاقة {fx['away']} {float(line) * -1:+g}", v["lose"], odds_a, group="ah")
    add("DNB_H", f"{fx['home']} بدون تعادل (فلوسك ترجع لو تعادل)", m["dnb"]["home"] or 0.0, group="dnb")
    add("DNB_A", f"{fx['away']} بدون تعادل (فلوسك ترجع لو تعادل)", m["dnb"]["away"] or 0.0, group="dnb")
    add("O4.5", "أكثر من 4.5", m["ou"]["4.5"]["over"], group="goals")
    add("U4.5", "أقل من 4.5", m["ou"]["4.5"]["under"], group="goals")
    for side, tname in (("home", fx["home"]), ("away", fx["away"])):
        for line in ("0.5", "1.5", "2.5"):
            add(f"TT_{side}_{line}", f"{tname} يسجل أكثر من {line}", m["tt"][side][line], group="teams")
    add("CS_H", f"{fx['home']} يحافظ على نظافة شباكه", m["cs_team"]["home"], group="teams")
    add("CS_A", f"{fx['away']} يحافظ على نظافة شباكه", m["cs_team"]["away"], group="teams")
    for cs in m["cs"]:
        add(f"CS{cs['score']}", f"نتيجة {cs['score']}", cs["p"], group="cs")
    for key, label in (("H", f"الشوط الأول: {fx['home']}"), ("D", "الشوط الأول: تعادل"), ("A", f"الشوط الأول: {fx['away']}")):
        p = sum(v for k, v in analysis["htft"].items() if k.startswith(key))
        add(f"HT_{key}", label, p, group="ht")
    htft_names = {"H": fx["home"], "D": "تعادل", "A": fx["away"]}
    for k, p in analysis["htft"].items():
        ht, ft = k.split("/")
        add(f"HTFT_{k.replace('/', '_')}", f"الشوط الأول {htft_names[ht]} / نهاية {htft_names[ft]}", p, group="htft")
    return rows


def decorate(fx):
    a = analyse(fx["home"], fx["away"], fx["div"])
    fx["analysis"] = a
    fx["market"] = implied(fx["odds"]) if fx.get("odds") else None
    fx["rows"] = market_rows(a, fx) if a else []
    fx["best_edge"] = max((r for r in fx["rows"] if r["edge"] is not None), key=lambda r: r["edge"], default=None)
    fx["form_home"] = team_form(fx["div"], fx["home"])
    fx["form_away"] = team_form(fx["div"], fx["away"])
    return fx


@app.route("/")
def index():
    data = fixtures()
    lg = request.args.get("lg", "ALL")
    today = date.today()
    horizon = today + timedelta(days=7)

    by_league = {}
    for fx in data["fixtures"]:
        by_league.setdefault(fx["div"], []).append(fx)

    in_window = [f for f in data["fixtures"] if date.fromisoformat(f["date"]) <= horizon]
    leagues = [
        {"key": k, "name": LEAGUES.get(k, k), "count": len([f for f in in_window if f["div"] == k])}
        for k in ("E0", "SP1", "I1", "D1", "F1", "EG", "E1")
        if by_league.get(k) and not dataio.DIVS.get(k, {}).get("hidden")
    ]

    pool = data["fixtures"] if lg == "ALL" else by_league.get(lg, [])
    shown = [f for f in pool if date.fromisoformat(f["date"]) <= horizon]
    if not shown:
        shown = pool[:8]
    shown = shown[:80]
    on_break = bool(shown) and date.fromisoformat(shown[0]["date"]) > horizon

    for fx in shown:
        decorate(fx)

    days = {}
    for fx in shown:
        days.setdefault(fx["date"], []).append(fx)
    day_list = [
        {"date": d, "label": day_label(d, today.isoformat()), "fixtures": days[d]}
        for d in sorted(days)
    ]
    return render_template(
        "index.html",
        days=day_list,
        leagues=leagues,
        active=lg,
        fetched_at=data["fetched_at"],
        error=data["error"],
        sources=data["sources"],
        total=len(in_window),
        shown=len(shown),
        on_break=on_break,
        backtest=BACKTEST,
        nav="matches",
        today=today.isoformat(),
    )


def day_label(d: str, today: str) -> str:
    if d == today:
        return "النهاردة"
    td = date.today()
    if d == (td + timedelta(days=1)).isoformat():
        return "بكرة"
    dt = date.fromisoformat(d)
    days = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]
    return f"{days[dt.weekday()]} {dt.strftime('%d/%m')}"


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
            "unsupported.html", home=home, away=away, div=div,
            div_name=dataio.DIVS[div]["name_ar"], nav="matches",
        ), 200
    fx = next((f for f in fixtures()["fixtures"] if f["home"] == home and f["away"] == away and f["div"] == div), None)
    if fx:
        decorate(fx)
    else:
        fx = {"home": home, "away": away, "div": div, "date": request.args.get("date", ""), "time": "",
              "odds": None, "ou25": None, "ah": None, "market": None}
        fx["rows"] = market_rows(a, fx)
    counts = DATA.get("counts", {}).get(div, {})
    thin = []
    for team in (home, away):
        c = counts.get(team, {})
        if c.get("recent", 99) < 20:
            thin.append({"team": team, "n": c.get("recent", 0), "total": c.get("total", 0)})
    big_edges = sorted([r for r in fx["rows"] if r["edge"] is not None and abs(r["edge"]) > 0.25],
                       key=lambda r: -abs(r["edge"]))[:3]
    base_url = request.url_root.rstrip("/")
    share = {
        "title": f"{home} ضد {away} — احتمالات الموديل",
        "text": (
            f"{home} ضد {away} ({a['div_name']}): "
            f"{a['markets']['1x2']['home'] * 100:.1f}% / {a['markets']['1x2']['draw'] * 100:.1f}% / "
            f"{a['markets']['1x2']['away'] * 100:.1f}% — أكثر من 2.5: {a['markets']['ou']['2.5']['over'] * 100:.1f}%، "
            f"يسجلوا: {a['markets']['btts']['yes'] * 100:.1f}%. احتمالات إحصائية مش ضمان."
        ),
        "url": f"{base_url}/match?home={home}&away={away}&div={div}",
        "card": f"{base_url}/card.svg?home={home}&away={away}&div={div}",
    }
    return render_template(
        "match.html",
        a=a,
        fx=fx,
        share=share,
        thin=thin,
        big_edges=big_edges,
        form_home=team_form(div, home),
        form_away=team_form(div, away),
        h2h=h2h(div, home, away),
        nav="matches",
    )


@app.route("/builder")
def builder():
    data = fixtures()
    horizon = date.today() + timedelta(days=10)
    fixtures_list = []
    for fx in [f for f in data["fixtures"] if date.fromisoformat(f["date"]) <= horizon][:60]:
        decorate(fx)
        legs = [r for r in fx["rows"] if r["odds"] and r["edge"] is not None and not r["key"].startswith("AH")]
        if not legs:
            continue
        fixtures_list.append(
            {
                "id": fx["id"],
                "div": fx["div"],
                "league": LEAGUES.get(fx["div"], fx["div"]),
                "date": fx["date"],
                "time": fx["time"],
                "home": fx["home"],
                "away": fx["away"],
                "legs": [
                    {"key": r["key"], "label": r["label"], "p": r["p"], "market": r["market"], "odds": r["odds"], "edge": r["edge"]}
                    for r in legs
                ],
            }
        )
    return render_template("builder.html", fixtures=fixtures_list, nav="builder", backtest=BACKTEST)


@app.route("/model")
def model_page():
    return render_template("model.html", b=BACKTEST, nav="model", divisions=dataio.DIVS, data_through=DATA["data_through"])


@app.route("/sources")
def sources():
    return render_template(
        "sources.html", nav="sources", divisions=dataio.DIVS, generated=DATA["generated_at"],
        data_through=DATA["data_through"], total=DATA["total_matches"], skipped=DATA["skipped"],
        thin_teams={d: sorted([t for t, c in teams.items() if c["recent"] < 20]) for d, teams in DATA.get("counts", {}).items()},
        sources=fixtures()["sources"], error=fixtures()["error"],
    )



MARKET_CATALOGUE = [
    {"name": "نتيجة الماتش (1X2)", "rows": [
        {"name": "فوز صاحب الأرض / تعادل / فوز الضيف", "state": "market", "note": "بنحسبه من مصفوفة النتائج، ومقارن بأسعار الإغلاق."},
        {"name": "الفرصة المزدوجة (1X / 12 / X2)", "state": "model", "note": "مجموع احتمالين من نفس المصفوفة."},
        {"name": "بدون تعادل (Draw No Bet)", "state": "model", "note": "الاحتمالات معاد حسابها بعد شيل التعادل، والفلوس بترجع لو تعادل."},
    ]},
    {"name": "الأهداف", "rows": [
        {"name": "أكثر/أقل من 0.5 و1.5 و3.5 و4.5", "state": "model", "note": "من توزيع مجموع الأهداف في المصفوفة."},
        {"name": "أكثر/أقل من 2.5", "state": "market", "note": "السوق الوحيد في الأهداف اللي عندنا له سعر مجاني."},
        {"name": "أهداف كل فريق (فوق 0.5 / 1.5 / 2.5)", "state": "model", "note": "من الهوامش الجنبية للمصفوفة."},
        {"name": "الفريقين يسجلوا (BTTS)", "state": "model", "note": "احتمال إن الفريقين أكتر من صفر."},
        {"name": "نظافة الشباك لكل فريق", "state": "model", "note": "احتمال إن الفريق التاني ما يسجلش."},
    ]},
    {"name": "الإعاقة الآسيوية", "rows": [
        {"name": "خط واحد (زي -0.75)", "state": "market", "note": "الخط اللي بيجي في ملفات football-data المجانية."},
        {"name": "13 خط من -3 لـ +3", "state": "model", "note": "بنحسب كل الخطوط من المصفوفة، بس مفيش سعر يتقارن بيه غير للخط الأول."},
        {"name": "الإعاقة الأوروبية (نتيجة بعد تعديل)", "state": "model", "note": "مشتقة من نفس المصفوفة."},
    ]},
    {"name": "النتيجة والشوط الأول", "rows": [
        {"name": "النتيجة الصحيحة (أعلى 12 نتيجة)", "state": "model", "note": "احتمال كل خلية في المصفوفة."},
        {"name": "الشوط الأول 1X2", "state": "model", "note": "تقدير تقريبي بنص المعدل التهديفي لكل شوط."},
        {"name": "الشوط الأول / نهاية الماتش (9 تركيبات)", "state": "model", "note": "تقدير تقريبي — بيفترض استقلال الشوطين، وده مش دقيق 100%."},
    ]},
    {"name": "أسواق محتاجة بيانات مدفوعة", "rows": [
        {"name": "الكروت والإنذارات", "state": "paid", "note": "محتاج إحصائيات حكام ولاعبين."},
        {"name": "الركنيات", "state": "paid", "note": "محتاج إحصائيات ركنيات تاريخية لكل فريق."},
        {"name": "أي وقت تسجيل / هاتف أول", "state": "paid", "note": "محتاج توقيت الأهداف، مش متاح في البيانات المجانية."},
        {"name": "إحصائيات لاعبين (تسجيل، صناعة، بطاقات)", "state": "paid", "note": "محتاج بيانات لاعبين وتشكيل."},
        {"name": "الهداف / أفضل لاعب", "state": "paid", "note": "محتاج بيانات لاعبين."},
        {"name": "الترقية والهبوط والفائز بالدوري", "state": "paid", "note": "محتاج محاكاة موسم كامل بأسعار من كل الكتاب."},
        {"name": "أسعار من كل الكتاب ومقارنة الأسعار", "state": "paid", "note": "محتاج اشتراك في مزوّد أسعار."},
    ]},
]


@app.route("/markets")
def markets_page():
    return render_template("markets.html", nav="markets", catalogue=MARKET_CATALOGUE)


@app.route("/pricing")
def pricing():
    return render_template("pricing.html", nav="pricing")


def _card_data(home, away, div):
    a = analyse(home, away, div)
    if not a:
        return None
    fx = next((f for f in fixtures()["fixtures"] if f["home"] == home and f["away"] == away and f["div"] == div), None)
    return a, fx


def _bar(y, label, p, color, odds):
    w = max(2, round(300 * p))
    o_txt = (
        f'<text x="318" y="{y + 20}" fill="#93a3bd" font-size="15" text-anchor="end" direction="ltr">{odds:.2f}</text>'
        if odds
        else ""
    )
    return (
        f'<text x="612" y="{y + 4}" fill="#e8eef8" font-size="16" text-anchor="end">{label}</text>'
        f'<rect x="330" y="{y + 12}" width="300" height="18" rx="9" fill="#1b2846"/>'
        f'<rect x="{630 - w}" y="{y + 12}" width="{w}" height="18" rx="9" fill="{color}"/>'
        f'<text x="624" y="{y + 26}" fill="#0b1220" font-size="12" font-weight="bold" text-anchor="end">{p * 100:.0f}%</text>'
        + o_txt
    )


@app.route("/card.svg")
def card_svg():
    home, away, div = request.args.get("home", ""), request.args.get("away", ""), request.args.get("div", "")
    got = _card_data(home, away, div)
    if not got:
        abort(404)
    a, fx = got
    m = a["markets"]["1x2"]
    odds = (fx or {}).get("odds") or {}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360" viewBox="0 0 640 360" font-family="Segoe UI, Tahoma, Arial, sans-serif">',
        '<rect width="640" height="360" fill="#0b1220"/>',
        '<rect x="12" y="12" width="616" height="336" rx="18" fill="#16203a" stroke="#26334f"/>',
        '<text x="612" y="48" fill="#38bdf8" font-size="15" text-anchor="end">MatchPro</text>',
        f'<text x="612" y="88" fill="#e8eef8" font-size="22" font-weight="bold" text-anchor="end">{home} - {away}</text>',
        f'<text x="612" y="114" fill="#93a3bd" font-size="14" text-anchor="end">{a["div_name"]} · {(fx or {}).get("date", "")}</text>',
        f'<text x="612" y="142" fill="#93a3bd" font-size="13" text-anchor="end">الأهداف المتوقعة: {a["lambda_home"]:.2f} - {a["lambda_away"]:.2f}</text>',
        _bar(168, f"فوز {home}", m["home"], "#34d399", odds.get("h")),
        _bar(214, "تعادل", m["draw"], "#fbbf24", odds.get("d")),
        _bar(260, f"فوز {away}", m["away"], "#38bdf8", odds.get("a")),
        '<text x="612" y="320" fill="#93a3bd" font-size="12" text-anchor="end">احتمالات موديل إحصائي — مش ضمان. الموديل خسر في الاختبار التاريخي.</text>',
        '<text x="612" y="342" fill="#38bdf8" font-size="12" text-anchor="end">matchpro-y59a.onrender.com</text>',
        "</svg>",
    ]
    return app.response_class("".join(parts), mimetype="image/svg+xml")


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True, "matches_in_model": DATA["total_matches"], "fixtures": len(fixtures()["fixtures"])})


@app.route("/api/fixtures")
def api_fixtures():
    data = fixtures()
    out = []
    for fx in data["fixtures"]:
        decorate(fx)
        out.append(
            {
                "id": fx["id"], "div": fx["div"], "date": fx["date"], "time": fx["time"],
                "home": fx["home"], "away": fx["away"],
                "model": fx["analysis"]["markets"]["1x2"] if fx["analysis"] else None,
                "market": fx["market"],
            }
        )
    return jsonify({"fetched_at": data["fetched_at"], "error": data["error"], "fixtures": out})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
