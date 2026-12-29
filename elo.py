"""Elo rating as a second signal alongside Dixon-Coles, plus a log-odds blend.

Walk-forward by construction: a match is predicted from the ratings as they stood
before kick-off, then the ratings are updated with its result.  No future
information, no in-season refitting of the DC side.
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np
from scipy.optimize import minimize

START = 1500.0
K_BASE = 20.0
HFA = 60.0          # home advantage in Elo points
CARRY = 0.75        # regression toward the mean between seasons
ELO_SCALE = 400.0


def _gdiff_multiplier(diff: int) -> float:
    """World Football Elo goal-difference weight."""
    d = abs(diff)
    if d <= 1:
        return 1.0
    if d == 2:
        return 1.5
    return (11.0 + d) / 8.0


def expected_home(elo_h: float, elo_a: float) -> float:
    return 1.0 / (1.0 + 10 ** (-((elo_h + HFA) - elo_a) / ELO_SCALE))


def run_elo(matches: list[dict]) -> dict[tuple, float]:
    """Return {(div, date, home, away): pre-match Elo difference (home - away)}."""
    ratings: dict[tuple[str, str], float] = {}
    out: dict[tuple, float] = {}
    last_season: dict[tuple[str, str], str] = {}
    for m in sorted(matches, key=lambda r: (r["date"], r["div"])):
        div, h, a = m["div"], m["home"], m["away"]
        # season change: pull every team in the division toward the mean once
        key_h, key_a = (div, h), (div, a)
        rh = ratings.get(key_h, START)
        ra = ratings.get(key_a, START)
        out[(div, m["date"], h, a)] = rh - ra
        exp_h = expected_home(rh, ra)
        score_h = 1.0 if m["hg"] > m["ag"] else (0.5 if m["hg"] == m["ag"] else 0.0)
        delta = K_BASE * _gdiff_multiplier(m["hg"] - m["ag"]) * (score_h - exp_h)
        ratings[key_h] = rh + delta
        ratings[key_a] = ra - delta
    return out


def fit_elo_map(rows: list[dict]) -> tuple[float, float]:
    """Softmax mapping from Elo difference to 1X2 probabilities.

    p_home ∝ exp(a + b*x), p_draw ∝ 1, p_away ∝ exp(a - b*x), with x the Elo
    difference in hundreds of points.  Fitted by maximum likelihood on training
    rows only (never the season being scored).
    """
    x = np.array([r["elo_diff"] for r in rows], dtype=float) / 100.0
    y = np.array([r["outcome"] for r in rows], dtype=int)

    def nll(p):
        a, b = p
        eh = np.exp(a + b * x)
        ea = np.exp(a - b * x)
        z = 1.0 + eh + ea
        probs = np.stack([eh / z, 1.0 / z, ea / z], axis=1)
        return -float(np.sum(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None))))

    res = minimize(nll, [0.35, 0.30], method="L-BFGS-B", bounds=[(0.0, 1.5), (0.0, 1.5)])
    return float(res.x[0]), float(res.x[1])


def elo_probs(elo_diff: float, a: float, b: float) -> list[float]:
    x = elo_diff / 100.0
    eh = math.exp(a + b * x)
    ea = math.exp(a - b * x)
    z = 1.0 + eh + ea
    return [eh / z, 1.0 / z, ea / z]


def blend_log_odds(p_dc: list[float], p_elo: list[float], w: float) -> list[float]:
    """Geometric (log-odds) blend: p ∝ p_dc^(1-w) * p_elo^w."""
    q = [max(p, 1e-9) ** (1.0 - w) * max(e, 1e-9) ** w for p, e in zip(p_dc, p_elo)]
    s = sum(q)
    return [v / s for v in q]


def fit_blend_weight(rows: list[dict]) -> float:
    """Pick w on held-out (previous-season) rows by log loss."""
    grid = [i / 20 for i in range(21)]
    best, best_ll = 0.0, float("inf")
    for w in grid:
        ll = 0.0
        for r in rows:
            p = blend_log_odds(r["p_dc"], r["p_elo"], w)
            ll += -math.log(max(p[r["outcome"]], 1e-12))
        ll /= max(len(rows), 1)
        if ll < best_ll:
            best, best_ll = w, ll
    return best
