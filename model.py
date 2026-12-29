"""Dixon-Coles / bivariate Poisson model with time decay.

Fitted per division by maximum likelihood.  Produces a full score matrix
(0..8 goals each side) from which every market is derived.

No invented numbers: every probability comes from the fitted parameters,
every parameter comes from real historical results.
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

MAXG = 8  # score matrix 0..8 for each side
XI_DEFAULT = 0.0025  # time decay per day (half-life ~ 277 days)
RIDGE_DEFAULT = 2.0  # shrinkage on team ratings: stabilises small samples (newly promoted sides)


def _tau_matrix_correction(lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
    """Dixon-Coles low-score dependence factor for each match."""
    t = np.ones_like(lh, dtype=float)
    m00 = (lh >= 0) & (la >= 0)  # placeholder, real masks below
    return t


SECOND_DIV = {"E0": "E1", "SP1": "SP2", "I1": "I2", "D1": "D2", "F1": "F2"}
PRIOR_WEIGHT = 10.0
PRIOR_SHRINK = 0.6
MIN_TOP_MATCHES = 20


def build_priors(all_matches, div, ref_date, teams_needed, xi=XI_DEFAULT, shrink=PRIOR_SHRINK):
    """Priors for teams with little top-division history, from the division below.

    A promoted side has no top-flight record, so its rating used to start at the
    league average and drift on a handful of results.  Here its rating from the
    division below (relative to that division's average) is carried over,
    shrunk toward the top-division average by `shrink`.
    """
    second = SECOND_DIV.get(div)
    if not second:
        return {}
    top = [m for m in all_matches if m["div"] == div and m["date"] < ref_date]
    counts: dict[str, int] = {}
    for m in top:
        counts[m["home"]] = counts.get(m["home"], 0) + 1
        counts[m["away"]] = counts.get(m["away"], 0) + 1
    low = [m for m in all_matches if m["div"] == second and m["date"] < ref_date]
    if len(low) < 200:
        return {}
    p2 = fit_division(low, ref_date, xi=xi)
    att2, def2 = p2["attack"], p2["defence"]
    mean_att = sum(att2.values()) / len(att2)
    mean_def = sum(def2.values()) / len(def2)
    priors = {}
    for t in teams_needed:
        if counts.get(t, 0) >= MIN_TOP_MATCHES or t not in att2:
            continue
        priors[t] = (shrink * (att2[t] - mean_att), shrink * (def2[t] - mean_def))
    return priors


def fit_division(
    rows: list[dict],
    ref_date: date,
    xi: float = XI_DEFAULT,
    maxiter: int = 500,
    ridge: float = RIDGE_DEFAULT,
    priors: dict | None = None,
    prior_weight: float = PRIOR_WEIGHT,
    extra_teams=None,
    shrink_games: float = 0.0,
) -> dict:
    """Fit attack/defence/home-advantage/rho for one division.

    rows: [{'date': date, 'home': str, 'away': str, 'hg': int, 'ag': int}, ...]
    ref_date: weights decay back from this date; only rows before it are used.
    """
    rows = [r for r in rows if r["date"] < ref_date]
    teams = sorted({r["home"] for r in rows} | {r["away"] for r in rows} | set(extra_teams or ()))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    hi = np.array([idx[r["home"]] for r in rows])
    ai = np.array([idx[r["away"]] for r in rows])
    hg = np.array([r["hg"] for r in rows], dtype=float)
    ag = np.array([r["ag"] for r in rows], dtype=float)
    days = np.array([(ref_date - r["date"]).days for r in rows], dtype=float)
    w = np.exp(-xi * days)

    # Effective (time-weighted) games per team.  A side with a dozen top-flight
    # matches gets a much stronger pull toward the league average than one with
    # several seasons behind it, which is what stops a promoted team's rating
    # running away on a short good run.
    eff = np.zeros(n)
    np.add.at(eff, hi, w)
    np.add.at(eff, ai, w)
    team_w = 1.0 + (shrink_games / np.maximum(eff, 1e-6)) if shrink_games > 0 else np.ones(n)

    def unpack(p):
        att = np.empty(n)
        att[:-1] = p[: n - 1]
        att[-1] = -att[:-1].sum()  # sum(att)=0 removes the joint-shift degeneracy
        dfn = p[n - 1 : 2 * n - 1]
        home = p[2 * n - 1]
        rho = p[2 * n]
        return att, dfn, home, rho

    def neg_ll(p):
        att, dfn, home, rho = unpack(p)
        lh = np.exp(att[hi] - dfn[ai] + home)
        la = np.exp(att[ai] - dfn[hi])
        # Poisson log-likelihood
        ll = hg * np.log(lh) - lh - np.array([math.lgamma(v + 1) for v in hg])
        ll += ag * np.log(la) - la - np.array([math.lgamma(v + 1) for v in ag])
        # Dixon-Coles tau correction for 0-0, 0-1, 1-0, 1-1
        tau = np.ones_like(lh)
        m00 = (hg == 0) & (ag == 0)
        m01 = (hg == 0) & (ag == 1)
        m10 = (hg == 1) & (ag == 0)
        m11 = (hg == 1) & (ag == 1)
        tau[m00] = 1.0 - lh[m00] * la[m00] * rho
        tau[m01] = 1.0 + lh[m01] * rho
        tau[m10] = 1.0 + la[m10] * rho
        tau[m11] = 1.0 - rho
        tau = np.clip(tau, 1e-10, None)
        ll += np.log(tau)
        # ridge penalty: teams with few matches get pulled toward the league average
        pen = ridge * float(np.sum(team_w * att ** 2) + np.sum(team_w * dfn ** 2))
        # promoted-team prior: pull a team's rating toward its lower-division rating
        if priors:
            for t, (a0, d0) in priors.items():
                k = idx.get(t)
                if k is None:
                    continue
                pen += prior_weight * ((att[k] - a0) ** 2 + (dfn[k] - d0) ** 2)
        return -float(np.sum(w * ll)) + pen

    p0 = np.zeros(2 * n + 1)
    p0[2 * n - 1] = 0.25  # home advantage
    p0[2 * n] = -0.05  # rho
    bounds = [(-3, 3)] * (2 * n - 1) + [(0.0, 1.5), (-0.35, 0.35)]

    res = minimize(
        neg_ll,
        p0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": maxiter, "maxfun": 200000, "ftol": 1e-10},
    )
    att, dfn, home, rho = unpack(res.x)

    return {
        "teams": teams,
        "attack": {t: float(att[i]) for i, t in enumerate(teams)},
        "defence": {t: float(dfn[i]) for i, t in enumerate(teams)},
        "home_adv": float(home),
        "rho": float(rho),
        "n_matches": len(rows),
        "converged": bool(res.success),
        "neg_ll": float(res.fun),
        "ref_date": ref_date.isoformat(),
        "xi": xi,
        "ridge": ridge,
        "shrink_games": shrink_games,
        "priors": {t: list(v) for t, v in (priors or {}).items()},
    }


def expected_goals(params: dict, home: str, away: str) -> tuple[float, float] | None:
    """Return (lambda_home, lambda_away) or None if a team is unknown."""
    a = params["attack"]
    d = params["defence"]
    if home not in a or away not in a:
        return None
    lh = math.exp(a[home] - d[away] + params["home_adv"])
    la = math.exp(a[away] - d[home])
    return lh, la


def score_matrix(lh: float, la: float, rho: float, maxg: int = MAXG) -> np.ndarray:
    goals = np.arange(maxg + 1)
    m = np.outer(poisson.pmf(goals, lh), poisson.pmf(goals, la))
    m[0, 0] *= max(1e-10, 1.0 - lh * la * rho)
    m[0, 1] *= max(1e-10, 1.0 + lh * rho)
    m[1, 0] *= max(1e-10, 1.0 + la * rho)
    m[1, 1] *= max(1e-10, 1.0 - rho)
    m = np.clip(m, 0, None)
    return m / m.sum()


def markets(m: np.ndarray) -> dict:
    """All markets derived from the score matrix."""
    n = m.shape[0]
    h = np.arange(n)
    total = h[:, None] + h[None, :]
    diff = h[:, None] - h[None, :]

    out: dict = {}
    out["1x2"] = {
        "home": float(np.tril(m, -1).sum()),
        "draw": float(np.trace(m)),
        "away": float(np.triu(m, 1).sum()),
    }
    out["dc"] = {
        "1X": out["1x2"]["home"] + out["1x2"]["draw"],
        "12": out["1x2"]["home"] + out["1x2"]["away"],
        "X2": out["1x2"]["draw"] + out["1x2"]["away"],
    }
    ou = {}
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        over = float(m[total > line].sum())
        ou[str(line)] = {"over": over, "under": 1.0 - over}
    out["ou"] = ou
    # team totals: rows are home goals, columns away goals
    row_marg = m.sum(axis=1)
    col_marg = m.sum(axis=0)
    tt = {"home": {}, "away": {}}
    for line in (0.5, 1.5, 2.5):
        tt["home"][str(line)] = float(row_marg[h > line].sum())
        tt["away"][str(line)] = float(col_marg[h > line].sum())
    out["tt"] = tt
    # draw no bet (stake returned on a draw, so probabilities renormalise on the non-draw mass)
    nd = out["1x2"]["home"] + out["1x2"]["away"]
    out["dnb"] = {
        "home": out["1x2"]["home"] / nd if nd > 0 else None,
        "away": out["1x2"]["away"] / nd if nd > 0 else None,
    }
    # clean sheet
    out["cs_team"] = {
        "home": float(col_marg[0]),   # away scores 0 -> home keeps a clean sheet
        "away": float(row_marg[0]),
    }

    btts_yes = float(m[(h[:, None] > 0) & (h[None, :] > 0)].sum())
    out["btts"] = {"yes": btts_yes, "no": 1.0 - btts_yes}

    flat = [(int(i), int(j), float(m[i, j])) for i in range(n) for j in range(n)]
    flat.sort(key=lambda x: -x[2])
    out["cs"] = [{"score": f"{i}-{j}", "p": p} for i, j, p in flat[:12]]

    # line = handicap given to the home team (-2 means the home side starts two
    # goals down).  The home bet wins when diff + line > 0.
    ah = {}
    for line in (-3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3):
        win = float(m[diff > -line].sum())
        push = float(m[diff == -line].sum()) if float(line).is_integer() else 0.0
        lose = max(0.0, 1.0 - win - push)
        fair = (1.0 + lose / win) if win > 0 else None
        ah[f"{line:+g}"] = {"win": win, "push": push, "lose": lose, "fair_odds": fair}
    out["ah"] = ah
    return out


def htft(m: np.ndarray, lh: float, la: float, first_half_share: float) -> dict:
    """HT/FT probabilities from a two-independent-halves approximation.

    HT goals ~ Poisson(lh * share), second half ~ Poisson(lh * (1-share)),
    independently for each side.  Approximate by construction: only
    proportional scoring rates per half are modelled, not the real dependence
    between the half-time score and the second half.
    """
    maxg = m.shape[0] - 1
    goals = np.arange(maxg + 1)
    sh = first_half_share
    p_h1 = poisson.pmf(goals, lh * sh)
    p_a1 = poisson.pmf(goals, la * sh)
    p_h2 = poisson.pmf(goals, lh * (1 - sh))
    p_a2 = poisson.pmf(goals, la * (1 - sh))
    ht = np.outer(p_h1, p_a1)
    ht = ht / ht.sum()
    sh2 = np.outer(p_h2, p_a2)
    sh2 = sh2 / sh2.sum()

    # distribution of the second-half goal difference
    diffs = goals[:, None] - goals[None, :]
    mass_by_diff = {d: float(sh2[diffs == d].sum()) for d in range(-maxg, maxg + 1)}

    labels = {-1: "A", 0: "D", 1: "H"}
    probs: dict[str, float] = {}
    for i in range(maxg + 1):
        for j in range(maxg + 1):
            pht = float(ht[i, j])
            if pht < 1e-12:
                continue
            d0 = i - j
            p_ft = {
                "H": sum(v for d, v in mass_by_diff.items() if d > -d0),
                "D": mass_by_diff.get(0, 0.0),
                "A": sum(v for d, v in mass_by_diff.items() if d < -d0),
            }
            st = 1 if d0 > 0 else (0 if d0 == 0 else -1)
            for ft_state, p in p_ft.items():
                key = labels[st] + "/" + ft_state
                probs[key] = probs.get(key, 0.0) + pht * p
    total = sum(probs.values())
    return {k: v / total for k, v in sorted(probs.items(), key=lambda x: -x[1])}


def tilt_lambdas(lh: float, la: float, rho: float, target_home: float) -> tuple[float, float]:
    """Tilt (lh, la) — keeping total goals roughly fixed — so the home-win
    probability from the score matrix matches `target_home`.

    Used to carry the Elo blend into the score matrix, so every market derived
    from it moves with the blended 1X2 number instead of disagreeing with it.
    """
    lo, hi = -0.8, 0.8
    for _ in range(28):
        mid = (lo + hi) / 2
        p = float(np.tril(score_matrix(lh * math.exp(mid), la * math.exp(-mid), rho), -1).sum())
        if p < target_home:
            lo = mid
        else:
            hi = mid
    d = (lo + hi) / 2
    return lh * math.exp(d), la * math.exp(-d)


def full_analysis(params: dict, home: str, away: str, first_half_share: float = 0.44, lambdas=None) -> dict | None:
    eg = expected_goals(params, home, away)
    if eg is None:
        return None
    lh, la = lambdas if lambdas else eg
    m = score_matrix(lh, la, params["rho"])
    res = {
        "home": home,
        "away": away,
        "lambda_home": lh,
        "lambda_away": la,
        "markets": markets(m),
        "htft": htft(m, lh, la, first_half_share),
        "matrix": [[round(float(v), 6) for v in row] for row in m],
    }
    return res
