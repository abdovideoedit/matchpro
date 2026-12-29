# Model upgrade notes (read before the Elo / blend work)

Sources read (READMEs, fetched 2026-12-30). Techniques only, no code lifted.

## tracsj/match-predictor
README not retrievable at raw main (CRAWL_NOT_FOUND). Re-check the default branch
(`master`?) or read the repo page. Purpose per the brief: walk-forward over 45,629
matches, compared against de-vigged Pinnacle close, reports honestly that it beats
other baselines but not the market.

## Reymes/football-match-prediction (MIT)
- Models: Elo, time-weighted Dixon-Coles, LightGBM (+SHAP), stacked ensemble,
  temperature / isotonic calibration.
- Strictly pre-kickoff features, chronological walk-forward, paired bootstrap tests
  against the de-vigged bookmaker baseline.
- Results, 7,626 out-of-time matches, 22 leagues, test from 2025-08-01:
  market 1.0026 / 0.5998 / 0.2038 / acc 50.6%
  Dixon-Coles 1.0539 / 0.6306 / 0.2182 / 46.8%
  LightGBM 1.0055 / 0.6016 / 0.2044 / 50.4%
  ensemble + calibration 1.0025 / 0.5998 / 0.2036 / 50.6%
- Paired block bootstrap: delta -0.00007, 95% CI -0.0019..+0.0019, p = 0.96.
  Claim made: matches the line, does not beat it. This is the honest framing to copy.

## noushiFlex/orion
- Big Five, test 2022/23-2025/26, 6,228 matches, Pinnacle closing odds.
- Metric "share of the closing market's skill":
  (logloss_naive - logloss_model) / (logloss_naive - logloss_market), naive = 1/3 (1.0986).
- Version ladder: v1 0.9801 (87.4%) -> v1.3 pre-closing market odds as a feature
  0.9687 (95.8%) -> v1.4 stacking 0.9653 (98.3%) -> v1.5 "market + correction"
  0.9647 (98.8%) -> v2.1 0.9635 (99.7%). Reference: Pinnacle close 0.9630 (100%).
- Paired tests: beats the pre-closing market average (-0.0020 +- 0.0016) but does NOT
  beat Pinnacle closing (+0.0004 +- 0.0021). At market level, no edge.
- Design to copy: point-in-time joins (features carry `available_at`, joined only if
  strictly before match day), leakage tests, one score per version on the same matches.

## dk3yyyy/football_predictor
- Rolling-origin folds: train on earlier seasons, calibrate on the previous season,
  score one untouched season. Checked-in fold outputs, hash-pinned data.
- Logistic classifier + independent Poisson; sealed 2025-26 season scored once.
- 4.0.0 vs closing on 1,752 matches: acc 51.60 vs 53.59, logloss 0.9968 vs 0.9779,
  Brier 0.5949 vs 0.5823. Beats its naive baseline, loses to closing in every fold.
- Reporting to copy: pooled paired-bootstrap 95% intervals, and saying out loud that
  the development-season number was optimistic because it drove selection.

## FootballGPT/football-model
Cautionary example only: headline +11% / +14% ROI not reproducible from a public
ledger. Do not cite as evidence.

# Plan (two variants, same 5,638 matches, same evaluation)

Baseline to beat or match: current v3 Dixon-Coles, accuracy 49.73%, LogLoss 1.0159,
Brier 0.6081, RPS 0.2097, ROI -9.96% (>2% edge), promoted-side bias +16.0 pts.

Variant A - market-independent
- Elo: goal-difference based, time-weighted, home advantage, walk-forward only.
- Blend Elo + DC in log-odds space; weights fitted on the previous season's
  out-of-sample predictions (never the test season).
- Temperature-calibrate the blend the same way as now (previous season).
- This is the only variant that could show an edge.

Variant B - market-anchored ("market + correction", orion v1.3-v1.5 shape)
- Market implied probabilities (de-vigged) as a feature, small correction model on
  top (DC probabilities as the correction input, or a 2-parameter logit shift).
- Will score best on accuracy/LogLoss by construction. Must be labelled as copying
  the market, not knowledge.

Report for each: accuracy, LogLoss, Brier, RPS, promoted-side bias, and a paired
block bootstrap (by season / by matchday block) against the de-vigged market.
Also report "share of market skill" for both.

Promoted-team fix, second attempt: candidate settings scored on the promoted subset
(n=180) as well as overall log loss, since shrink 0 won overall only because those
matches are ~1% of the sample. Games-based shrinkage already failed (K=25..250 all
worse on both metrics).
