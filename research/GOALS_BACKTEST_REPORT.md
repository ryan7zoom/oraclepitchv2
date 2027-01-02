# Goals-market walk-forward backtest — 2027-01-02

**Research branch only:** `research/edge-backtest-goals-2027-01-02`  
Base / backup commit: `e4f3e48` (`backup/2027-01-02-before-edge-backtest`)

This backtest tests the goals-market predictions used by the live scores24
edge engine. **No live model, edge formula, threshold, dashboard or workflow
was changed.** The existing calculations for SOT, corners, cards, offsides and
fouls are untouched and remain in the live edge engine; they are simply
outside the scope of this historical-odds test, as requested.

## Short answer

**The current goals model does not show an edge.**

- Its probabilities are **worse than the bookmaker market** by Brier score and
  log loss on 6,020 matches with odds.
- Simulating the live engine's current thresholds at **Bet365 pre-closing
  odds** lost money in every season: **−466.9 units on 4,954 bets, ROI
  −9.43%**. The untouched 2025-26 holdout lost **−5.81%**.
- The model claimed an average **+19.3% EV** on those picks, but the realized
  return was **−9.4%**. That is a severe overconfidence gap, not a small
  margin-of-error issue.
- The result is not caused by using one particular odds source: Bet365
  closing, average closing and **Pinnacle closing** all produce negative
  results and model Brier/log loss worse than the market.
- No threshold in a 20-combination sensitivity grid was profitable on the
  development seasons or on the holdout.

This directly matters for the live scores24 edge engine: its current
thresholds were flagging many goal selections that the historical evidence
does **not** support.

## Scope and method

- **Leagues:** EPL, La Liga, Bundesliga, Serie A, Ligue 1.
- **Seasons:** 2023-24, 2024-25, 2025-26 (full) and 2026-27 (partial).
- **Matches:** 6,022 finished matches; 6,020 have at least one historical odds
  row.
- **Point-in-time:** for every match day, the Dixon-Coles/GoalModel is fitted
  using only matches strictly before that date. A weekly-refit robustness run
  was also done.
- **Predictions:** exactly the functions used by the live edge engine:
  `engine.v2.scores24_edge._FixtureModels.goals_preds` and
  `scores24_edge._grid_prob` (full-time Dixon-Coles, half-time splits).
- **Tested goal markets:** 1X2 full-time / 1st half / 2nd half, double chance,
  both teams to score, total-goals and team-total lines (FT and halves),
  Asian handicaps and the full correct-score distribution.
- **Historical odds:** the free football-data.co.uk files already in
  `data/odds/*.csv`:
  - Bet365 pre-closing 1X2 and O/U 2.5 (primary executable proxy)
  - Bet365 closing 1X2 and O/U 2.5
  - average-market closing 1X2 and O/U 2.5
  - Pinnacle closing 1X2 (only 4,402 matches; the Pinnacle closing series is
    missing for much of the 2025-26/2026-27 period)
- **Edge/bet rule:** same current live thresholds: edge ≥ +3%, EV ≥ +5%,
  decimal odds 1.15–10.0, flat 1-unit stake. `edge = model_prob − 1/odds`,
  `EV = model_prob × odds − 1`.
- **Holdout discipline:** 2023-24 and 2024-25 are development seasons;
  2025-26 is the untouched holdout. 2026-27 is partial and reported
  separately. No parameter was tuned on the holdout.

**Important limitation:** there are no free historical prices for team SOT,
corners, cards, offsides or fouls in this repository. Those markets were
therefore not backtested here; their live calculations remain as they are.
The goal-market result should not be generalised to them, but it also means
those other live edges are currently **unvalidated** against historical odds.

## Results — model vs market (proper scores)

Lower is better. De-vigged market probabilities are used for the market scores.

| Market | Matches | Model Brier | Market Brier | Model log loss | Market log loss |
|---|---:|---:|---:|---:|---:|
| 1X2 (Bet365 pre-close) | 6,020 | **0.5874** | **0.5740** | **0.9857** | **0.9659** |
| O/U 2.5 (Bet365 pre-close) | 6,020 | **0.2412** | **0.2374** | **0.6753** | **0.6673** |
| 1X2 (Pinnacle closing) | 4,402 | **0.5858** | **0.5693** | **0.9828** | **0.9581** |

The model was worse than the market in **every season** for both 1X2 and
O/U 2.5 at B365 pre-closing. Full per-season numbers are in
`goals_edge_backtest.json` under `model_vs_market`.

The market scores use the same matches as the model; the de-vig removes the
bookmaker overround from the 1X2/O/U prices.

## Results — betting simulation at Bet365 pre-closing odds

Current live thresholds (edge ≥3%, EV ≥5%, odds 1.15–10), flat 1-unit stakes.

| Slice | Bets | Profit (units) | ROI | Hit rate | Avg odds | Avg claimed edge | Avg claimed EV | Mean CLV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All 2023-27** | 4,954 | **−466.92** | **−9.43%** | 38.78% | 2.757 | 7.08% | 19.34% | −0.35% |
| 2023-24 | 1,457 | −179.59 | −12.33% | 39.40% | 2.668 | 7.45% | 19.71% | −0.74% |
| 2024-25 | 1,451 | −164.68 | −11.35% | 38.80% | 2.710 | 7.12% | 19.07% | −0.33% |
| **2025-26 holdout** | 1,414 | **−82.18** | **−5.81%** | 39.11% | 2.751 | 6.89% | 18.75% | −0.24% |
| 2026-27 partial | 632 | −40.47 | −6.40% | 36.55% | 3.084 | 6.59% | 20.46% | +0.25% |

By market: 1X2 −2943 bets / **−9.28% ROI**; O/U 2.5 −2011 bets / **−9.64%
ROI**.

By league at the primary price: EPL −2.64%, La Liga −10.21%, Bundesliga
−16.73%, Serie A −8.58%, Ligue 1 −11.28%. Every league was negative.

### Other price benchmarks

| Price set | Bets | Profit | ROI |
|---|---:|---:|---:|
| Bet365 pre-closing (primary) | 4,954 | −466.92 | **−9.43%** |
| Bet365 closing | 5,701 | −519.42 | **−9.11%** |
| Average closing | 5,718 | −508.42 | **−8.89%** |
| Pinnacle closing (1X2 only) | 2,755 | −222.86 | **−8.09%** |

Pinnacle closing's 2025-26 slice was +4.81% on 515 bets, but that slice is not
a clean holdout: the Pinnacle closing series is missing most of that season
(only 898 of 1,752 matches retained). It is not evidence of durable edge.

### Threshold sensitivity (Bet365 pre-closing)

20 combinations of `min_edge` (0–8%) and `min_ev` (0–10%) were tested. **None**
was profitable on either the 2023-25 development seasons or the 2025-26
holdout. The full grid is in `goals_edge_backtest.json` under
`threshold_grid_b365_preclose`.

## Calibration findings

Overall means are close to actual outcomes, but the market is sharper and the
model is overconfident in specific matches; this is why large claimed edges
turned into losses.

- 1X2 model means vs actual over 6,022 matches: home **45.19% vs 43.21%**,
  draw **23.61% vs 25.34%**, away **31.19% vs 31.45%**.
- Both-teams-to-score Yes: model **51.05% vs actual 55.10%**.
- Over 2.5 goals: model **52.73% vs actual 54.33%**.
- Correct-score distribution: log loss **2.942**, top-1 score accuracy
  **12.84%** (no market baseline for correct score in the free data).
- Full per-code calibration (n, mean model probability, actual rate, Brier,
  log loss) is in `goals_market_calibration.csv`.

## Robustness

- **Daily vs weekly refit:** primary ROI **−9.43%** (daily) vs **−10.02%**
  (weekly). Both negative; the conclusion does not depend on the refit
  granularity.
- **Odds source:** B365 pre, B365 close, average close and Pinnacle close all
  gave negative ROI and worse model proper scores than the market.
- **Season stability:** all four season slices negative; no single
  league/season rescue.

## What this means for the live system

- The live edge engine's **goal-market calculations** (DCMLE/GoalModel,
  thresholds, etc.) were not changed. The live dashboard will continue to
  show them.
- But the historical evidence does **not** support treating the current
  goal-market edge qualifications as profitable signals. With the live
  thresholds, this backtest would have lost about **9.4% of amount staked**
  at B365 pre-closing prices and **−5.8%** on the untouched holdout season.
- The other live families (SOT, corners, yellow cards, offsides) still have
  their live calculations, as requested, but no historical-odds validation
  here. Fouls remain unmodeled. They should also not be assumed profitable.
- A-League-W's separate historical evidence comes from Betfair/Pinnacle and
  is not revalidated by this goals test; replacing its live odds source with
  scores24 also means its live calibration needs a forward comparison.

## Suggested next experiments (not done here)

1. **Recalibrate / regularize the goal model** (rolling isotonic/Platt,
   league-specific shrinkage, stronger regularization, market-anchored
   residual model) and re-run this exact harness. Current thresholds are not
   the problem; no threshold grid was profitable.
2. **Only claim edge where it survives proper scoring + realistic betting
   tests.** Keep the 2025-26 holdout and 2026-27 partial period intact for
   reassessment.
3. **Collect S24 odds snapshots forward** if we want to test the actual S24
   prices; the available free history is Bet365/Pinnacle/average, not S24.
4. **Free historical exotic-market odds** (team SOT, corners, cards, offsides)
   still need a source before those live edges can be declared validated.

## Files / reproduction

- `research/goals_edge_backtest.py` — full walk-forward harness.
- `research/goals_edge_backtest.json` — metrics, per-season/league slices,
  threshold grid, calibration.
- `research/goals_market_calibration.csv` — per-code calibration table.
- Command:
  ```bash
  python research/goals_edge_backtest.py --from-season 2023 --fit-grain day \
    --out research/goals_edge_backtest.json \
    --calibration-csv research/goals_market_calibration.csv
  ```
- `--fit-grain week` reproduces the weekly-refit sensitivity run.
