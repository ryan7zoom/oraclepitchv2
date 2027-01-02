# Model improvement plan — focus on 1X2 / moneyline and double chance

Branch: `research/model-improvements-2027-01-02` (from the backtest commit
`8748244`; base working version is `e4f3e48`).  
No live model, threshold, dashboard or workflow code has been changed here.

The user's model is intended as a second opinion combined with football
judgement, not an automatic betting system. The earlier negative goals
backtest is evidence about standalone model profitability; it does not make
football judgement useless. The goal now is to make the model's probabilities
better and to test only where there is genuine, sharp-price-beating signal.

## Status update — 2027-01-02

The first experiments in this plan have now been run. All results are
research-only; no live model, threshold, dashboard or workflow has changed.

| Experiment | Status | Result |
|---|---|---|
| **E3** A-League Women moneyline robustness | **Done** | 558 OOS matches, 328 bets, **+123.679u / +37.71% ROI, t = 2.499**. Positive in 5 of 6 seasons; last 3 full seasons **+25.62%**. Corrected block-bootstrap 95% ROI CI **+11.45% to +65.94%**, conditional on the fixed fitted model and selected bets. The edge depends on Elo: no-Elo is **-18.57%** and worse than market on proper scores. See [ALEAGUE_W_AUDIT_REPORT.md](ALEAGUE_W_AUDIT_REPORT.md). |
| **E4** A-League Women double chance | **Exploratory** | 120 bets, **+65.951u / +54.96% ROI, t = 1.921**, average odds 1.496. Lay-heavy, small sample; corrected bootstrap 95% ROI CI **+3.15% to +123.37%**, conditional on fixed selections. Needs forward validation and sensitivity work. See [ALEAGUE_W_AUDIT_REPORT.md](ALEAGUE_W_AUDIT_REPORT.md). |
| **E1 (first pass)** Top-five market-anchored 1X2 | **Negative** | A-League-W market-anchor + 20% Elo default: 2,517 bets, **-21.81% ROI, t = -5.329**. No-Elo: 724 bets, **-2.82% ROI**, slightly worse than market on proper scores. All six variants negative. See [TOP5_MARKET_ANCHORED_REPORT.md](TOP5_MARKET_ANCHORED_REPORT.md). |

The next top-five experiment should be a **proper market-residual stack**
(market anchor plus small, regularized football features such as the existing
goals model, xG/strength, rest, travel or availability), with the adjustment
size fitted out of sample. Do not continue by searching Elo weights or EV
thresholds. For A-League Women, forward-test the unchanged model on actual
scores24 prices with a timestamped ledger, and treat double chance as paper /
small-stake until that confirms it.

## 1. What the backtest tells us

Top-five goals model (2023-24 to 2026-27 partial, 6,022 matches, daily
walk-forward refits):

- Worse than the market on Brier score and log loss for 1X2 and O/U 2.5 in
  every season (also worse than Pinnacle closing on 1X2 where Pinnacle
  closing data exists).
- Current edge thresholds (edge >=3%, EV >=5%) lost **-9.43% ROI** at Bet365
  pre-closing odds on 4,954 bets; the untouched 2025-26 holdout lost
  **-5.81%**. Twenty threshold combinations were all negative.
- Claimed average EV was +19.3%; realized ROI was -9.4%. The main problem is
  not the threshold; it is overconfident probabilities relative to the market.

The top-five goals model is a pure fundamental model (Dixon-Coles/GoalModel).
It has no market input. The market is sharper than it.

## 2. A-League Women — the stronger evidence

A-League-W's moneyline model is already **market-anchored**:

1. Start with Betfair-implied 1X2 probabilities at 30 minutes before kickoff.
2. Fit small regularized log-odds corrections (delta_H, delta_D) from strictly
   past matches.
3. Blend 20% with an Elo rating.
4. Bet only where EV after 5% Betfair commission exceeds a threshold; evaluate
   back/lay at the 30-minute best available prices.

Its existing `reports/moneyline_summary.json` shows:

- 558 out-of-sample matches, 328 bets.
- **+123.68 units, +37.7% ROI, t-stat 2.50.**
- Brier improves from 0.6011 to 0.5989; log loss from 1.0106 to 1.0034.
- Edge is concentrated in **BACK_A** (135 bets, +51.8% ROI) and **BACK_H**
  (191 bets, +27.8%); only 2 lay-draw bets.

Season-by-season moneyline bets (calculated from
`reports/moneyline_predictions.csv`):

| Season | Bets | Profit | ROI |
|---|---:|---:|---:|
| 2021-22 | 20 | +11.08u | +55.4% |
| 2022-23 | 70 | +49.39u | +70.6% |
| 2023-24 | 69 | +12.45u | +18.0% |
| 2024-25 | 76 | -0.87u | -1.1% |
| 2025-26 | 70 | +43.50u | +62.1% |
| 2026-27 partial | 23 | +8.14u | +35.4% |

This is much more promising than the top-five goals model, but it is **not yet
robust proof**:

- Only 558 evaluation matches / 328 bets; one of six seasons was negative;
  returns are dominated by away underdog backs.
- Parameters and thresholds may have been chosen with the same data; the
  t-stat is only 2.5 before accounting for multiple testing.
- The historical backtest uses Betfair 30-minute back/lay prices with 5%
  commission. The live dashboard now uses scores24 (S24) odds. That is a
  different price source and must be forward-tested.
- A-League-W's totals model is also positive in its own backtest (+9.9% ROI,
  t=2.59), but the user wants to focus on moneyline/double chance.

**Double chance is testable for A-League Women.** The free Betfair "All
Markets" CSVs include a DOUBLE_CHANCE market with all three outcomes (Home or
Draw, Home or Away, Draw or Away), best back/lay prices, and settlement
(`IS_WINNER`) at the 60/30/1-minute snapshots. The 2025-26 file alone has 117
events. This gives a real historical double-chance test without any new data
purchase.

## 3. Obvious fixes (do these; they are necessary)

1. **Stop using the pure goals model as a betting probability for 1X2.**
   Fit a market-anchored residual model like A-League-W's: start from
   de-vigged market probabilities and only let the model move them by a small,
   regularized amount. Test whether 1X2/double-chance probabilities improve
   proper scores over the market. If the residual coefficient adds nothing,
   there is no honest 1X2 edge in that model.
2. **Calibrate what remains.** Current 1X2 model means vs actual: home 45.2%
   vs 43.2%, draw 23.6% vs 25.3%, away 31.2% vs 31.5%. BTTS Yes 51.1% vs
   55.1%; Over 2.5 52.7% vs 54.3%. Use rolling Platt/isotonic or small
   log-odds corrections fitted only on earlier seasons; validate on 2025-26
   and 2026-27 forward.
3. **Fix the edge formula for multi-way markets.** Use de-vigged market
   probabilities for 1X2/double chance, and evaluate EV against the actual
   best available price. Do not compare a probability to raw `1/odds` for
   three-way markets and call the difference edge without accounting for the
   overround.
4. **Validate with proper scores and a holdout before ROI.** Brier/log loss,
   calibration slope/reliability, and then ROI/CLV. The goals backtest already
   shows how large a gap can open between claimed EV and realized return.
5. **Do not tune thresholds to fix a bad probability model.** No threshold
   combination was profitable on the goals backtest. Improve the probability
   first, then re-test thresholds out of sample.

## 4. Less-obvious fixes worth testing

1. **Market-residual stacking with football signals.** Base probability =
   de-vigged market. Candidate incremental signals: Elo superiority, xG
   difference, rest days, travel distance, injuries/lineups, schedule
   congestion, tactical/manager changes, and motivation. Fit a small logistic
   model on past matches; if it does not improve out-of-sample log loss over
   the market, discard it. This is likely the only honest route to a
   1X2/double-chance edge in efficient leagues.
2. **Team-specific home advantage and draw behaviour.** Current model uses a
   single home advantage and a league draw prior. A-League-W teams have very
   different travel and home/away profiles; top-five teams differ in
   draw propensity. Test hierarchical/team-specific home advantage and
   draw models with regularization. Watch out for small samples.
3. **Line movement and snapshot timing.** A-League-W has 60-minute, 30-minute
   and 1-minute pre-match prices. The current model uses 30 minutes. Test
   whether opening-to-30-minute drift or 30-to-1-minute drift carries
   information; positive closing-line value is a stronger test than raw ROI.
4. **Double chance as an overround/rounding inefficiency.** Bookmakers often
   price double chance as a near-derivative of 1X2, but the three outcomes
   can carry a larger or inconsistent margin. Derive X1/X2/X12 from the
   calibrated 1X2 probabilities and test against the Betfair DOUBLE_CHANCE
   prices for A-League Women. Evaluate both backing and laying with
   commission; compare against a simple market-only baseline.
5. **Focus where liquidity is thinner.** The top-five European 1X2 markets
   are extremely efficient. A-League Women is a smaller league with fewer
   sharp participants; its existing walk-forward edge is more plausible.
   Double chance in A-League Women is an even thinner derivative market. This
   does not remove the need for strict out-of-sample testing, but it is where
   an information edge is more likely to survive.
6. **Away-underdog and draw specialization.** A-League-W moneyline profit is
   concentrated in away backs. Test whether that is a stable structural
   effect (travel/home-advantage mispricing) or a sample artifact by
   evaluating season-by-season, with block bootstrap confidence intervals
   and a pre-registered policy. Do not simply cherry-pick BACK_A because it
   performed best.
7. **Bet sizing is a later problem.** Flat stakes are correct while the edge
   is unproven. After calibration and forward validation, fractional Kelly
   or confidence scaling can be tested; never size up a -9% probability
   model.

## 5. Concrete experiment queue

| # | Experiment | Data | Primary test | Success criterion |
|---:|---|---|---|---|
| E1 | Market-anchored 1X2 residual for top-five | Existing `data/odds`, matches | Walk-forward proper scores + ROI vs market | Better Brier/log loss than market on 2025-26; positive holdout ROI after realistic odds |
| E2 | Rolling calibration of current 1X2/double-chance probabilities | Existing historical matches + odds | Log loss/Brier, reliability curves | Improvement over current model without hurting holdout |
| E3 | A-League Women moneyline robustness audit | Betfair `MATCH_ODDS` 7 seasons | Season/action stability, bootstrap CI, parameter sensitivity | Edge positive across recent seasons with pre-registered params |
| E4 | A-League Women double chance from 1X2 model | Betfair `DOUBLE_CHANCE` (all seasons) + `moneyline_predictions.csv` | Back/lay EV, ROI, commission, CLV | Positive out-of-sample after commission; not just one season |
| E5 | Snapshot-timing / line-movement signal | Betfair 60/30/1-min snapshots | Compare EV at each snapshot; drift features | Positive CLV / improved log loss |
| E6 | Player/team availability features | Free: injuries, suspensions, lineups, rest, travel; possibly FBref/Understat/ClubElo | Incremental log loss over market | Small but consistent out-of-sample improvement |
| E7 | Draw / home-advantage hierarchy | Top-five and A-League W | Calibration by outcome, not just overall | Draw bias removed; Brier/log loss improves |
| E8 | Threshold / staking sensitivity after E1-E4 | Only after model improved | ROI grid, fractional Kelly | Positive holdout; no cherry-picked threshold |

## 6. Recommended order

1. **E3 — audit A-League Women moneyline first.** It is the one existing model
   with a positive walk-forward ROI; determine whether that edge is recent
   and stable, and whether it survives realistic odds/commission and
   bootstrap tests. Do not touch its current code until the audit is done.
2. **E4 — test A-League Women double chance.** It is directly relevant to the
   user's request and the historical odds already exist in Betfair's
   DOUBLE_CHANCE market.
3. **E1/E2 — market-anchored/calibrated top-five 1X2 and double chance.** The
   current pure goals model is not close to market quality; only a residual
   model with real incremental information is worth pursuing there.
4. **E6/E5 — add features and timing signals only if the above show
   incremental out-of-sample value.**
5. Keep the existing 2025-26 holdout and ongoing 2026-27 forward data
   untouched for final confirmation.

## 7. Things not to do

- Do not claim an edge from raw ROI on one season or one action type.
- Do not tune thresholds/parameters on 2025-26 after seeing its backtest.
- Do not use post-match features, closing prices as pre-match inputs, or
  results leakage.
- Do not compare raw `model_prob - 1/odds` for multi-way markets without
  accounting for the overround.
- Do not merge any research change into `main` without a clean out-of-sample
  result and a separate review.

## Files / sources

- This plan: `research/MODEL_IMPROVEMENT_PLAN.md`
- Goals backtest: `research/goals_edge_backtest.py`, `research/goals_edge_backtest.json`,
  `research/GOALS_BACKTEST_REPORT.md`
- A-League-W backtest outputs: `aleague_w/reports/moneyline_summary.json`,
  `aleague_w/reports/moneyline_predictions.csv`,
  `aleague_w/reports/walk_forward_summary.json`
- A-League-W raw data structure: download via
  `aleague_w/scripts/download_data.py`; Betfair `All Markets` CSVs include
  `DOUBLE_CHANCE` and multiple pre-match snapshots.
