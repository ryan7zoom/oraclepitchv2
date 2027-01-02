# OraclePitch system audit — 2027-01-02

This audit tested the current dashboard/edge system and the merged A-League-W
pipeline. **No model probabilities, calibration formulas, or edge calculations
were changed.** The only A-League-W source change was replacing OddsPapi as the
odds input with scores24 odds in the same `live_odds.json` schema.

## Checks performed

- `python tests/test_scores24_edge.py` — 7 passed
- `python tests/test_scores24.py` — 7 passed
- `python tests/test_v2.py` — 19 passed
- `python tests/test_shots_model.py` — 8 passed
- `python tests/test_aleague_w_view.py` — A-League view tests passed
- `python -m engine.v2.scores24_edge --backtest-only` — reproduced the committed
  backtest output successfully.
- Browser-tested the merged page filters: A-League Women chip, date chips and
  Edge-only toggle behave correctly.

## Current edge-engine output (snapshot scored 2027-01-01 23:23 UTC)

`data/scores24/edge_latest.json`:

- 692 trend rows across 24 fixtures.
- **592 priced**, 14 no_odds, 86 unmodeled (all 86 are fouls: no historical
  fouls data in `data/matches/*.csv`).
- **75 qualified picks** under the current thresholds (`edge >= +3%`,
  `EV >= +5%`, odds 1.15–10.0, conflicts excluded):
  - by league: Serie A 25, Ligue 1 17, EPL 17, La Liga 14, Saudi 2.
  - by family: goals_ft 25, SOT 22, corners 11, yellow_cards 9, offsides 8.
  - median EV +9.5%, max EV +31.3%; median edge +6.3%, max edge +17.7%.
  - 0 qualified rows have `model_risk = high_disagreement` (that flag triggers
    only when edge > 20%, so the high-EV tail is not flagged).
- Sample qualified EV/edge outliers to review manually: Lorient–Auxerre
  offsides T2 Under 1.5 @1.77 (+31.3% EV), Espanyol–Barcelona handicap1 2.5
  @1.78 (+25.4% EV), Roma–Frosinone SOT T2 Over 5.5 @2.44 (+25.0% EV).

## Limitations found

1. **The edge backtest does not cover the whole edge system.**
   `edge_backtest.json` evaluates calibration for corners, yellow_cards,
   offsides and half-time goals (`goals_halves`), on the five European leagues
   only. It does **not** include Saudi, does **not** directly evaluate the
   qualified-pick strategy for `goals_ft` or `sot` (which account for 47 of 75
   current qualified picks), and reports mean predicted vs actual rather than
   profitability. There is no ROI, closing-line value, drawdown or t-statistic
   for the edge-qualified selections. So the edge engine is implemented, but
   **the edge strategy itself is not yet proven by this backtest**.

2. **S24 odds are not the price you can necessarily bet.** The engine's `odds`
   are scores24 JSON S24 decimal prices. Rendered cards can show different
   bookmaker prices. `min_book_odds` is a useful guard, but the model edge is
   measured against S24, not a confirmed executable price at your bookmaker.

3. **Odds staleness.** The feed is one snapshot per day. Closing-line movement
   can erase an edge measured in the morning; no CLV/drift metric exists.
   `fetched_at` is stored but the dashboard does not surface the age of each
   price.

4. **A-League-W's live calibration is now using a different odds source.**
   A-League-W's historical backtest was built on Betfair Exchange/Pinnacle
   data with 5% commission. Its live dashboard now calibrates against scores24
   S24 odds. The code/calculation is unchanged, but the historical ROI figures
   (totals ≈ +9.9%, moneyline ≈ +37.7%) should not be treated as expected ROI
   at S24 prices without revalidation. Only three upcoming A-League Women
   fixtures currently have scores24 1X2/main-total odds.

5. **Fouls are unmodeled.** 86 of 692 trends cannot be priced because the
   historical match CSVs have no fouls column. If the goal is "every trend",
   fouls need a new historical data source/model.

6. **Thresholds are hand-set and not tuned/validated.** `min_edge=0.03`,
   `min_ev=0.05`, odds bounds and the 2% probability buffer are defaults. The
   high-EV tail (up to +31%) has no automatic skepticism beyond the edge >20%
   flag, which does not trigger for the examples above. A calibration/outlier
   check against past qualified picks would be the next statistical step.

7. **Coverage is snapshot-dependent.** The current sample is 24 fixtures across
   five active leagues (Bundesliga is on winter break; Saudi has 3 fixtures;
   0 qualified Bundesliga rows). Team-name resolution had 0 unresolved at this
   snapshot, but new teams/aliases will need maintenance.

8. **A-League Women is still a separate model.** It is merged into the same page
   and uses scores24 odds for its live calibration, but its trends are not in
   the six-league scores24 edge engine and it has only 1X2 + main-total odds
   from scores24 at the moment.

## Suggested improvements (priority order)

1. **Add a pick-level out-of-sample backtest**: for historical fixtures, use
   the same edge thresholds, compare against a later/closing market price, and
   report hit rate, ROI, max drawdown, t-statistic and calibration by edge
   bucket. Do this separately for goals_ft, SOT, corners, cards and offsides;
   include Saudi once enough history exists. This is the missing proof of edge.
2. **Source or verify executable bookmaker odds** before staking; keep
   `min_book_odds` visible and consider a price-age warning. If S24 odds are the
   only feed, label them clearly as a benchmark.
3. **Revalidate A-League-W live calibration** on S24 odds before trusting its
   historical ROI; keep Betfair/Pinnacle as a separate evidence track.
4. **Add fouls history** (or mark those markets as out-of-scope permanently) if
   "all trends" must include fouls.
5. **Add risk guards for the high-EV tail**: model-disagreement cap, minimum
   sample/line support, and review of stale or outlier prices. Review picks
   with EV >20% manually before treating them as actionable.
6. **Expand unit tests** to cover normalization/qualification for every
   prediction code, edge threshold boundaries, and missing-market behavior.
7. **Show per-pick price timestamp/age** and optionally a last-refresh badge.

## Reason to be cautious

The system now has a credible data pipeline, a broad normalized market layer,
honest handling of unmodeled markets and a useful display. It does **not** yet
have a validated profitability/CLV backtest for the edge-qualified strategy.
The current backtest is a calibration check, not proof of betting edge.
