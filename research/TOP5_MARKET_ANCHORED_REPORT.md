# Top-five league market-anchored 1X2 test

**Date:** 2027-01-02  
**Research branch:** `research/model-improvements-2027-01-02`  
**Base working commit / backup:** `e4f3e48` (`backup/2027-01-02-before-edge-backtest`)

This experiment asks a narrow question: **does the A-League Women
market-anchored moneyline recipe add value when applied to the top five
European leagues?** It tests Bet365 pre-closing 1X2 only. It does **not** test
the full OraclePitch goals model, injuries, lineups, xG, travel or human
football judgement. No live model, threshold, dashboard or workflow was
changed.

## Bottom line

- The answer for this recipe is **no**.
- With its default **20% Elo overlay**, it made **2,517 bets**, lost
  **548.90 units**, and returned **-21.808% ROI** (t = **-5.329**). Every
  evaluation season and every league was negative.
- The main cause is the **Elo overlay**, not the market anchor. Removing Elo
  reduces the loss to **-2.818% ROI** on 724 bets, with a t-statistic of only
  **-0.479**. That is close to the market, but still no edge.
- Even without Elo, the model's Brier score and log loss are **slightly worse
  than the market**:
  - 1X2: Brier **0.57379 vs 0.57342**, log loss **0.96505 vs 0.96482**.
  - derived double chance: Brier **0.19126 vs 0.19114**, log loss
    **0.56528 vs 0.56507**.
- Every tested variant was unprofitable: Elo 10%, 20% and 30%; a 5% EV
  threshold; a fixed draw model. There is no threshold or Elo setting in this
  experiment that creates an edge.

For top-five 1X2, the correct conclusion is: **keep the market as the anchor,
do not use the A-League-W Elo overlay, and keep the final decision human-led.**
That does not prove top-five markets are unbeatable; it says this model does
not beat them.

## 1. Data

- Five leagues: EPL, La Liga, Bundesliga, Serie A, Ligue 1.
- Free historical odds from football-data.co.uk, already stored under
  `data/odds/`: Bet365 **pre-closing** 1X2 (`b365h`, `b365d`, `b365a`).
- Seasons prepared for the walk-forward run: 2021-22 through 2026-27 partial.
  There are **9,671 finished matches with usable Bet365 odds**; the three
  missing rows are one EPL, one La Liga and one Serie A match.
- Evaluation window: **2023-24, 2024-25, 2025-26 and 2026-27 partial** —
  **6,020 matches**:

| League | Evaluation matches |
|---|---:|
| EPL | 1,320 |
| La Liga | 1,312 |
| Bundesliga | 1,044 |
| Serie A | 1,300 |
| Ligue 1 | 1,044 |
| **Total** | **6,020** |

Matches before 2023-24 are used as history/initial training for the
walk-forward model. The evaluation window matches the earlier goals backtest.

### Anchor and execution price are the same source

The market anchor and the simulated execution price are both **Bet365
pre-closing**. The anchor is obtained by de-vigging those same prices with the
power method. This avoids a mismatch between a fair-price source and a
different bookmaker price. There is no historical scores24 or exchange price
series in this test.

The model does not include commission because these are bookmaker prices; the
overround is already embedded in the odds. A positive-EV selection is one where
the model probability times the offered decimal price (minus one) clears the
EV threshold.

## 2. Method

The test calls the existing
`aleague_w/src/model_moneyline.py::run_walk_forward_moneyline` **unchanged** on
each top-five league:

1. Start from de-vigged Bet365 pre-closing 1X2 probabilities.
2. Fit a regularized log-odds bias correction from matches strictly before the
   current date, with exponential time decay.
3. Blend in an Elo-based 1X2 estimate. Default blend: **20%**.
4. Take the best **back** bet when EV exceeds **2%**. No lay prices exist for
   these bookmaker odds, so the lay branch is inactive.

Default parameters, inherited from A-League Women:

- `min_train=100`
- `refit_every=10`
- `prior_std=0.20`
- `half_life_days=730`
- `k_factor=12`
- `home_adv=50`
- `season_regress=0.35`
- `elo_blend=0.20`
- `ev_threshold=0.02`
- `commission=0.0`

No parameter was fitted on top-five results. The primary configuration is the
unchanged A-League-W default; the other rows below are sensitivity tests. They
are not independent confirmations, and no separate untouched holdout is claimed
for every variant.

No lookahead was introduced: the bias fit uses only rows with dates strictly
before the current match, and Elo is updated strictly after each result.

## 3. Primary result: market anchor + 20% Elo

| Metric | Result |
|---|---:|
| Bets | 2,517 |
| Profit | **-548.900 units** |
| ROI | **-21.808%** |
| Hit rate | 15.89% |
| Average odds | 6.557 |
| t-statistic | **-5.329** |

### By season

| Season | Bets | Profit (u) | ROI | Hit rate | Avg odds | t |
|---|---:|---:|---:|---:|---:|---:|
| 2023-24 | 645 | -227.49 | -35.27% | 12.09% | 7.025 | -4.517 |
| 2024-25 | 848 | -127.28 | -15.01% | 18.28% | 6.222 | -2.087 |
| 2025-26 | 730 | -146.54 | -20.07% | 17.12% | 6.199 | -2.727 |
| 2026-27 (partial) | 294 | -47.59 | -16.19% | 14.29% | 7.387 | -1.245 |

### By league

| League | Bets | Profit (u) | ROI | Hit rate | Avg odds | t |
|---|---:|---:|---:|---:|---:|---:|
| EPL | 508 | -145.16 | -28.58% | 13.19% | 7.159 | -3.221 |
| La Liga | 364 | -141.15 | -38.78% | 9.34% | 7.956 | -3.375 |
| Bundesliga | 442 | -123.11 | -27.85% | 13.57% | 6.743 | -2.614 |
| Serie A | 811 | -54.19 | -6.68% | 22.81% | 5.395 | -1.005 |
| Ligue 1 | 392 | -85.29 | -21.76% | 13.78% | 6.672 | -2.075 |

### Proper scores

All 6,020 evaluation matches, whether or not they produced a bet:

| Market | Metric | Model | Market |
|---|---|---:|---:|
| 1X2 | Brier | 0.57599 | 0.57342 |
| 1X2 | Log loss | 0.96949 | 0.96482 |
| Derived double chance | Brier | 0.19200 | 0.19114 |
| Derived double chance | Log loss | 0.56754 | 0.56507 |

The derived double-chance probabilities are mathematically obtained from the
1X2 probabilities (`H+D`, `A+D`, `H+A`). Top-five `DOUBLE_CHANCE` prices were
not in the historical file, so this is a **probability-quality** test, not a
double-chance betting test.

The model is worse than the market on every proper score. That is the cleanest
explanation for the negative betting result: the "edge" is produced by adding
an Elo view that is not as informative as the market, causing the strategy to
back long-priced outcomes at an inflated estimated probability.

## 4. Sensitivity results

All variants use the same data and same evaluation seasons.

| Variant | Bets | Profit (u) | ROI | t | 1X2 Brier | 1X2 LL | DC Brier | DC LL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Market anchor, Elo 20% | 2,517 | -548.90 | -21.81% | -5.329 | 0.57599 | 0.96949 | 0.19200 | 0.56754 |
| Market anchor, no Elo | 724 | -20.40 | -2.82% | -0.479 | 0.57379 | 0.96505 | 0.19126 | 0.56528 |
| Market anchor, Elo 10% | 1,139 | -174.72 | -15.34% | -2.960 | 0.57466 | 0.96688 | 0.19155 | 0.56621 |
| Market anchor, Elo 30% | 3,382 | -668.79 | -19.78% | -5.711 | 0.57778 | 0.97277 | 0.19259 | 0.56923 |
| Market anchor, EV 5% | 1,428 | -415.18 | -29.07% | -4.814 | 0.57599 | 0.96949 | 0.19200 | 0.56754 |
| Market anchor, fixed draw | 2,051 | -450.40 | -21.96% | -4.527 | 0.57631 | 0.96976 | 0.19210 | 0.56781 |
| **Market benchmark** | — | — | — | — | **0.57342** | **0.96482** | **0.19114** | **0.56507** |

No variant was profitable. The no-Elo variant is the closest to zero ROI, and
its proper scores are almost exactly the market's; the small differences are
in the wrong direction. Raising the EV threshold to 5% made the result worse
(-29.07%), so the problem is not a too-low threshold. Changing the draw
treatment or Elo weight did not rescue it.

### No-Elo by league

| League | Bets | Profit (u) | ROI | t |
|---|---:|---:|---:|---:|
| EPL | 4 | -0.70 | -17.50% | -0.212 |
| La Liga | 0 | 0.00 | — | — |
| Bundesliga | 178 | -39.59 | -22.24% | -1.942 |
| Serie A | 534 | +24.39 | +4.57% | 0.659 |
| Ligue 1 | 8 | -4.50 | -56.25% | -1.286 |

The overall negative result is driven by Bundesliga. Serie A is slightly
positive but not statistically meaningful (t = 0.659), while EPL, La Liga and
Ligue 1 produced almost no bets. This is not evidence of a league-specific
edge; with this many small slices it is exactly the kind of pattern that can
arise from noise.

## 5. Interpretation

### What failed

1. **The Elo overlay does not transfer from A-League Women to the top five.**
   At 10%, 20% and 30%, it makes both proper scores and ROI worse. The Elo
   probability blend is not adding information about top-five matches beyond
   what Bet365 already prices.
2. **A small bias correction without Elo only matches the market.** Its proper
   scores are barely different and slightly worse, and it lost 2.82% at
   Bet365 prices. A reliably sharp market leaves no room for a small
   historical recalibration to generate a repeatable profit.
3. **Threshold tuning is not the answer.** Raising EV to 5% made the results
   worse. Changing the draw model made little difference. This agrees with the
   goals backtest: first improve the probability, then test betting rules.

### What this does not prove

- It does **not** prove top-five 1X2 can never be beaten. It proves that this
  specific, generic market-anchor-plus-Elo model cannot beat it in the tested
  period.
- It does **not** test a richer residual model using the OraclePitch goals
  model, xG, injuries, lineups, rest, motivation or your football knowledge.
- It is **back-only** because no historical top-five lay prices were available.
  A negative backing result is not a complete test of laying.
- It uses **Bet365 pre-closing** prices as a proxy for available odds. Real
  fills, stake limits and price movement may be worse.
- It is not a historical scores24 test; scores24 odds history is not available
  for the full window.

### What it means for how to use the tool

- Keep all five leagues in the dashboard. Top-five football is where your
  domain knowledge is strongest and should remain the primary decision-maker.
- Use the market-anchored probabilities and prices as a **reference and
  sanity check**, not as an automatic signal. If your view disagrees with the
  market, that is a human judgement call; do not substitute the Elo overlay for
  it and do not claim the model has an edge it does not have.
- Do not lower or raise thresholds to try to make the current top-five model
  profitable. That would be fitting noise.

## 6. Next experiment that would actually test a top-five edge

If top-five is to remain a research target, the next test should be a **proper
market-residual stack**:

1. Start from de-vigged market 1X2 probabilities.
2. Fit a small, regularized adjustment using football features that the market
   may underweight (for example xG/objective strength, Elo in log-odds space,
   rest days, travel, injury/lineup availability, motivation).
3. Select feature weights **only on seasons before the evaluation season**;
   require the adjustment to improve out-of-sample Brier/log loss over the
   market before it is allowed to size bets.
4. Evaluate on a clean forward window and then on live scores24 prices.
5. Stop if it does not beat the market's proper scores. A betting result
   without probability improvement is likely noise or a lucky price.

A direct test of the existing OraclePitch goals model as a **small residual
input** would be more informative than more Elo-weight/threshold searches. The
current test already shows that adding a 20% Elo view is far too much; any
future residual should be shrunk toward zero unless the data supports it.

## 7. Reproducibility

Script: `research/top5_market_anchored.py`  
Output: `research/top5_market_anchored.json`

```bash
PYTHONPATH="$TEMP/alw-deps" python research/top5_market_anchored.py \
  --out research/top5_market_anchored.json
```

The script leaves all live code untouched and imports the existing A-League-W
moneyline function without modification.

---

## 8. Addendum — why the Elo blend failed & walk-forward residual check (2027-01-02)

Follow-up script: `research/top5_residual_check.py`  
Output: `research/top5_residual_check.json`

### Why DeepSeek's linear Elo blend blew up (-21.81%)

Top-five Bet365 pre-closing odds have the **opposite** calibration from
A-League Women's thin Betfair Exchange market:

- **A-League Women (Betfair 30-min):** reverse favourite-longshot bias —
  `p_mkt < 0.12` won **13.8%** vs implied **8.8%** (`+5.0%`), optimal in-sample
  temperature `gamma = 0.712`.
- **Top five (Bet365 pre-closing):** classic favourite-longshot bias —
  `p_b365 < 0.12` won **6.6%** vs implied **8.8%** (`-2.1%`), while
  `p_b365 >= 0.60` beat implied probabilities by `+1.2%` to `+1.3%`.

A-League-W's `0.8 * p_cal + 0.2 * p_elo` linear blend shrinks extreme
probabilities toward the mean. That accidentally helped reverse-FLB longshots
in A-League-W, but in Top-5 it forced 2,517 bets at **avg odds 6.56** straight
into the most overpriced segment of Bet365's book.

### Proper walk-forward log-odds residual model (expanding by season)

Fitting `logit_c = log(p_mkt_c) + delta_c + X @ w_c` (`l2 = 1000`, standardized
pre-match features, trained strictly on earlier seasons) eliminates the
blow-up and tests each feature individually against Bet365 pre-closing
(`n = 6,020`, 2023-24+):

| Model / feature | dLL vs Bet365 pre | t (LL) | dBrier | Bets (EV > 2%) |
|---|---:|---:|---:|---:|
| DeepSeek linear Elo 20% | `+0.00467` | — | `+0.00257` | 2,517 (`-21.81%`) |
| `bias_only` | `-0.00025` | `-1.12` | `-0.00011` | 0 |
| `elo_diff` (log-odds) | `-0.00014` | `-0.59` | `-0.00007` | 0 |
| `gd_diff` | `-0.00019` | `-0.85` | `-0.00008` | 0 |
| `pts_diff` | `-0.00017` | `-0.73` | `-0.00008` | 0 |
| `rest_diff` | `-0.00027` | `-1.14` | `-0.00013` | 1 (`-100%`) |
| `sot_diff` | `-0.00043` | `-1.77` | `-0.00020` | 0 |
| `sh_diff` | `-0.00045` | `-1.85` | `-0.00020` | 0 |
| **`shots_and_sot`** | **`-0.00051`** | **`-1.94`** | **`-0.00023`** | **0** |
| `all_6` | `-0.00042` | `-1.44` | `-0.00025` | 4 (`-27.5%`) |

### `shots_and_sot` across benchmarks, seasons and leagues

| Benchmark | n | dLL | t (LL) | dBrier |
|---|---:|---:|---:|---:|
| Bet365 pre-closing | 6,020 | `-0.00051` | `-1.943` | `-0.00023` |
| Market Avg pre-closing | 6,020 | `-0.00054` | `-2.085` | `-0.00024` |
| Pinnacle pre-closing | 4,406 | `-0.00052` | `-2.178` | `-0.00020` |
| Market Avg **closing** | 6,020 | `-0.00030` | `-1.425` | `-0.00011` |

- **By season (vs Bet365 pre):** negative (better) in all 4 seasons: `2023`
  `-0.00057`, `2024` `-0.00076`, `2025` `-0.00039`, `2026` `-0.00006`.
- **By league (vs Bet365 pre):** better in 4 of 5 leagues (`epl -0.00092`,
  `bundesliga -0.00106`, `serie_a -0.00089`, `la_liga -0.00035`); worse in
  `ligue_1` (`+0.00085`).

### Honest verdict

This fixes the architecture (`+0.00467` worse → `-0.00051` better, a **0.00518
log-loss swing**) and shows a modest, consistent hint that rolling shots and
SOT differentials carry a tiny piece of pre-match signal that partially fades
(~41%) by closing. **It is NOT yet a proven standalone betting edge:**
`shots_and_sot` is borderline after multiple feature checks, triggers **0 bets
at EV > 2%** against Bet365's overround, and still needs untouched forward
validation on live prices.

