# A-League Women moneyline audit and double-chance backtest

**Date:** 2027-01-02  
**Research branch:** `research/model-improvements-2027-01-02`  
**Base working commit / backup:** `e4f3e48` (`backup/2027-01-02-before-edge-backtest`)

This is a research-only audit of the existing A-League Women models. **No live
A-League-W model, threshold, dashboard, workflow or odds source was changed.**
The historical evidence is positive and statistically meaningful on this fixed
sample, but it is not an independent forward validation. The appropriate use is
still **model-led, human-checked** for A-League Women, with position sizes that
survive the remaining model-selection and odds-source uncertainty.

## Bottom line

- The existing moneyline model made **328 bets over 558 out-of-sample matches**:
  **+123.679 units, +37.707% ROI, t = 2.499**, using Betfair 30-minute best
  back/lay prices and 5% commission.
- It was positive in five of six seasons, but **2024-25 lost 1.14%**. The last
  three full seasons returned **+25.617%** on 215 bets.
- The edge depends heavily on the **Elo overlay**. Removing Elo turns the
  result into **-18.567% ROI** on 42 bets and makes the probabilities worse than
  the market. Every tested Elo weight (10%, 20%, 30%) was positive.
- A corrected circular moving-block bootstrap (block length 10, 20,000
  replicates, each covering the full 328-bet history) gives a **95% ROI
  interval of +11.45% to +65.94%** and a **99.8%** bootstrap probability that
  ROI is positive.
- Those intervals are conditional on the **fixed fitted model and the bets it
  selected**. They do not capture parameter/model-selection uncertainty or the
  change to scores24 prices. With one negative season and multiple variants
  examined, +37.7% should not be read as a guaranteed expected return.
- The first double-chance test is also positive: **120 bets, +65.951 units,
  +54.959% ROI, t = 1.921**, average price 1.496. But it is lay-heavy, based on
  a small sample, and its bootstrap interval is wide: **+3.15% to +123.37%**
  (98.18% probability positive). Treat double chance as **exploratory**, not
  established.

## 1. Data and method

### Moneyline

- Source: the seven Betfair historical "All Markets" CSVs already used by the
  A-League-W repo (`aleague_w/data/raw/`), covering the seasons available in
  that dataset.
- Prices: **Betfair Exchange 30-minute-prior best back/lay prices**.
- Commission: **5%**.
- Evaluation: the existing walk-forward predictions in
  `aleague_w/reports/moneyline_predictions.csv`. There are **558 evaluation
  matches**, of which **328** have a non-PASS action.
- Model, as defined in `aleague_w/src/model_moneyline.py`:
  1. de-vig the market 1X2 with the power method;
  2. fit regularized log-odds corrections from strictly earlier matches;
  3. blend in an Elo rating (default **20%**);
  4. back or lay an outcome only when EV after commission exceeds the
     threshold (default **2%**).
- Default settings: `min_train=100`, `refit_every=10`, `prior_std=0.20`,
  `half_life_days=730`, `k_factor=12`, `home_adv=50`,
  `season_regress=0.35`, `ev_threshold=0.02`, `commission=0.05`.
- Baseline checks use the existing prediction file. The sensitivity audit
  re-runs the existing function with alternatives and reproduces the baseline
  exactly (328 bets, +123.679 units).
- The model code and its predictions were **not** modified by this audit.

### Double chance

- Source: Betfair `DOUBLE_CHANCE` market in the same raw files, with
  **30-minute-prior best back/lay prices**, settlement (`IS_WINNER`), and 5%
  commission.
- The three selections are Home or Draw (`X1`), Draw or Away (`X2`) and Home or
  Away (`W12`).
- Probabilities come from the existing walk-forward moneyline predictions:
  `X1 = p_H + p_D`, `X2 = p_A + p_D`, `W12 = p_H + p_A`, for both the model and
  the de-vigged market baseline.
- EV thresholds: **2%**. For backing:
  `EV = p*(odds-1)*(1-commission) - (1-p)`. For laying, the simulation stakes
  **1 unit of liability**: a successful lay returns `1/(lay_odds-1)` before
  commission, and a losing lay costs 1 unit.
- Only one best-EV selection is taken per event; events without all three
  outcomes, or without a moneyline prediction, are excluded.
- There are **540** `DOUBLE_CHANCE` events in the raw files; **527** also have a
  moneyline prediction. The proper-score comparison below uses those 527 events
  (1,581 binary outcome evaluations).

## 2. Moneyline results

### By season

| Season | Bets | Profit (u) | ROI | Win rate | Avg odds |
|---|---:|---:|---:|---:|---:|
| 2021-22 | 20 | +11.080 | +55.40% | 30.0% | 6.35 |
| 2022-23 | 70 | +49.386 | +70.55% | 25.7% | 7.62 |
| 2023-24 | 69 | +12.448 | +18.04% | 24.6% | 6.09 |
| 2024-25 | 76 | -0.870 | -1.14% | 22.4% | 5.37 |
| 2025-26 | 70 | +43.498 | +62.14% | 38.6% | 4.82 |
| 2026-27 (partial) | 23 | +8.137 | +35.38% | 26.1% | 8.04 |
| **All** | **328** | **+123.679** | **+37.71%** | **27.7%** | **6.13** |

The last three full seasons (2023-24, 2024-25, 2025-26) produced **+55.076
units on 215 bets, +25.617% ROI**.

### By action

| Action | Bets | Profit (u) | ROI | t-stat |
|---|---:|---:|---:|---:|
| BACK_A | 135 | +69.895 | +51.77% | 1.772 |
| BACK_H | 191 | +53.145 | +27.82% | 1.774 |
| LAY_D | 2 | +0.639 | +31.94% | 119.0 (meaningless n=2) |

Both main back actions are positive, but neither has an individual t-statistic
above 2. The sample is concentrated in **away underdog backs**, and the two
lay-draw bets are too few to support any lay conclusion.

### Proper scores

| Metric | Model | Market |
|---|---:|---:|
| Brier score | 0.59893 | 0.60106 |
| Log loss | 1.00336 | 1.01056 |

The model is only modestly better than the market on proper scores. That is
consistent with a small incremental signal, not a large information edge.

### Bootstrap

- Corrected circular moving-block bootstrap, block length 10, 20,000
  replicates, sorted by date. Each replicate concatenates enough blocks to
  cover the full bet history rather than averaging a single block.
- 95% ROI interval: **+11.45% to +65.94%**.
- Probability that ROI is positive: **0.998**.

The interval supports a positive average return for this fixed set of bets, but
it is conditional on the model, parameters and bet selection that produced the
history. It does not correct for parameter/model selection, and it cannot say
whether the same edge will exist at scores24 prices. The result is encouraging
evidence, not an independent out-of-sample guarantee.

## 3. Parameter and timing sensitivity

The sensitivity runs re-fit the existing model under each alternative. They are
robustness checks on the **same historical outcomes**, not independent
confirmations.

| Variant | Bets | Profit (u) | ROI | t-stat | Model LL | Model Brier |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 328 | +123.679 | +37.71% | 2.499 | 1.00336 | 0.59893 |
| No Elo | 42 | -7.798 | -18.57% | -1.043 | 1.01229 | 0.60255 |
| Elo 10% | 209 | +90.680 | +43.39% | 2.096 | 1.00682 | 0.60038 |
| Elo 30% | 402 | +141.486 | +35.20% | 2.734 | 1.00147 | 0.59821 |
| EV 1% | 374 | +135.177 | +36.14% | 2.672 | 1.00336 | 0.59893 |
| EV 5% | 249 | +96.042 | +38.57% | 2.048 | 1.00336 | 0.59893 |
| EV 10% | 154 | +90.045 | +58.47% | 2.096 | 1.00336 | 0.59893 |
| Prior std 0.10 | 299 | +117.895 | +39.43% | 2.396 | 1.00252 | 0.59823 |
| Prior std 0.30 | 353 | +131.648 | +37.29% | 2.627 | 1.00397 | 0.59941 |
| No commission | 452 | +150.809 | +33.37% | 2.750 | 1.00336 | 0.59893 |
| Refit every match | 327 | +125.782 | +38.47% | 2.543 | 1.00344 | 0.59891 |
| Fixed draw | 312 | +101.382 | +32.49% | 2.096 | 1.00598 | 0.59974 |
| No season regression | 310 | +109.452 | +35.31% | 2.275 | 1.00438 | 0.59938 |
| 60-minute snapshot | 328 | +116.162 | +35.42% | 2.347 | — | — |
| 1-minute snapshot | 344 | +100.944 | +29.34% | 2.160 | — | — |
| Market baseline (LL / Brier) | — | — | — | — | 1.01056 | 0.60106 |

Key observations:

- **Elo is essential to the current result.** `no_elo` loses and is worse than
  the market on both proper scores. With Elo at 10%, 20% or 30%, returns remain
  positive.
- **Thresholds do not appear to be the whole story.** Lower and higher EV
  thresholds, prior strengths, refit frequency, draw mode, commission
  assumptions and snapshot timing all keep the ROI positive.
- This is encouraging for parameter robustness, but note that the `EV 10%`
  variant's +58.5% ROI comes from only 154 bets and remains a selection on the
  same data. Do not promote the best-looking variant.
- The market baseline's proper scores are worse than the model, but the margin
  is small enough that a few bad seasons or a different price source could
  erase it.

## 4. Double-chance results

### Headline

| Metric | Value |
|---|---:|
| Bets | 120 |
| Profit | +65.951 units |
| ROI | **+54.959%** |
| t-stat | 1.921 |
| Win rate | 25.83% |
| Average odds | 1.496 |
| Bootstrap 95% ROI interval | **+3.15% to +123.37%** |
| Bootstrap probability ROI > 0 | 0.9818 |

### By season

| Season | Bets | Profit (u) | ROI | Avg odds |
|---|---:|---:|---:|---:|
| 2022-23 | 29 | +35.520 | +122.48% | 1.901 |
| 2023-24 | 31 | +2.945 | +9.50% | 1.207 |
| 2024-25 | 27 | +5.571 | +20.63% | 1.334 |
| 2025-26 | 20 | +16.125 | +80.62% | 1.329 |
| 2026-27 (partial) | 13 | +5.790 | +44.54% | 1.878 |

### By action

| Action | Bets | Profit (u) | ROI | t-stat |
|---|---:|---:|---:|---:|
| BACK_X1 | 6 | +2.871 | +47.85% | 0.697 |
| BACK_X2 | 4 | -4.000 | -100.00% | — |
| LAY_X1 | 53 | +40.229 | +75.90% | 1.403 |
| LAY_X2 | 57 | +26.851 | +47.11% | 1.452 |

The 120 bets are effectively **two lay strategies** (`LAY_X1` and `LAY_X2`)
plus ten tiny back bets. The average prices shown for the lays are the lay
selection odds; the liability-staked return means a small number of successful
lays can look very profitable, while one loss costs the full unit. This is a
tail-risk profile, not a smooth edge.

### Proper scores on derived double-chance probabilities

| Metric | Model | Market |
|---|---:|---:|
| Brier score | 0.19963 | 0.20037 |
| Log loss | 0.58587 | 0.58866 |

The market baseline uses the de-vigged 1X2 probabilities converted to
double-chance probabilities. It has **zero qualifying bets** at a 2% EV
threshold against the DOUBLE_CHANCE prices, so there is no meaningful
market-only ROI comparison here. That does not mean the model is proven; it
means the test needs a market baseline with comparable pricing/timing or a
different baseline definition.

### Limitations

- Only **120 bets** and **527 matches** of double-chance coverage.
- The test did not explore DC thresholds, snapshot timing, commission or
  separate holdout seasons. It is a single exploratory configuration.
- The strong result comes from **laying at short odds around 1.16-1.29**. Such
  strategies can show a high hit rate and large ROI until a losing run; the
  bootstrap reflects that uncertainty.
- The 20,000-replicate block bootstrap is conditional on the fixed fitted model
  and selected bets; it is a guide, not a substitute for independent data or a
  parameter-selection audit.
- Live prices now come from scores24, not Betfair. The historical prices and
  commission model may not match what is actually available.

## 5. Interpretation

This is the strongest of the three researched areas, but it is not yet a
reliable "print money" result.

1. **A-League Women is the right league to prioritise the model.** Its
   moneyline model is market-anchored, has a positive walk-forward record, and
   its edge depends on Elo rather than pure goal-model guesswork.
2. **Do not over-trust the headline.** The bootstrap is positive but conditional
   on the fitted model and selected bets. One full season was negative, and the
   individual action t-statistics are weak. The model should be used with
   position sizes and human sanity checks that can survive being wrong.
3. **Double chance needs a forward test.** The result is positive and worth
   following, but 120 bets cannot justify a major policy change or larger
   stakes. Track it as a paper strategy first.
4. **The live system should stay unchanged** until a forward-tested version on
   the actual scores24 prices beats these baselines and survives the same
   robustness checks.

## 6. Recommended next tests

1. **Forward ledger on scores24.** Record timestamp, fixture, price source,
   selection, stake, result and closing price. Run the existing model without
   changes and compare actual fills to Betfair history.
2. **Event-level bootstrap and permutation tests.** Resample matches/events,
   not just bets, and preserve season clusters. Check whether the result
   survives a no-skill simulation that preserves the odds distribution.
3. **DC sensitivity.** Test EV thresholds, 60/30/1-minute snapshots, commission
   and liability sizing. Separate the back and lay results and examine worst
   losing runs and drawdown.
4. **Nested model selection.** Choose parameters only on seasons before the
   evaluation season, so the reported edge is not the best of many variants.
5. **Keep top-five work separate.** A-League-W's positive history does not
   validate the top-five goals model, and the top-five market-anchored test is
   reported separately in `TOP5_MARKET_ANCHORED_REPORT.md`.

## Reproducibility

The audit script is `research/aleague_w_audit.py`; its output is
`research/aleague_w_audit.json`. Example:

```bash
PYTHONPATH="$TEMP/alw-deps" python research/aleague_w_audit.py \
  --out research/aleague_w_audit.json
```

Inputs are the existing `aleague_w/reports/moneyline_predictions.csv` and the
seven Betfair CSVs under `aleague_w/data/raw/`. No live source file was edited.

---

## 7. Addendum & corrections (2027-01-02 independent audit)

Re-auditing the existing predictions (`research/aleague_w_ablation.py`,
`research/aleague_w_ablation.json`) found **two important corrections** to the
interpretation above:

### Correction 1 — The historical edge is NOT driven by Elo

Sections 2–3 above stated *"The edge depends heavily on the Elo overlay."*
While removing the 20% blend (`no_elo`) does lose money, a **flat-prior
ablation and 500-shuffle permutation test** show that Elo itself adds no
statistically significant skill beyond shrinking probabilities toward a flatter
prior:

| Model (558 matches) | Log loss | Brier | Proxy ROI (3% overround, 5% comm) |
|---|---:|---:|---:|
| Market (`p_mkt`) | 1.01056 | 0.60106 | — |
| `p_cal` (no Elo) | 1.01229 | 0.60255 | — |
| `p_elo` alone | 1.01892 | 0.61333 | — |
| `p_cal` + 20% **flat prior** `[0.42, 0.21, 0.37]` (zero team info) | **1.00348** | 0.59912 | **+34.83%** (n=366, t=+2.42) |
| `p_cal` + 20% **real Elo** | 1.00336 | 0.59893 | +37.42% (n=306, t=+2.27) |

- **500-shuffle permutation test** (randomly shuffling `p_elo` across matches):
  - Log loss: real `1.00336` vs shuffled mean `1.00426` (**p = 0.258**).
  - Proxy ROI: real `+37.42%` vs shuffled mean `+34.13%`, 95% shuffled CI
    `[+27.35%, +41.18%]` (**p = 0.158**).
- **Real mechanism:** reverse favourite-longshot bias / market overconfidence
  in the thin Betfair Exchange sample (`p_mkt < 0.12` won `13.8%` vs implied
  `8.8%`; `p_mkt` in `[0.45, 0.60)` won `45.1%` vs implied `52.2%`; in-sample
  temperature scale `gamma = 0.712`). The 20% Elo blend worked primarily as a
  compression operator toward the mean.
- **Concentration & drawdown:** max drawdown is **21.74 units**; the **top 5
  winning bets** (`@26.0`, `@12.0`, `@12.0`, `@11.5`, `@11.0`) account for
  **+64.12u (51.8% of total profit)**. The `[2.5, 4.0)` odds bucket lost
  **-2.41u (-3.0% ROI)** on 79 bets.

### Correction 2 — Double-chance lay interpretation was reversed

Section 4 described `LAY_X1` / `LAY_X2` at `1.16–1.29` as *"a high hit rate
and large ROI until a losing run."* With 1 unit of **liability** staked in
`aleague_w_audit.py` (`win_amt = 1 / (l - 1)`):

- Laying `X1` (Home or Draw) at `1.164` is mathematically equivalent to **backing
  the Away underdog at ~7.10 odds** — a low-hit-rate, longshot-payout bet
  (actual `LAY_X1` hit rate was **20.75%**, NOT high).
- Double chance is therefore **not an independent second edge**; it expresses
  the same underdog-compression exposure as `BACK_A` / `BACK_H`.

### Implication for live scores24 odds

Because the Betfair Exchange edge appears to be driven by thin-market
probability compression and a handful of longshot upsets rather than Elo skill,
**it should not be assumed to transfer to scores24 bookmaker odds** without
forward validation.

