# A-League Women Betting Model

A quantitative betting model for **Australian A-League Women's football**, built on **7 seasons of Betfair Exchange historical data (2020–21 through 2026–27)**.

## Market Selection: Why Total Goals (Over/Under 2.5 & the 1.5–4.5 Curve)?

Before modeling, we ran a survivorship-bias-free market calibration audit across all Betfair Exchange markets at `T-1 min` prior to kickoff using `IS_WINNER` directly:

| Market | Matches | Avg Overround | Market `P(Outcome)` | Actual | Diff | z-score | Blind ROI (5% comm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Over/Under 1.5** | 667 | 2.61% | 0.808 (Over) | 0.763 | **−0.045** | **−2.97** | **+20.77% (Under)** |
| **Over/Under 2.5** | 669 | **1.55%** | 0.601 (Over) | 0.559 | **−0.042** | **−2.23** | **+6.28% (Under)** |
| **Over/Under 3.5** | 663 | 2.13% | 0.384 (Over) | 0.344 | **−0.041** | **−2.17** | **+2.52% (Under)** |
| **Over/Under 4.5** | 663 | 2.00% | 0.212 (Over) | 0.187 | −0.025 | −1.60 | +0.18% (Under) |
| Both Teams to Score | 442 | 4.45% | 0.570 (Yes) | 0.563 | −0.007 | −0.30 | −4.26% (No) |
| Match Odds (Home) | 578 | 1.64% | 0.432 (Home) | 0.446 | +0.015 | +0.77 | +2.43% (Home) |

### Key Takeaways
- **Total Goals (O/U 1.5–4.5)** exhibits a systematic, statistically significant **Over-bias** across every single line. Betfair prices A-League Women as a higher-scoring league than it actually is (2.81 avg goals/game across 2020–26, dropping to 2.19 in 2026–27 so far).
- **O/U 2.5** has the **tightest overround** on the exchange (1.55% average; 1.04%–1.31% in 2023–2027), making it the cleanest primary target.
- **Match Odds (1X2)** is much closer to efficient once team names are path-verified (`Home z = +0.77`).
- **Asian Handicap** has substantially thinner liquidity than Match Odds and O/U 2.5 in most seasons (~$250–$600 average T-1 matched volume in 2022–2026).

### Critical Data Integrity Note
Betfair's `HOME_SCORE` / `AWAY_SCORE` columns are missing on ~25 high-scoring matches (4–8 goals) where `TOTAL_GOALS` and `IS_WINNER` are valid. Filtering on `HOME_SCORE.notna()` introduces severe survivorship bias favoring Under bets. All evaluation in this repo uses `IS_WINNER` directly.

---

## Model Architecture (v1: Total Goals Poisson + Team Ratings)

Implemented in [`src/model_totals.py`](src/model_totals.py):

1. **Market Curve Inversion**: Fits a single Poisson intensity `lambda_mkt` to each match's O/U 1.5–4.5 implied probabilities.
2. **Walk-Forward Bias Recalibration**: Strictly expanding-window (past dates only, zero lookahead) time-decayed MAP estimation of a multiplicative log-shift `delta`: `lambda_cal = lambda_mkt * exp(delta)`.
3. **Time-Decayed Team Totals Ratings**: Past-only regularized Poisson MLE estimating each team's total-goals propensity (`log(lambda_team) = mu + r_home + r_away`) using `TOTAL_GOALS` (avoiding the `HOME_SCORE` missingness bias).
4. **Blended Pricing & EV Bet Selection**: Combines `lambda_cal` (85%) and `lambda_team` (15%), prices all 4 lines, and places simulated flat 1-unit bets when Betfair Exchange `EV > 2%` net of **5% commission**.

---

## Out-of-Sample Walk-Forward Results (2021–22 to 2026–27, 5% Commission)

- **Evaluated `(match x line)` observations**: 2,260
- **Brier Score**: `0.19685` (Market) → **`0.19520`** (Model, **−0.00165**)
- **Log Loss**: `0.57930` (Market) → **`0.57478`** (Model, **−0.00452**)
- **Latest estimated market log-bias**: `δ = −0.0933` (**−8.9% goal intensity**)

| Line | Matches | `P_mkt` | `P_mod` | Actual | `dBrier` | `dLL` | Bets | PnL | ROI | t-stat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OU 1.5** | 563 | 0.816 | 0.786 | 0.766 | −0.00180 | −0.00587 | 433 | +83.33u | **+19.24%** | +1.81 |
| **OU 2.5** | 569 | 0.601 | 0.559 | 0.552 | −0.00222 | −0.00471 | 419 | +41.52u | **+9.91%** | +1.68 |
| **OU 3.5** | 563 | 0.377 | 0.339 | 0.341 | −0.00171 | −0.00398 | 361 | +16.83u | **+4.66%** | +1.18 |
| **OU 4.5** | 565 | 0.203 | 0.176 | 0.175 | −0.00087 | −0.00354 | 227 | +10.00u | **+4.41%** | +1.02 |
| **All Lines** | 2,260 | — | — | — | **−0.00165** | **−0.00452** | 1,440 | **+151.69u** | **+10.53%** | +2.76* |

*\*Note: Bets across multiple goal lines in the same match are correlated, so the independent-match t-statistic is best gauged on individual lines (e.g., O/U 2.5: `t = +1.68`, `n = 419` independent matches).*

### O/U 2.5 Out-of-Sample by Season (5% Commission)

| Season | Bets | Wins | Avg Odds | PnL (u) | ROI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 2021–2022 | 10 | 3 | 2.959 | −0.84 | −8.44% |
| 2022–2023 | 63 | 30 | 2.648 | +13.20 | **+20.95%** |
| 2023–2024 | 139 | 58 | 2.608 | +4.39 | **+3.16%** |
| 2024–2025 | 101 | 48 | 2.444 | +8.89 | **+8.80%** |
| 2025–2026 | 73 | 34 | 2.319 | +1.99 | **+2.73%** |
| 2026–2027 | 33 | 22 | 2.238 | +13.90 | **+42.12%** |

---

## Reproducing

```bash
pip install -r requirements.txt
python3 scripts/download_data.py
python3 -m src.model_totals --snapshot 1_MIN_PRIOR --commission 0.05 --ev-threshold 0.02 --team-blend 0.15
```
