# A-League Women Quantitative Betting Model

A walk-forward quantitative betting system for **Australian A-League Women's football** built on **7 seasons of Betfair Exchange historical data (2020–21 through 2026–27)**.

**Live GitHub Pages Dashboard:** `https://ryan7zoom.github.io/A-league-W/`  
*(Enable GitHub Pages → Source: **GitHub Actions** once in repo Settings; the workflow in `.github/workflows/update_dashboard.yml` refreshes data, runs both models, rebuilds `docs/index.html`, and deploys automatically on manual dispatch or every Tuesday at 06:00 UTC.)*

---

## Flagship Portfolio (Strictly Out-of-Sample, 5% Betfair Commission)

Combining our two uncorrelated engines (**match-level PnL correlation `r = +0.0513`**):

| Sleeve | Matches | `Δ Log Loss` | `Δ Brier` | Bets | PnL (u) | ROI | t-stat |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **O/U 1.5 Goals** (`Totals v2`) | 568 | −0.00738 | −0.00219 | 428 | +116.51u | **+27.22%** | +2.47 |
| **O/U 2.5 Goals** (`Totals v2`) | 571 | −0.00601 | −0.00297 | 428 | +49.60u | **+11.59%** | +1.98 |
| **Moneyline 1X2** (`Elo 20%`) | 546 | −0.00339 | −0.00133 | 285 | +106.15u | **+37.25%** | +2.31 |
| **Flagship Combined** | — | — | — | **1,141** | **+272.26u** | **+23.86%** | **+3.86** |

- **Max Drawdown (Flagship, flat 1u):** `32.60u` (**8.4× Return / MaxDD**)
- **Positive in 6 out of 6 out-of-sample seasons:**
  - `2021–2022`: **+4.37u (+8.93%)**
  - `2022–2023`: **+109.06u (+56.22%)**
  - `2023–2024`: **+4.04u (+1.17%)**
  - `2024–2025`: **+39.71u (+15.21%)**
  - `2025–2026`: **+71.31u (+33.96%)**
  - `2026–2027`: **+43.76u (+53.37%)**

*(Additional Totals lines: `O/U 3.5` +11.64u / +3.00%, `O/U 4.5` −2.45u / −0.81%.)*

---

## Key Research Findings

1. **Structural Over-Bias in Totals:** Across all 39 Betfair market types, the top statistically significant mispricings are `O/U 1.5` (`z = +3.24`), `O/U 2.5` (`z = +2.20`), and `O/U 3.5` (`z = +2.11`). Latest model estimate: Betfair overprices goal intensity by **~8.7% (`δ = −0.0908`)**.
2. **Execution Timing (`T-30 min` > `T-1 min`):** Sharp money pushes totals down in the final 30 minutes before kickoff. Executing at `T-30 min` improves both Log Loss and ROI on Totals v2.
3. **Moneyline Parity & Elo Shrinkage:** Pure log-odds bias calibration fails on 1X2 (`−8.25%`), but blending **20% expanding-window Elo** with the market cuts Log Loss by **−0.00339**, achieves **6/6 winning seasons**, and stays strongly profitable even when extreme longshots are capped (`odds <= 10.0`: **+73.00u, +28.08%, t = +2.08**).
4. **7/7 Seasons of Negative Draw Bias:** Actual draw rate trails Betfair-implied `P(Draw)` in every single season (`0.222` implied vs `0.201` actual, `−2.16 pp`).
5. **Data Integrity Protections:**
   - All outcomes use `IS_WINNER` directly (never filtering on `HOME_SCORE.notna()`, which drops ~25 high-scoring matches and creates fake Under bias).
   - Never uses `TOTAL_MATCHED_VOLUME` as a feature (it includes in-play trading and leaks low-scoring matches).
6. **Tested & Rejected Features (kept clean!):**
   - `Negative Binomial` overdispersion (`Fano = 1.067`, `LRT = 1.39` — pure Poisson is better calibrated).
   - `early_decay` / `is_oct_nov` / `log_min_rest` — hurt out-of-sample walk-forward Log Loss vs simpler `Totals v2`.

---

## Reproducing Locally

```bash
pip install -r requirements.txt
python3 scripts/download_data.py
python3 -m src.model_totals --snapshot 30_MIN_PRIOR --commission 0.05 --ev-threshold 0.02 --team-blend 0.35
python3 -m src.model_moneyline --snapshot 30_MIN_PRIOR --commission 0.05 --ev-threshold 0.02 --elo-blend 0.20
python3 scripts/build_dashboard.py
```

Open `docs/index.html` in any browser to inspect the interactive Material UI dashboard.
