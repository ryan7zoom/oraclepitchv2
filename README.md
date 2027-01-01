# OraclePitch

OraclePitch is a focused daily football analytics dashboard built specifically for **Team Shots (Over)** and **Team Shots on Target (Over)** across six leagues. It replaces broad, noisy multi-market betting guesses with a single, properly calibrated, opponent-adjusted Negative Binomial MLE model backed by **10,184+ historical matches** (~100% shots & SOT coverage).

- **Live dashboard (GitHub Pages):** https://ryan7zoom.github.io/oraclepitchv2/ (built to [`docs/index.html`](docs/index.html))
- **Latest predictions JSON:** [`data/v2/shots_latest.json`](data/v2/shots_latest.json)
- **Backtest evidence:** [`data/v2/shots_backtest.json`](data/v2/shots_backtest.json)

> Predictions are probability estimates for research and comparison, not guarantees. Always compare **Fair** decimal odds (`1 / probability`) against your bookmaker's price and skip bets priced below fair value.

---

## Why Shots & SOT Over?

Walk-forward testing across 5 European leagues (2025+, n = 5,014 team performances) showed:

- **Main 1X2 / O/U 2.5 / AH -0.5 markets** are too sharp to beat against Pinnacle closing odds.
- **Team Shots** carries **more than 2x the predictive signal** of Corners over a naive baseline (`-0.0818` vs `-0.0386` log loss gain), and **Team Shots on Target** is a strong #2 (`-0.0590`).
- **Over-only workflow:** Because many soft books (such as Sportsbet.io) only offer Overs on team shots/SOT, the dashboard focuses strictly on calibrated Over ladders and highlights **Strong Over Candidates** where:
  - Model probability is **>= 65%**, AND
  - The team cleared the line in **>= 60%** of its last 10 matches, AND
  - The opponent allowed over the line in **>= 60%** of its last 10 matches.

---

## Current Model

### Primary: Team Shots & SOT Over ([`engine/v2/shots_model.py`](engine/v2/shots_model.py))
- **Pure-NumPy opponent-adjusted Poisson MLE** jointly fitting:
  - League scoring/volume baseline (`mu`)
  - Home advantage (`hfa`)
  - Team shooting rate (`attack`) and opponent volume allowed (`allowed`)
  - Exponential time decay and ridge regularization
- **Per-league fitted Negative Binomial dispersion** (`alpha`), replacing the old hardcoded values (`0.10` / `0.06` were 2x–10x too high; true values are ~`0.029–0.048` for Shots and ~`0.000–0.015` for SOT).
- **Walk-forward tuned defaults:**
  - Shots: `half_life_days = 150`, `ridge = 25.0`
  - SOT: `half_life_days = 240`, `ridge = 25.0`

### Secondary: Goals Dixon-Coles MLE ([`engine/v2/dc_mle.py`](engine/v2/dc_mle.py) & [`engine/v2/goals.py`](engine/v2/goals.py))
Retained for reference, tests, and match context. Switching from the old ad-hoc goals/Elo/stretch blend to a jointly fitted Dixon-Coles MLE improved 1X2 log loss across all 6 leagues (`0.9815` -> `0.9744` overall; EPL gap to closing market cut by 68%, from `+0.0095` to `+0.0030`).

---

## Supported Leagues

- English Premier League (`epl`)
- Spanish La Liga (`la_liga`)
- German Bundesliga (`bundesliga`)
- Italian Serie A (`serie_a`)
- French Ligue 1 (`ligue_1`)
- Saudi Pro League (`saudi`)

---

## Dashboard (`docs/index.html`)

Generated daily by [`engine/v2/shots_run.py`](engine/v2/shots_run.py) using a clean **Material Design carded UI** with:
- Light / dark mode toggle
- KPI summary cards (upcoming matches, strong Over picks, walk-forward bias)
- Interactive league filter chips
- **Strong Over Candidates** table at the top
- Per-match rounded cards with Home/Away Shots & SOT Over ladders (`Prob`, `Fair`, `For`, `Opp`)
- **Walk-forward Backtest** card showing out-of-sample calibration and log loss

---

## Quick Start

```bash
git clone https://github.com/ryan7zoom/oraclepitchv2.git
cd oraclepitchv2

python -m pip install -r requirements.txt
python -m engine.data.update
python -m engine.v2.shots_run --days 3
```

Open `docs/index.html` in a browser.

## Common Commands

Run the Shots & SOT backtest only:
```bash
python -m engine.v2.shots_run --backtest-only
```

Run the goals model backtest:
```bash
python -m engine.v2.backtest --from-season 2025
```

Run tests:
```bash
python tests/test_shots_model.py
python tests/test_v2.py
python tests/test_model.py
python tests/test_trends.py
python tests/test_football_data_co_uk_source.py
```

---

## Automation

`.github/workflows/daily_dashboard.yml` runs every day at **04:00 UTC** (and on manual `workflow_dispatch`):
1. Updates match data via `engine.data.update`
2. Fetches scores24 trends + odds into `data/scores24/trends_latest.json` (non-blocking)
3. Scores every trend row for edge via `engine.v2.scores24_edge` into `data/scores24/edge_latest.json` (non-blocking)
4. Runs `python -m engine.v2.shots_run --days 3`, embedding the Scores24 Trend Edge Picks into `docs/index.html`
5. Commits updated `data/` and `docs/index.html` to `main` (auto-publishing to GitHub Pages)

## Scores24 trends + edge engine

- **`engine/v2/scores24.py`** — fetches every trend and S24 decimal odd for the six target leagues (top five European leagues + Saudi Pro League) in a rolling 24-hour window displayed in UTC+8 (`data/scores24/trends_latest.json`).
- **`engine/v2/count_model.py`** — opponent-adjusted Negative Binomial MLE for `corners`, `yellow_cards`, `offsides`, `shots`, and `sot`, fitting separate team (`alpha_team`) and match-total (`alpha_total`) dispersion parameters and filtering zero-filled missing ESPN box scores (Saudi).
- **`engine/v2/scores24_edge.py`** — normalizes and prices all 50+ scores24 prediction codes across `goals_ft` (Dixon-Coles MLE), `goals_ht1`/`goals_ht2` (league-split Poisson), `sot`, `corners`, `yellow_cards`, and `offsides`, outputting `data/scores24/edge_latest.json` and `data/scores24/edge_backtest.json`. Fouls are honestly flagged as `unmodeled` (`no_historical_data`).
- **Odds caveat:** prices in the JSON feed are **S24 decimal odds**, not a specific bookmaker quote. Always verify your bookmaker meets or beats `min_book_odds` before staking.

```bash
python -m engine.v2.scores24_edge --in data/scores24/trends_latest.json --out data/scores24/edge_latest.json --bt-out data/scores24/edge_backtest.json
python tests/test_scores24_edge.py
```

Background handoff notes remain in [`S24_TRENDS_HANDOFF.md`](S24_TRENDS_HANDOFF.md), [`GEMINI.md`](GEMINI.md), and [`AGENTS.md`](AGENTS.md).
