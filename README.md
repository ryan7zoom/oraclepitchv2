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

`.github/workflows/daily_dashboard.yml` runs every day at **04:00 UTC**:
1. Updates match data via `engine.data.update`
2. Runs `python -m engine.v2.shots_run --days 3`
3. Fetches scores24 trends + odds into `data/scores24/trends_latest.json`
   (non-blocking step; also runs on manual `workflow_dispatch`)
4. Commits updated `data/` and `docs/index.html` to `main` (auto-publishing to GitHub Pages)

## Scores24 trends + odds feed (AI handoff)

The scores24 data layer is implemented: `engine/v2/scores24.py` fetches every
trend and decimal odd for the six target leagues (top five European leagues +
Saudi Pro League) with a rolling next-24-hour window displayed in UTC+8.
`data/scores24/trends_latest.json` holds the latest snapshot.

The remaining work — the edge layer / model upgrade over every trend market —
is written up for Gemini in:

- [`S24_TRENDS_HANDOFF.md`](S24_TRENDS_HANDOFF.md) — findings, schema, endpoint
  facts, mapping to the current model and open decisions
- [`GEMINI.md`](GEMINI.md) / [`AGENTS.md`](AGENTS.md) — instructions for agents
- [`GEMINI_PROMPT.md`](GEMINI_PROMPT.md) — ready-to-send prompt
