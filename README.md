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
- Raw-only scrape: **A-League Men** (`aleague_men`; no model/edge math)
- Separate model: **A-League Women** (merged from A-League-W; see below)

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
python tests/test_scores24_predictions.py
python tests/test_aleague_men.py
```

---

## Automation

`.github/workflows/daily_dashboard.yml` runs every day at **04:00 UTC** (and on manual `workflow_dispatch`):
1. Updates match data via `engine.data.update`
2. Fetches scores24 trends + odds into `data/scores24/trends_latest.json` (non-blocking)
3. Scores every trend row for edge via `engine.v2.scores24_edge` into `data/scores24/edge_latest.json` (non-blocking)
4. Fetches A-League Men's **raw selections + trends** into `data/scores24/aleague_men_latest.json` (non-blocking, no model math)
5. Runs the unchanged A-League-W totals + moneyline pipeline inside `aleague_w/` (non-blocking)
6. Fetches scores24 editorial prediction pages into `data/scores24/predictions_latest.json` (non-blocking)
7. Runs `python -m engine.v2.shots_run --days 3`, embedding the grouped trend menus, collapsed prediction panels, A-League Men raw cards and A-League Women picks into `docs/index.html`
8. Copies the full A-League-W dashboard to `docs/aleague-w/` and commits updated data/docs to `main` (auto-publishing to GitHub Pages)

## Scores24 trends + edge engine

- **`engine/v2/scores24.py`** — fetches every trend and S24 decimal odd for the six target leagues (top five European leagues + Saudi Pro League) in a rolling 24-hour window displayed in UTC+8 (`data/scores24/trends_latest.json`).
- **`engine/v2/count_model.py`** — opponent-adjusted Negative Binomial MLE for `corners`, `yellow_cards`, `offsides`, `shots`, and `sot`, fitting separate team (`alpha_team`) and match-total (`alpha_total`) dispersion parameters and filtering zero-filled missing ESPN box scores (Saudi).
- **`engine/v2/scores24_edge.py`** — normalizes and prices all 50+ scores24 prediction codes across `goals_ft` (Dixon-Coles MLE), `goals_ht1`/`goals_ht2` (league-split Poisson), `sot`, `corners`, `yellow_cards`, and `offsides`, outputting `data/scores24/edge_latest.json` and `data/scores24/edge_backtest.json`. Fouls are honestly flagged as `unmodeled` (`no_historical_data`).
- **Odds caveat:** prices in the JSON feed are **S24 decimal odds**, not a specific bookmaker quote. Always verify your bookmaker meets or beats `min_book_odds` before staking.
- **Trend menus:** every match's trends are separated into collapsed-by-default
  category menus (`Match Result`, `Double Chance`, `Goals`, `Handicap`, `Both Teams
  To Score`, `Shots on Target`, `Corners`, `Cards`, `Offsides`, `Fouls`, `Correct
  Score`) inside each card. Each category opens independently.

```bash
python -m engine.v2.scores24_edge --in data/scores24/trends_latest.json --out data/scores24/edge_latest.json --bt-out data/scores24/edge_backtest.json
python tests/test_scores24_edge.py
```

## A-League Men — raw selections and trends

- **`engine/v2/aleague_men.py`** scrapes the Australian men's league
  (`australia-a-league`) on the same rolling 24-hour window into its own raw
  snapshot: `data/scores24/aleague_men_latest.json`.
- It is **not** passed to the edge engine: no fair odds, signal, EV or value
  badge. The card shows only **Selection / Odds** tables and the normal
  Prediction panel.
- The top bar gets a data-driven **A-League Men** chip immediately before
  A-League Women. Fixtures appear on the same date/league filters and "All
  leagues" view.

```bash
python -m engine.v2.aleague_men --out data/scores24/aleague_men_latest.json
python tests/test_aleague_men.py
```

## scores24 editorial prediction pages

- **`engine/v2/scores24_predictions.py`** fetches the editorial prediction page
  for every current fixture (same rolling window as the trends feed, plus
  A-League Women fixtures with live odds and A-League Men fixtures) and writes
  `data/scores24/predictions_latest.json`.
- **`engine/v2/prediction_view.py`** renders one **Prediction** block per match,
  collapsed by default and placed above the grouped trend menus. It contains the editor
  pick, form, injuries/suspensions, predicted lineups, goals/corners/cards/
  player-prop analysis, high-risk and safer bets, the main risk and the summary.
- The fetch is the non-blocking daily workflow step **1e**. The panel content is
  external editorial analysis, not an OraclePitch model probability or edge
  calculation.

```bash
python -m engine.v2.scores24_predictions \
  --trends data/scores24/trends_latest.json \
  --a-league-odds aleague_w/data/live_odds.json \
  --a-league-men data/scores24/aleague_men_latest.json \
  --out data/scores24/predictions_latest.json
python tests/test_scores24_predictions.py
```

Background handoff notes remain in [`S24_TRENDS_HANDOFF.md`](S24_TRENDS_HANDOFF.md),
[`S24_PREDICTIONS_HANDOFF.md`](S24_PREDICTIONS_HANDOFF.md), [`GEMINI.md`](GEMINI.md),
[`ALEAGUE_MEN_HANDOFF.md`](ALEAGUE_MEN_HANDOFF.md), and [`AGENTS.md`](AGENTS.md).

## A-League Women (merged from A-League-W)

The original [`A-league-W`](https://github.com/ryan7zoom/A-league-W) repository is
preserved verbatim under [`aleague_w/`](aleague_w/). Its model code, CLI flags and
calculation logic were not modified. It contains:

- `src/model_totals.py` — goal totals (Over/Under) walk-forward model
- `src/model_moneyline.py` — 1X2 moneyline walk-forward model
- `scripts/download_data.py` — Betfair Exchange history download
- `scripts/fetch_scores24_odds.py` — live 1X2/main-total odds from scores24 (S24)
- `scripts/build_dashboard.py` — its original standalone dashboard payload

How it is integrated:

- `engine/v2/aleague_w_view.py` reads `aleague_w/docs/dashboard_data.json` and
  renders the A-League Women fixtures in **the same card/table style** as
  OraclePitch, inside `docs/index.html`, below the scores24 edge picks. This is
  presentation only; all probabilities/fair odds/EV values come from the
  A-League-W payload. Where a scores24 prediction page exists, the collapsed
  Prediction panel is attached by `fixture_id`; the legacy standalone page under
  `docs/aleague-w/` is unchanged.
- The full original A-League-W dashboard is also published at
  `docs/aleague-w/index.html`, linked from the section header.
- `daily_dashboard.yml` step **1d** runs the original pipeline from
  `working-directory: aleague_w` with the original tuned CLI flags, then copies
  its docs to `docs/aleague-w/`. Live odds now come from scores24
  (`scripts/fetch_scores24_odds.py`); OddsPapi and its API-key secret are no
  longer used.

Local commands from inside `aleague_w/` (same as the original repo):

```bash
python -m src.model_totals --snapshot 30_MIN_PRIOR --devig power --commission 0.05 --ev-threshold 0.02 --team-blend 0.35
python -m src.model_moneyline --snapshot 30_MIN_PRIOR --devig power --commission 0.05 --ev-threshold 0.02 --elo-blend 0.20 --k-factor 12 --season-regress 0.35 --draw-mode mkt_cal
```
