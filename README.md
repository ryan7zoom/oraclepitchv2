# OraclePitch

OraclePitch is a Python application that generates daily football match predictions for six major leagues. It combines historical match data, team strength, xG, injuries, and Monte Carlo simulations into an interactive dashboard and machine-readable JSON output.

The generated dashboard is [`docs/index.html`](docs/index.html), and the latest predictions are available in [`data/v2/latest.json`](data/v2/latest.json).

> Predictions are estimates for research and entertainment, not guarantees. Never risk money you cannot afford to lose.

## Features

- Win, draw, and away-win probabilities
- Goal, both-teams-to-score, and double-chance markets
- First-half and second-half markets
- Corner, shot, and shot-on-target simulations
- Correlated match-builder combinations
- Cross-match parlay suggestions
- Historical trend detection
- Pre-match prediction ledger and post-match grading
- Historical backtesting
- Optional bookmaker-consensus comparisons through The Odds API
- Daily GitHub Actions automation

## Supported leagues

- English Premier League
- Spanish La Liga
- German Bundesliga
- Italian Serie A
- French Ligue 1
- Saudi Pro League

Champions League fixtures and continental competitions are not currently included.

## How it works

The active `v2` pipeline is implemented primarily under [`engine/v2/`](engine/v2/):

1. [`engine/data/update.py`](engine/data/update.py) collects match results and upcoming fixtures.
2. [`engine/v2/power.py`](engine/v2/power.py) builds time-weighted team ratings with home/away and opponent-strength adjustments.
3. [`engine/v2/goals.py`](engine/v2/goals.py) combines recent xG, recent goals, ClubElo, local ratings, and injuries to estimate expected goals.
4. [`engine/v2/sim.py`](engine/v2/sim.py) runs 12,000 correlated simulated matches by default to estimate match and statistical markets.
5. [`engine/v2/builder.py`](engine/v2/builder.py) and [`engine/v2/parlays.py`](engine/v2/parlays.py) construct valid match combinations and cross-match parlays.
6. [`engine/v2/trends.py`](engine/v2/trends.py) validates repeatable patterns against pre-match historical data.
7. [`engine/v2/ledger.py`](engine/v2/ledger.py) records predictions before kickoff and grades them after full-time.
8. [`engine/v2/render.py`](engine/v2/render.py) generates the dashboard in `docs/index.html`.

The orchestration entry point is [`engine/v2/run.py`](engine/v2/run.py).

## Project structure

```text
engine/
├── v2/                 Active prediction, simulation, ledger, and rendering engine
├── data/               Fixture, match, odds, and data-store collectors
├── sources/            Football-data and OpenFootball source adapters
├── trends/             Standalone single-match trend analysis
├── model/              Legacy model retained for reference and tests
└── output/             Output helpers

data/
├── matches/            Historical match data
├── odds/               Historical bookmaker odds used for comparison
├── power/              ClubElo and xG snapshots
├── v2/                 Latest predictions, ledger, calibration, and backtests
├── trends/             Generated trend data
└── injuries.csv        Injury snapshots

docs/
└── index.html          Generated web dashboard

tests/                  Data, model, trend, parlay, and v2 test suites
scripts/                Data-source and maintenance tools
.github/workflows/      Scheduled and manual GitHub Actions workflows
config.py               Shared league and data-layer settings
requirements.txt        Python dependencies
```

## Requirements

- Python 3.12 or newer
- `requests >= 2.31`
- `numpy >= 1.24`

## Quick start

```bash
git clone https://github.com/ryan7zoom/oraclepitchv2.git
cd oraclepitchv2

python -m pip install -r requirements.txt
python -m engine.data.update
python -m engine.v2.injuries_fpl
python -m engine.v2.run --days 3
```

Open `docs/index.html` in a browser to view the dashboard.

## Common commands

Refresh ClubElo and xG ratings:

```bash
python -m engine.v2.refresh
```

Pull injuries for supported non-Premier-League leagues:

```bash
python -m engine.v2.absences
```

Run a historical backtest:

```bash
python -m engine.v2.backtest --from-season 2025
```

Run the tests:

```bash
python -m unittest discover -s tests
```

Run the focused v2 tests:

```bash
python tests/test_v2.py
```

## Optional APIs

Set `ODDS_API_KEY` as a GitHub repository secret to display margin-adjusted bookmaker consensus beside model probabilities. Without the key, bookmaker comparison features are disabled.

Set `API_FOOTBALL_KEY` as a GitHub secret to enable API-Football absence data outside the Premier League. API-Football absence data is optional; the model remains neutral when the key or service data is unavailable.

## Key output files

| File | Purpose |
|---|---|
| [`docs/index.html`](docs/index.html) | Interactive browser dashboard |
| [`data/v2/latest.json`](data/v2/latest.json) | Latest machine-readable predictions |
| [`data/v2/ledger.csv`](data/v2/ledger.csv) | Pre-kickoff predictions and graded outcomes |
| [`data/v2/backtest.json`](data/v2/backtest.json) | Historical backtest results |
| [`data/injuries.csv`](data/injuries.csv) | Recorded Premier League injury snapshots |
| [`data/power/clubelo.csv`](data/power/clubelo.csv) | ClubElo strength snapshot |
| [`data/power/xg.csv`](data/power/xg.csv) | Expected-goals rating snapshot |

## Automation

| Workflow | Schedule or trigger | Purpose |
|---|---|---|
| Daily dashboard | 04:00 UTC every day | Refresh match data and injuries, predict the next three days, and publish outputs |
| Weekly ratings refresh | Monday | Download fresh ClubElo and xG snapshots |
| Tests | Push and daily schedule | Run automated test suites |
| Update match data | Manual | Update or backfill historical match data |
| Trend preview | Manual | Inspect trends for a selected match |
| Source check | Manual | Verify external data sources |

Automated writes use a shared GitHub Actions concurrency group so repository updates do not overwrite one another.

## Evaluation and limitations

OraclePitch keeps pre-match predictions in a ledger and uses log loss to compare probability quality. Backtest results are saved in [`data/v2/backtest.json`](data/v2/backtest.json). Closing bookmaker prices may still outperform the model because they incorporate live information unavailable to the engine.

The system does not currently cover:

- Champions League or continental competitions
- Confirmed starting lineups
- Referee or foul data
- Goal timing and late-goal models
- Player-level props
- Breaking team news
- Guaranteed bookmaker value

A bookmaker or model price gap often reflects missing information such as lineups, rotation, injuries, or differences in market rules.

## Data sources

- **football-data.co.uk** — historical results, match statistics, xG for selected seasons, and odds
- **ClubElo** — public club strength ratings
- **ESPN** — upcoming fixtures and match statistics
- **Fantasy Premier League** — Premier League injury and availability data
- **FotMob** — selected Saudi league information
- **API-Football** — optional injury and absence data
- **The Odds API** — optional bookmaker consensus

### Licensing notice

The raw football-data.co.uk dataset is intended for private individual use and is not licensed for commercial products or AI training. It should not be published with a public fork or repository unless the applicable terms are satisfied.

Keep the repository private if raw match or odds files are included. When publishing a public version, publish only generated dashboard and JSON outputs unless you have separate permission for the raw data.
