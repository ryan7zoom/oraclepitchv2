# Scores24 trends + odds feed — handoff

**Status as of 2027-01-02:** the data layer is implemented and wired into the
daily/manual GitHub Action. The **edge layer / model upgrade is not done** —
that is the next task for Gemini.

> **Editorial prediction pages are a separate feed, added 2027-01-02.** The
> trends/odds endpoint above is unchanged. The per-match prediction page is
> fetched by `engine/v2/scores24_predictions.py` into
> `data/scores24/predictions_latest.json` and rendered as a collapsed panel above
> each match's trends. See `S24_PREDICTIONS_HANDOFF.md`.

> **A-League Men raw feed and grouped trend menus, added 2027-01-02.**
> `engine/v2/aleague_men.py` writes a separate raw-only snapshot for the
> Australian men's league; it is never scored by the edge engine. All match
> trends are now grouped into collapsed category menus. See
> `ALEAGUE_MEN_HANDOFF.md`.

Repo: <https://github.com/ryan7zoom/oraclepitchv2>

## Read this first — what the user wants

OraclePitch currently prices and shows only three selection families: **team
shots**, **team shots on target** and **goalkeeper saves** (the saves number is
a model proxy derived from opponent SOT and goals). The user did that because
those were the only markets they could source.

That restriction is being lifted. The user now has **trends + odds from
scores24.live** and wants the system to:

1. Ingest **every trend scores24 publishes for the target fixtures**, with the
   odds attached to each trend.
2. Build an **edge algorithm inside OraclePitch** that decides, for each trend
   and its odds, whether the trend has edge at that price.
3. Surface those edge-qualified selections on the site / in the system (and
   eventually feed them into the existing dashboard workflow).

The user explicitly said **raw shots and goalkeeper-saves trends from scores24
are not required**. Focus on every market scores24 actually publishes
(match result, double chance, totals, handicaps, both teams to score, corners,
yellow cards, fouls, offsides, correct score, shots on target).

Target scope: **six leagues** — the top five European leagues **plus the Saudi
Pro League**. Fetch cadence: **once per day automatically** and **whenever the
user manually runs the Action**. The 24-hour window is a **rolling
`[now, now + 24h]` window displayed/calculated in UTC+8 (China)**.

## What is already implemented in this repo

| File | What it does |
|---|---|
| `engine/v2/scores24.py` | Self-contained (stdlib only) scores24 fixture + trends fetcher. CLI: `python -m engine.v2.scores24 --out data/scores24/trends_latest.json` |
| `.github/workflows/daily_dashboard.yml` | Existing 04:00 UTC / manual workflow. New non-blocking step **2b** runs the scores24 fetch before the existing “Save to repo” step. |
| `data/scores24/trends_latest.json` | Fresh snapshot committed with this handoff: **24 fixtures / 691 trends** across the six leagues. |
| `S24_TRENDS_HANDOFF.md` | This file. |
| `GEMINI.md`, `AGENTS.md` | Agent instructions; both point here. |
| `GEMINI_PROMPT.md` | Prompt the user can copy to Gemini. |
| `tests/test_scores24.py` | Offline unit tests for the feed module. |

The new workflow step is `continue-on-error: true` so a scores24 network
problem does **not** block the existing dashboard build/commit. The snapshot
file records any fetch errors in its `errors` array. The workflow still runs
on the existing schedule (`cron: '0 4 * * *'`, i.e. 12:00 China) and on
`workflow_dispatch`.

The current snapshot was generated at **2027-01-02 06:17 China** for the
window **06:17 China → 06:17 China next day**. It is a point-in-time snapshot;
odds and fixtures move and the Action refreshes it once a day.

## What the data looks like

Top level of `data/scores24/trends_latest.json`:

```jsonc
{
  "generated_at_utc": "2027-01-01T22:18:02Z",
  "window_start_utc": "...",
  "window_end_utc": "...",
  "window_start_china": "...+08:00",
  "window_end_china": "...+08:00",
  "window_hours": 24.0,
  "leagues": [
    {"slug": "england-premier-league", "name": "Premier League", "repo": "epl"},
    // ... la_liga, bundesliga, serie_a, ligue_1, saudi
  ],
  "counts": {
    "fixtures": 24,
    "by_league": {"epl": 7, "la_liga": 4, "bundesliga": 0, "serie_a": 5, "ligue_1": 5, "saudi": 3},
    "trends_total": 691,
    "fixtures_with_any_trends": 24,
    "trends_by_target_market": {"other": 605, "shots_on_target": 86},
    "fixtures_with_sot_trends": 20,
    "fixtures_with_team_sot_over": 14,
    "team_sot_over_trends_total": 24,
    "base_codes": { /* count per prediction-code base, e.g. "total_under": 37 */ }
  },
  "errors": [],
  "fixtures": [ /* see below */ ],
  "sot_only": false
}
```

Each fixture has:

```jsonc
{
  "league": "epl",                         // repo key
  "league_name": "Premier League",
  "league_slug": "england-premier-league",
  "match_id": "ts_6ypq3nhvdo34md7",
  "scores24_slug": "02-01-2027-brighton-hove-albion-manchester-united",
  "kickoff_utc": "2027-01-02T12:30:00+00:00",
  "kickoff_china": "2027-01-02T20:30:00+08:00",
  "date_china": "2027-01-02",
  "kickoff_china_hhmm": "20:30",
  "home": "Brighton & Hove Albion",
  "away": "Manchester United",
  "home_slug": "brighton-hove-albion-fc",
  "away_slug": "manchester-united-2",
  "has_odds": true,
  "has_prediction": true,
  "status": "Not started",
  "trend_count": 26,
  "trend_groups": ["cards", "corners", "doublechance", "fouls", "handicaps", "offsides", "results", "shots", "totals"],
  "target_market_counts": {"shots_on_target": 3},
  "trends": [ /* flat rows */ ]
}
```

Each row in `fixture.trends`:

```jsonc
{
  "match": "02-01-2027-brighton-hove-albion-manchester-united",
  "sport": "soccer",
  "lang": "en",
  "group": "results",
  "group_label": "Match Result predictions",
  "trend_id": "3c135a64300fbc022df97832cbe252f9",
  "trend_type": "surefire",                 // "surefire" or "single"
  "conflict_group": 0,
  "prediction_type": ["one_x_two_half1", "w1"],
  "prediction_code": "one_x_two_half1/w1",
  "prediction_label": "1st half, match result: Team 1 win (W1)",  // derived label
  "odds": 2.31,                             // DECIMAL odds; bookmaker_slug is S24
  "implied_probability": 0.4329,            // derived 1/odds
  "bookmaker": "S24",
  "fact_titles": [
    "Brighton & Hove Albion have won the 1st half",
    "Manchester United have lost the 1st half"
  ],
  "facts": [
    "Brighton & Hove Albion have won the 1st half in 8 of last 9 home games.",
    "Manchester United have lost the 1st half in last 5 away games."
  ],
  "group_min_odds": 1.86,
  "group_max_odds": 2.31,
  "target_market": "other",                 // other | shots_on_target | shots | goalkeeper_saves
  "fetched_at": "2027-01-01T22:18:06Z",
  "source_url": "https://scores24.live/rapi/localized/matches/soccer/02-01-2027-brighton-hove-albion-manchester-united/trends?lang=en&audience=en"
}
```

### Snapshot coverage (2027-01-02 06:17 China)

- **24 fixtures**, 691 trend rows, no fetch errors.
- By league: EPL 7, La Liga 4, Bundesliga 0 (winter break; next fixture
  2027-01-08), Serie A 5, Ligue 1 5, Saudi Pro League 3.
- By group: totals 198, cards 94, shots/SOT 86, fouls 86, corners 85,
  offsides 47, results 31, doublechance 30, handicaps 24, btts 9,
  correctscore 1.
- `shots` group = **shots on target** trends. There are **0** raw-shot and
  **0** goalkeeper-save rows in this window. That is expected and accepted by
  the user.

`prediction.type` is a two-element array `[market, selection_or_line]`. Lines
are often strings with underscores (`"2_5"` → 2.5) and occasionally numbers
(`0.5`). Team 1 = home team, Team 2 = away team. `prediction_label` is a
convenience label generated by the fetcher, not an official scores24 field.

## Source endpoint facts (already discovered — no need to re-scout)

### Fixtures

```http
GET https://scores24.live/rapi/leagues/soccer/{league}/matches
    ?date_between[]=YYYY-MM-DD HH:MM:SS
    &date_between[]=YYYY-MM-DD HH:MM:SS
    &status=not_started
```

- `date_between` must be an array of two datetimes (`Y-m-d H:i:s`).
- `status` is required; `not_started` is the value for upcoming fixtures.
- Response nodes have `match_date` (ISO UTC with `Z`), `slug`, `teams` in home,
  away order, `has_odds`, `has_prediction`, `unique_tournament`, etc.
- **Use `match_date` for the window and kickoff, not the slug date.** Example:
  `03-01-2027-cagliari-calcio-genoa` has `match_date`
  `2027-01-02T11:30:00.000000Z` and appears on the site's Jan 2 page.
- Query a broad range (fetcher uses `start - 1 day` to `end + 1 day`) and filter
  locally on `start <= match_date <= end`.

League slug map (Saudi's scores24 name is “Professional League”):

| Repo key | League | scores24 slug |
|---|---|---|
| `epl` | Premier League | `england-premier-league` |
| `la_liga` | La Liga | `spain-laliga` |
| `bundesliga` | Bundesliga | `germany-bundesliga` |
| `serie_a` | Serie A | `italy-serie-a` |
| `ligue_1` | Ligue 1 | `france-ligue-1-` |
| `saudi` | Saudi Pro League | `saudi-arabia-saudi-prof-league` |

`/rapi/top-leagues` does **not** include Bundesliga or Saudi, so the mapping is
hard-coded in `engine/v2/scores24.py`.

### Trends

```http
GET https://scores24.live/rapi/localized/matches/soccer/{scores24_slug}/trends?lang=en&audience=en
```

The endpoint returns groups (`results`, `doublechance`, `totals`,
`handicaps`, `btts`, `corners`, `cards`, `shots`, `offsides`, `fouls`,
`correctscore`) and, per trend, `prediction.value` (decimal odds),
`prediction.type`, `prediction.bookmaker_slug`, `trend_type`, and
`grouped_facts`. The fetcher flattens this into the rows above.

### Cloudflare / network notes

- The JSON `/rapi/...` endpoints were reachable with Python `urllib` and a
  Chrome User-Agent from the investigation's Los Angeles US egress, no cookies.
- The HTML match page was challenged by Cloudflare; Node's `fetch` to the JSON
  endpoint was also rejected once. The fetch step therefore uses Python and
  `continue-on-error` in the Action. **Verify the feed updates from a GitHub
  Actions run**; if the runner IP is blocked, the snapshot's `errors` field and
  the Action log will show it. A browser-backed fallback is heavier and was not
  implemented.

## Relationship to the existing OraclePitch code

- `data/v2/shots_latest.json` is built by `engine/v2/shots_run.py`: fixtures
  have `league` (repo key), `date` (China date), `kickoff` (`HH:MM` in GMT+8),
  `home`/`away` short names, and `markets` = `shots`, `sot`, `saves`. Each side
  has an `expected` value and a `ladder` of lines with `prob` and `fair`.
- All 24 scores24 fixtures in the snapshot matched the repo's existing
  `shots_latest.json` fixtures on league + China date + China kickoff time.
  Team names differ and need aliases, e.g.:
  - scores24 "Manchester United" ↔ repo "Man United"
  - "AC Milan" ↔ "Milan"
  - "Stade Rennes" ↔ "Rennes"
  - "Diriyah Club" ↔ "Al Diriyah"
  - "Al Qadisiyah" ↔ "Al Qadsiah"
  Join on `league + kickoff (UTC or China date+HH:MM)` first, then verify teams.
- `data/trends/latest.json` and `engine/trends/` are an older self-computed
  trend-preview path, not the scores24 feed. `trend_preview.yml` is manual.
- Existing fixtures come from ESPN in `engine/v2/fixtures.py` (`GMT8`).
- Existing tests: `python tests/test_v2.py`, `test_model.py`, `test_trends.py`,
  `test_football_data_co_uk_source.py` (see `.github/workflows/tests.yml`).

### Market-code mapping to the current model

| scores24 code (base) | Meaning |
|---|---|
| `shots_on_target_total_t1_over` / `_t2_over` | Home / away team total SOT Over |
| `shots_on_target_total_t1_under` / `_t2_under` | Home / away team total SOT Under |
| `shots_on_target_total_over` / `_under` | Match total SOT Over / Under |
| `total_over` / `total_under`, `total_t1_*`, `total_t2_*`, `*_half1`, `*_half2` | Goals totals, team totals, halves |
| `one_x_two`, `one_x_two_half1`, `one_x_two_half2` | Match / half result |
| `double_chance` | Double chance |
| `handicap1` / `handicap2` | Asian handicap, team 1 / team 2 |
| `both_to_score` | Both teams to score |
| `corners_total_*`, `yellow_cards_total_*`, `offsides_total_*`, `fouls_total_*` | Stat totals, with optional team (`t1`/`t2`) and half |
| `correct_score` | Correct score |

`_t1_` is home, `_t2_` is away. Lines follow the selection (`"3_5"` → 3.5).

## What remains for Gemini (the model / edge work)

1. **Understand the current model and outputs** (`engine/v2/shots_run.py`,
   `engine/v2/features.py`, `engine/v2/trends.py`, `data/v2/shots_latest.json`,
   `docs/index.html`) before changing anything.
2. **Design the edge layer over all 691 trend rows** (not just SOT). For each
   row, convert the market/line into a probability using an appropriate model
   or calibrated estimate, compare with the offered decimal odds, and decide
   whether edge exists. The user intends the algorithm to run inside this
   system and update the site.
3. **Be explicit about probability sources.** The current repo has models for
   goals, shots, SOT and a saves proxy, plus historical match data. Many
   scores24 markets (fouls, offsides, cards, corners, correct score,
   handicaps, etc.) may not yet have a probability model. Decide whether to
   build/calibrate them, use a simple backtested baseline, or start with the
   markets that can be priced. Do not invent probabilities or treat
   `implied_probability` as a model probability.
4. **Backtest and rank**; keep existing outputs intact; add a clearly labelled
   section/endpoint or feed for edge-qualified trends. Respect the user's
   once-daily/manual cadence.
5. **Verify the Action** writes/commits `data/scores24/trends_latest.json` on a
   GitHub runner. The fetch step is already in `daily_dashboard.yml`.

## Critical caveats / open decisions

- **Odds provenance:** `prediction.value` in the JSON is **S24 decimal odds**
  (`bookmaker_slug: "S24"`). The rendered scores24 cards show specific
  bookmaker prices (Bovada, Thunderpick, etc.) that can differ. Example at the
  same time: JSON 2.31 vs card Bovada 2.25. The user believes the feed's odds
  are bookmaker odds; for a real betting edge this must be confirmed. Either
  accept S24 odds as the price basis, or add a separate bookmaker-specific
  extraction (HTML/browser or another odds feed). Do not silently describe
  `odds` as a specific bookmaker's price.
- **No raw shots or GK saves** in scores24 trends (0 rows in the snapshot).
  The user said they do not need them now. They still exist in the existing
  OraclePitch model/dashboard (`markets.shots`, `markets.saves`); decide
  whether to keep those or supersede them.
- **Data is point-in-time.** Odds move; the user accepts once-daily snapshots.
  Keep `generated_at_utc`, `fetched_at`, and window timestamps.
- **Bundesliga can be empty** in a window (winter break); zero fixtures is not
  an error.
- **Saudi fixtures currently have no shots group** in the sampled window, but
  do have goals/corners/etc. trends. Include Saudi fixtures regardless.

## Commands

```bash
# fetch the full feed
python -m engine.v2.scores24 --out data/scores24/trends_latest.json

# SOT-only output (not the requester's current goal, but available)
python -m engine.v2.scores24 --sot-only --out data/scores24/sot_latest.json

# offline unit tests for the feed
python tests/test_scores24.py

# existing model tests
python tests/test_v2.py
```

No API key, account, browser or new pip dependency is needed for the feed.
