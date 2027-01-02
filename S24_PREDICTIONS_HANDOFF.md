# scores24 editorial prediction pages — handoff

**Status as of 2027-01-02:** the prediction-page fetcher, normaliser and
collapsed dashboard panel are implemented. The fetch runs in the existing
once-daily/manual workflow; no separate scraper frequency was added.

## What the user asked for

Each match card must have a **Prediction** section, collapsed by default, before
the existing trends table. Opening it must show the full editorial prediction:
editor pick, team form, injuries/suspensions, predicted lineups, goals/corners/
cards/player props, high-risk and safer bets, the main risk, and the article
summary. Existing trend rows must stay unchanged.

## Source endpoint

```http
GET https://scores24.live/rapi/localized/matches/soccer/{scores24_slug}/prediction
    ?lang=en&audience=en
```

This is the readable JSON behind the page:

```text
https://scores24.live/en/soccer/m-{scores24_slug}-prediction
```

The HTML page itself is Cloudflare-challenged from this environment, but the
JSON endpoint is reachable with the same Python `urllib` + Chrome User-Agent
client already used by `engine/v2/scores24.py`. No API key, cookie or browser
is needed.

The response has `data.text` sections (`intro`, `h2h`, `teams`, `news`,
`trend_block_lineups`, `trend_block_total`, `trend_block_corners`,
`trend_block_cards`, `trend_block_player_stats`, `trend_block_risky`,
`trend_block_reliable`, `trend_block_off_scenario`, `prediction`, `summary`,
etc.), plus the actual pick (`prediction` array + `prediction_value`), author,
dates and `prediction_vars` placeholders.

The source page does not use literal **"Good bets" / "Bad bets"** labels in this
API response. Its equivalent sections are the editorial pick, the individual
match/totals/corners/cards/player-prop predictions, **High-risk bet**, **Low-odds
prediction / Safer Bet**, and **Main risk to the prediction**. All are captured
and labelled from the source's own dynamic headings where available.

## Files

| File | Purpose |
|---|---|
| `engine/v2/scores24.py` | Existing client; new `prediction_raw(slug)` method for the prediction endpoint. |
| `engine/v2/scores24_predictions.py` | Fetches, resolves placeholders, normalises to safe plain-text sections and writes the snapshot. |
| `engine/v2/prediction_view.py` | Renders the collapsed `<details>` panel. Only escaped plain text is emitted. |
| `data/scores24/predictions_latest.json` | Daily snapshot keyed by scores24 slug. |
| `engine/v2/shots_run.py` | Loads the snapshot and injects one panel at the top of each six-league match body, before the trends table. |
| `engine/v2/aleague_w_view.py` | Injects the same panel into merged A-League Women cards where a prediction is available. |
| `aleague_w/scripts/fetch_scores24_odds.py` | Now records `scores24_slug` alongside each A-League Women live-odds fixture. |
| `aleague_w/scripts/build_dashboard.py` | Preserves the scores24 `fixture_id` in each live block so the merged view can attach the right prediction. |
| `tests/test_scores24_predictions.py` | Offline tests for normalisation, sanitisation, fetching errors, panel ordering and collapsed defaults. |

## Daily workflow

Step **1e** runs after trends/edge, A-League Men raw trends, and A-League Women
odds, and before the dashboard build:

```bash
python -m engine.v2.scores24_predictions \
  --trends data/scores24/trends_latest.json \
  --a-league-odds aleague_w/data/live_odds.json \
  --a-league-men data/scores24/aleague_men_latest.json \
  --out data/scores24/predictions_latest.json
```

It runs on the existing `0 4 * * *` schedule and on manual dispatch. Like the
trend feed it is `continue-on-error: true`; a per-fixture failure is recorded in
`errors` and that card shows "No editorial prediction is published for this
match yet." The normal dashboard build still runs.

Current local snapshot: **28 fixtures considered, 28 with prediction pages**
(24 six-league + 3 A-League Women + 1 A-League Men), no errors.

### A-League Women scope

scores24 covers the A-League Women under `australia-w-league`. The prediction
fetch reads A-League Women fixtures from `aleague_w/data/live_odds.json` and
attaches them by `fixture_id`. The merged OraclePitch A-League Women cards show
the panel. The legacy standalone A-League-W page under `docs/aleague-w/` remains
the original page and is not modified.

### A-League Men scope

`engine/v2/aleague_men.py` writes the raw men's snapshot. The prediction fetch
reads that file with `--a-league-men`, so the A-League Men card also gets its
editorial Prediction panel. That card deliberately has no Fair/Signal columns
or edge math; see `ALEAGUE_MEN_HANDOFF.md`.

## UI behaviour

- It is a native `<details class='prediction-panel'>` with **no `open`
  attribute**, so it is collapsed by default.
- The match card itself is still collapsed by default; expand a match, then
  open **Prediction** to read the analysis. The grouped trend category menus are
  directly below it.
- The collapsed summary shows **Prediction** and the editor's pick plus odds.
- It is explicitly labelled as external editorial analysis, not an OraclePitch
  model probability or edge calculation. Editorial odds are marked indicative
  because they can differ from live prices.
- Source HTML is converted to sanitised plain text (scripts/styles skipped,
  all text escaped); no source HTML is inserted into the dashboard.

## Verification

```bash
python tests/test_scores24_predictions.py
python tests/test_scores24.py
python tests/test_scores24_edge.py
python tests/test_aleague_w_view.py
```

The real snapshot had 28/28 pages. The rebuilt dashboard had one collapsed panel
in each of 25 main cards and 16 merged A-League Women cards, all before their
existing trend/model tables, with zero `<details open>` elements.
