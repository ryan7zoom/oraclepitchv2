# A-League Men raw feed + grouped trend menus

**Status as of 2027-01-02:** both additions are implemented on `main`. The
existing six-league edge engine and A-League Women model are unchanged.

## 1. A-League Men — raw selections and trends only

Scores24 covers the Australian men's league under the `australia-a-league` slug
(the site displays it as **A-League**). It is fetched by
`engine/v2/aleague_men.py` into:

```text
data/scores24/aleague_men_latest.json
```

The feed uses the same rolling 24-hour fixture/trend scraper as the main six
leagues, but with a custom league subset. It sets `raw_only: true` and never
calls the OraclePitch goals/count models or `scores24_edge`.

| Piece | Behaviour |
|---|---|
| Repo league key | `aleague_men` |
| Chip label | **A-League Men** (placed immediately before A-League Women) |
| Card contents | Collapsed Prediction panel + raw selection/trend category menus |
| Card table columns | **Selection**, **Odds** only |
| Fair odds / Signal / Value badge | **Not calculated and not displayed** |
| Edge source | Not present in `edge_latest.json`; separate raw snapshot only |
| Prediction page | Included through the normal prediction-page fetch |

The separate snapshot is deliberate: the existing six-league edge engine does
not know this league and must not attempt any model math for it.

Daily workflow step **1c2** runs:

```bash
python -m engine.v2.aleague_men --out data/scores24/aleague_men_latest.json
```

The prediction fetch receives `--a-league-men data/scores24/aleague_men_latest.json`
so the A-League Men card also gets its scraped editorial prediction panel.
No API key or browser is needed.

The A-League Men chip is data-driven: it appears when the 24-hour raw snapshot
has upcoming fixtures, just like the other league chips.

## 2. Trend categories are now separate folded menus

For every match with trends, the flat trends table was replaced by one native
`<details class='trend-group'>` per scores24 market group. All groups start
collapsed. Opening one does not close the others; each can be opened one after
another. The match card and its Prediction panel remain collapsed as before.

Order and titles:

1. Match Result
2. Double Chance
3. Goals
4. Handicap
5. Both Teams To Score
6. Shots on Target
7. Corners
8. Cards
9. Offsides
10. Fouls
11. Correct Score

Unknown future groups use their scores24 `group_label` or a humanised key.
Groups only appear when that match has rows in the group.

Each group summary shows the category name and row count. Inside:

- Regular leagues keep the existing **Trend / Odds / Fair / Signal** table and
  value highlighting. Rows are sorted by value within each group.
- A-League Men uses **Selection / Odds** only and preserves the scraped rows.

The `Trends` heading comes after the Prediction panel and before the group
menus. The existing **Value only** filter hides groups with no value row while
it is active; turning it off restores all groups.

Implementation is in `engine/v2/shots_run.py` (`_render_trend_groups`,
`_render_trend_group`, `_render_trend_row`), with CSS in the same module.

## Workflow order

```text
1b   six-league trends + odds
1c   score six-league trends for edge
1c2  A-League Men raw selections + trends
1d   A-League Women models + live odds
1e   editorial prediction pages (six leagues + A-League Women + A-League Men)
2    build docs/index.html
```

## Files

| File | Purpose |
|---|---|
| `engine/v2/aleague_men.py` | Raw A-League Men snapshot fetcher; no edge/model imports. |
| `data/scores24/aleague_men_latest.json` | Current raw A-League Men snapshot. |
| `engine/v2/scores24.py` | `discover_fixtures` / `fetch_snapshot` accept an optional custom league subset. |
| `engine/v2/scores24_predictions.py` | Also reads the A-League Men snapshot to attach its prediction page. |
| `engine/v2/shots_run.py` | Adds the A-League Men chip/cards and grouped trend menus for all matches. |
| `tests/test_aleague_men.py` | Offline tests for custom-league discovery, raw-only wrapper, chip/card, no Fair/Signal, and collapsed groups. |

## Verification

```bash
python tests/test_aleague_men.py
python tests/test_scores24.py
python tests/test_scores24_edge.py
python tests/test_scores24_predictions.py
```

A live fetch on 2027-01-02 returned 1 A-League Men fixture and 28 raw trends
with no errors. The preview had 25 main match cards, 210 collapsed trend groups,
0 open `<details>`, and the A-League Men card showed neither Fair nor Signal
columns.
