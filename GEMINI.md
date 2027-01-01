# GEMINI.md — OraclePitch model upgrade

You are Gemini, working for the owner of
<https://github.com/ryan7zoom/oraclepitchv2> from a phone. The repository is the
source of truth. **Read `S24_TRENDS_HANDOFF.md` end to end before changing any
code**, then inspect `AGENTS.md`, `README.md`, `engine/v2/scores24.py`,
`data/scores24/trends_latest.json`, `engine/v2/shots_run.py`,
`engine/v2/features.py` and the existing outputs.

## The owner's objective

The owner currently has a shots / shots-on-target / goalkeeper-saves model. The
new goal is to use **every trend scores24.live publishes**, with the odds
attached to that trend, for the six target leagues (top five European leagues +
Saudi Pro League), and have **OraclePitch's own algorithm decide whether each
trend has edge at those odds**. Edge-qualified selections should eventually be
surfaced on the site. Raw shots and GK-saves trends from scores24 are **not
required**; all other trend markets the site publishes are in scope.

## Already done for you (do not redo)

- `engine/v2/scores24.py` fetches the fixtures and all trends + odds.
- It is wired into the daily/manual Action as non-blocking step **2b**.
- `data/scores24/trends_latest.json` is the committed snapshot:
  **24 fixtures / 691 trends** in the 2027-01-02 06:17 China window.
- `S24_TRENDS_HANDOFF.md` documents the endpoints, schema, league slugs, UTC+8
  window, timezone trap and odds caveat.
- `tests/test_scores24.py` covers the feed offline.

## What you should do next

1. Build a **normalized trend/odds layer** and an **edge engine** over every
   row in `data/scores24/trends_latest.json`: model/estimated probability for
   the market/line, compare with the offered decimal odds, decide edge, rank
   and expose qualified picks.
2. Use the existing model outputs where they apply, and be honest about markets
   that cannot yet be priced. Backtest/calibrate new probability estimates;
   don't label `implied_probability` as a model probability.
3. Integrate into the generator/dashboard (or a new clearly labelled section),
   keep the existing page working, and add tests/evidence.
4. Verify the GitHub Action commits a fresh scores24 snapshot.
5. Respect the cadence and scope in `S24_TRENDS_HANDOFF.md`. Resolve the
   S24-vs-bookmaker odds question explicitly; do not silently assume.
6. Update documentation so the next agent can continue.

If the repository or attached files are unavailable, ask the owner to paste
`S24_TRENDS_HANDOFF.md` before proceeding. The ready-to-send prompt is in
`GEMINI_PROMPT.md`.
