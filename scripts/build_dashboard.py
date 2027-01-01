"""Build a clean, picks-first HTML dashboard (docs/index.html) for A-League Women.

Focuses strictly on actionable predictions — NO ROI/PnL backtest charts, NO model-explainer prose:
- Top 3 Spotlight picks (Best Combo Score, Highest Edge EV%, Highest Win Probability)
- Next Games board with projected goals, 1X2 probabilities, and inline live Betfair odds checker
- Custom Match Edge Calculator (any teams + live odds -> instant ranked +EV picks)
- All Positive-Edge Picks ranked best to worst (sortable & filterable by market, min edge, team)
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def poisson_p_over(lam: float, line: float) -> float:
    k = int(math.floor(line))
    l = max(min(float(lam), 20.0), 1e-4)
    cdf = 0.0
    term = math.exp(-l)
    for j in range(k + 1):
        if j > 0:
            term *= l / j
        cdf += term
    return float(max(0.0, min(1.0, 1.0 - cdf)))


def combo_score(ev_pct: float, prob_pct: float) -> float:
    """Balanced pick ranking score combining Edge (EV%) and Win Probability (%).

    Uses EV * sqrt(P) so high-probability +EV picks beat thin longshots while
    still rewarding genuinely large edges.
    """
    return float(round(max(ev_pct, 0.0) * math.sqrt(max(prob_pct, 0.0) / 100.0), 2))


def build_upcoming_predictions(
    fixtures: List[Dict],
    totals_state: Dict,
    ml_state: Dict,
) -> List[Dict]:
    mu = float(totals_state["mu"])
    rh_map = totals_state.get("r_home", {})
    ra_map = totals_state.get("r_away", {})
    delta_tot = float(totals_state["delta_hat"])
    team_blend = float(totals_state["team_blend"])

    elo_map = ml_state.get("elo", {})
    home_adv = float(ml_state.get("home_adv", 50.0))
    prior = ml_state.get("league_prior", [0.43, 0.21, 0.36])

    out = []
    for fx in fixtures:
        ht = fx["home_team"]
        at = fx["away_team"]
        rh = float(rh_map.get(ht, 0.0))
        ra = float(ra_map.get(at, 0.0))
        lam_team = float(np.exp(np.clip(mu + rh + ra, 0.3, 2.0)))
        # Before live market odds are entered, blend team intensity with league baseline adjusted by market bias
        lam_base = float(np.exp(mu + delta_tot))
        lam_proj = (1.0 - team_blend) * lam_base + team_blend * lam_team

        lines = {}
        for ln in (1.5, 2.5, 3.5, 4.5):
            po = poisson_p_over(lam_proj, ln)
            lines[str(ln)] = {"p_over": round(po * 100.0, 1), "p_under": round((1.0 - po) * 100.0, 1)}

        # Elo 1X2 baseline before live odds are entered
        eh = float(elo_map.get(ht, 1500.0))
        ea = float(elo_map.get(at, 1500.0))
        diff = (eh + home_adv) - ea
        p_win = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
        p_d = float(np.clip(prior[1], 0.14, 0.28))
        p_h = (1.0 - p_d) * p_win
        p_a = (1.0 - p_d) * (1.0 - p_win)

        # Best baseline directional lean (highest-confidence pre-odds lean)
        leans = [
            {"market": "O/U 1.5", "pick": "OVER 1.5", "prob": lines["1.5"]["p_over"]},
            {"market": "O/U 1.5", "pick": "UNDER 1.5", "prob": lines["1.5"]["p_under"]},
            {"market": "O/U 2.5", "pick": "OVER 2.5", "prob": lines["2.5"]["p_over"]},
            {"market": "O/U 2.5", "pick": "UNDER 2.5", "prob": lines["2.5"]["p_under"]},
            {"market": "O/U 3.5", "pick": "UNDER 3.5", "prob": lines["3.5"]["p_under"]},
            {"market": "O/U 4.5", "pick": "UNDER 4.5", "prob": lines["4.5"]["p_under"]},
            {"market": "1X2", "pick": f"HOME ({ht})", "prob": round(p_h * 100.0, 1)},
            {"market": "1X2", "pick": f"AWAY ({at})", "prob": round(p_a * 100.0, 1)},
        ]
        # Primary fair-odds suggestion for the user to look for on Betfair (break-even + 2% edge @ 5% comm)
        comm = float(totals_state.get("commission", 0.05))
        def min_odds(prob_pct: float, target_ev: float = 0.02) -> float:
            p = max(prob_pct / 100.0, 1e-4)
            return round(1.0 + (target_ev + 1.0 - p) / (p * (1.0 - comm)), 2)

        for ln_item in leans:
            ln_item["min_odds"] = min_odds(ln_item["prob"], 0.02)

        out.append(
            {
                "date": fx["date"],
                "time": fx.get("time_aedt", ""),
                "round": fx.get("round", ""),
                "home_team": ht,
                "away_team": at,
                "lam_proj": round(lam_proj, 2),
                "elo_diff": round(diff, 0),
                "lines": lines,
                "p_1x2": {
                    "H": round(p_h * 100.0, 1),
                    "D": round(p_d * 100.0, 1),
                    "A": round(p_a * 100.0, 1),
                },
                "min_odds_1x2": {
                    "H": min_odds(p_h * 100.0, 0.02),
                    "D": min_odds(p_d * 100.0, 0.02),
                    "A": min_odds(p_a * 100.0, 0.02),
                },
                "top_lean": max(
                    [l for l in leans if l["market"] in ("O/U 1.5", "O/U 2.5", "1X2")],
                    key=lambda x: x["prob"],
                ),
            }
        )
    return out


def build_recent_edge_picks(
    totals_df: pd.DataFrame,
    ml_df: pd.DataFrame,
    max_days_back: int = 120,
) -> List[Dict]:
    """Collect all recent positive-edge picks across Totals and 1X2 (no ROI/PnL fields!)."""
    picks: List[Dict] = []

    if not totals_df.empty:
        td = totals_df.copy()
        td["event_date"] = pd.to_datetime(td["event_date"])
        cutoff = td["event_date"].max() - pd.Timedelta(days=max_days_back)
        tb = td[(td["bet_side"] != "PASS") & (td["event_date"] >= cutoff)].copy()
        for _, r in tb.iterrows():
            side = str(r["bet_side"])
            ln = float(r["line"])
            p_mod = float(r["p_mod"]) if side == "OVER" else (1.0 - float(r["p_mod"]))
            prob_pct = round(p_mod * 100.0, 1)
            ev_pct = round(float(r["bet_ev"]) * 100.0, 1)
            odds = round(float(r["bet_odds"]), 2)
            picks.append(
                {
                    "date": r["event_date"].strftime("%Y-%m-%d"),
                    "match": f"{r['home_team']} vs {r['away_team']}",
                    "home_team": str(r["home_team"]),
                    "away_team": str(r["away_team"]),
                    "market": f"O/U {ln:.1f}",
                    "pick": f"{side} {ln:.1f}",
                    "odds": odds,
                    "prob_pct": prob_pct,
                    "edge_pct": ev_pct,
                    "combo": combo_score(ev_pct, prob_pct),
                    "source": "Recent",
                }
            )

    if not ml_df.empty:
        md = ml_df.copy()
        md["event_date"] = pd.to_datetime(md["event_date"])
        cutoff = md["event_date"].max() - pd.Timedelta(days=max_days_back)
        mb = md[(md["action"] != "PASS") & (md["event_date"] >= cutoff)].copy()
        for _, r in mb.iterrows():
            act = str(r["action"])  # e.g. BACK_H, LAY_D
            kind, side = act.split("_", 1)
            col_p = {"H": "p_h_mod", "D": "p_d_mod", "A": "p_a_mod"}[side]
            p_base = float(r[col_p])
            prob_pct = round((p_base if kind == "BACK" else (1.0 - p_base)) * 100.0, 1)
            ev_pct = round(float(r["ev"]) * 100.0, 1)
            odds = round(float(r["odds"]), 2)
            label_side = {"H": r["home_team"], "D": "Draw", "A": r["away_team"]}[side]
            picks.append(
                {
                    "date": r["event_date"].strftime("%Y-%m-%d"),
                    "match": f"{r['home_team']} vs {r['away_team']}",
                    "home_team": str(r["home_team"]),
                    "away_team": str(r["away_team"]),
                    "market": "1X2",
                    "pick": f"{kind} {label_side}",
                    "odds": odds,
                    "prob_pct": prob_pct,
                    "edge_pct": ev_pct,
                    "combo": combo_score(ev_pct, prob_pct),
                    "source": "Recent",
                }
            )

    picks.sort(key=lambda x: (x["combo"], x["edge_pct"]), reverse=True)
    return picks


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>A-League Women — Picks &amp; Edge Board</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
<style>
  :root {
    --bg: #0b1020;
    --surface: #121a30;
    --surface-2: #192340;
    --border: rgba(148, 163, 184, 0.16);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --green-bg: rgba(34, 197, 94, 0.14);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.14);
    --violet: #a78bfa;
    --violet-bg: rgba(167, 139, 250, 0.15);
    --red: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: radial-gradient(circle at top right, #172554 0%, var(--bg) 48%);
    color: var(--text);
    min-height: 100vh;
    padding: 24px 16px 64px;
  }
  .container { max-width: 1220px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 12px; margin-bottom: 22px;
  }
  h1 { margin: 0; font-size: 1.7rem; font-weight: 800; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
  .badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--surface-2); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 999px; font-size: 0.78rem; color: var(--muted);
  }
  .section-title {
    font-size: 1.05rem; font-weight: 700; margin: 28px 0 12px;
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  }
  .spotlight-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 14px;
  }
  .card {
    background: rgba(18, 26, 48, 0.92);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 10px 28px rgba(2, 6, 23, 0.35);
  }
  .spot-label {
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
    display: inline-block; padding: 3px 9px; border-radius: 999px; margin-bottom: 10px;
  }
  .spot-combo { background: var(--violet-bg); color: var(--violet); }
  .spot-edge { background: var(--green-bg); color: var(--green); }
  .spot-prob { background: var(--amber-bg); color: var(--amber); }
  .spot-pick { font-size: 1.25rem; font-weight: 800; margin: 2px 0 4px; }
  .spot-match { color: var(--muted); font-size: 0.86rem; margin-bottom: 12px; }
  .spot-metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .metric-box { background: var(--surface-2); border-radius: 10px; padding: 8px 10px; }
  .metric-k { font-size: 0.68rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .metric-v { font-size: 0.98rem; font-weight: 700; margin-top: 2px; }

  .controls {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    margin-bottom: 12px;
  }
  .pill-group { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill {
    background: var(--surface); border: 1px solid var(--border); color: var(--muted);
    padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
    cursor: pointer; transition: all 0.15s ease;
  }
  .pill:hover { color: var(--text); border-color: var(--accent); }
  .pill.active { background: var(--accent); color: #0b1020; border-color: var(--accent); }
  input[type="text"], input[type="number"], select {
    background: var(--surface-2); border: 1px solid var(--border); color: var(--text);
    padding: 7px 11px; border-radius: 10px; font-size: 0.84rem; font-family: inherit;
  }
  input[type="number"] { width: 84px; }
  button.btn {
    background: var(--accent); color: #0b1020; border: none; padding: 8px 14px;
    border-radius: 10px; font-weight: 700; font-size: 0.84rem; cursor: pointer;
  }
  button.btn:hover { filter: brightness(1.08); }
  button.btn-ghost {
    background: transparent; color: var(--muted); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 8px; font-size: 0.76rem; cursor: pointer;
  }

  .calc-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; align-items: end;
  }
  .field label { display: block; font-size: 0.72rem; color: var(--muted); margin-bottom: 4px; font-weight: 600; }
  .field select, .field input { width: 100%; }
  .calc-results { margin-top: 14px; display: none; }

  .fixtures-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 12px;
  }
  .fx-head { display: flex; justify-content: space-between; font-size: 0.75rem; color: var(--muted); margin-bottom: 6px; }
  .fx-teams { font-size: 1rem; font-weight: 700; margin-bottom: 10px; }
  .fx-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-bottom: 10px; }
  .fx-pill {
    background: var(--surface-2); border-radius: 8px; padding: 6px; text-align: center;
    font-size: 0.74rem;
  }
  .fx-pill b { display: block; font-size: 0.86rem; margin-top: 2px; }
  .fx-lean {
    display: flex; justify-content: space-between; align-items: center;
    background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 10px; padding: 8px 10px; font-size: 0.8rem;
  }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
  th {
    text-align: left; color: var(--muted); font-weight: 600; font-size: 0.72rem;
    text-transform: uppercase; letter-spacing: 0.04em;
    padding: 10px 10px; border-bottom: 1px solid var(--border); white-space: nowrap;
  }
  td { padding: 10px 10px; border-bottom: 1px solid rgba(148, 163, 184, 0.08); white-space: nowrap; }
  tr:hover td { background: rgba(255, 255, 255, 0.025); }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .rank { font-weight: 800; color: var(--muted); }
  .rank-top { color: var(--accent); }
  .tag {
    display: inline-block; padding: 3px 8px; border-radius: 999px;
    font-size: 0.72rem; font-weight: 700;
  }
  .tag-green { background: var(--green-bg); color: var(--green); }
  .tag-blue { background: rgba(56, 189, 248, 0.16); color: var(--accent); }
  .tag-violet { background: var(--violet-bg); color: var(--violet); }
  .tag-amber { background: var(--amber-bg); color: var(--amber); }
  .tag-red { background: rgba(248, 113, 113, 0.14); color: var(--red); }
  .empty { text-align: center; color: var(--muted); padding: 26px; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>A-League Women — Picks &amp; Edge Board</h1>
      <div class="subtitle">Ranked predictions &amp; live +EV edge checker across O/U 1.5–4.5 and 1X2</div>
    </div>
    <div class="badge" id="updated-badge">Updated: —</div>
  </header>

  <!-- Spotlight Cards -->
  <div class="spotlight-grid" id="spotlight-grid"></div>

  <!-- Live Odds & Edge Calculator -->
  <div class="section-title">
    <span>⚡ Live Odds Edge Checker (Any Upcoming Game)</span>
    <span style="font-size:0.78rem; color:var(--muted); font-weight:500;">Enter live Betfair decimal odds (5% commission baked in)</span>
  </div>
  <div class="card">
    <div class="calc-grid">
      <div class="field"><label>Home Team</label><select id="c-home"></select></div>
      <div class="field"><label>Away Team</label><select id="c-away"></select></div>
      <div class="field"><label>O/U 1.5 (Over / Under)</label><div style="display:flex;gap:4px;"><input id="c-o15" type="number" step="0.01" placeholder="O" /><input id="c-u15" type="number" step="0.01" placeholder="U" /></div></div>
      <div class="field"><label>O/U 2.5 (Over / Under)</label><div style="display:flex;gap:4px;"><input id="c-o25" type="number" step="0.01" placeholder="O" /><input id="c-u25" type="number" step="0.01" placeholder="U" /></div></div>
      <div class="field"><label>O/U 3.5 (Over / Under)</label><div style="display:flex;gap:4px;"><input id="c-o35" type="number" step="0.01" placeholder="O" /><input id="c-u35" type="number" step="0.01" placeholder="U" /></div></div>
      <div class="field"><label>O/U 4.5 (Over / Under)</label><div style="display:flex;gap:4px;"><input id="c-o45" type="number" step="0.01" placeholder="O" /><input id="c-u45" type="number" step="0.01" placeholder="U" /></div></div>
      <div class="field"><label>1X2 Back (H / D / A)</label><div style="display:flex;gap:4px;"><input id="c-h" type="number" step="0.01" placeholder="H" /><input id="c-d" type="number" step="0.01" placeholder="D" /><input id="c-a" type="number" step="0.01" placeholder="A" /></div></div>
      <div><button class="btn" id="c-btn" style="width:100%;">Rank Picks</button></div>
    </div>
    <div class="calc-results" id="calc-results"></div>
  </div>

  <!-- Upcoming Games -->
  <div class="section-title">
    <span>📅 Next Games &amp; Fair-Odds Thresholds</span>
    <span style="font-size:0.78rem; color:var(--muted); font-weight:500;">Click “Load into Checker” on any match to enter live odds</span>
  </div>
  <div class="fixtures-grid" id="fixtures-grid"></div>

  <!-- All Positive-Edge Picks Ranked Best -> Worst -->
  <div class="section-title">
    <span>🔥 All Picks With Edge (Ranked Best → Worst)</span>
    <span id="picks-count" style="font-size:0.8rem; color:var(--muted); font-weight:500;"></span>
  </div>
  <div class="card">
    <div class="controls">
      <div class="pill-group" id="sort-pills">
        <button class="pill active" data-sort="combo">Best Combo</button>
        <button class="pill" data-sort="edge">Highest Edge (EV%)</button>
        <button class="pill" data-sort="prob">Highest Win Prob</button>
        <button class="pill" data-sort="date">Newest First</button>
      </div>
      <div class="pill-group" id="market-pills">
        <button class="pill active" data-mkt="ALL">All</button>
        <button class="pill" data-mkt="O/U 1.5">O/U 1.5</button>
        <button class="pill" data-mkt="O/U 2.5">O/U 2.5</button>
        <button class="pill" data-mkt="O/U 3.5">O/U 3.5</button>
        <button class="pill" data-mkt="O/U 4.5">O/U 4.5</button>
        <button class="pill" data-mkt="1X2">1X2</button>
      </div>
      <div style="display:flex; gap:8px; align-items:center;">
        <select id="min-edge">
          <option value="2">Edge ≥ 2%</option>
          <option value="5">Edge ≥ 5%</option>
          <option value="10">Edge ≥ 10%</option>
          <option value="15">Edge ≥ 15%</option>
        </select>
        <input type="text" id="search-box" placeholder="Search team or pick..." />
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Date</th>
            <th>Match</th>
            <th>Market</th>
            <th>Pick</th>
            <th class="num">Odds</th>
            <th class="num">Win Prob</th>
            <th class="num">Edge (EV)</th>
            <th class="num">Combo</th>
            <th>Type</th>
          </tr>
        </thead>
        <tbody id="picks-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const DATA = __PAYLOAD__;
const COMM = DATA.totals_state.commission || 0.05;
let sortMode = "combo";
let marketFilter = "ALL";
let customPicks = [];

document.getElementById("updated-badge").textContent =
  `Data as of ${DATA.as_of_date} · Generated ${DATA.generated_utc}`;

function poissonPOver(lam, line) {
  const k = Math.floor(line);
  const l = Math.max(Math.min(lam, 20), 1e-4);
  let cdf = 0, term = Math.exp(-l);
  for (let j = 0; j <= k; j++) {
    if (j > 0) term *= l / j;
    cdf += term;
  }
  return Math.max(0, Math.min(1, 1 - cdf));
}

function powerDevig2(oa, ob) {
  const q1 = 1 / oa, q2 = 1 / ob;
  if (q1 + q2 <= 1.0001) return q1 / (q1 + q2);
  let lo = 0.5, hi = 3.0;
  for (let i = 0; i < 40; i++) {
    const mid = (lo + hi) / 2;
    const s = Math.pow(q1, mid) + Math.pow(q2, mid);
    if (s > 1) lo = mid; else hi = mid;
  }
  return Math.pow(q1, (lo + hi) / 2);
}

function powerDevig3(bh, bd, ba) {
  const qs = [1 / bh, 1 / bd, 1 / ba];
  const sum = qs[0] + qs[1] + qs[2];
  if (sum <= 1.0001) return qs.map(q => q / sum);
  let lo = 0.5, hi = 3.0;
  for (let i = 0; i < 40; i++) {
    const mid = (lo + hi) / 2;
    const s = qs.reduce((acc, q) => acc + Math.pow(q, mid), 0);
    if (s > 1) lo = mid; else hi = mid;
  }
  const k = (lo + hi) / 2;
  return qs.map(q => Math.pow(q, k));
}

function invertLam(pairs) {
  // Golden-section search for Poisson lambda minimizing MSE across available lines
  let a = 0.8, b = 7.0;
  const phi = 0.6180339887;
  const mse = (lam) => pairs.reduce((s, p) => s + Math.pow(poissonPOver(lam, p.line) - p.pOver, 2), 0) / pairs.length;
  for (let i = 0; i < 40; i++) {
    const c = b - phi * (b - a), d = a + phi * (b - a);
    if (mse(c) < mse(d)) b = d; else a = c;
  }
  return (a + b) / 2;
}

function softmax(arr) {
  const m = Math.max(...arr);
  const ex = arr.map(v => Math.exp(v - m));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map(v => v / s);
}

function calcCombo(evPct, probPct) {
  return Math.round(Math.max(evPct, 0) * Math.sqrt(Math.max(probPct, 0) / 100) * 100) / 100;
}

function allActivePicks() {
  return [...customPicks, ...DATA.recent_picks];
}

function renderSpotlights() {
  const picks = allActivePicks();
  const grid = document.getElementById("spotlight-grid");
  if (!picks.length) {
    grid.innerHTML = `<div class="card empty">No positive-edge picks available.</div>`;
    return;
  }
  const bestCombo = [...picks].sort((a, b) => b.combo - a.combo)[0];
  const bestEdge = [...picks].sort((a, b) => b.edge_pct - a.edge_pct)[0];
  const bestProb = [...picks].sort((a, b) => b.prob_pct - a.prob_pct)[0];

  const cards = [
    { cls: "spot-combo", label: "🏆 Best Combo (Edge × Prob)", p: bestCombo },
    { cls: "spot-edge", label: "⚡ Highest Edge (EV%)", p: bestEdge },
    { cls: "spot-prob", label: "🎯 Highest Win Probability", p: bestProb },
  ];
  grid.innerHTML = cards.map(({ cls, label, p }) => `
    <div class="card">
      <span class="spot-label ${cls}">${label}</span>
      <div class="spot-pick">${p.pick} <span style="color:var(--accent);font-size:0.95rem;">@ ${p.odds.toFixed(2)}</span></div>
      <div class="spot-match">${p.match} · ${p.date} · <b>${p.source}</b></div>
      <div class="spot-metrics">
        <div class="metric-box"><div class="metric-k">Win Prob</div><div class="metric-v">${p.prob_pct.toFixed(1)}%</div></div>
        <div class="metric-box"><div class="metric-k">Edge (EV)</div><div class="metric-v" style="color:var(--green);">+${p.edge_pct.toFixed(1)}%</div></div>
        <div class="metric-box"><div class="metric-k">Combo</div><div class="metric-v" style="color:var(--violet);">${p.combo.toFixed(2)}</div></div>
      </div>
    </div>
  `).join("");
}

function renderFixtures() {
  const grid = document.getElementById("fixtures-grid");
  grid.innerHTML = DATA.upcoming.map((f, idx) => `
    <div class="card">
      <div class="fx-head"><span>${f.round} · ${f.date} · ${f.time}</span><span>Proj λ = <b style="color:var(--text);">${f.lam_proj.toFixed(2)}</b></span></div>
      <div class="fx-teams">${f.home_team} <span style="color:var(--muted);font-weight:500;">vs</span> ${f.away_team}</div>
      <div class="fx-stats">
        <div class="fx-pill">U 1.5<b>${f.lines["1.5"].p_under}%</b><span style="color:var(--muted);font-size:0.66rem;">≥ ${(1/(Math.max(f.lines["1.5"].p_under/100,0.01))*1.07).toFixed(2)}</span></div>
        <div class="fx-pill">U 2.5<b>${f.lines["2.5"].p_under}%</b><span style="color:var(--muted);font-size:0.66rem;">≥ ${(1/(Math.max(f.lines["2.5"].p_under/100,0.01))*1.07).toFixed(2)}</span></div>
        <div class="fx-pill">Home<b>${f.p_1x2.H}%</b><span style="color:var(--muted);font-size:0.66rem;">≥ ${f.min_odds_1x2.H.toFixed(2)}</span></div>
        <div class="fx-pill">Away<b>${f.p_1x2.A}%</b><span style="color:var(--muted);font-size:0.66rem;">≥ ${f.min_odds_1x2.A.toFixed(2)}</span></div>
      </div>
      <div class="fx-lean">
        <span>Top Lean: <b>${f.top_lean.pick}</b> (${f.top_lean.prob}% · play ≥ <b>${f.top_lean.min_odds.toFixed(2)}</b>)</span>
        <button class="btn-ghost" onclick="loadFixture(${idx})">Check Odds</button>
      </div>
    </div>
  `).join("");
}

window.loadFixture = function(idx) {
  const f = DATA.upcoming[idx];
  document.getElementById("c-home").value = f.home_team;
  document.getElementById("c-away").value = f.away_team;
  document.getElementById("c-home").scrollIntoView({ behavior: "smooth", block: "center" });
};

function renderTable() {
  const minEdge = parseFloat(document.getElementById("min-edge").value) || 2;
  const q = document.getElementById("search-box").value.trim().toLowerCase();

  let rows = allActivePicks().filter(p => {
    if (p.edge_pct < minEdge) return false;
    if (marketFilter !== "ALL" && p.market !== marketFilter) return false;
    if (q && !(p.match.toLowerCase().includes(q) || p.pick.toLowerCase().includes(q) || p.market.toLowerCase().includes(q))) return false;
    return true;
  });

  if (sortMode === "combo") rows.sort((a, b) => b.combo - a.combo || b.edge_pct - a.edge_pct);
  else if (sortMode === "edge") rows.sort((a, b) => b.edge_pct - a.edge_pct || b.prob_pct - a.prob_pct);
  else if (sortMode === "prob") rows.sort((a, b) => b.prob_pct - a.prob_pct || b.edge_pct - a.edge_pct);
  else if (sortMode === "date") rows.sort((a, b) => b.date.localeCompare(a.date) || b.combo - a.combo);

  document.getElementById("picks-count").textContent = `${rows.length} picks shown`;
  const tbody = document.getElementById("picks-tbody");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="empty">No picks match the current filters.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map((p, i) => {
    const srcTag = p.source === "LIVE CHECK" ? "tag-violet" : "tag-blue";
    return `
      <tr>
        <td class="rank ${i < 3 ? "rank-top" : ""}">${i + 1}</td>
        <td>${p.date}</td>
        <td><b>${p.match}</b></td>
        <td><span class="tag tag-amber">${p.market}</span></td>
        <td><b>${p.pick}</b></td>
        <td class="num">${p.odds.toFixed(2)}</td>
        <td class="num">${p.prob_pct.toFixed(1)}%</td>
        <td class="num" style="color:var(--green);font-weight:700;">+${p.edge_pct.toFixed(1)}%</td>
        <td class="num" style="color:var(--violet);font-weight:700;">${p.combo.toFixed(2)}</td>
        <td><span class="tag ${srcTag}">${p.source}</span></td>
      </tr>
    `;
  }).join("");
}

function populateTeams() {
  const teams = DATA.teams;
  const hSel = document.getElementById("c-home");
  const aSel = document.getElementById("c-away");
  hSel.innerHTML = teams.map(t => `<option value="${t}">${t}</option>`).join("");
  aSel.innerHTML = teams.map(t => `<option value="${t}">${t}</option>`).join("");
  if (teams.length > 1) aSel.selectedIndex = 1;
}

function evaluateCustomOdds() {
  const ht = document.getElementById("c-home").value;
  const at = document.getElementById("c-away").value;
  if (!ht || !at || ht === at) return;

  const ts = DATA.totals_state;
  const ms = DATA.moneyline_state;
  const results = [];

  // Totals evaluation
  const lineInputs = [
    { line: 1.5, ob: parseFloat(document.getElementById("c-o15").value), ub: parseFloat(document.getElementById("c-u15").value) },
    { line: 2.5, ob: parseFloat(document.getElementById("c-o25").value), ub: parseFloat(document.getElementById("c-u25").value) },
    { line: 3.5, ob: parseFloat(document.getElementById("c-o35").value), ub: parseFloat(document.getElementById("c-u35").value) },
    { line: 4.5, ob: parseFloat(document.getElementById("c-o45").value), ub: parseFloat(document.getElementById("c-u45").value) },
  ].filter(x => x.ob > 1.01 && x.ub > 1.01);

  if (lineInputs.length > 0) {
    const pairs = lineInputs.map(x => ({ line: x.line, pOver: powerDevig2(x.ob, x.ub) }));
    const lamMkt = invertLam(pairs);
    const lamCal = lamMkt * Math.exp(ts.delta_hat);
    const rh = ts.r_home[ht] || 0;
    const ra = ts.r_away[at] || 0;
    const lamTeam = Math.exp(Math.max(0.3, Math.min(2.0, ts.mu + rh + ra)));
    const lamFinal = (1 - ts.team_blend) * lamCal + ts.team_blend * lamTeam;

    for (const x of lineInputs) {
      const pOver = poissonPOver(lamFinal, x.line);
      const pUnder = 1 - pOver;
      const evO = pOver * (x.ob - 1) * (1 - COMM) - pUnder;
      const evU = pUnder * (x.ub - 1) * (1 - COMM) - pOver;
      const isU = evU >= evO;
      const ev = Math.max(evO, evU) * 100;
      const prob = (isU ? pUnder : pOver) * 100;
      const odds = isU ? x.ub : x.ob;
      results.push({
        date: new Date().toISOString().slice(0, 10),
        match: `${ht} vs ${at}`,
        home_team: ht, away_team: at,
        market: `O/U ${x.line.toFixed(1)}`,
        pick: `${isU ? "UNDER" : "OVER"} ${x.line.toFixed(1)}`,
        odds, prob_pct: Math.round(prob * 10) / 10,
        edge_pct: Math.round(ev * 10) / 10,
        combo: calcCombo(ev, prob),
        source: "LIVE CHECK",
      });
    }
  }

  // 1X2 evaluation
  const bh = parseFloat(document.getElementById("c-h").value);
  const bd = parseFloat(document.getElementById("c-d").value);
  const ba = parseFloat(document.getElementById("c-a").value);
  if (bh > 1.01 && bd > 1.01 && ba > 1.01) {
    const pm = powerDevig3(bh, bd, ba);
    const pCal = softmax(pm.map((p, i) => Math.log(Math.max(p, 1e-6)) + ms.delta[i]));
    const rh = ms.elo[ht] || 1500;
    const ra = ms.elo[at] || 1500;
    const pWin = 1 / (1 + Math.pow(10, -((rh + ms.home_adv) - ra) / 400));
    const pD = Math.max(0.08, Math.min(0.35, pCal[1]));
    const pElo = [(1 - pD) * pWin, pD, (1 - pD) * (1 - pWin)];
    const pMod = pCal.map((v, i) => (1 - ms.elo_blend) * v + ms.elo_blend * pElo[i]);
    const oddsArr = [bh, bd, ba];
    const names = [ht, "Draw", at];
    for (let j = 0; j < 3; j++) {
      const ev = (pMod[j] * (oddsArr[j] - 1) * (1 - COMM) - (1 - pMod[j])) * 100;
      const prob = pMod[j] * 100;
      results.push({
        date: new Date().toISOString().slice(0, 10),
        match: `${ht} vs ${at}`,
        home_team: ht, away_team: at,
        market: "1X2",
        pick: `BACK ${names[j]}`,
        odds: oddsArr[j],
        prob_pct: Math.round(prob * 10) / 10,
        edge_pct: Math.round(ev * 10) / 10,
        combo: calcCombo(ev, prob),
        source: "LIVE CHECK",
      });
    }
  }

  results.sort((a, b) => b.combo - a.combo || b.edge_pct - a.edge_pct);
  const box = document.getElementById("calc-results");
  if (!results.length) {
    box.style.display = "block";
    box.innerHTML = `<div class="empty">Enter at least one complete pair (Over &amp; Under) or 1X2 trio (H / D / A) to rank picks.</div>`;
    return;
  }

  // Promote positive-edge live checks into main ranked board (replacing previous check for same match)
  const key = `${ht} vs ${at}`;
  customPicks = customPicks.filter(p => p.match !== key);
  const pos = results.filter(r => r.edge_pct > 0);
  customPicks.push(...pos);
  renderSpotlights();
  renderTable();

  box.style.display = "block";
  box.innerHTML = `
    <div class="table-wrap">
      <table>
        <thead><tr><th>#</th><th>Market</th><th>Pick</th><th class="num">Odds</th><th class="num">Win Prob</th><th class="num">Edge (EV)</th><th class="num">Combo</th><th>Call</th></tr></thead>
        <tbody>
          ${results.map((r, i) => `
            <tr>
              <td class="rank ${i === 0 ? "rank-top" : ""}">${i + 1}</td>
              <td>${r.market}</td>
              <td><b>${r.pick}</b></td>
              <td class="num">${r.odds.toFixed(2)}</td>
              <td class="num">${r.prob_pct.toFixed(1)}%</td>
              <td class="num" style="color:${r.edge_pct >= 2 ? "var(--green)" : "var(--muted)"};font-weight:700;">${r.edge_pct >= 0 ? "+" : ""}${r.edge_pct.toFixed(1)}%</td>
              <td class="num">${r.combo.toFixed(2)}</td>
              <td><span class="tag ${r.edge_pct >= 2 ? "tag-green" : "tag-red"}">${r.edge_pct >= 2 ? "PLAY" : "PASS"}</span></td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;
}

document.getElementById("c-btn").addEventListener("click", evaluateCustomOdds);
document.querySelectorAll("#sort-pills .pill").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#sort-pills .pill").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    sortMode = btn.dataset.sort;
    renderTable();
  });
});
document.querySelectorAll("#market-pills .pill").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#market-pills .pill").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    marketFilter = btn.dataset.mkt;
    renderTable();
  });
});
document.getElementById("min-edge").addEventListener("change", renderTable);
document.getElementById("search-box").addEventListener("input", renderTable);

populateTeams();
renderSpotlights();
renderFixtures();
renderTable();
</script>
</body>
</html>
"""


def main() -> None:
    totals_df = pd.read_csv("reports/walk_forward_predictions.csv")
    ml_df = pd.read_csv("reports/moneyline_predictions.csv")
    with open("reports/totals_model_state.json", "r", encoding="utf-8") as fh:
        totals_state = json.load(fh)
    with open("reports/moneyline_model_state.json", "r", encoding="utf-8") as fh:
        ml_state = json.load(fh)

    fixtures_path = Path("data/upcoming_fixtures.json")
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8")) if fixtures_path.exists() else []

    teams = sorted(set(totals_state.get("r_home", {}).keys()) | set(ml_state.get("elo", {}).keys()))
    upcoming = build_upcoming_predictions(fixtures, totals_state, ml_state)
    recent_picks = build_recent_edge_picks(totals_df, ml_df, max_days_back=120)

    payload = {
        "as_of_date": totals_state.get("as_of_date", ""),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "teams": teams,
        "totals_state": totals_state,
        "moneyline_state": ml_state,
        "upcoming": upcoming,
        "recent_picks": recent_picks,
    }

    Path("docs").mkdir(parents=True, exist_ok=True)
    with open("docs/dashboard_data.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    html = HTML_TEMPLATE.replace("__PAYLOAD__", json.dumps(payload))
    with open("docs/index.html", "w", encoding="utf-8") as fh:
        fh.write(html)

    print(f"Built picks-first docs/index.html ({len(html):,} bytes) | {len(upcoming)} upcoming games | {len(recent_picks)} ranked recent +EV picks.")


if __name__ == "__main__":
    main()
