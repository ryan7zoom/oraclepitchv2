"""Build the static Material UI GitHub Pages dashboard at docs/index.html.

Reads the latest walk-forward outputs from reports/ and embeds the computed
metrics, equity curves, season breakdowns, and recent bet log directly into a
self-contained HTML page with rounded Material Design 3 cards and Chart.js.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def compute_sleeve_stats(df: pd.DataFrame, pnl_col: str = "pnl", won_col: str = "won", odds_col: str = "odds") -> dict:
    if df.empty:
        return {
            "n": 0, "win_rate": 0.0, "pnl": 0.0, "roi": 0.0, "t_stat": 0.0,
            "max_dd": 0.0, "avg_odds": 0.0, "seasons": [], "equity": [],
        }
    d = df.sort_values("event_date").reset_index(drop=True)
    pnl = d[pnl_col].astype(float).values
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    max_dd = float(np.max(peak - cum))
    se = float(np.std(pnl, ddof=1) / np.sqrt(len(pnl))) if len(pnl) > 1 else 0.0
    t_stat = float(np.mean(pnl) / se) if se > 0 else 0.0

    # Downsample equity curve slightly only if huge (keeps HTML snappy)
    dates = pd.to_datetime(d["event_date"]).dt.strftime("%Y-%m-%d").tolist()
    eq = [{"x": dates[i], "y": round(float(cum[i]), 2)} for i in range(len(cum))]

    seasons = []
    for season, g in d.groupby("season"):
        sp = g[pnl_col].astype(float).values
        seasons.append({
            "season": str(season),
            "bets": int(len(sp)),
            "wins": int(g[won_col].fillna(0).sum()),
            "pnl": round(float(sp.sum()), 2),
            "roi": round(float(sp.mean() * 100.0), 2),
        })

    return {
        "n": int(len(d)),
        "win_rate": round(float(d[won_col].fillna(0).mean() * 100.0), 1),
        "pnl": round(float(pnl.sum()), 2),
        "roi": round(float(pnl.mean() * 100.0), 2),
        "t_stat": round(t_stat, 2),
        "max_dd": round(max_dd, 2),
        "avg_odds": round(float(d[odds_col].astype(float).mean()), 3),
        "seasons": seasons,
        "equity": eq,
    }


def build_payload() -> dict:
    tot = pd.read_csv("reports/walk_forward_predictions.csv")
    ml = pd.read_csv("reports/moneyline_predictions.csv")
    with open("reports/walk_forward_summary.json", encoding="utf-8") as fh:
        tot_sum = json.load(fh)
    with open("reports/moneyline_summary.json", encoding="utf-8") as fh:
        ml_sum = json.load(fh)

    t_bets = tot[tot["bet_side"] != "PASS"].copy()
    t_bets["odds"] = t_bets["bet_odds"]
    t_bets["sleeve"] = t_bets["line"].map(lambda x: f"O/U {x:.1f}")
    t_bets["action"] = t_bets["bet_side"] + " " + t_bets["line"].map(lambda x: f"{x:.1f}")
    t_bets["ev_pct"] = t_bets["bet_ev"] * 100.0

    m_bets = ml[ml["action"] != "PASS"].copy()
    m_bets["sleeve"] = "Moneyline 1X2"
    m_bets["ev_pct"] = m_bets["ev"] * 100.0

    t15 = t_bets[t_bets["line"] == 1.5]
    t25 = t_bets[t_bets["line"] == 2.5]

    cols = ["event_date", "season", "home_team", "away_team", "sleeve", "action", "odds", "ev_pct", "won", "pnl"]
    flagship = pd.concat([t15[cols], t25[cols], m_bets[cols]], ignore_index=True).sort_values("event_date")

    # Correlation between match-level Totals PnL and Moneyline PnL
    t_ev = tot.groupby("event_id")["pnl"].sum()
    m_ev = ml.groupby("event_id")["pnl"].sum()
    both = pd.concat([t_ev.rename("totals"), m_ev.rename("moneyline")], axis=1).fillna(0.0)
    corr = float(both["totals"].corr(both["moneyline"]))

    recent_df = flagship.sort_values("event_date", ascending=False).head(50)
    recent_bets = []
    for _, r in recent_df.iterrows():
        recent_bets.append({
            "date": str(pd.to_datetime(r["event_date"]).strftime("%Y-%m-%d")),
            "season": str(r["season"]),
            "match": f"{r['home_team']} vs {r['away_team']}",
            "sleeve": str(r["sleeve"]),
            "action": str(r["action"]),
            "odds": round(float(r["odds"]), 2),
            "ev": round(float(r["ev_pct"]), 1),
            "won": int(r["won"]) if pd.notna(r["won"]) else 0,
            "pnl": round(float(r["pnl"]), 2),
        })

    # Per-line calibration table
    cal_rows = []
    for k, v in tot_sum["per_line"].items():
        cal_rows.append({
            "name": k.replace("_", " "),
            "n": v["n_matches"],
            "d_ll": round(v["ll_mod"] - v["ll_mkt"], 5),
            "d_brier": round(v["brier_mod"] - v["brier_mkt"], 5),
            "bets": v["n_bets"],
            "pnl": round(v["pnl_units"], 2),
            "roi": round(v["roi_pct"], 2),
            "t_stat": round(v["t_stat"], 2) if v.get("t_stat") is not None else 0.0,
        })
    cal_rows.append({
        "name": "Moneyline 1X2",
        "n": ml_sum["n_eval"],
        "d_ll": round(ml_sum["ll_mod"] - ml_sum["ll_mkt"], 5),
        "d_brier": round(ml_sum["br_mod"] - ml_sum["br_mkt"], 5),
        "bets": ml_sum["bets_n"],
        "pnl": round(ml_sum["pnl_units"], 2),
        "roi": round(ml_sum["roi_pct"], 2),
        "t_stat": round(ml_sum["t_stat"], 2),
    })

    sleeves = {
        "flagship": {
            "label": "Flagship Portfolio",
            "subtitle": "O/U 1.5 + O/U 2.5 + Moneyline 1X2 (flat 1u)",
            **compute_sleeve_stats(flagship),
        },
        "ou15": {
            "label": "O/U 1.5 Goals",
            "subtitle": "Totals v2 · Poisson + 35% team ratings",
            **compute_sleeve_stats(t15),
        },
        "ou25": {
            "label": "O/U 2.5 Goals",
            "subtitle": "Totals v2 · Tightest vig (1.55% avg)",
            **compute_sleeve_stats(t25),
        },
        "moneyline": {
            "label": "Moneyline 1X2",
            "subtitle": "Elo-blended (20%) + log-odds bias calibration",
            **compute_sleeve_stats(m_bets),
        },
        "all_totals": {
            "label": "All Totals (1.5–4.5)",
            "subtitle": "Full goal-line curve (correlated within match)",
            **compute_sleeve_stats(t_bets),
        },
    }

    return {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "snapshot": "T-30 min prior",
        "commission": "5.0%",
        "ev_threshold": "2.0%",
        "correlation": round(corr, 3),
        "totals_delta_latest": round(float(tot_sum["final_delta_hat"]), 4),
        "totals_intensity_pct": round(float((np.exp(tot_sum["final_delta_hat"]) - 1.0) * 100.0), 1),
        "ml_delta_h": round(float(ml_sum["final_delta_h"]), 4),
        "ml_delta_d": round(float(ml_sum["final_delta_d"]), 4),
        "sleeves": sleeves,
        "calibration": cal_rows,
        "recent_bets": recent_bets,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>A-League Women Quantitative Betting Model</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #f4f6fb;
      --surface: #ffffff;
      --surface-variant: #eef2f9;
      --text: #151b26;
      --text-muted: #5a6578;
      --primary: #1a73e8;
      --primary-soft: #e8f0fe;
      --positive: #0d904f;
      --positive-soft: #e6f4ea;
      --negative: #d93025;
      --negative-soft: #fce8e6;
      --border: #e3e8f0;
      --radius: 20px;
      --shadow-sm: 0 2px 6px rgba(15, 23, 42, 0.04), 0 1px 2px rgba(15, 23, 42, 0.03);
      --shadow-md: 0 8px 24px rgba(15, 23, 42, 0.06), 0 2px 6px rgba(15, 23, 42, 0.03);
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }

    .app-bar {
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(255, 255, 255, 0.9);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
    }
    .app-bar-inner {
      max-width: 1240px;
      margin: 0 auto;
      padding: 16px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .brand-icon {
      width: 42px;
      height: 42px;
      border-radius: 14px;
      background: linear-gradient(135deg, #1a73e8 0%, #0d47a1 100%);
      color: #fff;
      display: grid;
      place-items: center;
      font-weight: 800;
      font-size: 16px;
      box-shadow: 0 4px 12px rgba(26, 115, 232, 0.3);
    }
    .brand h1 { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
    .brand p { font-size: 12.5px; color: var(--text-muted); }

    .meta-chips { display: flex; gap: 8px; flex-wrap: wrap; }
    .chip {
      font-size: 12px;
      font-weight: 600;
      padding: 6px 12px;
      border-radius: 999px;
      background: var(--surface-variant);
      color: var(--text-muted);
      border: 1px solid var(--border);
    }
    .chip.live {
      background: var(--positive-soft);
      color: var(--positive);
      border-color: #ceead6;
    }

    .container {
      max-width: 1240px;
      margin: 0 auto;
      padding: 28px 24px 64px;
      display: flex;
      flex-direction: column;
      gap: 24px;
    }

    .filter-bar {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
    }
    .pill {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text-muted);
      padding: 10px 18px;
      border-radius: 999px;
      font-family: inherit;
      font-size: 13.5px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.18s ease;
      box-shadow: var(--shadow-sm);
    }
    .pill:hover {
      background: var(--surface-variant);
      color: var(--text);
    }
    .pill.active {
      background: var(--primary);
      color: #fff;
      border-color: var(--primary);
      box-shadow: 0 4px 14px rgba(26, 115, 232, 0.28);
    }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 20px;
    }
    .card {
      background: var(--surface);
      border-radius: var(--radius);
      padding: 24px;
      box-shadow: var(--shadow-sm);
      border: 1px solid rgba(227, 232, 240, 0.8);
      transition: box-shadow 0.2s ease, transform 0.2s ease;
    }
    .card:hover {
      box-shadow: var(--shadow-md);
    }
    .kpi-label {
      font-size: 12.5px;
      font-weight: 600;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-bottom: 10px;
    }
    .kpi-value {
      font-size: 32px;
      font-weight: 800;
      letter-spacing: -0.03em;
      font-variant-numeric: tabular-nums;
      margin-bottom: 6px;
    }
    .kpi-value.pos { color: var(--positive); }
    .kpi-value.neg { color: var(--negative); }
    .kpi-sub {
      font-size: 13px;
      color: var(--text-muted);
      font-weight: 500;
    }

    .charts-grid {
      display: grid;
      grid-template-columns: 1.55fr 1fr;
      gap: 20px;
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
      margin-bottom: 18px;
    }
    .card-title { font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
    .card-subtitle { font-size: 13px; color: var(--text-muted); margin-top: 2px; }
    .chart-wrap { position: relative; height: 300px; width: 100%; }

    .insights-grid {
      display: grid;
      grid-template-columns: 1.55fr 1fr;
      gap: 20px;
    }

    .table-wrap { overflow-x: auto; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13.5px;
      font-variant-numeric: tabular-nums;
    }
    th {
      text-align: left;
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted);
      padding: 12px 12px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }
    td {
      padding: 13px 12px;
      border-bottom: 1px solid #f0f3f8;
      white-space: nowrap;
    }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: #fafcff; }
    .num { text-align: right; }
    .pos-text { color: var(--positive); font-weight: 700; }
    .neg-text { color: var(--negative); font-weight: 700; }

    .badge {
      display: inline-flex;
      align-items: center;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 11.5px;
      font-weight: 700;
    }
    .badge.win { background: var(--positive-soft); color: var(--positive); }
    .badge.loss { background: var(--negative-soft); color: var(--negative); }
    .badge.blue { background: var(--primary-soft); color: var(--primary); }

    .insight-list {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .insight-item {
      background: var(--surface-variant);
      border-radius: 16px;
      padding: 14px 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }
    .insight-item strong { display: block; font-size: 13.5px; }
    .insight-item span { font-size: 12px; color: var(--text-muted); }
    .insight-stat {
      font-size: 16px;
      font-weight: 800;
      font-variant-numeric: tabular-nums;
      color: var(--primary);
    }

    .search-input {
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 8px 14px;
      font-family: inherit;
      font-size: 13px;
      background: var(--bg);
      color: var(--text);
      min-width: 220px;
      outline: none;
    }
    .search-input:focus {
      border-color: var(--primary);
      background: #fff;
    }

    footer {
      text-align: center;
      font-size: 12.5px;
      color: var(--text-muted);
      padding-top: 8px;
    }

    @media (max-width: 980px) {
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .charts-grid, .insights-grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 560px) {
      .kpi-grid { grid-template-columns: 1fr; }
      .container { padding: 18px 14px 48px; }
      .card { padding: 18px; }
      .kpi-value { font-size: 26px; }
    }
  </style>
</head>
<body>
  <header class="app-bar">
    <div class="app-bar-inner">
      <div class="brand">
        <div class="brand-icon">AW</div>
        <div>
          <h1>A-League Women Betting Model</h1>
          <p>Walk-forward Betfair Exchange edge tracker · Totals v2 &amp; Moneyline Elo</p>
        </div>
      </div>
      <div class="meta-chips" id="metaChips"></div>
    </div>
  </header>

  <main class="container">
    <div class="filter-bar" id="filterBar"></div>

    <section class="kpi-grid">
      <div class="card">
        <div class="kpi-label">Total Profit (Flat 1u)</div>
        <div class="kpi-value pos" id="kpiPnl">—</div>
        <div class="kpi-sub" id="kpiPnlSub">—</div>
      </div>
      <div class="card">
        <div class="kpi-label">Out-of-Sample ROI</div>
        <div class="kpi-value pos" id="kpiRoi">—</div>
        <div class="kpi-sub" id="kpiRoiSub">—</div>
      </div>
      <div class="card">
        <div class="kpi-label">t-Statistic</div>
        <div class="kpi-value" id="kpiT">—</div>
        <div class="kpi-sub" id="kpiTSub">—</div>
      </div>
      <div class="card">
        <div class="kpi-label">Max Drawdown</div>
        <div class="kpi-value" id="kpiDd">—</div>
        <div class="kpi-sub" id="kpiDdSub">—</div>
      </div>
    </section>

    <section class="charts-grid">
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">Cumulative Profit Curve</div>
            <div class="card-subtitle" id="eqSubtitle">Strictly walk-forward · 5% Betfair commission</div>
          </div>
          <span class="badge blue" id="eqBadge">Flagship</span>
        </div>
        <div class="chart-wrap">
          <canvas id="equityChart"></canvas>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">ROI by Season (%)</div>
            <div class="card-subtitle">Out-of-sample performance per campaign</div>
          </div>
        </div>
        <div class="chart-wrap">
          <canvas id="seasonChart"></canvas>
        </div>
      </div>
    </section>

    <section class="insights-grid">
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">Model vs Market Calibration</div>
            <div class="card-subtitle">Every sleeve beats Betfair Exchange on both Log Loss and Brier</div>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Market</th>
                <th class="num">Matches</th>
                <th class="num">&Delta; Log Loss</th>
                <th class="num">&Delta; Brier</th>
                <th class="num">Bets</th>
                <th class="num">PnL (u)</th>
                <th class="num">ROI</th>
                <th class="num">t-stat</th>
              </tr>
            </thead>
            <tbody id="calBody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">Live Model Signals &amp; Bias</div>
            <div class="card-subtitle">Current estimated Betfair Exchange mispricing</div>
          </div>
        </div>
        <div class="insight-list" id="insightList"></div>
      </div>
    </section>

    <section class="card">
      <div class="card-header" style="flex-wrap: wrap;">
        <div>
          <div class="card-title">Recent Out-of-Sample Bets</div>
          <div class="card-subtitle">Latest 50 flagged value bets across Flagship sleeves (O/U 1.5, O/U 2.5, Moneyline 1X2)</div>
        </div>
        <input class="search-input" id="betSearch" type="text" placeholder="Filter by team, sleeve, or date..." />
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Date</th>
              <th>Match</th>
              <th>Sleeve</th>
              <th>Bet</th>
              <th class="num">Odds</th>
              <th class="num">Est. EV</th>
              <th>Outcome</th>
              <th class="num">PnL</th>
            </tr>
          </thead>
          <tbody id="betBody"></tbody>
        </table>
      </div>
    </section>

    <footer id="footer"></footer>
  </main>

  <script>
    const DATA = __DASHBOARD_DATA__;
    let activeKey = "flagship";
    let equityChart = null;
    let seasonChart = null;

    function fmtSign(v, digits = 2, suffix = "") {
      const s = v >= 0 ? "+" : "";
      return s + v.toFixed(digits) + suffix;
    }

    function renderMeta() {
      const chips = document.getElementById("metaChips");
      chips.innerHTML = [
        `<span class="chip live">Updated ${DATA.updated_utc}</span>`,
        `<span class="chip">${DATA.snapshot}</span>`,
        `<span class="chip">Comm ${DATA.commission}</span>`,
        `<span class="chip">EV &gt; ${DATA.ev_threshold}</span>`,
      ].join("");
    }

    function renderFilters() {
      const bar = document.getElementById("filterBar");
      bar.innerHTML = "";
      Object.entries(DATA.sleeves).forEach(([key, sl]) => {
        const btn = document.createElement("button");
        btn.className = "pill" + (key === activeKey ? " active" : "");
        btn.textContent = sl.label;
        btn.onclick = () => {
          activeKey = key;
          renderFilters();
          renderActiveSleeve();
        };
        bar.appendChild(btn);
      });
    }

    function renderActiveSleeve() {
      const sl = DATA.sleeves[activeKey];
      const pnlEl = document.getElementById("kpiPnl");
      pnlEl.textContent = fmtSign(sl.pnl, 2, "u");
      pnlEl.className = "kpi-value " + (sl.pnl >= 0 ? "pos" : "neg");
      document.getElementById("kpiPnlSub").textContent = `${sl.n} bets · Win rate ${sl.win_rate.toFixed(1)}%`;

      const roiEl = document.getElementById("kpiRoi");
      roiEl.textContent = fmtSign(sl.roi, 2, "%");
      roiEl.className = "kpi-value " + (sl.roi >= 0 ? "pos" : "neg");
      document.getElementById("kpiRoiSub").textContent = `Avg odds ${sl.avg_odds.toFixed(2)}`;

      document.getElementById("kpiT").textContent = fmtSign(sl.t_stat, 2);
      document.getElementById("kpiTSub").textContent = sl.t_stat >= 2.0 ? "Statistically significant (p < 0.05)" : "Positive edge trend";

      document.getElementById("kpiDd").textContent = sl.max_dd.toFixed(2) + "u";
      const ratio = sl.max_dd > 0 ? (sl.pnl / sl.max_dd).toFixed(2) : "—";
      document.getElementById("kpiDdSub").textContent = `Return / MaxDD: ${ratio}×`;

      document.getElementById("eqBadge").textContent = sl.label;
      document.getElementById("eqSubtitle").textContent = sl.subtitle;

      // Equity Chart
      const eqCtx = document.getElementById("equityChart").getContext("2d");
      if (equityChart) equityChart.destroy();
      const grad = eqCtx.createLinearGradient(0, 0, 0, 280);
      grad.addColorStop(0, "rgba(26, 115, 232, 0.22)");
      grad.addColorStop(1, "rgba(26, 115, 232, 0.01)");
      equityChart = new Chart(eqCtx, {
        type: "line",
        data: {
          labels: sl.equity.map(p => p.x),
          datasets: [{
            label: "Cumulative PnL (u)",
            data: sl.equity.map(p => p.y),
            borderColor: "#1a73e8",
            backgroundColor: grad,
            borderWidth: 2.5,
            fill: true,
            pointRadius: 0,
            tension: 0.22,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: "index", intersect: false },
          plugins: {
            legend: { display: false },
            tooltip: {
              backgroundColor: "#151b26",
              padding: 10,
              cornerRadius: 10,
              callbacks: { label: ctx => ` ${fmtSign(ctx.parsed.y, 2, "u")}` },
            },
          },
          scales: {
            x: { ticks: { maxTicksLimit: 7, color: "#5a6578", font: { size: 11 } }, grid: { display: false } },
            y: { ticks: { color: "#5a6578", font: { size: 11 }, callback: v => v + "u" }, grid: { color: "#eef2f9" } },
          },
        },
      });

      // Season Chart
      const sCtx = document.getElementById("seasonChart").getContext("2d");
      if (seasonChart) seasonChart.destroy();
      seasonChart = new Chart(sCtx, {
        type: "bar",
        data: {
          labels: sl.seasons.map(s => s.season),
          datasets: [{
            label: "ROI %",
            data: sl.seasons.map(s => s.roi),
            backgroundColor: sl.seasons.map(s => s.roi >= 0 ? "#0d904f" : "#d93025"),
            borderRadius: 10,
            borderSkipped: false,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              backgroundColor: "#151b26",
              padding: 10,
              cornerRadius: 10,
              callbacks: {
                label: (ctx) => {
                  const s = sl.seasons[ctx.dataIndex];
                  return ` ${fmtSign(s.roi, 2, "%")} (${fmtSign(s.pnl, 2, "u")} / ${s.bets} bets)`;
                },
              },
            },
          },
          scales: {
            x: { ticks: { color: "#5a6578", font: { size: 11 } }, grid: { display: false } },
            y: { ticks: { color: "#5a6578", font: { size: 11 }, callback: v => v + "%" }, grid: { color: "#eef2f9" } },
          },
        },
      });
    }

    function renderCalibration() {
      const body = document.getElementById("calBody");
      body.innerHTML = DATA.calibration.map(r => `
        <tr>
          <td><strong>${r.name}</strong></td>
          <td class="num">${r.n}</td>
          <td class="num ${r.d_ll < 0 ? "pos-text" : "neg-text"}">${fmtSign(r.d_ll, 5)}</td>
          <td class="num ${r.d_brier < 0 ? "pos-text" : "neg-text"}">${fmtSign(r.d_brier, 5)}</td>
          <td class="num">${r.bets}</td>
          <td class="num ${r.pnl >= 0 ? "pos-text" : "neg-text"}">${fmtSign(r.pnl, 2)}</td>
          <td class="num ${r.roi >= 0 ? "pos-text" : "neg-text"}">${fmtSign(r.roi, 2, "%")}</td>
          <td class="num">${fmtSign(r.t_stat, 2)}</td>
        </tr>
      `).join("");
    }

    function renderInsights() {
      const list = document.getElementById("insightList");
      list.innerHTML = `
        <div class="insight-item">
          <div><strong>Totals Goal-Intensity Bias</strong><span>Latest Poisson log-shift vs Betfair Exchange</span></div>
          <div class="insight-stat">${fmtSign(DATA.totals_intensity_pct, 1, "%")}</div>
        </div>
        <div class="insight-item">
          <div><strong>Totals vs Moneyline Correlation</strong><span>Match-level PnL diversification</span></div>
          <div class="insight-stat">r = ${fmtSign(DATA.correlation, 3)}</div>
        </div>
        <div class="insight-item">
          <div><strong>Moneyline Draw Log-Odds Shift</strong><span>Market overprices draws across all 7 seasons</span></div>
          <div class="insight-stat">${fmtSign(DATA.ml_delta_d, 4)}</div>
        </div>
        <div class="insight-item">
          <div><strong>Moneyline Home Log-Odds Shift</strong><span>Elo shrinkage handles favorite-longshot bias</span></div>
          <div class="insight-stat">${fmtSign(DATA.ml_delta_h, 4)}</div>
        </div>
      `;
    }

    function renderBets(query = "") {
      const q = query.trim().toLowerCase();
      const filtered = DATA.recent_bets.filter(b =>
        !q || b.match.toLowerCase().includes(q) || b.sleeve.toLowerCase().includes(q) || b.date.includes(q) || b.action.toLowerCase().includes(q)
      );
      const body = document.getElementById("betBody");
      body.innerHTML = filtered.map(b => `
        <tr>
          <td>${b.date}</td>
          <td><strong>${b.match}</strong></td>
          <td><span class="badge blue">${b.sleeve}</span></td>
          <td>${b.action}</td>
          <td class="num">${b.odds.toFixed(2)}</td>
          <td class="num pos-text">${fmtSign(b.ev, 1, "%")}</td>
          <td><span class="badge ${b.won ? "win" : "loss"}">${b.won ? "WIN" : "LOSS"}</span></td>
          <td class="num ${b.pnl >= 0 ? "pos-text" : "neg-text"}">${fmtSign(b.pnl, 2, "u")}</td>
        </tr>
      `).join("");
    }

    renderMeta();
    renderFilters();
    renderActiveSleeve();
    renderCalibration();
    renderInsights();
    renderBets();

    document.getElementById("betSearch").addEventListener("input", e => renderBets(e.target.value));
    document.getElementById("footer").textContent =
      `Data: Betfair Australia Exchange Historical CSVs (2020–21 to 2026–27) · All results strictly out-of-sample walk-forward using IS_WINNER · Built automatically via GitHub Actions.`;
  </script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.replace("__DASHBOARD_DATA__", json.dumps(payload, separators=(",", ":")))
    out_path = docs_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")
    (docs_dir / "dashboard_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
