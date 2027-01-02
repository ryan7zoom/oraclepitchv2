"""
engine/v2/shots_run.py

Focused daily runner for Team Shots (Over) and Team Shots on Target (Over).
Outputs directly to:
  * docs/index.html             (Material Design carded UI for GitHub Pages)
  * data/v2/shots_latest.json   (ladders, fair prices, recent hit rates)
  * data/v2/shots_backtest.json (2025+ walk-forward calibration & log loss)

Usage:
  python -m engine.v2.shots_run --days 3
  python -m engine.v2.shots_run --backtest-only
"""

import argparse
import json
import os
from datetime import date, datetime, timedelta, timezone
from html import escape
from typing import Dict, List

import numpy as np

from engine.trends.names import display
from engine.v2 import dc_mle, shots_ledger, shots_model
from engine.v2.aleague_w_view import (
    load_dashboard as load_aleague_w_dashboard,
    render_section as render_aleague_w_section,
)
from engine.v2.features import LEAGUES, LEAGUE_NAMES, TeamBook
from engine.v2.fixtures import Fixture, fetch as fetch_fixtures, from_json
from engine.v2.prediction_view import render_prediction_panel

GMT8 = timezone(timedelta(hours=8))
DEFAULT_JSON = "data/v2/shots_latest.json"
DEFAULT_HTML = "docs/index.html"
DEFAULT_BT = "data/v2/shots_backtest.json"
RAW_MEN_LEAGUE = "aleague_men"
TREND_GROUP_ORDER = (
    "results", "doublechance", "totals", "handicaps", "btts",
    "shots", "corners", "cards", "offsides", "fouls", "correctscore",
)
TREND_GROUP_LABELS = {
    "results": "Match Result",
    "doublechance": "Double Chance",
    "totals": "Goals",
    "handicaps": "Handicap",
    "btts": "Both Teams To Score",
    "shots": "Shots on Target",
    "corners": "Corners",
    "cards": "Cards",
    "offsides": "Offsides",
    "fouls": "Fouls",
    "correctscore": "Correct Score",
}


def _recent_hits(book: TeamBook, league: str, team: str, stat: str, line: float,
                 as_of: date, window: int = 10, role: str = "for") -> Dict[str, object]:
    """Recent hit rate for `team` taking (role='for') or allowing (role='against') > line."""
    fh, fa = shots_model.STATS[stat][0], shots_model.STATS[stat][1]
    vals = []
    for m in reversed(book._games(league, team, as_of)):
        if not m.finished:
            continue
        vh, va = getattr(m, fh), getattr(m, fa)
        if vh is None or va is None:
            continue
        home = m.home == team
        if role == "for":
            vals.append(float(vh if home else va))
        else:
            vals.append(float(va if home else vh))
        if len(vals) >= window:
            break
    if not vals:
        return {"hits": 0, "n": 0, "avg": None}
    hits = sum(1 for v in vals if v > line)
    return {"hits": hits, "n": len(vals), "avg": round(sum(vals) / len(vals), 1)}


def _recent_saves_hits(book: TeamBook, league: str, team: str, line: float,
                       as_of: date, window: int = 10) -> Dict[str, object]:
    """Recent hit rate for `team` goalkeeper saves proxy (opp_sot - opp_goals) > line."""
    vals = []
    for m in reversed(book._games(league, team, as_of)):
        if not m.finished:
            continue
        if m.sot_h is None or m.sot_a is None or m.ft_h is None or m.ft_a is None:
            continue
        home = m.home == team
        sv = max(0.0, float((m.sot_a - m.ft_a) if home else (m.sot_h - m.ft_h)))
        vals.append(sv)
        if len(vals) >= window:
            break
    if not vals:
        return {"over_hits": 0, "under_hits": 0, "n": 0, "avg": None}
    over_hits = sum(1 for v in vals if v > line)
    return {
        "over_hits": over_hits,
        "under_hits": len(vals) - over_hits,
        "n": len(vals),
        "avg": round(sum(vals) / len(vals), 1),
    }


def _recent_venue_games(book: TeamBook, league: str, team: str, venue: str,
                        as_of: date, limit: int = 10,
                        sot_fit: shots_model.ShotModelFit = None) -> List[dict]:
    """Last `limit` finished matches at `venue` ('home' or 'away'), latest to oldest."""
    want_home = venue == "home"
    tough_cut = soft_cut = None
    if sot_fit is not None and len(sot_fit.allowed) >= 8:
        tough_cut = float(np.percentile(sot_fit.allowed, 25))
        soft_cut = float(np.percentile(sot_fit.allowed, 75))
    out = []
    for m in reversed(book._games(league, team, as_of)):
        if not m.finished:
            continue
        is_home = m.home == team
        if is_home != want_home:
            continue
        sh = m.sh_h if is_home else m.sh_a
        sot = m.sot_h if is_home else m.sot_a
        opp_sot = m.sot_a if is_home else m.sot_h
        opp_ft = m.ft_a if is_home else m.ft_h
        if sh is None and sot is None:
            continue
        opp = m.away if is_home else m.home
        sv = None
        if opp_sot is not None and opp_ft is not None:
            sv = max(0, int(opp_sot - opp_ft))
        def_tier = ""
        if sot_fit is not None and opp in sot_fit.teams:
            a_val = float(sot_fit.allowed[sot_fit.teams[opp]])
            if tough_cut is not None and a_val <= tough_cut:
                def_tier = "tough"
            elif soft_cut is not None and a_val >= soft_cut:
                def_tier = "soft"
        out.append({
            "date": m.date.isoformat(),
            "date_short": m.date.strftime("%d %b"),
            "opp": display(opp),
            "shots": int(sh) if sh is not None else None,
            "sot": int(sot) if sot is not None else None,
            "saves": sv,
            "def_tier": def_tier,
        })
        if len(out) >= limit:
            break
    return out


def backtest(data_dir: str = "data/matches", from_season: int = 2025) -> dict:
    book = TeamBook.from_dir(data_dir)
    leagues = [lg for lg in LEAGUES if lg != "saudi"]
    summary = {}
    dc_fits = {}
    sh_fits = {}
    for lg in leagues:
        for d in sorted({m.date for m in book.raw[lg] if m.season >= from_season and m.finished}):
            dc_fits[(lg, d)] = dc_mle.fit(book.raw[lg], lg, d)
            sh_fits[(lg, d)] = shots_model.fit(book.raw[lg], lg, "shots", d)
    for stat, lines in (("shots", (9.5, 11.5, 13.5)), ("sot", (2.5, 3.5, 4.5, 5.5))):
        fh, fa = shots_model.STATS[stat][0], shots_model.STATS[stat][1]
        fits = sh_fits if stat == "shots" else {}
        if stat != "shots":
            for lg in leagues:
                for d in sorted({m.date for m in book.raw[lg] if m.season >= from_season and m.finished}):
                    fits[(lg, d)] = shots_model.fit(book.raw[lg], lg, stat, d)
        b_gap = shots_model.SHOTS_GOAL_GAP_B if stat == "shots" else shots_model.SOT_GOAL_GAP_B
        w_sh = shots_model.SOT_SHOTS_BLEND_W if stat == "sot" else 0.0
        rows = []
        for ln in lines:
            ps, ys = [], []
            for lg in leagues:
                for m in book.raw[lg]:
                    if m.season < from_season or not m.finished:
                        continue
                    yh, ya = getattr(m, fh), getattr(m, fa)
                    if yh is None or ya is None:
                        continue
                    f = fits[(lg, m.date)]
                    mh, ma = f.expected(m.home, m.away)
                    if w_sh:
                        fs = sh_fits[(lg, m.date)]
                        sh_h, sh_a = fs.expected(m.home, m.away)
                        r_h = float(np.exp((f.mu + f.hfa) - (fs.mu + fs.hfa)))
                        r_a = float(np.exp(f.mu - fs.mu))
                        mh = float((mh ** (1.0 - w_sh)) * ((sh_h * r_h) ** w_sh))
                        ma = float((ma ** (1.0 - w_sh)) * ((sh_a * r_a) ** w_sh))
                    if b_gap:
                        gh, ga = dc_fits[(lg, m.date)].lambdas(m.home, m.away)
                        gap = gh - ga
                        mh *= float(np.exp(b_gap * gap))
                        ma *= float(np.exp(-b_gap * gap))
                    ps.append(f.p_over(mh, ln)); ys.append(1.0 if yh > ln else 0.0)
                    ps.append(f.p_over(ma, ln)); ys.append(1.0 if ya > ln else 0.0)
            p = np.asarray(ps, dtype=float)
            y = np.asarray(ys, dtype=float)
            ll = float(-np.mean(y * np.log(np.clip(p, 1e-6, 1 - 1e-6))
                                + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1 - 1e-6))))
            rows.append({
                "line": ln, "n": int(len(y)),
                "pred": round(float(p.mean()), 4),
                "actual": round(float(y.mean()), 4),
                "err": round(float(y.mean() - p.mean()), 4),
                "logloss": round(ll, 4),
            })
        summary[stat] = rows
    # Goalkeeper saves proxy: max(0, opp_sot - opp_goals) via derived E[opp_SOT] - E[opp_Goals]
    sot_fits = {}
    sv_rates = {}
    for lg in leagues:
        for d in sorted({m.date for m in book.raw[lg] if m.season >= from_season and m.finished}):
            sot_fits[(lg, d)] = shots_model.fit(book.raw[lg], lg, "sot", d)
            sv_rates[(lg, d)] = shots_model.league_save_rate(book.raw[lg], d)
    sv_rows = []
    for ln in (1.5, 2.5, 3.5, 4.5):
        ps, ys = [], []
        for lg in leagues:
            for m in book.raw[lg]:
                if m.season < from_season or not m.finished:
                    continue
                if m.sot_h is None or m.sot_a is None or m.ft_h is None or m.ft_a is None:
                    continue
                f_sot = sot_fits[(lg, m.date)]
                f_sh = sh_fits[(lg, m.date)]
                sot_h, sot_a = f_sot.expected(m.home, m.away)
                sh_h, sh_a = f_sh.expected(m.home, m.away)
                w_sh = shots_model.SOT_SHOTS_BLEND_W
                r_h = float(np.exp((f_sot.mu + f_sot.hfa) - (f_sh.mu + f_sh.hfa)))
                r_a = float(np.exp(f_sot.mu - f_sh.mu))
                sot_h = float((sot_h ** (1.0 - w_sh)) * ((sh_h * r_h) ** w_sh))
                sot_a = float((sot_a ** (1.0 - w_sh)) * ((sh_a * r_a) ** w_sh))
                gh, ga = dc_fits[(lg, m.date)].lambdas(m.home, m.away)
                gap = gh - ga
                sot_h *= float(np.exp(shots_model.SOT_GOAL_GAP_B * gap))
                sot_a *= float(np.exp(-shots_model.SOT_GOAL_GAP_B * gap))
                lg_sr = sv_rates[(lg, m.date)]
                mu_sv_h = shots_model.expected_saves(sot_a, ga, lg_sr)
                mu_sv_a = shots_model.expected_saves(sot_h, gh, lg_sr)
                sv_h = max(0, m.sot_a - m.ft_a)
                sv_a = max(0, m.sot_h - m.ft_h)
                lh = shots_model.saves_ou_ladder(mu_sv_h, (ln,))[0]["over_prob"]
                la = shots_model.saves_ou_ladder(mu_sv_a, (ln,))[0]["over_prob"]
                ps.extend([lh, la])
                ys.extend([1.0 if sv_h > ln else 0.0, 1.0 if sv_a > ln else 0.0])
        p = np.asarray(ps, dtype=float)
        y = np.asarray(ys, dtype=float)
        ll = float(-np.mean(y * np.log(np.clip(p, 1e-6, 1 - 1e-6))
                            + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1 - 1e-6))))
        sv_rows.append({
            "line": ln, "n": int(len(y)),
            "pred": round(float(p.mean()), 4),
            "actual": round(float(y.mean()), 4),
            "err": round(float(y.mean() - p.mean()), 4),
            "logloss": round(ll, 4),
        })
    summary["saves"] = sv_rows
    return {"generated_at": datetime.now(timezone.utc).isoformat(),
            "from_season": from_season, "leagues": leagues, "summary": summary}


def _pick_shots_lines(mu: float) -> tuple:
    """Five lines centered on main line (nearest integer to expected shots):
    2 below, main, and 2 over.
    e.g. exp ~15 -> (12.5 [13+], 13.5 [14+], 14.5 [15+], 15.5 [16+], 16.5 [17+])."""
    main_int = max(8, int(round(mu)))
    return tuple(main_int + offset - 0.5 for offset in (-2, -1, 0, 1, 2))


MIN_STRONG_FAIR = 1.30
MAX_STRONG_PROB = 1.0 / MIN_STRONG_FAIR  # ~0.769; exclude heavy chalk like 1.16-1.29


def _pick_sot_lines(mu: float) -> tuple:
    """Five lines centered on main line (nearest integer to expected SOT):
    2 below, main, and 2 over.
    e.g. exp ~4 -> (1.5 [2+], 2.5 [3+], 3.5 [4+], 4.5 [5+], 5.5 [6+])."""
    main_int = max(3, int(round(mu)))
    return tuple(main_int + offset - 0.5 for offset in (-2, -1, 0, 1, 2))


def _pick_saves_lines(mu: float) -> tuple:
    """Three lines centered on main line (1 below, main, 1 over) for GK saves O/U.
    e.g. exp ~3.0 -> (1.5, 2.5, 3.5)."""
    main_int = max(2, int(round(mu)))
    return (main_int - 1.5, main_int - 0.5, main_int + 0.5)


def build_fixtures(fixtures: List[Fixture], data_dir: str = "data/matches",
                   now: datetime = None) -> dict:
    now = now or datetime.now(timezone.utc)
    book = TeamBook.from_dir(data_dir)
    fits: Dict[tuple, shots_model.ShotModelFit] = {}
    dc_fits = {}
    items = []
    for fx in fixtures:
        if fx.home not in book.teams(fx.league) or fx.away not in book.teams(fx.league):
            continue
        dk = (fx.league, fx.date)
        if dk not in dc_fits:
            dc_fits[dk] = dc_mle.fit(book.raw[fx.league], fx.league, fx.date)
        gh, ga = dc_fits[dk].lambdas(fx.home, fx.away)
        gap = gh - ga
        teams_out = {}
        sh_pair = None
        fs_ref = None
        for stat in ("shots", "sot"):
            k = (fx.league, fx.date, stat)
            if k not in fits:
                fits[k] = shots_model.fit(book.raw[fx.league], fx.league, stat, fx.date)
            f = fits[k]
            mu_h, mu_a = f.expected(fx.home, fx.away)
            if stat == "shots":
                sh_pair = (mu_h, mu_a)
                fs_ref = f
            elif shots_model.SOT_SHOTS_BLEND_W and sh_pair is not None and fs_ref is not None:
                w_sh = shots_model.SOT_SHOTS_BLEND_W
                r_h = float(np.exp((f.mu + f.hfa) - (fs_ref.mu + fs_ref.hfa)))
                r_a = float(np.exp(f.mu - fs_ref.mu))
                mu_h = float((mu_h ** (1.0 - w_sh)) * ((sh_pair[0] * r_h) ** w_sh))
                mu_a = float((mu_a ** (1.0 - w_sh)) * ((sh_pair[1] * r_a) ** w_sh))
            b_gap = shots_model.SHOTS_GOAL_GAP_B if stat == "shots" else shots_model.SOT_GOAL_GAP_B
            if b_gap:
                mu_h *= float(np.exp(b_gap * gap))
                mu_a *= float(np.exp(-b_gap * gap))
            sides = {}
            for side, team, opp, mu in (("home", fx.home, fx.away, mu_h),
                                        ("away", fx.away, fx.home, mu_a)):
                pick_lines = _pick_shots_lines(mu) if stat == "shots" else _pick_sot_lines(mu)
                ladder = []
                for idx_l, row in enumerate(f.over_ladder(mu, pick_lines)):
                    ln = row["line"]
                    plus_label = f"{int(round(ln + 0.5))}+"
                    role_tag = "main" if idx_l == 2 else ("low" if idx_l < 2 else "high")
                    t_rec = _recent_hits(book, fx.league, team, stat, ln, fx.date, 10, "for")
                    o_rec = _recent_hits(book, fx.league, opp, stat, ln, fx.date, 10, "against")
                    strong = (0.65 <= row["prob"] <= MAX_STRONG_PROB
                              and row["fair"] >= MIN_STRONG_FAIR
                              and t_rec["n"] >= 8 and o_rec["n"] >= 8
                              and t_rec["hits"] / t_rec["n"] >= 0.60
                              and o_rec["hits"] / o_rec["n"] >= 0.60)
                    ladder.append({**row, "plus": plus_label, "role": role_tag,
                                   "team_rec": t_rec, "opp_rec": o_rec, "strong": strong})
                sides[side] = {"team": display(team), "expected": round(mu, 2), "ladder": ladder}
            teams_out[stat] = {"alpha": round(f.alpha, 4), **sides}
        # Goalkeeper saves (Binomial thinning: E[opp_SOT] * shrunk_save_rate, NB alpha=0.05)
        sot_h_mu = teams_out["sot"]["home"]["expected"]
        sot_a_mu = teams_out["sot"]["away"]["expected"]
        lg_sr = shots_model.league_save_rate(book.raw[fx.league], fx.date)
        sv_sides = {}
        for side, team, mu_sv in (
            ("home", fx.home, shots_model.expected_saves(sot_a_mu, ga, lg_sr)),
            ("away", fx.away, shots_model.expected_saves(sot_h_mu, gh, lg_sr)),
        ):
            sv_lines = _pick_saves_lines(mu_sv)
            sv_ladder = []
            for idx_l, row in enumerate(shots_model.saves_ou_ladder(mu_sv, sv_lines)):
                ln = row["line"]
                role_tag = "main" if idx_l == 1 else ("low" if idx_l == 0 else "high")
                rec = _recent_saves_hits(book, fx.league, team, ln, fx.date, 10)
                sv_ladder.append({**row, "role": role_tag, "rec": rec})
            sv_sides[side] = {"team": display(team), "expected": round(mu_sv, 2), "ladder": sv_ladder}
        teams_out["saves"] = {"alpha": shots_model.SAVES_NB_ALPHA, **sv_sides}
        items.append({
            "league": fx.league,
            "league_name": LEAGUE_NAMES.get(fx.league, fx.league),
            "date": fx.date.isoformat(),
            "date_label": fx.date.strftime("%a %d %b"),
            "kickoff": fx.kickoff.astimezone(GMT8).strftime("%H:%M") if fx.kickoff else "TBC",
            "home": display(fx.home), "away": display(fx.away),
            "home_raw": fx.home, "away_raw": fx.away,
            "last5": {
                "home": _recent_venue_games(book, fx.league, fx.home, "home", fx.date, 10,
                                            fits.get((fx.league, fx.date, "sot"))),
                "away": _recent_venue_games(book, fx.league, fx.away, "away", fx.date, 10,
                                            fits.get((fx.league, fx.date, "sot"))),
            },
            "markets": teams_out,
        })
    return {"generated_at": now.isoformat(), "fixtures": items}


CSS = """
:root {
  --bg: #f4f6f8;
  --surface: #ffffff;
  --surface-2: #f8fafc;
  --ink: #0f172a;
  --muted: #64748b;
  --border: #e2e8f0;
  --accent: #0d9488;
  --accent-soft: #e6f7f5;
  --accent-ink: #0b5d56;
  --good-bg: #e7f8ef;
  --good-ink: #0a6e3e;
  --bad-bg: rgba(220, 38, 38, 0.10);
  --bad-ink: #dc2626;
}
[data-theme="dark"] {
  --bg: #0e1318;
  --surface: #161d24;
  --surface-2: #1c252e;
  --ink: #edf2f7;
  --muted: #93a4b6;
  --border: #25313d;
  --accent: #2dd4bf;
  --accent-soft: rgba(45, 212, 191, 0.12);
  --accent-ink: #5eead4;
  --good-bg: rgba(16, 185, 129, 0.14);
  --good-ink: #6ee7b7;
  --bad-bg: rgba(248, 113, 113, 0.14);
  --bad-ink: #f87171;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: "Inter", "Roboto", system-ui, -apple-system, sans-serif;
  background: var(--bg);
  color: var(--ink);
  -webkit-font-smoothing: antialiased;
  line-height: 1.4;
}
.wrap {
  max-width: 920px;
  margin: 0 auto;
  padding: 12px 10px 32px;
}
.appbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
  padding: 12px 14px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
}
.brand { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.brand-row { display: flex; align-items: center; gap: 8px; }
.dot {
  width: 10px; height: 10px; border-radius: 999px;
  background: var(--accent);
  box-shadow: 0 0 0 3px var(--accent-soft);
  flex-shrink: 0;
}
h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
.stamp { font-size: 11.5px; color: var(--muted); }
.theme-btn {
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--ink);
  font: inherit;
  font-size: 12px;
  font-weight: 600;
  padding: 7px 12px;
  border-radius: 999px;
  cursor: pointer;
  white-space: nowrap;
}
.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 10px;
}
.chip {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  font: inherit;
  font-size: 12px;
  font-weight: 600;
  padding: 6px 12px;
  border-radius: 999px;
  cursor: pointer;
}
.chip.active {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}
[data-theme="dark"] .chip.active { color: #0b1615; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  margin-bottom: 10px;
  overflow: hidden;
}
details.match-card > summary {
  list-style: none;
  cursor: pointer;
  padding: 12px 14px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  user-select: none;
}
details.match-card > summary::-webkit-details-marker { display: none; }
details.match-card > summary:hover { background: var(--surface-2); }
.sum-left { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
.sum-right { display: flex; align-items: center; gap: 8px; flex: none; }
h3 { margin: 0; font-size: 15px; font-weight: 700; letter-spacing: -0.01em; }
.sub { font-size: 11.5px; color: var(--muted); }
.edge-badge {
  font-size: 11px; font-weight: 700;
  padding: 2px 8px; border-radius: 999px;
  background: var(--good-bg); color: var(--good-ink);
  white-space: nowrap;
}
.chev {
  width: 22px; height: 22px; border-radius: 999px;
  display: inline-flex; align-items: center; justify-content: center;
  background: var(--surface-2); border: 1px solid var(--border);
  color: var(--muted); font-size: 11px;
  transition: transform 0.15s ease;
}
details.match-card[open] .chev {
  transform: rotate(180deg);
  color: var(--accent-ink);
  background: var(--accent-soft);
  border-color: transparent;
}
.match-body {
  border-top: 1px solid var(--border);
  padding: 0 12px 10px;
}
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th, td {
  padding: 8px 6px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  vertical-align: middle;
}
tr:last-child td { border-bottom: none; }
th {
  font-size: 10px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.04em; color: var(--muted);
  padding-top: 10px; padding-bottom: 6px;
}
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr.edge-row td { background: var(--good-bg); }
tr.edge-row td:first-child { font-weight: 600; }
.edge-pill {
  display: inline-block;
  font-size: 11px;
  font-weight: 700;
  padding: 2px 6px;
  border-radius: 6px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.edge-pos { background: var(--good-bg); color: var(--good-ink); }
tr.edge-row .edge-pos { background: transparent; padding: 0; }
.edge-neg { background: var(--bad-bg); color: var(--bad-ink); }
.edge-flat { color: var(--muted); }
.trend-main { line-height: 1.3; }
.trend-facts {
  margin-top: 2px;
  font-size: 11px;
  font-weight: 400;
  color: var(--muted);
  line-height: 1.35;
}
.prediction-panel {
  margin: 10px 0 8px;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface-2);
  overflow: hidden;
}
.prediction-panel > summary {
  list-style: none;
  cursor: pointer;
  padding: 9px 11px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  user-select: none;
}
.prediction-panel > summary::-webkit-details-marker { display: none; }
.prediction-panel > summary:hover { background: var(--accent-soft); }
.pred-summary { display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px 8px; min-width: 0; }
.pred-summary-title { font-size: 12.5px; font-weight: 700; }
.pred-summary-pick { font-size: 11.5px; color: var(--muted); }
.pred-chev {
  width: 20px; height: 20px; border-radius: 999px; flex: none;
  display: inline-flex; align-items: center; justify-content: center;
  color: var(--muted); font-size: 10px;
  transition: transform 0.15s ease;
}
.prediction-panel[open] .pred-chev { transform: rotate(180deg); color: var(--accent-ink); }
.prediction-body { border-top: 1px solid var(--border); padding: 10px 12px 12px; }
.pred-meta, .pred-record, .pred-note {
  font-size: 10.5px; line-height: 1.45; color: var(--muted);
}
.pred-record { margin-top: 2px; }
.pred-note { margin-top: 12px; padding-top: 8px; border-top: 1px dashed var(--border); }
.pred-pick {
  margin-top: 10px; padding: 9px 10px;
  border: 1px solid var(--border); border-radius: 8px;
  background: var(--surface);
}
.pred-pick-kicker {
  font-size: 9.5px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--muted);
}
.pred-pick-label { margin-top: 3px; font-size: 14px; font-weight: 700; line-height: 1.3; }
.pred-pick-odds { margin-top: 2px; font-size: 11.5px; color: var(--muted); }
.pred-section { margin-top: 13px; }
.pred-section h4 {
  margin: 0 0 4px; font-size: 11px; font-weight: 700;
  text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent-ink);
}
.pred-subheading { margin: 4px 0 3px; font-size: 12.5px; font-weight: 700; line-height: 1.35; }
.pred-section p { margin: 4px 0; font-size: 12.5px; line-height: 1.55; }
.pred-item {
  margin-top: 8px; padding-top: 8px;
  border-top: 1px solid var(--border);
}
.pred-section > .pred-item:first-of-type { border-top: none; padding-top: 2px; }
.pred-item-title { font-size: 11.5px; font-weight: 700; color: var(--muted); }
.pred-empty { margin: 0; font-size: 12.5px; color: var(--muted); }
.trends-heading {
  margin: 12px 0 2px;
  font-size: 10px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--muted);
}
details.trend-group {
  margin-top: 7px;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface);
  overflow: hidden;
}
details.trend-group > summary {
  list-style: none;
  cursor: pointer;
  padding: 9px 11px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  user-select: none;
  background: var(--surface-2);
}
details.trend-group > summary::-webkit-details-marker { display: none; }
details.trend-group > summary:hover { background: var(--accent-soft); }
.tg-summary-left { display: flex; align-items: center; gap: 8px; min-width: 0; }
.tg-title { font-size: 12.5px; font-weight: 700; }
.tg-count {
  font-size: 10px; font-weight: 600; color: var(--muted);
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 999px; padding: 1px 7px;
}
.tg-chev {
  width: 20px; height: 20px; border-radius: 999px; flex: none;
  display: inline-flex; align-items: center; justify-content: center;
  color: var(--muted); font-size: 10px;
  transition: transform 0.15s ease;
}
details.trend-group[open] .tg-chev { transform: rotate(180deg); color: var(--accent-ink); }
details.trend-group > .table-wrap { padding: 0 10px 2px; background: var(--surface); }
.val-tag {
  display: inline-block;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: var(--good-ink);
  margin-right: 4px;
}
.empty {
  text-align: center;
  padding: 20px 12px;
  color: var(--muted);
  font-size: 13px;
}
.hidden { display: none !important; }
h2 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
.alw-head {
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 10px; flex-wrap: wrap; padding: 12px 14px;
}
.alw-head .sub { margin-top: 3px; }
.alw-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 8px; padding-top: 10px;
}
.alw-panel {
  border: 1px solid var(--border); border-radius: 10px;
  background: var(--surface-2); overflow: hidden;
}
.alw-panel-title {
  padding: 7px 10px; font-size: 10px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.04em; color: var(--muted); border-bottom: 1px solid var(--border);
}
.alw-panel th, .alw-panel td { padding: 6px 8px; }
.alw-wide { grid-column: 1 / -1; }
.alw-live {
  background: var(--good-bg); color: var(--good-ink); font-size: 10px;
  font-weight: 700; padding: 2px 7px; border-radius: 999px; white-space: nowrap;
}
.alw-link {
  color: var(--accent); text-decoration: none; font-weight: 600;
  font-size: 11.5px; white-space: nowrap;
}
.alw-note { padding: 8px 0 0; }
.alw-push { color: var(--muted); font-size: 10px; margin-left: 4px; }
"""

JS = """
(function() {
  var root = document.documentElement;
  var btn = document.getElementById('themeBtn');
  var saved = null;
  try { saved = localStorage.getItem('op-theme'); } catch (e) {}
  if (saved === 'dark' || saved === 'light') root.setAttribute('data-theme', saved);
  function label() {
    if (!btn) return;
    btn.textContent = root.getAttribute('data-theme') === 'dark' ? 'Light mode' : 'Dark mode';
  }
  label();
  if (btn) {
    btn.addEventListener('click', function() {
      var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('op-theme', next); } catch (e) {}
      label();
    });
  }

  var leagueChips = document.querySelectorAll('.chip[data-league]');
  var dateChips = document.querySelectorAll('.chip[data-date]');
  var edgeToggle = document.getElementById('edgeOnlyBtn');
  var items = document.querySelectorAll('[data-match-league]');
  var activeLeague = 'all';
  var activeDate = 'all';
  var edgeOnly = false;

  function applyFilters() {
    items.forEach(function(el) {
      var okL = (activeLeague === 'all' || el.getAttribute('data-match-league') === activeLeague);
      var okD = (activeDate === 'all' || el.getAttribute('data-match-date') === activeDate);
      var nEdge = parseInt(el.getAttribute('data-edge-count') || '0', 10);
      var isAlw = el.hasAttribute('data-alw');
      var okE = (!edgeOnly || isAlw || nEdge > 0);
      el.classList.toggle('hidden', !(okL && okD && okE));
      el.querySelectorAll('tr[data-edge]').forEach(function(tr) {
        if (edgeOnly && tr.getAttribute('data-edge') !== '1') tr.classList.add('hidden');
        else tr.classList.remove('hidden');
      });
      el.querySelectorAll('details.trend-group').forEach(function(group) {
        if (!edgeOnly) {
          group.classList.remove('hidden');
          return;
        }
        var hasValue = group.querySelector('tr[data-edge="1"]');
        group.classList.toggle('hidden', !hasValue);
      });
    });
    // The A-League Women section heading should only show while at least one
    // of its fixture cards is visible under the current league/date filter.
    var anyAlw = false;
    document.querySelectorAll('details.alw-match').forEach(function(el) {
      if (!el.classList.contains('hidden')) anyAlw = true;
    });
    document.querySelectorAll('.alw-head').forEach(function(el) {
      el.classList.toggle('hidden', !anyAlw);
    });
  }

  leagueChips.forEach(function(chip) {
    chip.addEventListener('click', function() {
      leagueChips.forEach(function(c) { c.classList.remove('active'); });
      chip.classList.add('active');
      activeLeague = chip.getAttribute('data-league');
      applyFilters();
    });
  });
  dateChips.forEach(function(chip) {
    chip.addEventListener('click', function() {
      dateChips.forEach(function(c) { c.classList.remove('active'); });
      chip.classList.add('active');
      activeDate = chip.getAttribute('data-date');
      applyFilters();
    });
  });
  if (edgeToggle) {
    edgeToggle.addEventListener('click', function() {
      edgeOnly = !edgeOnly;
      edgeToggle.classList.toggle('active', edgeOnly);
      applyFilters();
    });
  }
})();
"""


def _clean_trend_label(raw_label: str, home: str, away: str) -> str:
    txt = (raw_label or "").strip()
    for prefix in ("match result: ", "double chance: "):
        if txt.lower().startswith(prefix):
            txt = txt[len(prefix):]
    if home:
        txt = txt.replace("Team 1", home)
    if away:
        txt = txt.replace("Team 2", away)
    return txt[:1].upper() + txt[1:] if txt else raw_label


def _trend_group_key(r: dict) -> str:
    return str(r.get("group") or "other")


def _trend_group_label(key: str, rows: List[dict]) -> str:
    if key in TREND_GROUP_LABELS:
        return TREND_GROUP_LABELS[key]
    for row in rows:
        label = str(row.get("group_label") or "").strip()
        if label:
            return label
    return key.replace("_", " ").title()


def _trend_group_sort_key(key: str, rows: List[dict]) -> tuple:
    if key in TREND_GROUP_ORDER:
        return (0, TREND_GROUP_ORDER.index(key), "")
    return (1, 0, _trend_group_label(key, rows))


def _trend_row_sort_key(r: dict) -> tuple:
    return (
        0 if r.get("edge_qualified") else (1 if r.get("edge") is not None else 2),
        -(r["edge"] if r.get("edge") is not None else -999.0),
        r.get("prediction_label") or "",
    )


def _render_trend_row(r: dict, home: str, away: str, *, raw_only: bool = False) -> str:
    label = _clean_trend_label(r.get("prediction_label") or r.get("prediction_code") or "", home, away)
    facts = [str(f).strip() for f in (r.get("facts") or []) if str(f).strip()]
    facts_html = ""
    if facts:
        shown = " &middot; ".join(escape(f) for f in facts[:2])
        facts_html = f"<div class='trend-facts'>{shown}</div>"
    is_edge = bool(r.get("edge_qualified"))
    odds_txt = f"{r['odds']:.2f}" if r.get("odds") is not None else "—"
    fair_txt = f"{r['fair_odds']:.2f}" if r.get("fair_odds") is not None else "—"
    if raw_only:
        return (
            "<tr data-edge='0'>"
            f"<td><div class='trend-main'>{escape(label)}</div>{facts_html}</td>"
            f"<td class='num'>{odds_txt}</td>"
            "</tr>"
        )
    if is_edge and r.get("edge") is not None:
        edge_pct = r["edge"] * 100.0
        sig_html = f"<span class='val-tag'>&#10003; VALUE</span><span class='edge-pill edge-pos'>{edge_pct:+.1f}%</span>"
    elif r.get("edge") is not None:
        edge_pct = r["edge"] * 100.0
        cls = "edge-pos" if edge_pct > 0 else ("edge-neg" if edge_pct < 0 else "edge-flat")
        sig_html = f"<span class='edge-pill {cls}'>{edge_pct:+.1f}%</span>"
    else:
        sig_html = "<span class='edge-flat'>—</span>"
    tr_cls = " class='edge-row'" if is_edge else ""
    edge_flag = "1" if is_edge else "0"
    return (
        f"<tr{tr_cls} data-edge='{edge_flag}'>"
        f"<td><div class='trend-main'>{escape(label)}</div>{facts_html}</td>"
        f"<td class='num'>{odds_txt}</td>"
        f"<td class='num'>{fair_txt}</td>"
        f"<td class='num'>{sig_html}</td>"
        f"</tr>"
    )


def _render_trend_group(
    key: str,
    label: str,
    rows: List[dict],
    home: str,
    away: str,
    *,
    raw_only: bool,
) -> str:
    if raw_only:
        head = "<th>Selection</th><th class='num'>Odds</th>"
    else:
        head = (
            "<th>Trend</th><th class='num'>Odds</th>"
            "<th class='num'>Fair</th><th class='num'>Signal</th>"
        )
    body = "".join(_render_trend_row(r, home, away, raw_only=raw_only) for r in rows)
    return (
        f"<details class='trend-group' data-trend-group='{escape(key)}'>"
        "<summary>"
        f"<span class='tg-summary-left'><span class='tg-title'>{escape(label)}</span>"
        f"<span class='tg-count'>{len(rows)}</span></span>"
        "<span class='tg-chev' aria-hidden='true'>&#9662;</span>"
        "</summary>"
        "<div class='table-wrap'><table>"
        f"<thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody>"
        "</table></div></details>"
    )


def _render_trend_groups(
    rows: List[dict],
    home: str,
    away: str,
    *,
    raw_only: bool = False,
) -> str:
    grouped: Dict[str, List[dict]] = {}
    for row in rows:
        grouped.setdefault(_trend_group_key(row), []).append(row)
    ordered = sorted(
        grouped.items(),
        key=lambda item: _trend_group_sort_key(item[0], item[1]),
    )
    parts: List[str] = []
    for key, group_rows in ordered:
        if not raw_only:
            group_rows = sorted(group_rows, key=_trend_row_sort_key)
        parts.append(
            _render_trend_group(
                key,
                _trend_group_label(key, group_rows),
                group_rows,
                home,
                away,
                raw_only=raw_only,
            )
        )
    return "".join(parts)


def _raw_men_rows(snapshot: dict) -> List[dict]:
    """Convert a raw A-League Men snapshot into dashboard card rows."""
    rows: List[dict] = []
    if not isinstance(snapshot, dict):
        return rows
    for fixture in snapshot.get("fixtures") or []:
        if not isinstance(fixture, dict):
            continue
        slug = fixture.get("scores24_slug")
        for trend in fixture.get("trends") or []:
            if not isinstance(trend, dict):
                continue
            row = dict(trend)
            row.update({
                "league": fixture.get("league") or RAW_MEN_LEAGUE,
                "league_name": fixture.get("league_name") or "A-League Men",
                "date_china": fixture.get("date_china"),
                "kickoff_china_hhmm": fixture.get("kickoff_china_hhmm"),
                "kickoff_utc": fixture.get("kickoff_utc"),
                "home": fixture.get("home"),
                "away": fixture.get("away"),
                "match_slug": slug,
                "raw_only": True,
                "edge_qualified": False,
                "edge": None,
                "fair_odds": None,
            })
            rows.append(row)
    return rows


def render_html(payload: dict, bt: dict = None, ledger_rows: List[dict] = None,
                s24_edge: dict = None, s24_predictions: dict = None,
                s24_raw_men: dict = None) -> str:
    now_str = datetime.now(GMT8).strftime("%a %d %b, %H:%M GMT+8")
    all_rows = (s24_edge or {}).get("rows") or []
    all_rows = list(all_rows) + _raw_men_rows(s24_raw_men)
    aleague_w_data = load_aleague_w_dashboard()

    pred_by_slug: Dict[str, dict] = {}
    pred_by_fixture: Dict[str, dict] = {}
    if isinstance(s24_predictions, dict):
        for key, pred in (s24_predictions.get("predictions") or {}).items():
            if not isinstance(pred, dict):
                continue
            slug = str(pred.get("scores24_slug") or key)
            pred_by_slug[slug] = pred
            fixture_id = pred.get("fixture_id")
            if fixture_id is not None:
                pred_by_fixture[str(fixture_id)] = pred

    by_match: Dict[str, List[dict]] = {}
    match_meta: Dict[str, dict] = {}
    for r in all_rows:
        mk = r.get("match_slug") or f"{r.get('league')}|{r.get('home')}|{r.get('away')}"
        by_match.setdefault(mk, []).append(r)
        if mk not in match_meta:
            match_meta[mk] = r

    date_map = {}
    league_map = {}
    for mm in match_meta.values():
        dt = mm.get("date_china") or ""
        if dt:
            date_map[dt] = dt[5:]
        lg = mm.get("league") or ""
        if lg:
            league_map[lg] = mm.get("league_name") or lg

    chips_parts = []
    if len(date_map) > 1:
        d_btns = ["<button class='chip active' data-date='all'>All dates</button>"]
        for dt in sorted(date_map):
            d_btns.append(f"<button class='chip' data-date='{escape(dt)}'>{escape(date_map[dt])}</button>")
        chips_parts.append(f"<nav class='chips' aria-label='Filter by date'>{''.join(d_btns)}</nav>")

    l_btns = ["<button class='chip active' data-league='all'>All leagues</button>"]
    for lg in sorted(league_map):
        if lg == RAW_MEN_LEAGUE:
            continue
        l_btns.append(f"<button class='chip' data-league='{escape(lg)}'>{escape(league_map[lg])}</button>")
    if RAW_MEN_LEAGUE in league_map:
        l_btns.append(
            f"<button class='chip' data-league='{RAW_MEN_LEAGUE}'>"
            f"{escape(league_map[RAW_MEN_LEAGUE])}</button>"
        )
    if aleague_w_data and aleague_w_data.get("upcoming"):
        l_btns.append("<button class='chip' data-league='aleague_w'>A-League Women</button>")
    l_btns.append("<button id='edgeOnlyBtn' class='chip' type='button'>Value only</button>")
    chips_parts.append(f"<nav class='chips' aria-label='Filter by league'>{''.join(l_btns)}</nav>")
    chips_html = "".join(chips_parts)

    sorted_matches = sorted(
        by_match.items(),
        key=lambda kv: (
            match_meta[kv[0]].get("date_china") or "",
            match_meta[kv[0]].get("kickoff_china_hhmm") or "",
            match_meta[kv[0]].get("league") or "",
            match_meta[kv[0]].get("home") or "",
        ),
    )

    cards = []
    for mk, mrows in sorted_matches:
        mm = match_meta[mk]
        home = mm.get("home") or ""
        away = mm.get("away") or ""
        lg = mm.get("league") or ""
        lg_name = mm.get("league_name") or lg
        dt = mm.get("date_china") or ""
        hhmm = mm.get("kickoff_china_hhmm") or ""
        n_edge = sum(1 for r in mrows if r.get("edge_qualified"))
        raw_only = bool(mm.get("raw_only")) or lg == RAW_MEN_LEAGUE
        groups_html = _render_trend_groups(mrows, home, away, raw_only=raw_only)
        trends_html = (
            f"<div class='trends-heading'>Trends</div>{groups_html}"
            if groups_html else ""
        )
        edge_badge = f"<span class='edge-badge'>{n_edge} value</span>" if n_edge else ""
        prediction_html = render_prediction_panel(
            pred_by_slug.get(str(mm.get("match_slug") or "")),
            home=home,
            away=away,
        )
        cards.append(
            f"<details class='card match-card' data-match-league='{escape(lg)}' "
            f"data-match-date='{escape(dt)}' data-edge-count='{n_edge}'>"
            f"<summary>"
            f"<div class='sum-left'><h3>{escape(home)} vs {escape(away)}</h3>"
            f"<div class='sub'>{escape(lg_name)} &middot; {escape(dt[5:])} {escape(hhmm)} UTC+8</div></div>"
            f"<div class='sum-right'>{edge_badge}<span class='chev' aria-hidden='true'>&#9662;</span></div>"
            f"</summary>"
            f"<div class='match-body'>{prediction_html}{trends_html}</div></details>"
        )

    body = "".join(cards) if cards else (
        "<section class='card'><div class='empty'>No upcoming matches loaded.</div></section>"
    )
    aleague_w_html = render_aleague_w_section(aleague_w_data, predictions=pred_by_fixture)

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OraclePitch</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body><div class="wrap">
<header class="appbar">
  <div class="brand">
    <div class="brand-row"><span class="dot"></span><h1>OraclePitch</h1></div>
    <span class="stamp">Updated {escape(now_str)}</span>
  </div>
  <button id="themeBtn" class="theme-btn" type="button">Dark mode</button>
</header>
{chips_html}
{body}
{aleague_w_html}
</div>
<script>{JS}</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--fixtures", default=None)
    ap.add_argument("--data-dir", default="data/matches")
    ap.add_argument("--json", default=DEFAULT_JSON)
    ap.add_argument("--html", default=DEFAULT_HTML)
    ap.add_argument("--bt-out", default=DEFAULT_BT)
    ap.add_argument("--ledger", default=shots_ledger.PATH)
    ap.add_argument("--s24-edge", default="data/scores24/edge_latest.json")
    ap.add_argument("--s24-predictions", default="data/scores24/predictions_latest.json")
    ap.add_argument("--s24-aleague-men", default="data/scores24/aleague_men_latest.json")
    ap.add_argument("--backtest-only", action="store_true")
    a = ap.parse_args()

    bt = backtest(a.data_dir)
    os.makedirs(os.path.dirname(a.bt_out) or ".", exist_ok=True)
    with open(a.bt_out, "w", encoding="utf-8") as f:
        json.dump(bt, f, indent=1)
    print(f"wrote {a.bt_out}")

    s24_edge = None
    if a.s24_edge and os.path.exists(a.s24_edge):
        try:
            with open(a.s24_edge, "r", encoding="utf-8") as f:
                s24_edge = json.load(f)
        except Exception as exc:
            print(f"warning: failed to load {a.s24_edge}: {exc}")

    s24_predictions = None
    if a.s24_predictions and os.path.exists(a.s24_predictions):
        try:
            with open(a.s24_predictions, "r", encoding="utf-8") as f:
                s24_predictions = json.load(f)
        except Exception as exc:
            print(f"warning: failed to load {a.s24_predictions}: {exc}")

    s24_raw_men = None
    if a.s24_aleague_men and os.path.exists(a.s24_aleague_men):
        try:
            with open(a.s24_aleague_men, "r", encoding="utf-8") as f:
                s24_raw_men = json.load(f)
        except Exception as exc:
            print(f"warning: failed to load {a.s24_aleague_men}: {exc}")

    now = datetime.now(timezone.utc)
    rows = shots_ledger.read(a.ledger)
    if a.backtest_only:
        payload = {"generated_at": now.isoformat(), "fixtures": []}
    else:
        today = datetime.now(GMT8).date()
        book = TeamBook.from_dir(a.data_dir)
        fixtures = from_json(a.fixtures) if a.fixtures else fetch_fixtures(book, today, a.days)[0]
        payload = build_fixtures(fixtures, a.data_dir, now=now)
        added = shots_ledger.upsert_strong(rows, payload, now)
        graded = shots_ledger.grade(rows, book.raw)
        shots_ledger.write(a.ledger, rows)
        print(f"ledger {a.ledger}: +{added} new, {graded} graded")

    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    with open(a.json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    os.makedirs(os.path.dirname(a.html) or ".", exist_ok=True)
    with open(a.html, "w", encoding="utf-8") as f:
        f.write(render_html(
            payload, bt, ledger_rows=rows, s24_edge=s24_edge,
            s24_predictions=s24_predictions, s24_raw_men=s24_raw_men,
        ))
    print(f"wrote {a.json} and {a.html}: {len(payload['fixtures'])} fixtures")


if __name__ == "__main__":
    main()
