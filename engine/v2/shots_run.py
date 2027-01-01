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
from engine.v2.features import LEAGUES, LEAGUE_NAMES, TeamBook
from engine.v2.fixtures import Fixture, fetch as fetch_fixtures, from_json

GMT8 = timezone(timedelta(hours=8))
DEFAULT_JSON = "data/v2/shots_latest.json"
DEFAULT_HTML = "docs/index.html"
DEFAULT_BT = "data/v2/shots_backtest.json"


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
  --surface-3: #eef2f5;
  --ink: #0f172a;
  --muted: #526071;
  --border: #e2e8f0;
  --accent: #0d9488;
  --accent-strong: #0f766e;
  --accent-soft: #e6f7f5;
  --accent-ink: #0b5d56;
  --good-bg: #e7f8ef;
  --good-ink: #0a6e3e;
  --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05), 0 1px 3px rgba(15, 23, 42, 0.04);
  --shadow-md: 0 4px 14px rgba(15, 23, 42, 0.06), 0 1px 3px rgba(15, 23, 42, 0.04);
}
[data-theme="dark"] {
  --bg: #0e1318;
  --surface: #161d24;
  --surface-2: #1c252e;
  --surface-3: #222d38;
  --ink: #edf2f7;
  --muted: #93a4b6;
  --border: #25313d;
  --accent: #2dd4bf;
  --accent-strong: #14b8a6;
  --accent-soft: rgba(45, 212, 191, 0.12);
  --accent-ink: #5eead4;
  --good-bg: rgba(16, 185, 129, 0.14);
  --good-ink: #6ee7b7;
  --shadow-sm: 0 1px 3px rgba(0, 0, 0, 0.35);
  --shadow-md: 0 6px 20px rgba(0, 0, 0, 0.4);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: "Inter", "Roboto", system-ui, -apple-system, sans-serif;
  background: var(--bg);
  color: var(--ink);
  -webkit-font-smoothing: antialiased;
  line-height: 1.45;
}
.wrap {
  max-width: 1120px;
  margin: 0 auto;
  padding: 20px 16px 48px;
}
.appbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 20px;
  padding: 18px 22px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 22px;
  box-shadow: var(--shadow-sm);
}
.brand { display: flex; flex-direction: column; gap: 3px; }
.brand-row { display: flex; align-items: center; gap: 10px; }
.dot {
  width: 12px; height: 12px; border-radius: 999px;
  background: var(--accent);
  box-shadow: 0 0 0 4px var(--accent-soft);
}
h1 { margin: 0; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
.stamp { font-size: 13px; color: var(--muted); }
.theme-btn {
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--ink);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  padding: 9px 16px;
  border-radius: 999px;
  cursor: pointer;
  transition: background 0.15s ease, transform 0.1s ease;
  white-space: nowrap;
}
.theme-btn:hover { background: var(--surface-3); }
.kpis {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 14px;
  margin-bottom: 20px;
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 16px 20px;
  box-shadow: var(--shadow-sm);
}
.kpi-label {
  font-size: 12px; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.04em; color: var(--muted);
}
.kpi-val {
  margin-top: 6px;
  font-size: 26px; font-weight: 700; letter-spacing: -0.02em;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}
.kpi-sub { margin-top: 2px; font-size: 12px; color: var(--muted); }
.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 20px;
}
.chip {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  padding: 8px 16px;
  border-radius: 999px;
  cursor: pointer;
  box-shadow: var(--shadow-sm);
  transition: all 0.15s ease;
}
.chip:hover { color: var(--ink); background: var(--surface-2); }
.chip.active {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}
[data-theme="dark"] .chip.active { color: #0b1615; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 14px 16px;
  margin-bottom: 12px;
  box-shadow: var(--shadow-md);
}
.card-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}
h2 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
h3 { margin: 0; font-size: 15px; font-weight: 700; letter-spacing: -0.01em; }
h4 { margin: 10px 0 6px; font-size: 13px; font-weight: 600; color: var(--muted); }
.sub { margin: 2px 0 0; font-size: 12px; color: var(--muted); }
.badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  background: var(--accent-soft);
  color: var(--accent-ink);
  white-space: nowrap;
}
.match-meta { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
.time-pill {
  font-size: 11px; font-weight: 600; color: var(--muted);
  background: var(--surface-2); border: 1px solid var(--border);
  padding: 2px 8px; border-radius: 999px;
}
.stat-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
  gap: 10px;
}
.team-group {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 10px 11px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.team-group-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.team-group-title { font-size: 14px; font-weight: 700; }
.venue-pill {
  font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
  padding: 2px 6px; border-radius: 6px;
  background: var(--surface-3); color: var(--muted);
}
.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 7px 9px;
}
.panel-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  margin-bottom: 4px;
}
.panel-title { font-size: 12px; font-weight: 700; }
.panel-sub { font-size: 10.5px; color: var(--muted); }
.exp-pill {
  font-size: 11px; font-weight: 700;
  padding: 2px 7px; border-radius: 999px;
  background: var(--accent-soft); color: var(--accent-ink);
  font-variant-numeric: tabular-nums;
}
.last5-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 7px 9px;
}
.last5-title {
  font-size: 10px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.04em; color: var(--muted); margin-bottom: 5px;
}
.last5-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}
.last5-col-head {
  font-size: 10px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.04em; color: var(--accent-ink);
  border-bottom: 1px solid var(--border); padding-bottom: 2px; margin-bottom: 3px;
}
.last5-list {
  list-style: none; margin: 0; padding: 0;
  font-size: 11.5px; line-height: 1.45;
  font-variant-numeric: tabular-nums;
}
.last5-list li {
  display: flex; gap: 4px; align-items: baseline;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.last5-val { font-weight: 700; min-width: 18px; display: inline-block; text-align: right; color: var(--ink); }
.last5-opp { color: var(--muted); overflow: hidden; text-overflow: ellipsis; }
.last5-date { color: var(--muted); font-size: 10.5px; white-space: nowrap; }
.hit-ok { color: var(--good-ink); font-weight: 700; }
.hit-no { color: #dc2626; font-weight: 700; }
[data-theme="dark"] .hit-no { color: #f87171; }
.def-tag {
  font-size: 9px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em;
  padding: 1px 4px; border-radius: 4px; margin-left: 4px; vertical-align: middle;
}
.def-tough { background: rgba(220, 38, 38, 0.12); color: #b91c1c; }
.s24-warn {
  background: rgba(217, 119, 6, 0.10);
  border: 1px solid rgba(217, 119, 6, 0.35);
  color: var(--ink);
  border-radius: 10px;
  padding: 8px 11px;
  font-size: 12px;
  line-height: 1.45;
  margin-bottom: 10px;
}
.s24-risk {
  display: inline-block;
  font-size: 9.5px;
  font-weight: 700;
  text-transform: uppercase;
  padding: 1px 5px;
  border-radius: 4px;
  background: rgba(220, 38, 38, 0.12);
  color: #b91c1c;
  margin-left: 4px;
}
[data-theme="dark"] .s24-risk { color: #f87171; background: rgba(248, 113, 113, 0.16); }
.s24-facts { font-size: 11px; color: var(--muted); margin-top: 2px; line-height: 1.35; }
.s24-cov-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(118px, 1fr));
  gap: 8px;
  margin-bottom: 10px;
}
.s24-cov-box {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 7px 9px;
}
.s24-cov-lbl { font-size: 10px; font-weight: 700; text-transform: uppercase; color: var(--muted); }
.s24-cov-val { font-size: 15px; font-weight: 700; margin-top: 1px; }
.s24-cov-sub { font-size: 10.5px; color: var(--muted); }
.s24-nested-list { display: flex; flex-direction: column; gap: 6px; margin-top: 8px; }
details.s24-match, details.s24-cat, details.s24-trend, details.sub-acc {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
}
details.s24-cat { background: var(--surface); border-radius: 9px; }
details.s24-trend { background: var(--surface-2); border-radius: 8px; }
details.s24-match > summary,
details.s24-cat > summary,
details.s24-trend > summary,
details.sub-acc > summary {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 9px 11px;
  cursor: pointer;
  list-style: none;
  font-size: 13px;
}
details.s24-match > summary::-webkit-details-marker,
details.s24-cat > summary::-webkit-details-marker,
details.s24-trend > summary::-webkit-details-marker,
details.sub-acc > summary::-webkit-details-marker { display: none; }
details.s24-cat > summary { padding: 8px 10px; font-size: 12.5px; }
details.s24-trend > summary { padding: 7px 9px; font-size: 12px; }
.acc-body { padding: 0 10px 10px; display: flex; flex-direction: column; gap: 6px; }
.acc-body-tight { padding: 0 9px 9px; }
.s24-chev { color: var(--muted); font-size: 11px; transition: transform 0.15s ease; flex-shrink: 0; }
details[open] > summary .s24-chev { transform: rotate(180deg); }
.s24-kv {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(92px, 1fr));
  gap: 6px;
  margin-bottom: 6px;
}
.s24-kv-cell { background: var(--surface); border: 1px solid var(--border); border-radius: 7px; padding: 5px 7px; }
.s24-kv-k { font-size: 9.5px; text-transform: uppercase; color: var(--muted); font-weight: 700; }
.s24-kv-v { font-size: 12.5px; font-weight: 700; font-variant-numeric: tabular-nums; }
.s24-fact-list { margin: 4px 0 0; padding-left: 16px; font-size: 11.5px; color: var(--muted); line-height: 1.4; }
.pill-muted {
  display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10.5px;
  font-weight: 600; background: var(--surface-3); color: var(--muted);
}
.pill-qual {
  display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10.5px;
  font-weight: 700; background: var(--good-bg); color: var(--good-ink);
}
.def-soft { background: var(--good-bg); color: var(--good-ink); }
[data-theme="dark"] .def-tough { background: rgba(248, 113, 113, 0.16); color: #fca5a5; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
th, td {
  padding: 4px 5px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  vertical-align: middle;
}
tr:last-child td { border-bottom: none; }
th {
  font-size: 9.5px; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.04em; color: var(--muted);
}
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr.strong td { background: var(--good-bg); color: var(--good-ink); font-weight: 600; }
tr.strong td:first-child { border-top-left-radius: 6px; border-bottom-left-radius: 6px; }
tr.strong td:last-child { border-top-right-radius: 6px; border-bottom-right-radius: 6px; }
.bt-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 10px;
}
.empty {
  text-align: center;
  padding: 18px 12px;
  color: var(--muted);
  font-size: 13px;
}
.hidden { display: none !important; }
details.match-card { padding: 0; overflow: hidden; }
details.match-card > summary {
  list-style: none;
  cursor: pointer;
  padding: 12px 16px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  user-select: none;
  transition: background 0.15s ease;
}
details.match-card > summary::-webkit-details-marker { display: none; }
details.match-card > summary:hover { background: var(--surface-2); }
.sum-left { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.sum-right { display: flex; align-items: center; gap: 8px; flex: none; }
.chev {
  width: 22px; height: 22px; border-radius: 999px;
  display: inline-flex; align-items: center; justify-content: center;
  background: var(--surface-2); border: 1px solid var(--border);
  color: var(--muted); font-size: 11px;
  transition: transform 0.2s ease;
}
details.match-card[open] .chev { transform: rotate(180deg); color: var(--accent-ink); background: var(--accent-soft); border-color: transparent; }
.match-body { padding: 10px 12px 12px; border-top: 1px solid var(--border); }
.role-tag {
  font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
  padding: 2px 6px; border-radius: 6px; margin-left: 6px;
  background: var(--accent-soft); color: var(--accent-ink);
  vertical-align: middle;
}
.line-sub { font-size: 11px; color: var(--muted); margin-left: 4px; font-weight: 400; }
.strong-count {
  font-size: 12px; font-weight: 700;
  padding: 3px 10px; border-radius: 999px;
  background: var(--good-bg); color: var(--good-ink);
  white-space: nowrap;
}
.bet-ctrl {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  justify-content: flex-end;
  flex-wrap: nowrap;
}
.odds-in {
  width: 52px;
  padding: 3px 5px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  font: inherit;
  font-size: 11px;
  font-variant-numeric: tabular-nums;
  text-align: right;
  outline: none;
  transition: border-color 0.15s ease;
}
.odds-in:focus { border-color: var(--accent); }
.log-btn {
  border: none;
  background: var(--accent);
  color: #ffffff;
  font: inherit;
  font-size: 11px;
  font-weight: 600;
  padding: 4px 8px;
  border-radius: 8px;
  cursor: pointer;
  white-space: nowrap;
  transition: opacity 0.15s ease, background 0.15s ease;
}
[data-theme="dark"] .log-btn { color: #0b1615; }
.log-btn:hover { opacity: 0.9; }
.log-btn:disabled { opacity: 0.5; cursor: wait; }
.log-btn.saved { background: var(--good-ink); color: #ffffff; }
.edge-pill {
  font-size: 10px;
  font-weight: 700;
  padding: 2px 4px;
  border-radius: 6px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  min-width: 38px;
  text-align: center;
}
.edge-pos { background: var(--good-bg); color: var(--good-ink); }
.edge-neg { background: rgba(239, 68, 68, 0.12); color: #dc2626; }
[data-theme="dark"] .edge-neg { color: #fca5a5; }
.edge-empty { color: var(--muted); }
.sync-row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
.sync-in {
  flex: 1 1 220px;
  padding: 9px 12px;
  border-radius: 12px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--ink);
  font: inherit;
  font-size: 13px;
}
.sync-btn {
  border: 1px solid var(--border);
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  padding: 9px 16px;
  border-radius: 12px;
  cursor: pointer;
}
[data-theme="dark"] .sync-btn { color: #0b1615; }
.sync-btn.secondary {
  background: var(--surface-2);
  border-color: var(--border);
  color: var(--ink);
}
.sync-status { font-size: 12px; color: var(--muted); }
.sync-status.ok { color: var(--good-ink); font-weight: 600; }
.pill-won { background: var(--good-bg); color: var(--good-ink); padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
.pill-lost { background: rgba(239, 68, 68, 0.12); color: #dc2626; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
[data-theme="dark"] .pill-lost { color: #fca5a5; }
.pill-pend { background: var(--surface-3); color: var(--muted); padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
.toast {
  position: fixed;
  left: 50%;
  bottom: 20px;
  transform: translateX(-50%) translateY(120%);
  background: #0f172a;
  color: #f8fafc;
  padding: 10px 18px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 600;
  box-shadow: 0 10px 25px rgba(0, 0, 0, 0.25);
  z-index: 999;
  opacity: 0;
  transition: transform 0.2s ease, opacity 0.2s ease;
  max-width: 92vw;
  text-align: center;
}
.toast.show { transform: translateX(-50%) translateY(0); opacity: 1; }
footer {
  margin-top: 24px;
  text-align: center;
  font-size: 12px;
  color: var(--muted);
}
@media (max-width: 600px) {
  .wrap { padding: 10px 8px 28px; }
  .appbar { padding: 12px 14px; border-radius: 14px; }
  .card { padding: 12px; border-radius: 14px; }
  details.match-card > summary { padding: 11px 12px; }
  .match-body { padding: 8px 10px 10px; }
  h1 { font-size: 18px; }
  .odds-in { width: 48px; }
}
"""

JS = """
(function() {
  var REPO = 'ryan7zoom/oraclepitchv2';
  var WF = 'log_bet.yml';
  var TOKEN_KEY = 'op-gh-token';
  var BETS_KEY = 'op-logged-bets';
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
  var items = document.querySelectorAll('[data-match-league]');
  var activeLeague = 'all';
  var activeDate = 'all';
  function applyFilters() {
    items.forEach(function(el) {
      var okL = (activeLeague === 'all' || el.getAttribute('data-match-league') === activeLeague);
      var okD = (activeDate === 'all' || el.getAttribute('data-match-date') === activeDate);
      if (okL && okD) el.classList.remove('hidden');
      else el.classList.add('hidden');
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

  var toastEl = document.getElementById('toast');
  var toastTimer = null;
  function toast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function() { toastEl.classList.remove('show'); }, 3200);
  }

  function getToken() {
    try { return (localStorage.getItem(TOKEN_KEY) || '').trim(); } catch (e) { return ''; }
  }
  function setToken(v) {
    try {
      if (v) localStorage.setItem(TOKEN_KEY, v.trim());
      else localStorage.removeItem(TOKEN_KEY);
    } catch (e) {}
  }
  function getLocalBets() {
    try { return JSON.parse(localStorage.getItem(BETS_KEY) || '{}') || {}; } catch (e) { return {}; }
  }
  function saveLocalBets(map) {
    try { localStorage.setItem(BETS_KEY, JSON.stringify(map)); } catch (e) {}
  }
  function betKey(b) {
    return [b.date, b.league, b.home, b.away, b.side, b.stat, b.line].join('|');
  }

  var repoBets = [];
  var repoDataEl = document.getElementById('repoBetsData');
  if (repoDataEl) {
    try { repoBets = JSON.parse(repoDataEl.textContent || '[]') || []; } catch (e) {}
  }

  var tokenIn = document.getElementById('ghTokenIn');
  var saveTokBtn = document.getElementById('saveTokBtn');
  var clearTokBtn = document.getElementById('clearTokBtn');
  var syncStatus = document.getElementById('syncStatus');
  var syncBadge = document.getElementById('syncBadge');
  function updateSyncUI() {
    var has = !!getToken();
    if (syncStatus) {
      syncStatus.textContent = has
        ? 'Connected — logging a bet saves it locally and pushes to data/v2/shots_ledger.csv on GitHub.'
        : 'Local only — paste a fine-grained GitHub token to auto-save bets into your repository.';
      syncStatus.className = 'sync-status' + (has ? ' ok' : '');
    }
    if (syncBadge) {
      syncBadge.textContent = has ? 'GitHub synced' : 'Local only';
    }
    if (tokenIn) tokenIn.value = has ? '••••••••••••••••' : '';
  }
  updateSyncUI();
  if (saveTokBtn) {
    saveTokBtn.addEventListener('click', function() {
      var val = (tokenIn.value || '').trim();
      if (!val || val.indexOf('•') !== -1) { toast('Paste your GitHub token first.'); return; }
      setToken(val);
      updateSyncUI();
      toast('GitHub token saved on this device.');
    });
  }
  if (clearTokBtn) {
    clearTokBtn.addEventListener('click', function() {
      setToken('');
      updateSyncUI();
      toast('GitHub token removed from this device.');
    });
  }

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function(c) {
      return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
    });
  }

  function renderLoggedBets() {
    var body = document.getElementById('loggedBetsBody');
    var sum = document.getElementById('loggedBetsSummary');
    if (!body) return;
    var merged = {};
    repoBets.forEach(function(b) { merged[betKey(b)] = Object.assign({}, b); });
    var local = getLocalBets();
    Object.keys(local).forEach(function(k) {
      var lb = local[k];
      if (merged[k]) {
        // Keep repo grade/pnl if available; keep newer local book_odds if not yet graded
        if (merged[k].graded !== '1' && lb.book_odds) merged[k].book_odds = lb.book_odds;
      } else {
        merged[k] = Object.assign({}, lb);
      }
    });
    var list = Object.keys(merged).map(function(k) { return merged[k]; });
    list.sort(function(a, b) { return (b.date || '').localeCompare(a.date || ''); });

    var graded = list.filter(function(b) { return b.graded === '1' && b.pnl !== '' && b.pnl != null; });
    var roiTxt = '';
    if (graded.length) {
      var pnl = graded.reduce(function(acc, b) { return acc + parseFloat(b.pnl || 0); }, 0);
      var wins = graded.filter(function(b) { return b.hit === '1'; }).length;
      roiTxt = graded.length + ' graded · ' + wins + '/' + graded.length + ' won · PnL ' +
        (pnl >= 0 ? '+' : '') + pnl.toFixed(2) + 'u · ROI ' + (pnl / graded.length * 100).toFixed(1) + '%';
    } else if (list.length) {
      roiTxt = list.length + ' logged · waiting for results';
    } else {
      roiTxt = 'No bets logged yet — enter bookmaker odds on any line and tap Log.';
    }
    if (sum) sum.textContent = roiTxt;

    if (!list.length) {
      body.innerHTML = '<tr><td colspan="5" class="empty">No bets logged yet.</td></tr>';
      return;
    }
    body.innerHTML = list.map(function(b) {
      var plus = (Math.round(parseFloat(b.line) + 0.5)) + '+';
      var st = b.stat === 'shots' ? 'Shots' : 'SOT';
      var pill = '<span class="pill-pend">Pending</span>';
      var pnlCell = '—';
      if (b.graded === '1') {
        pill = b.hit === '1' ? '<span class="pill-won">Won (' + esc(b.actual) + ')</span>'
                             : '<span class="pill-lost">Lost (' + esc(b.actual) + ')</span>';
        if (b.pnl !== '' && b.pnl != null) {
          var pv = parseFloat(b.pnl);
          pnlCell = (pv >= 0 ? '+' : '') + pv.toFixed(2) + 'u';
        }
      }
      var team = b.team || (b.side === 'home' ? b.home : b.away);
      return '<tr><td><b>' + esc(team) + ' ' + st + ' ' + plus + '</b>' +
        '<div class="sub">' + esc(b.date) + ' · ' + esc(b.home) + ' vs ' + esc(b.away) + '</div></td>' +
        '<td class="num">' + esc(b.fair_odds || '—') + '</td>' +
        '<td class="num"><b>' + esc(b.book_odds || '—') + '</b></td>' +
        '<td class="num">' + pill + '</td>' +
        '<td class="num">' + pnlCell + '</td></tr>';
    }).join('');
  }

  function updateEdge(input) {
    var prob = parseFloat(input.getAttribute('data-prob'));
    var odds = parseFloat(input.value);
    var wrap = input.closest('.bet-ctrl');
    var edgeEl = wrap ? wrap.querySelector('.edge-pill') : null;
    if (!edgeEl) return;
    if (!odds || odds <= 1.0 || !prob) {
      edgeEl.textContent = '—';
      edgeEl.className = 'edge-pill edge-empty';
      return;
    }
    var edge = (prob * odds - 1.0) * 100.0;
    edgeEl.textContent = (edge >= 0 ? '+' : '') + edge.toFixed(1) + '%';
    edgeEl.className = 'edge-pill ' + (edge >= 0 ? 'edge-pos' : 'edge-neg');
  }

  function prefillInputs() {
    var local = getLocalBets();
    repoBets.forEach(function(b) {
      var k = betKey(b);
      if (!local[k]) local[k] = b;
    });
    document.querySelectorAll('.odds-in').forEach(function(inp) {
      var k = [inp.getAttribute('data-date'), inp.getAttribute('data-league'),
               inp.getAttribute('data-home'), inp.getAttribute('data-away'),
               inp.getAttribute('data-side'), inp.getAttribute('data-stat'),
               inp.getAttribute('data-line')].join('|');
      if (local[k] && local[k].book_odds) {
        inp.value = local[k].book_odds;
        updateEdge(inp);
        var b = inp.closest('.bet-ctrl').querySelector('.log-btn');
        if (b) { b.textContent = 'Saved'; b.classList.add('saved'); }
      }
    });
  }

  document.addEventListener('input', function(e) {
    if (e.target && e.target.classList && e.target.classList.contains('odds-in')) {
      updateEdge(e.target);
      var b = e.target.closest('.bet-ctrl').querySelector('.log-btn');
      if (b) { b.textContent = 'Log'; b.classList.remove('saved'); }
    }
  });

  document.addEventListener('click', function(e) {
    var button = e.target && e.target.closest ? e.target.closest('.log-btn') : null;
    if (!button) return;
    var wrap = button.closest('.bet-ctrl');
    var inp = wrap ? wrap.querySelector('.odds-in') : null;
    if (!inp) return;
    var odds = parseFloat(inp.value);
    if (!odds || odds <= 1.0) {
      toast('Enter valid decimal odds (e.g. 1.52).');
      inp.focus();
      return;
    }
    var bet = {
      date: inp.getAttribute('data-date'),
      league: inp.getAttribute('data-league'),
      home: inp.getAttribute('data-home'),
      away: inp.getAttribute('data-away'),
      side: inp.getAttribute('data-side'),
      team: inp.getAttribute('data-team'),
      stat: inp.getAttribute('data-stat'),
      line: inp.getAttribute('data-line'),
      model_prob: inp.getAttribute('data-prob'),
      fair_odds: inp.getAttribute('data-fair'),
      book_odds: odds.toFixed(2),
      graded: '0',
      pnl: ''
    };
    var map = getLocalBets();
    map[betKey(bet)] = bet;
    saveLocalBets(map);
    renderLoggedBets();

    var tok = getToken();
    if (!tok) {
      button.textContent = 'Saved';
      button.classList.add('saved');
      toast('Saved locally. Add GitHub token to sync to repo.');
      return;
    }
    button.disabled = true;
    button.textContent = '...';
    fetch('https://api.github.com/repos/' + REPO + '/actions/workflows/' + WF + '/dispatches', {
      method: 'POST',
      headers: {
        'Accept': 'application/vnd.github+json',
        'Authorization': 'Bearer ' + tok,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        ref: 'main',
        inputs: {
          date: bet.date,
          league: bet.league,
          home: bet.home,
          away: bet.away,
          side: bet.side,
          stat: bet.stat,
          line: bet.line,
          book_odds: bet.book_odds,
          model_prob: bet.model_prob,
          fair_odds: bet.fair_odds
        }
      })
    }).then(function(res) {
      button.disabled = false;
      if (res.status === 204 || res.ok) {
        button.textContent = 'Saved';
        button.classList.add('saved');
        toast('Sent to GitHub Actions — saving to shots_ledger.csv!');
      } else {
        button.textContent = 'Retry';
        toast('GitHub error ' + res.status + ' — saved locally. Check token permissions.');
      }
    }).catch(function() {
      button.disabled = false;
      button.textContent = 'Retry';
      toast('Network error — saved locally.');
    });
  });

  document.querySelectorAll('[data-s24-fam]').forEach(function(btn) {
    btn.addEventListener('click', function() {
      var fam = btn.getAttribute('data-s24-fam');
      document.querySelectorAll('[data-s24-fam]').forEach(function(b) {
        b.classList.toggle('active', b === btn);
      });
      document.querySelectorAll('tr[data-s24-row-fam]').forEach(function(tr) {
        tr.style.display = (fam === 'all' || tr.getAttribute('data-s24-row-fam') === fam) ? '' : 'none';
      });
    });
  });

  prefillInputs();
  renderLoggedBets();
})();
"""


def _bet_ctrl(fx: dict, side: str, team: str, stat: str, r: dict) -> str:
    h_raw = escape(fx.get("home_raw") or fx["home"])
    a_raw = escape(fx.get("away_raw") or fx["away"])
    ln = f"{r['line']:g}"
    return (
        f"<div class='bet-ctrl'>"
        f"<input class='odds-in' type='number' step='0.01' min='1.01' inputmode='decimal' placeholder='odds' "
        f"data-date='{escape(fx['date'])}' data-league='{escape(fx['league'])}' "
        f"data-home='{h_raw}' data-away='{a_raw}' data-side='{escape(side)}' "
        f"data-team='{escape(team)}' data-stat='{escape(stat)}' data-line='{ln}' "
        f"data-prob='{r['prob']:.4f}' data-fair='{r['fair']:.2f}'>"
        f"<span class='edge-pill edge-empty'>—</span>"
        f"<button type='button' class='log-btn'>Log</button>"
        f"</div>"
    )


_S24_GROUP_ORDER = (
    ("results", "Match Result"),
    ("doublechance", "Double Chance"),
    ("totals", "Goals / Totals"),
    ("handicaps", "Handicaps"),
    ("btts", "Both Teams To Score"),
    ("correctscore", "Correct Score"),
    ("shots", "Shots on Target"),
    ("corners", "Corners"),
    ("cards", "Yellow Cards"),
    ("offsides", "Offsides"),
    ("fouls", "Fouls (unmodeled)"),
)


def _render_s24_trend_item(t: dict) -> str:
    label = t.get("prediction_label") or t.get("prediction_code") or ""
    status = t.get("status")
    risk_tag = "<span class='s24-risk'>CHECK</span>" if t.get("model_risk") == "high_disagreement" else ""
    qual_tag = "<span class='pill-qual'>EDGE</span>" if t.get("edge_qualified") else ""
    odds_txt = f"@{t['odds']:.2f}" if t.get("odds") is not None else "no odds"

    if status == "unmodeled":
        right_pill = "<span class='pill-muted'>Unmodeled</span>"
    elif status == "no_odds":
        right_pill = "<span class='pill-muted'>No odds</span>"
    else:
        edge_pct = (t.get("edge") or 0.0) * 100.0
        cls = "edge-pos" if edge_pct >= 0 else "edge-neg"
        right_pill = f"<span class='edge-pill {cls}'>{edge_pct:+.1f}%</span>"

    prob_txt = f"{t['model_prob']*100:.1f}%" if t.get("model_prob") is not None else "—"
    fair_txt = f"{t['fair_odds']:.2f}" if t.get("fair_odds") is not None else "—"
    s24_txt = f"{t['odds']:.2f}" if t.get("odds") is not None else "—"
    imp_txt = f"{t['implied_prob']*100:.1f}%" if t.get("implied_prob") is not None else "—"
    edge_txt = f"{t['edge']*100:+.1f}%" if t.get("edge") is not None else "—"
    ev_txt = f"{t['ev']*100:+.1f}%" if t.get("ev") is not None else "—"
    minb_txt = f"{t['min_book_odds']:.2f}" if t.get("min_book_odds") is not None else "—"
    exp_txt = f"{t['expected']:.2f}" if t.get("expected") is not None else "—"
    ttype = t.get("trend_type") or "—"
    msrc = t.get("model_source") or (t.get("unmodeled_reason") or "none")

    facts = t.get("facts") or []
    facts_html = (
        "<ul class='s24-fact-list'>"
        + "".join(f"<li>{escape(str(f))}</li>" for f in facts)
        + "</ul>"
        if facts else "<div class='s24-facts'>No supporting facts published.</div>"
    )
    return (
        f"<details class='s24-trend'>"
        f"<summary>"
        f"<span style='min-width:0;overflow:hidden;text-overflow:ellipsis'><b>{escape(label)}</b> "
        f"<span class='sub'>{escape(odds_txt)}</span> {qual_tag}{risk_tag}</span>"
        f"<span style='display:flex;align-items:center;gap:6px;flex-shrink:0'>"
        f"{right_pill}<span class='s24-chev' aria-hidden='true'>&#9662;</span></span>"
        f"</summary>"
        f"<div class='acc-body-tight'>"
        f"<div class='s24-kv'>"
        f"<div class='s24-kv-cell'><div class='s24-kv-k'>Model Prob</div><div class='s24-kv-v'>{prob_txt}</div></div>"
        f"<div class='s24-kv-cell'><div class='s24-kv-k'>Fair Odds</div><div class='s24-kv-v'>{fair_txt}</div></div>"
        f"<div class='s24-kv-cell'><div class='s24-kv-k'>S24 Odds</div><div class='s24-kv-v'>{s24_txt} ({imp_txt})</div></div>"
        f"<div class='s24-kv-cell'><div class='s24-kv-k'>Edge / EV</div><div class='s24-kv-v'>{edge_txt} / {ev_txt}</div></div>"
        f"<div class='s24-kv-cell'><div class='s24-kv-k'>Min Book</div><div class='s24-kv-v'>{minb_txt}</div></div>"
        f"<div class='s24-kv-cell'><div class='s24-kv-k'>Expected</div><div class='s24-kv-v'>{exp_txt}</div></div>"
        f"</div>"
        f"<div class='sub'>Type: <b>{escape(str(ttype))}</b> &middot; Model: <code>{escape(str(msrc))}</code> &middot; "
        f"Odds: <code>{escape(str(t.get('bookmaker') or 'S24'))}</code></div>"
        f"{facts_html}"
        f"</div></details>"
    )


def _render_s24_edge_section(s24_edge: dict = None) -> str:
    if not s24_edge or not s24_edge.get("counts"):
        return ""
    c = s24_edge["counts"]
    picks = s24_edge.get("qualified_picks") or []
    all_rows = s24_edge.get("rows") or []
    by_fam = c.get("by_family") or {}
    caveat = s24_edge.get("odds_caveat") or (
        "Prices are S24 JSON decimal odds, not a specific bookmaker quote. "
        "Confirm your bookmaker meets or beats Min Book before staking."
    )
    th = s24_edge.get("thresholds") or {}
    min_e = th.get("min_edge", 0.03) * 100
    min_ev = th.get("min_ev", 0.05) * 100
    win_s = (s24_edge.get("window_start_china") or "")[:16].replace("T", " ")
    win_e = (s24_edge.get("window_end_china") or "")[:16].replace("T", " ")

    cov_boxes = (
        f"<div class='s24-cov-grid'>"
        f"<div class='s24-cov-box'><div class='s24-cov-lbl'>S24 Trends</div>"
        f"<div class='s24-cov-val'>{c.get('trends_total', 0)}</div>"
        f"<div class='s24-cov-sub'>{c.get('fixtures', 0)} fixtures (6 leagues)</div></div>"
        f"<div class='s24-cov-box'><div class='s24-cov-lbl'>Model Priced</div>"
        f"<div class='s24-cov-val'>{c.get('priced', 0)}</div>"
        f"<div class='s24-cov-sub'>{c.get('no_odds', 0)} missing odds</div></div>"
        f"<div class='s24-cov-box'><div class='s24-cov-lbl'>Unmodeled</div>"
        f"<div class='s24-cov-val'>{c.get('unmodeled', 0)}</div>"
        f"<div class='s24-cov-sub'>Fouls (no history CSV)</div></div>"
        f"<div class='s24-cov-box'><div class='s24-cov-lbl'>Edge Picks</div>"
        f"<div class='s24-cov-val'>{len(picks)}</div>"
        f"<div class='s24-cov-sub'>Edge &ge;{min_e:.0f}% &middot; EV &ge;{min_ev:.0f}%</div></div>"
        f"</div>"
    )

    # 1. Nested Matches -> Categories -> Individual Trends (ALL collapsible)
    by_match: Dict[str, List[dict]] = {}
    match_meta: Dict[str, dict] = {}
    for r in all_rows:
        mk = r.get("match_slug") or f"{r.get('league')}|{r.get('home')}|{r.get('away')}"
        by_match.setdefault(mk, []).append(r)
        if mk not in match_meta:
            match_meta[mk] = r

    group_label_map = dict(_S24_GROUP_ORDER)
    group_rank = {k: i for i, (k, _) in enumerate(_S24_GROUP_ORDER)}

    match_items = []
    sorted_matches = sorted(
        by_match.items(),
        key=lambda kv: (
            match_meta[kv[0]].get("date_china") or "",
            match_meta[kv[0]].get("kickoff_china_hhmm") or "",
            match_meta[kv[0]].get("league") or "",
            match_meta[kv[0]].get("home") or "",
        ),
    )
    for mk, mrows in sorted_matches:
        mm = match_meta[mk]
        n_q = sum(1 for r in mrows if r.get("edge_qualified"))
        by_grp: Dict[str, List[dict]] = {}
        for r in mrows:
            g = r.get("group") or "other"
            by_grp.setdefault(g, []).append(r)
        cat_html = []
        for gk, grows in sorted(by_grp.items(), key=lambda kv: (group_rank.get(kv[0], 99), kv[0])):
            glbl = group_label_map.get(gk, gk.replace("_", " ").title())
            gq = sum(1 for r in grows if r.get("edge_qualified"))
            grows_sorted = sorted(
                grows,
                key=lambda r: (
                    0 if r.get("edge_qualified") else 1,
                    -(r["ev"] if r.get("ev") is not None else -999.0),
                    r.get("prediction_label") or "",
                ),
            )
            t_items = "".join(_render_s24_trend_item(r) for r in grows_sorted)
            q_badge = f"<span class='pill-qual'>{gq} edge</span>" if gq else ""
            cat_html.append(
                f"<details class='s24-cat'>"
                f"<summary><span><b>{escape(glbl)}</b> <span class='sub'>({len(grows)})</span></span>"
                f"<span style='display:flex;align-items:center;gap:6px'>{q_badge}"
                f"<span class='s24-chev' aria-hidden='true'>&#9662;</span></span></summary>"
                f"<div class='acc-body'>{t_items}</div></details>"
            )
        m_q_badge = f"<span class='pill-qual'>{n_q} edge</span>" if n_q else ""
        match_items.append(
            f"<details class='s24-match'>"
            f"<summary>"
            f"<div class='sum-left'><b>{escape(mm.get('home') or '')} vs {escape(mm.get('away') or '')}</b>"
            f"<div class='sub'>{escape(mm.get('league_name') or mm.get('league') or '')} &middot; "
            f"{escape((mm.get('date_china') or '')[5:])} {escape(mm.get('kickoff_china_hhmm') or '')} UTC+8 &middot; "
            f"{len(mrows)} trends</div></div>"
            f"<span style='display:flex;align-items:center;gap:6px'>{m_q_badge}"
            f"<span class='s24-chev' aria-hidden='true'>&#9662;</span></span>"
            f"</summary>"
            f"<div class='acc-body'>{''.join(cat_html)}</div></details>"
        )

    matches_acc = (
        f"<details class='sub-acc' style='margin-top:8px'>"
        f"<summary><span><b>Browse all matches &amp; trend categories</b> "
        f"<span class='sub'>({len(sorted_matches)} matches &middot; {len(all_rows)} trends)</span></span>"
        f"<span class='s24-chev' aria-hidden='true'>&#9662;</span></summary>"
        f"<div class='acc-body'>{''.join(match_items) if match_items else '<div class=empty>No matches loaded.</div>'}</div>"
        f"</details>"
    )

    # 2. Collapsible Top Ranked Edge Picks table with market-family chips
    fam_order = [
        ("goals_ft", "Goals (FT)"),
        ("goals_ht1", "Goals (1H)"),
        ("goals_ht2", "Goals (2H)"),
        ("sot", "SOT"),
        ("corners", "Corners"),
        ("yellow_cards", "Cards"),
        ("offsides", "Offsides"),
    ]
    chip_btns = [f"<button class='chip active' data-s24-fam='all'>All ({len(picks)})</button>"]
    for fk, flbl in fam_order:
        q_cnt = (by_fam.get(fk) or {}).get("qualified", 0)
        if q_cnt:
            chip_btns.append(f"<button class='chip' data-s24-fam='{fk}'>{escape(flbl)} ({q_cnt})</button>")
    chips_html = f"<div class='chips' style='margin-bottom:8px'>{''.join(chip_btns)}</div>"

    trs = []
    for p in picks:
        risk_tag = "<span class='s24-risk'>CHECK</span>" if p.get("model_risk") == "high_disagreement" else ""
        facts = p.get("facts") or []
        fact_html = ""
        if facts:
            short = " · ".join(escape(str(f)) for f in facts[:2])
            fact_html = f"<div class='s24-facts'>{short}</div>"
        ev_pct = (p.get("ev") or 0.0) * 100.0
        edge_pct = (p.get("edge") or 0.0) * 100.0
        prob_pct = (p.get("model_prob") or 0.0) * 100.0
        min_b = f"{p['min_book_odds']:.2f}" if p.get("min_book_odds") else "—"
        trs.append(
            f"<tr data-s24-row-fam='{escape(p.get('market_family') or '')}'>"
            f"<td><b>{escape(p.get('home') or '')} vs {escape(p.get('away') or '')}</b>"
            f"<div class='sub'>{escape(p.get('league_name') or p.get('league') or '')} &middot; "
            f"{escape((p.get('date_china') or '')[5:])} {escape(p.get('kickoff_china_hhmm') or '')} UTC+8</div></td>"
            f"<td><span class='badge'>{escape(p.get('market_family_label') or '')}</span> "
            f"<b>{escape(p.get('prediction_label') or p.get('prediction_code') or '')}</b>{risk_tag}"
            f"{fact_html}</td>"
            f"<td class='num'>{prob_pct:.1f}%</td>"
            f"<td class='num'>{p.get('fair_odds', 0):.2f}</td>"
            f"<td class='num'><b>{p.get('odds', 0):.2f}</b></td>"
            f"<td class='num'><span class='edge-pill edge-pos'>{edge_pct:+.1f}%</span></td>"
            f"<td class='num'><b>{ev_pct:+.1f}%</b></td>"
            f"<td class='num'>{min_b}</td>"
            f"</tr>"
        )

    ranked_acc = (
        f"<details class='sub-acc' style='margin-top:8px'>"
        f"<summary><span><b>Top ranked edge-qualified picks</b> "
        f"<span class='sub'>({len(picks)} picks)</span></span>"
        f"<span class='s24-chev' aria-hidden='true'>&#9662;</span></summary>"
        f"<div class='acc-body'>{chips_html}<div class='table-wrap'><table>"
        "<tr><th>Match</th><th>Market &amp; Trend</th>"
        "<th class='num'>Prob</th><th class='num'>Fair</th>"
        "<th class='num'>S24</th><th class='num'>Edge</th>"
        "<th class='num'>EV</th><th class='num'>Min Book</th></tr>"
        f"{''.join(trs) if trs else '<tr><td colspan=8 class=empty>No edge-qualified trends in this window.</td></tr>'}"
        "</table></div></div></details>"
    )

    fam_rows = []
    for fk, fb in sorted(by_fam.items()):
        lbl = {
            "goals_ft": "Goals (FT)", "goals_ht1": "Goals (1H)", "goals_ht2": "Goals (2H)",
            "sot": "Shots on Target", "corners": "Corners", "yellow_cards": "Yellow Cards",
            "offsides": "Offsides", "fouls": "Fouls (no CSV data)",
        }.get(fk, fk)
        fam_rows.append(
            f"<tr><td>{escape(lbl)}</td><td class='num'>{fb['total']}</td>"
            f"<td class='num'>{fb['priced']}</td><td class='num'>{fb['no_odds']}</td>"
            f"<td class='num'>{fb['unmodeled']}</td><td class='num'><b>{fb['qualified']}</b></td></tr>"
        )
    cov_table = (
        "<details class='sub-acc' style='margin-top:8px'>"
        "<summary><span><b>Market coverage &amp; unmodeled breakdown</b></span>"
        "<span class='s24-chev' aria-hidden='true'>&#9662;</span></summary>"
        "<div class='acc-body'><div class='table-wrap'><table>"
        "<tr><th>Family</th><th class='num'>Total</th><th class='num'>Priced</th>"
        "<th class='num'>No odds</th><th class='num'>Unmodeled</th><th class='num'>Qualified</th></tr>"
        f"{''.join(fam_rows)}</table></div></div></details>"
    )

    win_txt = f"Window {win_s} &rarr; {win_e} UTC+8" if win_s and win_e else "Rolling 24h UTC+8"
    return (
        "<details class='card match-card'>"
        "<summary><div class='sum-left'><h3>Scores24 Trend Edge Picks</h3>"
        f"<div class='sub'>{win_txt} &middot; {c.get('fixtures', 0)} matches &middot; "
        f"{c.get('trends_total', 0)} trends &middot; {len(picks)} edge-qualified</div></div>"
        f"<div class='sum-right'><span class='badge'>{len(picks)} edge</span>"
        "<span class='chev' aria-hidden='true'>&#9662;</span></div></summary>"
        f"<div class='match-body'>"
        f"<div class='s24-warn'><b>Odds provenance:</b> {escape(caveat)}</div>"
        f"{cov_boxes}{matches_acc}{ranked_acc}{cov_table}"
        "</div></details>"
    )


def render_html(payload: dict, bt: dict = None, ledger_rows: List[dict] = None,
                s24_edge: dict = None) -> str:
    now_str = datetime.now(GMT8).strftime("%a %d %b, %H:%M GMT+8")
    fixtures = payload.get("fixtures", [])
    priced_rows = [r for r in (ledger_rows or []) if r.get("book_odds") not in ("", None)]
    repo_bets_json = json.dumps(priced_rows, separators=(",", ":")).replace("</", "<\\/")

    strong_rows = []
    league_map = {}
    for fx in fixtures:
        league_map[fx["league"]] = fx["league_name"]
        for stat in ("shots", "sot"):
            label = "Shots" if stat == "shots" else "SOT"
            for side in ("home", "away"):
                sd = fx["markets"][stat][side]
                for row in sd["ladder"]:
                    if row.get("strong"):
                        strong_rows.append((
                            row["prob"], fx, side, sd["team"], stat, row,
                            f"{fx['home']} v {fx['away']}",
                            f"{sd['team']} {label} {row.get('plus') or ('Over %g' % row['line'])} (Over {row['line']:g})",
                        ))
    strong_rows.sort(key=lambda x: -x[0])

    shots_bt = (bt or {}).get("summary", {}).get("shots", [])
    sot_bt = (bt or {}).get("summary", {}).get("sot", [])
    sh_err = next((r["err"] for r in shots_bt if r["line"] == 11.5), None)
    sot_err = next((r["err"] for r in sot_bt if r["line"] == 3.5), None)
    sh_err_txt = f"{sh_err*100:+.1f}%" if sh_err is not None else "—"
    sot_err_txt = f"{sot_err*100:+.1f}%" if sot_err is not None else "—"

    kpis_html = (
        f"<section class='kpis'>"
        f"<div class='kpi'><div class='kpi-label'>Upcoming Matches</div>"
        f"<div class='kpi-val'>{len(fixtures)}</div><div class='kpi-sub'>Next 3 days</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Strong Over Picks</div>"
        f"<div class='kpi-val'>{len(strong_rows)}</div><div class='kpi-sub'>Fair &ge;{MIN_STRONG_FAIR:.2f} &middot; Prob &ge;65% &middot; form &ge;60%</div></div>"
        f"<div class='kpi'><div class='kpi-label'>Shots &gt;11.5 Bias</div>"
        f"<div class='kpi-val'>{sh_err_txt}</div><div class='kpi-sub'>Walk-forward (2025+)</div></div>"
        f"<div class='kpi'><div class='kpi-label'>SOT &gt;3.5 Bias</div>"
        f"<div class='kpi-val'>{sot_err_txt}</div><div class='kpi-sub'>Walk-forward (2025+)</div></div>"
        f"</section>"
    )

    sync_html = (
        "<details class='card match-card'>"
        "<summary><div class='sum-left'><h3>GitHub Sync (one-time phone setup)</h3>"
        "<div class='sub'>Paste a fine-grained token once to auto-save logged bets to <code>data/v2/shots_ledger.csv</code>.</div></div>"
        "<div class='sum-right'><span id='syncBadge' class='badge'>Local only</span>"
        "<span class='chev' aria-hidden='true'>&#9662;</span></div></summary>"
        "<div class='match-body'>"
        "<div class='sync-row'>"
        "<input id='ghTokenIn' class='sync-in' type='password' placeholder='github_pat_...' autocomplete='off'>"
        "<button id='saveTokBtn' class='sync-btn' type='button'>Save token</button>"
        "<button id='clearTokBtn' class='sync-btn secondary' type='button'>Clear</button>"
        "</div>"
        "<p id='syncStatus' class='sync-status' style='margin:10px 0 0'></p>"
        "</div></details>"
    )

    logged_html = (
        "<details class='card match-card'>"
        "<summary><div class='sum-left'><h3>My Logged Bets</h3>"
        "<div id='loggedBetsSummary' class='sub'>No bets logged yet.</div></div>"
        "<div class='sum-right'><span class='badge'>ROI tracker</span>"
        "<span class='chev' aria-hidden='true'>&#9662;</span></div></summary>"
        "<div class='match-body'>"
        "<div class='table-wrap'><table><tr><th>Bet</th><th class='num'>Fair</th>"
        "<th class='num'>Book</th><th class='num'>Status</th><th class='num'>PnL</th></tr>"
        "<tbody id='loggedBetsBody'></tbody></table></div></div></details>"
    )

    date_map = {fx["date"]: fx.get("date_label", fx["date"]) for fx in fixtures if fx.get("date")}
    date_chips_html = ""
    if date_map:
        d_btns = ["<button class='chip active' data-date='all'>All dates</button>"]
        for dt in sorted(date_map):
            d_btns.append(f"<button class='chip' data-date='{escape(dt)}'>{escape(date_map[dt])}</button>")
        date_chips_html = f"<nav class='chips' aria-label='Filter by date'>{''.join(d_btns)}</nav>"

    chips_html = date_chips_html
    if league_map:
        btns = ["<button class='chip active' data-league='all'>All leagues</button>"]
        for lg in sorted(league_map):
            btns.append(f"<button class='chip' data-league='{escape(lg)}'>{escape(league_map[lg])}</button>")
        chips_html += f"<nav class='chips' aria-label='Filter by league'>{''.join(btns)}</nav>"

    top_html = ""

    def _fx_rank(fx: dict):
        return (fx.get("date", ""), fx.get("league", ""), fx.get("kickoff", ""), fx.get("home", ""))

    sorted_fixtures = sorted(fixtures, key=_fx_rank)

    cards = []
    for fx in sorted_fixtures:
        strong_probs = [
            r["prob"] for st in ("shots", "sot") for sd in ("home", "away")
            for r in fx["markets"][st][sd]["ladder"] if r.get("strong")
        ]
        n_strong = len(strong_probs)
        best_prob = max(strong_probs) if strong_probs else None
        blocks = []
        last5_map = fx.get("last5") or {}
        if fx["markets"].get("saves"):
            for side, venue_label in (("home", "Home"), ("away", "Away")):
                sv = fx["markets"]["saves"][side]
                team_name = sv["team"]
                sv_trs = "".join(
                    f"<tr>"
                    f"<td><b>{r['line']:g}</b>"
                    f"{'<span class=role-tag>main</span>' if r.get('role') == 'main' else ''}</td>"
                    f"<td class='num'>{r['over_prob']*100:.1f}%</td>"
                    f"<td class='num'><b>{r['over_fair']:.2f}</b></td>"
                    f"<td class='num'>{r['under_prob']*100:.1f}%</td>"
                    f"<td class='num'><b>{r['under_fair']:.2f}</b></td>"
                    f"<td class='num'>{r['rec']['over_hits']}/{r['rec']['n']} O</td>"
                    f"</tr>"
                    for r in sv["ladder"]
                )
                blocks.append(
                    f"<details class='sub-acc'>"
                    f"<summary><span><b>{escape(team_name)} &middot; GK Saves</b> "
                    f"<span class='venue-pill'>{venue_label}</span></span>"
                    f"<span style='display:flex;align-items:center;gap:6px'>"
                    f"<span class='exp-pill'>exp {sv['expected']:.1f}</span>"
                    f"<span class='s24-chev' aria-hidden='true'>&#9662;</span></span></summary>"
                    f"<div class='acc-body-tight'>"
                    f"<div class='table-wrap'><table><tr><th>Line</th>"
                    f"<th class='num'>O%</th><th class='num'>O Fair</th>"
                    f"<th class='num'>U%</th><th class='num'>U Fair</th>"
                    f"<th class='num'>L10</th></tr>"
                    f"{sv_trs}</table></div></div></details>"
                )
        for stat, title in (("shots", "Shots"), ("sot", "Shots on Target")):
            for side, venue_label in (("home", "Home"), ("away", "Away")):
                sd = fx["markets"][stat][side]
                team_name = sd["team"]
                trs = "".join(
                    f"<tr class='{'strong' if r['strong'] else ''}'>"
                    f"<td><b>{escape(r.get('plus') or ('Over %g' % r['line']))}</b>"
                    f"<span class='line-sub'>(O{r['line']:g})</span>"
                    f"{'<span class=role-tag>main</span>' if r.get('role') == 'main' else ''}</td>"
                    f"<td class='num'>{r['prob']*100:.1f}%</td>"
                    f"<td class='num'><b>{r['fair']:.2f}</b></td>"
                    f"<td class='num'>{r['team_rec']['hits']}/{r['team_rec']['n']}</td>"
                    f"<td class='num'>{r['opp_rec']['hits']}/{r['opp_rec']['n']}</td>"
                    f"<td class='num'>{_bet_ctrl(fx, side, sd['team'], stat, r)}</td></tr>"
                    for r in sd["ladder"]
                )
                blocks.append(
                    f"<details class='sub-acc'>"
                    f"<summary><span><b>{escape(team_name)} &middot; {title}</b> "
                    f"<span class='venue-pill'>{venue_label}</span></span>"
                    f"<span style='display:flex;align-items:center;gap:6px'>"
                    f"<span class='exp-pill'>exp {sd['expected']:.1f}</span>"
                    f"<span class='s24-chev' aria-hidden='true'>&#9662;</span></span></summary>"
                    f"<div class='acc-body-tight'>"
                    f"<div class='table-wrap'><table><tr><th>Line</th><th class='num'>Prob</th>"
                    f"<th class='num'>Fair</th><th class='num'>For</th><th class='num'>Opp</th>"
                    f"<th class='num'>Book &middot; Edge</th></tr>"
                    f"{trs}</table></div></div></details>"
                )
        def _main_line(market_dict, side_key):
            lad = (market_dict or {}).get(side_key, {}).get("ladder") or []
            for row in lad:
                if row.get("role") == "main":
                    return row.get("line")
            return lad[len(lad) // 2].get("line") if lad else None

        for side, venue_label in (("home", "Home"), ("away", "Away")):
            recent = last5_map.get(side) or []
            if recent:
                team_name = fx["markets"]["shots"][side]["team"]
                m_sh = _main_line(fx["markets"].get("shots"), side)
                m_sot = _main_line(fx["markets"].get("sot"), side)
                m_sv = _main_line(fx["markets"].get("saves"), side)

                def _cell(val, line):
                    if val is None:
                        return "<td class='num'>—</td>"
                    if line is None:
                        return f"<td class='num'>{val}</td>"
                    cls = "hit-ok" if val > line else "hit-no"
                    return f"<td class='num {cls}'>{val}</td>"

                log_rows = []
                for g in recent:
                    d_lbl = g.get("date_short") or (g.get("date", "")[5:] if g.get("date") else "")
                    tier = g.get("def_tier") or ""
                    tag = (
                        "<span class='def-tag def-tough'>DEF+</span>" if tier == "tough"
                        else "<span class='def-tag def-soft'>SOFT</span>" if tier == "soft"
                        else ""
                    )
                    log_rows.append(
                        f"<tr>"
                        f"<td class='last5-date'>{escape(d_lbl)}</td>"
                        f"<td class='last5-opp'>vs {escape(g['opp'])}{tag}</td>"
                        f"{_cell(g.get('saves'), m_sv)}"
                        f"{_cell(g.get('shots'), m_sh)}"
                        f"{_cell(g.get('sot'), m_sot)}"
                        f"</tr>"
                    )
                blocks.append(
                    f"<details class='sub-acc'>"
                    f"<summary><span><b>{escape(team_name)} &middot; Last {len(recent)} {venue_label}</b> "
                    f"<span class='sub'>(green = hit main line)</span></span>"
                    f"<span class='s24-chev' aria-hidden='true'>&#9662;</span></summary>"
                    f"<div class='acc-body-tight'>"
                    f"<div class='table-wrap'><table>"
                    f"<tr><th>Date</th><th>Opp</th><th class='num'>Sv</th><th class='num'>Sh</th><th class='num'>SOT</th></tr>"
                    f"{''.join(log_rows)}</table></div></div></details>"
                )
        sc_badge = (
            f"<span class='strong-count'>Best {best_prob*100:.0f}% &middot; {n_strong} strong</span>"
            if n_strong else ""
        )
        cards.append(
            f"<details class='card match-card' data-match-league='{escape(fx['league'])}' data-match-date='{escape(fx['date'])}'>"
            f"<summary><div class='sum-left'><h3>{escape(fx['home'])} vs {escape(fx['away'])}</h3>"
            f"<div class='match-meta'>"
            f"<span class='badge'>{escape(fx['league_name'])}</span>"
            f"<span class='time-pill'>{escape(fx['date_label'])} &middot; {escape(fx['kickoff'])} GMT+8</span>"
            f"</div></div>"
            f"<div class='sum-right'>{sc_badge}<span class='chev' aria-hidden='true'>&#9662;</span></div></summary>"
            f"<div class='match-body'><div class='stat-grid'>{''.join(blocks)}</div></div></details>"
        )

    body = "".join(cards) if cards else (
        "<section class='card'><div class='empty'>No upcoming fixtures loaded for the next 3 days. "
        "The daily GitHub Action refreshes this page automatically at 04:00 UTC.</div></section>"
    )

    bt_html = ""
    if bt and bt.get("summary"):
        parts = []
        for stat, title in (("saves", "GK Saves Over (proxy)"),
                            ("shots", "Team Shots Over"),
                            ("sot", "Team Shots on Target Over")):
            if not bt["summary"].get(stat):
                continue
            trs = "".join(
                f"<tr><td>Over {r['line']:g}</td><td class='num'>{r['n']:,}</td>"
                f"<td class='num'>{r['pred']*100:.1f}%</td><td class='num'>{r['actual']*100:.1f}%</td>"
                f"<td class='num'>{r['err']*100:+.1f}%</td><td class='num'>{r['logloss']:.4f}</td></tr>"
                for r in bt["summary"].get(stat, [])
            )
            parts.append(
                f"<details class='sub-acc'>"
                f"<summary><span><b>{title}</b></span>"
                f"<span style='display:flex;align-items:center;gap:6px'><span class='exp-pill'>2025+</span>"
                f"<span class='s24-chev' aria-hidden='true'>&#9662;</span></span></summary>"
                f"<div class='acc-body-tight'><div class='table-wrap'><table><tr><th>Line</th><th class='num'>N</th>"
                f"<th class='num'>Pred</th><th class='num'>Actual</th>"
                f"<th class='num'>Err</th><th class='num'>Log loss</th></tr>{trs}</table></div></div></details>"
            )
        bt_html = (
            "<details class='card match-card'>"
            "<summary><div class='sum-left'><h3>Walk-forward Backtest</h3>"
            "<div class='sub'>5 European leagues, strictly out-of-sample (only past matches used before each fixture).</div></div>"
            "<div class='sum-right'><span class='badge'>2025+</span>"
            "<span class='chev' aria-hidden='true'>&#9662;</span></div></summary>"
            f"<div class='match-body'><div class='bt-grid'>{''.join(parts)}</div></div></details>"
        )

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OraclePitch — Shots &amp; SOT Over</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body><div class="wrap">
<header class="appbar">
  <div class="brand">
    <div class="brand-row"><span class="dot"></span><h1>OraclePitch</h1></div>
    <span class="stamp">Shots &amp; SOT Over &middot; Updated {escape(now_str)}</span>
  </div>
  <button id="themeBtn" class="theme-btn" type="button">Dark mode</button>
</header>
{kpis_html}
{sync_html}
{logged_html}
{_render_s24_edge_section(s24_edge)}
{chips_html}
{top_html}
{body}
{bt_html}
<footer>Opponent-adjusted Negative Binomial MLE &middot; Fair odds = 1 / Probability &middot; Never risk money you cannot afford to lose.</footer>
</div>
<div id="toast" class="toast" role="status" aria-live="polite"></div>
<script id="repoBetsData" type="application/json">{repo_bets_json}</script>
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
        f.write(render_html(payload, bt, ledger_rows=rows, s24_edge=s24_edge))
    print(f"wrote {a.json} and {a.html}: {len(payload['fixtures'])} fixtures")


if __name__ == "__main__":
    main()
