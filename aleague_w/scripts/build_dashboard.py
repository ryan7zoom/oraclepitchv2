"""Build a clean, light-theme, bookmaker-ready HTML dashboard (docs/index.html).

Integrates live A-League Women main-line odds from data/live_odds.json (fetched
from scores24's JSON feed) directly alongside our calibrated models:
- Computes sharp market-calibrated Fair Odds & Edge (EV%) automatically for every
  match with live 1X2 moneyline and main O/U goals line (half, whole, or quarter).
- Highlights TODAY'S MATCH right at the top with live odds vs Fair Odds & Edge.
- Pre-fills the "Compare Your Bookie Odds" checker with Today's live odds so the
  user can tweak any sportsbet.io price in 1 second.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar


def poisson_pmf(lam: float, k: int) -> float:
    l = max(min(float(lam), 20.0), 1e-4)
    return float(math.exp(-l) * (l ** k) / math.factorial(k))


def poisson_cdf(lam: float, k: int) -> float:
    return float(sum(poisson_pmf(lam, j) for j in range(k + 1)))


def poisson_p_over(lam: float, line: float) -> float:
    k = int(math.floor(line))
    return float(max(0.0, min(1.0, 1.0 - poisson_cdf(lam, k))))


def fair_odds(prob: float) -> float:
    p = max(min(float(prob), 0.999), 1e-4)
    return round(1.0 / p, 2)


def power_devig_2way(oa: float, ob: float) -> float:
    q1, q2 = 1.0 / oa, 1.0 / ob
    if q1 + q2 <= 1.0001:
        return q1 / (q1 + q2)
    res = minimize_scalar(
        lambda k: (q1 ** k + q2 ** k - 1.0) ** 2,
        bounds=(0.5, 3.0),
        method="bounded",
    )
    return float(q1 ** float(res.x))


def power_devig_3way(bh: float, bd: float, ba: float) -> np.ndarray:
    qs = np.array([1.0 / bh, 1.0 / bd, 1.0 / ba], dtype=float)
    if qs.sum() <= 1.0001:
        return qs / qs.sum()
    res = minimize_scalar(
        lambda k: float((np.sum(qs ** k) - 1.0) ** 2),
        bounds=(0.5, 3.0),
        method="bounded",
    )
    return qs ** float(res.x)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def asian_total_probs(lam: float, line: float) -> Tuple[float, float]:
    """Effective (p_over_eff, p_under_eff) for half, whole, or quarter total line."""
    frac = round(line - math.floor(line), 2)
    if frac == 0.5:
        po = poisson_p_over(lam, line)
        return po, 1.0 - po
    if frac == 0.0:
        n = int(round(line))
        pu = poisson_cdf(lam, n - 1)
        pp = poisson_pmf(lam, n)
        po = max(0.0, 1.0 - pu - pp)
        denom = max(po + pu, 1e-6)
        return po / denom, pu / denom
    # Quarter line: split 50/50 between (line - 0.25) and (line + 0.25)
    po1, pu1 = asian_total_probs(lam, line - 0.25)
    po2, pu2 = asian_total_probs(lam, line + 0.25)
    # Use exact EV-equivalent break-even win prob at even-money weighting
    p_o = 0.5 * (po1 + po2)
    p_u = 0.5 * (pu1 + pu2)
    return p_o, p_u


def asian_total_ev(lam: float, line: float, odds_over: float, odds_under: float) -> Tuple[float, float]:
    """Exact expected value (%) for Over & Under at 0% commission for any line (.0, .25, .5, .75)."""
    frac = round(line - math.floor(line), 2)
    if frac in (0.25, 0.75):
        eo1, eu1 = asian_total_ev(lam, line - 0.25, odds_over, odds_under)
        eo2, eu2 = asian_total_ev(lam, line + 0.25, odds_over, odds_under)
        return 0.5 * (eo1 + eo2), 0.5 * (eu1 + eu2)
    po, pu = asian_total_probs(lam, line)
    if frac == 0.0:
        n = int(round(line))
        p_u_raw = poisson_cdf(lam, n - 1)
        p_push = poisson_pmf(lam, n)
        p_o_raw = max(0.0, 1.0 - p_u_raw - p_push)
        ev_o = (p_o_raw * (odds_over - 1.0) - p_u_raw) * 100.0
        ev_u = (p_u_raw * (odds_under - 1.0) - p_o_raw) * 100.0
        return ev_o, ev_u
    return (po * odds_over - 1.0) * 100.0, (pu * odds_under - 1.0) * 100.0


def invert_lambda_single(line: float, p_over_target: float) -> float:
    res = minimize_scalar(
        lambda lam: (asian_total_probs(lam, line)[0] - p_over_target) ** 2,
        bounds=(0.8, 7.0),
        method="bounded",
    )
    return float(res.x)


def asian_whole_line_odds(lam: float, n: int) -> Dict[str, float]:
    p_under = poisson_cdf(lam, n - 1)
    p_push = poisson_pmf(lam, n)
    p_over = max(0.0, 1.0 - p_under - p_push)
    denom = max(p_over + p_under, 1e-6)
    po_e, pu_e = p_over / denom, p_under / denom
    return {
        "p_over": round(p_over * 100.0, 1),
        "p_push": round(p_push * 100.0, 1),
        "p_under": round(p_under * 100.0, 1),
        "p_over_eff": round(po_e * 100.0, 1),
        "p_under_eff": round(pu_e * 100.0, 1),
        "fair_over": fair_odds(po_e),
        "fair_under": fair_odds(pu_e),
    }


def merge_fixtures(static_fixtures: List[Dict], live_data: Optional[Dict]) -> List[Dict]:
    merged: Dict[Tuple[str, str, str], Dict] = {}
    for fx in static_fixtures:
        key = (fx["date"], fx["home_team"], fx["away_team"])
        merged[key] = dict(fx)

    if live_data and isinstance(live_data.get("matches"), list):
        for lm in live_data["matches"]:
            key = (lm["date"], lm["home_team"], lm["away_team"])
            if key in merged:
                merged[key]["live"] = lm
            else:
                merged[key] = {
                    "date": lm["date"],
                    "time_aedt": lm.get("start_time_utc", "")[11:16] + " UTC",
                    "round": "LIVE",
                    "home_team": lm["home_team"],
                    "away_team": lm["away_team"],
                    "live": lm,
                }

    out = list(merged.values())
    out.sort(key=lambda x: (x["date"], x.get("home_team", "")))
    return out


def build_upcoming_predictions(
    fixtures: List[Dict],
    totals_state: Dict,
    ml_state: Dict,
) -> List[Dict]:
    mu = float(totals_state["mu"])
    if not math.isfinite(mu):
        raise ValueError("totals_model_state.json has non-finite mu — rerun src/model_totals.py")

    rh_map = totals_state.get("r_home", {})
    ra_map = totals_state.get("r_away", {})
    delta_tot = float(totals_state.get("delta_hat", 0.0))
    team_blend = float(totals_state.get("team_blend", 0.35))

    elo_map = ml_state.get("elo", {})
    home_adv = float(ml_state.get("home_adv", 50.0))
    elo_blend = float(ml_state.get("elo_blend", 0.20))
    ml_delta = np.array(ml_state.get("delta", [0.0, 0.0, 0.0]), dtype=float)
    prior = ml_state.get("league_prior", [0.44, 0.20, 0.36])

    out = []
    for fx in fixtures:
        ht = fx["home_team"]
        at = fx["away_team"]
        rh = float(rh_map.get(ht, 0.0))
        ra = float(ra_map.get(at, 0.0))
        lam_base = float(np.exp(mu))
        lam_team = float(np.exp(np.clip(mu + rh + ra, 0.3, 2.0)))
        lam_proj = (1.0 - team_blend) * lam_base + team_blend * lam_team

        eh = float(elo_map.get(ht, 1500.0))
        ea = float(elo_map.get(at, 1500.0))
        diff = (eh + home_adv) - ea
        p_win = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
        p_d_base = float(np.clip(prior[1], 0.14, 0.28))
        p_h, p_d, p_a = (1.0 - p_d_base) * p_win, p_d_base, (1.0 - p_d_base) * (1.0 - p_win)

        # If live scores24 lines exist, calibrate BOTH models against live market odds!
        live = fx.get("live")
        live_comp = None
        if live:
            # Keep the scores24 fixture id so the merged OraclePitch view can
            # attach that match's editorial prediction page.
            live_comp = {
                "fixture_id": live.get("fixture_id"),
                "bookmaker": live.get("bookmaker", "S24"),
                "moneyline": None,
                "main_total": None,
                "best_bet": None,
            }
            edge_candidates = []

            ml_live = live.get("moneyline_1x2")
            if ml_live and ml_live.get("H") and ml_live.get("D") and ml_live.get("A"):
                bh, bd, ba = float(ml_live["H"]), float(ml_live["D"]), float(ml_live["A"])
                p_mkt = power_devig_3way(bh, bd, ba)
                p_cal = _softmax(np.log(np.clip(p_mkt, 1e-6, 1.0)) + ml_delta)
                p_d_e = float(np.clip(p_cal[1], 0.08, 0.35))
                p_elo = np.array([(1.0 - p_d_e) * p_win, p_d_e, (1.0 - p_d_e) * (1.0 - p_win)])
                p_mod = (1.0 - elo_blend) * p_cal + elo_blend * p_elo
                p_h, p_d, p_a = float(p_mod[0]), float(p_mod[1]), float(p_mod[2])
                ev_h = (p_h * bh - 1.0) * 100.0
                ev_d = (p_d * bd - 1.0) * 100.0
                ev_a = (p_a * ba - 1.0) * 100.0
                live_comp["moneyline"] = {
                    "odds": {"H": round(bh, 2), "D": round(bd, 2), "A": round(ba, 2)},
                    "ev": {"H": round(ev_h, 1), "D": round(ev_d, 1), "A": round(ev_a, 1)},
                }
                for lbl, o_val, f_val, p_val, e_val in [
                    (f"{ht} Win", bh, fair_odds(p_h), p_h * 100.0, ev_h),
                    ("Draw", bd, fair_odds(p_d), p_d * 100.0, ev_d),
                    (f"{at} Win", ba, fair_odds(p_a), p_a * 100.0, ev_a),
                ]:
                    edge_candidates.append(
                        {"market": "1X2", "pick": lbl, "odds": round(o_val, 2), "fair": f_val, "prob": round(p_val, 1), "ev": round(e_val, 1)}
                    )

            mt_live = live.get("main_total")
            if mt_live and mt_live.get("over") and mt_live.get("under"):
                line = float(mt_live["line"])
                ob, ub = float(mt_live["over"]), float(mt_live["under"])
                p_over_mkt = power_devig_2way(ob, ub)
                lam_mkt = invert_lambda_single(line, p_over_mkt)
                lam_cal = lam_mkt * float(np.exp(delta_tot))
                lam_proj = (1.0 - team_blend) * lam_cal + team_blend * lam_team
                po_m, pu_m = asian_total_probs(lam_proj, line)
                ev_o, ev_u = asian_total_ev(lam_proj, line, ob, ub)
                live_comp["main_total"] = {
                    "line": line,
                    "over": round(ob, 2),
                    "under": round(ub, 2),
                    "fair_over": fair_odds(po_m),
                    "fair_under": fair_odds(pu_m),
                    "p_over": round(po_m * 100.0, 1),
                    "p_under": round(pu_m * 100.0, 1),
                    "ev_over": round(ev_o, 1),
                    "ev_under": round(ev_u, 1),
                }
                for lbl, o_val, f_val, p_val, e_val in [
                    (f"OVER {line:g}", ob, fair_odds(po_m), po_m * 100.0, ev_o),
                    (f"UNDER {line:g}", ub, fair_odds(pu_m), pu_m * 100.0, ev_u),
                ]:
                    edge_candidates.append(
                        {"market": f"O/U {line:g}", "pick": lbl, "odds": round(o_val, 2), "fair": f_val, "prob": round(p_val, 1), "ev": round(e_val, 1)}
                    )

            playable = [c for c in edge_candidates if c["ev"] >= 2.0 and c["odds"] >= 1.25]
            if playable:
                live_comp["best_bet"] = max(playable, key=lambda x: x["ev"])

        lines: Dict[str, Dict[str, float]] = {}
        for ln in (1.5, 2.5, 3.5, 4.5):
            po = poisson_p_over(lam_proj, ln)
            pu = 1.0 - po
            lines[f"{ln:.1f}"] = {
                "p_over": round(po * 100.0, 1),
                "p_under": round(pu * 100.0, 1),
                "fair_over": fair_odds(po),
                "fair_under": fair_odds(pu),
            }
        lines["3.0"] = asian_whole_line_odds(lam_proj, 3)

        candidates = [
            {"market": "O/U 2.5", "pick": "OVER 2.5", "prob": lines["2.5"]["p_over"], "fair": lines["2.5"]["fair_over"]},
            {"market": "O/U 2.5", "pick": "UNDER 2.5", "prob": lines["2.5"]["p_under"], "fair": lines["2.5"]["fair_under"]},
            {"market": "O/U 3.0", "pick": "OVER 3.0", "prob": lines["3.0"]["p_over_eff"], "fair": lines["3.0"]["fair_over"]},
            {"market": "O/U 3.0", "pick": "UNDER 3.0", "prob": lines["3.0"]["p_under_eff"], "fair": lines["3.0"]["fair_under"]},
            {"market": "O/U 3.5", "pick": "UNDER 3.5", "prob": lines["3.5"]["p_under"], "fair": lines["3.5"]["fair_under"]},
            {"market": "1X2", "pick": f"{ht} Win", "prob": round(p_h * 100.0, 1), "fair": fair_odds(p_h)},
            {"market": "1X2", "pick": f"{at} Win", "prob": round(p_a * 100.0, 1), "fair": fair_odds(p_a)},
        ]
        playable_pre = [c for c in candidates if 1.35 <= c["fair"] <= 4.50]
        key_lean = max(playable_pre, key=lambda x: x["prob"]) if playable_pre else candidates[0]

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
                "fair_1x2": {
                    "H": fair_odds(p_h),
                    "D": fair_odds(p_d),
                    "A": fair_odds(p_a),
                },
                "key_lean": key_lean,
                "live": live_comp,
            }
        )
    return out


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>A-League Women — Fair Odds &amp; Matchday Picks</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
<style>
  :root {
    --bg: #f4f5f7;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --accent: #0369a1;
    --accent-soft: #e0f2fe;
    --green: #15803d;
    --green-bg: #dcfce7;
    --green-border: #86efac;
    --amber: #b45309;
    --amber-bg: #fef3c7;
    --red: #b91c1c;
    --red-bg: #fee2e2;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    padding: 20px 14px 64px;
    -webkit-font-smoothing: antialiased;
  }
  .container { max-width: 1040px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 10px; margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 1.6rem; font-weight: 800; letter-spacing: -0.025em; color: var(--text); }
  .subtitle { color: var(--muted); font-size: 0.9rem; margin-top: 3px; }
  .badge {
    background: var(--surface); border: 1px solid var(--border);
    padding: 5px 11px; border-radius: 999px; font-size: 0.74rem; color: var(--muted);
    font-weight: 500;
  }
  .section-title {
    font-size: 1.05rem; font-weight: 700; margin: 26px 0 10px;
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    color: var(--text);
  }
  .section-sub { font-size: 0.78rem; color: var(--muted); font-weight: 500; }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 4px 12px rgba(15, 23, 42, 0.03);
  }
  .hero { border-top: 4px solid var(--accent); background: var(--surface); }
  .hero-tag {
    display: inline-block; font-size: 0.7rem; font-weight: 800; letter-spacing: 0.06em;
    text-transform: uppercase; background: var(--accent-soft); color: var(--accent);
    padding: 4px 10px; border-radius: 999px; margin-bottom: 10px;
  }
  .hero-tag.live { background: var(--green-bg); color: var(--green); margin-left: 6px; }
  .hero-meta { color: var(--muted); font-size: 0.82rem; font-weight: 500; margin-bottom: 5px; }
  .hero-teams { font-size: 1.45rem; font-weight: 800; letter-spacing: -0.02em; margin-bottom: 4px; color: var(--text); }
  .hero-proj { font-size: 0.88rem; color: var(--muted); margin-bottom: 14px; line-height: 1.4; }
  .hero-proj b { color: var(--text); }
  .odds-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 14px; }
  .odds-box {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 6px; text-align: center;
  }
  .odds-box .lbl { font-size: 0.72rem; color: var(--muted); font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .odds-box .val { font-size: 1.25rem; font-weight: 800; color: var(--accent); margin: 3px 0 1px; font-variant-numeric: tabular-nums; }
  .odds-box .sub { font-size: 0.7rem; color: var(--muted); }
  .odds-box .ev-pos { color: var(--green); font-weight: 700; }
  .note-bar {
    background: var(--green-bg); border: 1px solid var(--green-border);
    color: #14532d;
    border-radius: 10px; padding: 11px 13px; font-size: 0.84rem; line-height: 1.45;
    margin-top: 14px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
  }
  .note-bar.neutral { background: var(--surface-2); border-color: var(--border); color: var(--text); }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th {
    text-align: left; color: var(--muted); font-weight: 700; font-size: 0.69rem;
    text-transform: uppercase; letter-spacing: 0.04em;
    padding: 8px 6px; border-bottom: 2px solid var(--border); white-space: nowrap;
  }
  td { padding: 9px 6px; border-bottom: 1px solid var(--border); white-space: nowrap; color: var(--text); }
  tr:last-child td { border-bottom: none; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .fair-val { font-weight: 800; color: var(--accent); }
  .btn {
    background: var(--accent); color: #ffffff; border: none; padding: 9px 15px;
    border-radius: 9px; font-weight: 700; font-size: 0.84rem; cursor: pointer;
    font-family: inherit;
  }
  .btn:hover { background: #0284c7; }
  .btn-ghost {
    background: var(--surface); color: var(--accent); border: 1px solid var(--border);
    padding: 6px 11px; border-radius: 8px; font-size: 0.76rem; font-weight: 600; cursor: pointer;
    font-family: inherit;
  }
  .btn-ghost:hover { background: var(--accent-soft); border-color: #7dd3fc; }
  .mode-toggle { display: inline-flex; background: var(--surface); border: 1px solid var(--border); border-radius: 999px; padding: 3px; gap: 2px; }
  .mode-btn {
    background: transparent; border: none; color: var(--muted); padding: 5px 11px; border-radius: 999px;
    font-size: 0.75rem; font-weight: 600; cursor: pointer; font-family: inherit;
  }
  .mode-btn.active { background: var(--accent); color: #ffffff; }
  .calc-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 12px; }
  .field label { display: block; font-size: 0.73rem; color: var(--muted); margin-bottom: 4px; font-weight: 600; }
  .field select, .field input {
    width: 100%; background: var(--surface); border: 1px solid #cbd5e1; color: var(--text);
    padding: 8px 10px; border-radius: 9px; font-size: 0.86rem; font-family: inherit;
  }
  .field select:focus, .field input:focus { outline: 2px solid #7dd3fc; border-color: var(--accent); }
  .pair { display: flex; gap: 6px; }
  .triple { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .calc-actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-top: 8px; }
  .calc-results { margin-top: 14px; display: none; }
  .best-bet {
    background: var(--green-bg); border: 1px solid var(--green-border);
    border-radius: 10px; padding: 12px 14px; margin-bottom: 12px; color: #14532d;
  }
  .best-bet.pass { background: var(--surface-2); border-color: var(--border); color: var(--text); }
  .best-bet .bb-lbl { font-size: 0.7rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.05em; color: var(--green); }
  .best-bet.pass .bb-lbl { color: var(--muted); }
  .best-bet .bb-main { font-size: 1.1rem; font-weight: 800; margin-top: 3px; }
  .best-bet .bb-sub { font-size: 0.82rem; color: var(--muted); margin-top: 2px; }
  .tag {
    display: inline-block; padding: 3px 8px; border-radius: 999px;
    font-size: 0.69rem; font-weight: 700;
  }
  .tag-play { background: var(--green-bg); color: var(--green); }
  .tag-pass { background: var(--red-bg); color: var(--red); }
  .tag-chalk { background: var(--amber-bg); color: var(--amber); }
  .fixtures-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
  .fx-head { display: flex; justify-content: space-between; font-size: 0.75rem; color: var(--muted); margin-bottom: 5px; font-weight: 500; }
  .fx-teams { font-size: 1.02rem; font-weight: 700; margin-bottom: 10px; color: var(--text); }
  .fx-1x2 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 8px; }
  .fx-pill { background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 6px; text-align: center; font-size: 0.7rem; color: var(--muted); }
  .fx-pill b { display: block; color: var(--accent); font-size: 0.92rem; margin-top: 2px; }
  .fx-pill .mkt-sub { display: block; font-size: 0.66rem; color: var(--muted); margin-top: 1px; }
  .fx-totals { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 10px; font-size: 0.72rem; }
  .fx-tbox { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 6px 4px; text-align: center; }
  .fx-tbox .tl { color: var(--muted); font-size: 0.66rem; font-weight: 600; }
  .fx-tbox .tv { font-weight: 700; color: var(--text); margin-top: 1px; font-variant-numeric: tabular-nums; }
  .fx-foot { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 0.79rem; color: var(--muted); }
  .help { font-size: 0.76rem; color: var(--muted); margin-top: 8px; line-height: 1.4; }
  @media (max-width: 600px) {
    .hero-teams { font-size: 1.25rem; }
    .odds-box .val { font-size: 1.1rem; }
    .card { padding: 14px; }
    table { font-size: 0.8rem; }
    th, td { padding: 8px 4px; }
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>A-League Women</h1>
      <div class="subtitle">Fair odds &amp; live main-line edge vs scores24 (S24)</div>
    </div>
    <div class="badge" id="updated-badge">Updated: —</div>
  </header>

  <!-- TODAY'S MATCH HERO -->
  <div id="hero-slot"></div>

  <!-- LIVE BOOKIE ODDS CHECKER -->
  <div class="section-title" id="checker-section">
    <span>Compare Your Bookie Odds (sportsbet.io)</span>
    <div class="mode-toggle">
      <button class="mode-btn active" id="mode-bookie" type="button">Bookmaker (0% comm)</button>
      <button class="mode-btn" id="mode-betfair" type="button">Betfair (5% comm)</button>
    </div>
  </div>
  <div class="card">
    <div class="calc-row">
      <div class="field"><label>Home Team</label><select id="c-home"></select></div>
      <div class="field"><label>Away Team</label><select id="c-away"></select></div>
      <div class="field">
        <label>1X2 Odds (Home / Draw / Away)</label>
        <div class="triple">
          <input id="c-h" type="number" step="0.01" placeholder="H" />
          <input id="c-d" type="number" step="0.01" placeholder="D" />
          <input id="c-a" type="number" step="0.01" placeholder="A" />
        </div>
      </div>
    </div>
    <div class="calc-row">
      <div class="field">
        <label id="c-main-lbl">Main Line O/U (Over / Under)</label>
        <div class="pair">
          <input id="c-omain" type="number" step="0.01" placeholder="Over" />
          <input id="c-umain" type="number" step="0.01" placeholder="Under" />
        </div>
      </div>
      <div class="field">
        <label>Line Number</label>
        <input id="c-mline" type="number" step="0.25" value="3.0" />
      </div>
      <div class="field">
        <label>O/U 2.5 (Optional)</label>
        <div class="pair">
          <input id="c-o25" type="number" step="0.01" placeholder="O 2.5" />
          <input id="c-u25" type="number" step="0.01" placeholder="U 2.5" />
        </div>
      </div>
      <div class="field">
        <label>O/U 3.5 (Optional)</label>
        <div class="pair">
          <input id="c-o35" type="number" step="0.01" placeholder="O 3.5" />
          <input id="c-u35" type="number" step="0.01" placeholder="U 3.5" />
        </div>
      </div>
    </div>
    <div class="calc-actions">
      <button class="btn" id="c-btn" type="button">Find Best Bet</button>
      <button class="btn-ghost" id="c-clear" type="button">Clear Odds</button>
      <span class="help" style="margin:0;">Pre-filled with live scores24 main lines. Change any number to match <b>sportsbet.io</b>.</span>
    </div>
    <div class="calc-results" id="calc-results"></div>
  </div>

  <!-- ALL UPCOMING MATCHES -->
  <div class="section-title">
    <span>Upcoming Matches &amp; Fair Odds</span>
    <span class="section-sub">Tap “Check Odds” to load a match into the calculator</span>
  </div>
  <div class="fixtures-grid" id="fixtures-grid"></div>
</div>

<script>
const DATA = __PAYLOAD__;
let commRate = 0.0;

const liveBadge = DATA.live_fetched_utc ? ` · Live odds ${DATA.live_fetched_utc}` : "";
document.getElementById("updated-badge").textContent =
  `Model data ${DATA.as_of_date}${liveBadge}`;

function fact(n) { let r = 1; for (let i = 2; i <= n; i++) r *= i; return r; }
function poissonPmf(lam, k) {
  const l = Math.max(Math.min(lam, 20), 1e-4);
  return Math.exp(-l) * Math.pow(l, k) / fact(k);
}
function poissonCdf(lam, k) {
  let s = 0;
  for (let j = 0; j <= k; j++) s += poissonPmf(lam, j);
  return Math.max(0, Math.min(1, s));
}
function asianProbs(lam, line) {
  const frac = Math.round((line - Math.floor(line)) * 100) / 100;
  if (Math.abs(frac - 0.5) < 0.01) {
    const po = Math.max(0, Math.min(1, 1 - poissonCdf(lam, Math.floor(line))));
    return [po, 1 - po];
  }
  if (frac < 0.01) {
    const n = Math.round(line);
    const pu = poissonCdf(lam, n - 1);
    const pp = poissonPmf(lam, n);
    const po = Math.max(0, 1 - pu - pp);
    const d = Math.max(po + pu, 1e-6);
    return [po / d, pu / d];
  }
  const [po1, pu1] = asianProbs(lam, line - 0.25);
  const [po2, pu2] = asianProbs(lam, line + 0.25);
  return [0.5 * (po1 + po2), 0.5 * (pu1 + pu2)];
}
function asianEv(lam, line, ob, ub, comm) {
  const frac = Math.round((line - Math.floor(line)) * 100) / 100;
  if (Math.abs(frac - 0.25) < 0.01 || Math.abs(frac - 0.75) < 0.01) {
    const [o1, u1] = asianEv(lam, line - 0.25, ob, ub, comm);
    const [o2, u2] = asianEv(lam, line + 0.25, ob, ub, comm);
    return [0.5 * (o1 + o2), 0.5 * (u1 + u2)];
  }
  if (frac < 0.01) {
    const n = Math.round(line);
    const pu = poissonCdf(lam, n - 1);
    const pp = poissonPmf(lam, n);
    const po = Math.max(0, 1 - pu - pp);
    return [(po * (ob - 1) * (1 - comm) - pu) * 100, (pu * (ub - 1) * (1 - comm) - po) * 100];
  }
  const [po, pu] = asianProbs(lam, line);
  return [(po * (ob - 1) * (1 - comm) - pu) * 100, (pu * (ub - 1) * (1 - comm) - po) * 100];
}
function fairOdds(p) { return 1 / Math.max(Math.min(p, 0.999), 1e-4); }
function powerDevig2(oa, ob) {
  const q1 = 1 / oa, q2 = 1 / ob;
  if (q1 + q2 <= 1.0001) return q1 / (q1 + q2);
  let lo = 0.5, hi = 3.0;
  for (let i = 0; i < 40; i++) {
    const mid = (lo + hi) / 2;
    if (Math.pow(q1, mid) + Math.pow(q2, mid) > 1) lo = mid; else hi = mid;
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
    if (qs.reduce((acc, q) => acc + Math.pow(q, mid), 0) > 1) lo = mid; else hi = mid;
  }
  const k = (lo + hi) / 2;
  return qs.map(q => Math.pow(q, k));
}
function invertLam(pairs) {
  let a = 0.8, b = 7.0;
  const phi = 0.6180339887;
  const mse = (lam) => pairs.reduce((s, p) => s + Math.pow(asianProbs(lam, p.line)[0] - p.pOver, 2), 0) / pairs.length;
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

function getOrderedUpcoming() {
  const today = new Date().toISOString().slice(0, 10);
  const future = DATA.upcoming.filter(f => f.date >= today);
  return future.length ? future : DATA.upcoming;
}

function fmtEv(ev) {
  return `${ev >= 0 ? "+" : ""}${ev.toFixed(1)}%`;
}

function renderHero() {
  const list = getOrderedUpcoming();
  const slot = document.getElementById("hero-slot");
  if (!list.length) { slot.innerHTML = ""; return; }
  const f = list[0];
  const today = new Date().toISOString().slice(0, 10);
  const label = f.date === today ? "TODAY'S MATCH" : "NEXT MATCH";
  const lv = f.live;
  const hasLive = Boolean(lv && (lv.moneyline || lv.main_total));
  const idx = DATA.upcoming.findIndex(x => x.date === f.date && x.home_team === f.home_team && x.away_team === f.away_team);

  const mlSub = (side) => {
    if (lv && lv.moneyline) {
      const mkt = lv.moneyline.odds[side];
      const ev = lv.moneyline.ev[side];
      const evCls = ev >= 2 ? "ev-pos" : "";
      return `Mkt ${mkt.toFixed(2)} · <span class="${evCls}">${fmtEv(ev)}</span>`;
    }
    return `${f.p_1x2[side].toFixed(1)}% · Fair`;
  };

  let mainLineHtml = "";
  if (lv && lv.main_total) {
    const mt = lv.main_total;
    const oCls = mt.ev_over >= 2 && mt.over >= 1.25 ? "color:var(--green);font-weight:700;" : "color:var(--muted);";
    const uCls = mt.ev_under >= 2 && mt.under >= 1.25 ? "color:var(--green);font-weight:700;" : "color:var(--muted);";
    mainLineHtml = `
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Main Line</th>
              <th class="num">Bookie</th>
              <th class="num">Fair</th>
              <th class="num">Win %</th>
              <th class="num">Edge</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><b>OVER ${mt.line}</b></td>
              <td class="num">${mt.over.toFixed(2)}</td>
              <td class="num fair-val">${mt.fair_over.toFixed(2)}</td>
              <td class="num">${mt.p_over.toFixed(1)}%</td>
              <td class="num" style="${oCls}">${fmtEv(mt.ev_over)}</td>
            </tr>
            <tr>
              <td><b>UNDER ${mt.line}</b></td>
              <td class="num">${mt.under.toFixed(2)}</td>
              <td class="num fair-val">${mt.fair_under.toFixed(2)}</td>
              <td class="num">${mt.p_under.toFixed(1)}%</td>
              <td class="num" style="${uCls}">${fmtEv(mt.ev_under)}</td>
            </tr>
          </tbody>
        </table>
      </div>
    `;
  } else {
    const totalRows = ["1.5", "2.5", "3.0", "3.5", "4.5"].map(k => {
      const ln = f.lines[k];
      const isWhole = k === "3.0";
      const oProb = isWhole ? ln.p_over_eff : ln.p_over;
      const uProb = isWhole ? ln.p_under_eff : ln.p_under;
      return `
        <tr>
          <td><b>O/U ${k}</b></td>
          <td class="num fair-val">${ln.fair_over.toFixed(2)}</td>
          <td class="num">${oProb.toFixed(1)}%</td>
          <td class="num fair-val">${ln.fair_under.toFixed(2)}</td>
          <td class="num">${uProb.toFixed(1)}%</td>
        </tr>
      `;
    }).join("");
    mainLineHtml = `
      <div class="table-wrap">
        <table>
          <thead><tr><th>Line</th><th class="num">Over</th><th class="num">O%</th><th class="num">Under</th><th class="num">U%</th></tr></thead>
          <tbody>${totalRows}</tbody>
        </table>
      </div>
    `;
  }

  let calloutHtml = "";
  if (hasLive && lv.best_bet) {
    const b = lv.best_bet;
    calloutHtml = `
      <div class="note-bar">
        <div>
          <b>BEST BET: ${b.pick} @ ${b.odds.toFixed(2)}</b> — Fair odds <b>${b.fair.toFixed(2)}</b> (${b.prob.toFixed(1)}%, edge <b>${fmtEv(b.ev)}</b>)
        </div>
        <button class="btn" type="button" onclick="loadFixture(${idx})">Compare My Odds</button>
      </div>
    `;
  } else if (hasLive) {
    calloutHtml = `
      <div class="note-bar neutral">
        <div>No +2% edge on current <b>${lv.bookmaker}</b> main lines — compare with your <b>sportsbet.io</b> price below.</div>
        <button class="btn" type="button" onclick="loadFixture(${idx})">Compare My Odds</button>
      </div>
    `;
  } else {
    calloutHtml = `
      <div class="note-bar">
        <div>
          Balanced target: <b>${f.key_lean.pick}</b> — fair odds <b>${f.key_lean.fair.toFixed(2)}</b> (${f.key_lean.prob.toFixed(1)}%). Take it if your bookie pays higher.
        </div>
        <button class="btn" type="button" onclick="loadFixture(${idx})">Compare My Odds</button>
      </div>
    `;
  }

  slot.innerHTML = `
    <div class="card hero">
      <div>
        <span class="hero-tag">${label}</span>
        ${hasLive ? `<span class="hero-tag live">LIVE · ${lv.bookmaker.toUpperCase()}</span>` : ""}
      </div>
      <div class="hero-meta">${f.round} · ${f.date} · ${f.time}</div>
      <div class="hero-teams">${f.home_team} <span style="color:var(--muted);font-weight:500;">vs</span> ${f.away_team}</div>
      <div class="hero-proj">Projected total goals: <b>${f.lam_proj.toFixed(2)}</b> · Back any outcome priced <b>above</b> our Fair Odds</div>

      <div class="odds-3">
        <div class="odds-box">
          <div class="lbl">${f.home_team}</div>
          <div class="val">${f.fair_1x2.H.toFixed(2)}</div>
          <div class="sub">${mlSub("H")}</div>
        </div>
        <div class="odds-box">
          <div class="lbl">Draw</div>
          <div class="val">${f.fair_1x2.D.toFixed(2)}</div>
          <div class="sub">${mlSub("D")}</div>
        </div>
        <div class="odds-box">
          <div class="lbl">${f.away_team}</div>
          <div class="val">${f.fair_1x2.A.toFixed(2)}</div>
          <div class="sub">${mlSub("A")}</div>
        </div>
      </div>

      ${mainLineHtml}
      ${calloutHtml}
    </div>
  `;
}

function renderFixtures() {
  const list = getOrderedUpcoming();
  const grid = document.getElementById("fixtures-grid");
  grid.innerHTML = list.map(f => {
    const idx = DATA.upcoming.findIndex(x => x.date === f.date && x.home_team === f.home_team && x.away_team === f.away_team);
    const lv = f.live;
    const mlTag = (s) => lv && lv.moneyline ? `<span class="mkt-sub">Mkt ${lv.moneyline.odds[s].toFixed(2)} (${fmtEv(lv.moneyline.ev[s])})</span>` : `<span class="mkt-sub">${f.p_1x2[s]}%</span>`;
    let footText = `Target: <b style="color:var(--text);">${f.key_lean.pick}</b> ≥ ${f.key_lean.fair.toFixed(2)}`;
    if (lv && lv.best_bet) {
      footText = `<span class="tag tag-play">${lv.best_bet.pick} ${fmtEv(lv.best_bet.ev)}</span>`;
    } else if (lv && lv.main_total) {
      footText = `Main O/U ${lv.main_total.line}: <b>${lv.main_total.over.toFixed(2)} / ${lv.main_total.under.toFixed(2)}</b>`;
    }
    const totBoxes = lv && lv.main_total
      ? `
        <div class="fx-tbox"><div class="tl">Main O/U ${lv.main_total.line}</div><div class="tv">${lv.main_total.over.toFixed(2)} / ${lv.main_total.under.toFixed(2)}</div></div>
        <div class="fx-tbox"><div class="tl">Fair ${lv.main_total.line}</div><div class="tv" style="color:var(--accent);">${lv.main_total.fair_over.toFixed(2)} / ${lv.main_total.fair_under.toFixed(2)}</div></div>
        <div class="fx-tbox"><div class="tl">Edge O/U</div><div class="tv">${fmtEv(lv.main_total.ev_over)} / ${fmtEv(lv.main_total.ev_under)}</div></div>
      `
      : `
        <div class="fx-tbox"><div class="tl">O/U 2.5</div><div class="tv">${f.lines["2.5"].fair_over.toFixed(2)} / ${f.lines["2.5"].fair_under.toFixed(2)}</div></div>
        <div class="fx-tbox"><div class="tl">O/U 3.0</div><div class="tv">${f.lines["3.0"].fair_over.toFixed(2)} / ${f.lines["3.0"].fair_under.toFixed(2)}</div></div>
        <div class="fx-tbox"><div class="tl">O/U 3.5</div><div class="tv">${f.lines["3.5"].fair_over.toFixed(2)} / ${f.lines["3.5"].fair_under.toFixed(2)}</div></div>
      `;

    return `
      <div class="card">
        <div class="fx-head">
          <span>${f.round} · ${f.date} · ${f.time}</span>
          <span>λ = <b style="color:var(--text);">${f.lam_proj.toFixed(2)}</b></span>
        </div>
        <div class="fx-teams">${f.home_team} <span style="color:var(--muted);font-weight:500;">vs</span> ${f.away_team}</div>
        <div class="fx-1x2">
          <div class="fx-pill">Home<b>${f.fair_1x2.H.toFixed(2)}</b>${mlTag("H")}</div>
          <div class="fx-pill">Draw<b>${f.fair_1x2.D.toFixed(2)}</b>${mlTag("D")}</div>
          <div class="fx-pill">Away<b>${f.fair_1x2.A.toFixed(2)}</b>${mlTag("A")}</div>
        </div>
        <div class="fx-totals">${totBoxes}</div>
        <div class="fx-foot">
          <span>${footText}</span>
          <button class="btn-ghost" type="button" onclick="loadFixture(${idx})">Check Odds</button>
        </div>
      </div>
    `;
  }).join("");
}

function prefillFromFixture(f) {
  if (!f) return;
  document.getElementById("c-home").value = f.home_team;
  document.getElementById("c-away").value = f.away_team;
  document.getElementById("c-h").value = f.live && f.live.moneyline ? f.live.moneyline.odds.H : "";
  document.getElementById("c-d").value = f.live && f.live.moneyline ? f.live.moneyline.odds.D : "";
  document.getElementById("c-a").value = f.live && f.live.moneyline ? f.live.moneyline.odds.A : "";
  if (f.live && f.live.main_total) {
    document.getElementById("c-mline").value = f.live.main_total.line;
    document.getElementById("c-omain").value = f.live.main_total.over;
    document.getElementById("c-umain").value = f.live.main_total.under;
    document.getElementById("c-main-lbl").textContent = `Main Line O/U ${f.live.main_total.line}`;
  } else {
    document.getElementById("c-mline").value = 3.0;
    document.getElementById("c-omain").value = "";
    document.getElementById("c-umain").value = "";
    document.getElementById("c-main-lbl").textContent = "Main Line O/U (Over / Under)";
  }
}

function populateTeams() {
  const teams = DATA.teams;
  const hSel = document.getElementById("c-home");
  const aSel = document.getElementById("c-away");
  hSel.innerHTML = teams.map(t => `<option value="${t}">${t}</option>`).join("");
  aSel.innerHTML = teams.map(t => `<option value="${t}">${t}</option>`).join("");
  const list = getOrderedUpcoming();
  if (list.length) prefillFromFixture(list[0]);
  else if (teams.length > 1) aSel.selectedIndex = 1;
}

window.loadFixture = function(idx) {
  const f = DATA.upcoming[idx];
  if (!f) return;
  prefillFromFixture(f);
  evaluateOdds();
  document.getElementById("checker-section").scrollIntoView({ behavior: "smooth", block: "start" });
};

function evaluateOdds() {
  const ht = document.getElementById("c-home").value;
  const at = document.getElementById("c-away").value;
  if (!ht || !at || ht === at) return;

  const ts = DATA.totals_state;
  const ms = DATA.moneyline_state;
  const results = [];

  const mainLine = parseFloat(document.getElementById("c-mline").value) || 3.0;
  const rawLines = [
    { line: mainLine, ob: parseFloat(document.getElementById("c-omain").value), ub: parseFloat(document.getElementById("c-umain").value) },
    { line: 2.5, ob: parseFloat(document.getElementById("c-o25").value), ub: parseFloat(document.getElementById("c-u25").value) },
    { line: 3.5, ob: parseFloat(document.getElementById("c-o35").value), ub: parseFloat(document.getElementById("c-u35").value) },
  ].filter(x => x.ob > 1.01 && x.ub > 1.01);

  if (rawLines.length > 0) {
    const pairs = rawLines.map(x => ({ line: x.line, pOver: powerDevig2(x.ob, x.ub) }));
    const lamMkt = invertLam(pairs);
    const lamCal = lamMkt * Math.exp(ts.delta_hat);
    const rh = ts.r_home[ht] || 0;
    const ra = ts.r_away[at] || 0;
    const lamTeam = Math.exp(Math.max(0.3, Math.min(2.0, ts.mu + rh + ra)));
    const lamFinal = (1 - ts.team_blend) * lamCal + ts.team_blend * lamTeam;

    for (const x of rawLines) {
      const [po, pu] = asianProbs(lamFinal, x.line);
      const [evO, evU] = asianEv(lamFinal, x.line, x.ob, x.ub, commRate);
      results.push({ market: `O/U ${x.line}`, pick: `OVER ${x.line}`, odds: x.ob, fair: fairOdds(po), prob: po * 100, ev: evO });
      results.push({ market: `O/U ${x.line}`, pick: `UNDER ${x.line}`, odds: x.ub, fair: fairOdds(pu), prob: pu * 100, ev: evU });
    }
  }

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
    const names = [`${ht} Win`, "Draw", `${at} Win`];
    for (let j = 0; j < 3; j++) {
      const ev = (pMod[j] * (oddsArr[j] - 1) * (1 - commRate) - (1 - pMod[j])) * 100;
      results.push({ market: "1X2", pick: names[j], odds: oddsArr[j], fair: fairOdds(pMod[j]), prob: pMod[j] * 100, ev });
    }
  }

  const box = document.getElementById("calc-results");
  box.style.display = "block";
  if (!results.length) {
    box.innerHTML = `<div style="color:var(--muted);font-size:0.86rem;padding:8px 0;">Enter at least one complete pair (Over &amp; Under) or 1X2 trio (H / D / A).</div>`;
    return;
  }

  results.sort((a, b) => b.ev - a.ev);
  const bestPlay = results.find(r => r.ev >= 2.0 && r.odds >= 1.25);

  const banner = bestPlay
    ? `<div class="best-bet">
         <div class="bb-lbl">Best Bet Found</div>
         <div class="bb-main">${bestPlay.pick} @ ${bestPlay.odds.toFixed(2)} <span style="color:var(--green);">(${fmtEv(bestPlay.ev)} edge)</span></div>
         <div class="bb-sub">Fair odds: <b>${bestPlay.fair.toFixed(2)}</b> · Win probability: <b>${bestPlay.prob.toFixed(1)}%</b></div>
       </div>`
    : `<div class="best-bet pass">
         <div class="bb-lbl">No Playable Edge</div>
         <div class="bb-main">PASS — Odds are below our fair odds</div>
         <div class="bb-sub">Wait for a better price above Fair Odds listed below.</div>
       </div>`;

  box.innerHTML = banner + `
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Market</th><th>Pick</th><th class="num">Bookie</th><th class="num">Fair</th><th class="num">Win%</th><th class="num">Edge</th><th>Call</th></tr>
        </thead>
        <tbody>
          ${results.map(r => {
            const isChalk = r.odds < 1.25;
            const isPlay = r.ev >= 2.0 && !isChalk;
            const tag = isChalk
              ? `<span class="tag tag-chalk">CHALK</span>`
              : isPlay ? `<span class="tag tag-play">PLAY</span>` : `<span class="tag tag-pass">PASS</span>`;
            const evColor = isPlay ? "var(--green)" : "var(--muted)";
            return `
              <tr>
                <td>${r.market}</td>
                <td><b>${r.pick}</b></td>
                <td class="num">${r.odds.toFixed(2)}</td>
                <td class="num fair-val">${r.fair.toFixed(2)}</td>
                <td class="num">${r.prob.toFixed(1)}%</td>
                <td class="num" style="color:${evColor};font-weight:700;">${fmtEv(r.ev)}</td>
                <td>${tag}</td>
              </tr>
            `;
          }).join("")}
        </tbody>
      </table>
    </div>
  `;
}

document.getElementById("mode-bookie").addEventListener("click", () => {
  commRate = 0.0;
  document.getElementById("mode-bookie").classList.add("active");
  document.getElementById("mode-betfair").classList.remove("active");
  if (document.getElementById("calc-results").style.display === "block") evaluateOdds();
});
document.getElementById("mode-betfair").addEventListener("click", () => {
  commRate = DATA.totals_state.commission || 0.05;
  document.getElementById("mode-betfair").classList.add("active");
  document.getElementById("mode-bookie").classList.remove("active");
  if (document.getElementById("calc-results").style.display === "block") evaluateOdds();
});
document.getElementById("c-btn").addEventListener("click", evaluateOdds);
document.getElementById("c-clear").addEventListener("click", () => {
  ["c-h","c-d","c-a","c-omain","c-umain","c-o25","c-u25","c-o35","c-u35"].forEach(id => {
    document.getElementById(id).value = "";
  });
  document.getElementById("calc-results").style.display = "none";
});

populateTeams();
renderHero();
renderFixtures();
</script>
</body>
</html>
"""


def main() -> None:
    with open("reports/totals_model_state.json", "r", encoding="utf-8") as fh:
        totals_state = json.load(fh)
    with open("reports/moneyline_model_state.json", "r", encoding="utf-8") as fh:
        ml_state = json.load(fh)

    fixtures_path = Path("data/upcoming_fixtures.json")
    static_fixtures = json.loads(fixtures_path.read_text(encoding="utf-8")) if fixtures_path.exists() else []

    live_path = Path("data/live_odds.json")
    live_data = json.loads(live_path.read_text(encoding="utf-8")) if live_path.exists() else None

    fixtures = merge_fixtures(static_fixtures, live_data)
    teams = sorted(set(totals_state.get("r_home", {}).keys()) | set(ml_state.get("elo", {}).keys()))
    upcoming = build_upcoming_predictions(fixtures, totals_state, ml_state)

    payload = {
        "as_of_date": totals_state.get("as_of_date", ""),
        "live_fetched_utc": live_data.get("fetched_utc", "") if live_data else "",
        "live_bookmaker": live_data.get("bookmaker", "") if live_data else "",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "teams": teams,
        "totals_state": totals_state,
        "moneyline_state": ml_state,
        "upcoming": upcoming,
    }

    Path("docs").mkdir(parents=True, exist_ok=True)
    with open("docs/dashboard_data.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    html = HTML_TEMPLATE.replace("__PAYLOAD__", json.dumps(payload))
    with open("docs/index.html", "w", encoding="utf-8") as fh:
        fh.write(html)

    n_live = sum(1 for u in upcoming if u.get("live"))
    print(f"Built docs/index.html ({len(html):,} bytes) | {len(upcoming)} upcoming games ({n_live} with live scores24 odds) | {len(teams)} teams.")


if __name__ == "__main__":
    main()
