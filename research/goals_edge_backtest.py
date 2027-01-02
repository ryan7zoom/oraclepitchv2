"""Walk-forward goals-market backtest for the frozen OraclePitch edge model.

Scope: the goals market families only (everything except SOT, corners, cards,
offsides and fouls).  The model probabilities come from the exact same
``_FixtureModels.goals_preds`` / ``_grid_prob`` code used by the live
``engine.v2.scores24_edge`` engine.  No live model code is modified.

Design:
  * Evaluation seasons: 2023-24, 2024-25, 2025-26 (full) and 2026-27 (partial).
  * Point-in-time model: one GoalModel/Dixon-Coles fit per league per match day
    (default; ``--fit-grain week`` is available as a robustness check),
    using only matches strictly before that day/first fixture of the week.
  * Historical odds: the repo's free football-data.co.uk closing/pre-closing
    files (Pinnacle, Average, Bet365 1X2 and O/U 2.5).
  * Model-vs-market: Brier score and log loss against de-vigged Pinnacle
    closing, average closing and Bet365 pre-closing odds.
  * Betting simulation: flat 1-unit stakes at Bet365 pre-closing odds (the
    closest available executable-bookmaker proxy), with the live engine's
    current thresholds, plus a small threshold sensitivity grid.  We also
    report Pinnacle-closing and average-closing qualification results as
    benchmarks; those are not assumed to be executable.

Run:
    python research/goals_edge_backtest.py --out research/goals_edge_backtest.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.data import odds as odds_store  # noqa: E402
from engine.v2 import scores24_edge as edge  # noqa: E402
from engine.v2.features import TeamBook  # noqa: E402

LEAGUES = ["epl", "la_liga", "bundesliga", "serie_a", "ligue_1"]
SEASON_LABEL = {2023: "2023-24", 2024: "2024-25", 2025: "2025-26", 2026: "2026-27"}
DEV_SEASONS = {2023, 2024}
HOLDOUT_SEASONS = {2025}
PARTIAL_SEASONS = {2026}
MIN_EDGE = edge.DEFAULT_MIN_EDGE
MIN_EV = edge.DEFAULT_MIN_EV
MIN_ODDS = edge.DEFAULT_MIN_ODDS
MAX_ODDS = edge.DEFAULT_MAX_ODDS

# name -> (1X2 columns, O/U 2.5 columns or None)
PRICE_SETS = {
    "b365_preclose": (("b365h", "b365d", "b365a"), ("o25", "u25")),
    "b365_close": (("b365ch", "b365cd", "b365ca"), ("o25c", "u25c")),
    "avg_close": (("avgch", "avgcd", "avgca"), ("o25c", "u25c")),
    "pinnacle_close": (("psch", "pscd", "psca"), None),
}

# Betting prices for the primary executable proxy.  Closing columns are used
# only to measure CLV, not to enter bets.
PRIMARY = "b365_preclose"
CLOSE_COLS = {
    "H": "b365ch", "D": "b365cd", "A": "b365ca",
    "OVER": "o25c", "UNDER": "u25c",
}


def season_label(s: int) -> str:
    return SEASON_LABEL.get(int(s), str(s))


def all_goal_codes() -> List[List[Any]]:
    """Goal-market selection codes covering all live goals-market families."""
    codes: List[List[Any]] = []
    for suffix in ("", "_half1", "_half2"):
        for outcome in ("w1", "x", "w2"):
            codes.append([f"one_x_two{suffix}", outcome])
    for outcome in ("x1", "x2", "w12"):
        codes.append(["double_chance", outcome])
    for outcome in ("yes", "no"):
        codes.append(["both_to_score", outcome])
    for line in ("0_5", "1_5", "2_5", "3_5", "4_5", "5_5"):
        for direction in ("over", "under"):
            codes.append([f"total_{direction}", line])
    for suffix in ("_half1", "_half2"):
        for line in ("0_5", "1_5", "2_5"):
            for direction in ("over", "under"):
                codes.append([f"total_{direction}{suffix}", line])
    for team in ("t1", "t2"):
        for line in ("0_5", "1_5", "2_5", "3_5"):
            for direction in ("over", "under"):
                codes.append([f"total_{team}_{direction}", line])
        for suffix in ("_half1", "_half2"):
            for line in ("0_5", "1_5"):
                for direction in ("over", "under"):
                    codes.append([f"total_{team}_{direction}{suffix}", line])
    for team in ("1", "2"):
        for line in ("-2_5", "-1_5", "-0_5", "0_5", "1_5", "2_5"):
            codes.append([f"handicap{team}", line])
    return codes


def code_string(prediction_type: Sequence[Any]) -> str:
    return "/".join(str(x) for x in prediction_type)


def _settle_over(value: float, line: float) -> float:
    if value > line:
        return 1.0
    if value < line:
        return 0.0
    return 0.5


def actual_outcome(norm: Dict[str, Any], m) -> Optional[float]:
    """Return the binary/push-adjusted outcome for a normalized goal market."""
    period = norm["period"]
    if period == "ft":
        h, a = m.ft_h, m.ft_a
    elif period == "ht1":
        h, a = m.ht_h, m.ht_a
    elif period == "ht2":
        if m.ft_h is None or m.ht_h is None:
            return None
        h, a = m.ft_h - m.ht_h, m.ft_a - m.ht_a
    else:
        return None
    if h is None or a is None:
        return None
    sel = norm["selection_type"]
    line = norm["line"]
    outcome = norm["outcome"]

    if sel == "one_x_two":
        if outcome in ("w1", "1"):
            return 1.0 if h > a else 0.0
        if outcome in ("x", "d"):
            return 1.0 if h == a else 0.0
        if outcome in ("w2", "2"):
            return 1.0 if a > h else 0.0
        return None
    if sel == "double_chance":
        if outcome == "x1":
            return 1.0 if h >= a else 0.0
        if outcome == "x2":
            return 1.0 if a >= h else 0.0
        if outcome == "w12":
            return 1.0 if h != a else 0.0
        return None
    if sel == "both_to_score":
        yes = 1.0 if h > 0 and a > 0 else 0.0
        return yes if outcome in ("yes", "y") else (1.0 - yes if outcome in ("no", "n") else None)
    if sel == "handicap":
        if line is None:
            return None
        margin = (h - a) if norm["scope"] == "team1" else (a - h)
        adj = margin + line
        if adj > 0:
            return 1.0
        if adj < 0:
            return 0.0
        return 0.5
    if sel in ("total_over", "total_under"):
        if line is None:
            return None
        over = _settle_over(h + a, line)
        return over if sel == "total_over" else 1.0 - over
    if sel in ("team_total_over", "team_total_under"):
        if line is None:
            return None
        value = h if norm["scope"] == "team1" else a
        over = _settle_over(value, line)
        return over if sel == "team_total_over" else 1.0 - over
    return None


def _binary_metrics(p: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    p_arr = np.asarray(p, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n = len(p_arr)
    if n == 0:
        return {"n": 0}
    brier = float(np.mean((p_arr - y_arr) ** 2))
    # Log loss is only well-defined for proper binary outcomes (not pushes).
    if bool(np.all((y_arr == 0.0) | (y_arr == 1.0))):
        pc = np.clip(p_arr, 1e-6, 1.0 - 1e-6)
        ll = float(-np.mean(y_arr * np.log(pc) + (1.0 - y_arr) * np.log(1.0 - pc)))
        ll = round(ll, 5)
    else:
        ll = None
    return {
        "n": int(n),
        "model_mean": round(float(p_arr.mean()), 4),
        "actual_rate": round(float(y_arr.mean()), 4),
        "brier": round(brier, 5),
        "logloss": ll,
    }


def _multiclass_metrics(ps: Sequence[Sequence[float]], ys: Sequence[int]) -> Dict[str, Any]:
    p = np.asarray(ps, dtype=float)
    y = np.asarray(ys, dtype=int)
    n = len(y)
    if n == 0:
        return {"n": 0}
    onehot = np.zeros_like(p)
    onehot[np.arange(n), y] = 1.0
    brier = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    ll = float(-np.mean(np.log(pc[np.arange(n), y])))
    return {"n": int(n), "brier": round(brier, 5), "logloss": round(ll, 5)}


@dataclass
class Bet:
    price_set: str
    season: int
    league: str
    market: str
    selection: str
    prob: float
    odds: float
    outcome: float
    closing_odds: Optional[float]


def roi_summary(bets: Iterable[Bet], *, min_edge: float = MIN_EDGE,
                min_ev: float = MIN_EV, min_odds: float = MIN_ODDS,
                max_odds: float = MAX_ODDS) -> Dict[str, Any]:
    picks = []
    for b in bets:
        if b.odds is None or b.odds <= 0:
            continue
        edge = b.prob - 1.0 / b.odds
        ev = b.prob * b.odds - 1.0
        if min_odds <= b.odds <= max_odds and edge >= min_edge and ev >= min_ev:
            picks.append((b, edge, ev))
    if not picks:
        return {"n": 0, "staked": 0.0, "profit": 0.0, "roi": None, "hit_rate": None,
                "avg_odds": None, "avg_edge": None, "avg_ev": None}
    profits = []
    wins = 0
    for b, edge, ev in picks:
        if b.outcome >= 0.999:
            profit = b.odds - 1.0
            wins += 1
        elif b.outcome <= 0.001:
            profit = -1.0
        else:  # push (not expected on the half-lines used here)
            profit = 0.0
        profits.append(profit)
    n = len(picks)
    total = float(sum(profits))
    clvs = []
    for b, _, _ in picks:
        if b.closing_odds and b.closing_odds > 1.0:
            clvs.append(math.log(b.odds / b.closing_odds))
    return {
        "n": n,
        "staked": float(n),
        "profit": round(total, 3),
        "roi": round(total / n, 5) if n else None,
        "hit_rate": round(wins / n, 5) if n else None,
        "avg_odds": round(float(np.mean([b.odds for b, _, _ in picks])), 4),
        "avg_edge": round(float(np.mean([e for _, e, _ in picks])), 5),
        "avg_ev": round(float(np.mean([e for _, _, e in picks])), 5),
        "avg_clv": round(float(np.mean(clvs)), 5) if clvs else None,
        "clv_n": len(clvs),
        "_picks": picks,
    }


def _roi_public(summary: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in summary.items() if not k.startswith("_")}


def _market_metrics_for_set(rows: Sequence[Dict[str, Any]], market: str) -> Dict[str, Any]:
    """Aggregate model-vs-market proper scores for one price set."""
    if market == "1x2":
        model_ps, mkt_ps, ys = [], [], []
        per_season: Dict[int, Tuple[list, list, list]] = defaultdict(lambda: ([], [], []))
        for r in rows:
            model_ps.append(r["model_p"])
            mkt_ps.append(r["market_p"])
            ys.append(r["y"])
            per_season[r["season"]][0].append(r["model_p"])
            per_season[r["season"]][1].append(r["market_p"])
            per_season[r["season"]][2].append(r["y"])
        out = {
            "overall": _pair_multiclass(model_ps, mkt_ps, ys),
            "by_season": {
                season_label(s): _pair_multiclass(v[0], v[1], v[2])
                for s, v in sorted(per_season.items())
            },
        }
        return out
    # Binary O/U 2.5
    model_ps, mkt_ps, ys = [], [], []
    per_season = defaultdict(lambda: ([], [], []))
    for r in rows:
        model_ps.append(r["model_p"])
        mkt_ps.append(r["market_p"])
        ys.append(r["y"])
        per_season[r["season"]][0].append(r["model_p"])
        per_season[r["season"]][1].append(r["market_p"])
        per_season[r["season"]][2].append(r["y"])
    return {
        "overall": _pair_binary(model_ps, mkt_ps, ys),
        "by_season": {
            season_label(s): _pair_binary(v[0], v[1], v[2])
            for s, v in sorted(per_season.items())
        },
    }


def _pair_binary(model_ps, mkt_ps, ys) -> Dict[str, Any]:
    m = _binary_metrics(model_ps, ys)
    k = _binary_metrics(mkt_ps, ys)
    return {
        "n": m.get("n", 0),
        "model_brier": m.get("brier"), "market_brier": k.get("brier"),
        "model_logloss": m.get("logloss"), "market_logloss": k.get("logloss"),
        "model_mean": m.get("model_mean"), "market_mean": k.get("mean", k.get("model_mean")),
        "actual_rate": m.get("actual_rate"),
    }


def _pair_multiclass(model_ps, mkt_ps, ys) -> Dict[str, Any]:
    m = _multiclass_metrics(model_ps, ys)
    k = _multiclass_metrics(mkt_ps, ys)
    return {
        "n": m.get("n", 0),
        "model_brier": m.get("brier"), "market_brier": k.get("brier"),
        "model_logloss": m.get("logloss"), "market_logloss": k.get("logloss"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-season", type=int, default=2023)
    ap.add_argument("--leagues", default=",".join(LEAGUES))
    ap.add_argument("--fit-grain", choices=["day", "week"], default="day")
    ap.add_argument("--out", default="research/goals_edge_backtest.json")
    ap.add_argument("--calibration-csv", default="research/goals_market_calibration.csv")
    args = ap.parse_args()
    selected_leagues = [x.strip() for x in args.leagues.split(",") if x.strip()]
    for lg in selected_leagues:
        if lg not in LEAGUES:
            raise SystemExit(f"unknown league {lg!r}")

    started = time.time()
    book = TeamBook.from_dir(str(ROOT / "data" / "matches"), leagues=selected_leagues)
    odds_by_league = {lg: odds_store.load(lg) for lg in selected_leagues}
    code_specs = [(t, edge.normalize_prediction(t)) for t in all_goal_codes()]

    calib_p: Dict[str, List[float]] = defaultdict(list)
    calib_y: Dict[str, List[float]] = defaultdict(list)
    market_rows = {name: {"1x2": [], "ou25": []} for name in PRICE_SETS}
    bets: List[Bet] = []
    counts = {"matches": 0, "with_any_odds": 0, "by_league": defaultdict(int),
              "by_season": defaultdict(int), "odds_by_league": defaultdict(int)}
    cs_ll, cs_brier, cs_top1, cs_n = [], [], [], 0
    warnings: List[str] = []

    for lg in selected_leagues:
        ms = sorted(book.raw.get(lg, []), key=lambda m: (m.date, m.home, m.away))
        models_cache: Dict[Tuple[str, int, int], Any] = {}
        for m in ms:
            if not m.finished or m.ft_h is None or m.ft_a is None:
                continue
            if m.season < args.from_season:
                continue
            season = int(m.season)
            iso = m.date.isocalendar()
            key = (lg, m.date) if args.fit_grain == "day" else (lg, iso.year, iso.week)
            if key not in models_cache:
                # Point-in-time fit: matches strictly before this date (day
                # grain), or before the first fixture of the ISO week for the
                # optional week-grain robustness check.
                models_cache[key] = edge._FixtureModels(book, as_of=m.date)
            models = models_cache[key]
            gp, g1, g2 = models.goals_preds(lg, m.home, m.away)
            grids = {"ft": gp.grid, "ht1": g1, "ht2": g2}
            counts["matches"] += 1
            counts["by_league"][lg] += 1
            counts["by_season"][season_label(season)] += 1

            # Calibration over all goal-market codes.
            for raw_type, norm in code_specs:
                code = code_string(raw_type)
                try:
                    p, reason = edge._grid_prob(grids[norm["period"]], norm)
                    y = actual_outcome(norm, m)
                except Exception as exc:  # defensive: keep the backtest running
                    warnings.append(f"{code}: {exc}")
                    continue
                if p is None or y is None or not math.isfinite(float(p)):
                    continue
                calib_p[code].append(float(p))
                calib_y[code].append(float(y))

            # Correct-score distribution metrics.
            g = gp.grid
            total_g = float(g.sum())
            if total_g > 0 and 0 <= m.ft_h < g.shape[0] and 0 <= m.ft_a < g.shape[1]:
                probs = g / total_g
                p_actual = float(probs[m.ft_h, m.ft_a])
                onehot = np.zeros_like(probs)
                onehot[m.ft_h, m.ft_a] = 1.0
                cs_ll.append(-math.log(max(p_actual, 1e-12)))
                cs_brier.append(float(np.sum((probs - onehot) ** 2)))
                cs_top1.append(1.0 if np.unravel_index(int(np.argmax(probs)), probs.shape) == (m.ft_h, m.ft_a) else 0.0)
                cs_n += 1

            # Model-vs-market and betting rows for the odds price sets.
            orow = odds_by_league.get(lg, {}).get((m.date.isoformat(), m.home, m.away))
            if orow:
                counts["with_any_odds"] += 1
                counts["odds_by_league"][lg] += 1
            result = gp.result()
            total_goals = int(m.ft_h + m.ft_a)
            actual_1x2 = 0 if m.ft_h > m.ft_a else (1 if m.ft_h == m.ft_a else 2)
            actual_over = 1 if total_goals > 2.5 else 0
            for ps_name, (x2cols, ou_cols) in PRICE_SETS.items():
                if not orow:
                    continue
                x2o = [orow.get(c) for c in x2cols]
                if all(v is not None and v > 1.0 for v in x2o):
                    inv = [1.0 / v for v in x2o]
                    s = sum(inv)
                    mkt = [v / s for v in inv]
                    mp = [result["H"], result["D"], result["A"]]
                    model_rows = market_rows[ps_name]["1x2"]
                    model_rows.append({
                        "season": season, "model_p": mp, "market_p": mkt, "y": actual_1x2,
                    })
                    labels = ("H", "D", "A")
                    selections = ("H", "D", "A")
                    for i, label in enumerate(labels):
                        close_odds = None
                        if ps_name == PRIMARY:
                            cc = orow.get(CLOSE_COLS.get(label, ""))
                            close_odds = float(cc) if cc is not None and cc > 1 else None
                        bets.append(Bet(ps_name, season, lg, "1X2", label,
                                        float(mp[i]), float(x2o[i]),
                                        1.0 if actual_1x2 == i else 0.0, close_odds))
                if ou_cols:
                    ouo = [orow.get(c) for c in ou_cols]
                    if all(v is not None and v > 1.0 for v in ouo):
                        inv = [1.0 / v for v in ouo]
                        s = sum(inv)
                        mkt_over = inv[0] / s
                        p_over = float(gp.total_over(2.5))
                        rows = market_rows[ps_name]["ou25"]
                        rows.append({
                            "season": season, "model_p": p_over,
                            "market_p": mkt_over, "y": actual_over,
                        })
                        for label, prob, odd in (("OVER", p_over, float(ouo[0])),
                                                  ("UNDER", 1.0 - p_over, float(ouo[1]))):
                            close_odds = None
                            if ps_name == PRIMARY:
                                cc = orow.get(CLOSE_COLS.get(label, ""))
                                close_odds = float(cc) if cc is not None and cc > 1 else None
                            bets.append(Bet(ps_name, season, lg, "OU25", label,
                                            float(prob), float(odd),
                                            1.0 if (actual_over == 1) == (label == "OVER") else 0.0,
                                            close_odds))

    # Aggregate calibration.
    code_metrics: Dict[str, Any] = {}
    calib_rows = []
    for raw_type, norm in code_specs:
        code = code_string(raw_type)
        p = calib_p.get(code, [])
        y = calib_y.get(code, [])
        if not p:
            continue
        m = _binary_metrics(p, y)
        m["prediction_type"] = raw_type
        m["family"] = norm["market_family"]
        m["selection_type"] = norm["selection_type"]
        m["scope"] = norm["scope"]
        m["period"] = norm["period"]
        m["line"] = norm["line"]
        m["outcome"] = norm["outcome"]
        code_metrics[code] = m
        calib_rows.append({"code": code, **m})

    # Market-vs-model comparisons.
    market_summary = {}
    for ps_name, by_mkt in market_rows.items():
        market_summary[ps_name] = {
            "1x2": _market_metrics_for_set(by_mkt["1x2"], "1x2"),
            "ou25": _market_metrics_for_set(by_mkt["ou25"], "ou25"),
        }

    # ROI / threshold reports.
    roi = {}
    for ps_name in PRICE_SETS:
        sub = [b for b in bets if b.price_set == ps_name]
        s = roi_summary(sub)
        s_all = s.pop("_picks", [])
        by_season = {}
        by_market = {}
        by_league = {}
        for sname in sorted({season_label(b.season) for b in sub}):
            sb = [b for b in sub if season_label(b.season) == sname]
            by_season[sname] = _roi_public(roi_summary(sb))
        for mkt in ("1X2", "OU25"):
            mb = [b for b in sub if b.market == mkt]
            by_market[mkt] = _roi_public(roi_summary(mb))
        for lg in selected_leagues:
            lb = [b for b in sub if b.league == lg]
            by_league[lg] = _roi_public(roi_summary(lb))
        roi[ps_name] = {
            "current_thresholds": s,
            "by_season": by_season,
            "by_market": by_market,
            "by_league": by_league,
        }

    # Threshold sensitivity on the primary (Bet365 pre-closing) price set.
    primary_bets = [b for b in bets if b.price_set == PRIMARY]
    grid = []
    for me in (0.0, 0.02, 0.03, 0.05, 0.08):
        for ev in (0.0, 0.02, 0.05, 0.10):
            all_s = _roi_public(roi_summary(primary_bets, min_edge=me, min_ev=ev))
            dev = _roi_public(roi_summary([b for b in primary_bets if b.season in DEV_SEASONS],
                                          min_edge=me, min_ev=ev))
            hold = _roi_public(roi_summary([b for b in primary_bets if b.season in HOLDOUT_SEASONS],
                                           min_edge=me, min_ev=ev))
            grid.append({"min_edge": me, "min_ev": ev, "all": all_s,
                         "dev_2023_2025": dev, "holdout_2025_26": hold})

    output = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "scope": {
            "leagues": selected_leagues,
            "seasons": sorted({season_label(s) for s in {2023, 2024, 2025, 2026}}),
            "from_season": args.from_season,
            "model": "engine.v2.scores24_edge._FixtureModels.goals_preds / GoalModel (same as live edge engine)",
            "market_families": ["goals_ft", "goals_ht1", "goals_ht2"],
            "excluded": ["sot", "corners", "yellow_cards", "offsides", "fouls"],
            "thresholds": {"min_edge": MIN_EDGE, "min_ev": MIN_EV,
                           "min_odds": MIN_ODDS, "max_odds": MAX_ODDS},
            "odds_source": "data/odds/*.csv from football-data.co.uk (Pinnacle/Average/Bet365 1X2; O/U 2.5)",
            "odds_note": "Bet365 pre-closing is the primary executable proxy; Pinnacle/average closing are benchmark prices.",
        },
        "counts": {
            "matches": counts["matches"],
            "with_any_odds": counts["with_any_odds"],
            "by_league": dict(counts["by_league"]),
            "by_season": dict(counts["by_season"]),
            "odds_by_league": dict(counts["odds_by_league"]),
        },
        "calibration": {
            "codes": code_metrics,
            "correct_score_distribution": {
                "n": cs_n,
                "mean_logloss": round(float(np.mean(cs_ll)), 5) if cs_ll else None,
                "mean_brier": round(float(np.mean(cs_brier)), 5) if cs_brier else None,
                "top1_accuracy": round(float(np.mean(cs_top1)), 5) if cs_top1 else None,
            },
        },
        "model_vs_market": market_summary,
        "roi": roi,
        "threshold_grid_b365_preclose": grid,
        "warnings": warnings[:100],
        "runtime_seconds": round(time.time() - started, 2),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    calib_out = Path(args.calibration_csv)
    calib_out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["code", "family", "selection_type", "scope", "period", "line", "outcome",
              "n", "model_mean", "actual_rate", "brier", "logloss"]
    with calib_out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in calib_rows:
            w.writerow(r)

    print(json.dumps({
        "out": str(out), "calibration_csv": str(calib_out),
        "matches": counts["matches"], "with_odds": counts["with_any_odds"],
        "runtime_seconds": output["runtime_seconds"],
        "primary_roi": roi[PRIMARY]["current_thresholds"],
        "holdout": roi[PRIMARY]["by_season"].get("2025-26"),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
