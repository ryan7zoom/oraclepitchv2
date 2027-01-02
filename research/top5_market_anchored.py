"""Market-anchored 1X2 test for the top-five European leagues.

Uses the existing A-League-W market-anchored moneyline implementation unchanged:
  * de-vigged Bet365 pre-closing 1X2 probabilities as the market prior;
  * regularized log-odds bias correction fitted on strictly prior matches;
  * Elo blend (20% by default), updated only after each match;
  * back-only at Bet365 pre-closing prices (no exchange lay prices here);
  * zero commission (bookmaker price), EV threshold 2%.

Run with A-League-W dependencies (scipy required):
    python research/top5_market_anchored.py --out research/top5_market_anchored.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ALW = ROOT / "aleague_w"
for p in (str(ROOT), str(ALW)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engine.data import odds as odds_store  # noqa: E402
from engine.v2.features import TeamBook  # noqa: E402
from src.data_loader import power_devig_3way  # noqa: E402
from src.model_moneyline import run_walk_forward_moneyline  # noqa: E402

LEAGUES = ["epl", "la_liga", "bundesliga", "serie_a", "ligue_1"]
SEASON_LABEL = {2021: "2021-22", 2022: "2022-23", 2023: "2023-24",
                2024: "2024-25", 2025: "2025-26", 2026: "2026-27"}


def season_label(s: Any) -> str:
    try:
        return SEASON_LABEL.get(int(s), str(s))
    except Exception:
        return str(s)


def build_league_frame(book: TeamBook, lg: str, odds: Dict[tuple, dict]) -> tuple[pd.DataFrame, int]:
    rows = []
    missing = 0
    ms = sorted(book.raw.get(lg, []), key=lambda m: (m.date, m.home, m.away))
    for i, m in enumerate(ms):
        if not m.finished or m.ft_h is None or m.ft_a is None:
            continue
        orow = odds.get((m.date.isoformat(), m.home, m.away))
        if not orow:
            missing += 1
            continue
        h, d, a = orow.get("b365h"), orow.get("b365d"), orow.get("b365a")
        if not all(isinstance(x, (int, float)) and x > 1.0 for x in (h, d, a)):
            missing += 1
            continue
        try:
            p = power_devig_3way(float(h), float(d), float(a))
        except Exception:
            missing += 1
            continue
        yh = 1 if m.ft_h > m.ft_a else 0
        yd = 1 if m.ft_h == m.ft_a else 0
        ya = 1 if m.ft_h < m.ft_a else 0
        rows.append({
            "event_id": i + 1,
            "event_date": pd.Timestamp(m.date),
            "season": int(m.season),
            "home_team": m.home,
            "away_team": m.away,
            "p_h_mkt": float(p[0]), "p_d_mkt": float(p[1]), "p_a_mkt": float(p[2]),
            "b_h": float(h), "b_d": float(d), "b_a": float(a),
            "l_h": np.nan, "l_d": np.nan, "l_a": np.nan,
            "y_h": yh, "y_d": yd, "y_a": ya,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("event_date").reset_index(drop=True)
    return df, missing


def summarize(pred: pd.DataFrame, leagues: List[str]) -> Dict[str, Any]:
    if pred.empty:
        return {"n_eval": 0, "bets": 0}
    bets = pred[pred["action"] != "PASS"].copy()
    pnl = bets["pnl"].astype(float)
    def stats(frame: pd.DataFrame) -> Dict[str, Any]:
        if frame.empty:
            return {"n": 0, "pnl": 0.0, "roi_pct": None, "hit": None, "avg_odds": None, "t": None}
        p = frame["pnl"].astype(float)
        t = float(p.mean() / (p.std(ddof=1) / math.sqrt(len(p)))) if len(p) > 1 and p.std(ddof=1) > 0 else None
        return {
            "n": int(len(frame)), "pnl": round(float(p.sum()), 3),
            "roi_pct": round(float(p.mean() * 100.0), 3),
            "hit": round(float(frame["won"].mean()), 4),
            "avg_odds": round(float(frame["odds"].mean()), 3),
            "t": round(t, 3) if t is not None else None,
        }
    out = {
        "n_eval": int(len(pred)),
        "bets": stats(bets),
        "by_season": {season_label(s): stats(g) for s, g in bets.groupby("season")},
        "by_action": {str(a): stats(g) for a, g in bets.groupby("action")},
        "by_league": {str(lg): stats(g) for lg, g in bets.groupby("league")},
        "proper_scores": {
            "n": int(len(pred)),
            "model_brier": round(float(pred["br_mod"].mean()), 5),
            "market_brier": round(float(pred["br_mkt"].mean()), 5),
            "model_logloss": round(float(pred["ll_mod"].mean()), 5),
            "market_logloss": round(float(pred["ll_mkt"].mean()), 5),
        },
    }
    return out


def dc_proper_scores(pred: pd.DataFrame) -> Dict[str, Any]:
    """Double-chance probabilities derived from the 1X2 model (no DC odds history)."""
    if pred.empty:
        return {"n": 0}
    # Actual outcomes.
    y = pred[["y_h", "y_d", "y_a"]].astype(float).values
    pm = pred[["p_h_mod", "p_d_mod", "p_a_mod"]].astype(float).values
    pk = pred[["p_h_mkt", "p_d_mkt", "p_a_mkt"]].astype(float).values
    # X1 = H+D, X2 = A+D, W12 = H+A; each is a binary market.
    slots = [(0, 1, "X1"), (2, 1, "X2"), (0, 2, "W12")]
    rows = []
    for a_idx, b_idx, label in slots:
        for i in range(len(pred)):
            p_model = pm[i, a_idx] + pm[i, b_idx]
            p_mkt = pk[i, a_idx] + pk[i, b_idx]
            actual = 1.0 if (y[i, a_idx] + y[i, b_idx]) == 1 else 0.0
            rows.append((p_model, p_mkt, actual))
    if not rows:
        return {"n": 0}
    arr = np.asarray(rows)
    p, q, yy = arr[:, 0], arr[:, 1], arr[:, 2]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return {
        "n": int(len(rows)),
        "model_brier": round(float(np.mean((p - yy) ** 2)), 5),
        "market_brier": round(float(np.mean((q - yy) ** 2)), 5),
        "model_logloss": round(float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))), 5),
        "market_logloss": round(float(-np.mean(yy * np.log(q) + (1 - yy) * np.log(1 - q))), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "research" / "top5_market_anchored.json"))
    args = ap.parse_args()
    book = TeamBook.from_dir(str(ROOT / "data" / "matches"), leagues=LEAGUES)
    odds_all = {lg: odds_store.load(lg) for lg in LEAGUES}
    frames = {}
    missing = {}
    for lg in LEAGUES:
        df, n_missing = build_league_frame(book, lg, odds_all[lg])
        frames[lg] = df
        missing[lg] = {"missing_odds": n_missing, "usable_matches": len(df)}

    variants = {
        "market_anchor_elo20": {"commission": 0.0, "ev_threshold": 0.02, "elo_blend": 0.20},
        "market_anchor_no_elo": {"commission": 0.0, "ev_threshold": 0.02, "elo_blend": 0.0},
        "market_anchor_elo10": {"commission": 0.0, "ev_threshold": 0.02, "elo_blend": 0.10},
        "market_anchor_elo30": {"commission": 0.0, "ev_threshold": 0.02, "elo_blend": 0.30},
        "market_anchor_ev05": {"commission": 0.0, "ev_threshold": 0.05, "elo_blend": 0.20},
        "market_anchor_fixed_draw": {"commission": 0.0, "ev_threshold": 0.02, "elo_blend": 0.20, "draw_mode": "fixed"},
    }
    results: Dict[str, Any] = {}
    for vname, kwargs in variants.items():
        all_pred = []
        for lg in LEAGUES:
            res, _summary = run_walk_forward_moneyline(frames[lg], **kwargs)
            if not res.empty:
                res = res.copy()
                res["league"] = lg
                all_pred.append(res)
        if not all_pred:
            results[vname] = {"n_eval": 0}
            continue
        pred = pd.concat(all_pred, ignore_index=True)
        pred["event_date"] = pd.to_datetime(pred["event_date"])
        # Evaluate on the same 2023-24 onward window as the goals backtest.
        pred["season"] = pd.to_numeric(pred["season"], errors="coerce")
        pred = pred[pred["season"] >= 2023].copy()
        pred = pred.sort_values(["event_date", "league", "event_id"]).reset_index(drop=True)
        results[vname] = summarize(pred, LEAGUES)
        results[vname]["dc_proper_scores"] = dc_proper_scores(pred)
        if vname == "market_anchor_elo20":
            results[vname]["by_league_detail"] = {
                lg: summarize(pred[pred["league"] == lg], LEAGUES) for lg in LEAGUES
            }
            results[vname]["predictions_sample"] = pred.head(3).to_dict(orient="records")
    # Save a small aggregate plus per-league counts.
    output = {
        "scope": {
            "leagues": LEAGUES,
            "anchor": "Bet365 pre-closing 1X2, de-vigged with power method",
            "execution": "Bet365 pre-closing 1X2, back-only, zero commission",
            "model": "A-League-W src.model_moneyline.run_walk_forward_moneyline (unchanged) applied to top-five data",
            "evaluation_seasons": "2023-24, 2024-25, 2025-26, 2026-27 partial",
            "note": "A-League-W defaults: min_train=100, refit_every=10, prior_std=0.20, half_life_days=730, k_factor=12, home_adv=50, season_regress=0.35; threshold 2% unless varied.",
        },
        "data": missing,
        "variants": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    base = results.get("market_anchor_elo20", {})
    print(json.dumps({"out": args.out, "bets": base.get("bets"), "by_season": base.get("by_season"),
                      "proper": base.get("proper_scores"), "dc_proper": base.get("dc_proper_scores")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
