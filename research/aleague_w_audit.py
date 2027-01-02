"""A-League Women moneyline robustness audit + double-chance backtest.

Research only. Uses the existing A-League-W model definitions and report CSVs
without changing the live model code.

Run (with the A-League-W requirements available):
    python research/aleague_w_audit.py --out research/aleague_w_audit.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ALW = ROOT / "aleague_w"
if str(ALW) not in sys.path:
    sys.path.insert(0, str(ALW))


def load_predictions() -> pd.DataFrame:
    df = pd.read_csv(ALW / "reports" / "moneyline_predictions.csv")
    df["event_date"] = pd.to_datetime(df["event_date"])
    return df


def summarize_bets(bets: pd.DataFrame) -> Dict[str, Any]:
    if bets.empty:
        return {"n": 0, "pnl_units": 0.0, "roi_pct": 0.0, "t_stat": None}
    pnl = bets["pnl"].astype(float)
    std = float(pnl.std(ddof=1)) if len(pnl) > 1 else 0.0
    t = float(pnl.mean() / (std / math.sqrt(len(pnl)))) if len(pnl) > 1 and std > 1e-12 else None
    return {
        "n": int(len(bets)),
        "pnl_units": round(float(pnl.sum()), 3),
        "roi_pct": round(float(pnl.mean() * 100.0), 3),
        "t_stat": round(t, 3) if t is not None else None,
        "win_rate": round(float(bets["won"].mean()), 4) if "won" in bets else None,
        "avg_odds": round(float(bets["odds"].mean()), 3) if "odds" in bets else None,
    }


def moving_block_bootstrap(pnl: np.ndarray, block: int = 10, n: int = 20000, seed: int = 7) -> Dict[str, Any]:
    """Circular moving-block bootstrap of the full-history mean ROI.

    Each replicate concatenates enough blocks to cover the whole bet history
    (not just one block). The block length preserves some local dependence
    between consecutive bets while the replicate length matches the observed
    sample size.
    """
    rng = np.random.default_rng(seed)
    pnl = np.asarray(pnl, dtype=float)
    n_obs = len(pnl)
    if n_obs == 0:
        return {}
    block = max(1, min(int(block), n_obs))
    n_blocks = int(math.ceil(n_obs / block))
    starts = rng.integers(0, n_obs, size=(n, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n_obs
    idx = idx.reshape(n, -1)[:, :n_obs]
    means = pnl[idx].mean(axis=1)
    return {
        "block": block,
        "replicates": n,
        "roi_pct_ci95": [round(float(np.percentile(means, 2.5) * 100), 2),
                          round(float(np.percentile(means, 97.5) * 100), 2)],
        "prob_roi_positive": round(float((means > 0).mean()), 4),
    }


def sensitivity_audit(raw_dir: str) -> Dict[str, Any]:
    """Re-run the existing A-League-W moneyline model under alternatives."""
    from src.data_loader import load_raw_betfair
    from src.model_moneyline import build_match_odds_table, run_walk_forward_moneyline

    raw = load_raw_betfair(raw_dir)
    base_df = build_match_odds_table(raw, snapshot="30_MIN_PRIOR", devig="power")
    variants = {
        "baseline": {},
        "no_elo": {"elo_blend": 0.0},
        "elo_10": {"elo_blend": 0.10},
        "elo_30": {"elo_blend": 0.30},
        "ev_1pct": {"ev_threshold": 0.01},
        "ev_5pct": {"ev_threshold": 0.05},
        "ev_10pct": {"ev_threshold": 0.10},
        "prior_std_10": {"prior_std": 0.10},
        "prior_std_30": {"prior_std": 0.30},
        "no_commission": {"commission": 0.0},
        "refit_every_1": {"refit_every": 1},
        "fixed_draw": {"draw_mode": "fixed"},
        "no_season_regress": {"season_regress": 0.0},
    }
    out: Dict[str, Any] = {}
    for name, kwargs in variants.items():
        _, summary = run_walk_forward_moneyline(base_df, **kwargs)
        out[name] = {
            "bets": summary.get("bets_n"), "pnl": round(summary.get("pnl_units", 0.0), 3),
            "roi_pct": round(summary.get("roi_pct", 0.0), 3),
            "t_stat": round(summary.get("t_stat", 0.0), 3),
            "ll_mod": round(summary.get("ll_mod", 0.0), 5),
            "br_mod": round(summary.get("br_mod", 0.0), 5),
            "ll_mkt": round(summary.get("ll_mkt", 0.0), 5),
            "br_mkt": round(summary.get("br_mkt", 0.0), 5),
        }
    # Snapshot timing alternatives.
    for snap in ("60_MIN_PRIOR", "1_MIN_PRIOR"):
        try:
            df = build_match_odds_table(raw, snapshot=snap, devig="power")
            _, summary = run_walk_forward_moneyline(df)
            out[f"snapshot_{snap}"] = {
                "bets": summary.get("bets_n"), "pnl": round(summary.get("pnl_units", 0.0), 3),
                "roi_pct": round(summary.get("roi_pct", 0.0), 3),
                "t_stat": round(summary.get("t_stat", 0.0), 3),
            }
        except Exception as exc:
            out[f"snapshot_{snap}"] = {"error": str(exc)}
    return out


def double_chance_backtest(pred: pd.DataFrame, raw_dir: str) -> Dict[str, Any]:
    raw_frames = []
    for path in sorted(Path(raw_dir).glob("*.csv")):
        df = pd.read_csv(path, low_memory=False)
        raw_frames.append(df)
    raw = pd.concat(raw_frames, ignore_index=True)
    dc = raw[raw["MARKET_TYPE"] == "DOUBLE_CHANCE"].copy()
    dc["EVENT_ID"] = dc["EVENT_ID"].astype(str)
    pred = pred.copy()
    pred["event_id"] = pred["event_id"].astype(str)
    pred_by_event = {r["event_id"]: r for _, r in pred.iterrows()}

    def runner_map(name: str) -> str:
        text = str(name).lower()
        if "home or draw" in text:
            return "X1"
        if "home or away" in text:
            return "W12"
        if "draw or away" in text:
            return "X2"
        return text

    rows = []
    # Each event should have the 3 double-chance outcomes.
    for eid, g in dc.groupby("EVENT_ID"):
        if eid not in pred_by_event:
            continue
        if len(g) < 3:
            continue
        r = pred_by_event[eid]
        g = g.copy()
        g["slot"] = g["RUNNER_NAME"].map(runner_map)
        by_slot = {row["slot"]: row for _, row in g.iterrows()}
        if not {"X1", "X2", "W12"} <= set(by_slot):
            continue
        p_h, p_d, p_a = float(r["p_h_mod"]), float(r["p_d_mod"]), float(r["p_a_mod"])
        mh, md, ma = float(r["p_h_mkt"]), float(r["p_d_mkt"]), float(r["p_a_mkt"])
        p_model = {"X1": p_h + p_d, "X2": p_a + p_d, "W12": p_h + p_a}
        p_market = {"X1": mh + md, "X2": ma + md, "W12": mh + ma}
        ev_threshold = 0.02
        commission = 0.05
        for strategy, probs in (("model", p_model), ("market_baseline", p_market)):
            best = {"ev": ev_threshold, "action": "PASS", "pnl": 0.0, "odds": np.nan,
                    "won": np.nan, "selection": None}
            for slot in ("X1", "X2", "W12"):
                row = by_slot[slot]
                b, l = row.get("BEST_BACK_PRICE_30_MIN_PRIOR"), row.get("BEST_LAY_PRICE_30_MIN_PRIOR")
                y = float(row.get("IS_WINNER") or 0)
                p = float(probs[slot])
                if pd.notna(b) and float(b) > 1.01:
                    b = float(b)
                    ev = p * (b - 1.0) * (1.0 - commission) - (1.0 - p)
                    if ev > best["ev"]:
                        best = {"ev": ev, "action": f"BACK_{slot}", "odds": b, "won": int(y),
                                "pnl": (b - 1.0) * (1.0 - commission) if y else -1.0, "selection": slot}
                if pd.notna(l) and 1.02 < float(l) <= 12.0:
                    l = float(l)
                    win_amt = 1.0 / (l - 1.0)
                    ev = (1.0 - p) * win_amt * (1.0 - commission) - p
                    if ev > best["ev"]:
                        best = {"ev": ev, "action": f"LAY_{slot}", "odds": l, "won": int(1 - y),
                                "pnl": win_amt * (1.0 - commission) if 1 - y else -1.0,
                                "selection": slot}
            if best["action"] == "PASS":
                continue
            rows.append({
                "event_id": eid, "season": r["season"], "event_date": r["event_date"],
                "strategy": strategy, "action": best["action"], "selection": best["selection"],
                "odds": best["odds"], "ev": best["ev"], "won": best["won"], "pnl": best["pnl"],
                "p_model": probs[best["selection"]], "p_market": p_market[best["selection"]],
            })
    bets = pd.DataFrame(rows)
    summary = {}
    for strategy in ("model", "market_baseline"):
        s = bets[bets["strategy"] == strategy] if not bets.empty else bets
        summary[strategy] = {
            "overall": summarize_bets(s),
            "by_season": {
                str(season): summarize_bets(g) for season, g in s.groupby("season")
            } if not s.empty else {},
            "by_action": {
                str(action): summarize_bets(g) for action, g in s.groupby("action")
            } if not s.empty else {},
        }
        if not s.empty:
            pnl = s.sort_values("event_date")["pnl"].astype(float).values
            summary[strategy]["bootstrap"] = moving_block_bootstrap(pnl)
    # Proper-score comparison on double-chance probabilities (binary per selection).
    metric_rows = []
    for eid, r in pred_by_event.items():
        g = dc[dc["EVENT_ID"] == eid]
        if len(g) < 3:
            continue
        g = g.copy()
        g["slot"] = g["RUNNER_NAME"].map(runner_map)
        by_slot = {row["slot"]: row for _, row in g.iterrows()}
        if not {"X1", "X2", "W12"} <= set(by_slot):
            continue
        p_h, p_d, p_a = float(r["p_h_mod"]), float(r["p_d_mod"]), float(r["p_a_mod"])
        mh, md, ma = float(r["p_h_mkt"]), float(r["p_d_mkt"]), float(r["p_a_mkt"])
        pm = {"X1": p_h + p_d, "X2": p_a + p_d, "W12": p_h + p_a}
        mm = {"X1": mh + md, "X2": ma + md, "W12": mh + ma}
        for slot in ("X1", "X2", "W12"):
            y = float(by_slot[slot].get("IS_WINNER") or 0)
            metric_rows.append({"p_model": pm[slot], "p_market": mm[slot], "y": y})
    if metric_rows:
        mdf = pd.DataFrame(metric_rows)
        p = np.clip(mdf["p_model"].values, 1e-6, 1 - 1e-6)
        q = np.clip(mdf["p_market"].values, 1e-6, 1 - 1e-6)
        y = mdf["y"].values
        summary["proper_scores"] = {
            "n": int(len(mdf)),
            "model_brier": round(float(np.mean((p - y) ** 2)), 5),
            "market_brier": round(float(np.mean((q - y) ** 2)), 5),
            "model_logloss": round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 5),
            "market_logloss": round(float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))), 5),
        }
    else:
        summary["proper_scores"] = {"n": 0}
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "research" / "aleague_w_audit.json"))
    ap.add_argument("--raw-dir", default=str(ALW / "data" / "raw"))
    ap.add_argument("--skip-sensitivity", action="store_true")
    args = ap.parse_args()
    pred = load_predictions()
    bets = pred[pred["action"] != "PASS"].copy()
    out: Dict[str, Any] = {
        "baseline": {
            "overall": summarize_bets(bets),
            "by_season": {str(s): summarize_bets(g) for s, g in bets.groupby("season")},
            "by_action": {str(a): summarize_bets(g) for a, g in bets.groupby("action")},
            "bootstrap": moving_block_bootstrap(bets.sort_values("event_date")["pnl"].astype(float).values),
            "last_3_full_seasons": str(["2023-2024", "2024-2025", "2025-2026"]),
            "last_3_full_roi_pct": round(float(
                bets[bets["season"].astype(str).isin(["2023-2024", "2024-2025", "2025-2026"])]["pnl"].mean() * 100
            ), 3) if len(bets[bets["season"].astype(str).isin(["2023-2024", "2024-2025", "2025-2026"])]) else None,
        },
        "parameter_sensitivity": {} if args.skip_sensitivity else sensitivity_audit(args.raw_dir),
        "double_chance": double_chance_backtest(pred, args.raw_dir),
        "notes": [
            "A-League-W moneyline reports use Betfair 30-min best back/lay prices, 5% commission.",
            "Double chance uses the same 1X2 model probabilities converted to X1=H+D, X2=A+D, W12=H+A.",
            "Bootstrap intervals are conditional on the fixed fitted model and selected bets; they do not capture parameter/model-selection uncertainty or the change to scores24 prices.",
            "No live model code was modified.",
        ],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "baseline": out["baseline"]["overall"],
        "bootstrap": out["baseline"]["bootstrap"],
        "dc_model": out["double_chance"]["model"]["overall"],
        "dc_market": out["double_chance"]["market_baseline"]["overall"],
        "dc_proper": out["double_chance"]["proper_scores"],
        "sensitivity_variants": list(out["parameter_sensitivity"].keys()),
        "out": args.out,
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
