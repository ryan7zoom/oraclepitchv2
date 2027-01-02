"""A-League Women Elo-vs-compression ablation and permutation test.

Tests whether A-League Women's historical moneyline ROI (+37.71%) and log-loss
improvement (-0.00720) come from genuine Elo team-strength signal or simply from
linearly blending the market prior toward a flatter distribution (reverse
favourite-longshot bias in thin Betfair Exchange markets).

Uses only committed aleague_w/reports/moneyline_predictions.csv (no raw Betfair
CSVs required). No live model code is modified.

Run:
    python research/aleague_w_ablation.py --out research/aleague_w_ablation.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = ROOT / "aleague_w" / "reports" / "moneyline_predictions.csv"


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.sum(y * np.log(np.clip(p, 1e-7, 1.0)), axis=1)))


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.sum((p - y) ** 2, axis=1)))


def _sim_back_bets(p_mod: np.ndarray, odds: np.ndarray, y: np.ndarray,
                   ev_thr: float = 0.02, comm: float = 0.05) -> Dict[str, Any]:
    pnl_list = []
    for i in range(len(p_mod)):
        best_ev = ev_thr
        best_pnl = None
        for j in range(3):
            o = odds[i, j]
            if not (np.isfinite(o) and o > 1.01):
                continue
            ev = p_mod[i, j] * (o - 1.0) * (1.0 - comm) - (1.0 - p_mod[i, j])
            if ev > best_ev:
                best_ev = ev
                best_pnl = (o - 1.0) * (1.0 - comm) if y[i, j] == 1 else -1.0
        if best_pnl is not None:
            pnl_list.append(best_pnl)
    arr = np.asarray(pnl_list, dtype=float)
    if len(arr) == 0:
        return {"n": 0, "pnl_units": 0.0, "roi_pct": 0.0, "t_stat": 0.0}
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t = float(arr.mean() / (sd / math.sqrt(len(arr)))) if sd > 1e-12 else 0.0
    return {
        "n": int(len(arr)),
        "pnl_units": round(float(arr.sum()), 3),
        "roi_pct": round(float(arr.mean() * 100.0), 3),
        "t_stat": round(t, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "research" / "aleague_w_ablation.json"))
    ap.add_argument("--permutations", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(PRED_PATH)
    df["event_date"] = pd.to_datetime(df["event_date"])
    df = df.sort_values(["event_date", "event_id"]).reset_index(drop=True)

    p_mkt = df[["p_h_mkt", "p_d_mkt", "p_a_mkt"]].values
    p_mod = df[["p_h_mod", "p_d_mod", "p_a_mod"]].values
    y = df[["y_h", "y_d", "y_a"]].values

    # Reconstruct p_cal and implied p_elo from the exact formula in model_moneyline.py:
    # p_mod = 0.8 * p_cal + 0.2 * p_elo
    delta = np.stack([df["delta_h"].values, df["delta_d"].values, np.zeros(len(df))], axis=1)
    p_cal = _softmax(np.log(np.clip(p_mkt, 1e-6, 1.0)) + delta)
    p_elo = np.clip((p_mod - 0.8 * p_cal) / 0.2, 1e-6, 1.0)
    p_elo = p_elo / p_elo.sum(axis=1, keepdims=True)

    # Constant flat prior (zero team-strength information)
    flat_prior = np.tile(np.array([0.42, 0.21, 0.37]), (len(df), 1))
    p_blend_flat = 0.8 * p_cal + 0.2 * flat_prior

    # Market calibration bins
    pm_flat = p_mkt.ravel()
    y_flat = y.ravel()
    cal_bins = []
    edges = [0.0, 0.12, 0.20, 0.30, 0.45, 0.60, 0.75, 1.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (pm_flat >= lo) & (pm_flat < hi)
        if m.sum() == 0:
            continue
        cal_bins.append({
            "bin": f"[{lo:.2f}, {hi:.2f})",
            "n": int(m.sum()),
            "mean_p_mkt": round(float(pm_flat[m].mean()), 4),
            "actual_rate": round(float(y_flat[m].mean()), 4),
            "diff": round(float(y_flat[m].mean() - pm_flat[m].mean()), 4),
        })

    # In-sample temperature scaling (diagnostic only)
    def temp_nll(params):
        gamma, dh, dd = params
        z = gamma * np.log(np.clip(p_mkt, 1e-6, 1.0)) + np.array([dh, dd, 0.0])
        pr = _softmax(z)
        return -np.mean(np.sum(y * np.log(np.clip(pr, 1e-7, 1.0)), axis=1))

    res_t = minimize(temp_nll, x0=[1.0, 0.0, 0.0], method="BFGS")

    # Actual bets concentration & drawdown
    bets = df[df["action"] != "PASS"].copy()
    cum = bets["pnl"].cumsum().values
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    max_dd = float(np.max(peak - cum))
    top5_sum = float(bets.sort_values("pnl", ascending=False).head(5)["pnl"].sum())
    odds_buckets = []
    for lo, hi in [(1.0, 2.5), (2.5, 4.0), (4.0, 6.0), (6.0, 10.0), (10.0, 100.0)]:
        g = bets[(bets["odds"] >= lo) & (bets["odds"] < hi)]
        if len(g) == 0:
            continue
        odds_buckets.append({
            "bucket": f"[{lo:.1f}, {hi:.1f})",
            "n": int(len(g)),
            "win_rate": round(float(g["won"].mean()), 4),
            "pnl_units": round(float(g["pnl"].sum()), 3),
            "roi_pct": round(float(g["pnl"].mean() * 100.0), 2),
        })

    # Proxy back-only odds (3% overround) so PASS rows can be scored consistently
    odds_proxy = 1.0 / np.clip(p_mkt * 1.03, 1e-6, 1.0)
    rng = np.random.default_rng(args.seed)
    shuf_lls = []
    shuf_rois = []
    for _ in range(args.permutations):
        idx = rng.permutation(len(df))
        pr = 0.8 * p_cal + 0.2 * p_elo[idx]
        shuf_lls.append(_logloss(pr, y))
        shuf_rois.append(_sim_back_bets(pr, odds_proxy, y)["roi_pct"])

    real_ll = _logloss(p_mod, y)
    real_proxy = _sim_back_bets(p_mod, odds_proxy, y)
    flat_proxy = _sim_back_bets(p_blend_flat, odds_proxy, y)

    ll_mkt = _logloss(p_mkt, y)
    br_mkt = _brier(p_mkt, y)

    out = {
        "n_matches": int(len(df)),
        "proper_scores": {
            "market": {"ll": round(ll_mkt, 5), "brier": round(br_mkt, 5)},
            "p_cal_no_elo": {"ll": round(_logloss(p_cal, y), 5), "brier": round(_brier(p_cal, y), 5)},
            "p_elo_alone": {"ll": round(_logloss(p_elo, y), 5), "brier": round(_brier(p_elo, y), 5)},
            "p_cal_plus_20pct_flat_prior": {"ll": round(_logloss(p_blend_flat, y), 5), "brier": round(_brier(p_blend_flat, y), 5)},
            "p_cal_plus_20pct_real_elo": {"ll": round(real_ll, 5), "brier": round(_brier(p_mod, y), 5)},
        },
        "in_sample_temp_scale_diagnostic": {
            "gamma": round(float(res_t.x[0]), 4),
            "delta_h": round(float(res_t.x[1]), 4),
            "delta_d": round(float(res_t.x[2]), 4),
            "ll": round(float(res_t.fun), 5),
        },
        "proxy_back_roi_3pct_overround_5pct_comm": {
            "flat_prior_20pct": flat_proxy,
            "real_elo_20pct": real_proxy,
        },
        "permutation_test_shuffled_elo": {
            "permutations": int(args.permutations),
            "real_ll": round(real_ll, 5),
            "shuffled_ll_mean": round(float(np.mean(shuf_lls)), 5),
            "p_value_real_ll_better": round(float(np.mean(np.array(shuf_lls) <= real_ll)), 4),
            "real_proxy_roi_pct": real_proxy["roi_pct"],
            "shuffled_proxy_roi_mean_pct": round(float(np.mean(shuf_rois)), 2),
            "shuffled_proxy_roi_ci95_pct": [
                round(float(np.percentile(shuf_rois, 2.5)), 2),
                round(float(np.percentile(shuf_rois, 97.5)), 2),
            ],
            "p_value_shuffled_roi_ge_real": round(float(np.mean(np.array(shuf_rois) >= real_proxy["roi_pct"])), 4),
        },
        "actual_bets_diagnostics": {
            "n_bets": int(len(bets)),
            "pnl_units": round(float(bets["pnl"].sum()), 3),
            "roi_pct": round(float(bets["pnl"].mean() * 100.0), 3),
            "max_drawdown_units": round(max_dd, 3),
            "top5_winners_pnl_units": round(top5_sum, 3),
            "top5_share_of_profit_pct": round(float(top5_sum / bets["pnl"].sum() * 100.0), 2),
            "by_odds_bucket": odds_buckets,
        },
        "market_calibration_bins": cal_bins,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "proper_scores": out["proper_scores"],
        "temp_scale": out["in_sample_temp_scale_diagnostic"],
        "proxy_roi": out["proxy_back_roi_3pct_overround_5pct_comm"],
        "permutation_test": out["permutation_test_shuffled_elo"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
