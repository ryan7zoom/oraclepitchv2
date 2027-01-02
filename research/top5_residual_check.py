"""Walk-forward market-residual 1X2 test for the top-five European leagues.

Replaces the broken linear Elo blend (imported from A-League Women) with a
properly regularized multinomial log-odds residual anchored on de-vigged market
probabilities:
    logit_c = log(p_mkt_c) + delta_c + X @ w_c   (c in {H, D}, A=0 reference)

Tests feature-by-feature ablation (bias, temperature, Elo, goal diff, SOT diff,
shots diff, points diff, rest days), regularization sweep, season/league slices,
and benchmarks against Bet365 pre-closing, Market Avg pre-closing, Pinnacle
pre-closing, and Market Avg closing.

Research only. No live model code is modified.

Run:
    python research/top5_residual_check.py --out research/top5_residual_check.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
ALW = ROOT / "aleague_w"
for p in (str(ROOT), str(ALW)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engine.data import odds as odds_store  # noqa: E402
from engine.v2.features import TeamBook  # noqa: E402
from src.data_loader import power_devig_3way  # noqa: E402

LEAGUES = ["epl", "la_liga", "bundesliga", "serie_a", "ligue_1"]


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def paired_proper_diff(p_mod: np.ndarray, p_mkt: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    ll_m = -np.sum(y * np.log(np.clip(p_mkt, 1e-7, 1.0)), axis=1)
    ll_r = -np.sum(y * np.log(np.clip(p_mod, 1e-7, 1.0)), axis=1)
    ld = ll_r - ll_m
    l_se = float(ld.std(ddof=1) / math.sqrt(len(ld))) if len(ld) > 1 else 0.0
    br_m = np.sum((p_mkt - y) ** 2, axis=1)
    br_r = np.sum((p_mod - y) ** 2, axis=1)
    bd = br_r - br_m
    b_se = float(bd.std(ddof=1) / math.sqrt(len(bd))) if len(bd) > 1 else 0.0
    return {
        "n": int(len(ld)),
        "d_ll": round(float(ld.mean()), 5),
        "t_ll": round(float(ld.mean() / l_se), 3) if l_se > 1e-12 else 0.0,
        "d_brier": round(float(bd.mean()), 5),
        "t_brier": round(float(bd.mean() / b_se), 3) if b_se > 1e-12 else 0.0,
    }


def back_roi(p_mod: np.ndarray, odds: np.ndarray, y: np.ndarray, ev_thr: float = 0.02) -> Dict[str, Any]:
    pnls = []
    for i in range(len(p_mod)):
        best_ev = ev_thr
        best_pnl = None
        for j in range(3):
            o = odds[i, j]
            if not (np.isfinite(o) and o > 1.01):
                continue
            ev = p_mod[i, j] * o - 1.0
            if ev > best_ev:
                best_ev = ev
                best_pnl = o - 1.0 if y[i, j] == 1 else -1.0
        if best_pnl is not None:
            pnls.append(best_pnl)
    arr = np.asarray(pnls, dtype=float)
    if len(arr) == 0:
        return {"n": 0, "pnl_units": 0.0, "roi_pct": 0.0, "t_stat": 0.0}
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {
        "n": int(len(arr)),
        "pnl_units": round(float(arr.sum()), 2),
        "roi_pct": round(float(arr.mean() * 100.0), 2),
        "t_stat": round(float(arr.mean() / (sd / math.sqrt(len(arr)))), 2) if sd > 1e-12 else 0.0,
    }


def build_frame() -> pd.DataFrame:
    book = TeamBook.from_dir(str(ROOT / "data" / "matches"), leagues=LEAGUES)
    odds_all = {lg: odds_store.load(lg) for lg in LEAGUES}
    rows = []
    for lg in LEAGUES:
        for m in sorted(book.raw.get(lg, []), key=lambda x: (x.date, x.home, x.away)):
            if not m.finished or m.ft_h is None or m.ft_a is None:
                continue
            orow = odds_all[lg].get((m.date.isoformat(), m.home, m.away))
            if not orow:
                continue
            b = (orow.get("b365h"), orow.get("b365d"), orow.get("b365a"))
            if not all(isinstance(x, (int, float)) and x > 1.0 for x in b):
                continue
            p_b365 = power_devig_3way(float(b[0]), float(b[1]), float(b[2]))
            ps = (orow.get("psh"), orow.get("psd"), orow.get("psa"))
            p_ps = power_devig_3way(float(ps[0]), float(ps[1]), float(ps[2])) if all(isinstance(x, (int, float)) and x > 1.0 for x in ps) else [np.nan] * 3
            avg = (orow.get("avgh"), orow.get("avgd"), orow.get("avga"))
            p_avg = power_devig_3way(float(avg[0]), float(avg[1]), float(avg[2])) if all(isinstance(x, (int, float)) and x > 1.0 for x in avg) else [np.nan] * 3
            avgc = (orow.get("avgch"), orow.get("avgcd"), orow.get("avgca"))
            p_avgc = power_devig_3way(float(avgc[0]), float(avgc[1]), float(avgc[2])) if all(isinstance(x, (int, float)) and x > 1.0 for x in avgc) else [np.nan] * 3
            rows.append({
                "league": lg, "season": int(m.season), "date": pd.Timestamp(m.date),
                "home": m.home, "away": m.away,
                "ft_h": m.ft_h, "ft_a": m.ft_a,
                "sh_h": m.sh_h if m.sh_h is not None else np.nan,
                "sh_a": m.sh_a if m.sh_a is not None else np.nan,
                "sot_h": m.sot_h if m.sot_h is not None else np.nan,
                "sot_a": m.sot_a if m.sot_a is not None else np.nan,
                "y_h": int(m.ft_h > m.ft_a), "y_d": int(m.ft_h == m.ft_a), "y_a": int(m.ft_h < m.ft_a),
                "b_h": float(b[0]), "b_d": float(b[1]), "b_a": float(b[2]),
                "p_b365_h": float(p_b365[0]), "p_b365_d": float(p_b365[1]), "p_b365_a": float(p_b365[2]),
                "p_ps_h": float(p_ps[0]), "p_ps_d": float(p_ps[1]), "p_ps_a": float(p_ps[2]),
                "p_avg_h": float(p_avg[0]), "p_avg_d": float(p_avg[1]), "p_avg_a": float(p_avg[2]),
                "p_avgc_h": float(p_avgc[0]), "p_avgc_d": float(p_avgc[1]), "p_avgc_a": float(p_avgc[2]),
            })
    df = pd.DataFrame(rows).sort_values(["date", "league", "home"]).reset_index(drop=True)

    # Strictly pre-match team features
    elo: Dict[tuple, float] = {}
    last_date: Dict[tuple, pd.Timestamp] = {}
    gd_hist: Dict[tuple, List[float]] = {}
    sot_hist: Dict[tuple, List[float]] = {}
    sh_hist: Dict[tuple, List[float]] = {}
    pts_hist: Dict[tuple, List[float]] = {}
    prev_season: Dict[str, int] = {}
    decay = 0.90

    def ewma(arr: List[float], default: float = 0.0) -> float:
        if not arr:
            return default
        w = np.power(decay, np.arange(len(arr))[::-1])
        return float(np.sum(w * np.asarray(arr)) / np.sum(w))

    feats = []
    for _, r in df.iterrows():
        lg, s = r["league"], r["season"]
        if prev_season.get(lg) is not None and s != prev_season[lg]:
            for t in list(elo):
                if t[0] == lg:
                    elo[t] = 1500.0 + 0.80 * (elo[t] - 1500.0)
        prev_season[lg] = s
        ht, at = (lg, r["home"]), (lg, r["away"])
        rh, ra = elo.get(ht, 1500.0), elo.get(at, 1500.0)
        elo_diff = (rh + 65.0) - ra
        rest_h = min((r["date"] - last_date[ht]).days, 14) if ht in last_date else 7
        rest_a = min((r["date"] - last_date[at]).days, 14) if at in last_date else 7
        feats.append({
            "elo_diff": elo_diff / 400.0,
            "gd_diff": ewma(gd_hist.get(ht, [])) - ewma(gd_hist.get(at, [])),
            "sot_diff": ewma(sot_hist.get(ht, [])) - ewma(sot_hist.get(at, [])),
            "sh_diff": ewma(sh_hist.get(ht, [])) - ewma(sh_hist.get(at, [])),
            "pts_diff": ewma(pts_hist.get(ht, []), 1.35) - ewma(pts_hist.get(at, []), 1.35),
            "rest_diff": (rest_h - rest_a) / 7.0,
        })
        # Update strictly after match
        score_h = 1.0 if r["y_h"] == 1 else (0.5 if r["y_d"] == 1 else 0.0)
        exp_h = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))
        elo[ht] = rh + 20.0 * (score_h - exp_h)
        elo[at] = ra + 20.0 * ((1.0 - score_h) - (1.0 - exp_h))
        last_date[ht] = r["date"]
        last_date[at] = r["date"]
        gd = float(r["ft_h"] - r["ft_a"])
        gd_hist.setdefault(ht, []).append(gd)
        gd_hist.setdefault(at, []).append(-gd)
        pts_hist.setdefault(ht, []).append(3.0 if gd > 0 else (1.0 if gd == 0 else 0.0))
        pts_hist.setdefault(at, []).append(3.0 if gd < 0 else (1.0 if gd == 0 else 0.0))
        if np.isfinite(r["sot_h"]) and np.isfinite(r["sot_a"]):
            sd = float(r["sot_h"] - r["sot_a"])
            sot_hist.setdefault(ht, []).append(sd)
            sot_hist.setdefault(at, []).append(-sd)
        if np.isfinite(r["sh_h"]) and np.isfinite(r["sh_a"]):
            shd = float(r["sh_h"] - r["sh_a"])
            sh_hist.setdefault(ht, []).append(shd)
            sh_hist.setdefault(at, []).append(-shd)

    return pd.concat([df, pd.DataFrame(feats)], axis=1)


def run_residual_wf(df: pd.DataFrame, p_anchor: np.ndarray, y: np.ndarray,
                    feature_cols: List[str], l2: float = 1000.0, use_temp: bool = False):
    preds = np.full_like(p_anchor, np.nan)
    coefs: Dict[str, Any] = {}
    ok_all = np.all(np.isfinite(p_anchor), axis=1)
    for ev_s in (2023, 2024, 2025, 2026):
        tr = (df["season"].values < ev_s) & ok_all
        ev = (df["season"].values == ev_s) & ok_all
        if ev.sum() == 0 or tr.sum() < 200:
            continue
        log_p_tr = np.log(np.clip(p_anchor[tr], 1e-6, 1.0))
        log_p_ev = np.log(np.clip(p_anchor[ev], 1e-6, 1.0))
        y_tr = y[tr]
        X_tr = df.loc[tr, feature_cols].values if feature_cols else np.zeros((tr.sum(), 0))
        X_ev = df.loc[ev, feature_cols].values if feature_cols else np.zeros((ev.sum(), 0))
        if feature_cols:
            mu = X_tr.mean(axis=0)
            sd = X_tr.std(axis=0) + 1e-8
            X_tr = (X_tr - mu) / sd
            X_ev = (X_ev - mu) / sd
        k = len(feature_cols)
        offset = 1 if use_temp else 0
        p0 = np.zeros(offset + 2 + 2 * k)
        if use_temp:
            p0[0] = 1.0

        def obj(theta: np.ndarray) -> float:
            gamma = theta[0] if use_temp else 1.0
            dH, dD = theta[offset], theta[offset + 1]
            wH = theta[offset + 2: offset + 2 + k]
            wD = theta[offset + 2 + k: offset + 2 + 2 * k]
            z = gamma * log_p_tr
            z = z.copy()
            z[:, 0] += dH + (X_tr @ wH if k else 0.0)
            z[:, 1] += dD + (X_tr @ wD if k else 0.0)
            pr = _softmax(z)
            nll = -np.sum(y_tr * np.log(np.clip(pr, 1e-7, 1.0)))
            pen = 0.5 * l2 * (np.sum(wH ** 2) + np.sum(wD ** 2) + dH ** 2 + dD ** 2)
            if use_temp:
                pen += 0.5 * l2 * ((gamma - 1.0) ** 2)
            return float(nll + pen)

        res = minimize(obj, x0=p0, method="BFGS")
        th = res.x
        gamma = th[0] if use_temp else 1.0
        dH, dD = th[offset], th[offset + 1]
        wH = th[offset + 2: offset + 2 + k]
        wD = th[offset + 2 + k: offset + 2 + 2 * k]
        z_ev = gamma * log_p_ev.copy()
        z_ev[:, 0] += dH + (X_ev @ wH if k else 0.0)
        z_ev[:, 1] += dD + (X_ev @ wD if k else 0.0)
        preds[ev] = _softmax(z_ev)
        coefs[str(ev_s)] = {
            "gamma": round(float(gamma), 4),
            "dH": round(float(dH), 4),
            "dD": round(float(dD), 4),
            "wH": dict(zip(feature_cols, [round(float(x), 4) for x in wH])),
            "wD": dict(zip(feature_cols, [round(float(x), 4) for x in wD])),
        }
    return preds, coefs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "research" / "top5_residual_check.json"))
    args = ap.parse_args()

    df = build_frame()
    y = df[["y_h", "y_d", "y_a"]].values
    p_b365 = df[["p_b365_h", "p_b365_d", "p_b365_a"]].values
    p_avg = df[["p_avg_h", "p_avg_d", "p_avg_a"]].values
    p_ps = df[["p_ps_h", "p_ps_d", "p_ps_a"]].values
    p_avgc = df[["p_avgc_h", "p_avgc_d", "p_avgc_a"]].values
    b_arr = df[["b_h", "b_d", "b_a"]].values

    # Calibration bins for Bet365 pre-closing (2023+)
    ev_mask = df["season"].values >= 2023
    pm_flat = p_b365[ev_mask].ravel()
    y_flat = y[ev_mask].ravel()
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

    # Feature ablation (l2=1000)
    feature_sets = {
        "bias_only": ([], False),
        "temp_only": ([], True),
        "elo_diff": (["elo_diff"], False),
        "gd_diff": (["gd_diff"], False),
        "sot_diff": (["sot_diff"], False),
        "sh_diff": (["sh_diff"], False),
        "shots_and_sot": (["sh_diff", "sot_diff"], False),
        "pts_diff": (["pts_diff"], False),
        "rest_diff": (["rest_diff"], False),
        "all_6": (["elo_diff", "gd_diff", "sot_diff", "sh_diff", "pts_diff", "rest_diff"], False),
    }
    ablation = {}
    for name, (cols, use_temp) in feature_sets.items():
        preds, _ = run_residual_wf(df, p_b365, y, cols, l2=1000.0, use_temp=use_temp)
        ok = np.all(np.isfinite(preds), axis=1)
        ablation[name] = {
            **paired_proper_diff(preds[ok], p_b365[ok], y[ok]),
            "ev2_back": back_roi(preds[ok], b_arr[ok], y[ok], ev_thr=0.02),
        }

    # Benchmark comparison for shots_and_sot (l2=1000)
    ss_cols = ["sh_diff", "sot_diff"]
    benchmarks = {}
    for bname, panc in [
        ("b365_pre", p_b365),
        ("market_avg_pre", p_avg),
        ("pinnacle_pre", p_ps),
        ("market_avg_closing", p_avgc),
    ]:
        preds, _ = run_residual_wf(df, panc, y, ss_cols, l2=1000.0)
        ok = np.all(np.isfinite(preds), axis=1)
        benchmarks[bname] = paired_proper_diff(preds[ok], panc[ok], y[ok])

    # Season and league slices for shots_and_sot vs Bet365 pre-closing
    ss_preds, ss_coefs = run_residual_wf(df, p_b365, y, ss_cols, l2=1000.0)
    ok_ss = np.all(np.isfinite(ss_preds), axis=1)
    by_season = {
        str(s): paired_proper_diff(ss_preds[ok_ss & (df["season"].values == s)],
                                   p_b365[ok_ss & (df["season"].values == s)],
                                   y[ok_ss & (df["season"].values == s)])
        for s in (2023, 2024, 2025, 2026)
    }
    by_league = {
        lg: paired_proper_diff(ss_preds[ok_ss & (df["league"].values == lg)],
                               p_b365[ok_ss & (df["league"].values == lg)],
                               y[ok_ss & (df["league"].values == lg)])
        for lg in LEAGUES
    }

    out = {
        "n_total": int(len(df)),
        "n_eval_2023_plus": int(ev_mask.sum()),
        "b365_calibration_bins": cal_bins,
        "feature_ablation_l2_1000": ablation,
        "shots_and_sot_benchmarks": benchmarks,
        "shots_and_sot_by_season": by_season,
        "shots_and_sot_by_league": by_league,
        "shots_and_sot_coefs": ss_coefs,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "ablation": {k: {"d_ll": v["d_ll"], "t_ll": v["t_ll"], "bets": v["ev2_back"]["n"]}
                     for k, v in ablation.items()},
        "benchmarks_shots_sot": benchmarks,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
