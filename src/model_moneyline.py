"""Walk-forward Moneyline (1X2) & Lay-the-Draw model for A-League Women.

Uses strictly past-only `IS_WINNER` outcomes (zero HOME_SCORE survivorship bias):
1. Path-verified Home / Draw / Away extraction from Betfair Exchange MATCH_ODDS.
2. Expanding-window time-decayed multinomial logit market recalibration:
       logit_c = log(p_mkt_c) + delta_c   (c in {H, D, A})
   with Gaussian prior shrinkage toward 0 (no bias).
3. Expanding-window Elo ratings (updated strictly from past H/D/A results)
   blended with the recalibrated market probabilities.
4. Evaluates BOTH Backing and Laying every outcome (H, D, A) whenever
   executable Betfair Exchange EV > threshold net of commission.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.data_loader import (
    clean_team,
    load_raw_betfair,
    parse_match_teams_from_path,
    power_devig_3way,
)


def build_match_odds_table(
    raw: pd.DataFrame,
    snapshot: str = "30_MIN_PRIOR",
    devig: str = "power",
) -> pd.DataFrame:
    """Build path-verified, one-row-per-match 1X2 table using IS_WINNER only."""
    col_back = f"BEST_BACK_PRICE_{snapshot}"
    col_lay = f"BEST_LAY_PRICE_{snapshot}"
    col_vol = f"MATCHED_VOLUME_{snapshot}"

    mo = raw[raw["MARKET_TYPE"] == "MATCH_ODDS"].dropna(subset=["IS_WINNER"]).copy()
    rows = []

    for eid, g in mo.groupby("EVENT_ID"):
        if len(g) != 3:
            continue
        ht_path, at_path = parse_match_teams_from_path(g["PATH"].iloc[0])
        is_d = g["RUNNER_NAME"].astype(str).str.contains("The Draw|Draw", case=False)
        if is_d.sum() != 1:
            continue
        d_row = g[is_d].iloc[0]
        others = g[~is_d]
        if len(others) != 2:
            continue

        # Identify Home and Away cleanly
        r0, r1 = others.iloc[0], others.iloc[1]
        n0, n1 = clean_team(r0["RUNNER_NAME"]), clean_team(r1["RUNNER_NAME"])
        if ht_path and n0 == ht_path:
            h_row, a_row = r0, r1
        elif ht_path and n1 == ht_path:
            h_row, a_row = r1, r0
        else:
            # Fallback substring match
            if ht_path and ht_path in n0:
                h_row, a_row = r0, r1
            elif ht_path and ht_path in n1:
                h_row, a_row = r1, r0
            else:
                continue

        bh = float(h_row[col_back]) if pd.notna(h_row[col_back]) else np.nan
        bd = float(d_row[col_back]) if pd.notna(d_row[col_back]) else np.nan
        ba = float(a_row[col_back]) if pd.notna(a_row[col_back]) else np.nan
        if not (np.isfinite(bh) and np.isfinite(bd) and np.isfinite(ba)):
            continue
        if bh <= 1.01 or bd <= 1.01 or ba <= 1.01:
            continue

        lh = float(h_row[col_lay]) if pd.notna(h_row[col_lay]) else np.nan
        ld = float(d_row[col_lay]) if pd.notna(d_row[col_lay]) else np.nan
        la = float(a_row[col_lay]) if pd.notna(a_row[col_lay]) else np.nan

        s = 1.0 / bh + 1.0 / bd + 1.0 / ba
        if s < 0.95 or s > 1.25:
            continue

        yh, yd, ya = int(h_row["IS_WINNER"]), int(d_row["IS_WINNER"]), int(a_row["IS_WINNER"])
        if yh + yd + ya != 1:
            continue

        if devig == "power":
            p_arr = power_devig_3way(bh, bd, ba)
            p_h_mkt, p_d_mkt, p_a_mkt = float(p_arr[0]), float(p_arr[1]), float(p_arr[2])
        else:
            p_h_mkt, p_d_mkt, p_a_mkt = (1.0 / bh) / s, (1.0 / bd) / s, (1.0 / ba) / s

        vol_snap = sum(float(r[col_vol]) if pd.notna(r[col_vol]) else 0.0 for r in [h_row, d_row, a_row])

        rows.append(
            {
                "event_id": int(eid),
                "event_date": h_row["EVENT_DT"],
                "season": h_row["SEASON"],
                "home_team": clean_team(h_row["RUNNER_NAME"]),
                "away_team": clean_team(a_row["RUNNER_NAME"]),
                "p_h_mkt": p_h_mkt,
                "p_d_mkt": p_d_mkt,
                "p_a_mkt": p_a_mkt,
                "b_h": bh, "b_d": bd, "b_a": ba,
                "l_h": lh, "l_d": ld, "l_a": la,
                "y_h": yh, "y_d": yd, "y_a": ya,
                "overround": s - 1.0,
                "vol_snapshot": vol_snap,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["event_date", "event_id"]).reset_index(drop=True)
    return out


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def fit_1x2_bias_mle(
    p_mkt: np.ndarray,
    y_oh: np.ndarray,
    weights: np.ndarray,
    prior_std: float = 0.20,
) -> np.ndarray:
    """Fit regularized additive log-odds shifts [delta_H, delta_D, 0] for 1X2."""
    log_p = np.log(np.clip(p_mkt, 1e-6, 1.0))

    def loss(d: np.ndarray) -> float:
        delta = np.array([d[0], d[1], 0.0])
        probs = np.clip(_softmax(log_p + delta), 1e-6, 1.0)
        nll = -np.sum(weights * np.sum(y_oh * np.log(probs), axis=1))
        pen = 0.5 * np.sum((d / prior_std) ** 2)
        return float(nll + pen)

    res = minimize(loss, x0=np.zeros(2), method="BFGS")
    return np.array([float(res.x[0]), float(res.x[1]), 0.0])


def run_walk_forward_moneyline(
    df: pd.DataFrame,
    min_train: int = 100,
    ev_threshold: float = 0.02,
    commission: float = 0.05,
    prior_std: float = 0.20,
    half_life_days: float = 730.0,
    elo_blend: float = 0.20,
    k_factor: float = 12.0,
    home_adv: float = 50.0,
    season_regress: float = 0.35,
    draw_mode: str = "mkt_cal",
    refit_every: int = 10,
) -> Tuple[pd.DataFrame, Dict]:
    """Run strictly chronological walk-forward 1X2 + Lay-the-Draw backtest."""
    p_mkt_all = df[["p_h_mkt", "p_d_mkt", "p_a_mkt"]].values
    y_oh_all = df[["y_h", "y_d", "y_a"]].values

    elo: Dict[str, float] = {}
    cached_delta = np.zeros(3)
    last_fit = -999
    prev_season = None

    rows = []
    for i in range(len(df)):
        r = df.iloc[i]
        cur_date = pd.Timestamp(r["event_date"])
        season = r["season"]
        if prev_season is not None and season != prev_season and season_regress > 0.0:
            for t in list(elo.keys()):
                elo[t] = 1500.0 + (1.0 - season_regress) * (elo[t] - 1500.0)
        prev_season = season

        ht, at = r["home_team"], r["away_team"]
        rh, ra = elo.get(ht, 1500.0), elo.get(at, 1500.0)

        # Evaluate strictly out-of-sample after min_train
        if i >= min_train:
            if i - last_fit >= refit_every:
                hist_mask = df["event_date"] < cur_date
                if hist_mask.sum() >= 60:
                    days_ago = np.maximum(
                        (cur_date - df.loc[hist_mask, "event_date"]).dt.total_seconds().values / 86400.0,
                        0.0,
                    )
                    w = np.power(0.5, days_ago / half_life_days)
                    cached_delta = fit_1x2_bias_mle(
                        p_mkt_all[hist_mask.values],
                        y_oh_all[hist_mask.values],
                        w,
                        prior_std=prior_std,
                    )
                last_fit = i

            pm = p_mkt_all[i]
            p_cal = _softmax(np.log(np.clip(pm, 1e-6, 1.0)) + cached_delta)

            if elo_blend > 0.0:
                diff = (rh + home_adv) - ra
                p_win_elo = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
                if draw_mode == "mkt_cal":
                    p_d_e = float(np.clip(p_cal[1], 0.08, 0.35))
                else:
                    p_d_e = float(np.clip(0.20 + 0.05 * np.exp(-((diff / 250.0) ** 2)), 0.12, 0.28))
                p_h_e = (1.0 - p_d_e) * p_win_elo
                p_a_e = (1.0 - p_d_e) * (1.0 - p_win_elo)
                p_elo = np.array([p_h_e, p_d_e, p_a_e])
                p_mod = (1.0 - elo_blend) * p_cal + elo_blend * p_elo
            else:
                p_mod = p_cal

            y = y_oh_all[i]
            b_arr = np.array([float(r["b_h"]), float(r["b_d"]), float(r["b_a"])])
            l_arr = np.array([float(r["l_h"]), float(r["l_d"]), float(r["l_a"])])

            # Check Back and Lay EV for every outcome (H, D, A)
            sides = ["H", "D", "A"]
            best_action = "PASS"
            best_ev = ev_threshold
            best_pnl = 0.0
            best_odds = np.nan
            best_won = np.nan

            for j, side in enumerate(sides):
                # Back EV (risk 1u)
                ev_back = p_mod[j] * (b_arr[j] - 1.0) * (1.0 - commission) - (1.0 - p_mod[j])
                if ev_back > best_ev:
                    best_ev = ev_back
                    best_action = f"BACK_{side}"
                    best_odds = b_arr[j]
                    best_won = int(y[j])
                    best_pnl = (b_arr[j] - 1.0) * (1.0 - commission) if best_won == 1 else -1.0

                # Lay EV (risk 1u liability to win 1/(lay-1))
                lj = l_arr[j]
                if np.isfinite(lj) and 1.02 < lj <= 12.0:
                    win_amt = 1.0 / (lj - 1.0)
                    ev_lay = (1.0 - p_mod[j]) * win_amt * (1.0 - commission) - p_mod[j]
                    if ev_lay > best_ev:
                        best_ev = ev_lay
                        best_action = f"LAY_{side}"
                        best_odds = lj
                        best_won = int(1 - y[j])
                        best_pnl = win_amt * (1.0 - commission) if best_won == 1 else -1.0

            ll_mkt = float(-np.sum(y * np.log(np.clip(pm, 1e-6, 1.0))))
            ll_mod = float(-np.sum(y * np.log(np.clip(p_mod, 1e-6, 1.0))))
            br_mkt = float(np.sum((pm - y) ** 2))
            br_mod = float(np.sum((p_mod - y) ** 2))

            rows.append(
                {
                    "event_id": int(r["event_id"]),
                    "event_date": cur_date,
                    "season": r["season"],
                    "home_team": ht,
                    "away_team": at,
                    "p_h_mkt": float(pm[0]), "p_d_mkt": float(pm[1]), "p_a_mkt": float(pm[2]),
                    "p_h_mod": float(p_mod[0]), "p_d_mod": float(p_mod[1]), "p_a_mod": float(p_mod[2]),
                    "y_h": int(y[0]), "y_d": int(y[1]), "y_a": int(y[2]),
                    "delta_h": float(cached_delta[0]), "delta_d": float(cached_delta[1]),
                    "action": best_action,
                    "odds": best_odds,
                    "ev": best_ev if best_action != "PASS" else 0.0,
                    "won": best_won,
                    "pnl": best_pnl,
                    "ll_mkt": ll_mkt, "ll_mod": ll_mod,
                    "br_mkt": br_mkt, "br_mod": br_mod,
                }
            )

        # Update Elo strictly AFTER match
        score_h = 1.0 if r["y_h"] == 1 else (0.5 if r["y_d"] == 1 else 0.0)
        exp_h = 1.0 / (1.0 + 10.0 ** (-((rh + home_adv) - ra) / 400.0))
        elo[ht] = rh + k_factor * (score_h - exp_h)
        elo[at] = ra + k_factor * ((1.0 - score_h) - (1.0 - exp_h))

    res_df = pd.DataFrame(rows)
    bets = res_df[res_df["action"] != "PASS"]
    summary = {
        "n_eval": int(len(res_df)),
        "ll_mkt": float(res_df["ll_mkt"].mean()),
        "ll_mod": float(res_df["ll_mod"].mean()),
        "br_mkt": float(res_df["br_mkt"].mean()),
        "br_mod": float(res_df["br_mod"].mean()),
        "final_delta_h": float(res_df["delta_h"].iloc[-1]),
        "final_delta_d": float(res_df["delta_d"].iloc[-1]),
        "bets_n": int(len(bets)),
        "pnl_units": float(bets["pnl"].sum()) if len(bets) else 0.0,
        "roi_pct": float(bets["pnl"].mean() * 100.0) if len(bets) else 0.0,
        "t_stat": float(bets["pnl"].mean() / (bets["pnl"].std(ddof=1) / np.sqrt(len(bets)))) if len(bets) > 1 else 0.0,
    }
    by_action = {}
    for act, g in bets.groupby("action"):
        by_action[act] = {
            "n": int(len(g)),
            "win_rate": float(g["won"].mean()),
            "pnl_units": float(g["pnl"].sum()),
            "roi_pct": float(g["pnl"].mean() * 100.0),
        }
    summary["by_action"] = by_action
    return res_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="A-League Women Moneyline (1X2) Walk-Forward Model v2")
    parser.add_argument("--snapshot", default="30_MIN_PRIOR")
    parser.add_argument("--devig", default="power", choices=["power", "back_prop"])
    parser.add_argument("--commission", type=float, default=0.05)
    parser.add_argument("--ev-threshold", type=float, default=0.02)
    parser.add_argument("--elo-blend", type=float, default=0.20)
    parser.add_argument("--k-factor", type=float, default=12.0)
    parser.add_argument("--home-adv", type=float, default=50.0)
    parser.add_argument("--season-regress", type=float, default=0.35)
    parser.add_argument("--draw-mode", default="mkt_cal", choices=["mkt_cal", "fixed"])
    args = parser.parse_args()

    raw = load_raw_betfair("data/raw")
    mo_df = build_match_odds_table(raw, snapshot=args.snapshot, devig=args.devig)
    print(f"Loaded {len(mo_df)} path-verified MATCH_ODDS events ({args.snapshot}, devig={args.devig}).")

    res_df, summary = run_walk_forward_moneyline(
        mo_df,
        ev_threshold=args.ev_threshold,
        commission=args.commission,
        elo_blend=args.elo_blend,
        k_factor=args.k_factor,
        home_adv=args.home_adv,
        season_regress=args.season_regress,
        draw_mode=args.draw_mode,
    )
    print(f"  Market LL: {summary['ll_mkt']:.5f} -> Model LL: {summary['ll_mod']:.5f} ({summary['ll_mod']-summary['ll_mkt']:+.5f})")
    print(f"  Market Br: {summary['br_mkt']:.5f} -> Model Br: {summary['br_mod']:.5f} ({summary['br_mod']-summary['br_mkt']:+.5f})")
    print(f"  Latest log-odds shifts: delta_H={summary['final_delta_h']:+.4f}, delta_D={summary['final_delta_d']:+.4f}")
    print(f"  Bets: {summary['bets_n']} | PnL: {summary['pnl_units']:+.2f}u | ROI: {summary['roi_pct']:+.2f}% | t={summary['t_stat']:+.2f}")
    if summary["by_action"]:
        print("\n  By Action:")
        for act, v in summary["by_action"].items():
            print(f"    {act:<8s}: {v['n']:3d} bets | WR={v['win_rate']*100:5.1f}% | PnL={v['pnl_units']:+6.2f}u | ROI={v['roi_pct']:+6.2f}%")

    # Compute final Elo ratings & latest delta across all settled events for upcoming picks
    elo_final: Dict[str, float] = {}
    prev_season = None
    for _, r in mo_df.iterrows():
        s = r["season"]
        if prev_season is not None and s != prev_season and args.season_regress > 0.0:
            for t in list(elo_final.keys()):
                elo_final[t] = 1500.0 + (1.0 - args.season_regress) * (elo_final[t] - 1500.0)
        prev_season = s
        ht, at = r["home_team"], r["away_team"]
        rh, ra = elo_final.get(ht, 1500.0), elo_final.get(at, 1500.0)
        score_h = 1.0 if r["y_h"] == 1 else (0.5 if r["y_d"] == 1 else 0.0)
        exp_h = 1.0 / (1.0 + 10.0 ** (-((rh + args.home_adv) - ra) / 400.0))
        elo_final[ht] = rh + args.k_factor * (score_h - exp_h)
        elo_final[at] = ra + args.k_factor * ((1.0 - score_h) - (1.0 - exp_h))

    latest_date = pd.Timestamp(mo_df["event_date"].max()) + pd.Timedelta(days=1)
    da = np.maximum((latest_date - mo_df["event_date"]).dt.total_seconds().values / 86400.0, 0.0)
    w_all = np.power(0.5, da / 730.0)
    delta_all = fit_1x2_bias_mle(
        mo_df[["p_h_mkt", "p_d_mkt", "p_a_mkt"]].values,
        mo_df[["y_h", "y_d", "y_a"]].values,
        w_all,
        prior_std=0.20,
    )
    state = {
        "as_of_date": mo_df["event_date"].max().strftime("%Y-%m-%d"),
        "snapshot": args.snapshot,
        "devig": args.devig,
        "elo_blend": args.elo_blend,
        "k_factor": args.k_factor,
        "home_adv": args.home_adv,
        "season_regress": args.season_regress,
        "draw_mode": args.draw_mode,
        "commission": args.commission,
        "ev_threshold": args.ev_threshold,
        "delta": [float(x) for x in delta_all],
        "elo": {k: float(v) for k, v in sorted(elo_final.items())},
        "league_prior": [
            float(mo_df["y_h"].mean()),
            float(mo_df["y_d"].mean()),
            float(mo_df["y_a"].mean()),
        ],
    }

    Path("reports").mkdir(parents=True, exist_ok=True)
    res_df.to_csv("reports/moneyline_predictions.csv", index=False)
    with open("reports/moneyline_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open("reports/moneyline_model_state.json", "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)


if __name__ == "__main__":
    main()
