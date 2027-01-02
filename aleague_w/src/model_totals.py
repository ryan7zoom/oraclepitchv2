"""Walk-forward Total Goals betting model for A-League Women (Betfair Exchange).

Models the full-match total goal intensity lambda via a Poisson model across
O/U 1.5, 2.5, 3.5, and 4.5 markets:
    P(Total Goals > k + 0.5) = 1 - PoissonCDF(k; lambda)

Core methodology (zero lookahead leakage):
1. For each match, invert the market's O/U 1.5-4.5 implied probabilities to
   recover the market-implied total-goal intensity `lambda_mkt`.
2. Fit a strictly expanding-window (past-only) MLE multiplicative bias
   correction `delta` on settled historical matches:
       lambda_cal = lambda_mkt * exp(delta)
   with gentle Gaussian prior shrinkage toward 0 (no bias) to prevent overfitting
   on early seasons.
3. Also fit a strictly past-only time-decayed team attack/defense Poisson model
   (when historical scores exist) to predict `lambda_team` for comparison and
   optional ensembling.
4. Generate fair probabilities across every goal line (1.5, 2.5, 3.5, 4.5) and
   place simulated bets whenever executable Betfair Exchange EV > threshold,
   accounting for Betfair commission (default 5%, also tested at 2%).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

from src.data_loader import (
    build_all_totals_panel,
    build_totals_market_table,
    load_raw_betfair,
)

LINES = [1.5, 2.5, 3.5, 4.5]
MARKET_BY_LINE = {
    1.5: "OVER_UNDER_15",
    2.5: "OVER_UNDER_25",
    3.5: "OVER_UNDER_35",
    4.5: "OVER_UNDER_45",
}


def poisson_p_over(lam: float | np.ndarray, line: float | np.ndarray) -> float | np.ndarray:
    """Probability that total goals strictly exceed a half-goal line (e.g. 2.5)."""
    k = np.floor(line)
    return 1.0 - poisson.cdf(k, np.clip(lam, 1e-4, 20.0))


def invert_market_lambda(lines: np.ndarray, p_overs: np.ndarray) -> float:
    """Fit single Poisson intensity lambda_mkt minimizing MSE across O/U lines."""

    def loss(lam: float) -> float:
        preds = poisson_p_over(lam, lines)
        return float(np.mean((preds - p_overs) ** 2))

    res = minimize_scalar(loss, bounds=(0.5, 8.0), method="bounded")
    return float(res.x)


def fit_log_bias_mle(
    lam_mkt: np.ndarray,
    lines: np.ndarray,
    y_over: np.ndarray,
    prior_std: float = 0.15,
    weights: np.ndarray | None = None,
) -> float:
    """MAP-estimate multiplicative log-shift delta: lam_cal = lam_mkt * exp(delta).

    Uses binary cross-entropy across all settled (match, line) observations
    with a Gaussian prior N(0, prior_std^2) shrinking delta toward 0.
    """
    if weights is None:
        weights = np.ones_like(y_over, dtype=float)

    def neg_log_post(delta_arr: np.ndarray) -> float:
        delta = float(delta_arr[0])
        lam = lam_mkt * np.exp(delta)
        p = np.clip(poisson_p_over(lam, lines), 1e-6, 1.0 - 1e-6)
        nll = -np.sum(weights * (y_over * np.log(p) + (1.0 - y_over) * np.log(1.0 - p)))
        penalty = 0.5 * (delta / prior_std) ** 2
        return float(nll + penalty)

    res = minimize(neg_log_post, x0=np.array([0.0]), bounds=[(-0.6, 0.6)], method="L-BFGS-B")
    return float(res.x[0])


def fit_team_totals_ratings(
    hist_df: pd.DataFrame,
    ref_date: pd.Timestamp,
    half_life_days: float = 365.0,
    l2_reg: float = 2.0,
    venue_split: bool = False,
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """Fit time-decayed team total-goals propensity ratings via Poisson MLE.

    Uses only matches with valid `total_goals` strictly prior to `ref_date`.
    When `venue_split=True`, estimates separate home and away propensity vectors:
        log(lambda) = mu + r_home[home_team] + r_away[away_team]
    """
    sub = hist_df.dropna(subset=["total_goals"]).copy()
    if len(sub) < 40:
        return float(np.log(2.95)), {}, {}

    teams = sorted(set(sub["home_team"].dropna()) | set(sub["away_team"].dropna()))
    team_to_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)

    h_idx = sub["home_team"].map(team_to_idx).values
    a_idx = sub["away_team"].map(team_to_idx).values
    y = sub["total_goals"].astype(float).values

    days_ago = np.maximum((ref_date - sub["event_date"]).dt.total_seconds().values / 86400.0, 0.0)
    w = np.power(0.5, days_ago / half_life_days)
    if float(np.sum(w)) <= 0.0:
        return float(np.log(2.95)), {}, {}

    if not venue_split:
        def val_and_grad(params: np.ndarray):
            mu = params[0]
            r = params[1:]
            log_lam = np.clip(mu + r[h_idx] + r[a_idx], -2.0, 3.0)
            lam = np.exp(log_lam)
            diff = w * (lam - y)
            nll = float(np.sum(w * (lam - y * log_lam)) + 0.5 * l2_reg * np.sum(r ** 2))
            g = np.zeros_like(params)
            g[0] = np.sum(diff)
            np.add.at(g[1:], h_idx, diff)
            np.add.at(g[1:], a_idx, diff)
            g[1:] += l2_reg * r
            return nll, g

        x0 = np.zeros(1 + n_teams)
        x0[0] = np.log(max(np.average(y, weights=w), 0.5))
        res = minimize(val_and_grad, x0=x0, jac=True, method="L-BFGS-B")
        mu_hat = float(res.x[0])
        r_hat = res.x[1:] - np.mean(res.x[1:])
        ratings = {t: float(r_hat[i]) for t, i in team_to_idx.items()}
        return mu_hat, ratings, ratings

    def val_and_grad_venue(params: np.ndarray):
        mu = params[0]
        rh = params[1 : 1 + n_teams]
        ra = params[1 + n_teams :]
        log_lam = np.clip(mu + rh[h_idx] + ra[a_idx], -2.0, 3.0)
        lam = np.exp(log_lam)
        diff = w * (lam - y)
        nll = float(
            np.sum(w * (lam - y * log_lam))
            + 0.5 * l2_reg * (np.sum(rh ** 2) + np.sum(ra ** 2))
        )
        g = np.zeros_like(params)
        g[0] = np.sum(diff)
        np.add.at(g[1 : 1 + n_teams], h_idx, diff)
        np.add.at(g[1 + n_teams :], a_idx, diff)
        g[1 : 1 + n_teams] += l2_reg * rh
        g[1 + n_teams :] += l2_reg * ra
        return nll, g

    x0 = np.zeros(1 + 2 * n_teams)
    x0[0] = np.log(max(np.average(y, weights=w), 0.5))
    res = minimize(val_and_grad_venue, x0=x0, jac=True, method="L-BFGS-B")
    mu_hat = float(res.x[0])
    rh_hat = res.x[1 : 1 + n_teams] - np.mean(res.x[1 : 1 + n_teams])
    ra_hat = res.x[1 + n_teams :] - np.mean(res.x[1 + n_teams :])
    return (
        mu_hat,
        {t: float(rh_hat[i]) for t, i in team_to_idx.items()},
        {t: float(ra_hat[i]) for t, i in team_to_idx.items()},
    )


def build_event_lambda_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Collapse multi-line O/U panel into one row per match with lambda_mkt."""
    rows = []
    for eid, g in panel.groupby("event_id"):
        lines = g["line"].values.astype(float)
        p_overs = g["p_over_mkt"].values.astype(float)
        lam_mkt = invert_market_lambda(lines, p_overs)
        first = g.iloc[0]
        # Prefer any valid total_goals within the event
        tg_vals = g["total_goals"].dropna()
        tg = float(tg_vals.iloc[0]) if len(tg_vals) > 0 else np.nan
        rows.append(
            {
                "event_id": int(eid),
                "event_date": first["event_date"],
                "season": first["season"],
                "home_team": first["home_team"],
                "away_team": first["away_team"],
                "total_goals": tg,
                "lam_mkt": lam_mkt,
                "n_lines": len(lines),
            }
        )
    return pd.DataFrame(rows).sort_values(["event_date", "event_id"]).reset_index(drop=True)


def run_walk_forward_backtest(
    panel: pd.DataFrame,
    min_train_events: int = 100,
    ev_threshold: float = 0.02,
    commission: float = 0.05,
    prior_std: float = 0.15,
    half_life_days: float = 540.0,
    team_blend: float = 0.35,
    venue_split: bool = True,
    refit_every: int = 10,
) -> Tuple[pd.DataFrame, Dict]:
    """Run strictly chronological expanding-window walk-forward backtest."""
    events = build_event_lambda_table(panel)
    event_map = events.set_index("event_id")

    # Join lam_mkt back onto panel
    work = panel.copy()
    work["lam_mkt"] = work["event_id"].map(event_map["lam_mkt"])
    work = work.sort_values(["event_date", "event_id", "line"]).reset_index(drop=True)

    # Pre-split indices by event chronologically
    unique_eids = events["event_id"].values
    unique_dates = events["event_date"].values

    preds_rows = []
    cached_delta = 0.0
    cached_mu = float(np.log(2.85))
    cached_r_home: Dict[str, float] = {}
    cached_r_away: Dict[str, float] = {}
    last_fit_i = -999

    for i in range(min_train_events, len(events)):
        eid = unique_eids[i]
        cur_date = pd.Timestamp(unique_dates[i])

        # Strictly past settled events only (date strictly < cur_date so same-day games never leak)
        if i - last_fit_i >= refit_every:
            hist_panel = work[work["event_date"] < cur_date]
            if len(hist_panel) >= 100:
                days_ago = np.maximum(
                    (cur_date - hist_panel["event_date"]).dt.total_seconds().values / 86400.0,
                    0.0,
                )
                w = np.power(0.5, days_ago / half_life_days)
                cached_delta = fit_log_bias_mle(
                    lam_mkt=hist_panel["lam_mkt"].values,
                    lines=hist_panel["line"].values,
                    y_over=hist_panel["y_over"].values,
                    prior_std=prior_std,
                    weights=w,
                )
            if team_blend > 0.0:
                hist_ev = events[events["event_date"] < cur_date]
                cached_mu, cached_r_home, cached_r_away = fit_team_totals_ratings(
                    hist_ev,
                    ref_date=cur_date,
                    half_life_days=365.0,
                    venue_split=venue_split,
                )
            last_fit_i = i

        ev_row = events.iloc[i]
        lam_mkt = float(ev_row["lam_mkt"])
        lam_cal = lam_mkt * np.exp(cached_delta)

        if team_blend > 0.0 and cached_r_home:
            r_h = cached_r_home.get(ev_row["home_team"], 0.0)
            r_a = cached_r_away.get(ev_row["away_team"], 0.0)
            lam_team = float(np.exp(np.clip(cached_mu + r_h + r_a, 0.3, 2.0)))
            lam_final = (1.0 - team_blend) * lam_cal + team_blend * lam_team
        else:
            lam_team = np.nan
            lam_final = lam_cal

        cur_lines = work[work["event_id"] == eid]
        for _, r in cur_lines.iterrows():
            line = float(r["line"])
            y_over = int(r["y_over"])
            p_mkt = float(r["p_over_mkt"])
            p_mod = float(poisson_p_over(lam_final, line))
            p_pois_mkt = float(poisson_p_over(lam_mkt, line))

            ob = float(r["over_back"])
            ub = float(r["under_back"])

            ev_over = p_mod * (ob - 1.0) * (1.0 - commission) - (1.0 - p_mod)
            ev_under = (1.0 - p_mod) * (ub - 1.0) * (1.0 - commission) - p_mod

            bet_side = "PASS"
            bet_odds = np.nan
            bet_ev = 0.0
            pnl = 0.0
            won = np.nan

            if ev_under > ev_over and ev_under > ev_threshold:
                bet_side = "UNDER"
                bet_odds = ub
                bet_ev = ev_under
                won = 1 - y_over
                pnl = (ub - 1.0) * (1.0 - commission) if won == 1 else -1.0
            elif ev_over > ev_under and ev_over > ev_threshold:
                bet_side = "OVER"
                bet_odds = ob
                bet_ev = ev_over
                won = y_over
                pnl = (ob - 1.0) * (1.0 - commission) if won == 1 else -1.0

            preds_rows.append(
                {
                    "event_id": int(eid),
                    "event_date": cur_date,
                    "season": r["season"],
                    "home_team": r["home_team"],
                    "away_team": r["away_team"],
                    "market_type": r["market_type"],
                    "line": line,
                    "y_over": y_over,
                    "lam_mkt": lam_mkt,
                    "delta_hat": cached_delta,
                    "lam_team": lam_team,
                    "lam_final": lam_final,
                    "p_mkt": p_mkt,
                    "p_pois_mkt": p_pois_mkt,
                    "p_mod": p_mod,
                    "over_back": ob,
                    "under_back": ub,
                    "vol_snapshot": float(r["vol_snapshot"]),
                    "ev_over": ev_over,
                    "ev_under": ev_under,
                    "bet_side": bet_side,
                    "bet_odds": bet_odds,
                    "bet_ev": bet_ev,
                    "won": won,
                    "pnl": pnl,
                    "brier_mkt": (p_mkt - y_over) ** 2,
                    "brier_mod": (p_mod - y_over) ** 2,
                    "ll_mkt": -(
                        y_over * np.log(np.clip(p_mkt, 1e-6, 1 - 1e-6))
                        + (1 - y_over) * np.log(np.clip(1 - p_mkt, 1e-6, 1 - 1e-6))
                    ),
                    "ll_mod": -(
                        y_over * np.log(np.clip(p_mod, 1e-6, 1 - 1e-6))
                        + (1 - y_over) * np.log(np.clip(1 - p_mod, 1e-6, 1 - 1e-6))
                    ),
                }
            )

    res_df = pd.DataFrame(preds_rows)
    summary = summarize_results(res_df)
    return res_df, summary


def summarize_results(res_df: pd.DataFrame) -> Dict:
    """Compute overall and per-line out-of-sample accuracy & betting metrics."""
    bets = res_df[res_df["bet_side"] != "PASS"].copy()
    summary: Dict = {
        "total_eval_rows": int(len(res_df)),
        "brier_mkt": float(res_df["brier_mkt"].mean()),
        "brier_mod": float(res_df["brier_mod"].mean()),
        "ll_mkt": float(res_df["ll_mkt"].mean()),
        "ll_mod": float(res_df["ll_mod"].mean()),
        "avg_delta_hat": float(res_df["delta_hat"].mean()),
        "final_delta_hat": float(res_df["delta_hat"].iloc[-1]),
    }

    if len(bets) > 0:
        pnl = bets["pnl"].values
        cum = np.cumsum(pnl)
        peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
        max_dd = float(np.max(peak - cum))
        se = float(np.std(pnl, ddof=1) / np.sqrt(len(pnl))) if len(pnl) > 1 else np.nan
        t_stat = float(np.mean(pnl) / se) if se and se > 0 else np.nan
        summary["bets"] = {
            "n": int(len(bets)),
            "win_rate": float(bets["won"].mean()),
            "total_pnl_units": float(np.sum(pnl)),
            "roi_pct": float(np.mean(pnl) * 100.0),
            "t_stat": t_stat,
            "max_drawdown_units": max_dd,
            "avg_odds": float(bets["bet_odds"].mean()),
            "avg_ev_pct": float(bets["bet_ev"].mean() * 100.0),
        }
    else:
        summary["bets"] = {"n": 0}

    per_line = {}
    for line, g in res_df.groupby("line"):
        gb = g[g["bet_side"] != "PASS"]
        entry = {
            "n_matches": int(len(g)),
            "p_mkt_mean": float(g["p_mkt"].mean()),
            "p_mod_mean": float(g["p_mod"].mean()),
            "y_actual_mean": float(g["y_over"].mean()),
            "brier_mkt": float(g["brier_mkt"].mean()),
            "brier_mod": float(g["brier_mod"].mean()),
            "ll_mkt": float(g["ll_mkt"].mean()),
            "ll_mod": float(g["ll_mod"].mean()),
            "n_bets": int(len(gb)),
            "roi_pct": float(gb["pnl"].mean() * 100.0) if len(gb) > 0 else 0.0,
            "pnl_units": float(gb["pnl"].sum()) if len(gb) > 0 else 0.0,
        }
        if len(gb) > 1:
            se_l = float(gb["pnl"].std(ddof=1) / np.sqrt(len(gb)))
            entry["t_stat"] = float(gb["pnl"].mean() / se_l) if se_l > 0 else np.nan
        else:
            entry["t_stat"] = np.nan
        per_line[f"OU_{line}"] = entry
    summary["per_line"] = per_line
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="A-League Women Total Goals Model v3")
    parser.add_argument("--snapshot", default="30_MIN_PRIOR", choices=["60_MIN_PRIOR", "30_MIN_PRIOR", "1_MIN_PRIOR"])
    parser.add_argument("--devig", default="power", choices=["power", "mid"])
    parser.add_argument("--commission", type=float, default=0.05)
    parser.add_argument("--ev-threshold", type=float, default=0.02)
    parser.add_argument("--min-train", type=int, default=100)
    parser.add_argument("--team-blend", type=float, default=0.35)
    parser.add_argument("--no-venue-split", action="store_true", help="Use symmetric team totals ratings instead of venue-split")
    args = parser.parse_args()
    venue_split = not args.no_venue_split

    raw = load_raw_betfair("data/raw")
    panel = build_all_totals_panel(raw, snapshot=args.snapshot, devig=args.devig)

    print(f"Loaded {len(panel):,} market rows across {panel['event_id'].nunique()} matches ({args.snapshot}, devig={args.devig}).")
    print(f"Commission: {args.commission*100:.1f}% | EV threshold: {args.ev_threshold*100:.1f}% | Team blend: {args.team_blend:.2f} | Venue-split: {venue_split}\n")

    # Save clean processed panel for reproducibility
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)
    panel.to_csv("data/processed/totals_panel.csv", index=False)

    res_df, summary = run_walk_forward_backtest(
        panel=panel,
        min_train_events=args.min_train,
        ev_threshold=args.ev_threshold,
        commission=args.commission,
        team_blend=args.team_blend,
        venue_split=venue_split,
    )

    # Fit latest state on all settled data for upcoming-match predictions
    events = build_event_lambda_table(panel)
    latest_date = pd.Timestamp(events["event_date"].max()) + pd.Timedelta(days=1)
    work_state = panel.copy()
    work_state["lam_mkt"] = work_state["event_id"].map(events.set_index("event_id")["lam_mkt"])
    da_all = np.maximum((latest_date - work_state["event_date"]).dt.total_seconds().values / 86400.0, 0.0)
    w_all = np.power(0.5, da_all / 540.0)
    latest_delta = fit_log_bias_mle(
        lam_mkt=work_state["lam_mkt"].values,
        lines=work_state["line"].values,
        y_over=work_state["y_over"].values,
        prior_std=0.15,
        weights=w_all,
    )
    latest_mu, latest_rh, latest_ra = fit_team_totals_ratings(
        events,
        ref_date=latest_date,
        half_life_days=365.0,
        venue_split=venue_split,
    )
    state = {
        "as_of_date": events["event_date"].max().strftime("%Y-%m-%d"),
        "snapshot": args.snapshot,
        "devig": args.devig,
        "venue_split": venue_split,
        "team_blend": args.team_blend,
        "commission": args.commission,
        "ev_threshold": args.ev_threshold,
        "delta_hat": latest_delta,
        "mu": latest_mu,
        "r_home": latest_rh,
        "r_away": latest_ra,
    }
    with open("reports/totals_model_state.json", "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)

    print("=== WALK-FORWARD OUT-OF-SAMPLE SCORING ACCURACY ===")
    print(f"  Evaluated (match x line) obs: {summary['total_eval_rows']}")
    print(f"  Market Brier: {summary['brier_mkt']:.5f} -> Model Brier: {summary['brier_mod']:.5f} ({summary['brier_mod']-summary['brier_mkt']:+.5f})")
    print(f"  Market LogLoss: {summary['ll_mkt']:.5f} -> Model LogLoss: {summary['ll_mod']:.5f} ({summary['ll_mod']-summary['ll_mkt']:+.5f})")
    print(f"  Avg estimated log-bias delta: {summary['avg_delta_hat']:+.4f} (latest: {summary['final_delta_hat']:+.4f}, i.e. {(np.exp(summary['final_delta_hat'])-1)*100:+.1f}% goal intensity)")

    b = summary["bets"]
    print("\n=== ALL LINES COMBINED (OUT-OF-SAMPLE, FLAT 1-UNIT STAKES) ===")
    if b["n"] > 0:
        print(f"  Bets: {b['n']} | Win rate: {b['win_rate']*100:.1f}% | Avg odds: {b['avg_odds']:.3f}")
        print(f"  Total PnL: {b['total_pnl_units']:+.2f}u | ROI: {b['roi_pct']:+.2f}% | t-stat: {b['t_stat']:+.2f} | Max DD: {b['max_drawdown_units']:.2f}u")

    print("\n=== BREAKDOWN BY GOAL LINE (OUT-OF-SAMPLE) ===")
    print(f"{'Line':<8} | {'n':>4} {'P_mkt':>6} {'P_mod':>6} {'Actual':>6} | {'dBrier':>8} {'dLL':>8} | {'Bets':>4} {'PnL':>7} {'ROI%':>7} {'t':>5}")
    for k, v in summary["per_line"].items():
        t_str = f"{v['t_stat']:+5.2f}" if np.isfinite(v["t_stat"]) else "  n/a"
        print(
            f"{k:<8} | {v['n_matches']:>4} {v['p_mkt_mean']:>6.3f} {v['p_mod_mean']:>6.3f} {v['y_actual_mean']:>6.3f} | "
            f"{v['brier_mod']-v['brier_mkt']:+8.5f} {v['ll_mod']-v['ll_mkt']:+8.5f} | "
            f"{v['n_bets']:>4} {v['pnl_units']:+7.2f} {v['roi_pct']:+6.2f}% {t_str}"
        )

    print("\n=== O/U 2.5 OUT-OF-SAMPLE BY SEASON ===")
    ou25 = res_df[(res_df["line"] == 2.5) & (res_df["bet_side"] != "PASS")]
    if not ou25.empty:
        print(
            ou25.groupby("season")
            .agg(
                bets=("pnl", "count"),
                wins=("won", "sum"),
                avg_odds=("bet_odds", "mean"),
                pnl=("pnl", "sum"),
                roi_pct=("pnl", lambda s: s.mean() * 100.0),
            )
            .round(3)
            .to_string()
        )

    print("\n=== ALL LINES OUT-OF-SAMPLE BY SEASON ===")
    all_bets = res_df[res_df["bet_side"] != "PASS"]
    if not all_bets.empty:
        print(
            all_bets.groupby("season")
            .agg(
                bets=("pnl", "count"),
                wins=("won", "sum"),
                pnl=("pnl", "sum"),
                roi_pct=("pnl", lambda s: s.mean() * 100.0),
            )
            .round(3)
            .to_string()
        )

    res_df.to_csv("reports/walk_forward_predictions.csv", index=False)
    with open("reports/walk_forward_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
