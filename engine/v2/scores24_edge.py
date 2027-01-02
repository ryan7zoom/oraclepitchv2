"""
engine/v2/scores24_edge.py

Normalized trend/odds layer and statistical edge engine over every market
published by scores24.live (``data/scores24/trends_latest.json``).

Probability sources (strictly walk-forward, NEVER implied_probability):
  * goals_ft       Dixon-Coles MLE (engine.v2.dc_mle + engine.v2.goals.GoalModel)
                   Covers: one_x_two, double_chance, handicap1/2, both_to_score,
                   total_over/under, total_t1/t2_over/under, correct_score.
  * goals_ht1/ht2  GoalModel lambdas split by league second-half share
                   (engine.v2.halves.league_share) into bivariate Poisson grids.
                   Covers: one_x_two_half1/2, total_*_half1/2, total_t1/t2_*_half1/2.
  * sot            Opponent-adjusted NB MLE with shots-ratio blend & goal-gap
                   adjustment (engine.v2.shots_model + count_model alpha_total).
  * corners        Opponent-adjusted NB MLE (engine.v2.count_model, co_h/co_a).
                   Separate alpha_team and alpha_total capture -0.21 corr.
  * yellow_cards   Opponent-adjusted NB MLE (engine.v2.count_model, yc_h/yc_a).
                   Separate alpha_team and alpha_total capture +0.18 corr.
  * offsides       Opponent-adjusted NB MLE (engine.v2.count_model, of_h/of_a).
  * fouls          HONESTLY UNMODELED: data/matches/*.csv has no fouls column.
                   Marked status="unmodeled", model_prob=None, edge=None.

Odds provenance caveat:
  ``odds`` in data/scores24/trends_latest.json are S24 decimal odds
  (bookmaker="S24"). Rendered scores24 cards can show a different
  bookmaker-specific price (e.g. Bovada / Thunderpick). Every output row flags
  this provenance explicitly and exposes ``min_book_odds`` = minimum decimal
  price needed at your actual bookmaker to preserve a +2% probability edge.

Usage:
  python -m engine.v2.scores24_edge
  python -m engine.v2.scores24_edge --backtest-only
  python -m engine.v2.scores24_edge --in data/scores24/trends_latest.json \
      --out data/scores24/edge_latest.json --bt-out data/scores24/edge_backtest.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from engine.data.teams import TeamResolver
from engine.v2 import count_model, halves, shots_model
from engine.v2.features import LEAGUES, TeamBook
from engine.v2.goals import GoalModel, GoalPrediction, dc_grid

DEFAULT_IN = "data/scores24/trends_latest.json"
DEFAULT_OUT = "data/scores24/edge_latest.json"
DEFAULT_BT = "data/scores24/edge_backtest.json"

ODDS_PROVENANCE = "scores24_json_s24_decimal"
ODDS_CAVEAT = (
    "Prices are S24 JSON decimal odds, not a specific bookmaker quote. "
    "Rendered scores24 cards may show different prices (e.g. Bovada/Thunderpick). "
    "Always confirm your bookmaker meets or beats min_book_odds before staking."
)

# Edge qualification defaults (conservative to buffer S24 vs bookmaker drift)
DEFAULT_MIN_EDGE = 0.03       # model_prob - implied_prob >= +3.0%
DEFAULT_MIN_EV = 0.05         # model_prob * odds - 1 >= +5.0%
DEFAULT_MIN_ODDS = 1.15
DEFAULT_MAX_ODDS = 10.0
BOOK_PRICE_BUFFER = 0.02      # probability cushion for min_book_odds

MARKET_FAMILY_LABELS = {
    "goals_ft": "Goals (FT)",
    "goals_ht1": "Goals (1H)",
    "goals_ht2": "Goals (2H)",
    "sot": "Shots on Target",
    "corners": "Corners",
    "yellow_cards": "Yellow Cards",
    "offsides": "Offsides",
    "fouls": "Fouls",
    "other": "Other",
}

MODEL_SOURCES = {
    "goals_ft": "dixon_coles_mle",
    "goals_ht1": "dixon_coles_half_split",
    "goals_ht2": "dixon_coles_half_split",
    "sot": "nb_mle_sot_blended",
    "corners": "nb_mle_corners",
    "yellow_cards": "nb_mle_yellow_cards",
    "offsides": "nb_mle_offsides",
    "fouls": None,
}

_STAT_PREFIX_TO_FAMILY = {
    "total": "goals",
    "corners_total": "corners",
    "yellow_cards_total": "yellow_cards",
    "shots_on_target_total": "sot",
    "offsides_total": "offsides",
    "fouls_total": "fouls",
}


def parse_line(raw: Any) -> Optional[float]:
    """Parse a scores24 line like '2_5', '-1_5', 0.5, or 2 into float."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip().replace(",", ".")
    if re.fullmatch(r"-?\d+_\d+", text):
        text = text.replace("_", ".")
    try:
        return float(text)
    except ValueError:
        return None


def parse_correct_score(raw: Any) -> Optional[Tuple[int, int]]:
    if raw is None:
        return None
    m = re.fullmatch(r"\s*(\d+)\s*[:\-]\s*(\d+)\s*", str(raw))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def normalize_prediction(prediction_type: List[Any]) -> Dict[str, Any]:
    """Normalize a scores24 prediction_type array into structured fields."""
    if not prediction_type:
        return {
            "market_family": "other",
            "selection_type": "unknown",
            "scope": "match",
            "period": "ft",
            "direction": None,
            "line": None,
            "outcome": None,
            "raw_base": "",
            "raw_sel": None,
        }

    base = str(prediction_type[0]).strip().lower()
    raw_sel = prediction_type[1] if len(prediction_type) > 1 else None
    raw_base = base

    period = "ft"
    if base.endswith("_half1"):
        period = "ht1"
        base = base[: -len("_half1")]
    elif base.endswith("_half2"):
        period = "ht2"
        base = base[: -len("_half2")]

    goals_family = f"goals_{period}"

    if base == "one_x_two":
        return {
            "market_family": goals_family,
            "selection_type": "one_x_two",
            "scope": "match",
            "period": period,
            "direction": None,
            "line": None,
            "outcome": str(raw_sel).lower() if raw_sel is not None else None,
            "raw_base": raw_base,
            "raw_sel": raw_sel,
        }

    if base == "double_chance":
        return {
            "market_family": goals_family,
            "selection_type": "double_chance",
            "scope": "match",
            "period": period,
            "direction": None,
            "line": None,
            "outcome": str(raw_sel).lower() if raw_sel is not None else None,
            "raw_base": raw_base,
            "raw_sel": raw_sel,
        }

    if base == "both_to_score":
        return {
            "market_family": goals_family,
            "selection_type": "both_to_score",
            "scope": "match",
            "period": period,
            "direction": None,
            "line": None,
            "outcome": str(raw_sel).lower() if raw_sel is not None else None,
            "raw_base": raw_base,
            "raw_sel": raw_sel,
        }

    if base == "correct_score":
        return {
            "market_family": goals_family,
            "selection_type": "correct_score",
            "scope": "match",
            "period": period,
            "direction": None,
            "line": None,
            "outcome": str(raw_sel).strip() if raw_sel is not None else None,
            "raw_base": raw_base,
            "raw_sel": raw_sel,
        }

    hm = re.fullmatch(r"handicap([12])", base)
    if hm:
        return {
            "market_family": goals_family,
            "selection_type": "handicap",
            "scope": f"team{hm.group(1)}",
            "period": period,
            "direction": None,
            "line": parse_line(raw_sel),
            "outcome": None,
            "raw_base": raw_base,
            "raw_sel": raw_sel,
        }

    tm = re.fullmatch(r"(.+?)_(t[12])_(over|under)", base)
    if tm:
        prefix, team_tag, direction = tm.group(1), tm.group(2), tm.group(3)
        fam = _STAT_PREFIX_TO_FAMILY.get(prefix, "other")
        if fam == "goals":
            fam = goals_family
        return {
            "market_family": fam,
            "selection_type": f"team_total_{direction}",
            "scope": "team1" if team_tag == "t1" else "team2",
            "period": period,
            "direction": direction,
            "line": parse_line(raw_sel),
            "outcome": None,
            "raw_base": raw_base,
            "raw_sel": raw_sel,
        }

    mm = re.fullmatch(r"(.+?)_(over|under)", base)
    if mm:
        prefix, direction = mm.group(1), mm.group(2)
        fam = _STAT_PREFIX_TO_FAMILY.get(prefix, "other")
        if fam == "goals":
            fam = goals_family
        return {
            "market_family": fam,
            "selection_type": f"total_{direction}",
            "scope": "match",
            "period": period,
            "direction": direction,
            "line": parse_line(raw_sel),
            "outcome": None,
            "raw_base": raw_base,
            "raw_sel": raw_sel,
        }

    return {
        "market_family": "other",
        "selection_type": "unknown",
        "scope": "match",
        "period": period,
        "direction": None,
        "line": parse_line(raw_sel),
        "outcome": str(raw_sel).lower() if raw_sel is not None else None,
        "raw_base": raw_base,
        "raw_sel": raw_sel,
    }


def _grid_prob(grid: np.ndarray, norm: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
    """Compute probability from a bivariate score grid for goals markets."""
    sel = norm["selection_type"]
    outcome = norm["outcome"]
    line = norm["line"]
    scope = norm["scope"]
    n = grid.shape[0]

    if sel == "one_x_two":
        h = float(np.tril(grid, -1).sum())
        d = float(np.trace(grid))
        a = float(np.triu(grid, 1).sum())
        mapping = {"w1": h, "1": h, "x": d, "d": d, "w2": a, "2": a}
        p = mapping.get(outcome or "")
        return (p, None) if p is not None else (None, f"unknown_outcome:{outcome}")

    if sel == "double_chance":
        h = float(np.tril(grid, -1).sum())
        d = float(np.trace(grid))
        a = float(np.triu(grid, 1).sum())
        mapping = {
            "x1": h + d, "1x": h + d,
            "x2": a + d, "2x": a + d,
            "w12": h + a, "12": h + a,
        }
        p = mapping.get(outcome or "")
        return (p, None) if p is not None else (None, f"unknown_outcome:{outcome}")

    if sel == "both_to_score":
        p_yes = float(1.0 - grid[0, :].sum() - grid[:, 0].sum() + grid[0, 0])
        p_yes = max(0.0, min(1.0, p_yes))
        if outcome in ("yes", "y"):
            return p_yes, None
        if outcome in ("no", "n"):
            return 1.0 - p_yes, None
        return None, f"unknown_outcome:{outcome}"

    if sel == "correct_score":
        cs = parse_correct_score(norm["raw_sel"])
        if cs is None:
            return None, f"bad_score:{norm['raw_sel']}"
        i, j = cs
        if 0 <= i < n and 0 <= j < n:
            return float(grid[i, j]), None
        return 0.0, None

    if sel == "handicap":
        if line is None:
            return None, "missing_line"
        is_home = scope == "team1"
        win = push = 0.0
        for i in range(n):
            for j in range(n):
                margin = (i - j) if is_home else (j - i)
                adj = margin + line
                if adj > 1e-9:
                    win += float(grid[i, j])
                elif abs(adj) <= 1e-9:
                    push += float(grid[i, j])
        return float(win + 0.5 * push), None

    if sel in ("total_over", "total_under"):
        if line is None:
            return None, "missing_line"
        is_int = abs(line - round(line)) < 1e-9
        over = push = 0.0
        for i in range(n):
            for j in range(n):
                tot = i + j
                if is_int and tot == int(round(line)):
                    push += float(grid[i, j])
                elif tot > line:
                    over += float(grid[i, j])
        p_over = over + 0.5 * push
        return (p_over if sel == "total_over" else 1.0 - p_over), None

    if sel in ("team_total_over", "team_total_under"):
        if line is None:
            return None, "missing_line"
        is_home = scope == "team1"
        is_int = abs(line - round(line)) < 1e-9
        over = push = 0.0
        for i in range(n):
            for j in range(n):
                val = i if is_home else j
                if is_int and val == int(round(line)):
                    push += float(grid[i, j])
                elif val > line:
                    over += float(grid[i, j])
        p_over = over + 0.5 * push
        return (p_over if sel == "team_total_over" else 1.0 - p_over), None

    return None, f"unsupported_goals_selection:{sel}"


def _grid_probs_wpl(
    grid: np.ndarray, norm: Dict[str, Any]
) -> Tuple[Optional[float], float, Optional[float], Optional[str]]:
    """Return (p_win, p_push, p_loss, reason) for a bivariate goals grid."""
    sel = norm["selection_type"]
    line = norm["line"]
    scope = norm["scope"]
    n = grid.shape[0]

    if sel == "handicap":
        if line is None:
            return None, 0.0, None, "missing_line"
        is_home = scope == "team1"
        win = push = loss = 0.0
        for i in range(n):
            for j in range(n):
                margin = (i - j) if is_home else (j - i)
                adj = margin + line
                if adj > 1e-9:
                    win += float(grid[i, j])
                elif abs(adj) <= 1e-9:
                    push += float(grid[i, j])
                else:
                    loss += float(grid[i, j])
        return win, push, loss, None

    if sel in ("total_over", "total_under", "team_total_over", "team_total_under"):
        if line is None:
            return None, 0.0, None, "missing_line"
        is_team = sel.startswith("team_")
        is_over = sel.endswith("_over")
        is_home = scope == "team1"
        is_int = abs(line - round(line)) < 1e-9
        over = push = under = 0.0
        for i in range(n):
            for j in range(n):
                val = (i if is_home else j) if is_team else (i + j)
                if is_int and val == int(round(line)):
                    push += float(grid[i, j])
                elif val > line:
                    over += float(grid[i, j])
                else:
                    under += float(grid[i, j])
        if is_over:
            return over, push, under, None
        return under, push, over, None

    p, reason = _grid_prob(grid, norm)
    if p is None:
        return None, 0.0, None, reason
    return p, 0.0, 1.0 - p, None


class _FixtureModels:
    """Lazy per-league fitted models strictly before ``as_of``."""

    def __init__(self, book: TeamBook, as_of: date):
        self.book = book
        self.as_of = as_of
        self.goal_model = GoalModel(book, as_of=as_of)
        self._half_share: Dict[str, float] = {}
        self._resolvers: Dict[str, TeamResolver] = {}
        self._shots: Dict[str, shots_model.ShotModelFit] = {}
        self._sot: Dict[str, shots_model.ShotModelFit] = {}
        self._counts: Dict[Tuple[str, str], count_model.CountModelFit] = {}

    def resolve(self, league: str, name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        if league not in self._resolvers:
            self._resolvers[league] = TeamResolver(league, self.book.teams(league))
        return self._resolvers[league].resolve(name)

    def half_share(self, league: str) -> float:
        if league not in self._half_share:
            self._half_share[league] = halves.league_share(self.book, league, self.as_of)
        return self._half_share[league]

    def count_fit(self, league: str, stat: str) -> count_model.CountModelFit:
        key = (league, stat)
        if key not in self._counts:
            self._counts[key] = count_model.fit(
                self.book.raw.get(league, []), league, stat, self.as_of
            )
        return self._counts[key]

    def sot_expected(self, league: str, home: str, away: str) -> Tuple[float, float, count_model.CountModelFit]:
        if league not in self._shots:
            clean_sh = [
                m for m in self.book.raw.get(league, [])
                if not (m.sh_h == 0 and m.sh_a == 0)
            ]
            self._shots[league] = shots_model.fit(clean_sh, league, "shots", self.as_of)
        if league not in self._sot:
            clean_sot = [
                m for m in self.book.raw.get(league, [])
                if not (m.sot_h == 0 and m.sot_a == 0)
            ]
            self._sot[league] = shots_model.fit(clean_sot, league, "sot", self.as_of)
        fs = self._shots[league]
        f = self._sot[league]
        sh_h, sh_a = fs.expected(home, away)
        mh, ma = f.expected(home, away)
        w_sh = shots_model.SOT_SHOTS_BLEND_W
        r_h = float(np.exp((f.mu + f.hfa) - (fs.mu + fs.hfa)))
        r_a = float(np.exp(f.mu - fs.mu))
        mh = float((mh ** (1.0 - w_sh)) * ((sh_h * r_h) ** w_sh))
        ma = float((ma ** (1.0 - w_sh)) * ((sh_a * r_a) ** w_sh))
        gp = self.goal_model.predict(league, home, away)
        gap = gp.lam_h - gp.lam_a
        mh *= float(np.exp(shots_model.SOT_GOAL_GAP_B * gap))
        ma *= float(np.exp(-shots_model.SOT_GOAL_GAP_B * gap))
        cf = self.count_fit(league, "sot")
        return mh, ma, cf

    def goals_preds(self, league: str, home: str, away: str) -> Tuple[GoalPrediction, np.ndarray, np.ndarray]:
        gp = self.goal_model.predict(league, home, away)
        s2 = self.half_share(league)
        h2, a2 = gp.lam_h * s2, gp.lam_a * s2
        h1, a1 = max(0.05, gp.lam_h - h2), max(0.05, gp.lam_a - a2)
        g1 = dc_grid(h1, a1, rho=0.0, max_goals=8)
        g2 = dc_grid(max(0.05, h2), max(0.05, a2), rho=0.0, max_goals=8)
        return gp, g1, g2


def _min_book_odds(prob: float, cushion: float = BOOK_PRICE_BUFFER) -> Optional[float]:
    target_p = prob - cushion
    if target_p <= 1e-6:
        return None
    return round(math.ceil((1.0 / target_p) * 100.0) / 100.0, 2)


def _evaluate_row(
    row: Dict[str, Any],
    fixture: Dict[str, Any],
    league: str,
    home_canon: str,
    away_canon: str,
    models: _FixtureModels,
    *,
    min_edge: float = DEFAULT_MIN_EDGE,
    min_ev: float = DEFAULT_MIN_EV,
    min_odds: float = DEFAULT_MIN_ODDS,
    max_odds: float = DEFAULT_MAX_ODDS,
) -> Dict[str, Any]:
    pred_type = list(row.get("prediction_type") or [])
    norm = normalize_prediction(pred_type)
    fam = norm["market_family"]
    sel = norm["selection_type"]
    scope = norm["scope"]
    line = norm["line"]

    raw_odds = row.get("odds")
    odds: Optional[float]
    try:
        odds = float(raw_odds) if raw_odds is not None and float(raw_odds) > 0 else None
    except (TypeError, ValueError):
        odds = None
    implied = round(1.0 / odds, 6) if odds else None

    prob: Optional[float] = None
    p_win: Optional[float] = None
    p_push: float = 0.0
    p_loss: Optional[float] = None
    reason: Optional[str] = None
    expected_val: Optional[float] = None
    model_source = MODEL_SOURCES.get(fam)

    if fam == "fouls":
        reason = "no_historical_data"
    elif fam == "other":
        reason = "unsupported_market"
    elif fam in ("goals_ft", "goals_ht1", "goals_ht2"):
        gp, g1, g2 = models.goals_preds(league, home_canon, away_canon)
        grid = gp.grid if fam == "goals_ft" else (g1 if fam == "goals_ht1" else g2)
        p_win, p_push, p_loss, reason = _grid_probs_wpl(grid, norm)
        if p_win is not None:
            prob = p_win + 0.5 * p_push
        if fam == "goals_ft":
            if scope == "team1":
                expected_val = round(gp.lam_h, 2)
            elif scope == "team2":
                expected_val = round(gp.lam_a, 2)
            else:
                expected_val = round(gp.lam_h + gp.lam_a, 2)
        else:
            s2 = models.half_share(league)
            mult = (1.0 - s2) if fam == "goals_ht1" else s2
            if scope == "team1":
                expected_val = round(gp.lam_h * mult, 2)
            elif scope == "team2":
                expected_val = round(gp.lam_a * mult, 2)
            else:
                expected_val = round((gp.lam_h + gp.lam_a) * mult, 2)
    elif fam in ("sot", "corners", "yellow_cards", "offsides"):
        if line is None:
            reason = "missing_line"
        else:
            if fam == "sot":
                mu_h, mu_a, cf = models.sot_expected(league, home_canon, away_canon)
            else:
                cf = models.count_fit(league, fam)
                mu_h, mu_a = cf.expected(home_canon, away_canon)
            is_total = scope == "match"
            mu = (mu_h + mu_a) if is_total else (mu_h if scope == "team1" else mu_a)
            expected_val = round(mu, 2)
            if sel.endswith("_over"):
                prob = cf.p_over(mu, line, total=is_total)
            elif sel.endswith("_under"):
                prob = cf.p_under(mu, line, total=is_total)
            else:
                reason = f"unsupported_count_selection:{sel}"

    if prob is not None:
        prob = max(0.0001, min(0.9999, float(prob)))

    has_push = p_push > 1e-9 and p_win is not None and p_loss is not None
    p_eff = (p_win / (p_win + p_loss)) if (has_push and (p_win + p_loss) > 1e-9) else prob

    status: str
    edge: Optional[float] = None
    ev: Optional[float] = None
    fair_odds: Optional[float] = None
    min_book: Optional[float] = None
    qualified = False
    trend_type = row.get("trend_type")

    if prob is None:
        status = "unmodeled"
    elif odds is None:
        status = "no_odds"
        fair_odds = round((1.0 + p_loss / p_win), 2) if (has_push and p_win > 1e-9) else round(1.0 / prob, 2)
        min_book = _min_book_odds(p_eff)
    else:
        status = "priced"
        fair_odds = round((1.0 + p_loss / p_win), 2) if (has_push and p_win > 1e-9) else round(1.0 / prob, 2)
        edge = round(p_eff - (1.0 / odds), 4)
        ev = round(p_win * (odds - 1.0) - p_loss, 4) if has_push else round(prob * odds - 1.0, 4)
        min_book = _min_book_odds(p_eff)
        qualified = bool(
            min_odds <= odds <= max_odds
            and edge >= min_edge
            and ev >= min_ev
            and trend_type != "conflict"
        )

    return {
        "league": league,
        "league_name": fixture.get("league_name"),
        "date_china": fixture.get("date_china"),
        "kickoff_china_hhmm": fixture.get("kickoff_china_hhmm"),
        "kickoff_utc": fixture.get("kickoff_utc"),
        "home": fixture.get("home"),
        "away": fixture.get("away"),
        "home_canon": home_canon,
        "away_canon": away_canon,
        "match_slug": fixture.get("scores24_slug"),
        "trend_id": row.get("trend_id"),
        "trend_type": trend_type,
        "group": row.get("group"),
        "prediction_code": row.get("prediction_code"),
        "prediction_label": row.get("prediction_label"),
        "market_family": fam,
        "market_family_label": MARKET_FAMILY_LABELS.get(fam, fam),
        "selection_type": sel,
        "scope": scope,
        "period": norm["period"],
        "line": line,
        "outcome": norm["outcome"],
        "status": status,
        "unmodeled_reason": reason,
        "model_source": model_source,
        "expected": expected_val,
        "model_prob": round(prob, 4) if prob is not None else None,
        "fair_odds": fair_odds,
        "odds": round(odds, 3) if odds is not None else None,
        "implied_prob": implied,
        "bookmaker": row.get("bookmaker") or "S24",
        "odds_provenance": ODDS_PROVENANCE,
        "edge": edge,
        "ev": ev,
        "min_book_odds": min_book,
        "model_risk": "high_disagreement" if (edge is not None and edge > 0.20) else ("normal" if edge is not None else None),
        "edge_qualified": qualified,
        "fact_titles": list(row.get("fact_titles") or []),
        "facts": list(row.get("facts") or []),
        "fetched_at": row.get("fetched_at"),
    }


def evaluate_snapshot(
    snapshot: Dict[str, Any],
    data_dir: str = "data/matches",
    *,
    as_of: Optional[date] = None,
    min_edge: float = DEFAULT_MIN_EDGE,
    min_ev: float = DEFAULT_MIN_EV,
    min_odds: float = DEFAULT_MIN_ODDS,
    max_odds: float = DEFAULT_MAX_ODDS,
) -> Dict[str, Any]:
    """Normalize and score every trend row in a scores24 snapshot."""
    book = TeamBook.from_dir(data_dir)
    if as_of is None:
        gen = snapshot.get("generated_at_utc") or ""
        try:
            as_of = datetime.fromisoformat(gen.replace("Z", "+00:00")).date()
        except ValueError:
            as_of = date.today()
    models = _FixtureModels(book, as_of)

    evaluated_rows: List[Dict[str, Any]] = []
    unresolved_teams: List[Dict[str, str]] = []
    for fx in snapshot.get("fixtures") or []:
        lg = fx.get("league") or ""
        hc = models.resolve(lg, fx.get("home")) or (fx.get("home") or "")
        ac = models.resolve(lg, fx.get("away")) or (fx.get("away") or "")
        known = book.teams(lg)
        for raw, can, side in ((fx.get("home"), hc, "home"), (fx.get("away"), ac, "away")):
            if can not in known:
                unresolved_teams.append({"league": lg, "side": side, "raw": str(raw), "resolved": str(can)})
        if hc and ac and hc == ac:
            unresolved_teams.append({
                "league": lg,
                "side": "both",
                "raw": f"{fx.get('home')} vs {fx.get('away')}",
                "resolved": f"{hc} == {ac}",
            })
        for row in fx.get("trends") or []:
            evaluated_rows.append(
                _evaluate_row(
                    row,
                    fx,
                    lg,
                    hc,
                    ac,
                    models,
                    min_edge=min_edge,
                    min_ev=min_ev,
                    min_odds=min_odds,
                    max_odds=max_odds,
                )
            )

    qualified = [r for r in evaluated_rows if r["edge_qualified"]]
    qualified.sort(key=lambda r: (-(r["ev"] or 0.0), -(r["edge"] or 0.0), r["date_china"] or "", r["kickoff_china_hhmm"] or ""))

    status_counts = Counter(r["status"] for r in evaluated_rows)
    fam_summary: Dict[str, Dict[str, int]] = {}
    for r in evaluated_rows:
        f = r["market_family"]
        bucket = fam_summary.setdefault(
            f, {"total": 0, "priced": 0, "no_odds": 0, "unmodeled": 0, "qualified": 0}
        )
        bucket["total"] += 1
        bucket[r["status"]] += 1
        if r["edge_qualified"]:
            bucket["qualified"] += 1

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "source_snapshot_generated_at_utc": snapshot.get("generated_at_utc"),
        "window_start_china": snapshot.get("window_start_china"),
        "window_end_china": snapshot.get("window_end_china"),
        "as_of": as_of.isoformat(),
        "odds_provenance": ODDS_PROVENANCE,
        "odds_caveat": ODDS_CAVEAT,
        "thresholds": {
            "min_edge": min_edge,
            "min_ev": min_ev,
            "min_odds": min_odds,
            "max_odds": max_odds,
            "book_price_buffer": BOOK_PRICE_BUFFER,
            "exclude_conflicts": True,
        },
        "counts": {
            "fixtures": len(snapshot.get("fixtures") or []),
            "trends_total": len(evaluated_rows),
            "priced": status_counts.get("priced", 0),
            "no_odds": status_counts.get("no_odds", 0),
            "unmodeled": status_counts.get("unmodeled", 0),
            "edge_qualified": len(qualified),
            "by_family": fam_summary,
            "unresolved_teams": len(unresolved_teams),
        },
        "unresolved_teams": unresolved_teams,
        "qualified_picks": qualified,
        "rows": evaluated_rows,
    }


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def backtest(data_dir: str = "data/matches", from_season: int = 2025) -> Dict[str, Any]:
    """Walk-forward backtest across all modeled scores24 market families."""
    book = TeamBook.from_dir(data_dir)
    leagues = [lg for lg in LEAGUES if lg != "saudi"]
    summary: Dict[str, List[Dict[str, Any]]] = {}

    # 1. Count markets: corners, yellow_cards, offsides
    stat_specs = [
        ("corners", "co_h", "co_a", (3.5, 4.5, 5.5), (8.5, 9.5, 10.5)),
        ("yellow_cards", "yc_h", "yc_a", (1.5, 2.5), (3.5, 4.5)),
        ("offsides", "of_h", "of_a", (1.5, 2.5), (3.5, 4.5)),
    ]
    for stat, fh, fa, team_lines, tot_lines in stat_specs:
        team_data = {ln: ([], []) for ln in team_lines}
        tot_data = {ln: ([], []) for ln in tot_lines}
        alphas_t, alphas_tot, corrs = [], [], []
        for lg in leagues:
            ms = book.raw[lg]
            cache: Dict[Tuple[int, int], count_model.CountModelFit] = {}
            for m in ms:
                if m.season < from_season or not m.finished:
                    continue
                vh, va = getattr(m, fh), getattr(m, fa)
                if vh is None or va is None:
                    continue
                key = (m.date.year, m.date.isocalendar()[1])
                if key not in cache:
                    cache[key] = count_model.fit(ms, lg, stat, m.date)
                cf = cache[key]
                eh, ea = cf.expected(m.home, m.away)
                alphas_t.append(cf.alpha_team)
                alphas_tot.append(cf.alpha_total)
                corrs.append(cf.corr)
                for ln in team_lines:
                    team_data[ln][0].extend([cf.p_over(eh, ln, total=False), cf.p_over(ea, ln, total=False)])
                    team_data[ln][1].extend([1.0 if vh > ln else 0.0, 1.0 if va > ln else 0.0])
                for ln in tot_lines:
                    tot_data[ln][0].append(cf.p_over(eh + ea, ln, total=True))
                    tot_data[ln][1].append(1.0 if (vh + va) > ln else 0.0)
        rows = []
        for ln in team_lines:
            p, y = np.asarray(team_data[ln][0]), np.asarray(team_data[ln][1])
            if len(y):
                rows.append({
                    "scope": "team",
                    "line": ln,
                    "n": int(len(y)),
                    "pred": round(float(p.mean()), 4),
                    "actual": round(float(y.mean()), 4),
                    "err": round(float(y.mean() - p.mean()), 4),
                    "logloss": round(_logloss(p, y), 4),
                    "alpha": round(float(np.mean(alphas_t)), 4),
                })
        for ln in tot_lines:
            p, y = np.asarray(tot_data[ln][0]), np.asarray(tot_data[ln][1])
            if len(y):
                rows.append({
                    "scope": "match_total",
                    "line": ln,
                    "n": int(len(y)),
                    "pred": round(float(p.mean()), 4),
                    "actual": round(float(y.mean()), 4),
                    "err": round(float(y.mean() - p.mean()), 4),
                    "logloss": round(_logloss(p, y), 4),
                    "alpha": round(float(np.mean(alphas_tot)), 4),
                    "corr": round(float(np.mean(corrs)), 3),
                })
        summary[stat] = rows

    # 2. Half-time goals (1H / 2H) via GoalModel + league_share
    h1_o15_p, h1_o15_y = [], []
    h2_o15_p, h2_o15_y = [], []
    h1_1x2_p, h1_1x2_y = [], []
    h2_1x2_p, h2_1x2_y = [], []
    for lg in leagues:
        ms = book.raw[lg]
        cache_gm: Dict[Tuple[int, int], Tuple[GoalModel, float]] = {}
        for m in ms:
            if m.season < from_season or not m.finished or m.ht_h is None or m.ht_a is None:
                continue
            key = (m.date.year, m.date.isocalendar()[1])
            if key not in cache_gm:
                cache_gm[key] = (GoalModel(book, as_of=m.date), halves.league_share(book, lg, m.date))
            gm, s2 = cache_gm[key]
            gp = gm.predict(lg, m.home, m.away)
            h2, a2 = gp.lam_h * s2, gp.lam_a * s2
            h1, a1 = max(0.05, gp.lam_h - h2), max(0.05, gp.lam_a - a2)
            g1 = dc_grid(h1, a1, rho=0.0, max_goals=8)
            g2 = dc_grid(max(0.05, h2), max(0.05, a2), rho=0.0, max_goals=8)
            p1, _ = _grid_prob(g1, {"selection_type": "total_over", "line": 1.5, "outcome": None, "scope": "match", "raw_sel": None})
            p2, _ = _grid_prob(g2, {"selection_type": "total_over", "line": 1.5, "outcome": None, "scope": "match", "raw_sel": None})
            h1_o15_p.append(p1); h1_o15_y.append(1.0 if (m.ht_h + m.ht_a) > 1.5 else 0.0)
            h2_o15_p.append(p2); h2_o15_y.append(1.0 if ((m.ft_h - m.ht_h) + (m.ft_a - m.ht_a)) > 1.5 else 0.0)
            # 1X2 log loss (multiclass)
            for g, gh, ga, plist, ylist in (
                (g1, m.ht_h, m.ht_a, h1_1x2_p, h1_1x2_y),
                (g2, m.ft_h - m.ht_h, m.ft_a - m.ht_a, h2_1x2_p, h2_1x2_y),
            ):
                ph = float(np.tril(g, -1).sum())
                pd = float(np.trace(g))
                pa = float(np.triu(g, 1).sum())
                idx = 0 if gh > ga else (1 if gh == ga else 2)
                plist.append((ph, pd, pa))
                ylist.append(idx)

    def _mc_ll(ps: list, ys: list) -> float:
        return float(-np.mean([math.log(max(p[y], 1e-6)) for p, y in zip(ps, ys)]))

    halves_rows = []
    for label, p, y in (("1H O1.5", h1_o15_p, h1_o15_y), ("2H O1.5", h2_o15_p, h2_o15_y)):
        pa, ya = np.asarray(p), np.asarray(y)
        halves_rows.append({
            "scope": "match_total",
            "line": label,
            "n": int(len(ya)),
            "pred": round(float(pa.mean()), 4),
            "actual": round(float(ya.mean()), 4),
            "err": round(float(ya.mean() - pa.mean()), 4),
            "logloss": round(_logloss(pa, ya), 4),
        })
    for label, ps, ys in (("1H 1X2", h1_1x2_p, h1_1x2_y), ("2H 1X2", h2_1x2_p, h2_1x2_y)):
        halves_rows.append({
            "scope": "one_x_two",
            "line": label,
            "n": int(len(ys)),
            "logloss": round(_mc_ll(ps, ys), 4),
        })
    summary["goals_halves"] = halves_rows

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "from_season": from_season,
        "leagues": leagues,
        "summary": summary,
    }


def _write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score every scores24 trend row for edge against S24 decimal odds.")
    ap.add_argument("--in", dest="in_path", default=DEFAULT_IN)
    ap.add_argument("--data-dir", default="data/matches")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--bt-out", default=DEFAULT_BT)
    ap.add_argument("--min-edge", type=float, default=DEFAULT_MIN_EDGE)
    ap.add_argument("--min-ev", type=float, default=DEFAULT_MIN_EV)
    ap.add_argument("--backtest-only", action="store_true")
    ap.add_argument("--skip-backtest", action="store_true")
    args = ap.parse_args(argv)

    if not args.skip_backtest:
        bt = backtest(args.data_dir)
        _write_json(args.bt_out, bt)
        print(f"wrote {args.bt_out}")

    if args.backtest_only:
        return 0

    snapshot = json.loads(Path(args.in_path).read_text(encoding="utf-8"))
    result = evaluate_snapshot(
        snapshot,
        data_dir=args.data_dir,
        min_edge=args.min_edge,
        min_ev=args.min_ev,
    )
    _write_json(args.out, result)
    c = result["counts"]
    print(
        json.dumps(
            {
                "out": args.out,
                "fixtures": c["fixtures"],
                "trends_total": c["trends_total"],
                "priced": c["priced"],
                "no_odds": c["no_odds"],
                "unmodeled": c["unmodeled"],
                "edge_qualified": c["edge_qualified"],
                "unresolved_teams": c["unresolved_teams"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
