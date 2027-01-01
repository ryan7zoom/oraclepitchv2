"""
engine/v2/dc_mle.py

Pure-NumPy, time-decayed Dixon-Coles maximum-likelihood model.

Jointly estimates for each league (using only matches strictly BEFORE as_of):
  * mu         log baseline away scoring rate
  * h          log home-advantage multiplier
  * attack[i]  team attacking strength (opponent-adjusted)
  * defense[i] team defensive strength (positive = concedes fewer goals)
  * rho        low-score correlation parameter (0-0, 0-1, 1-0, 1-1)

Unlike naive rolling averages + ad-hoc Elo/shrink/stretch blends, every team's
attack and defense ratings are solved simultaneously, so schedule strength and
home advantage are handled coherently with zero double-counting.
"""

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Tuple

import numpy as np


# Defaults validated by walk-forward ablation against closing odds.
DEFAULT_HALF_LIFE = 730.0
DEFAULT_RIDGE = 6.0
DEFAULT_XG_WEIGHT = 0.50
DEFAULT_TOTAL_SHRINK = 0.70
DEFAULT_SUP_SCALE = 1.25
DEFAULT_MAX_DAYS = 1100
DEFAULT_RECENTER_DAYS = 180
DEFAULT_RHO = -0.05
DEFAULT_RHO_RANGE = (-0.18, 0.12)


@dataclass
class DixonColesFit:
    league: str
    as_of: date
    teams: Dict[str, int]
    mu: float
    hfa: float
    attack: np.ndarray
    defense: np.ndarray
    rho: float
    n_matches: int

    def lambdas(self, home: str, away: str) -> Tuple[float, float]:
        """Expected (home, away) goals. Unseen teams fall back to league average (0.0)."""
        ih = self.teams.get(home)
        ia = self.teams.get(away)
        ah = float(self.attack[ih]) if ih is not None else 0.0
        dh = float(self.defense[ih]) if ih is not None else 0.0
        aa = float(self.attack[ia]) if ia is not None else 0.0
        da = float(self.defense[ia]) if ia is not None else 0.0
        lam_h = float(np.exp(np.clip(self.mu + self.hfa + ah - da, -3.0, 2.2)))
        lam_a = float(np.exp(np.clip(self.mu + aa - dh, -3.0, 2.2)))
        return lam_h, lam_a


def _tau_loglik(rho: float, lam_h: np.ndarray, lam_a: np.ndarray,
                gh: np.ndarray, ga: np.ndarray, w: np.ndarray) -> float:
    m00 = (gh == 0) & (ga == 0)
    m01 = (gh == 0) & (ga == 1)
    m10 = (gh == 1) & (ga == 0)
    m11 = (gh == 1) & (ga == 1)
    t00 = 1.0 - lam_h[m00] * lam_a[m00] * rho
    t01 = 1.0 + lam_h[m01] * rho
    t10 = 1.0 + lam_a[m10] * rho
    t11 = 1.0 - rho
    if (np.any(t00 <= 1e-6) or np.any(t01 <= 1e-6)
            or np.any(t10 <= 1e-6) or t11 <= 1e-6):
        return -1e18
    return float(
        np.sum(w[m00] * np.log(t00))
        + np.sum(w[m01] * np.log(t01))
        + np.sum(w[m10] * np.log(t10))
        + np.sum(w[m11]) * np.log(t11)
    )


def _fit_rho(lam_h: np.ndarray, lam_a: np.ndarray,
             gh: np.ndarray, ga: np.ndarray, w: np.ndarray,
             rho_range: Tuple[float, float] = DEFAULT_RHO_RANGE,
             prior_strength: float = 2.0) -> float:
    """1D grid + refinement for Dixon-Coles rho with gentle shrinkage toward 0."""
    lo, hi = rho_range
    # Rough grid
    grid = np.linspace(lo, hi, 31)
    best_rho, best_val = 0.0, -1e18
    for r in grid:
        val = _tau_loglik(float(r), lam_h, lam_a, gh, ga, w) - 0.5 * prior_strength * (r ** 2)
        if val > best_val:
            best_val = val
            best_rho = float(r)
    # Fine grid around best
    step = (hi - lo) / 30.0
    fine = np.linspace(max(lo, best_rho - step), min(hi, best_rho + step), 21)
    for r in fine:
        val = _tau_loglik(float(r), lam_h, lam_a, gh, ga, w) - 0.5 * prior_strength * (r ** 2)
        if val > best_val:
            best_val = val
            best_rho = float(r)
    return best_rho


def fit(matches: list, league: str, as_of: date,
        half_life_days: float = DEFAULT_HALF_LIFE,
        ridge: float = DEFAULT_RIDGE,
        xg_weight: float = DEFAULT_XG_WEIGHT,
        max_days: float = DEFAULT_MAX_DAYS,
        fit_rho: bool = True,
        recenter_days: int = DEFAULT_RECENTER_DAYS) -> DixonColesFit:
    """Fit a time-decayed Dixon-Coles model on finished matches strictly before as_of."""
    rows = []
    for m in matches:
        if not m.finished or m.date >= as_of:
            continue
        days = (as_of - m.date).days
        if days > max_days:
            continue
        rows.append((m, days))

    if len(rows) < 20:
        return DixonColesFit(league, as_of, {}, 0.25, 0.25,
                             np.zeros(0), np.zeros(0), 0.0, len(rows))

    # Map teams to dense integer indices
    teams: Dict[str, int] = {}
    for m, _ in rows:
        if m.home not in teams:
            teams[m.home] = len(teams)
        if m.away not in teams:
            teams[m.away] = len(teams)
    n_teams = len(teams)
    n = len(rows)

    ih = np.empty(n, dtype=np.int32)
    ia = np.empty(n, dtype=np.int32)
    yh = np.empty(n, dtype=np.float64)
    ya = np.empty(n, dtype=np.float64)
    gh = np.empty(n, dtype=np.int32)
    ga = np.empty(n, dtype=np.int32)
    w = np.empty(n, dtype=np.float64)

    decay = np.log(2.0) / max(half_life_days, 1.0)
    for k, (m, days) in enumerate(rows):
        ih[k] = teams[m.home]
        ia[k] = teams[m.away]
        gh[k] = m.ft_h
        ga[k] = m.ft_a
        w[k] = np.exp(-decay * days)
        if xg_weight > 0.0 and m.xg_h is not None and m.xg_a is not None:
            yh[k] = (1.0 - xg_weight) * m.ft_h + xg_weight * m.xg_h
            ya[k] = (1.0 - xg_weight) * m.ft_a + xg_weight * m.xg_a
        else:
            yh[k] = float(m.ft_h)
            ya[k] = float(m.ft_a)

    # Initialise mu, hfa from weighted league means
    w_sum = max(float(w.sum()), 1e-9)
    mean_h = max(float(np.sum(w * yh) / w_sum), 0.2)
    mean_a = max(float(np.sum(w * ya) / w_sum), 0.2)
    mu = float(np.log(mean_a))
    hfa = float(np.log(mean_h / mean_a))
    att = np.zeros(n_teams, dtype=np.float64)
    dfn = np.zeros(n_teams, dtype=np.float64)

    # Strictly concave ridge-penalised Poisson likelihood:
    # Solve with fast damped coordinate/Newton updates (pure NumPy, ~20 iters).
    reg = float(ridge)
    for _ in range(30):
        # Predict lambdas
        eta_h = np.clip(mu + hfa + att[ih] - dfn[ia], -3.0, 2.2)
        eta_a = np.clip(mu + att[ia] - dfn[ih], -3.0, 2.2)
        lam_h = np.exp(eta_h)
        lam_a = np.exp(eta_a)

        # Diagonal Newton step on attack
        g_att = (np.bincount(ih, weights=w * (yh - lam_h), minlength=n_teams)
                 + np.bincount(ia, weights=w * (ya - lam_a), minlength=n_teams)
                 - reg * att)
        h_att = (np.bincount(ih, weights=w * lam_h, minlength=n_teams)
                 + np.bincount(ia, weights=w * lam_a, minlength=n_teams)
                 + reg)
        step_att = g_att / h_att
        att += 0.7 * step_att
        att -= att.mean()

        # Recompute lambdas for defense step
        eta_h = np.clip(mu + hfa + att[ih] - dfn[ia], -3.0, 2.2)
        eta_a = np.clip(mu + att[ia] - dfn[ih], -3.0, 2.2)
        lam_h = np.exp(eta_h)
        lam_a = np.exp(eta_a)

        # Diagonal Newton step on defense (positive d = concedes fewer goals)
        g_dfn = (-np.bincount(ia, weights=w * (yh - lam_h), minlength=n_teams)
                 - np.bincount(ih, weights=w * (ya - lam_a), minlength=n_teams)
                 - reg * dfn)
        h_dfn = (np.bincount(ia, weights=w * lam_h, minlength=n_teams)
                 + np.bincount(ih, weights=w * lam_a, minlength=n_teams)
                 + reg)
        step_dfn = g_dfn / h_dfn
        dfn += 0.7 * step_dfn
        dfn -= dfn.mean()

        # Exact Newton step on (mu, hfa)
        eta_h = np.clip(mu + hfa + att[ih] - dfn[ia], -3.0, 2.2)
        eta_a = np.clip(mu + att[ia] - dfn[ih], -3.0, 2.2)
        lam_h = np.exp(eta_h)
        lam_a = np.exp(eta_a)
        g_mu = float(np.sum(w * ((yh - lam_h) + (ya - lam_a))))
        h_mu = float(np.sum(w * (lam_h + lam_a))) + 1e-6
        mu += g_mu / h_mu

        lam_h = np.exp(np.clip(mu + hfa + att[ih] - dfn[ia], -3.0, 2.2))
        g_hfa = float(np.sum(w * (yh - lam_h)))
        h_hfa = float(np.sum(w * lam_h)) + 1e-6
        hfa += g_hfa / h_hfa

        max_step = max(float(np.abs(step_att).max()), float(np.abs(step_dfn).max()),
                       abs(g_mu / h_mu), abs(g_hfa / h_hfa))
        if max_step < 1e-4:
            break

    lam_h = np.exp(np.clip(mu + hfa + att[ih] - dfn[ia], -3.0, 2.2))
    lam_a = np.exp(np.clip(mu + att[ia] - dfn[ih], -3.0, 2.2))
    if recenter_days > 0:
        rec_mask = np.array([days <= recenter_days for _, days in rows], dtype=bool)
        if int(rec_mask.sum()) >= 40:
            rec_act = float(np.mean(gh[rec_mask] + ga[rec_mask]))
            rec_pred = float(np.mean(lam_h[rec_mask] + lam_a[rec_mask]))
            if rec_pred > 1e-6:
                scale = float(np.clip(rec_act / rec_pred, 0.85, 1.20))
                mu += float(np.log(scale))
                lam_h = np.exp(np.clip(mu + hfa + att[ih] - dfn[ia], -3.0, 2.2))
                lam_a = np.exp(np.clip(mu + att[ia] - dfn[ih], -3.0, 2.2))
    rho = _fit_rho(lam_h, lam_a, gh, ga, w) if fit_rho else DEFAULT_RHO

    return DixonColesFit(league, as_of, teams, mu, hfa, att, dfn, rho, n)
