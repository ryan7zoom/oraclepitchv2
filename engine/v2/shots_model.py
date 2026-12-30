"""
engine/v2/shots_model.py

Dedicated, pure-NumPy, opponent-adjusted Negative Binomial model for
Team Shots (Over) and Team Shots on Target (Over).

Replaces naive rolling averages + hardcoded dispersion with a jointly fitted
time-decayed Poisson MLE for (mu, hfa, attack, defense_allowed) plus a
per-league fitted Negative Binomial overdispersion parameter `alpha`.

Strictly walk-forward: only finished matches with date < as_of are used.
"""

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Tuple

import numpy as np

STATS = {
    "shots": ("sh_h", "sh_a", 45, (8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5)),
    "sot":   ("sot_h", "sot_a", 25, (1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5)),
}

DEFAULT_HALF_LIFE = 240.0
DEFAULT_RIDGE = 25.0
DEFAULT_MAX_DAYS = 1200
DEFAULT_RECENTER_DAYS = 120
DEFAULT_RECENTER_MIN_MATCHES = 40
SHOTS_GOAL_GAP_B = 0.02
SOT_GOAL_GAP_B = 0.02
SOT_SHOTS_BLEND_W = 0.35

# Per-stat defaults validated on 2025+ walk-forward (5 European leagues)
STAT_DEFAULTS = {
    "shots": (150.0, 50.0),
    "sot":   (240.0, 25.0),
}


def nb_pmf(mu: float, alpha: float, upto: int) -> np.ndarray:
    """Negative Binomial PMF with mean mu and Var = mu + alpha * mu^2."""
    mu = max(float(mu), 1e-6)
    alpha = max(float(alpha), 0.0)
    if alpha < 1e-6:
        out = np.empty(upto + 1, dtype=np.float64)
        p = np.exp(-mu)
        for k in range(upto + 1):
            out[k] = p
            p *= mu / (k + 1)
        return out / max(out.sum(), 1e-12)
    r = 1.0 / alpha
    q = r / (r + mu)
    out = np.empty(upto + 1, dtype=np.float64)
    p = q ** r
    for k in range(upto + 1):
        out[k] = p
        p *= (k + r) / (k + 1) * (1.0 - q)
    return out / max(out.sum(), 1e-12)


@dataclass
class ShotModelFit:
    league: str
    stat: str
    as_of: date
    teams: Dict[str, int]
    mu: float
    hfa: float
    attack: np.ndarray    # positive = takes more shots/SOT
    allowed: np.ndarray   # positive = allows more shots/SOT
    alpha: float          # fitted NB overdispersion (Var = mu + alpha * mu^2)
    max_val: int
    n_matches: int

    def expected(self, home: str, away: str) -> Tuple[float, float]:
        ih = self.teams.get(home)
        ia = self.teams.get(away)
        ah = float(self.attack[ih]) if ih is not None else 0.0
        ch = float(self.allowed[ih]) if ih is not None else 0.0
        aa = float(self.attack[ia]) if ia is not None else 0.0
        ca = float(self.allowed[ia]) if ia is not None else 0.0
        mu_h = float(np.exp(np.clip(self.mu + self.hfa + ah + ca, -1.0, 3.8)))
        mu_a = float(np.exp(np.clip(self.mu + aa + ch, -1.0, 3.8)))
        return mu_h, mu_a

    def p_over(self, mu: float, line: float) -> float:
        """Probability that count > line (e.g. line=3.5 -> P(X >= 4))."""
        pmf = nb_pmf(mu, self.alpha, self.max_val)
        k_min = int(np.floor(line)) + 1
        if k_min >= len(pmf):
            return 0.0
        if k_min <= 0:
            return 1.0
        return float(pmf[k_min:].sum())

    def over_ladder(self, mu: float, lines=None) -> List[dict]:
        """Return list of {line, prob, fair} for every offered Over line."""
        if lines is None:
            lines = STATS[self.stat][3]
        out = []
        for ln in lines:
            p = self.p_over(mu, ln)
            fair = (1.0 / p) if p > 1e-6 else 999.0
            out.append({"line": ln, "prob": round(p, 4), "fair": round(fair, 2)})
        return out


SAVES_NB_ALPHA = 0.05
SAVES_SR_SHRINK = 0.75


def league_save_rate(matches: list, as_of: date, half_life_days: float = 240.0,
                     max_days: float = DEFAULT_MAX_DAYS) -> float:
    """Walk-forward time-decayed league average save rate proxy: (opp_sot - opp_goals) / opp_sot."""
    decay = np.log(2.0) / max(half_life_days, 1.0)
    num = 0.0
    den = 0.0
    for m in matches:
        if not m.finished or m.date >= as_of:
            continue
        days = (as_of - m.date).days
        if days > max_days:
            continue
        if m.sot_h is None or m.sot_a is None or m.ft_h is None or m.ft_a is None:
            continue
        w = float(np.exp(-decay * days))
        num += w * (max(0.0, m.sot_a - m.ft_a) + max(0.0, m.sot_h - m.ft_h))
        den += w * (m.sot_a + m.sot_h)
    if den < 20.0:
        return 0.68
    return float(np.clip(num / den, 0.55, 0.80))


def expected_saves(opp_sot: float, opp_goals: float, lg_save_rate: float,
                   shrink: float = SAVES_SR_SHRINK) -> float:
    """Expected GK saves via Binomial thinning with shrunk matchup save rate."""
    raw_sr = float(np.clip(1.0 - opp_goals / max(opp_sot, 0.5), 0.35, 0.90))
    sr = shrink * lg_save_rate + (1.0 - shrink) * raw_sr
    return max(0.3, opp_sot * sr)


def saves_ou_ladder(mu: float, lines, alpha: float = SAVES_NB_ALPHA,
                    max_val: int = 20) -> List[dict]:
    """Return Over/Under probabilities and fair odds for goalkeeper saves lines."""
    pmf = nb_pmf(mu, alpha, max_val)
    out = []
    for ln in lines:
        k_min = int(np.floor(ln)) + 1
        if k_min >= len(pmf):
            p_over = 0.0
        elif k_min <= 0:
            p_over = 1.0
        else:
            p_over = float(pmf[k_min:].sum())
        p_under = max(0.0, 1.0 - p_over)
        over_fair = (1.0 / p_over) if p_over > 1e-6 else 999.0
        under_fair = (1.0 / p_under) if p_under > 1e-6 else 999.0
        out.append({
            "line": ln,
            "over_prob": round(p_over, 4),
            "over_fair": round(over_fair, 2),
            "under_prob": round(p_under, 4),
            "under_fair": round(under_fair, 2),
        })
    return out


def fit(matches: list, league: str, stat: str, as_of: date,
        half_life_days: float = None,
        ridge: float = None,
        max_days: float = DEFAULT_MAX_DAYS) -> ShotModelFit:
    """Fit time-decayed opponent-adjusted NB model strictly before as_of."""
    def_hl, def_reg = STAT_DEFAULTS.get(stat, (DEFAULT_HALF_LIFE, DEFAULT_RIDGE))
    if half_life_days is None:
        half_life_days = def_hl
    if ridge is None:
        ridge = def_reg
    fh, fa, max_val, _ = STATS[stat]
    rows = []
    for m in matches:
        if not m.finished or m.date >= as_of:
            continue
        days = (as_of - m.date).days
        if days > max_days:
            continue
        yh, ya = getattr(m, fh), getattr(m, fa)
        if yh is None or ya is None:
            continue
        rows.append((m.home, m.away, float(yh), float(ya), days))

    if len(rows) < 25:
        default_mu = 2.45 if stat == "shots" else 1.40
        return ShotModelFit(league, stat, as_of, {}, default_mu, 0.15,
                            np.zeros(0), np.zeros(0), 0.08, max_val, len(rows))

    teams: Dict[str, int] = {}
    for h, a, _, _, _ in rows:
        if h not in teams:
            teams[h] = len(teams)
        if a not in teams:
            teams[a] = len(teams)
    n_teams = len(teams)
    n = len(rows)

    ih = np.empty(n, dtype=np.int32)
    ia = np.empty(n, dtype=np.int32)
    yh = np.empty(n, dtype=np.float64)
    ya = np.empty(n, dtype=np.float64)
    w = np.empty(n, dtype=np.float64)

    decay = np.log(2.0) / max(half_life_days, 1.0)
    for k, (h, a, vh, va, days) in enumerate(rows):
        ih[k] = teams[h]
        ia[k] = teams[a]
        yh[k] = vh
        ya[k] = va
        w[k] = np.exp(-decay * days)

    w_sum = max(float(w.sum()), 1e-9)
    mean_h = max(float(np.sum(w * yh) / w_sum), 0.5)
    mean_a = max(float(np.sum(w * ya) / w_sum), 0.5)
    mu = float(np.log(mean_a))
    hfa = float(np.log(mean_h / mean_a))
    att = np.zeros(n_teams, dtype=np.float64)
    allw = np.zeros(n_teams, dtype=np.float64)

    reg = float(ridge)
    for _ in range(30):
        lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -1.0, 3.8))
        lam_a = np.exp(np.clip(mu + att[ia] + allw[ih], -1.0, 3.8))

        g_att = (np.bincount(ih, weights=w * (yh - lam_h), minlength=n_teams)
                 + np.bincount(ia, weights=w * (ya - lam_a), minlength=n_teams)
                 - reg * att)
        h_att = (np.bincount(ih, weights=w * lam_h, minlength=n_teams)
                 + np.bincount(ia, weights=w * lam_a, minlength=n_teams)
                 + reg)
        step_att = g_att / h_att
        att += 0.7 * step_att
        att -= att.mean()

        lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -1.0, 3.8))
        lam_a = np.exp(np.clip(mu + att[ia] + allw[ih], -1.0, 3.8))

        g_allw = (np.bincount(ia, weights=w * (yh - lam_h), minlength=n_teams)
                  + np.bincount(ih, weights=w * (ya - lam_a), minlength=n_teams)
                  - reg * allw)
        h_allw = (np.bincount(ia, weights=w * lam_h, minlength=n_teams)
                  + np.bincount(ih, weights=w * lam_a, minlength=n_teams)
                  + reg)
        step_allw = g_allw / h_allw
        allw += 0.7 * step_allw
        allw -= allw.mean()

        lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -1.0, 3.8))
        lam_a = np.exp(np.clip(mu + att[ia] + allw[ih], -1.0, 3.8))
        g_mu = float(np.sum(w * ((yh - lam_h) + (ya - lam_a))))
        h_mu = float(np.sum(w * (lam_h + lam_a))) + 1e-6
        mu += g_mu / h_mu

        lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -1.0, 3.8))
        g_hfa = float(np.sum(w * (yh - lam_h)))
        h_hfa = float(np.sum(w * lam_h)) + 1e-6
        hfa += g_hfa / h_hfa

        if max(float(np.abs(step_att).max()), float(np.abs(step_allw).max()),
               abs(g_mu / h_mu), abs(g_hfa / h_hfa)) < 1e-4:
            break

    # Fit NB overdispersion alpha by weighted method-of-moments:
    # E[(y - mu)^2 - mu] = alpha * mu^2
    lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -1.0, 3.8))
    lam_a = np.exp(np.clip(mu + att[ia] + allw[ih], -1.0, 3.8))

    # Out-of-sample recentering of league baseline `mu` using the last
    # DEFAULT_RECENTER_DAYS of finished matches to adapt to seasonal volume drift
    # (e.g., 2026 shots jumping from 12.58 to 14.19 per team).
    if DEFAULT_RECENTER_DAYS > 0:
        rec_mask = np.array([d <= DEFAULT_RECENTER_DAYS for _, _, _, _, d in rows], dtype=bool)
        if int(rec_mask.sum()) >= DEFAULT_RECENTER_MIN_MATCHES:
            rec_act = float(np.mean(yh[rec_mask] + ya[rec_mask]))
            rec_pred = float(np.mean(lam_h[rec_mask] + lam_a[rec_mask]))
            if rec_pred > 1e-6:
                scale = float(np.clip(rec_act / rec_pred, 0.90, 1.15))
                mu += float(np.log(scale))
                lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -1.0, 3.8))
                lam_a = np.exp(np.clip(mu + att[ia] + allw[ih], -1.0, 3.8))

    num = float(np.sum(w * ((yh - lam_h) ** 2 - lam_h + (ya - lam_a) ** 2 - lam_a)))
    den = float(np.sum(w * (lam_h ** 2 + lam_a ** 2))) + 1e-9
    alpha = float(np.clip(num / den, 0.0, 0.35))

    return ShotModelFit(league, stat, as_of, teams, mu, hfa, att, allw, alpha, max_val, n)
