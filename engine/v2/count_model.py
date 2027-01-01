"""
engine/v2/count_model.py

Generalized, pure-NumPy, opponent-adjusted Negative Binomial MLE model for
match count statistics available in data/matches/*.csv:
  * corners       (co_h, co_a)
  * yellow_cards  (yc_h, yc_a)
  * offsides      (of_h, of_a)
  * shots         (sh_h, sh_a)
  * sot           (sot_h, sot_a)

Key design detail verified walk-forward across the 5 European leagues (2025+):
home and away counts within a match are NOT always independent:
  * corners show negative residual correlation (~ -0.21) -> total variance is
    MUCH tighter than the sum of independent home/away NB PMFs.
  * yellow cards show positive residual correlation (~ +0.18) -> total variance
    is WIDER than the sum of independent home/away NB PMFs.
  * offsides are near-independent (~ -0.04).

We therefore fit BOTH:
  * ``alpha_team``  — for single-team Over/Under markets
  * ``alpha_total`` — for match-total Over/Under markets

Strictly walk-forward: only finished matches with date < as_of are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Tuple

import numpy as np

from engine.v2.shots_model import nb_pmf

# (home_col, away_col, max_team_val, max_total_val, default_hl, default_ridge, default_mu, default_recenter_days)
# Tuned walk-forward on 2025+ across 5 European leagues (2,517 matches):
#   corners:      TOT9.5 LL 0.6878 -> 0.6843 (-0.0035), T4.5 LL 0.6527 -> 0.6520
#   yellow_cards: TOT3.5 LL 0.6711 -> 0.6682 (-0.0029), err +0.0244 -> +0.0007
#   offsides:     T1.5   LL 0.6669 -> 0.6633 (-0.0036), TOT3.5 LL 0.6649 -> 0.6629
COUNT_STATS: Dict[str, Tuple[str, str, int, int, float, float, float, int]] = {
    "corners":      ("co_h",  "co_a",  25, 40, 240.0, 45.0, 1.55, 0),
    "yellow_cards": ("yc_h",  "yc_a",  14, 24, 365.0, 30.0, 0.70, 0),
    "offsides":     ("of_h",  "of_a",  14, 24, 150.0, 12.0, 0.55, 120),
    "shots":        ("sh_h",  "sh_a",  45, 70, 150.0, 50.0, 2.45, 120),
    "sot":          ("sot_h", "sot_a", 25, 40, 240.0, 25.0, 1.40, 120),
}

DEFAULT_MAX_DAYS = 1200
DEFAULT_RECENTER_DAYS = 120
DEFAULT_RECENTER_MIN_MATCHES = 40


@dataclass
class CountModelFit:
    league: str
    stat: str
    as_of: date
    teams: Dict[str, int]
    mu: float
    hfa: float
    attack: np.ndarray     # positive = produces more
    allowed: np.ndarray    # positive = concedes/induces more
    alpha_team: float      # NB overdispersion for single-team counts
    alpha_total: float     # NB overdispersion for combined match totals
    corr: float            # residual correlation between home & away counts
    max_team_val: int
    max_total_val: int
    n_matches: int

    def expected(self, home: str, away: str) -> Tuple[float, float]:
        ih = self.teams.get(home)
        ia = self.teams.get(away)
        ah = float(self.attack[ih]) if ih is not None else 0.0
        ch = float(self.allowed[ih]) if ih is not None else 0.0
        aa = float(self.attack[ia]) if ia is not None else 0.0
        ca = float(self.allowed[ia]) if ia is not None else 0.0
        mu_h = float(np.exp(np.clip(self.mu + self.hfa + ah + ca, -2.0, 3.8)))
        mu_a = float(np.exp(np.clip(self.mu + aa + ch, -2.0, 3.8)))
        return mu_h, mu_a

    def p_over(self, mu: float, line: float, *, total: bool = False) -> float:
        """Probability that count > line (e.g. line=3.5 -> P(X >= 4)).

        For exact integer lines (e.g. 4.0), treats push as 0.5 (Asian push-refund
        convention matching ``GoalPrediction.handicap``).
        """
        alpha = self.alpha_total if total else self.alpha_team
        upto = self.max_total_val if total else self.max_team_val
        pmf = nb_pmf(mu, alpha, upto)
        is_int = abs(line - round(line)) < 1e-9
        if is_int:
            k = int(round(line))
            p_win = float(pmf[k + 1 :].sum()) if k + 1 < len(pmf) else 0.0
            p_push = float(pmf[k]) if 0 <= k < len(pmf) else 0.0
            return p_win + 0.5 * p_push
        k_min = int(np.floor(line)) + 1
        if k_min >= len(pmf):
            return 0.0
        if k_min <= 0:
            return 1.0
        return float(pmf[k_min:].sum())

    def p_under(self, mu: float, line: float, *, total: bool = False) -> float:
        return max(0.0, min(1.0, 1.0 - self.p_over(mu, line, total=total)))


def fit(
    matches: list,
    league: str,
    stat: str,
    as_of: date,
    *,
    half_life_days: float | None = None,
    ridge: float | None = None,
    max_days: float = DEFAULT_MAX_DAYS,
    recenter_days: int | None = None,
) -> CountModelFit:
    """Fit time-decayed opponent-adjusted NB count model strictly before as_of."""
    fh, fa, max_team_val, max_total_val, def_hl, def_ridge, def_mu, def_rec = COUNT_STATS[stat]
    hl = float(def_hl if half_life_days is None else half_life_days)
    reg = float(def_ridge if ridge is None else ridge)
    rec_days = int(def_rec if recenter_days is None else recenter_days)

    rows = []
    for m in matches:
        if not m.finished or m.date >= as_of:
            continue
        days = (as_of - m.date).days
        if days > max_days:
            continue
        yh, ya = getattr(m, fh, None), getattr(m, fa, None)
        if yh is None or ya is None:
            continue
        if stat in ("shots", "sot", "corners") and float(yh) == 0.0 and float(ya) == 0.0:
            continue
        rows.append((m.home, m.away, float(yh), float(ya), days))

    if len(rows) < 25:
        return CountModelFit(
            league=league,
            stat=stat,
            as_of=as_of,
            teams={},
            mu=def_mu,
            hfa=0.10,
            attack=np.zeros(0),
            allowed=np.zeros(0),
            alpha_team=0.05,
            alpha_total=0.02,
            corr=0.0,
            max_team_val=max_team_val,
            max_total_val=max_total_val,
            n_matches=len(rows),
        )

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
    decay = np.log(2.0) / max(hl, 1.0)
    for k, (h, a, vh, va, days) in enumerate(rows):
        ih[k] = teams[h]
        ia[k] = teams[a]
        yh[k] = vh
        ya[k] = va
        w[k] = np.exp(-decay * days)

    w_sum = max(float(w.sum()), 1e-9)
    mean_h = max(float(np.sum(w * yh) / w_sum), 0.15)
    mean_a = max(float(np.sum(w * ya) / w_sum), 0.15)
    mu = float(np.log(mean_a))
    hfa = float(np.log(mean_h / mean_a))
    att = np.zeros(n_teams, dtype=np.float64)
    allw = np.zeros(n_teams, dtype=np.float64)

    for _ in range(30):
        lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -2.0, 3.8))
        lam_a = np.exp(np.clip(mu + att[ia] + allw[ih], -2.0, 3.8))

        g_att = (
            np.bincount(ih, weights=w * (yh - lam_h), minlength=n_teams)
            + np.bincount(ia, weights=w * (ya - lam_a), minlength=n_teams)
            - reg * att
        )
        h_att = (
            np.bincount(ih, weights=w * lam_h, minlength=n_teams)
            + np.bincount(ia, weights=w * lam_a, minlength=n_teams)
            + reg
        )
        step_att = g_att / h_att
        att += 0.7 * step_att
        att -= att.mean()

        lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -2.0, 3.8))
        lam_a = np.exp(np.clip(mu + att[ia] + allw[ih], -2.0, 3.8))

        g_allw = (
            np.bincount(ia, weights=w * (yh - lam_h), minlength=n_teams)
            + np.bincount(ih, weights=w * (ya - lam_a), minlength=n_teams)
            - reg * allw
        )
        h_allw = (
            np.bincount(ia, weights=w * lam_h, minlength=n_teams)
            + np.bincount(ih, weights=w * lam_a, minlength=n_teams)
            + reg
        )
        step_allw = g_allw / h_allw
        allw += 0.7 * step_allw
        allw -= allw.mean()

        lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -2.0, 3.8))
        lam_a = np.exp(np.clip(mu + att[ia] + allw[ih], -2.0, 3.8))
        g_mu = float(np.sum(w * ((yh - lam_h) + (ya - lam_a))))
        h_mu = float(np.sum(w * (lam_h + lam_a))) + 1e-6
        mu += g_mu / h_mu

        lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -2.0, 3.8))
        g_hfa = float(np.sum(w * (yh - lam_h)))
        h_hfa = float(np.sum(w * lam_h)) + 1e-6
        hfa += g_hfa / h_hfa

        if max(
            float(np.abs(step_att).max()),
            float(np.abs(step_allw).max()),
            abs(g_mu / h_mu),
            abs(g_hfa / h_hfa),
        ) < 1e-4:
            break

    lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -2.0, 3.8))
    lam_a = np.exp(np.clip(mu + att[ia] + allw[ih], -2.0, 3.8))

    if rec_days > 0:
        rec_mask = np.array([d <= rec_days for _, _, _, _, d in rows], dtype=bool)
        if int(rec_mask.sum()) >= DEFAULT_RECENTER_MIN_MATCHES:
            rec_act = float(np.mean(yh[rec_mask] + ya[rec_mask]))
            rec_pred = float(np.mean(lam_h[rec_mask] + lam_a[rec_mask]))
            if rec_pred > 1e-6:
                scale = float(np.clip(rec_act / rec_pred, 0.90, 1.15))
                mu += float(np.log(scale))
                lam_h = np.exp(np.clip(mu + hfa + att[ih] + allw[ia], -2.0, 3.8))
                lam_a = np.exp(np.clip(mu + att[ia] + allw[ih], -2.0, 3.8))

    num_t = float(np.sum(w * ((yh - lam_h) ** 2 - lam_h + (ya - lam_a) ** 2 - lam_a)))
    den_t = float(np.sum(w * (lam_h ** 2 + lam_a ** 2))) + 1e-9
    alpha_team = float(np.clip(num_t / den_t, 0.0, 0.35))

    yt = yh + ya
    lt = lam_h + lam_a
    num_tot = float(np.sum(w * ((yt - lt) ** 2 - lt)))
    den_tot = float(np.sum(w * (lt ** 2))) + 1e-9
    alpha_total = float(np.clip(num_tot / den_tot, 0.0, 0.35))

    res_h = yh - lam_h
    res_a = ya - lam_a
    std_h = float(np.std(res_h))
    std_a = float(np.std(res_a))
    corr = (
        float(np.corrcoef(res_h, res_a)[0, 1])
        if n > 30 and std_h > 1e-9 and std_a > 1e-9
        else 0.0
    )

    return CountModelFit(
        league=league,
        stat=stat,
        as_of=as_of,
        teams=teams,
        mu=mu,
        hfa=hfa,
        attack=att,
        allowed=allw,
        alpha_team=alpha_team,
        alpha_total=alpha_total,
        corr=corr,
        max_team_val=max_team_val,
        max_total_val=max_total_val,
        n_matches=n,
    )
