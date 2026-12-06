"""
engine/v2/halves.py

First-half / second-half markets, derived from the half-time scores already
in the match history (no new data source needed).

Method: the model's full-time expected goals for each team are split into a
first-half and a second-half part using the LEAGUE's second-half share of
goals (about 52-64% depending on the league). Each half is then Poisson.

A team-specific split (team's own scoring share and the opponent's conceding
share, shrunk toward the league) is available with use_team=True, but it is
off by default: walk-forward over the last season in all five big leagues it
scored slightly WORSE than the plain league share (e.g. EPL log loss 0.6848
vs 0.6840), while the league share beat a naive 50/50 split in every league.
Team half-time splits are noise at this sample size.

These legs are NOT part of the full-time score grid, so the picker treats them
like the form legs: they are multiplied in as if independent.
"""

import math
from datetime import date, timedelta
from typing import Dict, List, Optional

import numpy as np

WINDOW_DAYS = 3 * 365
SHRINK_GOALS = 60.0      # pseudo-goals of league average mixed into each team share


def _finished(ms, as_of: date):
    floor = as_of - timedelta(days=WINDOW_DAYS)
    return [m for m in ms if m.finished and m.ht_h is not None and floor <= m.date < as_of]


def league_share(book, league: str, as_of: date) -> float:
    """Share of all goals scored in the second half."""
    tot = sec = 0
    for m in _finished(book.raw.get(league, []), as_of):
        tot += m.ft_h + m.ft_a
        sec += (m.ft_h - m.ht_h) + (m.ft_a - m.ht_a)
    return sec / tot if tot else 0.55


def team_share(book, league: str, team: str, as_of: date, scored: bool,
               base: Optional[float] = None) -> float:
    """Second-half share of the goals a team scores (scored=True) or concedes."""
    base = league_share(book, league, as_of) if base is None else base
    tot = sec = 0
    for m in _finished(book.by_team.get(league, {}).get(team, []), as_of):
        mine_home = m.home == team
        f, f_ht = (m.ft_h, m.ht_h) if mine_home else (m.ft_a, m.ht_a)
        a, a_ht = (m.ft_a, m.ht_a) if mine_home else (m.ft_h, m.ht_h)
        g, g_ht = (f, f_ht) if scored else (a, a_ht)
        tot += g
        sec += g - g_ht
    return (sec + SHRINK_GOALS * base) / (tot + SHRINK_GOALS)


def shares(book, league: str, home: str, away: str, as_of: date, use_team: bool = False):
    """(second-half share of home goals, of away goals)."""
    base = league_share(book, league, as_of)
    if not use_team:
        return base, base
    sh = 0.5 * (team_share(book, league, home, as_of, True, base)
                + team_share(book, league, away, as_of, False, base))
    sa = 0.5 * (team_share(book, league, away, as_of, True, base)
                + team_share(book, league, home, as_of, False, base))
    return sh, sa


def _p_ge1(lam: float) -> float:
    return 1.0 - math.exp(-lam)


def _poisson_over(lam: float, line: float) -> float:
    k = int(math.floor(line))
    return 1.0 - sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k + 1))


def _more_second(l1: float, l2: float, n: int = 15) -> float:
    i = np.arange(n)
    f = np.array([math.exp(-l1) * l1 ** k / math.factorial(k) for k in i])
    s = np.array([math.exp(-l2) * l2 ** k / math.factorial(k) for k in i])
    return float(sum(s[j] * f[:j].sum() for j in range(n)))


def markets(book, league: str, home: str, away: str, as_of: date, lam_h: float, lam_a: float,
            home_name: str, away_name: str) -> List[dict]:
    """Half markets as plain dicts: label, prob, why, slot."""
    sh, sa = shares(book, league, home, away, as_of)
    h2, a2 = lam_h * sh, lam_a * sa
    h1, a1 = lam_h - h2, lam_a - a2
    out = []

    def add(label, p, why, slot):
        out.append({"label": label, "prob": float(min(max(p, 0.0), 1.0)), "why": why, "slot": slot})

    for name, l1, l2, s, slot in ((home_name, h1, h2, sh, "home"), (away_name, a1, a2, sa, "away")):
        add(f"{name} to score in the 2nd half", _p_ge1(l2),
            f"Expects {l2:.2f} second-half goals ({s * 100:.0f}% of its {l1 + l2:.2f}). "
            f"The league scores {league_share(book, league, as_of) * 100:.0f}% of goals after half-time.",
            f"2h:{slot}")
        add(f"{name} to score in the 1st half", _p_ge1(l1),
            f"Expects {l1:.2f} first-half goals.", f"1h:{slot}")
    for line in (0.5, 1.5):
        add(f"1st half over {line:g} goals", _poisson_over(h1 + a1, line),
            f"Expects {h1 + a1:.2f} first-half goals.", f"1h:tot")
        add(f"2nd half over {line:g} goals", _poisson_over(h2 + a2, line),
            f"Expects {h2 + a2:.2f} second-half goals.", f"2h:tot")
    add("More goals in the 2nd half than the 1st", _more_second(h1 + a1, h2 + a2),
        f"Expects {h2 + a2:.2f} second-half vs {h1 + a1:.2f} first-half goals.", "half:more")
    return out
