"""
engine/v2/calib.py

Opponent-strength calibration for shots, shots on target and corners.

Backtests showed the raw team-rate prediction is off in a way that depends on
the matchup: weak sides facing a much stronger side produce less than the raw
rate says in some leagues (Saudi) and more in others (top five). So, per league
and per stat, fit

    actual ~ Poisson( predicted * exp(a + b * gap) )

where gap = the team's expected goals minus its opponent's (how lopsided the
match is, from the same opponent-adjusted book). The fit uses only matches
played BEFORE the as-of date (the previous WINDOW_DAYS), is ridge-shrunk toward
"no correction", needs MIN_OBS observations, and the factor is clipped.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

from engine.v2.features import STAT_COLS, TeamBook, StatLine

STATS = ("shots", "sot", "corners")
WINDOW_DAYS = 560
MIN_OBS = 120
RIDGE_A = 4.0
RIDGE_B = 25.0
CLIP = (0.65, 1.35)


@dataclass
class Fit:
    a: float = 0.0
    b: float = 0.0
    n: int = 0

    def factor(self, gap: float) -> float:
        if self.n < MIN_OBS:
            return 1.0
        return float(min(CLIP[1], max(CLIP[0], np.exp(self.a + self.b * gap))))


def _fit(y: np.ndarray, mu: np.ndarray, gap: np.ndarray) -> Fit:
    """Ridge Poisson regression with offset log(mu); Newton steps on (a, b)."""
    theta = np.zeros(2)
    X = np.column_stack([np.ones_like(gap), gap])
    pen = np.diag([RIDGE_A, RIDGE_B])
    for _ in range(25):
        eta = X @ theta
        lam = mu * np.exp(eta)
        grad = X.T @ (y - lam) - pen @ theta
        hess = X.T @ (X * lam[:, None]) + pen
        step = np.linalg.solve(hess, grad)
        theta = theta + step
        if np.abs(step).max() < 1e-8:
            break
    return Fit(float(theta[0]), float(theta[1]), int(len(y)))


class Calibrator:
    def __init__(self, fits: Dict[str, Fit]):
        self.fits = fits

    @classmethod
    def fit(cls, book: TeamBook, league: str, as_of: date) -> "Calibrator":
        floor = as_of - timedelta(days=WINDOW_DAYS)
        rows: Dict[str, List[Tuple[float, float, float]]] = {s: [] for s in STATS}
        for m in book.raw.get(league, []):
            if not m.finished or not (floor <= m.date < as_of):
                continue
            exp = book.expected(league, m.home, m.away, m.date)
            g = exp.get("goals")
            if g is None:
                continue
            for stat in STATS:
                line = exp.get(stat)
                fh, fa = STAT_COLS[stat]
                yh, ya = getattr(m, fh), getattr(m, fa)
                if line is None or yh is None or ya is None:
                    continue
                rows[stat].append((yh, line.home, g.home - g.away))
                rows[stat].append((ya, line.away, g.away - g.home))
        fits = {}
        for stat, r in rows.items():
            if len(r) < MIN_OBS:
                fits[stat] = Fit(n=len(r))
                continue
            arr = np.array(r, dtype=float)
            fits[stat] = _fit(arr[:, 0], np.maximum(arr[:, 1], 1e-6), arr[:, 2])
        return cls(fits)

    def apply(self, stats: Dict[str, StatLine]) -> Dict[str, StatLine]:
        g = stats.get("goals")
        if g is None:
            return stats
        out = dict(stats)
        for stat in STATS:
            line, f = stats.get(stat), self.fits.get(stat)
            if line is None or f is None:
                continue
            out[stat] = StatLine(line.home * f.factor(g.home - g.away),
                                 line.away * f.factor(g.away - g.home))
        return out
