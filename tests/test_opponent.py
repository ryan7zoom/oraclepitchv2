from datetime import date, timedelta

import numpy as np

from engine.data.model import Match
from engine.v2 import calib
from engine.v2.features import StatLine, TeamBook


def _book():
    """Tough concedes 4 shots at home and away; Soft concedes 16; others 10."""
    ms, d0, k = [], date(2026, 1, 1), 0
    teams = ["Tough", "Soft", "M1", "M2"]
    for _ in range(4):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                k += 1
                sh_h = 4 if a == "Tough" else 16 if a == "Soft" else 10
                sh_a = 4 if h == "Tough" else 16 if h == "Soft" else 10
                ms.append(Match("epl", 2026, d0 + timedelta(days=k), h, a, ft_h=1, ft_a=1,
                                ht_h=0, ht_a=0, sh_h=sh_h, sh_a=sh_a, sot_h=3, sot_a=3,
                                co_h=5, co_a=5))
    return TeamBook({"epl": ms}), d0 + timedelta(days=k + 3)


def test_shots_depend_on_the_opponents_defence():
    book, asof = _book()
    vs_tough = book.expected("epl", "M1", "Tough", asof)["shots"].home
    vs_soft = book.expected("epl", "M1", "Soft", asof)["shots"].home
    assert vs_tough < 0.7 * vs_soft


def test_strong_defence_counts_at_either_venue():
    """The opponent's defence is measured over all its games, so a side visiting
    Tough and a side hosting Tough are both held down."""
    book, asof = _book()
    hosting = book.expected("epl", "M1", "Tough", asof)["shots"].home
    visiting = book.expected("epl", "Tough", "M1", asof)["shots"].away
    soft = book.expected("epl", "M1", "Soft", asof)["shots"].home
    assert hosting < 0.7 * soft
    assert visiting < 0.75 * soft


def test_calibration_is_neutral_without_data_and_clipped():
    f = calib.Fit(a=0.0, b=5.0, n=1000)
    assert f.factor(3.0) == calib.CLIP[1]
    assert calib.Fit(a=1.0, b=1.0, n=10).factor(1.0) == 1.0


def test_calibration_recovers_a_planted_effect():
    rng = np.random.default_rng(3)
    gap = rng.normal(0, 1, 4000)
    mu = np.full(4000, 10.0)
    y = rng.poisson(mu * np.exp(0.15 * gap))
    fit = calib._fit(y.astype(float), mu, gap)
    assert abs(fit.b - 0.15) < 0.04 and abs(fit.a) < 0.04


def test_apply_moves_weak_side_down_and_strong_side_up():
    c = calib.Calibrator({"shots": calib.Fit(0.0, 0.12, 1000)})
    out = c.apply({"goals": StatLine(2.5, 0.6), "shots": StatLine(14.0, 8.0)})
    assert out["shots"].home > 14.0 and out["shots"].away < 8.0
