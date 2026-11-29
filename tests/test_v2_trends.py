from datetime import date, timedelta

import numpy as np

from engine.data.model import Match
from engine.v2 import trends
from engine.v2.features import TeamBook


def _book(sot_pattern, goals_pattern, n_extra=0):
    ms, d0 = [], date(2026, 1, 1)
    for i, (sot, g) in enumerate(zip(sot_pattern, goals_pattern)):
        home = i % 2 == 0
        ms.append(Match("epl", 2026, d0 + timedelta(days=i * 7),
                        "A" if home else "B", "B" if home else "A",
                        ft_h=g if home else 1, ft_a=1 if home else g,
                        ht_h=0, ht_a=0, sot_h=sot if home else 3, sot_a=3 if home else sot,
                        sh_h=10, sh_a=10, co_h=5, co_a=5, xg_h=1.2, xg_a=0.8))
    return TeamBook({"epl": ms}), d0 + timedelta(days=len(sot_pattern) * 7 + 5)


def test_wilson_ranks_long_record_above_short_one():
    assert trends.wilson_lower(19, 20) > trends.wilson_lower(9, 10)


def test_line_sits_within_two_of_the_average_never_chalk():
    # A averages about 7.7 shots on target, never fewer than 6
    book, asof = _book([6, 8, 9, 7, 8, 6, 9, 8, 7, 9] * 3, [1] * 30)
    t = {x["family"]: x for x in trends.team_trends(book, "epl", "A", "A", asof, True)}
    assert "sot" in t
    assert 6 <= t["sot"]["line"] <= 8             # near the average, not 2+
    assert t["sot"]["window"] <= trends.MAX_WINDOW


def test_trivial_low_line_is_not_offered():
    book, asof = _book([9] * 30, [1] * 30)
    t = [x for x in trends.team_trends(book, "epl", "A", "A", asof, True) if x["family"] == "sot"]
    assert not t or t[0]["line"] >= 7


class _Sim:
    def __init__(self, p):
        self.p = p

    def column(self, name):
        return np.array([1, 1, 1])

    def probability(self, mask):
        return self.p


def test_chalk_and_long_shots_are_dropped_using_the_models_chance():
    book, asof = _book([6, 8, 9, 7, 8, 6, 9, 8, 7, 9] * 3, [1] * 30)
    assert trends.team_trends(book, "epl", "A", "A", asof, True, _Sim(0.95)) == []
    assert trends.team_trends(book, "epl", "A", "A", asof, True, _Sim(0.30)) == []
    assert trends.team_trends(book, "epl", "A", "A", asof, True, _Sim(0.75))


def test_each_match_gets_at_least_two_trends_when_data_allows():
    book, asof = _book([6, 8, 9, 7, 8, 6, 9, 8, 7, 9] * 3, [2, 1, 2, 3, 1, 2, 2, 1, 2, 3] * 3)
    out = trends.match_trends(book, "epl", "A", "B", "A", "B", asof, _Sim(0.75))
    assert trends.MIN_PER_MATCH <= len(out) <= trends.MAX_PER_MATCH


def test_last_games_newest_first_with_scoreline_and_xg():
    book, asof = _book([5] * 12, [2] * 12)
    rows = trends.last_games(book, "epl", "A", asof)
    assert len(rows) == 5 and rows[0]["date"] != rows[1]["date"]
    assert rows[0]["xh"] == 1.2 and rows[0]["result"] in "WDL"
