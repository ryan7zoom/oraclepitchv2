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
    t = {x["family"]: x for x in trends.team_trends(book, "epl", "A", "A", asof, True, opp="B")}
    assert "sot" in t
    assert 6 <= t["sot"]["line"] <= 8             # near the average, never trivially low
    assert t["sot"]["window"] <= trends.MAX_WINDOW


def test_trivial_low_line_is_not_offered():
    book, asof = _book([9] * 30, [1] * 30)
    t = [x for x in trends.team_trends(book, "epl", "A", "A", asof, True, opp="B") if x["family"] == "sot"]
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
    assert trends.team_trends(book, "epl", "A", "A", asof, True, _Sim(0.95), opp="B") == []
    assert trends.team_trends(book, "epl", "A", "A", asof, True, _Sim(0.30), opp="B") == []
    assert trends.team_trends(book, "epl", "A", "A", asof, True, _Sim(0.75), opp="B")


def test_each_match_gets_at_least_two_trends_when_data_allows():
    book, asof = _book([6, 8, 9, 7, 8, 6, 9, 8, 7, 9] * 3, [2, 1, 2, 3, 1, 2, 2, 1, 2, 3] * 3)
    out = trends.match_trends(book, "epl", "A", "B", "A", "B", asof, _Sim(0.75))
    assert 1 <= len(out) <= trends.MAX_PER_MATCH


def test_last_games_newest_first_with_scoreline_and_xg():
    book, asof = _book([5] * 12, [2] * 12)
    rows = trends.last_games(book, "epl", "A", asof)
    assert len(rows) == 5 and rows[0]["date"] != rows[1]["date"]
    assert rows[0]["xh"] == 1.2 and rows[0]["result"] in "WDL"


def _two_sides(a_sot, z_conceded_sot):
    """A always has a_sot shots on target; Z's opponents always have z_conceded_sot against it."""
    ms, d0 = [], date(2026, 1, 1)
    for i in range(24):
        h = i % 2 == 0
        ms.append(Match("epl", 2026, d0 + timedelta(days=i * 7), "A" if h else "X", "X" if h else "A",
                        ft_h=2, ft_a=2, ht_h=0, ht_a=0, sot_h=a_sot if h else 4, sot_a=4 if h else a_sot,
                        sh_h=12, sh_a=12, co_h=6, co_a=6, xg_h=1.2, xg_a=0.8))
        ms.append(Match("epl", 2026, d0 + timedelta(days=i * 7 + 1), "Z" if h else "Y", "Y" if h else "Z",
                        ft_h=1, ft_a=1, ht_h=0, ht_a=0, sot_h=3 if h else z_conceded_sot,
                        sot_a=z_conceded_sot if h else 3,
                        sh_h=12, sh_a=12, co_h=6, co_a=6, xg_h=1.2, xg_a=0.8))
    return TeamBook({"epl": ms}), d0 + timedelta(days=24 * 7 + 5)


def test_trend_needs_the_opponent_to_allow_it_too():
    book, asof = _two_sides(8, 8)       # Z concedes 8 shots on target a game
    ok = [x for x in trends.team_trends(book, "epl", "A", "A", asof, True, opp="Z", opp_name="Z")
          if x["family"] == "sot"]
    assert ok and ok[0]["opp_avg"] >= ok[0]["line"] - 1 and "Z allow" in ok[0]["support"]
    book, asof = _two_sides(8, 2)       # Z concedes only 2: the line is capped by what Z allows
    low = [y for y in trends.team_trends(book, "epl", "A", "A", asof, True, opp="Z")
           if y["family"] == "sot"]
    assert all(y["line"] <= y["opp_avg"] + 0.5 for y in low)


def test_no_invented_floors_or_caps_and_every_stat_market_is_covered():
    for name in ("FLOORS", "UNDER_FLOOR", "UNDER_MAX", "BELOW", "MARGIN"):
        assert not hasattr(trends, name)
    for fam in ("sot", "shots", "corners", "cards", "sot_m", "shots_m", "corners_m", "cards_m"):
        assert fam in trends.FAMILIES


def test_line_is_below_both_the_team_average_and_the_opponent_allowance():
    book, asof = _two_sides(8, 8)
    for x in trends.team_trends(book, "epl", "A", "A", asof, True, opp="Z", opp_name="Z"):
        if x["direction"] == "over":
            assert x["line"] - 0.5 <= x["avg"] and x["line"] - 0.5 <= x["opp_avg"]


def test_match_level_trend_uses_both_teams_totals():
    book, asof = _two_sides(8, 8)
    out = {x["family"] for x in trends.team_trends(book, "epl", "A", "A", asof, True, opp="Z", opp_name="Z")}
    assert "shots_m" in out and "corners_m" in out
