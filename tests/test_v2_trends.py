from datetime import date, timedelta

from engine.data.model import Match
from engine.v2 import trends
from engine.v2.features import TeamBook


def _book(sot_pattern, goals_pattern):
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
    assert trends.wilson_lower(20, 21) > trends.wilson_lower(9, 10)


def test_threshold_is_never_far_below_the_average():
    book, asof = _book([6, 7, 6, 8, 7, 6, 9, 6, 7, 6] * 2, [1] * 20)
    t = {x["family"]: x for x in trends.team_trends(book, "epl", "A", "A", asof, True)}
    # average SOT is about 6.8 -> threshold must be >= round(6.8) - 2 = 5
    assert t["sot"]["line"] >= 5


def test_trivially_low_lines_are_not_offered():
    book, asof = _book([1, 1, 1, 1, 1, 1, 1, 1, 1, 1] * 2, [1] * 20)
    fams = [x["family"] for x in trends.team_trends(book, "epl", "A", "A", asof, True)]
    assert "sot" not in fams        # 1 shot on target is below the 2+ floor


def test_streak_text_and_rate():
    book, asof = _book([5] * 20, [1] * 19 + [0])
    t = [x for x in trends.team_trends(book, "epl", "A", "A", asof, True) if x["family"] == "scored"]
    assert t and t[0]["rate"] >= 0.9 and "scored" in t[0]["text"]


def test_last_games_newest_first_with_scoreline_and_xg():
    book, asof = _book([5] * 12, [2] * 12)
    rows = trends.last_games(book, "epl", "A", asof)
    assert len(rows) == 5 and rows[0]["date"] != rows[1]["date"]
    assert rows[0]["xh"] == 1.2 and rows[0]["result"] in "WDL"


def test_pick_best_limits_per_team():
    items = [{"team": "A", "score": 0.9 - i * 0.01, "model": 0.8} for i in range(6)]
    assert len(trends.pick_best(items, per_team=3)) == 3
    assert trends.pick_best([{"team": "B", "score": 0.9, "model": 0.3}]) == []
