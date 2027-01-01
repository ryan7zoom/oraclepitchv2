"""Offline tests for engine/v2/scores24.py (no network)."""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.v2.scores24 import (  # noqa: E402
    TARGET_LEAGUES,
    _parse_match_slug,
    describe_prediction,
    discover_fixtures,
    flatten_trends,
    target_market,
)


class LeagueMapTests(unittest.TestCase):
    def test_six_leagues_including_saudi(self) -> None:
        self.assertEqual(len(TARGET_LEAGUES), 6)
        by_repo = {l["repo"]: l for l in TARGET_LEAGUES}
        self.assertEqual(set(by_repo), {"epl", "la_liga", "bundesliga", "serie_a", "ligue_1", "saudi"})
        self.assertEqual(by_repo["saudi"]["slug"], "saudi-arabia-saudi-prof-league")
        self.assertEqual(by_repo["ligue_1"]["slug"], "france-ligue-1-")


class ParseTests(unittest.TestCase):
    def test_match_urls(self) -> None:
        slug = "02-01-2027-brighton-hove-albion-manchester-united"
        self.assertEqual(
            _parse_match_slug(
                "https://scores24.live/en/soccer/m-02-01-2027-brighton-hove-albion-"
                "manchester-united-prediction#trends"
            ),
            ("soccer", slug, "en"),
        )
        self.assertEqual(_parse_match_slug(slug)[1], slug)
        self.assertEqual(_parse_match_slug("m-" + slug)[1], slug)

    def test_rejects_other_hosts(self) -> None:
        with self.assertRaises(ValueError):
            _parse_match_slug("https://example.com/en/soccer/m-02-01-2027-a-b")


class LabelAndTargetTests(unittest.TestCase):
    def test_labels(self) -> None:
        cases = {
            ("one_x_two_half1", "w1"): "1st half, match result: Team 1 win (W1)",
            ("double_chance", "x1"): "double chance: Team 1 or draw (X1)",
            ("total_under", "4_5"): "Total goals Under 4.5",
            ("total_t1_over_half2", 0.5): "2nd half, Team 1 total goals Over 0.5",
            ("handicap2", "1_5"): "Team 2 handicap +1.5",
            ("shots_on_target_total_t2_over", "2_5"): "Team 2 shots on target total Over 2.5",
        }
        for raw, expected in cases.items():
            self.assertEqual(describe_prediction(raw), expected)

    def test_target_markets(self) -> None:
        self.assertEqual(target_market("shots_on_target_total_t1_over/2_5"), "shots_on_target")
        self.assertEqual(target_market("shots_total_over/9_5"), "shots")
        self.assertEqual(target_market("goalkeeper_saves_over/2_5"), "goalkeeper_saves")
        self.assertEqual(target_market("total_over/2_5"), "other")


class FlattenTests(unittest.TestCase):
    def test_flatten(self) -> None:
        groups = [
            {
                "name": "results",
                "min_odd": 1.86,
                "max_odd": 2.31,
                "trends": [
                    {
                        "id": "t1",
                        "trend_type": "single",
                        "conflict_group": 0,
                        "prediction": {
                            "value": 2.31,
                            "type": ["one_x_two_half1", "w1"],
                            "bookmaker_slug": "S24",
                        },
                        "grouped_facts": [
                            {
                                "title": "Brighton have won the 1st half",
                                "facts": [
                                    {"fact": "in 8 of last 9 home games.",
                                     "text": "Brighton have won the 1st half in 8 of last 9 home games."}
                                ],
                            }
                        ],
                    }
                ],
            }
        ]
        rows = flatten_trends(groups, match="m", sport="soccer", lang="en", fetched_at="now")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["prediction_code"], "one_x_two_half1/w1")
        self.assertEqual(row["odds"], 2.31)
        self.assertEqual(row["bookmaker"], "S24")
        self.assertEqual(row["target_market"], "other")
        self.assertAlmostEqual(row["implied_probability"], 1 / 2.31, places=6)
        self.assertEqual(row["facts"], ["Brighton have won the 1st half in 8 of last 9 home games."])


class _FakeClient:
    def league_matches(self, slug, start, end):
        # One in-window match for EPL, one out of window, none for the others.
        if slug != "england-premier-league":
            return []
        return [
            {
                "id": "in",
                "slug": "in-window",
                "match_date": "2027-01-02T12:30:00.000000Z",
                "teams": [{"name": "Home", "slug": "home"}, {"name": "Away", "slug": "away"}],
                "has_odds": True,
                "has_prediction": True,
                "status": {"name": "Not started"},
            },
            {
                "id": "out",
                "slug": "out-of-window",
                "match_date": "2027-01-03T12:30:00.000000Z",
                "teams": [{"name": "H2", "slug": "h2"}, {"name": "A2", "slug": "a2"}],
            },
        ]


class WindowTests(unittest.TestCase):
    def test_filters_on_utc_match_date_and_uses_repo_keys(self) -> None:
        now = datetime(2027, 1, 2, 6, 0, tzinfo=timezone.utc)  # 14:00 China
        fixtures, meta, errors = discover_fixtures(_FakeClient(), now=now, hours=24)
        self.assertEqual(errors, [])
        self.assertEqual([f["scores24_slug"] for f in fixtures], ["in-window"])
        self.assertEqual(fixtures[0]["league"], "epl")
        self.assertEqual(fixtures[0]["date_china"], "2027-01-02")
        self.assertEqual(fixtures[0]["kickoff_china_hhmm"], "20:30")
        self.assertIn(meta["window_start_china"], {"2027-01-02T14:00:00+08:00"})
        self.assertEqual(meta["fixture_counts_by_league"]["saudi"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
