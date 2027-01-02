"""Offline tests for raw A-League Men and grouped trend menus."""

from __future__ import annotations

import json
import re
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.v2 import aleague_men, shots_run  # noqa: E402
from engine.v2.aleague_men import RAW_LEAGUES  # noqa: E402
from engine.v2.scores24 import discover_fixtures  # noqa: E402


def _raw_snapshot() -> dict:
    return {
        "raw_only": True,
        "fixtures": [
            {
                "league": "aleague_men",
                "league_name": "A-League Men",
                "scores24_slug": "raw-men-match",
                "match_id": "m1",
                "date_china": "2027-01-02",
                "kickoff_china_hhmm": "16:40",
                "home": "Sydney",
                "away": "Brisbane Roar",
                "trends": [
                    {
                        "group": "results", "group_label": "Match Result predictions",
                        "prediction_label": "Match result: Team 1 win (W1)",
                        "prediction_code": "one_x_two/w1", "odds": 2.1,
                        "facts": ["Home side has won the last three."],
                    },
                    {
                        "group": "totals", "group_label": "Over/Under predictions",
                        "prediction_label": "Total goals Over 2.5",
                        "prediction_code": "total_over/2_5", "odds": 1.8,
                        "facts": ["Three of the last four had three or more goals."],
                    },
                    {
                        "group": "handicaps", "group_label": "Handicap predictions",
                        "prediction_label": "Team 2 handicap +1.5",
                        "prediction_code": "handicap2/1_5", "odds": 1.7,
                        "facts": [],
                    },
                    {
                        "group": "corners", "group_label": "Corners predictions",
                        "prediction_label": "Corners total Over 9.5",
                        "prediction_code": "corners_total_over/9_5", "odds": 1.9,
                        "facts": [],
                    },
                    {
                        "group": "cards", "group_label": "Cards predictions",
                        "prediction_label": "Yellow cards total Over 3.5",
                        "prediction_code": "yellow_cards_total_over/3_5", "odds": 1.6,
                        "facts": [],
                    },
                ],
            }
        ],
    }


def _raw_prediction() -> dict:
    return {
        "predictions": {
            "raw-men-match": {
                "scores24_slug": "raw-men-match",
                "fixture_id": "m1",
                "editor_pick": {"label": "Total goals Over 2.5", "odds": 1.8},
                "sections": [
                    {"key": "intro", "label": "Introduction", "text": "Raw men's editorial analysis."}
                ],
                "author": {"name": "Editorial team"},
            }
        }
    }


class CustomLeagueFetchTests(unittest.TestCase):
    def test_discover_fixtures_accepts_raw_league_subset(self) -> None:
        class Client:
            def league_matches(self, slug, start, end):
                if slug != "australia-a-league":
                    return []
                return [{
                    "id": "m1",
                    "slug": "raw-men-match",
                    "match_date": "2027-01-02T08:40:00.000000Z",
                    "teams": [{"name": "Sydney", "slug": "sydney"}, {"name": "Brisbane Roar", "slug": "brisbane"}],
                    "has_odds": True,
                    "has_prediction": True,
                    "status": {"name": "Not started"},
                }]

        fixtures, meta, errors = discover_fixtures(
            Client(), now=datetime(2027, 1, 2, 4, 0, tzinfo=timezone.utc),
            hours=24, leagues=RAW_LEAGUES,
        )
        self.assertEqual(errors, [])
        self.assertEqual(len(fixtures), 1)
        self.assertEqual(fixtures[0]["league"], "aleague_men")
        self.assertEqual(meta["leagues"], [dict(RAW_LEAGUES[0])])

    def test_raw_wrapper_marks_snapshot_raw_only(self) -> None:
        captured = {}

        def fake_fetch_snapshot(**kwargs):
            captured.update(kwargs)
            return {"fixtures": [], "counts": {"fixtures": 0}}

        with patch.object(aleague_men, "fetch_snapshot", fake_fetch_snapshot):
            out = aleague_men.fetch_raw_snapshot(hours=24, min_interval=0.0)
        self.assertTrue(out["raw_only"])
        self.assertIn("Scraped selections", out["raw_only_reason"])
        self.assertEqual(captured["leagues"], RAW_LEAGUES)


class RawMenRenderTests(unittest.TestCase):
    def _render(self):
        edge = json.loads((ROOT / "data" / "scores24" / "edge_latest.json").read_text(encoding="utf-8"))
        return shots_run.render_html(
            {"fixtures": []}, s24_edge=edge,
            s24_predictions=_raw_prediction(), s24_raw_men=_raw_snapshot(),
        )

    def test_men_chip_and_raw_card_only_show_selection_and_odds(self) -> None:
        html = self._render()
        self.assertIn("data-league='aleague_men'>A-League Men</button>", html)
        self.assertLess(
            html.index("data-league='aleague_men'>A-League Men</button>"),
            html.index("data-league='aleague_w'>A-League Women</button>"),
        )
        main = html.split("id='aleague-w'", 1)[0]
        self.assertEqual(main.count("data-match-league='aleague_men'"), 1)
        rest = main.split("data-match-league='aleague_men'", 1)[1]
        card = rest.split("<details class='card match-card'", 1)[0]
        self.assertIn("Raw men&#x27;s editorial analysis.", card)
        self.assertIn("<th>Selection</th>", card)
        self.assertNotIn(">Fair<", card)
        self.assertNotIn(">Signal<", card)
        self.assertNotIn("data-edge='1'", card)
        self.assertLess(card.index("class='prediction-panel'"), card.index("class='trends-heading'"))
        for label in ("Match Result", "Goals", "Handicap", "Corners", "Cards"):
            self.assertIn(f"<span class='tg-title'>{label}</span>", card)

    def test_all_trend_categories_are_collapsed_by_default(self) -> None:
        html = self._render()
        groups = re.findall(r"<details class='trend-group' data-trend-group='([^']+)'", html)
        self.assertGreater(len(groups), 0)
        self.assertEqual(re.findall(r"<details[^>]*\bopen\b", html), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
