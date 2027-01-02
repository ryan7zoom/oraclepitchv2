"""Offline tests for scores24 prediction-page fetching and rendering."""

from __future__ import annotations

import copy
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.v2 import shots_run  # noqa: E402
from engine.v2.aleague_w_view import load_dashboard, render_section  # noqa: E402
from engine.v2.prediction_view import render_prediction_panel  # noqa: E402
from engine.v2.scores24 import Scores24Client, Scores24Error  # noqa: E402
from engine.v2.scores24_predictions import (  # noqa: E402
    fetch_predictions,
    fixtures_from_a_league_odds,
    fixtures_from_trends,
    html_to_text,
    normalize_prediction_page,
)


def _page_payload() -> dict:
    return {
        "text": {
            "intro": "<p>Intro <b>text</b>.</p>",
            "intro_text": "duplicate intro",
            "h2h": (
                "<p>The last meeting was {h2hLastMatchMatchDate}. "
                "<script>alert('bad')</script>Safe text.</p>"
            ),
            "headings": {
                "h2h": "A close head-to-head",
                "teams": ["Home side is in form", "Away side is struggling"],
                "trend_block_reliable": "Safer Bet",
                "trend_block_off_scenario": "Main risk to the prediction",
            },
            "teams": [
                "<p>Home form paragraph.</p>",
                "<p>Away <b>form</b> paragraph.</p>",
            ],
            "news": [
                "<p>Home injuries and a suspension.</p>",
                None,
            ],
            "trend_block_lineups": "<p><b>Home XI</b>: A - B - C</p>",
            "trend_block_total": "<p>Total goals analysis.</p>",
            "trend_block_corners": "<p>Corners analysis.</p>",
            "trend_block_risky": "<p>Bold risky selection.</p>",
            "trend_block_reliable": "<p>Safer selection.</p>",
            "trend_block_off_scenario": "<p>What could go wrong.</p>",
            "prediction": "<h2 class='heading'>⭐ Editorial Prediction</h2><p>We pick the home win.</p>",
            "summary": "<p>Summary first.</p><p>Summary second.</p>",
            "new_field": "<p>A future section.</p>",
        },
        "prediction": ["one_x_two", "w1"],
        "prediction_value": "1.95",
        "prediction_vars": [
            {"key": "h2hLastMatchMatchDate", "value": 1793419200},
        ],
        "author": {
            "name": "Scores24 Editorial",
            "description": "Football expert",
            "statistic": {"wins": 2, "loses": 0, "refunds": 0, "prediction_count": 2},
        },
        "created_date": "2026-12-31T14:40:02+00:00",
        "modifiedDate": "2027-01-02T04:06:42+00:00",
        "handwritten": True,
    }


class HtmlToTextTests(unittest.TestCase):
    def test_strips_scripts_and_keeps_paragraph_breaks(self) -> None:
        raw = (
            "<p>First <b>paragraph</b>.</p>"
            "<script>alert('x')</script>"
            "<p>Second &amp; final.</p>"
        )
        self.assertEqual(html_to_text(raw), "First paragraph.\n\nSecond & final.")
        self.assertEqual(html_to_text("<style>p{color:red}</style><p>Only</p>"), "Only")


class NormalizeTests(unittest.TestCase):
    def test_normalises_sections_pick_author_and_placeholders(self) -> None:
        page = normalize_prediction_page(
            _page_payload(),
            home="Home FC",
            away="Away FC",
            page_url="https://example.test/page",
            source_url="https://example.test/api",
            fetched_at="2027-01-02T05:00:00Z",
        )
        labels = [section["label"] for section in page["sections"]]
        self.assertIn("Introduction", labels)
        self.assertIn("Head-to-head", labels)
        self.assertIn("Current form", labels)
        self.assertIn("Latest news: injuries, suspensions & availability", labels)
        self.assertIn("Predicted lineups", labels)
        self.assertIn("High-risk bet", labels)
        self.assertIn("Safer Bet", labels)
        self.assertIn("Main risk to the prediction", labels)
        self.assertIn("Editorial Prediction", labels)
        self.assertIn("New field", labels)

        pick = page["editor_pick"]
        self.assertEqual(pick["label"], "match result: Team 1 win (W1)")
        self.assertEqual(pick["odds"], 1.95)
        self.assertEqual(page["author"]["name"], "Scores24 Editorial")

        h2h = next(section for section in page["sections"] if section["key"] == "h2h")
        self.assertEqual(h2h["subheading"], "A close head-to-head")
        self.assertIn("31 Oct 2026", h2h["text"])
        self.assertNotIn("script", h2h["text"].lower())
        self.assertNotIn("alert", h2h["text"].lower())

        teams = next(section for section in page["sections"] if section["key"] == "teams")
        self.assertEqual(len(teams["items"]), 2)
        self.assertIn("Home FC", teams["items"][0]["label"])
        self.assertEqual(teams["items"][0]["subheading"], "Home side is in form")
        news = next(section for section in page["sections"] if section["key"] == "news")
        self.assertEqual(len(news["items"]), 1)
        self.assertEqual(news["items"][0]["label"], "Home — Home FC")

        editorial = next(section for section in page["sections"] if section["key"] == "prediction")
        self.assertNotIn("Editorial Prediction", editorial["text"])
        self.assertIn("We pick the home win.", editorial["text"])
        self.assertEqual(page["warnings"], [])

    def test_unresolved_placeholder_is_removed_and_reported(self) -> None:
        payload = _page_payload()
        payload["text"]["h2h"] = "<p>Played on {missingValue}.</p>"
        page = normalize_prediction_page(payload, home="H", away="A")
        h2h = next(section for section in page["sections"] if section["key"] == "h2h")
        self.assertNotIn("{missingValue}", h2h["text"])
        self.assertTrue(page["warnings"])


class FixtureLoadingTests(unittest.TestCase):
    def test_loads_fixtures_from_trends_and_a_league_odds(self) -> None:
        payload = {
            "fixtures": [{
                "league": "epl", "league_name": "Premier League",
                "match_id": "id1", "scores24_slug": "slug-one",
                "home": "Home", "away": "Away",
                "kickoff_utc": "2027-01-02T12:30:00+00:00",
                "has_prediction": True,
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            trends_path = Path(tmp) / "trends.json"
            trends_path.write_text(json.dumps(payload), encoding="utf-8")
            fixtures = fixtures_from_trends(trends_path)
        self.assertEqual(fixtures[0]["scores24_slug"], "slug-one")
        self.assertEqual(fixtures[0]["fixture_id"], "id1")

        odds_payload = {
            "matches": [
                {
                    "fixture_id": "id2",
                    "scores24_slug": "slug-two",
                    "home_team": "Sydney FC",
                    "away_team": "Brisbane Roar",
                    "start_time_utc": "2027-01-02T05:50:00Z",
                },
                {"fixture_id": "id3", "home_team": "No", "away_team": "Slug"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            odds_path = Path(tmp) / "live_odds.json"
            odds_path.write_text(json.dumps(odds_payload), encoding="utf-8")
            alw = fixtures_from_a_league_odds(odds_path)
        self.assertEqual(len(alw), 1)
        self.assertEqual(alw[0]["league"], "aleague_w")
        self.assertEqual(alw[0]["scores24_slug"], "slug-two")


class FetchTests(unittest.TestCase):
    def test_prediction_raw_uses_the_prediction_endpoint(self) -> None:
        class FakeClient(Scores24Client):
            def __init__(self) -> None:
                super().__init__(base_url="https://example.test")
                self.urls: list[str] = []

            def _get_json(self, url, *, accept="application/json"):
                self.urls.append(url)
                return {"data": {"text": {"intro": "x"}}}

        client = FakeClient()
        data, url = client.prediction_raw("some-slug")
        self.assertEqual(data["text"]["intro"], "x")
        self.assertIn("/rapi/localized/matches/soccer/some-slug/prediction?", url)
        self.assertIn("lang=en", url)
        self.assertIn("audience=en", url)
        self.assertEqual(client.urls, [url])

    def test_fetch_predictions_keys_by_slug_and_records_errors(self) -> None:
        class FakeClient:
            def prediction_raw(self, slug):
                if slug == "broken":
                    raise Scores24Error("network down")
                return _page_payload(), f"https://example.test/{slug}"

        fixtures = [
            {"league": "epl", "league_name": "Premier League", "scores24_slug": "ok",
             "fixture_id": "id1", "home": "Home", "away": "Away", "has_prediction": True},
            {"league": "epl", "league_name": "Premier League", "scores24_slug": "broken",
             "fixture_id": "id2", "home": "Home", "away": "Away", "has_prediction": True},
            {"league": "epl", "league_name": "Premier League", "scores24_slug": "none",
             "fixture_id": "id3", "home": "Home", "away": "Away", "has_prediction": False},
        ]
        out = fetch_predictions(fixtures, client=FakeClient(), fetched_at="2027-01-02T05:00:00Z")
        self.assertEqual(list(out["predictions"]), ["ok"])
        self.assertEqual(out["counts"]["fixtures_considered"], 3)
        self.assertEqual(out["counts"]["with_prediction"], 1)
        self.assertEqual(out["counts"]["by_league"], {"epl": 1})
        self.assertEqual(out["counts"]["errors"], 2)
        self.assertEqual(len(out["errors"]), 2)
        self.assertEqual(out["predictions"]["ok"]["fixture_id"], "id1")


class PredictionViewTests(unittest.TestCase):
    def test_empty_panel_is_collapsed(self) -> None:
        html = render_prediction_panel(None)
        self.assertIn("prediction-panel", html)
        self.assertIn("No editorial prediction is published", html)
        self.assertNotIn("<details open", html)

    def test_panel_escapes_text_and_shows_pick_author(self) -> None:
        page = normalize_prediction_page(_page_payload(), home="Home FC", away="Away FC")
        html = render_prediction_panel(page, home="Home FC", away="Away FC")
        self.assertIn("prediction-panel", html)
        self.assertIn("Home FC", html)
        self.assertIn("Home FC win (W1)", html)
        self.assertIn("Editorial odds 1.95", html)
        self.assertIn("Editorial team", html)
        self.assertNotIn("Scores24", html)
        self.assertIn("Latest news: injuries, suspensions &amp; availability", html)
        self.assertIn("Editor record: 2W", html)
        self.assertIn("A future section.", html)
        self.assertNotIn("script", html.lower())

    def test_panel_injects_as_collapsed_and_before_trends(self) -> None:
        edge = json.loads((ROOT / "data" / "scores24" / "edge_latest.json").read_text(encoding="utf-8"))
        first = edge["rows"][0]
        slug = first["match_slug"]
        page = normalize_prediction_page(_page_payload(), home=first["home"], away=first["away"])
        page["scores24_slug"] = slug
        snapshot = {"predictions": {slug: page}}
        html = shots_run.render_html(
            {"fixtures": []}, s24_edge=edge, s24_predictions=snapshot,
        )
        main_part = html.split("id='aleague-w'", 1)[0]
        self.assertIn("class='prediction-panel'", main_part)
        self.assertIn("A future section.", main_part)
        self.assertLess(main_part.index("class='prediction-panel'"), main_part.index("<th>Trend</th>"))
        self.assertEqual(re.findall(r"<details[^>]*\bopen\b", html), [])
        self.assertNotIn("scores24", main_part.lower())
        self.assertNotIn("s24", main_part.lower())

    def test_committed_snapshot_populates_every_main_card(self) -> None:
        snapshot_path = ROOT / "data" / "scores24" / "predictions_latest.json"
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        self.assertGreater(len(snapshot.get("predictions") or {}), 0)
        edge = json.loads((ROOT / "data" / "scores24" / "edge_latest.json").read_text(encoding="utf-8"))
        html = shots_run.render_html({"fixtures": []}, s24_edge=edge, s24_predictions=snapshot)
        main = html.split("id='aleague-w'", 1)[0]
        cards = main.split("<details class='card match-card' data-match-league")[1:]
        expected_cards = len({row["match_slug"] for row in edge["rows"]})
        self.assertEqual(len(cards), expected_cards)
        self.assertTrue(all("prediction-panel" in card for card in cards))
        self.assertEqual(re.findall(r"<details[^>]*\bopen\b", html), [])

    def test_a_league_w_prediction_is_attached_by_fixture_id(self) -> None:
        data = load_dashboard(ROOT / "aleague_w" / "docs" / "dashboard_data.json")
        live_items = [item for item in data["upcoming"] if item.get("live")]
        self.assertTrue(live_items)
        fixture_id = str(live_items[0]["live"]["fixture_id"])
        page = normalize_prediction_page(
            _page_payload(), home=live_items[0]["home_team"], away=live_items[0]["away_team"],
        )
        page["fixture_id"] = fixture_id
        html = render_section(data, predictions={fixture_id: page})
        self.assertIn("A future section.", html)
        self.assertIn("class='prediction-panel'", html)
        self.assertEqual(re.findall(r"<details[^>]*\bopen\b", html), [])
        self.assertEqual(html.count("details class='card match-card alw-match'"), len(data["upcoming"]))
        cards = html.split("<details class='card match-card alw-match'")[1:]
        self.assertEqual(len(cards), len(data["upcoming"]))
        for card in cards:
            self.assertIn("prediction-panel", card)
            self.assertLess(card.index("prediction-panel"), card.index("1X2 Moneyline"))
        # Rendering remains presentation-only.
        before = copy.deepcopy(data)
        render_section(data)
        self.assertEqual(data, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
